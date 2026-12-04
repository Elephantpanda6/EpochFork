"""End-to-end RTX 4060 verification of EpochFork Phases 3-4:
1. Sub-second async ordered-float delta checkpointing on a real ~16M-param BF16 Transformer + AdamW
   (measuring GPU stall ms & lossless compression ratio vs torch.save, and proving 100% bit-exact restore).
2. Live loss-spike detection -> export blame bundle -> RTX 4060 per-doc `replay_blame` ranking the
   exact toxic doc #1 -> zero-copy `branch_run` quarantine -> clean resumed training + `bisect_run`.
"""

import io
import math
import random
import time

import torch
import torch.nn as nn

import epochfork


class TinyTransformerLM(nn.Module):
    def __init__(self, vocab_size: int = 4096, d_model: int = 512, n_heads: int = 8, n_layers: int = 4):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        h = self.blocks(h)
        return self.head(h)


class SmallSpikeLM(nn.Module):
    def __init__(self, vocab_size: int = 4096, d_model: int = 128):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.fc1 = nn.Linear(d_model, d_model)
        self.act = nn.GELU()
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.act(self.fc1(self.embed(x))))


def _grad_l2_norm(model: nn.Module) -> float:
    sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            g = float(p.grad.detach().float().norm(2).item())
            sq += g * g
    return math.sqrt(sq)


def test_async_delta_checkpoint_rtx4060_stall_compression_and_bit_exact_restore(tmp_path):
    assert torch.cuda.is_available()
    torch.manual_seed(123)
    device = "cuda:0"

    # ~16.8M-parameter BF16 Transformer LM + AdamW optimizer state (~100 MB raw per checkpoint)
    model = TinyTransformerLM(vocab_size=4096, d_model=512, n_heads=8, n_layers=4).to(
        device=device, dtype=torch.bfloat16
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss_fn = nn.CrossEntropyLoss()

    ckpt_root = str(tmp_path / "ckpts")
    ckptr = epochfork.Checkpointer(
        ckpt_root, "llama_17m", branch="main", base_interval=5, zstd_level=3
    )

    step6_model_ref = None
    step6_opt_ref = None
    stalls_ms = []

    for step in range(12):
        x = torch.randint(0, 4096, (2, 128), device=device)
        y = torch.randint(0, 4096, (2, 128), device=device)
        logits = model(x)
        loss = loss_fn(logits.reshape(-1, 4096), y.reshape(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step % 2 == 0:
            stall_ms = ckptr.save_async(step, model, opt, metadata={"loss": float(loss.item())})
            stalls_ms.append((step, stall_ms))
            if step == 6:
                step6_model_ref = {k: v.detach().clone() for k, v in model.state_dict().items()}
                step6_opt_ref = {
                    pid: {k: (v.detach().clone() if isinstance(v, torch.Tensor) else v) for k, v in st.items()}
                    for pid, st in opt.state_dict()["state"].items()
                }

    ckptr.flush()

    # Baseline torch.save size & blocking time for apples-to-apples measurement
    t0 = time.perf_counter()
    bio = io.BytesIO()
    torch.save({"model": model.state_dict(), "opt": opt.state_dict()}, bio)
    torch_save_ms = (time.perf_counter() - t0) * 1000.0
    torch_save_bytes = len(bio.getvalue())

    m0 = ckptr.inspect_step(0)
    m2 = ckptr.inspect_step(2)
    m6 = ckptr.inspect_step(6)
    print(
        f"\n[RTX 4060 ~17M BF16 Ckpt] torch.save={torch_save_bytes/1e6:.2f} MB ({torch_save_ms:.1f} ms) | "
        f"Base(step 0)={m0['total_compressed_bytes']/1e6:.2f} MB ({m0['compression_ratio']:.2f}x, stall={m0['stall_us']/1000:.1f} ms) | "
        f"Delta(step 2)={m2['total_compressed_bytes']/1e6:.2f} MB ({m2['compression_ratio']:.2f}x, stall={m2['stall_us']/1000:.1f} ms) | "
        f"Delta(step 6)={m6['total_compressed_bytes']/1e6:.2f} MB ({m6['compression_ratio']:.2f}x, stall={m6['stall_us']/1000:.1f} ms)"
    )

    assert m0["is_base"] is True
    assert m6["is_base"] is False
    assert m6["base_step"] == 0
    assert m2["compression_ratio"] > 1.5
    assert m6["total_compressed_bytes"] < torch_save_bytes

    # Restore Delta step 6 into a brand-new model & optimizer -> MUST be 100% BIT-EXACT!
    fresh_model = TinyTransformerLM(vocab_size=4096, d_model=512, n_heads=8, n_layers=4).to(
        device=device, dtype=torch.bfloat16
    )
    fresh_opt = torch.optim.AdamW(fresh_model.parameters(), lr=3e-4)
    restored = ckptr.restore(6, fresh_model, fresh_opt, device=device)
    assert restored["manifest"]["step"] == 6

    for k, ref_t in step6_model_ref.items():
        got_t = fresh_model.state_dict()[k]
        assert torch.equal(got_t, ref_t), f"Model tensor '{k}' was not bit-exact after delta restore!"

    restored_opt_state = fresh_opt.state_dict()["state"]
    for pid, ref_st in step6_opt_ref.items():
        for k, ref_v in ref_st.items():
            if isinstance(ref_v, torch.Tensor):
                assert torch.equal(restored_opt_state[pid][k], ref_v), (
                    f"Optimizer tensor pid={pid} key={k} was not bit-exact!"
                )


def test_loss_spike_blame_bisect_and_zero_copy_branch_on_rtx4060(tmp_path):
    assert torch.cuda.is_available()
    torch.manual_seed(7)
    rng = random.Random(7)
    device = "cuda:0"
    vocab = 4096

    store_root = str(tmp_path / "store")
    ckpt_root = str(tmp_path / "ckpts")
    store = epochfork.DatasetStore(store_root)

    # 180 easy, clean structured docs (tokens follow predictable `t -> (t+1) % 64` pattern -> very low loss)
    # + 1 poisoned toxic doc (high-entropy OOD tokens in 2000..4095 -> huge loss & gradient spike!)
    docs = []
    toxic_doc_id = 95
    for i in range(180):
        if i == toxic_doc_id:
            # Poisoned document: completely adversarial out-of-distribution random high-ID tokens
            docs.append([rng.randint(2000, vocab - 1) for _ in range(192)])
        else:
            start = (i * 7) % 64
            dlen = 80 + (i % 96)  # unique length+start combos so all 179 clean docs are distinct
            docs.append([((start + j) % 64) + 1 for j in range(dlen)])

    rep = store.ingest_tokens("corpus@v1", docs, dedup_minhash=False)
    assert rep["kept_docs"] == 180

    model = SmallSpikeLM(vocab_size=vocab, d_model=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    # Pre-warm model briefly on the clean pattern so clean docs have low loss (~0.2) before main run
    clean_x = torch.tensor([[(j % 64) + 1 for j in range(127)] for _ in range(8)], device=device)
    clean_y = torch.tensor([[((j + 1) % 64) + 1 for j in range(127)] for _ in range(8)], device=device)
    for _ in range(40):
        loss = loss_fn(model(clean_x).reshape(-1, vocab), clean_y.reshape(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    ckptr = epochfork.Checkpointer(ckpt_root, "spike_demo", branch="main", base_interval=5)
    tracker = epochfork.RunTracker(
        ckpt_root, "spike_demo", branch="main", view_hash=rep["view_hash"], spike_sigma=4.0, warmup=6
    )
    loader = epochfork.DataLoader(
        store_root,
        "corpus@v1",
        seq_len=256,
        batch_size=2,
        device=device,
        pack_window_docs=32,
        seed=99,
    )

    caught_alert = None
    for step, batch in enumerate(loader):
        # Save checkpoints frequently (every 2 steps) so bisect & blame have fine-grained pre-spike states
        saved_step = None
        if step % 2 == 0:
            ckptr.save_async(step, model, opt, cursor_bytes=batch.cursor_bytes)
            saved_step = step

        logits = model(batch.input_ids)
        loss = loss_fn(logits.reshape(-1, vocab), batch.labels.reshape(-1))
        loss.backward()
        gnorm = _grad_l2_norm(model)
        opt.step()
        opt.zero_grad(set_to_none=True)

        alert = tracker.log(
            step,
            batch,
            loss=float(loss.item()),
            grad_norm=gnorm,
            lr=5e-3,
            ckpt_step=saved_step,
        )
        if alert is not None and caught_alert is None and toxic_doc_id in batch.doc_ids:
            caught_alert = alert
            print(f"\n[Watchdog CAUGHT SPIKE] step={alert['step']} reason={alert['reason']} docs={alert['doc_ids']}")

    tracker.sync()
    ckptr.flush()

    assert caught_alert is not None, "MAD watchdog should have automatically caught the injected toxic doc spike!"
    spike_step = caught_alert["step"]
    assert toxic_doc_id in caught_alert["doc_ids"]

    # 1. Export forensic blame bundle & run `replay_blame` directly on RTX 4060!
    bundle_path = str(tmp_path / f"spike_{spike_step}.epbundle")
    epochfork.export_blame_bundle(
        ckpt_root, store_root, "spike_demo", "main", spike_step, "corpus@v1", bundle_path
    )
    blame = epochfork.replay_blame(
        bundle_path,
        lambda: SmallSpikeLM(vocab_size=vocab, d_model=128),
        device=device,
    )
    print(f"[RTX 4060 BLAME] top_culprit={blame['top_culprit_doc_id']} ranked={blame['ranked_docs']}")
    assert blame["top_culprit_doc_id"] == toxic_doc_id, (
        f"Expected toxic doc {toxic_doc_id} to rank #1, got {blame['ranked_docs']}"
    )

    # 2. Zero-copy Git-style branch from pre-spike checkpoint dropping the blamed toxic doc!
    pre_step = blame["pre_ckpt_step"]
    bspec = epochfork.branch_run(
        ckpt_root,
        store_root,
        "spike_demo",
        "main",
        pre_step,
        "clean_fix",
        "corpus@v1",
        drop_doc_ids=[toxic_doc_id],
        override_lr=2e-3,
    )
    print(f"[BRANCH] forked clean_fix from main@{pre_step} -> view={bspec['dataset_view_name']}")
    assert bspec["quarantined_doc_ids"] == [toxic_doc_id]

    # Resume on the clean branch — toxic_doc_id must NEVER appear and loss stays low!
    clean_model = SmallSpikeLM(vocab_size=vocab, d_model=128).to(device)
    ckptr.restore(pre_step, clean_model, branch="main", device=device)
    clean_loader = epochfork.DataLoader(
        store_root,
        bspec["dataset_view_name"],
        seq_len=256,
        batch_size=2,
        device=device,
        pack_window_docs=32,
        seed=99,
        cursor_bytes=bspec["resume_cursor_bytes"],
    )
    clean_batches = 0
    for b in clean_loader:
        assert toxic_doc_id not in b.doc_ids
        with torch.no_grad():
            l = float(loss_fn(clean_model(b.input_ids).reshape(-1, vocab), b.labels.reshape(-1)).item())
        assert l < 2.0, f"Unexpected high loss {l} on clean branch!"
        clean_batches += 1
    assert clean_batches > 0

    # 3. Verify `bisect_run` binary search across committed delta checkpoints!
    steps = ckptr.list_steps("main")
    assert len(steps) >= 4
    cutoff = steps[len(steps) // 2]
    b_rep = epochfork.bisect_run(
        ckpt_root,
        "spike_demo",
        "main",
        steps[0],
        steps[-1],
        eval_fn=lambda s, _m: s <= cutoff,
        model_builder=lambda: SmallSpikeLM(vocab_size=vocab, d_model=128),
        device=device,
    )
    print(f"[BISECT] {b_rep}")
    assert b_rep["last_good_step"] == cutoff
    assert b_rep["first_bad_step"] == steps[steps.index(cutoff) + 1]
    assert len(b_rep["suspect_doc_ids"]) > 0

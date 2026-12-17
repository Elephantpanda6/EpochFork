"""End-to-end Windows x86-64 + RTX 4060 GPU verification suite for EpochFork Phases 1-2."""

import random
import time
import torch
import torch.nn as nn
import epochfork


def test_hw_info_and_crc32c():
    info = epochfork.hw_info()
    print("\n[hw_info]", info)
    assert info["sse42"] is True
    assert info["avx2"] is True
    assert epochfork.crc32c(b"123456789") == 0xE3069283
    assert info["cuda_available"] is True
    assert torch.cuda.is_available() is True


def test_ordered_float_bf16_and_fp32_delta_codec_on_real_pytorch_weights():
    torch.manual_seed(0)
    # Simulate an AdamW step on a real BF16 linear layer (including power-of-2 crossings)
    w_base = torch.randn(1024, 1024, dtype=torch.bfloat16)
    grad = torch.randn_like(w_base)
    w_cur = (w_base.float() - 1e-3 * grad.float()).to(torch.bfloat16)

    base_bytes = w_base.view(torch.uint16).numpy().tobytes()
    cur_bytes = w_cur.view(torch.uint16).numpy().tobytes()

    planes = epochfork.delta_encode_bf16(cur_bytes, base_bytes)
    reconstructed = epochfork.delta_decode_bf16(planes, base_bytes)
    assert reconstructed == cur_bytes, "BF16 ordered-float delta must be 100% bit-exact lossless"

    # High-byte plane (first half of planes) should be overwhelmingly zero for small LR updates!
    hi_plane = planes[: len(planes) // 2]
    zero_frac = hi_plane.count(0) / len(hi_plane)
    print(f"[BF16 delta] high-byte zero fraction = {zero_frac:.4f}")
    assert zero_frac > 0.90

    # FP32 round-trip check
    f_base = torch.randn(4096, dtype=torch.float32)
    f_cur = f_base + 1e-4 * torch.randn_like(f_base)
    fb = f_base.view(torch.uint32).numpy().tobytes()
    fc = f_cur.view(torch.uint32).numpy().tobytes()
    p32 = epochfork.delta_encode_fp32(fc, fb)
    r32 = epochfork.delta_decode_fp32(p32, fb)
    assert r32 == fc


def test_rtx4060_zero_copy_dlpack_elastic_resume_and_training_step(tmp_path):
    store_dir = str(tmp_path / "store")
    store = epochfork.DatasetStore(store_dir)

    # Create 240 genuinely distinct tokenized docs + 1 exact dup + 1 near dup + 1 contaminated doc
    rng = random.Random(42)
    vocab = 8192
    docs = []
    for i in range(240):
        dlen = rng.randint(64, 480)
        docs.append([rng.randint(5, vocab - 200) for _ in range(dlen)])
    docs.append(list(docs[0]))  # exact dup
    near = list(docs[1])
    near[50] = vocab - 1
    docs.append(near)  # near dup
    eval_secret = list(range(vocab - 150, vocab - 130))
    docs.append(list(docs[2]) + eval_secret)  # contaminated

    rep = store.ingest_tokens(
        "train@v1",
        docs,
        qualities=[0.95] * len(docs),
        dedup_minhash=True,
        contamination_docs=[eval_secret],
    )
    print("\n[ingest_report]", rep)
    assert rep["kept_docs"] == 240
    assert rep["exact_dups_dropped"] == 1
    assert rep["near_dups_dropped"] == 1
    assert rep["contaminated_dropped"] == 1
    assert store.verify_view("train@v1") == 240

    # Zero-copy quarantine of 2 toxic docs
    q = store.create_derived_view("train@v1", "train@clean", quarantine_doc_ids=[7, 42])
    assert q["active_doc_count"] == 238

    # Stream directly onto local NVIDIA RTX 4060 via zero-copy DLPack!
    loader = epochfork.DataLoader(
        store_dir,
        "train@clean",
        seq_len=1024,
        batch_size=4,
        device="cuda:0",
        pack_window_docs=64,
        prefetch_batches=3,
        seed=1234,
    )

    # Tiny Transformer LM running live forward + backward + AdamW on RTX 4060!
    model = nn.Sequential(
        nn.Embedding(vocab, 128),
        nn.Linear(128, vocab),
    ).to("cuda:0")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    batches_seen = []
    resume_cursor = None
    total_real = 0
    total_slots = 0
    t0 = time.perf_counter()
    for step, batch in enumerate(loader):
        # Verify ZERO-COPY pointer equality between Rust CUDA Driver API buffer and PyTorch GPU Tensor!
        assert batch.input_ids.is_cuda
        assert batch.input_ids.data_ptr() == batch.input_ids_ptr
        assert batch.labels.is_cuda
        assert batch.position_ids.is_cuda
        assert batch.cu_seqlens.is_cuda
        assert 7 not in batch.doc_ids and 42 not in batch.doc_ids
        total_real += batch.real_tokens
        total_slots += batch.real_tokens + batch.pad_tokens

        logits = model(batch.input_ids)
        loss = loss_fn(logits.view(-1, vocab), batch.labels.view(-1))
        loss.backward()
        opt.step()
        opt.zero_grad()

        batches_seen.append(batch.input_ids.cpu())
        if step == 3:
            resume_cursor = batch.cursor_bytes

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    epoch_density = total_real / total_slots
    print(f"[RTX 4060 E2E] {len(batches_seen)} GPU batches trained in {elapsed*1000:.1f} ms | packing_density={epoch_density:.4f}")
    assert epoch_density > 0.95
    assert resume_cursor is not None

    # Now resume from step 3 with DIFFERENT batch_size=2 and world_size=2 on RTX 4060!
    r0_rows, r1_rows = [], []
    for rank, bucket in [(0, r0_rows), (1, r1_rows)]:
        rloader = epochfork.DataLoader(
            store_dir,
            "train@clean",
            seq_len=1024,
            batch_size=2,
            device="cuda:0",
            pack_window_docs=64,
            rank=rank,
            world_size=2,
            seed=1234,
            cursor_bytes=resume_cursor,
            end_of_epoch="allow_partial",
        )
        for b in rloader:
            assert b.input_ids.data_ptr() == b.input_ids_ptr
            for row in b.input_ids.cpu():
                bucket.append(row)

    interleaved = []
    for i in range(max(len(r0_rows), len(r1_rows))):
        if i < len(r0_rows):
            interleaved.append(r0_rows[i])
        if i < len(r1_rows):
            interleaved.append(r1_rows[i])

    baseline_remaining = [row for b in batches_seen[4:] for row in b]
    assert len(interleaved) == len(baseline_remaining)
    for a, b in zip(interleaved, baseline_remaining):
        assert torch.equal(a, b), "Resumed elastic CUDA stream diverged from uninterrupted run!"

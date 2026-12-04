"""End-to-end Windows RTX 4060 verification of EpochFork Phases 5-6:
1. Phase 5: Pure-Rust TLS 1.3 HubServer + HubClient view streaming + resumable delta-checkpoint push/pull
   with bit-exact restore on local RTX 4060.
2. Phase 6a: Multi-SM CUDA fatbin (compiled on Colab G4 Blackwell with nvcc 13.0 for sm_75/80/89/90/120)
   executing natively on local Windows RTX 4060 (sm_89) with bit-exact parity against Zig AVX2 (x86_64_v3).
3. Phase 6b: Cross-architecture Colab G4 Blackwell -> Windows RTX 4060 `replay_blame` on the downloaded
   `spike_g4.epbundle`, proving deterministic culprit doc ranking across Linux/sm_120 -> Windows/sm_89.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

import epochfork

REPO_ROOT = Path(__file__).resolve().parents[2]
FATBIN_PATH = REPO_ROOT / "kernels" / "cuda" / "epochfork_kernels.fatbin"
G4_EXPORT_DIR = REPO_ROOT / "benchmarks" / "g4_spike_export"


def test_phase5_tls13_hub_view_streaming_and_delta_checkpoint_sync(tmp_path):
    assert torch.cuda.is_available()
    torch.manual_seed(99)

    hub_store = str(tmp_path / "hub_store")
    hub_ckpt = str(tmp_path / "hub_ckpts")
    local_cache = str(tmp_path / "local_cache")
    src_ckpt = str(tmp_path / "src_ckpts")
    pulled_ckpt = str(tmp_path / "pulled_ckpts")

    # Populate dataset on Hub
    ds = epochfork.DatasetStore(hub_store)
    docs = [[((i * 29 + t) % 500) + 1 for t in range(40 + (i % 24))] for i in range(48)]
    ing = ds.ingest_tokens("hub_v1", docs, dedup_minhash=True)

    # Create a Base (step 0) + O(1) Delta (step 2) checkpoint on local RTX 4060
    model = nn.Sequential(nn.Embedding(512, 64), nn.Linear(64, 512)).to("cuda:0", dtype=torch.bfloat16)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckptr = epochfork.Checkpointer(src_ckpt, "win_tls_run", branch="main", base_interval=5)

    for step in range(3):
        x = torch.randint(1, 500, (2, 32), device="cuda:0")
        y = torch.randint(1, 500, (2, 32), device="cuda:0")
        loss = nn.functional.cross_entropy(model(x).view(-1, 512), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (0, 2):
            ckptr.save_async(step, model, opt, force_base=(step == 0))
            ckptr.flush()

    ref_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Serve over TLS 1.3 loopback, stream view into LRU cache, push delta step 2, pull to fresh dir
    token = "win-rtx4060-phase5-secret"
    with epochfork.HubServer("127.0.0.1:0", hub_store, hub_ckpt, token) as hub:
        client = epochfork.HubClient(hub.addr, hub.cert_fingerprint, token)

        sync_rep = client.sync_view("hub_v1", local_cache, max_cache_mb=256)
        assert sync_rep["name"] == "hub_v1"
        assert sync_rep["active_doc_count"] == ing["kept_docs"]
        assert sync_rep["shard_count"] >= 1

        # Second sync hits LRU cache cleanly and returns identical view_hash
        sync_rep2 = client.sync_view("hub_v1", local_cache, max_cache_mb=256)
        assert sync_rep2["view_hash"] == sync_rep["view_hash"]

        # DataLoader works directly over the streamed local cache on RTX 4060
        loader = epochfork.DataLoader(local_cache, "hub_v1", seq_len=128, batch_size=2, device="cuda:0")
        batch = next(loader)
        assert batch.input_ids.is_cuda and batch.input_ids.data_ptr() == batch.input_ids_ptr

        # Push delta step 2 (automatically uploads anchored base step 0 + delta step 2)
        push_rep = client.push_checkpoint_step(src_ckpt, "win_tls_run", "main", 2)
        assert push_rep["files_uploaded"] >= 4
        assert push_rep["total_bytes_sent"] > 0

        # Idempotent re-push skips all already-committed files via BLAKE3 dedup
        push_rep2 = client.push_checkpoint_step(src_ckpt, "win_tls_run", "main", 2)
        assert push_rep2["files_uploaded"] == 0
        assert push_rep2["skipped_already_committed"] >= 4

        # Pull into a fresh directory and verify bit-exact restore on RTX 4060
        client.pull_checkpoint_step(pulled_ckpt, "win_tls_run", "main", 2)

    m_restored = nn.Sequential(nn.Embedding(512, 64), nn.Linear(64, 512)).to("cuda:0", dtype=torch.bfloat16)
    opt_restored = torch.optim.AdamW(m_restored.parameters(), lr=1e-3)
    epochfork.Checkpointer(pulled_ckpt, "win_tls_run", branch="main").restore(
        2, m_restored, opt_restored, device="cuda:0"
    )
    for k, v in ref_sd.items():
        assert torch.equal(m_restored.state_dict()[k], v), f"TLS pulled weight mismatch on {k}"


def test_phase6_multi_sm_fatbin_on_rtx4060_and_avx2_parity():
    assert torch.cuda.is_available()
    assert FATBIN_PATH.is_file(), f"Missing Colab-built multi-SM fatbin: {FATBIN_PATH}"

    hw = epochfork.hw_info()
    gk = epochfork.GpuKernels(str(FATBIN_PATH), device_ordinal=0)

    # 1. u16 -> i64 unpack on RTX 4060 sm_89
    src_u16 = torch.randint(0, 32000, (4, 512), dtype=torch.uint16, device="cuda:0")
    unpacked = gk.unpack_u16_to_i64(src_u16)
    assert torch.equal(unpacked, src_u16.to(torch.int64))

    # 2. FlashAttention varlen position_ids + doc_slots on sm_89
    cu = torch.tensor([0, 5, 17, 29], dtype=torch.int32, device="cuda:0")
    pos_ids, doc_slots = gk.build_varlen_positions(cu, 36)
    assert pos_ids.cpu().tolist() == list(range(5)) + list(range(12)) + list(range(12)) + [0] * 7
    assert doc_slots.cpu().tolist() == [0] * 5 + [1] * 12 + [2] * 12 + [-1] * 7

    # 3. GPU parallel checksum detects 1-bit flip
    w = torch.randn((512, 256), dtype=torch.bfloat16, device="cuda:0")
    h1 = gk.tensor_checksum(w)
    h2 = gk.tensor_checksum(w)
    assert h1 == h2 and h1 != 0
    w_flip = w.clone()
    w_flip.view(torch.int16)[77, 13] ^= 1
    assert gk.tensor_checksum(w_flip) != h1

    # 4. Bit-exact parity between RTX 4060 sm_89 CUDA fatbin & local Zig AVX2 (x86_64_v3)
    base = torch.randn((512, 256), dtype=torch.bfloat16, device="cuda:0")
    cur = (base.float() + 1e-3 * torch.randn((512, 256), device="cuda:0")).to(torch.bfloat16)
    cur[0, 0] = 0.0
    cur[0, 1] = -0.0
    base[0, 2] = 0.99609375
    cur[0, 2] = 1.0078125
    cur[0, 3] = float("inf")

    hi_gpu, lo_gpu = gk.delta_encode_bf16(cur, base)
    rec_gpu = gk.delta_decode_bf16(hi_gpu, lo_gpu, base)
    assert torch.equal(rec_gpu.view(torch.uint16), cur.view(torch.uint16))

    cpu_planes = epochfork.delta_encode_bf16(
        cur.cpu().contiguous().view(torch.uint8).numpy().tobytes(),
        base.cpu().contiguous().view(torch.uint8).numpy().tobytes(),
    )
    gpu_planes = hi_gpu.cpu().numpy().tobytes() + lo_gpu.cpu().numpy().tobytes()
    assert cpu_planes == gpu_planes, "RTX 4060 sm_89 CUDA kernel diverged from Zig AVX2!"
    print(
        f"\n[RTX 4060 Multi-SM Fatbin] PASS all 5 kernels on {hw['cuda_device_name']} + "
        f"100% bit-exact parity with Zig {hw['cpu_tier']}!"
    )


def test_phase6_cross_arch_colab_g4_to_rtx4060_replay_blame():
    assert torch.cuda.is_available()
    bundle_path = G4_EXPORT_DIR / "spike_g4.epbundle"
    ckpt_dir = G4_EXPORT_DIR / "ckpts"
    if not bundle_path.is_file():
        pytest.skip(f"Colab G4 exported bundle not present at {bundle_path}")

    def build_tiny():
        return nn.Sequential(
            nn.Embedding(512, 64),
            nn.Linear(64, 128),
            nn.GELU(),
            nn.Linear(128, 512),
        ).to(dtype=torch.bfloat16)

    res = epochfork.replay_blame(
        str(bundle_path),
        build_tiny,
        device="cuda:0",
        ckpt_root_override=str(ckpt_dir),
    )
    ranked = res["ranked_docs"]
    print(
        f"\n[Cross-Arch Colab G4 Blackwell -> Windows RTX 4060 replay_blame] "
        f"top_culprit_doc_id={res['top_culprit_doc_id']} | top={ranked[0]} | runner_up={ranked[1]}"
    )
    assert res["top_culprit_doc_id"] == 55, f"expected Colab culprit doc 55, got {ranked}"
    assert ranked[0]["grad_norm"] > ranked[1]["grad_norm"] * 2.0
    assert ranked[0]["loss"] > ranked[1]["loss"] * 3.0

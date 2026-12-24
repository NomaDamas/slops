import torch
from transformers import BertConfig, BertModel

from quasar.hybrid import (
    HybridBertRetrievalModel,
    build_head_selection,
    chunked_causal_ssd_scan,
    sequential_causal_ssd_scan,
)


def test_chunked_ssd_matches_sequential() -> None:
    torch.manual_seed(0)
    bsz, n_heads, seq_len, d_h = 2, 4, 150, 16
    q = torch.rand(bsz, n_heads, seq_len, d_h) + 0.1
    k = torch.rand(bsz, n_heads, seq_len, d_h) + 0.1
    v = torch.randn(bsz, n_heads, seq_len, d_h)
    log_a = -torch.rand(bsz, n_heads, seq_len) * 0.3
    dt = torch.rand(bsz, n_heads, seq_len) * 0.5 + 0.1

    y_chunk, z_chunk = chunked_causal_ssd_scan(q, k, v, log_a, dt, chunk_size=32)
    y_seq, z_seq = sequential_causal_ssd_scan(q, k, v, log_a, dt)

    y_diff = (y_chunk - y_seq).abs().max().item()
    z_diff = (z_chunk - z_seq).abs().max().item()
    assert y_diff < 1e-4, f"y_diff too large: {y_diff}"
    assert z_diff < 1e-4, f"z_diff too large: {z_diff}"
    print(f"[PASS] Chunked SSD == Sequential Recurrence (y_diff={y_diff:.2e}, z_diff={z_diff:.2e})")


def test_full_retention_matches_teacher_exactly() -> None:
    torch.manual_seed(1)
    cfg = BertConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=128,
    )
    teacher = BertModel(cfg).eval()
    kept_all = {l: list(range(4)) for l in range(3)}
    student = HybridBertRetrievalModel(teacher, kept_all).eval()

    ids = torch.randint(1, 256, (2, 24))
    mask = torch.ones_like(ids)
    mask[1, 18:] = 0

    with torch.no_grad():
        t_out = teacher(input_ids=ids, attention_mask=mask).last_hidden_state
        _, s_out = student.encode_single(ids, mask)

    diff = (t_out - s_out).abs().max().item()
    assert diff < 1e-5, f"Full-retention hybrid diverged from teacher: {diff}"
    print(f"[PASS] 100%-Retained Hybrid == Exact Teacher BERT (max_diff={diff:.2e})")


def test_strict_parameter_control_across_selection_modes() -> None:
    torch.manual_seed(2)
    cfg = BertConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=128,
    )
    teacher = BertModel(cfg).eval()
    fake_scores = [(l, h, float(l * 4 + h)) for l in range(4) for h in range(4)]

    counts = {}
    for mode in ["ga_top", "ga_bottom", "random", "uniform_last_layer"]:
        sel = build_head_selection(fake_scores, 4, 4, budget=4, mode=mode, seed=42)
        m = HybridBertRetrievalModel(teacher, sel)
        kept, total = m.count_kept_heads()
        assert kept == 4 and total == 16
        counts[mode] = sum(p.numel() for p in m.parameters())

    unique_counts = set(counts.values())
    assert len(unique_counts) == 1, f"Param counts mismatch across modes: {counts}"
    print(f"[PASS] Exact Parameter Control Across All 4 Selection Modes ({unique_counts.pop()} params)")


def test_stage1_and_stage2_gradients_and_multivec() -> None:
    torch.manual_seed(3)
    cfg = BertConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=128,
    )
    teacher = BertModel(cfg).eval()
    kept = {0: [0], 1: [], 2: [2]}
    student = HybridBertRetrievalModel(teacher, kept, chunk_size=16, multivec_landmarks=8, proj_dim=32)

    ids = torch.randint(1, 256, (2, 20))
    mask = torch.ones_like(ids)
    mask[0, 15:] = 0

    student.set_stage1_trainable()
    student.set_record_contexts(True)
    _, _ = student.encode_single(ids, mask)
    ctxs = student.get_recorded_contexts()
    assert len(ctxs) == 3
    loss1 = sum(c.pow(2).mean() for c in ctxs)
    loss1.backward()
    student.zero_stage1_kept_grads()
    for l_idx, hl in enumerate(student.hybrid_layers):
        d_h = hl.attention_head_size
        for kh in hl.kept_heads:
            if hl.query.weight.grad is not None:
                assert hl.query.weight.grad[kh * d_h : (kh + 1) * d_h].abs().max().item() == 0.0
    student.zero_grad()

    student.set_stage2_trainable()
    student.set_record_contexts(False)
    out = student.encode_multivec_landmarks(ids, mask)
    assert out["landmarks"].shape == (2, 8, 32)
    loss2 = out["landmarks"].sum() + out["anchor"].sum()
    loss2.backward()
    grad_ok = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in student.parameters())
    assert grad_ok
    print("[PASS] Stage 1 Frozen-Kept-Head Gradients + Stage 2 & QuaSAR-H Multi-Landmark Forward/Backward")


if __name__ == "__main__":
    test_chunked_ssd_matches_sequential()
    test_full_retention_matches_teacher_exactly()
    test_strict_parameter_control_across_selection_modes()
    test_stage1_and_stage2_gradients_and_multivec()
    print("ALL HYBRID UNIT TESTS PASSED!")

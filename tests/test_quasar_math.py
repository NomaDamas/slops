import torch
from transformers import Mamba2Config

from quasar.telescoping import SharedMetricProjection, TelescopingSSMHead
from quasar.scoring import quasar_score_matrix, orthogonal_diversity_loss, effective_rank_metrics
from quasar.models import build_model, reverse_valid_tokens


def test_telescoping_zero_cross_block_interference() -> None:
    torch.manual_seed(0)
    shared = SharedMetricProjection(hidden_size=32, proj_dim=16)
    head = TelescopingSSMHead(hidden_size=32, shared_proj=shared, proj_dim=16, num_landmarks=4, adaptive_partition=False)
    head.eval()
    seq_len = 32
    dim = 16
    log_a = -torch.rand(1, seq_len, dim) * 0.5 - 0.05
    u_val = torch.randn(1, seq_len, dim)
    seg_ids = torch.arange(seq_len).div(8, rounding_mode="floor").unsqueeze(0)
    valid = torch.ones(1, seq_len, dtype=torch.bool)

    delta_base = head._exact_directional_telescoping(log_a, u_val, seg_ids, valid, reverse=False)

    u_perturbed = u_val.clone()
    u_perturbed[:, :16, :] += 1000.0
    u_perturbed[:, 24:, :] -= 500.0
    delta_pert = head._exact_directional_telescoping(log_a, u_perturbed, seg_ids, valid, reverse=False)

    block2_diff = (delta_base[:, 2, :] - delta_pert[:, 2, :]).abs().max().item()
    assert block2_diff < 1e-5, f"Expected exact zero interference in block 2, got {block2_diff}"

    delta_bwd_base = head._exact_directional_telescoping(log_a, u_val, seg_ids, valid, reverse=True)
    delta_bwd_pert = head._exact_directional_telescoping(log_a, u_perturbed, seg_ids, valid, reverse=True)
    bwd_diff = (delta_bwd_base[:, 2, :] - delta_bwd_pert[:, 2, :]).abs().max().item()
    assert bwd_diff < 1e-5, f"Expected exact zero backward interference in block 2, got {bwd_diff}"


def test_reverse_valid_tokens_preserves_padding() -> None:
    ids = torch.tensor([[10, 20, 30, 0, 0], [1, 2, 3, 4, 5]])
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    rev = reverse_valid_tokens(ids, mask)
    expected = torch.tensor([[30, 20, 10, 0, 0], [5, 4, 3, 2, 1]])
    assert torch.equal(rev, expected)
    restored = reverse_valid_tokens(rev, mask)
    assert torch.equal(restored, ids)


def test_qcsr_dominates_mean_pooling_numerically() -> None:
    torch.manual_seed(42)
    q = torch.nn.functional.normalize(torch.randn(8, 32), p=2, dim=-1)
    d = torch.nn.functional.normalize(torch.randn(6, 16, 32), p=2, dim=-1)
    mask = torch.ones(6, 16, dtype=torch.bool)
    mean_scores = torch.einsum("qe,nke->qnk", q, d).mean(dim=-1)
    qcsr_scores = quasar_score_matrix(
        query_global=q,
        query_tokens=q.unsqueeze(1),
        query_mask=torch.ones(8, 1, dtype=torch.bool),
        doc_global=d.mean(dim=1),
        doc_landmarks=d,
        doc_landmark_mask=mask,
        alpha_global=0.0,
        alpha_maxsim=0.0,
        alpha_qcsr=1.0,
        qcsr_tau=0.1,
    )
    assert torch.all(qcsr_scores >= mean_scores - 1e-5)


def test_effective_rank_and_orthogonality() -> None:
    eye_lm = torch.eye(8).unsqueeze(0)
    mask = torch.ones(1, 8, dtype=torch.bool)
    stats_orth = effective_rank_metrics(eye_lm, mask)
    assert abs(stats_orth.mean_participation_ratio - 8.0) < 1e-4
    assert stats_orth.gershgorin_dominant_rate == 1.0
    assert orthogonal_diversity_loss(eye_lm, mask).item() < 1e-6

    collapsed_lm = torch.ones(1, 8, 8) / (8.0 ** 0.5)
    stats_col = effective_rank_metrics(collapsed_lm, mask)
    assert abs(stats_col.mean_participation_ratio - 1.0) < 1e-4
    assert stats_col.gershgorin_dominant_rate == 0.0


def test_all_variants_forward_backward() -> None:
    tiny = Mamba2Config(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=2,
        num_heads=4,
        n_groups=1,
        head_dim=16,
        state_size=16,
        expand=2,
        chunk_size=16,
    )
    q_ids = torch.randint(1, 100, (2, 8))
    q_mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]])
    d_ids = torch.randint(1, 100, (2, 37))
    d_mask = torch.ones(2, 37, dtype=torch.long)
    d_mask[0, 29:] = 0

    for variant in ["mamba_last", "mamba_mean", "bimamba_mean", "mamba_latechunk", "quasar", "quasar_no_bi", "quasar_no_telescoping"]:
        model = build_model(
            variant=variant,
            num_landmarks=4,
            proj_dim=16,
            unfreeze_last_n_layers=1,
            gradient_checkpointing=True,
            from_scratch_config=tiny,
        )
        loss, stats = model.compute_loss(q_ids, q_mask, d_ids, d_mask)
        assert torch.isfinite(loss), f"Non-finite loss for {variant}"
        loss.backward()
        grad_count = sum(1 for p in model.parameters() if p.requires_grad and p.grad is not None and p.grad.abs().sum().item() > 0)
        assert grad_count > 0, f"No non-zero gradients for {variant}"


if __name__ == "__main__":
    test_telescoping_zero_cross_block_interference()
    test_reverse_valid_tokens_preserves_padding()
    test_qcsr_dominates_mean_pooling_numerically()
    test_effective_rank_and_orthogonality()
    test_all_variants_forward_backward()
    print("ALL QUASAR MATH & MODEL TESTS PASSED")

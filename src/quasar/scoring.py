from dataclasses import dataclass
import torch
import torch.nn.functional as F


@dataclass
class EffectiveRankStats:
    mean_participation_ratio: float
    mean_offdiag_energy: float
    mean_max_coherence: float
    gershgorin_dominant_rate: float


def quasar_score_matrix(
    query_global: torch.Tensor,
    query_tokens: torch.Tensor,
    query_mask: torch.Tensor,
    doc_global: torch.Tensor,
    doc_landmarks: torch.Tensor,
    doc_landmark_mask: torch.Tensor,
    alpha_global: float = 0.25,
    alpha_maxsim: float = 0.50,
    alpha_qcsr: float = 0.25,
    qcsr_tau: float = 0.10,
) -> torch.Tensor:
    q_glob = query_global.to(torch.float32)
    d_glob = doc_global.to(torch.float32)
    score = alpha_global * (q_glob @ d_glob.T)

    if doc_landmarks.shape[1] == 1 and alpha_maxsim == 0.0 and alpha_qcsr == 0.0:
        return score

    d_lm = doc_landmarks.to(torch.float32)
    d_mask = doc_landmark_mask.bool()
    neg_inf = -1e4

    if alpha_maxsim > 0.0:
        q_tok = query_tokens.to(torch.float32)
        sim_all = torch.einsum("qme,nke->qnkm", q_tok, d_lm)
        sim_all = sim_all.masked_fill(~d_mask.unsqueeze(0).unsqueeze(-1), neg_inf)
        max_per_qtok = sim_all.max(dim=2).values
        q_valid = query_mask.to(torch.float32)
        maxsim_score = (max_per_qtok * q_valid.unsqueeze(1)).sum(dim=-1) / q_valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
        score = score + alpha_maxsim * maxsim_score

    if alpha_qcsr > 0.0:
        q_lm_sim = torch.einsum("qe,nke->qnk", q_glob, d_lm)
        masked_logits = (q_lm_sim / max(qcsr_tau, 1e-4)).masked_fill(~d_mask.unsqueeze(0), neg_inf)
        weights = F.softmax(masked_logits, dim=-1) * d_mask.unsqueeze(0).to(torch.float32)
        qcsr_score = (weights * q_lm_sim).sum(dim=-1)
        score = score + alpha_qcsr * qcsr_score

    return score


def orthogonal_diversity_loss(
    landmarks: torch.Tensor,
    landmark_mask: torch.Tensor,
) -> torch.Tensor:
    bsz, k_max, _ = landmarks.shape
    if k_max <= 1:
        return landmarks.new_tensor(0.0, dtype=torch.float32)

    lm = F.normalize(landmarks.to(torch.float32), p=2, dim=-1)
    gram = torch.bmm(lm, lm.transpose(1, 2))
    eye = torch.eye(k_max, device=landmarks.device, dtype=torch.bool).unsqueeze(0)
    valid_pair = landmark_mask.unsqueeze(2) & landmark_mask.unsqueeze(1) & (~eye)
    offdiag_sq = (gram ** 2) * valid_pair.to(torch.float32)
    denom = valid_pair.to(torch.float32).sum(dim=(1, 2)).clamp_min(1.0)
    return (offdiag_sq.sum(dim=(1, 2)) / denom).mean()


@torch.no_grad()
def effective_rank_metrics(
    landmarks: torch.Tensor,
    landmark_mask: torch.Tensor,
) -> EffectiveRankStats:
    bsz, k_max, _ = landmarks.shape
    lm = F.normalize(landmarks.to(torch.float32), p=2, dim=-1)
    gram = torch.bmm(lm, lm.transpose(1, 2))
    eye = torch.eye(k_max, device=landmarks.device, dtype=torch.bool).unsqueeze(0)
    valid_pair = landmark_mask.unsqueeze(2) & landmark_mask.unsqueeze(1) & (~eye)

    offdiag_sq = ((gram ** 2) * valid_pair.to(torch.float32)).sum(dim=(1, 2))
    k_eff = landmark_mask.to(torch.float32).sum(dim=1).clamp_min(1.0)
    part_ratio = (k_eff ** 2) / (k_eff + offdiag_sq)

    abs_off = gram.abs() * valid_pair.to(torch.float32)
    max_coh = abs_off.amax(dim=(1, 2))
    row_sum = abs_off.sum(dim=2)
    valid_rows = landmark_mask.bool()
    row_dom = (~valid_rows) | (row_sum < 1.0)
    gersh_dom = row_dom.all(dim=1).to(torch.float32)

    return EffectiveRankStats(
        mean_participation_ratio=float(part_ratio.mean().item()),
        mean_offdiag_energy=float(offdiag_sq.mean().item()),
        mean_max_coherence=float(max_coh.mean().item()),
        gershgorin_dominant_rate=float(gersh_dom.mean().item()),
    )

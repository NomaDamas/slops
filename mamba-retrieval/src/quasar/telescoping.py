from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TelescopingOutput:
    landmarks: torch.Tensor
    landmark_mask: torch.Tensor
    global_anchor: torch.Tensor
    innovation_energy: torch.Tensor
    segment_ids: torch.Tensor


class SharedMetricProjection(nn.Module):
    def __init__(self, hidden_size: int, proj_dim: int = 256):
        super().__init__()
        self.in_norm = nn.LayerNorm(hidden_size)
        self.proj = nn.Linear(hidden_size, proj_dim, bias=False)
        nn.init.orthogonal_(self.proj.weight)
        self.mlp_fc1 = nn.Linear(proj_dim, proj_dim)
        self.mlp_fc2 = nn.Linear(proj_dim, proj_dim)
        nn.init.zeros_(self.mlp_fc2.weight)
        nn.init.zeros_(self.mlp_fc2.bias)
        self.out_norm = nn.LayerNorm(proj_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(self.in_norm(x.to(self.proj.weight.dtype)))
        h = h + self.mlp_fc2(F.silu(self.mlp_fc1(h)))
        return self.out_norm(h)


class TelescopingSSMHead(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        shared_proj: SharedMetricProjection,
        proj_dim: int = 256,
        num_landmarks: int = 16,
        use_telescoping: bool = True,
        adaptive_partition: bool = True,
        bidirectional_scan: bool = True,
        use_energy_weighting: bool = True,
        retention_init_bias: float = 2.2,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.shared_proj = shared_proj
        self.proj_dim = proj_dim
        self.num_landmarks = num_landmarks
        self.use_telescoping = use_telescoping
        self.adaptive_partition = adaptive_partition
        self.bidirectional_scan = bidirectional_scan
        self.use_energy_weighting = use_energy_weighting

        self.in_norm = nn.LayerNorm(hidden_size)
        self.energy_proj = nn.Linear(hidden_size, 1)
        nn.init.zeros_(self.energy_proj.weight)
        nn.init.zeros_(self.energy_proj.bias)
        self.lambda_delta = nn.Parameter(torch.tensor(-1.5))

        self.fwd_decay = nn.Linear(hidden_size, proj_dim)
        self.fwd_write = nn.Linear(hidden_size, proj_dim)
        self.bwd_decay = nn.Linear(hidden_size, proj_dim)
        self.bwd_write = nn.Linear(hidden_size, proj_dim)

        nn.init.constant_(self.fwd_decay.bias, retention_init_bias)
        nn.init.constant_(self.bwd_decay.bias, retention_init_bias)
        nn.init.zeros_(self.fwd_write.weight)
        nn.init.zeros_(self.bwd_write.weight)
        nn.init.constant_(self.fwd_write.bias, 0.0)
        nn.init.constant_(self.bwd_write.bias, 0.0)

        self.innov_fuse = nn.Linear(proj_dim * 2, proj_dim)
        nn.init.zeros_(self.innov_fuse.weight)
        nn.init.zeros_(self.innov_fuse.bias)
        self.innov_scale = nn.Parameter(torch.tensor(0.35))

    def _compute_segment_ids(
        self,
        energy: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len = attention_mask.shape
        k_max = self.num_landmarks
        valid = attention_mask.bool()
        if self.adaptive_partition:
            masked_energy = energy * valid.to(energy.dtype)
            cum_e = torch.cumsum(masked_energy, dim=1)
            total_e = cum_e[:, -1:].clamp_min(1e-6)
            u = (cum_e / total_e).clamp(min=0.0, max=1.0 - 1e-6)
            seg_ids = torch.floor(u * k_max).long().clamp(0, k_max - 1)
        else:
            lengths = valid.sum(dim=1, keepdim=True).clamp_min(1).to(energy.dtype)
            pos = torch.arange(seq_len, device=energy.device, dtype=energy.dtype).unsqueeze(0)
            u = (pos / lengths).clamp(min=0.0, max=1.0 - 1e-6)
            seg_ids = torch.floor(u * k_max).long().clamp(0, k_max - 1)
        return seg_ids

    def _exact_directional_telescoping(
        self,
        log_decay: torch.Tensor,
        write_val: torch.Tensor,
        seg_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        reverse: bool,
    ) -> torch.Tensor:
        bsz, seq_len, dim = write_val.shape
        k_max = self.num_landmarks
        if reverse:
            log_decay = torch.flip(log_decay, dims=[1])
            write_val = torch.flip(write_val, dims=[1])
            seg_ids = torch.flip(seg_ids, dims=[1])
            valid_mask = torch.flip(valid_mask, dims=[1])

        valid_f = valid_mask.to(torch.float32).unsqueeze(-1)
        log_a = log_decay.to(torch.float32) * valid_f
        u_val = write_val.to(torch.float32) * valid_f

        cum_log_a = torch.cumsum(log_a, dim=1)
        masked_cum_for_min = torch.where(
            valid_mask.unsqueeze(-1),
            cum_log_a,
            torch.full_like(cum_log_a, 1e6),
        )

        seg_end_log_a = torch.full(
            (bsz, k_max, dim),
            1e6,
            device=write_val.device,
            dtype=torch.float32,
        )
        seg_end_log_a.scatter_reduce_(
            dim=1,
            index=seg_ids.unsqueeze(-1).expand(-1, -1, dim),
            src=masked_cum_for_min,
            reduce="amin",
            include_self=True,
        )
        seg_end_log_a = torch.where(seg_end_log_a > 1e5, torch.zeros_like(seg_end_log_a), seg_end_log_a)

        end_at_token = torch.gather(
            seg_end_log_a,
            dim=1,
            index=seg_ids.unsqueeze(-1).expand(-1, -1, dim),
        )
        rel_log_decay = (end_at_token - cum_log_a).clamp(min=-30.0, max=0.0)
        weights = torch.exp(rel_log_decay) * valid_f

        weighted_u = weights * u_val
        delta_h = torch.zeros(bsz, k_max, dim, device=write_val.device, dtype=torch.float32)
        delta_h.scatter_add_(
            dim=1,
            index=seg_ids.unsqueeze(-1).expand(-1, -1, dim),
            src=weighted_u,
        )

        weight_norm = torch.zeros(bsz, k_max, dim, device=write_val.device, dtype=torch.float32)
        weight_norm.scatter_add_(
            dim=1,
            index=seg_ids.unsqueeze(-1).expand(-1, -1, dim),
            src=weights,
        )
        return delta_h / weight_norm.clamp_min(1e-5)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> TelescopingOutput:
        bsz, seq_len, _ = hidden_states.shape
        k_max = self.num_landmarks
        valid = attention_mask.bool()
        valid_f = valid.to(torch.float32)

        h = self.in_norm(hidden_states)
        tok_metric = self.shared_proj(hidden_states).to(torch.float32)

        fwd_log_a = F.logsigmoid(self.fwd_decay(h))
        fwd_b = F.softplus(self.fwd_write(h)).to(torch.float32)
        fwd_u = fwd_b * tok_metric

        if self.bidirectional_scan:
            bwd_log_a = F.logsigmoid(self.bwd_decay(h))
            bwd_b = F.softplus(self.bwd_write(h)).to(torch.float32)
            bwd_u = bwd_b * tok_metric
            delta_mag = (
                fwd_u.norm(dim=-1) + bwd_u.norm(dim=-1)
            ) / (2.0 * math.sqrt(self.proj_dim))
        else:
            bwd_log_a = fwd_log_a
            bwd_u = torch.zeros_like(fwd_u)
            delta_mag = fwd_u.norm(dim=-1) / math.sqrt(self.proj_dim)

        if self.use_energy_weighting:
            base_salience = F.softplus(self.energy_proj(h).squeeze(-1).to(torch.float32))
            energy = (base_salience + F.softplus(self.lambda_delta).to(torch.float32) * delta_mag + 0.05) * valid_f
        else:
            energy = valid_f

        seg_ids = self._compute_segment_ids(energy, attention_mask)

        seg_energy_sum = torch.zeros(bsz, k_max, device=h.device, dtype=torch.float32)
        seg_energy_sum.scatter_add_(dim=1, index=seg_ids, src=energy)
        landmark_mask = seg_energy_sum > 1e-6

        weighted_tok = tok_metric * energy.unsqueeze(-1)
        seg_tok_sum = torch.zeros(bsz, k_max, self.proj_dim, device=h.device, dtype=torch.float32)
        seg_tok_sum.scatter_add_(
            dim=1,
            index=seg_ids.unsqueeze(-1).expand(-1, -1, self.proj_dim),
            src=weighted_tok,
        )
        z_tilde = seg_tok_sum / seg_energy_sum.clamp_min(1e-6).unsqueeze(-1)

        if self.use_telescoping:
            delta_fwd = self._exact_directional_telescoping(
                fwd_log_a, fwd_u, seg_ids, valid, reverse=False
            )
            if self.bidirectional_scan:
                delta_bwd = self._exact_directional_telescoping(
                    bwd_log_a, bwd_u, seg_ids, valid, reverse=True
                )
                delta_avg = 0.5 * (delta_fwd + delta_bwd)
            else:
                delta_bwd = torch.zeros_like(delta_fwd)
                delta_avg = delta_fwd
            delta_cat = torch.cat([delta_fwd, delta_bwd], dim=-1).to(self.innov_fuse.weight.dtype)
            innov_delta = self.innov_fuse(delta_cat).to(torch.float32)
            raw_landmarks = z_tilde + self.innov_scale.to(torch.float32) * delta_avg + innov_delta
        else:
            raw_landmarks = z_tilde

        landmarks = F.normalize(raw_landmarks, p=2, dim=-1) * landmark_mask.unsqueeze(-1).to(torch.float32)

        global_weights = energy / energy.sum(dim=1, keepdim=True).clamp_min(1e-6)
        global_pooled = torch.sum(tok_metric * global_weights.unsqueeze(-1), dim=1)
        global_anchor = F.normalize(global_pooled, p=2, dim=-1)

        return TelescopingOutput(
            landmarks=landmarks,
            landmark_mask=landmark_mask,
            global_anchor=global_anchor,
            innovation_energy=energy,
            segment_ids=seg_ids,
        )

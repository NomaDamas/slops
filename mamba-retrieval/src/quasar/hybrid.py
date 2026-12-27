import copy
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from quasar.telescoping import (
    SharedMetricProjection,
    TelescopingOutput,
    TelescopingSSMHead,
)


def positive_kernel_feature(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return F.elu(x * scale) + 1.0 + 1e-4


def chunked_causal_ssd_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_a: torch.Tensor,
    dt: torch.Tensor,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, n_heads, seq_len, head_dim = q.shape
    orig_dtype = q.dtype
    qf = q.float()
    kf = k.float()
    vf = v.float()
    la = log_a.float()
    dtf = dt.float()

    pad_len = (chunk_size - (seq_len % chunk_size)) % chunk_size
    if pad_len > 0:
        qf = F.pad(qf, (0, 0, 0, pad_len))
        kf = F.pad(kf, (0, 0, 0, pad_len))
        vf = F.pad(vf, (0, 0, 0, pad_len))
        la = F.pad(la, (0, pad_len))
        dtf = F.pad(dtf, (0, pad_len))

    padded_len = qf.shape[2]
    num_chunks = padded_len // chunk_size

    qc = qf.view(bsz, n_heads, num_chunks, chunk_size, head_dim)
    kc = kf.view(bsz, n_heads, num_chunks, chunk_size, head_dim)
    vc = vf.view(bsz, n_heads, num_chunks, chunk_size, head_dim)
    lac = la.view(bsz, n_heads, num_chunks, chunk_size)
    dtc = dtf.view(bsz, n_heads, num_chunks, chunk_size)

    cs = torch.cumsum(lac, dim=-1)
    diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)
    tri_mask = torch.tril(torch.ones(chunk_size, chunk_size, device=q.device, dtype=torch.bool))
    decay_mat = torch.exp(diff.clamp(max=0.0)) * tri_mask.to(diff.dtype)
    decay_mat = decay_mat * dtc.unsqueeze(-2)

    qk_intra = torch.einsum("bhnid,bhnjd->bhnij", qc, kc) * decay_mat
    y_intra = torch.einsum("bhnij,bhnjd->bhnid", qk_intra, vc)
    z_intra = qk_intra.sum(dim=-1)

    chunk_end_log = cs[:, :, :, -1:]
    to_end = torch.exp((chunk_end_log - cs).clamp(max=0.0)) * dtc
    kw = kc * to_end.unsqueeze(-1)
    delta_s = torch.einsum("bhnjd,bhnje->bhnde", kw, vc)
    delta_z = kw.sum(dim=3)
    chunk_decay = torch.exp(chunk_end_log.squeeze(-1).clamp(max=0.0))

    prev_s_list = []
    prev_z_list = []
    cur_s = torch.zeros(bsz, n_heads, head_dim, head_dim, device=q.device, dtype=torch.float32)
    cur_z = torch.zeros(bsz, n_heads, head_dim, device=q.device, dtype=torch.float32)
    for m in range(num_chunks):
        prev_s_list.append(cur_s)
        prev_z_list.append(cur_z)
        phi_m = chunk_decay[:, :, m]
        cur_s = phi_m.unsqueeze(-1).unsqueeze(-1) * cur_s + delta_s[:, :, m]
        cur_z = phi_m.unsqueeze(-1) * cur_z + delta_z[:, :, m]

    prev_s = torch.stack(prev_s_list, dim=2)
    prev_z = torch.stack(prev_z_list, dim=2)
    from_start = torch.exp(cs.clamp(max=0.0))

    y_cross = torch.einsum("bhnid,bhnde->bhnie", qc, prev_s) * from_start.unsqueeze(-1)
    z_cross = torch.einsum("bhnid,bhnd->bhni", qc, prev_z) * from_start

    y_all = (y_intra + y_cross).reshape(bsz, n_heads, padded_len, head_dim)[:, :, :seq_len, :]
    z_all = (z_intra + z_cross).reshape(bsz, n_heads, padded_len)[:, :, :seq_len]
    return y_all.to(orig_dtype), z_all.to(orig_dtype)


def sequential_causal_ssd_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_a: torch.Tensor,
    dt: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, n_heads, seq_len, head_dim = q.shape
    qf = q.float()
    kf = k.float()
    vf = v.float()
    af = torch.exp(log_a.float())
    dtf = dt.float()

    s = torch.zeros(bsz, n_heads, head_dim, head_dim, device=q.device, dtype=torch.float32)
    z = torch.zeros(bsz, n_heads, head_dim, device=q.device, dtype=torch.float32)
    ys = []
    zs = []
    for t in range(seq_len):
        a_t = af[:, :, t]
        dt_t = dtf[:, :, t]
        kt = kf[:, :, t]
        vt = vf[:, :, t]
        s = a_t.unsqueeze(-1).unsqueeze(-1) * s + dt_t.unsqueeze(-1).unsqueeze(-1) * torch.einsum("bhd,bhe->bhde", kt, vt)
        z = a_t.unsqueeze(-1) * z + dt_t.unsqueeze(-1) * kt
        qt = qf[:, :, t]
        ys.append(torch.einsum("bhd,bhde->bhe", qt, s))
        zs.append((qt * z).sum(dim=-1))
    return torch.stack(ys, dim=2).to(q.dtype), torch.stack(zs, dim=2).to(q.dtype)


def reverse_valid_sequence(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    bsz, seq_len, dim = x.shape
    lengths = mask.long().sum(dim=1).clamp(min=1)
    pos = torch.arange(seq_len, device=x.device).unsqueeze(0)
    rev_idx = torch.where(pos < lengths.unsqueeze(1), lengths.unsqueeze(1) - 1 - pos, pos)
    return torch.gather(x, 1, rev_idx.unsqueeze(-1).expand(-1, -1, dim))


def reverse_valid_4d(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    bsz, n_heads, seq_len, dim = x.shape
    flat = x.permute(0, 2, 1, 3).reshape(bsz, seq_len, n_heads * dim)
    rev = reverse_valid_sequence(flat, mask)
    return rev.reshape(bsz, seq_len, n_heads, dim).permute(0, 2, 1, 3)


def reverse_valid_3d(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    bsz, n_heads, seq_len = x.shape
    flat = x.permute(0, 2, 1)
    rev = reverse_valid_sequence(flat, mask)
    return rev.permute(0, 2, 1)


class BiMamba2SSDHeadGroup(nn.Module):
    def __init__(self, hidden_size: int, num_ssm_heads: int, head_dim: int, chunk_size: int = 64) -> None:
        super().__init__()
        self.num_ssm_heads = num_ssm_heads
        self.head_dim = head_dim
        self.chunk_size = chunk_size
        self.q_scale = nn.Parameter(torch.full((1, num_ssm_heads, 1, 1), 1.0 / math.sqrt(float(head_dim))))
        self.k_scale = nn.Parameter(torch.full((1, num_ssm_heads, 1, 1), 1.0 / math.sqrt(float(head_dim))))
        self.gate_proj = nn.Linear(hidden_size, num_ssm_heads * 5)
        nn.init.zeros_(self.gate_proj.weight)
        with torch.no_grad():
            bias = torch.zeros(num_ssm_heads * 5)
            bias[0:num_ssm_heads] = 2.5
            bias[num_ssm_heads : 2 * num_ssm_heads] = 2.5
            bias[2 * num_ssm_heads : 3 * num_ssm_heads] = 0.5
            bias[3 * num_ssm_heads : 4 * num_ssm_heads] = 0.5
            bias[4 * num_ssm_heads : 5 * num_ssm_heads] = 0.0
            self.gate_proj.bias.copy_(bias)
        self.d_skip = nn.Parameter(torch.full((1, num_ssm_heads, 1, head_dim), 0.1))
        self.local_conv = nn.Conv1d(
            num_ssm_heads * head_dim,
            num_ssm_heads * head_dim,
            kernel_size=3,
            padding=1,
            groups=num_ssm_heads * head_dim,
            bias=False,
        )
        with torch.no_grad():
            self.local_conv.weight.zero_()
            self.local_conv.weight[:, 0, 1] = 1.0

    def forward(
        self,
        hidden_states: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_s, seq_len, d_h = q.shape
        m_f = token_mask.to(dtype=q.dtype)
        m_3d = m_f.unsqueeze(1)
        m_4d = m_3d.unsqueeze(-1)

        gates = self.gate_proj(hidden_states).view(bsz, seq_len, 5, n_s).permute(0, 3, 1, 2)
        log_a_fwd = F.logsigmoid(gates[:, :, :, 0].float()).clamp(min=-8.0) * m_3d.float()
        log_a_bwd = F.logsigmoid(gates[:, :, :, 1].float()).clamp(min=-8.0) * m_3d.float()
        dt_fwd = F.softplus(gates[:, :, :, 2].float()).clamp(max=10.0) * m_3d.float()
        dt_bwd = F.softplus(gates[:, :, :, 3].float()).clamp(max=10.0) * m_3d.float()
        dir_gate = torch.sigmoid(gates[:, :, :, 4]).unsqueeze(-1)

        q_pos = positive_kernel_feature(q, self.q_scale)
        k_pos = positive_kernel_feature(k, self.k_scale) * m_4d
        v_masked = v * m_4d

        v_conv = self.local_conv(
            v_masked.permute(0, 1, 3, 2).reshape(bsz, n_s * d_h, seq_len)
        ).reshape(bsz, n_s, d_h, seq_len).permute(0, 1, 3, 2) * m_4d

        y_fwd_num, z_fwd = chunked_causal_ssd_scan(q_pos, k_pos, v_conv, log_a_fwd, dt_fwd, self.chunk_size)
        y_fwd = y_fwd_num / (z_fwd.unsqueeze(-1) + 1e-4)

        q_rev = reverse_valid_4d(q_pos, token_mask)
        k_rev = reverse_valid_4d(k_pos, token_mask)
        v_rev = reverse_valid_4d(v_conv, token_mask)
        la_bwd_rev = reverse_valid_3d(log_a_bwd, token_mask)
        dt_bwd_rev = reverse_valid_3d(dt_bwd, token_mask)

        y_bwd_num_rev, z_bwd_rev = chunked_causal_ssd_scan(
            q_rev, k_rev, v_rev, la_bwd_rev, dt_bwd_rev, self.chunk_size
        )
        y_bwd_rev = y_bwd_num_rev / (z_bwd_rev.unsqueeze(-1) + 1e-4)
        y_bwd = reverse_valid_4d(y_bwd_rev, token_mask)

        out = dir_gate * y_fwd + (1.0 - dir_gate) * y_bwd + self.d_skip * v_masked
        return out * m_4d


class HybridBertSelfAttention(nn.Module):
    def __init__(
        self,
        orig_self_attn: nn.Module,
        hidden_size: int,
        num_heads: int,
        kept_attn_heads: Sequence[int],
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        self.num_attention_heads = num_heads
        self.attention_head_size = hidden_size // num_heads
        self.all_head_size = num_heads * self.attention_head_size

        self.query = copy.deepcopy(orig_self_attn.query)
        self.key = copy.deepcopy(orig_self_attn.key)
        self.value = copy.deepcopy(orig_self_attn.value)
        self.dropout = copy.deepcopy(orig_self_attn.dropout)

        kept_sorted = sorted(set(int(h) for h in kept_attn_heads))
        ssm_sorted = [h for h in range(num_heads) if h not in kept_sorted]
        self.kept_heads = kept_sorted
        self.ssm_heads = ssm_sorted

        self.register_buffer("kept_idx", torch.tensor(kept_sorted, dtype=torch.long), persistent=False)
        self.register_buffer("ssm_idx", torch.tensor(ssm_sorted, dtype=torch.long), persistent=False)

        if len(ssm_sorted) > 0:
            self.ssm_group: Optional[BiMamba2SSDHeadGroup] = BiMamba2SSDHeadGroup(
                hidden_size=hidden_size,
                num_ssm_heads=len(ssm_sorted),
                head_dim=self.attention_head_size,
                chunk_size=chunk_size,
            )
        else:
            self.ssm_group = None

        self.ablate_head_idx: Optional[int] = None
        self.record_context: bool = False
        self.last_context: Optional[torch.Tensor] = None

    def set_ssm_only_trainable(self) -> None:
        for p in self.parameters():
            p.requires_grad = False
        if self.ssm_group is not None:
            for p in self.ssm_group.parameters():
                p.requires_grad = True
        if len(self.ssm_heads) > 0:
            self.query.weight.requires_grad = True
            self.query.bias.requires_grad = True
            self.key.weight.requires_grad = True
            self.key.bias.requires_grad = True
            self.value.weight.requires_grad = True
            self.value.bias.requires_grad = True

    def zero_kept_head_qkv_grads(self) -> None:
        if len(self.kept_heads) == 0:
            return
        d_h = self.attention_head_size
        for lin in (self.query, self.key, self.value):
            if lin.weight.grad is not None:
                for h in self.kept_heads:
                    lin.weight.grad[h * d_h : (h + 1) * d_h].zero_()
            if lin.bias is not None and lin.bias.grad is not None:
                for h in self.kept_heads:
                    lin.bias.grad[h * d_h : (h + 1) * d_h].zero_()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *args,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, seq_len, _ = hidden_states.shape
        n_h = self.num_attention_heads
        d_h = self.attention_head_size

        q = self.query(hidden_states).view(bsz, seq_len, n_h, d_h).transpose(1, 2)
        k = self.key(hidden_states).view(bsz, seq_len, n_h, d_h).transpose(1, 2)
        v = self.value(hidden_states).view(bsz, seq_len, n_h, d_h).transpose(1, 2)

        if attention_mask is not None:
            if attention_mask.ndim == 4:
                token_mask = (attention_mask[:, 0, 0, :] >= -1.0).to(dtype=torch.long)
                attn_bias = attention_mask
            else:
                token_mask = attention_mask.to(dtype=torch.long)
                attn_bias = (1.0 - attention_mask[:, None, None, :].to(q.dtype)) * (-10000.0)
        else:
            token_mask = torch.ones(bsz, seq_len, device=hidden_states.device, dtype=torch.long)
            attn_bias = None

        context_heads = torch.empty(bsz, n_h, seq_len, d_h, device=hidden_states.device, dtype=q.dtype)

        if len(self.kept_heads) > 0:
            idx = self.kept_idx.to(device=hidden_states.device)
            qk = q.index_select(1, idx)
            kk = k.index_select(1, idx)
            vk = v.index_select(1, idx)
            out_attn = F.scaled_dot_product_attention(
                qk,
                kk,
                vk,
                attn_mask=attn_bias,
                dropout_p=self.dropout.p if self.training else 0.0,
            )
            context_heads.index_copy_(1, idx, out_attn.to(dtype=context_heads.dtype))

        if self.ssm_group is not None and len(self.ssm_heads) > 0:
            idx = self.ssm_idx.to(device=hidden_states.device)
            qs = q.index_select(1, idx)
            ks = k.index_select(1, idx)
            vs = v.index_select(1, idx)
            out_ssm = self.ssm_group(hidden_states, qs, ks, vs, token_mask)
            context_heads.index_copy_(1, idx, out_ssm.to(dtype=context_heads.dtype))

        if self.ablate_head_idx is not None:
            ah = self.ablate_head_idx
            m_f = token_mask.to(dtype=v.dtype).unsqueeze(-1)
            v_h = v[:, ah, :, :] * m_f
            denom = m_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            v_mean = (v_h.sum(dim=1, keepdim=True) / denom).expand(-1, seq_len, -1)
            context_heads[:, ah, :, :] = v_mean

        context = context_heads.transpose(1, 2).contiguous().view(bsz, seq_len, self.all_head_size)
        if self.record_context:
            self.last_context = context
        return (context, None)


class HybridBertRetrievalModel(nn.Module):
    def __init__(
        self,
        teacher_bert: nn.Module,
        kept_heads_by_layer: Dict[int, List[int]],
        chunk_size: int = 64,
        multivec_landmarks: int = 0,
        proj_dim: int = 128,
    ) -> None:
        super().__init__()
        self.bert = copy.deepcopy(teacher_bert)
        self.hidden_size = int(self.bert.config.hidden_size)
        self.num_layers = int(self.bert.config.num_hidden_layers)
        self.num_heads = int(self.bert.config.num_attention_heads)
        self.multivec_landmarks = multivec_landmarks
        self.proj_dim = proj_dim

        self.hybrid_layers: List[HybridBertSelfAttention] = []
        for layer_idx, layer in enumerate(self.bert.encoder.layer):
            kept = kept_heads_by_layer.get(layer_idx, [])
            hybrid_sa = HybridBertSelfAttention(
                orig_self_attn=layer.attention.self,
                hidden_size=self.hidden_size,
                num_heads=self.num_heads,
                kept_attn_heads=kept,
                chunk_size=chunk_size,
            )
            layer.attention.self = hybrid_sa
            self.hybrid_layers.append(hybrid_sa)

        if multivec_landmarks > 0:
            self.shared_proj: Optional[SharedMetricProjection] = SharedMetricProjection(
                hidden_size=self.hidden_size,
                proj_dim=proj_dim,
            )
            self.telescoping_head: Optional[TelescopingSSMHead] = TelescopingSSMHead(
                hidden_size=self.hidden_size,
                shared_proj=self.shared_proj,
                proj_dim=proj_dim,
                num_landmarks=multivec_landmarks,
                use_telescoping=True,
                adaptive_partition=True,
                bidirectional_scan=True,
                use_energy_weighting=True,
            )
        else:
            self.shared_proj = None
            self.telescoping_head = None

    def set_record_contexts(self, enabled: bool) -> None:
        for h_layer in self.hybrid_layers:
            h_layer.record_context = enabled
            if not enabled:
                h_layer.last_context = None

    def get_recorded_contexts(self) -> List[torch.Tensor]:
        return [h.last_context for h in self.hybrid_layers if h.last_context is not None]

    def set_stage1_trainable(self) -> None:
        for p in self.parameters():
            p.requires_grad = False
        for h_layer in self.hybrid_layers:
            h_layer.set_ssm_only_trainable()

    def set_stage2_trainable(self) -> None:
        for p in self.parameters():
            p.requires_grad = True

    def zero_stage1_kept_grads(self) -> None:
        for h_layer in self.hybrid_layers:
            h_layer.zero_kept_head_qkv_grads()

    def count_kept_heads(self) -> Tuple[int, int]:
        kept = sum(len(h.kept_heads) for h in self.hybrid_layers)
        total = self.num_layers * self.num_heads
        return kept, total

    def encode_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        return out.last_hidden_state

    def encode_single(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encode_hidden(input_ids, attention_mask, token_type_ids)
        cls_emb = F.normalize(hidden[:, 0, :], p=2, dim=-1)
        return cls_emb, hidden

    def encode_multivec_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encode_hidden(input_ids, attention_mask, token_type_ids)
        if self.shared_proj is not None:
            tok = F.normalize(self.shared_proj(hidden), p=2, dim=-1)
        else:
            tok = F.normalize(hidden, p=2, dim=-1)
        return tok, attention_mask.to(dtype=torch.bool)

    def encode_multivec_landmarks(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        hidden = self.encode_hidden(input_ids, attention_mask, token_type_ids)
        anchor_cls = F.normalize(hidden[:, 0, :], p=2, dim=-1)
        assert self.telescoping_head is not None and self.shared_proj is not None
        tout: TelescopingOutput = self.telescoping_head(hidden, attention_mask)
        anchor_proj = F.normalize(self.shared_proj(hidden[:, 0, :]), p=2, dim=-1)
        return {
            "anchor": anchor_cls,
            "anchor_proj": anchor_proj,
            "landmarks": tout.landmarks,
            "landmark_mask": tout.landmark_mask,
            "hidden": hidden,
        }


def build_head_selection(
    scores: List[Tuple[int, int, float]],
    num_layers: int,
    num_heads: int,
    budget: int,
    mode: str,
    seed: int = 42,
) -> Dict[int, List[int]]:
    kept: Dict[int, List[int]] = {l: [] for l in range(num_layers)}
    if budget <= 0:
        return kept
    total = num_layers * num_heads
    if budget >= total:
        return {l: list(range(num_heads)) for l in range(num_layers)}

    ordered = sorted(scores, key=lambda x: (-x[2], x[0], x[1]))
    if mode == "ga_top":
        chosen = [(l, h) for l, h, _ in ordered[:budget]]
    elif mode == "ga_bottom":
        chosen = [(l, h) for l, h, _ in ordered[-budget:]]
    elif mode == "random":
        g = torch.Generator()
        g.manual_seed(seed)
        all_pairs = [(l, h) for l in range(num_layers) for h in range(num_heads)]
        perm = torch.randperm(len(all_pairs), generator=g).tolist()
        chosen = [all_pairs[i] for i in perm[:budget]]
    elif mode == "uniform_last_layer":
        chosen = []
        n_full_layers = budget // num_heads
        rem = budget % num_heads
        for idx in range(n_full_layers):
            layer_i = num_layers - 1 - idx
            for h in range(num_heads):
                chosen.append((layer_i, h))
        if rem > 0:
            layer_i = max(0, num_layers - 1 - n_full_layers)
            for h in range(rem):
                chosen.append((layer_i, h))
    else:
        raise ValueError(f"Unknown head selection mode: {mode}")

    for l, h in chosen:
        kept[l].append(h)
    for l in kept:
        kept[l].sort()
    return kept

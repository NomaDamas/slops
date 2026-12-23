from dataclasses import dataclass, asdict
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, Mamba2Config, Mamba2Model
from transformers.masking_utils import create_recurrent_attention_mask

from quasar.telescoping import SharedMetricProjection, TelescopingSSMHead
from quasar.scoring import quasar_score_matrix, orthogonal_diversity_loss


@dataclass
class QuaSARConfig:
    backbone_name: str = "/data2/jeffrey/mamba2_130m_local"
    variant: str = "quasar"
    proj_dim: int = 256
    num_landmarks: int = 16
    bidirectional: bool = True
    use_feedthrough_skip: bool = True
    use_telescoping: bool = True
    adaptive_partition: bool = True
    use_energy_weighting: bool = True
    alpha_global: float = 0.20
    alpha_maxsim: float = 0.55
    alpha_qcsr: float = 0.25
    qcsr_tau: float = 0.08
    temperature: float = 0.05
    lambda_anchor: float = 0.25
    lambda_orth: float = 0.50
    unfreeze_last_n_layers: int = 2
    gradient_checkpointing: bool = False

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class DocumentRepresentation:
    global_anchor: torch.Tensor
    landmarks: torch.Tensor
    landmark_mask: torch.Tensor
    innovation_energy: Optional[torch.Tensor] = None


@dataclass
class QueryRepresentation:
    global_vec: torch.Tensor
    token_vecs: torch.Tensor
    token_mask: torch.Tensor


def reverse_valid_tokens(tensor: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    bsz, seq_len = attention_mask.shape
    lengths = attention_mask.long().sum(dim=1)
    out = tensor.clone()
    for b in range(bsz):
        valid_len = int(lengths[b].item())
        if valid_len > 1:
            out[b, :valid_len] = torch.flip(tensor[b, :valid_len], dims=[0])
    return out


class QuasiseparableMambaBackbone(nn.Module):
    def __init__(
        self,
        backbone_name: str,
        bidirectional: bool = True,
        use_feedthrough_skip: bool = True,
        unfreeze_last_n_layers: int = 4,
        gradient_checkpointing: bool = False,
        from_scratch_config: Optional[Mamba2Config] = None,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.use_feedthrough_skip = use_feedthrough_skip
        if from_scratch_config is not None:
            self.backbone = Mamba2Model(from_scratch_config)
        else:
            self.backbone = AutoModel.from_pretrained(backbone_name, use_kernels=False)
        if hasattr(self.backbone, "set_use_kernels"):
            self.backbone.set_use_kernels(False)
        if hasattr(self.backbone, "kernels_mode"):
            try:
                self.backbone.kernels_mode = None
            except Exception:
                pass

        self.hidden_size = int(self.backbone.config.hidden_size)
        self.unfreeze_last_n_layers = unfreeze_last_n_layers
        self._configure_trainable_layers(unfreeze_last_n_layers)
        if gradient_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(self.backbone, "enable_input_require_grads"):
                self.backbone.enable_input_require_grads()

        if self.bidirectional:
            self.bwd_in_adapter = nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size // 4),
                nn.SiLU(),
                nn.Linear(self.hidden_size // 4, self.hidden_size),
            )
            nn.init.zeros_(self.bwd_in_adapter[2].weight)
            nn.init.zeros_(self.bwd_in_adapter[2].bias)
            self.bi_gate = nn.Linear(self.hidden_size * 2, self.hidden_size)
            nn.init.zeros_(self.bi_gate.weight)
            nn.init.zeros_(self.bi_gate.bias)
            self.bi_norm = nn.LayerNorm(self.hidden_size)

        if self.use_feedthrough_skip:
            self.emb_norm = nn.LayerNorm(self.hidden_size)
            self.ctx_norm = nn.LayerNorm(self.hidden_size)
            self.feedthrough_gate = nn.Parameter(torch.tensor(0.5))
            self.fuse_norm = nn.LayerNorm(self.hidden_size)

    def _configure_trainable_layers(self, unfreeze_last_n_layers: int) -> None:
        if unfreeze_last_n_layers < 0:
            return
        for param in self.backbone.parameters():
            param.requires_grad = False
        layers = getattr(self.backbone, "layers", None)
        if layers is not None and unfreeze_last_n_layers > 0:
            for layer in layers[-unfreeze_last_n_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True
        norm_f = getattr(self.backbone, "norm_f", None)
        if norm_f is not None:
            for param in norm_f.parameters():
                param.requires_grad = True

    def _run_backbone_single(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        layers = getattr(self.backbone, "layers", None)
        with torch.no_grad():
            emb_out = self.backbone.embeddings(input_ids)
        if layers is None or self.unfreeze_last_n_layers < 0 or self.unfreeze_last_n_layers >= len(layers):
            out = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).last_hidden_state
            return out, emb_out

        split_idx = len(layers) - self.unfreeze_last_n_layers
        with torch.no_grad():
            hidden_states = emb_out
            rec_mask = create_recurrent_attention_mask(
                config=self.backbone.config,
                inputs_embeds=hidden_states,
                attention_mask=attention_mask,
                cache=None,
            )
            for layer in layers[:split_idx]:
                hidden_states = layer(hidden_states, cache=None, attention_mask=rec_mask)

        hidden_states = hidden_states.detach()
        for layer in layers[split_idx:]:
            hidden_states = layer(hidden_states, cache=None, attention_mask=rec_mask)
        return self.backbone.norm_f(hidden_states), emb_out

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        fwd_out, emb_out = self._run_backbone_single(input_ids, attention_mask)

        if self.bidirectional:
            rev_ids = reverse_valid_tokens(input_ids, attention_mask)
            bwd_raw, _ = self._run_backbone_single(rev_ids, attention_mask)
            bwd_aligned = reverse_valid_tokens(bwd_raw, attention_mask)
            bwd_adapted = bwd_aligned + self.bwd_in_adapter(
                bwd_aligned.to(self.bi_gate.weight.dtype)
            ).to(bwd_aligned.dtype)

            fused_in = torch.cat([fwd_out, bwd_adapted], dim=-1).to(self.bi_gate.weight.dtype)
            gate = torch.sigmoid(self.bi_gate(fused_in))
            ctx_out = self.bi_norm(gate * fwd_out.to(gate.dtype) + (1.0 - gate) * bwd_adapted.to(gate.dtype))
        else:
            ctx_out = fwd_out

        if self.use_feedthrough_skip:
            alpha = torch.sigmoid(self.feedthrough_gate)
            e_n = self.emb_norm(emb_out.to(self.emb_norm.weight.dtype))
            c_n = self.ctx_norm(ctx_out.to(self.ctx_norm.weight.dtype))
            return self.fuse_norm(alpha * e_n + (1.0 - alpha) * c_n)
        return ctx_out


class QuaSARRetriever(nn.Module):
    def __init__(
        self,
        config: QuaSARConfig,
        from_scratch_config: Optional[Mamba2Config] = None,
    ):
        super().__init__()
        self.config = config
        self.encoder = QuasiseparableMambaBackbone(
            backbone_name=config.backbone_name,
            bidirectional=config.bidirectional,
            use_feedthrough_skip=config.use_feedthrough_skip,
            unfreeze_last_n_layers=config.unfreeze_last_n_layers,
            gradient_checkpointing=config.gradient_checkpointing,
            from_scratch_config=from_scratch_config,
        )
        d_model = self.encoder.hidden_size
        self.proj_dim = config.proj_dim
        self.shared_proj = SharedMetricProjection(d_model, config.proj_dim)

        if config.variant in ("mamba_last", "mamba_mean", "bimamba_mean"):
            self.doc_head = None
            self.query_salience = None
        else:
            self.doc_head = TelescopingSSMHead(
                hidden_size=d_model,
                shared_proj=self.shared_proj,
                proj_dim=config.proj_dim,
                num_landmarks=config.num_landmarks,
                use_telescoping=config.use_telescoping,
                adaptive_partition=config.adaptive_partition,
                bidirectional_scan=config.bidirectional,
                use_energy_weighting=config.use_energy_weighting,
            )
            self.query_salience = nn.Linear(d_model, 1)
            nn.init.zeros_(self.query_salience.weight)
            nn.init.zeros_(self.query_salience.bias)

    def _pool_single(
        self,
        hidden: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        tok_proj = self.shared_proj(hidden).to(torch.float32)
        valid = attention_mask.to(torch.float32)
        if self.config.variant == "mamba_last":
            lengths = attention_mask.long().sum(dim=1).clamp_min(1) - 1
            batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
            pooled = tok_proj[batch_idx, lengths]
        else:
            pooled = (tok_proj * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        return F.normalize(pooled, p=2, dim=-1)

    def encode_documents(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> DocumentRepresentation:
        hidden = self.encoder(input_ids, attention_mask)
        if self.doc_head is None:
            vec = self._pool_single(hidden, attention_mask)
            return DocumentRepresentation(
                global_anchor=vec,
                landmarks=vec.unsqueeze(1),
                landmark_mask=torch.ones(vec.shape[0], 1, device=vec.device, dtype=torch.bool),
                innovation_energy=None,
            )
        t_out = self.doc_head(hidden.to(self.doc_head.in_norm.weight.dtype), attention_mask)
        return DocumentRepresentation(
            global_anchor=t_out.global_anchor,
            landmarks=t_out.landmarks,
            landmark_mask=t_out.landmark_mask,
            innovation_energy=t_out.innovation_energy,
        )

    def encode_queries(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> QueryRepresentation:
        hidden = self.encoder(input_ids, attention_mask)
        if self.doc_head is None:
            vec = self._pool_single(hidden, attention_mask)
            return QueryRepresentation(
                global_vec=vec,
                token_vecs=vec.unsqueeze(1),
                token_mask=torch.ones(vec.shape[0], 1, device=vec.device, dtype=torch.bool),
            )
        valid = attention_mask.bool()
        tok_proj = self.shared_proj(hidden).to(torch.float32)
        tok_vecs = F.normalize(tok_proj, p=2, dim=-1) * valid.unsqueeze(-1).to(torch.float32)

        sal = F.softplus(self.query_salience(hidden.to(self.query_salience.weight.dtype)).squeeze(-1).to(torch.float32))
        sal = (sal + 0.05) * valid.to(torch.float32)
        sal_w = sal / sal.sum(dim=1, keepdim=True).clamp_min(1e-6)
        q_glob = F.normalize(torch.sum(tok_proj * sal_w.unsqueeze(-1), dim=1), p=2, dim=-1)
        return QueryRepresentation(
            global_vec=q_glob,
            token_vecs=tok_vecs,
            token_mask=valid,
        )

    def score_matrix(
        self,
        q_repr: QueryRepresentation,
        d_repr: DocumentRepresentation,
    ) -> torch.Tensor:
        if self.doc_head is None:
            return q_repr.global_vec @ d_repr.global_anchor.T
        return quasar_score_matrix(
            query_global=q_repr.global_vec,
            query_tokens=q_repr.token_vecs,
            query_mask=q_repr.token_mask,
            doc_global=d_repr.global_anchor,
            doc_landmarks=d_repr.landmarks,
            doc_landmark_mask=d_repr.landmark_mask,
            alpha_global=self.config.alpha_global,
            alpha_maxsim=self.config.alpha_maxsim,
            alpha_qcsr=self.config.alpha_qcsr,
            qcsr_tau=self.config.qcsr_tau,
        )

    def compute_loss_with_queue(
        self,
        q_ids: torch.Tensor,
        q_mask: torch.Tensor,
        d_ids: torch.Tensor,
        d_mask: torch.Tensor,
        neg_queue: Optional[DocumentRepresentation] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float], DocumentRepresentation]:
        q_repr = self.encode_queries(q_ids, q_mask)
        d_repr = self.encode_documents(d_ids, d_mask)

        if neg_queue is not None and neg_queue.global_anchor.shape[0] > 0:
            cat_docs = DocumentRepresentation(
                global_anchor=torch.cat([d_repr.global_anchor, neg_queue.global_anchor], dim=0),
                landmarks=torch.cat([d_repr.landmarks, neg_queue.landmarks], dim=0),
                landmark_mask=torch.cat([d_repr.landmark_mask, neg_queue.landmark_mask], dim=0),
            )
        else:
            cat_docs = d_repr

        scores = self.score_matrix(q_repr, cat_docs)
        labels = torch.arange(q_ids.shape[0], device=scores.device)
        loss_main = F.cross_entropy(scores / self.config.temperature, labels)

        loss_anchor = scores.new_tensor(0.0)
        loss_orth = scores.new_tensor(0.0)
        if self.doc_head is not None:
            if self.config.lambda_anchor > 0.0:
                anchor_scores = q_repr.global_vec @ cat_docs.global_anchor.T
                loss_anchor = F.cross_entropy(anchor_scores / self.config.temperature, labels)
            if self.config.lambda_orth > 0.0:
                loss_orth = orthogonal_diversity_loss(d_repr.landmarks, d_repr.landmark_mask)

        total = (
            loss_main
            + self.config.lambda_anchor * loss_anchor
            + self.config.lambda_orth * loss_orth
        )
        stats = {
            "loss_total": float(total.detach().item()),
            "loss_main": float(loss_main.detach().item()),
            "loss_anchor": float(loss_anchor.detach().item()),
            "loss_orth": float(loss_orth.detach().item()),
        }
        detached_docs = DocumentRepresentation(
            global_anchor=d_repr.global_anchor.detach(),
            landmarks=d_repr.landmarks.detach(),
            landmark_mask=d_repr.landmark_mask.detach(),
        )
        return total, stats, detached_docs

    def compute_loss(
        self,
        q_ids: torch.Tensor,
        q_mask: torch.Tensor,
        d_ids: torch.Tensor,
        d_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total, stats, _ = self.compute_loss_with_queue(q_ids, q_mask, d_ids, d_mask, None)
        return total, stats


def build_model(
    variant: str,
    backbone_name: str = "/data2/jeffrey/mamba2_130m_local",
    num_landmarks: int = 16,
    proj_dim: int = 256,
    unfreeze_last_n_layers: int = 4,
    gradient_checkpointing: bool = False,
    from_scratch_config: Optional[Mamba2Config] = None,
) -> QuaSARRetriever:
    presets = {
        "mamba_last": dict(
            bidirectional=False,
            use_feedthrough_skip=False,
            use_telescoping=False,
            adaptive_partition=False,
            use_energy_weighting=False,
            alpha_global=1.0,
            alpha_maxsim=0.0,
            alpha_qcsr=0.0,
            lambda_anchor=0.0,
            lambda_orth=0.0,
            num_landmarks=1,
        ),
        "mamba_mean": dict(
            bidirectional=False,
            use_feedthrough_skip=True,
            use_telescoping=False,
            adaptive_partition=False,
            use_energy_weighting=False,
            alpha_global=1.0,
            alpha_maxsim=0.0,
            alpha_qcsr=0.0,
            lambda_anchor=0.0,
            lambda_orth=0.0,
            num_landmarks=1,
        ),
        "bimamba_mean": dict(
            bidirectional=True,
            use_feedthrough_skip=True,
            use_telescoping=False,
            adaptive_partition=False,
            use_energy_weighting=False,
            alpha_global=1.0,
            alpha_maxsim=0.0,
            alpha_qcsr=0.0,
            lambda_anchor=0.0,
            lambda_orth=0.0,
            num_landmarks=1,
        ),
        "mamba_latechunk": dict(
            bidirectional=True,
            use_feedthrough_skip=True,
            use_telescoping=False,
            adaptive_partition=False,
            use_energy_weighting=False,
            alpha_global=0.0,
            alpha_maxsim=1.0,
            alpha_qcsr=0.0,
            lambda_anchor=0.0,
            lambda_orth=0.0,
            num_landmarks=num_landmarks,
        ),
        "quasar": dict(
            bidirectional=True,
            use_feedthrough_skip=True,
            use_telescoping=True,
            adaptive_partition=True,
            use_energy_weighting=True,
            alpha_global=0.20,
            alpha_maxsim=0.55,
            alpha_qcsr=0.25,
            lambda_anchor=0.25,
            lambda_orth=0.50,
            num_landmarks=num_landmarks,
        ),
        "quasar_no_bi": dict(
            bidirectional=False,
            use_feedthrough_skip=True,
            use_telescoping=True,
            adaptive_partition=True,
            use_energy_weighting=True,
            alpha_global=0.20,
            alpha_maxsim=0.55,
            alpha_qcsr=0.25,
            lambda_anchor=0.25,
            lambda_orth=0.50,
            num_landmarks=num_landmarks,
        ),
        "quasar_no_telescoping": dict(
            bidirectional=True,
            use_feedthrough_skip=True,
            use_telescoping=False,
            adaptive_partition=True,
            use_energy_weighting=True,
            alpha_global=0.20,
            alpha_maxsim=0.55,
            alpha_qcsr=0.25,
            lambda_anchor=0.25,
            lambda_orth=0.50,
            num_landmarks=num_landmarks,
        ),
        "quasar_no_adaptive": dict(
            bidirectional=True,
            use_feedthrough_skip=True,
            use_telescoping=True,
            adaptive_partition=False,
            use_energy_weighting=True,
            alpha_global=0.20,
            alpha_maxsim=0.55,
            alpha_qcsr=0.25,
            lambda_anchor=0.25,
            lambda_orth=0.50,
            num_landmarks=num_landmarks,
        ),
        "quasar_no_qcsr": dict(
            bidirectional=True,
            use_feedthrough_skip=True,
            use_telescoping=True,
            adaptive_partition=True,
            use_energy_weighting=True,
            alpha_global=0.20,
            alpha_maxsim=0.80,
            alpha_qcsr=0.0,
            lambda_anchor=0.25,
            lambda_orth=0.50,
            num_landmarks=num_landmarks,
        ),
        "quasar_no_orth": dict(
            bidirectional=True,
            use_feedthrough_skip=True,
            use_telescoping=True,
            adaptive_partition=True,
            use_energy_weighting=True,
            alpha_global=0.20,
            alpha_maxsim=0.55,
            alpha_qcsr=0.25,
            lambda_anchor=0.25,
            lambda_orth=0.0,
            num_landmarks=num_landmarks,
        ),
        "quasar_no_skip": dict(
            bidirectional=True,
            use_feedthrough_skip=False,
            use_telescoping=True,
            adaptive_partition=True,
            use_energy_weighting=True,
            alpha_global=0.20,
            alpha_maxsim=0.55,
            alpha_qcsr=0.25,
            lambda_anchor=0.25,
            lambda_orth=0.50,
            num_landmarks=num_landmarks,
        ),
    }
    if variant not in presets:
        raise ValueError(f"Unknown variant: {variant}")
    cfg = QuaSARConfig(
        backbone_name=backbone_name,
        variant=variant,
        proj_dim=proj_dim,
        unfreeze_last_n_layers=unfreeze_last_n_layers,
        gradient_checkpointing=gradient_checkpointing,
        **presets[variant],
    )
    return QuaSARRetriever(cfg, from_scratch_config=from_scratch_config)

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
import time
from typing import Any, Sequence

from huggingface_hub import hf_hub_download
import numpy as np
from safetensors.torch import load_file
from scipy.stats import binomtest
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_COLBERT_MODEL = "lightonai/GTE-ModernColBERT-v1"
DEFAULT_CROSS_ENCODER_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_BIENCODER_MODEL = "BAAI/bge-small-en-v1.5"

MODE_D1_POSITIVE = "D1_POSITIVE"
MODE_D2_GLOBAL_EXCLUSION = "D2_GLOBAL_EXCLUSION"
MODE_D3_ASYMMETRIC_ORDER = "D3_ASYMMETRIC_ORDER"
MODE_D4_SCOPED_NEGATION = "D4_SCOPED_NEGATION"

DELIMITER_CHARS: frozenset[str] = frozenset(".,;:!?()")

CLAUSE_BOUNDARY_WORDS: frozenset[str] = frozenset(
    {
        "but",
        "although",
        "though",
        "however",
        "yet",
        "whereas",
        "while",
        "despite",
        "instead",
    }
)

NEGATION_CUE_WORDS: frozenset[str] = frozenset(
    {
        "not",
        "no",
        "never",
        "none",
        "nobody",
        "nothing",
        "nowhere",
        "neither",
        "nor",
        "without",
        "cannot",
        "rarely",
        "seldom",
        "hardly",
        "scarcely",
        "barely",
        "unlike",
        "except",
        "excluding",
        "exclude",
        "excludes",
        "excluded",
        "unable",
    }
)

CONTRACTION_NEG_STEMS: frozenset[str] = frozenset(
    {
        "didn",
        "doesn",
        "don",
        "can",
        "isn",
        "wasn",
        "won",
        "wouldn",
        "couldn",
        "shouldn",
        "haven",
        "hasn",
        "hadn",
        "aren",
        "weren",
        "ain",
        "n",
        "ren",
    }
)

CONTENT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "am",
        "do",
        "does",
        "did",
        "done",
        "have",
        "has",
        "had",
        "can",
        "could",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
        "to",
        "of",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "as",
        "into",
        "about",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "they",
        "them",
        "their",
        "he",
        "him",
        "his",
        "she",
        "her",
        "we",
        "us",
        "our",
        "you",
        "your",
        "who",
        "whom",
        "whose",
        "which",
        "what",
        "where",
        "when",
        "why",
        "how",
        "and",
        "or",
        "if",
        "then",
        "than",
        "so",
        "such",
        "any",
        "some",
        "all",
        "each",
        "other",
        "very",
        "too",
        "also",
        "just",
        "only",
        "still",
        "even",
        "ever",
        "already",
        "usually",
        "often",
        "always",
        "there",
        "here",
        "one",
        "two",
        "more",
        "most",
        "much",
        "many",
        "get",
        "got",
    }
)

ASYMMETRIC_RELATION_VERBS: tuple[str, ...] = (
    "acquired",
    "sued",
    "defeated",
    "bought",
    "beat",
    "hired",
    "fired",
    "funded",
    "sanctioned",
    "replaced",
    "blocked",
    "outperformed",
    "mentored",
    "endorsed",
    "indicted",
    "overtook",
    "fined",
    "charged",
    "criticized",
    "rescued",
    "invaded",
    "colonized",
    "banned",
    "licensed",
    "sponsored",
    "audited",
    "cited",
    "purchased",
    "ousted",
    "invested in",
)

SCOPED_NEAR_RE = re.compile(
    r"^(?P<pos>.+?)\s+(?:and\s+)?(?:not|without)\s*\(\s*(?P<b_term>.+?)\s+near\s+(?P<c_term>.+?)\s*\)\s*[.?!]?$",
    re.IGNORECASE,
)

GLOBAL_EXCLUSION_RE = re.compile(
    r"^(?P<pos>.+?)\s+(?P<cue>and\s+not|but\s+not|not\s+including|excluding|without|except\s+for|except|other\s+than)\s+(?P<neg>.+?)\s*[.?!]?$",
    re.IGNORECASE,
)

INTERROGATIVE_LEAD_RE = re.compile(
    r"^\s*(what|which|who|whom|whose|where|when|why|how|is|are|was|were|do|does|did|can|could|will|would|has|have|had|should)\b",
    re.IGNORECASE,
)

ASYMMETRIC_VERB_RE = re.compile(
    r"^(?P<subj>[A-Za-z0-9][A-Za-z0-9\-\.'&\s]{0,48}?)\s+(?P<verb>"
    + "|".join(re.escape(v) for v in sorted(ASYMMETRIC_RELATION_VERBS, key=len, reverse=True))
    + r")\s+(?P<obj>[A-Za-z0-9][A-Za-z0-9\-\.'&\s]{0,48}?)\s*[.?!]?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TropFSAConfig:
    tau_veto: float = 0.72
    beta_veto: float = 0.50
    alpha_neg_match: float = 0.35
    gamma_doc_neg: float = 0.85
    tau_order: float = 0.82
    gamma_order: float = 0.92
    max_neg_scope_words: int = 3
    neg_scope_decay: float = 0.55
    signed_maxsim_weight: float = 1.5
    excise_tau: float = 0.55
    excise_beta: float = 1.0


@dataclass(frozen=True)
class EncodedDocument:
    doc_id: str
    embeddings: np.ndarray
    delim_mask: np.ndarray
    neg_cue_mask: np.ndarray
    tokens: tuple[str, ...]
    pooled: np.ndarray
    index_metadata_bits_per_token: int = 2


@dataclass(frozen=True)
class EncodedQuery:
    text: str
    embeddings: np.ndarray
    tokens: tuple[str, ...]
    raw_tokens: tuple[str, ...]
    pooled: np.ndarray


@dataclass(frozen=True)
class CompiledQueryProgram:
    mode: str
    automaton_states: int
    raw_query: str
    positive_text: str
    negated_text: str
    ordered_slots: tuple[str, ...]
    scoped_anchor_text: str
    cue_indices: tuple[int, ...]
    neg_content_indices: tuple[int, ...]
    neg_all_indices: tuple[int, ...]
    neg_weights: np.ndarray
    parse_time_ms: float


@dataclass
class ParseStats:
    total_queries: int = 0
    mode_counts: dict[str, int] = field(
        default_factory=lambda: {
            MODE_D1_POSITIVE: 0,
            MODE_D2_GLOBAL_EXCLUSION: 0,
            MODE_D3_ASYMMETRIC_ORDER: 0,
            MODE_D4_SCOPED_NEGATION: 0,
        }
    )
    parse_latencies_ms: list[float] = field(default_factory=list)

    def record(self, program: CompiledQueryProgram) -> None:
        self.total_queries += 1
        self.mode_counts[program.mode] = self.mode_counts.get(program.mode, 0) + 1
        self.parse_latencies_ms.append(float(program.parse_time_ms))

    def summary(self) -> dict[str, Any]:
        total = max(1, self.total_queries)
        lat = np.asarray(self.parse_latencies_ms, dtype=np.float64)
        return {
            "total_queries": int(self.total_queries),
            "mode_counts": {k: int(v) for k, v in self.mode_counts.items()},
            "mode_fractions": {k: float(v) / float(total) for k, v in self.mode_counts.items()},
            "mean_parse_ms": float(np.mean(lat)) if lat.size else 0.0,
            "p95_parse_ms": float(np.quantile(lat, 0.95)) if lat.size else 0.0,
            "total_parse_ms": float(np.sum(lat)) if lat.size else 0.0,
        }


def clean_subword_token(raw_token: str) -> str:
    return raw_token.replace("Ġ", "").replace("▁", "").replace("##", "").strip().lower()


def is_word_start_token(
    raw_token: str,
    prev_raw_token: str | None,
    is_first_content: bool,
) -> bool:
    if is_first_content:
        return True
    if raw_token.startswith("Ġ") or raw_token.startswith("▁"):
        return True
    if raw_token.startswith("##"):
        return False
    if prev_raw_token is None:
        return True
    prev_clean = clean_subword_token(prev_raw_token)
    if not prev_clean:
        return True
    return not prev_clean[-1].isalnum()


def is_contraction_negation(raw_token: str, prev_clean: str) -> bool:
    cleaned = clean_subword_token(raw_token)
    if cleaned in ("n't", "'t"):
        return prev_clean in CONTRACTION_NEG_STEMS or prev_clean.endswith("n")
    if cleaned.endswith("n't"):
        return True
    return False


def _l2_normalize_vec(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


class ModernColBERTEncoder:
    def __init__(
        self,
        model_name: str = DEFAULT_COLBERT_MODEL,
        num_threads: int = 4,
    ) -> None:
        torch.set_num_threads(int(num_threads))
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.backbone = AutoModel.from_pretrained(model_name)
        self.backbone.eval()

        st_cfg_path = hf_hub_download(model_name, "config_sentence_transformers.json")
        st_cfg = json.loads(open(st_cfg_path, encoding="utf-8").read())
        self.query_prefix: str = str(st_cfg.get("query_prefix", "[Q] "))
        self.document_prefix: str = str(st_cfg.get("document_prefix", "[D] "))
        self.query_length: int = int(st_cfg.get("query_length", 48))
        self.document_length: int = int(st_cfg.get("document_length", 300))
        self.skiplist_words: frozenset[str] = frozenset(st_cfg.get("skiplist_words", []))

        dense_path = hf_hub_download(model_name, "1_Dense/model.safetensors")
        dense_sd = load_file(dense_path)
        self.projection_weight: torch.Tensor = dense_sd["linear.weight"].to(torch.float32).contiguous()
        self.embedding_dim: int = int(self.projection_weight.shape[0])

        self.special_ids: frozenset[int] = frozenset(int(x) for x in self.tokenizer.all_special_ids)
        self.pad_token_id: int = int(self.tokenizer.pad_token_id or 0)
        self.query_prefix_id: int = int(self.tokenizer.convert_tokens_to_ids(self.query_prefix))
        self.doc_prefix_id: int = int(self.tokenizer.convert_tokens_to_ids(self.document_prefix))

    def _project_hidden(self, hidden: torch.Tensor) -> np.ndarray:
        projected = torch.matmul(hidden, self.projection_weight.T)
        normalized = torch.nn.functional.normalize(projected, p=2, dim=-1)
        return normalized.cpu().numpy().astype(np.float32)

    def encode_documents(
        self,
        texts: Sequence[str],
        doc_ids: Sequence[str] | None = None,
        batch_size: int = 32,
        max_length: int | None = None,
    ) -> list[EncodedDocument]:
        n = len(texts)
        if n == 0:
            return []
        ids_resolved = list(doc_ids) if doc_ids is not None else [f"doc_{i}" for i in range(n)]
        cap_len = int(max_length) if max_length is not None else self.document_length
        order = sorted(range(n), key=lambda idx: len(texts[idx]))
        results: list[EncodedDocument | None] = [None] * n

        for start in range(0, n, batch_size):
            batch_indices = order[start : start + batch_size]
            batch_texts = [self.document_prefix + texts[idx] for idx in batch_indices]
            enc = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=cap_len,
                return_tensors="pt",
            )
            with torch.no_grad():
                hidden = self.backbone(**enc).last_hidden_state
                proj_np = self._project_hidden(hidden)

            input_ids = enc["input_ids"].numpy()
            attn_mask = enc["attention_mask"].numpy()

            for local_b, orig_idx in enumerate(batch_indices):
                raw_toks = self.tokenizer.convert_ids_to_tokens(input_ids[local_b].tolist())
                vecs: list[np.ndarray] = []
                delims: list[int] = []
                neg_cues: list[int] = []
                clean_toks: list[str] = []
                saw_delim = False
                prev_raw: str | None = None

                for j in range(len(raw_toks)):
                    if int(attn_mask[local_b, j]) == 0:
                        continue
                    tid = int(input_ids[local_b, j])
                    if tid in self.special_ids or tid == self.doc_prefix_id:
                        prev_raw = None
                        continue
                    raw = raw_toks[j]
                    cleaned = clean_subword_token(raw)
                    if not cleaned:
                        prev_raw = raw
                        continue
                    if cleaned in DELIMITER_CHARS or (
                        cleaned in self.skiplist_words and any(ch in DELIMITER_CHARS for ch in cleaned)
                    ):
                        saw_delim = True
                        prev_raw = raw
                        continue
                    if cleaned in self.skiplist_words:
                        prev_raw = raw
                        continue
                    if cleaned in CLAUSE_BOUNDARY_WORDS:
                        saw_delim = True
                    prev_clean = clean_toks[-1] if clean_toks else ""
                    word_start = is_word_start_token(raw, prev_raw, len(clean_toks) == 0)
                    is_neg = (word_start and cleaned in NEGATION_CUE_WORDS) or is_contraction_negation(raw, prev_clean)
                    vecs.append(proj_np[local_b, j])
                    delims.append(1 if saw_delim else 0)
                    neg_cues.append(1 if is_neg else 0)
                    clean_toks.append(cleaned)
                    saw_delim = False
                    prev_raw = raw

                if vecs:
                    mat = np.stack(vecs, axis=0).astype(np.float32)
                    delim_arr = np.asarray(delims, dtype=np.uint8)
                    neg_arr = np.asarray(neg_cues, dtype=np.uint8)
                else:
                    mat = np.zeros((1, self.embedding_dim), dtype=np.float32)
                    delim_arr = np.zeros((1,), dtype=np.uint8)
                    neg_arr = np.zeros((1,), dtype=np.uint8)

                pooled = _l2_normalize_vec(np.mean(mat, axis=0))
                results[orig_idx] = EncodedDocument(
                    doc_id=ids_resolved[orig_idx],
                    embeddings=mat,
                    delim_mask=delim_arr,
                    neg_cue_mask=neg_arr,
                    tokens=tuple(clean_toks),
                    pooled=pooled,
                    index_metadata_bits_per_token=2,
                )

        return [doc for doc in results if doc is not None]

    def encode_queries(
        self,
        texts: Sequence[str],
        batch_size: int = 64,
        max_length: int | None = None,
    ) -> list[EncodedQuery]:
        n = len(texts)
        if n == 0:
            return []
        cap_len = int(max_length) if max_length is not None else self.query_length
        order = sorted(range(n), key=lambda idx: len(texts[idx]))
        results: list[EncodedQuery | None] = [None] * n

        for start in range(0, n, batch_size):
            batch_indices = order[start : start + batch_size]
            batch_texts = [self.query_prefix + texts[idx] for idx in batch_indices]
            enc = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=cap_len,
                return_tensors="pt",
            )
            with torch.no_grad():
                hidden = self.backbone(**enc).last_hidden_state
                proj_np = self._project_hidden(hidden)

            input_ids = enc["input_ids"].numpy()
            attn_mask = enc["attention_mask"].numpy()

            for local_b, orig_idx in enumerate(batch_indices):
                raw_toks = self.tokenizer.convert_ids_to_tokens(input_ids[local_b].tolist())
                valid_pos = [
                    j
                    for j in range(len(raw_toks))
                    if int(attn_mask[local_b, j]) == 1 and int(input_ids[local_b, j]) != self.pad_token_id
                ]
                if not valid_pos:
                    valid_pos = [0]
                mat = proj_np[local_b, valid_pos].astype(np.float32)
                kept_raw = tuple(raw_toks[j] for j in valid_pos)
                kept_clean = tuple(clean_subword_token(raw_toks[j]) for j in valid_pos)
                pooled = _l2_normalize_vec(np.mean(mat, axis=0))
                results[orig_idx] = EncodedQuery(
                    text=texts[orig_idx],
                    embeddings=mat,
                    tokens=kept_clean,
                    raw_tokens=kept_raw,
                    pooled=pooled,
                )

        return [q for q in results if q is not None]

    def encode_span_tokens(self, spans: Sequence[str], batch_size: int = 64) -> list[np.ndarray]:
        encoded = self.encode_queries(spans, batch_size=batch_size)
        outputs: list[np.ndarray] = []
        for eq in encoded:
            keep = [
                j
                for j, (cleaned, raw) in enumerate(zip(eq.tokens, eq.raw_tokens))
                if raw not in ("[CLS]", "[SEP]", self.query_prefix)
                and cleaned
                and cleaned not in self.skiplist_words
            ]
            if keep:
                outputs.append(eq.embeddings[keep].astype(np.float32))
            else:
                outputs.append(eq.embeddings[:1].astype(np.float32))
        return outputs

    def slice_query_slots(
        self,
        encoded_query: EncodedQuery,
        slots_text: Sequence[str],
    ) -> list[np.ndarray]:
        content_positions = [
            j
            for j, (cleaned, raw) in enumerate(zip(encoded_query.tokens, encoded_query.raw_tokens))
            if raw not in ("[CLS]", "[SEP]", self.query_prefix)
            and cleaned
            and cleaned not in self.skiplist_words
        ]
        if not content_positions:
            return [encoded_query.embeddings[:1].astype(np.float32) for _ in slots_text]
        slot_embeddings: list[np.ndarray] = []
        cursor = 0
        for span_text in slots_text:
            span_ids = self.tokenizer.encode(span_text, add_special_tokens=False)
            span_toks = [
                clean_subword_token(t)
                for t in self.tokenizer.convert_ids_to_tokens(span_ids)
            ]
            span_toks = [t for t in span_toks if t and t not in self.skiplist_words]
            n_need = max(1, len(span_toks))
            picked = [
                content_positions[cursor + k]
                for k in range(min(n_need, max(0, len(content_positions) - cursor)))
            ]
            cursor += len(picked)
            if not picked:
                picked = [content_positions[-1]]
            slot_embeddings.append(encoded_query.embeddings[picked].astype(np.float32))
        return slot_embeddings


class BiEncoderAdapter:
    def __init__(
        self,
        model_name: str = DEFAULT_BIENCODER_MODEL,
        num_threads: int = 4,
    ) -> None:
        torch.set_num_threads(int(num_threads))
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 64,
        max_length: int = 512,
    ) -> np.ndarray:
        n = len(texts)
        if n == 0:
            return np.zeros((0, 384), dtype=np.float32)
        order = sorted(range(n), key=lambda idx: len(texts[idx]))
        out: np.ndarray | None = None
        for start in range(0, n, batch_size):
            batch_indices = order[start : start + batch_size]
            batch_texts = [texts[idx] for idx in batch_indices]
            enc = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            with torch.no_grad():
                hidden = self.model(**enc).last_hidden_state
                cls_vecs = torch.nn.functional.normalize(hidden[:, 0, :], p=2, dim=-1).cpu().numpy()
            if out is None:
                out = np.zeros((n, cls_vecs.shape[1]), dtype=np.float32)
            for local_b, orig_idx in enumerate(batch_indices):
                out[orig_idx] = cls_vecs[local_b]
        return out if out is not None else np.zeros((0, 384), dtype=np.float32)


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = DEFAULT_CROSS_ENCODER_MODEL,
        num_threads: int = 4,
    ) -> None:
        torch.set_num_threads(int(num_threads))
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()

    def score_pairs(
        self,
        pairs: Sequence[tuple[str, str]],
        batch_size: int = 16,
        max_length: int = 512,
    ) -> tuple[np.ndarray, float]:
        n = len(pairs)
        if n == 0:
            return np.zeros((0,), dtype=np.float64), 0.0
        order = sorted(range(n), key=lambda idx: len(pairs[idx][0]) + len(pairs[idx][1]))
        scores = np.zeros((n,), dtype=np.float64)
        t0 = time.perf_counter()
        for start in range(0, n, batch_size):
            batch_indices = order[start : start + batch_size]
            batch_pairs = [[pairs[idx][0], pairs[idx][1]] for idx in batch_indices]
            enc = self.tokenizer(
                batch_pairs,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            with torch.inference_mode():
                logits = self.model(**enc).logits.squeeze(-1).cpu().numpy()
            if logits.ndim == 0:
                logits = np.asarray([float(logits)], dtype=np.float64)
            for local_b, orig_idx in enumerate(batch_indices):
                scores[orig_idx] = float(logits[local_b])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return scores, elapsed_ms


class CompositionalQueryCompiler:
    def __init__(
        self,
        skiplist_words: frozenset[str] | None = None,
        max_neg_scope_words: int = 3,
        neg_scope_decay: float = 0.55,
    ) -> None:
        self.skiplist_words = skiplist_words if skiplist_words is not None else frozenset(DELIMITER_CHARS)
        self.max_neg_scope_words = int(max_neg_scope_words)
        self.neg_scope_decay = float(neg_scope_decay)
        self.parse_stats = ParseStats()

    def reset_stats(self) -> None:
        self.parse_stats = ParseStats()

    def _extract_token_negation_spans(
        self,
        tokens: Sequence[str],
        raw_tokens: Sequence[str],
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], np.ndarray]:
        cue_idx: list[int] = []
        neg_content_idx: list[int] = []
        neg_all_idx: list[int] = []
        neg_weights_list: list[float] = []

        in_neg = False
        words_taken = 0
        seen_content = False
        prev_raw: str | None = None
        for j, (cleaned, raw) in enumerate(zip(tokens, raw_tokens)):
            if raw in ("[CLS]", "[SEP]", "[Q] ", "[D] ", "<s>", "</s>"):
                prev_raw = None
                continue
            prev_clean = tokens[j - 1] if j > 0 else ""
            word_start = is_word_start_token(raw, prev_raw, not seen_content)
            seen_content = True
            contraction = is_contraction_negation(raw, prev_clean)
            if (word_start and cleaned in NEGATION_CUE_WORDS) or contraction:
                cue_idx.append(j)
                if contraction and j > 0:
                    cue_idx.append(j - 1)
                in_neg = True
                words_taken = 0
                prev_raw = raw
                continue
            if in_neg:
                if cleaned in DELIMITER_CHARS or cleaned in CLAUSE_BOUNDARY_WORDS or cleaned in ("?", "."):
                    in_neg = False
                    prev_raw = raw
                    continue
                if words_taken >= self.max_neg_scope_words and word_start:
                    in_neg = False
                    prev_raw = raw
                    continue
                neg_all_idx.append(j)
                if cleaned not in CONTENT_STOPWORDS and cleaned not in self.skiplist_words and len(cleaned) >= 2:
                    if word_start or words_taken == 0:
                        words_taken += 1
                    neg_content_idx.append(j)
                    neg_weights_list.append(self.neg_scope_decay ** max(0, words_taken - 1))
            prev_raw = raw

        if neg_weights_list:
            w = np.asarray(neg_weights_list, dtype=np.float32)
            w = w / float(np.sum(w))
        else:
            w = np.zeros((0,), dtype=np.float32)

        return (
            tuple(sorted(set(cue_idx))),
            tuple(neg_content_idx),
            tuple(neg_all_idx),
            w,
        )

    def compile(
        self,
        query: str,
        encoded_query: EncodedQuery | None = None,
    ) -> CompiledQueryProgram:
        t0 = time.perf_counter()
        stripped = query.strip()

        near_match = SCOPED_NEAR_RE.match(stripped)
        if near_match is not None:
            pos_text = near_match.group("pos").strip()
            b_term = near_match.group("b_term").strip()
            c_term = near_match.group("c_term").strip()
            program = CompiledQueryProgram(
                mode=MODE_D4_SCOPED_NEGATION,
                automaton_states=4,
                raw_query=query,
                positive_text=pos_text,
                negated_text=b_term,
                ordered_slots=(b_term, c_term),
                scoped_anchor_text=c_term,
                cue_indices=(),
                neg_content_indices=(),
                neg_all_indices=(),
                neg_weights=np.zeros((0,), dtype=np.float32),
                parse_time_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.parse_stats.record(program)
            return program

        if encoded_query is not None:
            cue_idx, neg_c, neg_a, neg_w = self._extract_token_negation_spans(
                encoded_query.tokens,
                encoded_query.raw_tokens,
            )
        else:
            words = re.findall(r"[A-Za-z0-9]+'?[A-Za-z]*|[.,;:!?()]", stripped)
            raw_words = ["Ġ" + w for w in words]
            clean_words = [w.lower() for w in words]
            cue_idx, neg_c, neg_a, neg_w = self._extract_token_negation_spans(clean_words, raw_words)

        is_interrogative = INTERROGATIVE_LEAD_RE.match(stripped) is not None
        excl_match = GLOBAL_EXCLUSION_RE.match(stripped)
        if excl_match is not None and not is_interrogative:
            pos_text = excl_match.group("pos").strip()
            neg_text = excl_match.group("neg").strip()
            program = CompiledQueryProgram(
                mode=MODE_D2_GLOBAL_EXCLUSION,
                automaton_states=2,
                raw_query=query,
                positive_text=pos_text,
                negated_text=neg_text,
                ordered_slots=(),
                scoped_anchor_text="",
                cue_indices=cue_idx,
                neg_content_indices=neg_c,
                neg_all_indices=neg_a,
                neg_weights=neg_w,
                parse_time_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.parse_stats.record(program)
            return program

        if neg_c:
            neg_words_text = (
                " ".join(encoded_query.tokens[i] for i in neg_c)
                if encoded_query is not None
                else ""
            )
            pos_words_text = (
                " ".join(
                    encoded_query.tokens[i]
                    for i in range(len(encoded_query.tokens))
                    if i not in cue_idx
                    and i not in neg_a
                    and encoded_query.raw_tokens[i] not in ("[CLS]", "[SEP]", "[Q] ")
                )
                if encoded_query is not None
                else stripped
            )
            program = CompiledQueryProgram(
                mode=MODE_D4_SCOPED_NEGATION,
                automaton_states=4,
                raw_query=query,
                positive_text=pos_words_text.strip() or stripped,
                negated_text=neg_words_text.strip(),
                ordered_slots=(),
                scoped_anchor_text="",
                cue_indices=cue_idx,
                neg_content_indices=neg_c,
                neg_all_indices=neg_a,
                neg_weights=neg_w,
                parse_time_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.parse_stats.record(program)
            return program

        if not is_interrogative:
            ord_match = ASYMMETRIC_VERB_RE.match(stripped)
            if ord_match is not None:
                subj = ord_match.group("subj").strip()
                verb = ord_match.group("verb").strip()
                obj = ord_match.group("obj").strip()
                if len(subj.split()) <= 5 and len(obj.split()) <= 5:
                    program = CompiledQueryProgram(
                        mode=MODE_D3_ASYMMETRIC_ORDER,
                        automaton_states=3,
                        raw_query=query,
                        positive_text=stripped,
                        negated_text="",
                        ordered_slots=(subj, verb, obj),
                        scoped_anchor_text="",
                        cue_indices=(),
                        neg_content_indices=(),
                        neg_all_indices=(),
                        neg_weights=np.zeros((0,), dtype=np.float32),
                        parse_time_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                    self.parse_stats.record(program)
                    return program

        program = CompiledQueryProgram(
            mode=MODE_D1_POSITIVE,
            automaton_states=1,
            raw_query=query,
            positive_text=stripped,
            negated_text="",
            ordered_slots=(),
            scoped_anchor_text="",
            cue_indices=(),
            neg_content_indices=(),
            neg_all_indices=(),
            neg_weights=np.zeros((0,), dtype=np.float32),
            parse_time_ms=(time.perf_counter() - t0) * 1000.0,
        )
        self.parse_stats.record(program)
        return program


def compute_maxsim(query_embeddings: np.ndarray, doc_embeddings: np.ndarray) -> float:
    if query_embeddings.size == 0 or doc_embeddings.size == 0:
        return 0.0
    sim_matrix = query_embeddings @ doc_embeddings.T
    return float(np.sum(np.max(sim_matrix, axis=1)))


def compute_clause_negation_scope(
    delim_mask: np.ndarray,
    neg_cue_mask: np.ndarray,
    gamma_doc_neg: float = 0.90,
) -> np.ndarray:
    length = len(neg_cue_mask)
    scope = np.zeros((length,), dtype=np.float32)
    state = 0.0
    for j in range(length):
        if int(delim_mask[j]) != 0:
            state = 0.0
        if int(neg_cue_mask[j]) != 0:
            state = 1.0
        else:
            state = float(gamma_doc_neg) * state
        scope[j] = state
    return scope


def compute_contiguous_span_activation(
    slot_embeddings: np.ndarray,
    doc_embeddings: np.ndarray,
    tau_order: float,
) -> np.ndarray:
    length = int(doc_embeddings.shape[0])
    if length == 0 or slot_embeddings.size == 0:
        return np.zeros((length,), dtype=np.float32)
    sim_mat = slot_embeddings @ doc_embeddings.T
    m = int(slot_embeddings.shape[0])
    if m == 1:
        raw = sim_mat[0]
    else:
        raw = np.full((length,), -1.0, dtype=np.float32)
        for j in range(length):
            span_len = min(m, length - j)
            acc = 0.0
            for r in range(span_len):
                acc += float(sim_mat[r, j + r])
            if span_len < m:
                acc += -1.0 * float(m - span_len)
            raw[j] = acc / float(m)
    denom = max(1e-6, 1.0 - float(tau_order))
    return np.clip((raw - float(tau_order)) / denom, 0.0, 1.0).astype(np.float32)


def tropical_ordered_dp_2slot(
    a_act: np.ndarray,
    b_act: np.ndarray,
    delim_mask: np.ndarray,
    gamma_order: float = 0.92,
) -> float:
    length = len(a_act)
    s1 = 0.0
    s2 = 0.0
    g = float(gamma_order)
    for j in range(length):
        keep = 0.0 if int(delim_mask[j]) != 0 else 1.0
        s1_carried = g * keep * s1
        cand_s2 = s1_carried * float(b_act[j])
        if cand_s2 > s2:
            s2 = cand_s2
        cand_s1 = float(a_act[j])
        s1 = cand_s1 if cand_s1 > s1_carried else s1_carried
    return float(s2)


def tropical_ordered_dp_3slot(
    a_act: np.ndarray,
    r_act: np.ndarray,
    b_act: np.ndarray,
    delim_mask: np.ndarray,
    gamma_order: float = 0.92,
) -> float:
    length = len(a_act)
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    g = float(gamma_order)
    for j in range(length):
        keep = 0.0 if int(delim_mask[j]) != 0 else 1.0
        s1_carried = g * keep * s1
        s2_carried = g * keep * s2
        cand_s3 = s2_carried * float(b_act[j])
        if cand_s3 > s3:
            s3 = cand_s3
        cand_s2 = s1_carried * float(r_act[j])
        s2 = cand_s2 if cand_s2 > s2_carried else s2_carried
        cand_s1 = float(a_act[j])
        s1 = cand_s1 if cand_s1 > s1_carried else s1_carried
    return float(s3)


def tropical_scoped_near_dp(
    b_act: np.ndarray,
    c_act: np.ndarray,
    delim_mask: np.ndarray,
    neg_scope: np.ndarray,
    gamma_order: float = 0.92,
) -> float:
    b_aff = b_act * (1.0 - neg_scope)
    c_aff = c_act * (1.0 - neg_scope)
    fwd = tropical_ordered_dp_2slot(b_aff, c_aff, delim_mask, gamma_order=gamma_order)
    rev = tropical_ordered_dp_2slot(c_aff, b_aff, delim_mask, gamma_order=gamma_order)
    return float(max(fwd, rev))


def _resolve_positive_indices(
    program: CompiledQueryProgram,
    num_query_tokens: int,
) -> list[int]:
    excluded = set(program.cue_indices) | set(program.neg_all_indices)
    return [j for j in range(num_query_tokens) if j not in excluded]


def score_colbert_maxsim(
    encoded_query: EncodedQuery,
    encoded_doc: EncodedDocument,
) -> float:
    return compute_maxsim(encoded_query.embeddings, encoded_doc.embeddings)


def score_raw_sum_product_mpo(
    program: CompiledQueryProgram,
    encoded_query: EncodedQuery,
    encoded_doc: EncodedDocument,
    slot_embeddings: Sequence[np.ndarray] | None = None,
    eta_veto: float = 1.0,
    gamma_order: float = 0.92,
    pos_span_embeddings: np.ndarray | None = None,
    neg_span_embeddings: np.ndarray | None = None,
) -> float:
    doc_emb = encoded_doc.embeddings
    sim_full = encoded_query.embeddings @ doc_emb.T

    if program.mode == MODE_D1_POSITIVE:
        return float(np.sum(np.maximum(0.0, sim_full) ** 2))

    if program.mode == MODE_D3_ASYMMETRIC_ORDER and slot_embeddings is not None and len(slot_embeddings) == 3:
        a_raw = np.maximum(0.0, np.mean(slot_embeddings[0] @ doc_emb.T, axis=0))
        r_raw = np.maximum(0.0, np.mean(slot_embeddings[1] @ doc_emb.T, axis=0))
        b_raw = np.maximum(0.0, np.mean(slot_embeddings[2] @ doc_emb.T, axis=0))
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        for j in range(len(a_raw)):
            keep = 0.0 if int(encoded_doc.delim_mask[j]) != 0 else 1.0
            s1_prev = float(gamma_order) * keep * s1
            s2_prev = float(gamma_order) * keep * s2
            s3 += s2_prev * float(b_raw[j])
            s2 = s2_prev + s1_prev * float(r_raw[j])
            s1 = s1_prev + float(a_raw[j])
        return float(s3)

    if pos_span_embeddings is not None and pos_span_embeddings.size > 0:
        pos_sum = float(np.sum(np.maximum(0.0, pos_span_embeddings @ doc_emb.T) ** 2))
    else:
        pos_idx = _resolve_positive_indices(program, len(encoded_query.tokens))
        pos_sum = float(np.sum(np.maximum(0.0, sim_full[pos_idx]) ** 2)) if pos_idx else 0.0

    if neg_span_embeddings is not None and neg_span_embeddings.size > 0:
        neg_vec = _l2_normalize_vec(np.mean(neg_span_embeddings, axis=0))
    elif program.neg_content_indices:
        neg_vec = _l2_normalize_vec(np.mean(encoded_query.embeddings[list(program.neg_content_indices)], axis=0))
    elif slot_embeddings is not None and len(slot_embeddings) >= 1:
        neg_vec = _l2_normalize_vec(np.mean(slot_embeddings[0], axis=0))
    else:
        return pos_sum
    proj_sq = (doc_emb @ neg_vec) ** 2
    veto_factors = np.clip(1.0 - float(eta_veto) * proj_sq, 1e-6, 1.0)
    log_prod = float(np.sum(np.log(veto_factors)))
    return float(pos_sum * math.exp(max(-700.0, log_prod)))


def score_widdows_negation(
    program: CompiledQueryProgram,
    encoded_query: EncodedQuery,
    encoded_doc: EncodedDocument,
    pos_span_embeddings: np.ndarray | None = None,
    neg_span_embeddings: np.ndarray | None = None,
) -> float:
    doc_pool = encoded_doc.pooled
    if program.mode in (MODE_D1_POSITIVE, MODE_D3_ASYMMETRIC_ORDER):
        return float(np.dot(encoded_query.pooled, doc_pool))

    if pos_span_embeddings is not None and pos_span_embeddings.size > 0:
        q_pos = _l2_normalize_vec(np.mean(pos_span_embeddings, axis=0))
    else:
        pos_idx = _resolve_positive_indices(program, len(encoded_query.tokens))
        q_pos = _l2_normalize_vec(
            np.mean(encoded_query.embeddings[pos_idx], axis=0) if pos_idx else encoded_query.pooled
        )

    if neg_span_embeddings is not None and neg_span_embeddings.size > 0:
        q_neg = _l2_normalize_vec(np.mean(neg_span_embeddings, axis=0))
    elif program.neg_content_indices:
        q_neg = _l2_normalize_vec(np.mean(encoded_query.embeddings[list(program.neg_content_indices)], axis=0))
    else:
        return float(np.dot(q_pos, doc_pool))

    q_orth = q_pos - float(np.dot(q_pos, q_neg)) * q_neg
    q_orth = _l2_normalize_vec(q_orth)
    return float(np.dot(q_orth, doc_pool))


def score_signed_maxsim(
    program: CompiledQueryProgram,
    encoded_query: EncodedQuery,
    encoded_doc: EncodedDocument,
    neg_weight: float = 1.0,
    pos_span_embeddings: np.ndarray | None = None,
    neg_span_embeddings: np.ndarray | None = None,
) -> float:
    doc_emb = encoded_doc.embeddings
    if program.mode in (MODE_D1_POSITIVE, MODE_D3_ASYMMETRIC_ORDER):
        return compute_maxsim(encoded_query.embeddings, doc_emb)

    if pos_span_embeddings is not None and neg_span_embeddings is not None and neg_span_embeddings.size > 0:
        pos_ms = compute_maxsim(pos_span_embeddings, doc_emb)
        neg_ms = compute_maxsim(neg_span_embeddings, doc_emb)
        return float(pos_ms - float(neg_weight) * neg_ms)

    if not program.neg_content_indices:
        return compute_maxsim(encoded_query.embeddings, doc_emb)

    sim_full = encoded_query.embeddings @ doc_emb.T
    pos_idx = _resolve_positive_indices(program, len(encoded_query.tokens))
    pos_ms = float(np.sum(np.max(sim_full[pos_idx], axis=1))) if pos_idx else 0.0
    neg_ms = float(np.sum(np.max(sim_full[list(program.neg_content_indices)], axis=1)))
    return float(pos_ms - float(neg_weight) * neg_ms)


def score_excise_intervention(
    program: CompiledQueryProgram,
    encoded_query: EncodedQuery,
    encoded_doc: EncodedDocument,
    tau: float = 0.72,
    beta: float = 1.0,
    pos_span_embeddings: np.ndarray | None = None,
    neg_span_embeddings: np.ndarray | None = None,
) -> float:
    doc_emb = encoded_doc.embeddings
    if program.mode in (MODE_D1_POSITIVE, MODE_D3_ASYMMETRIC_ORDER):
        return compute_maxsim(encoded_query.embeddings, doc_emb)

    denom = max(1e-6, 1.0 - float(tau))
    if pos_span_embeddings is not None and neg_span_embeddings is not None and neg_span_embeddings.size > 0:
        pos_ms = compute_maxsim(pos_span_embeddings, doc_emb)
        sim_neg = neg_span_embeddings @ doc_emb.T
        p_neg = np.clip((sim_neg - float(tau)) / denom, 0.0, 1.0)
        veto = float(np.mean(np.max(p_neg, axis=1)))
        return float(pos_ms * ((1.0 - veto) ** float(beta)))

    if not program.neg_content_indices:
        return compute_maxsim(encoded_query.embeddings, doc_emb)

    sim_full = encoded_query.embeddings @ doc_emb.T
    pos_idx = _resolve_positive_indices(program, len(encoded_query.tokens))
    pos_ms = float(np.sum(np.max(sim_full[pos_idx], axis=1))) if pos_idx else 0.0
    p_neg = np.clip((sim_full[list(program.neg_content_indices)] - float(tau)) / denom, 0.0, 1.0)
    veto = float(np.sum(program.neg_weights * np.max(p_neg, axis=1)))
    return float(pos_ms * ((1.0 - veto) ** float(beta)))


def score_trop_fsa(
    program: CompiledQueryProgram,
    encoded_query: EncodedQuery,
    encoded_doc: EncodedDocument,
    config: TropFSAConfig | None = None,
    slot_embeddings: Sequence[np.ndarray] | None = None,
    pos_span_embeddings: np.ndarray | None = None,
    neg_span_embeddings: np.ndarray | None = None,
) -> float:
    cfg = config if config is not None else TropFSAConfig()
    doc_emb = encoded_doc.embeddings

    if program.mode == MODE_D1_POSITIVE:
        return compute_maxsim(encoded_query.embeddings, doc_emb)

    neg_scope = compute_clause_negation_scope(
        encoded_doc.delim_mask,
        encoded_doc.neg_cue_mask,
        gamma_doc_neg=cfg.gamma_doc_neg,
    )

    if program.mode == MODE_D3_ASYMMETRIC_ORDER:
        if slot_embeddings is None or len(slot_embeddings) < 2:
            return compute_maxsim(encoded_query.embeddings, doc_emb)
        if len(slot_embeddings) == 3:
            a_act = compute_contiguous_span_activation(slot_embeddings[0], doc_emb, cfg.tau_order)
            r_act = compute_contiguous_span_activation(slot_embeddings[1], doc_emb, cfg.tau_order) * (1.0 - neg_scope)
            b_act = compute_contiguous_span_activation(slot_embeddings[2], doc_emb, cfg.tau_order)
            dp_score = tropical_ordered_dp_3slot(a_act, r_act, b_act, encoded_doc.delim_mask, cfg.gamma_order)
        else:
            a_act = compute_contiguous_span_activation(slot_embeddings[0], doc_emb, cfg.tau_order)
            b_act = compute_contiguous_span_activation(slot_embeddings[1], doc_emb, cfg.tau_order)
            dp_score = tropical_ordered_dp_2slot(a_act, b_act, encoded_doc.delim_mask, cfg.gamma_order)
        return float(dp_score)

    if program.scoped_anchor_text and slot_embeddings is not None and len(slot_embeddings) == 2:
        pos_emb = pos_span_embeddings if pos_span_embeddings is not None else encoded_query.embeddings
        pos_ms = compute_maxsim(pos_emb, doc_emb)
        b_act = compute_contiguous_span_activation(slot_embeddings[0], doc_emb, cfg.tau_order)
        c_act = compute_contiguous_span_activation(slot_embeddings[1], doc_emb, cfg.tau_order)
        near_veto = tropical_scoped_near_dp(b_act, c_act, encoded_doc.delim_mask, neg_scope, cfg.gamma_order)
        return float(pos_ms * ((1.0 - near_veto) ** float(cfg.beta_veto)))

    denom = max(1e-6, 1.0 - float(cfg.tau_veto))
    if program.mode == MODE_D2_GLOBAL_EXCLUSION and pos_span_embeddings is not None and neg_span_embeddings is not None and neg_span_embeddings.size > 0:
        pos_ms = compute_maxsim(pos_span_embeddings, doc_emb)
        sim_neg = neg_span_embeddings @ doc_emb.T
        p_neg = np.clip((sim_neg - float(cfg.tau_veto)) / denom, 0.0, 1.0)
        aff_tok = np.max(p_neg * (1.0 - neg_scope[None, :]), axis=1)
        neg_tok = np.max(p_neg * neg_scope[None, :], axis=1)
        aff_veto = float(np.mean(aff_tok))
        neg_match = float(np.mean(neg_tok))
        return float(
            pos_ms * ((1.0 - aff_veto) ** float(cfg.beta_veto)) * (1.0 + float(cfg.alpha_neg_match) * neg_match)
        )

    if not program.neg_content_indices:
        return compute_maxsim(encoded_query.embeddings, doc_emb)

    sim_full = encoded_query.embeddings @ doc_emb.T
    pos_idx = _resolve_positive_indices(program, len(encoded_query.tokens))
    pos_ms = float(np.sum(np.max(sim_full[pos_idx], axis=1))) if pos_idx else 0.0
    p_neg = np.clip((sim_full[list(program.neg_content_indices)] - float(cfg.tau_veto)) / denom, 0.0, 1.0)
    aff_tok = np.max(p_neg * (1.0 - neg_scope[None, :]), axis=1)
    neg_tok = np.max(p_neg * neg_scope[None, :], axis=1)
    aff_veto = float(np.sum(program.neg_weights * aff_tok))
    neg_match = float(np.sum(program.neg_weights * neg_tok))
    return float(
        pos_ms * ((1.0 - aff_veto) ** float(cfg.beta_veto)) * (1.0 + float(cfg.alpha_neg_match) * neg_match)
    )


def mcnemar_exact_test(
    correct_a: Sequence[bool | int],
    correct_b: Sequence[bool | int],
) -> dict[str, float | int]:
    a = np.asarray(correct_a, dtype=np.int8)
    b = np.asarray(correct_b, dtype=np.int8)
    n_both_right = int(np.sum((a == 1) & (b == 1)))
    n_a_only = int(np.sum((a == 1) & (b == 0)))
    n_b_only = int(np.sum((a == 0) & (b == 1)))
    n_both_wrong = int(np.sum((a == 0) & (b == 0)))
    discordant = n_a_only + n_b_only
    if discordant == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(n_a_only, discordant, p=0.5, alternative="two-sided").pvalue)
    return {
        "n_total": int(len(a)),
        "n_both_right": n_both_right,
        "n_a_only_wins": n_a_only,
        "n_b_only_wins": n_b_only,
        "n_both_wrong": n_both_wrong,
        "delta_accuracy": float(np.mean(a) - np.mean(b)) if len(a) > 0 else 0.0,
        "p_value": p_val,
    }


def compute_ndcg_at_k(
    rels: Sequence[int],
    ideal_gains: Sequence[int],
    k: int = 10,
    exponential: bool = False,
) -> float:
    dcg = 0.0
    for rank, gain in enumerate(rels[:k], start=1):
        g = int(gain)
        if g > 0:
            num = float((1 << g) - 1) if exponential else float(g)
            dcg += num / math.log2(rank + 1.0)
    idcg = 0.0
    for rank, gain in enumerate(ideal_gains[:k], start=1):
        g = int(gain)
        if g > 0:
            num = float((1 << g) - 1) if exponential else float(g)
            idcg += num / math.log2(rank + 1.0)
    return float(dcg / idcg) if idcg > 1e-12 else 0.0


def compute_precision_at_k(rels: Sequence[int], k: int = 10) -> float:
    sliced = list(rels[:k])
    if not sliced:
        return 0.0
    return float(sum(1 for g in sliced if int(g) >= 1)) / float(k)


def compute_recall_at_k(
    ranked_doc_ids: Sequence[str],
    gold_doc_ids: set[str],
    k: int,
) -> float:
    if not gold_doc_ids:
        return 0.0
    hits = sum(1 for doc_id in ranked_doc_ids[:k] if doc_id in gold_doc_ids)
    return float(hits) / float(len(gold_doc_ids))

from __future__ import annotations

import os

os.environ.setdefault("UV_CACHE_DIR", "/Volumes/SSD2/.cache/uv")
os.environ.setdefault("HF_HOME", "/Volumes/SSD2/.cache/huggingface")
os.environ.setdefault("TORCH_HOME", "/Volumes/SSD2/.cache/torch")
os.environ.setdefault("TMPDIR", "/Volumes/SSD2/.tmp")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("TORCH_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import math
import numpy as np
import pytest

from qbridge_v2.trop_fsa import (
    CompositionalQueryCompiler,
    EncodedDocument,
    EncodedQuery,
    MODE_D1_POSITIVE,
    MODE_D2_GLOBAL_EXCLUSION,
    MODE_D3_ASYMMETRIC_ORDER,
    MODE_D4_SCOPED_NEGATION,
    ModernColBERTEncoder,
    TropFSAConfig,
    compute_clause_negation_scope,
    compute_maxsim,
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
    mcnemar_exact_test,
    score_colbert_maxsim,
    score_excise_intervention,
    score_raw_sum_product_mpo,
    score_signed_maxsim,
    score_trop_fsa,
    score_widdows_negation,
    tropical_ordered_dp_2slot,
    tropical_ordered_dp_3slot,
)


def _unit(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    return arr / float(np.linalg.norm(arr))


def _basis(dim: int, idx: int) -> np.ndarray:
    v = np.zeros((dim,), dtype=np.float32)
    v[idx] = 1.0
    return v


def _make_doc(
    doc_id: str,
    vecs: list[np.ndarray],
    delims: list[int] | None = None,
    negs: list[int] | None = None,
) -> EncodedDocument:
    mat = np.stack([_unit(v) for v in vecs], axis=0)
    length = len(vecs)
    d_arr = np.asarray(delims if delims is not None else [0] * length, dtype=np.uint8)
    n_arr = np.asarray(negs if negs is not None else [0] * length, dtype=np.uint8)
    pooled = _unit(np.mean(mat, axis=0))
    return EncodedDocument(
        doc_id=doc_id,
        embeddings=mat,
        delim_mask=d_arr,
        neg_cue_mask=n_arr,
        tokens=tuple(f"t{i}" for i in range(length)),
        pooled=pooled,
    )


def _make_query(text: str, vecs: list[np.ndarray], tokens: list[str], raw_tokens: list[str]) -> EncodedQuery:
    mat = np.stack([_unit(v) for v in vecs], axis=0)
    pooled = _unit(np.mean(mat, axis=0))
    return EncodedQuery(
        text=text,
        embeddings=mat,
        tokens=tuple(tokens),
        raw_tokens=tuple(raw_tokens),
        pooled=pooled,
    )


def test_d1_positive_reduces_identically_to_maxsim() -> None:
    rng = np.random.default_rng(7)
    q_mat = rng.normal(size=(8, 128)).astype(np.float32)
    q_mat /= np.linalg.norm(q_mat, axis=1, keepdims=True)
    d_mat = rng.normal(size=(40, 128)).astype(np.float32)
    d_mat /= np.linalg.norm(d_mat, axis=1, keepdims=True)

    eq = EncodedQuery(
        text="what is the origin of COVID-19",
        embeddings=q_mat,
        tokens=tuple(["what", "is", "the", "origin", "of", "covid", "-", "19"]),
        raw_tokens=tuple(["What", "Ġis", "Ġthe", "Ġorigin", "Ġof", "ĠCOVID", "-", "19"]),
        pooled=_unit(np.mean(q_mat, axis=0)),
    )
    ed = EncodedDocument(
        doc_id="d1",
        embeddings=d_mat,
        delim_mask=np.zeros((40,), dtype=np.uint8),
        neg_cue_mask=np.zeros((40,), dtype=np.uint8),
        tokens=tuple(f"tok{i}" for i in range(40)),
        pooled=_unit(np.mean(d_mat, axis=0)),
    )
    compiler = CompositionalQueryCompiler()
    prog = compiler.compile(eq.text, eq)
    assert prog.mode == MODE_D1_POSITIVE
    assert prog.automaton_states == 1
    ms = score_colbert_maxsim(eq, ed)
    tf = score_trop_fsa(prog, eq, ed, TropFSAConfig())
    assert abs(tf - ms) == 0.0


def test_d2_vanishing_product_eliminated_vs_raw_mpo() -> None:
    dim = 32
    u_pos = _basis(dim, 0)
    u_bad = _basis(dim, 1)

    bg_vecs = []
    for k in range(199):
        v = np.zeros((dim,), dtype=np.float32)
        v[1] = 0.20
        v[2 + (k % 28)] = math.sqrt(1.0 - 0.04)
        bg_vecs.append(_unit(v))

    long_clean = _make_doc("long_clean", [u_pos] + bg_vecs)
    short_bad = _make_doc(
        "short_bad",
        [u_pos, _unit(0.85 * u_bad + 0.52 * _basis(dim, 3))] + bg_vecs[:13],
    )

    eq = _make_query(
        "resorts without beach",
        [u_pos, _basis(dim, 4), u_bad],
        ["resorts", "without", "beach"],
        ["Ġresorts", "Ġwithout", "Ġbeach"],
    )
    compiler = CompositionalQueryCompiler()
    prog = compiler.compile(eq.text, eq)
    assert prog.mode == MODE_D2_GLOBAL_EXCLUSION
    assert prog.automaton_states == 2

    cfg = TropFSAConfig(tau_veto=0.35, beta_veto=2.0, alpha_neg_match=0.0)
    pos_emb = u_pos[None, :]
    neg_emb = u_bad[None, :]

    mpo_clean = score_raw_sum_product_mpo(
        prog, eq, long_clean, eta_veto=1.0, pos_span_embeddings=pos_emb, neg_span_embeddings=neg_emb
    )
    mpo_bad = score_raw_sum_product_mpo(
        prog, eq, short_bad, eta_veto=1.0, pos_span_embeddings=pos_emb, neg_span_embeddings=neg_emb
    )
    assert mpo_bad > 5.0 * mpo_clean

    tf_clean = score_trop_fsa(
        prog, eq, long_clean, cfg, pos_span_embeddings=pos_emb, neg_span_embeddings=neg_emb
    )
    tf_bad = score_trop_fsa(
        prog, eq, short_bad, cfg, pos_span_embeddings=pos_emb, neg_span_embeddings=neg_emb
    )
    assert tf_clean > 10.0 * tf_bad


def test_d3_asymmetric_order_clause_barrier_and_antispike() -> None:
    dim = 16
    u_a = _basis(dim, 0)
    u_r = _basis(dim, 1)
    u_b = _basis(dim, 2)
    u_c = _basis(dim, 3)
    u_bg = _basis(dim, 4)

    doc_fwd = _make_doc("fwd", [u_bg, u_a, u_r, u_b, u_bg])
    doc_rev = _make_doc("rev", [u_bg, u_b, u_r, u_a, u_bg])
    doc_xclause = _make_doc("xclause", [u_a, u_bg, u_c, u_r, u_b], delims=[0, 0, 1, 0, 0])
    doc_negated_rel = _make_doc("negrel", [u_a, u_bg, u_r, u_b], negs=[0, 1, 0, 0])

    spike = _unit(u_a + u_r + u_b)
    doc_spike = _make_doc("spike", [u_bg, spike, u_bg, u_bg])

    eq = _make_query(
        "Apple sued Google",
        [u_a, u_r, u_b],
        ["apple", "sued", "google"],
        ["ĠApple", "Ġsued", "ĠGoogle"],
    )
    compiler = CompositionalQueryCompiler()
    prog = compiler.compile(eq.text, eq)
    assert prog.mode == MODE_D3_ASYMMETRIC_ORDER
    assert prog.ordered_slots == ("Apple", "sued", "Google")

    cfg = TropFSAConfig(tau_order=0.40, gamma_order=0.92)
    slots = [u_a[None, :], u_r[None, :], u_b[None, :]]

    s_fwd = score_trop_fsa(prog, eq, doc_fwd, cfg, slot_embeddings=slots)
    s_rev = score_trop_fsa(prog, eq, doc_rev, cfg, slot_embeddings=slots)
    s_xcl = score_trop_fsa(prog, eq, doc_xclause, cfg, slot_embeddings=slots)
    s_neg = score_trop_fsa(prog, eq, doc_negated_rel, cfg, slot_embeddings=slots)
    s_spk = score_trop_fsa(prog, eq, doc_spike, cfg, slot_embeddings=slots)

    assert s_fwd > 0.8
    assert s_rev == 0.0
    assert s_xcl == 0.0
    assert s_neg < 0.15 * s_fwd
    assert s_spk == 0.0

    ms_fwd = score_colbert_maxsim(eq, doc_fwd)
    ms_rev = score_colbert_maxsim(eq, doc_rev)
    ms_spk = score_colbert_maxsim(eq, doc_spike)
    assert abs(ms_fwd - ms_rev) < 1e-6
    assert ms_spk > 1.7


def test_d4_scoped_negation_and_document_clause_polarity() -> None:
    dim = 16
    u_topic = _basis(dim, 0)
    u_pred = _basis(dim, 1)
    u_other = _basis(dim, 2)
    u_not = _basis(dim, 3)

    doc_aff = _make_doc(
        "aff",
        [u_topic, u_pred, u_not, u_other],
        delims=[0, 0, 1, 0],
        negs=[0, 0, 1, 0],
    )
    doc_neg = _make_doc(
        "neg",
        [u_not, u_topic, u_pred, u_other],
        delims=[0, 0, 0, 1],
        negs=[1, 0, 0, 0],
    )

    nu_aff = compute_clause_negation_scope(doc_aff.delim_mask, doc_aff.neg_cue_mask, 0.90)
    nu_neg = compute_clause_negation_scope(doc_neg.delim_mask, doc_neg.neg_cue_mask, 0.90)
    assert nu_aff[1] == 0.0
    assert nu_aff[3] > 0.8
    assert nu_neg[2] > 0.75
    assert nu_neg[3] == 0.0

    eq = _make_query(
        "What topic did not pred?",
        [u_topic, u_not, u_pred],
        ["topic", "not", "pred"],
        ["Ġtopic", "Ġnot", "Ġpred"],
    )
    compiler = CompositionalQueryCompiler()
    prog = compiler.compile(eq.text, eq)
    assert prog.mode == MODE_D4_SCOPED_NEGATION

    cfg = TropFSAConfig(tau_veto=0.35, beta_veto=1.0, alpha_neg_match=0.5, gamma_doc_neg=0.90)
    tf_aff = score_trop_fsa(prog, eq, doc_aff, cfg)
    tf_neg = score_trop_fsa(prog, eq, doc_neg, cfg)
    assert tf_neg > tf_aff

    ex_aff = score_excise_intervention(prog, eq, doc_aff, tau=0.35, beta=1.0)
    ex_neg = score_excise_intervention(prog, eq, doc_neg, tau=0.35, beta=1.0)
    assert abs(ex_aff - ex_neg) < 1e-6

    sm_aff = score_signed_maxsim(prog, eq, doc_aff, neg_weight=1.0)
    sm_neg = score_signed_maxsim(prog, eq, doc_neg, neg_weight=1.0)
    assert abs(sm_aff - sm_neg) < 1e-6


def test_d4_scoped_near_negation_program() -> None:
    dim = 16
    u_a = _basis(dim, 0)
    u_b = _basis(dim, 1)
    u_c = _basis(dim, 2)
    u_bg = _basis(dim, 3)

    doc_bad_same_clause = _make_doc("bad", [u_a, u_b, u_c])
    doc_good_split_clause = _make_doc("good", [u_a, u_b, u_bg, u_c], delims=[0, 0, 1, 0])

    compiler = CompositionalQueryCompiler()
    prog = compiler.compile("hotel and NOT(pool near construction)")
    assert prog.mode == MODE_D4_SCOPED_NEGATION
    assert prog.scoped_anchor_text == "construction"
    assert prog.ordered_slots == ("pool", "construction")

    eq = _make_query(prog.raw_query, [u_a], ["hotel"], ["Ġhotel"])
    cfg = TropFSAConfig(tau_order=0.40, beta_veto=2.0, gamma_order=0.92)
    slots = [u_b[None, :], u_c[None, :]]

    s_good = score_trop_fsa(
        prog, eq, doc_good_split_clause, cfg, slot_embeddings=slots, pos_span_embeddings=u_a[None, :]
    )
    s_bad = score_trop_fsa(
        prog, eq, doc_bad_same_clause, cfg, slot_embeddings=slots, pos_span_embeddings=u_a[None, :]
    )
    assert s_good > 0.99
    assert s_bad < 0.02


def test_compiler_modes_contractions_and_zero_false_triggers() -> None:
    compiler = CompositionalQueryCompiler()

    pos_queries = [
        "what is the origin of COVID-19",
        "how has lack of testing availability led to underreporting of true incidence of Covid-19?",
        "Who likes Joshua Trees?",
        "are there serological tests that detect antibodies to coronavirus?",
    ]
    for q in pos_queries:
        prog = compiler.compile(q)
        assert prog.mode == MODE_D1_POSITIVE

    assert compiler.compile("Python guides without snakes").mode == MODE_D2_GLOBAL_EXCLUSION
    assert compiler.compile("European cities excluding Paris").mode == MODE_D2_GLOBAL_EXCLUSION
    assert compiler.compile("Apple acquired Beats").mode == MODE_D3_ASYMMETRIC_ORDER
    assert compiler.compile("Nvidia outperformed Intel").mode == MODE_D3_ASYMMETRIC_ORDER
    assert compiler.compile("Which country didn't oppose Germany?").mode == MODE_D4_SCOPED_NEGATION
    assert compiler.compile("What cannot cause arrest?").mode == MODE_D4_SCOPED_NEGATION
    assert compiler.compile("hotels and NOT(pool near noise)").mode == MODE_D4_SCOPED_NEGATION

    stats = compiler.parse_stats.summary()
    assert stats["total_queries"] == len(pos_queries) + 7
    assert stats["mode_counts"][MODE_D1_POSITIVE] == len(pos_queries)
    assert stats["mode_counts"][MODE_D2_GLOBAL_EXCLUSION] == 2
    assert stats["mode_counts"][MODE_D3_ASYMMETRIC_ORDER] == 2
    assert stats["mode_counts"][MODE_D4_SCOPED_NEGATION] == 3
    assert stats["mean_parse_ms"] >= 0.0


def test_widdows_and_metrics_and_mcnemar() -> None:
    dim = 8
    u_pos = _basis(dim, 0)
    u_neg = _basis(dim, 1)
    doc_clean = _make_doc("c", [u_pos])
    doc_mixed = _make_doc("m", [_unit(u_pos + u_neg)])
    eq = _make_query(
        "resorts without beach",
        [u_pos, _basis(dim, 2), u_neg],
        ["resorts", "without", "beach"],
        ["Ġresorts", "Ġwithout", "Ġbeach"],
    )
    prog = CompositionalQueryCompiler().compile(eq.text, eq)
    s_clean = score_widdows_negation(prog, eq, doc_clean, u_pos[None, :], u_neg[None, :])
    s_mixed = score_widdows_negation(prog, eq, doc_mixed, u_pos[None, :], u_neg[None, :])
    assert s_clean > s_mixed

    res = mcnemar_exact_test([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert res["n_a_only_wins"] == 8
    assert res["n_b_only_wins"] == 0
    assert res["p_value"] < 0.01

    assert abs(compute_ndcg_at_k([2, 1, 0], [2, 1, 0], k=3) - 1.0) < 1e-12
    assert abs(compute_precision_at_k([2, 0, 1, 0], k=4) - 0.5) < 1e-12
    assert abs(compute_recall_at_k(["a", "b", "c"], {"b", "d"}, k=2) - 0.5) < 1e-12


def test_dp_2slot_exactness() -> None:
    a = np.asarray([0.0, 0.9, 0.0, 0.0], dtype=np.float32)
    b = np.asarray([0.0, 0.0, 0.0, 0.8], dtype=np.float32)
    delim_clear = np.asarray([0, 0, 0, 0], dtype=np.uint8)
    delim_block = np.asarray([0, 0, 1, 0], dtype=np.uint8)
    assert abs(tropical_ordered_dp_2slot(a, b, delim_clear, gamma_order=0.9) - (0.9 * 0.9 * 0.9 * 0.8)) < 1e-5
    assert tropical_ordered_dp_2slot(a, b, delim_block, gamma_order=0.9) == 0.0

    r = np.asarray([0.0, 0.0, 0.7, 0.0], dtype=np.float32)
    assert abs(tropical_ordered_dp_3slot(a, r, b, delim_clear, gamma_order=0.9) - (0.9 * 0.9 * 0.9 * 0.7 * 0.8)) < 1e-5


def test_real_moderncolbert_end_to_end_integration() -> None:
    encoder = ModernColBERTEncoder(num_threads=4)
    compiler = CompositionalQueryCompiler(skiplist_words=encoder.skiplist_words)

    docs = encoder.encode_documents(
        [
            "In a major deal, Apple acquired Beats in 2014.",
            "In a major deal, Beats acquired Apple in 2014.",
            "Apple announced quarterly results. Meanwhile, Microsoft acquired Beats in 2014.",
        ],
        doc_ids=["fwd", "rev", "xclause"],
    )
    assert docs[0].embeddings.shape[1] == 128
    assert docs[0].index_metadata_bits_per_token == 2
    norms = np.linalg.norm(docs[0].embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)
    assert int(np.sum(docs[2].delim_mask)) >= 1

    eq_pos = encoder.encode_queries(["what is the origin of COVID-19"])[0]
    prog_pos = compiler.compile(eq_pos.text, eq_pos)
    assert prog_pos.mode == MODE_D1_POSITIVE
    assert abs(score_trop_fsa(prog_pos, eq_pos, docs[0]) - score_colbert_maxsim(eq_pos, docs[0])) == 0.0

    eq_ord = encoder.encode_queries(["Apple acquired Beats"])[0]
    prog_ord = compiler.compile(eq_ord.text, eq_ord)
    assert prog_ord.mode == MODE_D3_ASYMMETRIC_ORDER
    slots = encoder.slice_query_slots(eq_ord, prog_ord.ordered_slots)
    cfg = TropFSAConfig(tau_order=0.82, gamma_order=0.92)
    s_fwd = score_trop_fsa(prog_ord, eq_ord, docs[0], cfg, slot_embeddings=slots)
    s_rev = score_trop_fsa(prog_ord, eq_ord, docs[1], cfg, slot_embeddings=slots)
    s_xcl = score_trop_fsa(prog_ord, eq_ord, docs[2], cfg, slot_embeddings=slots)
    assert s_fwd > 0.0
    assert s_rev < s_fwd
    assert s_xcl < s_fwd

    eq_knot = encoder.encode_queries(["Who likes Knot Tying?"])[0]
    prog_knot = compiler.compile(eq_knot.text, eq_knot)
    assert prog_knot.mode == MODE_D1_POSITIVE
    assert abs(score_trop_fsa(prog_knot, eq_knot, docs[0], cfg) - score_colbert_maxsim(eq_knot, docs[0])) == 0.0

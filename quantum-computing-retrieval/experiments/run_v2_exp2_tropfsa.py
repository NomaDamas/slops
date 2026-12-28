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

import csv
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

from huggingface_hub import hf_hub_download
import numpy as np

from qbridge_v2.trop_fsa import (
    BiEncoderAdapter,
    CompiledQueryProgram,
    CompositionalQueryCompiler,
    CrossEncoderReranker,
    DEFAULT_BIENCODER_MODEL,
    DEFAULT_COLBERT_MODEL,
    DEFAULT_CROSS_ENCODER_MODEL,
    EncodedDocument,
    EncodedQuery,
    MODE_D1_POSITIVE,
    MODE_D2_GLOBAL_EXCLUSION,
    MODE_D3_ASYMMETRIC_ORDER,
    MODE_D4_SCOPED_NEGATION,
    ModernColBERTEncoder,
    TropFSAConfig,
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
)

REPO_ROOT = Path("/Volumes/SSD2/quantum-computing-retrieval")
TREC_COVID_JSONL = REPO_ROOT / "data" / "beir_trec_covid_50.jsonl"
RESULTS_DIR = REPO_ROOT / "results"
OUT_JSON = RESULTS_DIR / "v2_exp2_tropfsa.json"
OUT_CSV = RESULTS_DIR / "v2_exp2_tropfsa.csv"

CPU_THREADS = 4
TREC_TOP_M = 20

ENTITIES: tuple[str, ...] = (
    "Apple",
    "Google",
    "Microsoft",
    "Amazon",
    "Nvidia",
    "Oracle",
    "Sony",
    "Intel",
    "Tesla",
    "Pfizer",
    "Boeing",
    "Airbus",
    "Samsung",
    "Toyota",
    "Siemens",
    "Netflix",
    "Adobe",
    "Stripe",
    "Moderna",
    "Cisco",
    "IBM",
    "PayPal",
    "Spotify",
    "Honda",
    "Ford",
)

ASYM_VERBS: tuple[str, ...] = (
    "acquired",
    "sued",
    "defeated",
    "funded",
    "sanctioned",
    "replaced",
    "outperformed",
    "overtook",
    "fined",
    "sponsored",
)

ROLE_PREFIXES: tuple[str, ...] = (
    "According to official regulatory filings,",
    "In a widely circulated industry briefing,",
    "Market analysts formally confirmed that",
    "Regional financial press reported that",
)

ROLE_SUFFIXES: tuple[str, ...] = (
    "during the fourth fiscal quarter.",
    "following six months of formal negotiations.",
    "after an independent committee review.",
    "ahead of the annual shareholder meeting.",
)

SPIKE_BACKGROUNDS: tuple[str, ...] = (
    "Coastal weather forecasts predict gentle sea breezes and mild afternoon temperatures across harbor neighborhoods throughout the coming autumn weekend.",
    "Botanical conservatories maintain humid glasshouses filled with tropical ferns, cedar benches, moss pathways, and seasonal orchids for public visitors.",
    "Traditional sourdough bakers ferment flour, filtered water, and sea salt overnight before shaping rustic loaves inside preheated hearth ovens.",
    "Geological surveys across alpine limestone ridges catalog ancient glacial striations, clear meltwater streams, and layered sedimentary outcrops.",
    "Municipal librarians reorganize archival maps, wooden reading tables, and microfiche cabinets to improve natural daylight near the east courtyard.",
    "Amateur astronomers calibrate portable refractor telescopes on clear mountain plateaus to photograph lunar craters and distant globular clusters.",
)

EXCLUSION_SCENARIOS: tuple[tuple[str, str, str], ...] = (
    (
        "alpine mountain resorts",
        "beach",
        "High-altitude timber lodges situated along snow-fed glacial valleys offer panoramic ridge views, heated stone hearths, cedar saunas, and guided ski touring trails. Guests appreciate quiet pine forests, crisp morning air, well-maintained gondola lifts, and locally roasted mountain coffee served inside sunlit dining rooms overlooking granite peaks. Seasonal itineraries feature snowshoe excursions, alpine wildflower meadows in summer, mountain biking singletrack, and evening astronomy talks led by resident naturalists. Architecture emphasizes reclaimed larch beams, wool textiles, triple-glazed windows, and passive solar heating designed for winter comfort. Families value ski-in equipment lockers, certified avalanche safety briefings, warm herbal baths, and shuttle connections to historic railway villages. Independent travelers frequently praise the unhurried pace, clear trail maps, acoustic tranquility, hearty regional stews, and attentive front-desk staff who arrange private backcountry guides without crowds or coastal humidity.",
    ),
    (
        "quiet boutique hotels in Kyoto",
        "nightclub",
        "Restored wooden machiya townhouses tucked beside mossy temple alleys provide serene tatami suites, cedar soaking tubs, and private courtyard rock gardens. Morning service features seasonal kaiseki breakfasts with simmered bamboo shoots, roasted green tea, and handmade pottery crafted by neighborhood artisans. Guests stroll at dawn along stone footpaths toward Zen pavilions, quiet riverbanks, and traditional paper workshops far from crowded commercial avenues. Sound-insulated shoji screens, soft lantern lighting, cotton yukata robes, and curated architectural libraries cultivate a restful sanctuary after long days exploring shrines and botanical gardens. Concierge hosts arrange private tea ceremonies, bicycle rentals along canal paths, calligraphy lessons, and reservations at family-run noodle counters. Reviewers consistently highlight the meditative atmosphere, spotless minimalist interiors, gentle bell chimes at dusk, and restorative sleep quality in every season.",
    ),
    (
        "beginner Python programming tutorials",
        "snakes",
        "Structured introductory coding guides walk new developers through variables, control flow, list comprehensions, functions, file handling, and automated unit testing. Clear step-by-step notebooks demonstrate virtual environments, package management, debugging tracebacks, and clean code style using concise real-world scripts. Learners practice building command-line utilities, parsing structured JSON logs, plotting CSV tables, and writing modular classes with explicit type annotations. Each chapter pairs readable code blocks with short verification exercises that reinforce algorithmic thinking, dictionary lookups, recursion basics, and standard library modules such as pathlib, dataclasses, and itertools. Instructors emphasize incremental problem decomposition, readable naming conventions, reproducible test suites, and practical error handling for everyday software engineering tasks. Self-paced students commend the gentle learning curve, zero assumed background, annotated solutions, and immediate applicability to data analysis and automation workflows.",
    ),
    (
        "gluten-free pasta dinner recipes",
        "wheat",
        "Weeknight culinary collections showcase bronze-die brown rice rigatoni, red lentil penne, and chickpea fusilli paired with slow-simmered roasted tomato basil sauces. Careful timing notes explain salted boiling ratios, gentle stirring techniques, and starchy cooking-water emulsification so alternative noodles retain firm al dente texture. Flavorful Mediterranean combinations include toasted pine nuts, sauteed garlic spinach, charred cherry tomatoes, lemon zest, fresh ricotta, and extra-virgin olive oil. Detailed pantry checklists verify certified cross-contact-safe broths, herb blends, aged cheeses, and cornmeal coatings suitable for celiac households. Home cooks appreciate twenty-minute skillet variations, meal-prep storage guidance, balanced protein counts, and crisp vegetable side salads that round out comforting family suppers. Testers report vibrant restaurant-grade flavor, reliable sauce adhesion, and zero gummy clumping across every batch.",
    ),
    (
        "electric commuter bicycles",
        "gasoline",
        "Lightweight urban pedal-assist frames integrate removable lithium-ion battery packs, whisper-quiet mid-drive torque sensors, hydraulic disc brakes, and puncture-resistant touring tires. Daily riders glide up steep neighborhood hills with smooth proportional assistance while arriving at office buildings refreshed and free of exhaust odor. Built-in fenders, bright dynamo-style LED headlamps, rear cargo pannier racks, and upright ergonomic handlebars support year-round commuting in rain or twilight. Smart handlebar displays track remaining range, cadence efficiency, regenerative coasting status, and customizable assist modes for bike lanes and greenways. Simple home wall-outlet charging restores full capacity within four hours at pennies per trip, while belt-drive drivetrains eliminate greasy chain maintenance. City cyclists praise predictable braking, nimble traffic handling, low operating costs, and silent zero-emission neighborhood travel.",
    ),
    (
        "classical violin chamber concerts",
        "drums",
        "Intimate wood-paneled recital halls showcase string quartets, solo baroque sonatas, and piano trios performing works by Mozart, Schubert, Brahms, and Ravel. Natural room acoustics allow every nuanced bow stroke, warm cello resonance, delicate viola counterpoint, and crystalline upper-register phrasing to carry effortlessly without electronic amplification. Program notes trace historical manuscripts, period gut-string articulations, and interpretive choices that illuminate thematic interplay among the four acoustic instruments. Listeners seated in horseshoe balconies enjoy unobstructed sightlines to expressive ensemble cues, synchronized breath intakes, and subtle dynamic tapers during hushed adagio movements. Post-concert salon discussions invite conservatory soloists to demonstrate luthiery acoustics, phrasing architecture, and historical score editions. Season subscribers celebrate the contemplative focus, refined tonal blend, and unhurried elegance of live chamber repertoire.",
    ),
    (
        "cold-weather hiking trails",
        "desert",
        "Subalpine forest loops wind beneath snow-dusted spruce canopies, frozen waterfalls, and timber footbridges crossing brisk mountain creeks. Well-blazed winter routes accommodate microspikes, insulated gaiters, trekking poles, and layered merino wool shells for crisp sub-freezing mornings. Trailhead kiosks post current snowpack depth, bridge clearance alerts, wind-chill advisories, and heated warming-hut locations along higher ridge junctions. Hikers spot snowshoe hare tracks, pine grosbeaks, frost-rimmed moss boulders, and clear views of distant glaciated summits framed by blue winter skies. Pack checklists highlight insulated thermos flasks, wool glove liners, compact headlamps for early twilight, and emergency bivvy shelters. Experienced cold-climate walkers commend the firm packed tread, peaceful winter solitude, sparkling ice formations, and invigorating evergreen air.",
    ),
    (
        "minimalist wooden office desks",
        "glass",
        "Hand-finished solid walnut and white oak writing tables feature clean mortise-and-tenon joinery, chamfered edges, and matte plant-oil finishes that age gracefully over decades. Concealed under-desk cable trays, felt-lined pencil drawers, and modular monitor risers keep home workspaces organized and visually calm during deep analytical work. Sustainable forestry certifications guarantee kiln-dried hardwood stability, sturdy tapered legs, and warm tactile grain beneath forearms throughout long coding or writing sessions. Thoughtful proportions accommodate dual monitors, mechanical keyboards, desk lamps, and notebooks while preserving generous legroom in compact apartments. Assembly requires only brass-threaded steel brackets and simple hex fasteners for rock-solid wobble-free rigidity. Architects and remote engineers praise the natural warmth, glare-free matte surface, repairable heirloom craftsmanship, and timeless Scandinavian silhouette.",
    ),
    (
        "indoor shade houseplants",
        "cactus",
        "Low-light foliage collections highlight cast-iron plants, peace lilies, Chinese evergreens, pothos vines, and parlor palms that flourish beside north-facing apartment windows. Practical care calendars cover breathable terracotta pots, peat-free bark mixes, gentle weekly watering checks, and misting routines that keep broad emerald leaves glossy through winter heating seasons. Slow-growing tropical understory species adapt gracefully to indirect hallway brightness, office bookshelves, and shaded living-room corners without stretching toward sunbeams. Propagation guides explain clean stem cuttings in glass jars, root division during spring repotting, and mild organic liquid fertilizers diluted for steady leaf growth. Apartment gardeners value the lush air-softening greenery, forgiving hydration rhythm, pet-safe variety charts, and calm biophilic texture.",
    ),
    (
        "nonfiction astronomy books",
        "astrology",
        "Peer-reviewed popular astrophysics volumes explain stellar nucleosynthesis, exoplanet transit spectroscopy, cosmic microwave background measurements, and gravitational-wave interferometry in accessible prose. Clear diagrams illustrate orbital mechanics, Hertzsprung-Russell evolutionary tracks, radio-telescope baseline arrays, and infrared deep-field observations captured by spaceborne observatories. Authors recount the engineering discipline behind mirror polishing, cryogenic detectors, spectrograph calibration, and international data archives shared openly with researchers worldwide. Annotated bibliographies direct curious readers to primary observatory papers, open sky-survey catalogs, and verifiable mathematical appendices covering redshift and parallax calculations. Science educators recommend these titles for rigorous empirical methodology, lucid physical intuition, accurate historical timelines, and infectious enthusiasm for observational cosmology.",
    ),
    (
        "decaf herbal evening teas",
        "caffeine",
        "Whole-blossom botanical infusions blend Egyptian chamomile flowers, lemon balm leaves, linden blossoms, peppermint, and dried ginger root for soothing bedtime rituals. Steeping guides specify covered porcelain teapots, five-minute infusion intervals, and filtered simmering water to preserve delicate aromatic essential oils without bitterness. Small-batch organic farms dry intact petals in shaded barns so every mug pours bright golden liquor with gentle honeyed florals and warm citrus notes. Tasting flights compare single-origin rooibos, roasted barley mugicha, hibiscus berry blends, and lavender oat-straw tisanes suited for late-night reading. Sleep-conscious tea drinkers praise the clean palate, zero jittery aftereffects, compostable loose-leaf packaging, and calming evening aroma.",
    ),
    (
        "family strategy board games",
        "gambling",
        "Cooperative and euro-style tabletop titles invite multi-generational players to build railway networks, cultivate botanical gardens, restore wildlife habitats, and trade ceramic tiles across colorful modular boards. Clean iconography and ten-minute rulebooks let children and grandparents grasp turn sequencing immediately while offering rewarding long-term tactical planning. Victory depends on resource timing, spatial pattern optimization, shared goal coordination, and creative route drafting rather than high-stakes wagers or player elimination. Sturdy wooden meeples, linen-finish cards, recessed player trays, and scalable two-to-five-player boards ensure crisp setup and high replayability on rainy weekends. Parents and educators appreciate the constructive table talk, arithmetic practice, respectful competition, and satisfying forty-five-minute play sessions.",
    ),
    (
        "organic cotton winter blankets",
        "polyester",
        "Heirloom loom-woven bed throws spun from long-staple unbleached cotton deliver breathable loft, cozy thermal insulation, and soft brushed flannel texture across frosty nights. Heavyweight waffle and herringbone weaves trap gentle warmth naturally while allowing moisture vapor to disperse so sleepers stay comfortable without overheating. Certified plant-based dyes produce muted oatmeal, sage, terracotta, and indigo tones that soften progressively after every cool-water wash cycle. Reinforced mitered hems, dense yarn ply, and zero static cling make these breathable layers ideal for sensitive skin, guest bedrooms, and reading armchairs. Textile reviewers applaud the substantial drape, biodegradable natural fibers, durable stitching, and odor-resistant freshness year after year.",
    ),
    (
        "acoustic folk guitar lessons",
        "synthesizer",
        "Progressive fingerstyle curricula guide players through open-chord transitions, alternating thumb basslines, Travis picking patterns, alternate DADGAD tunings, and expressive capo voicings. High-resolution camera angles isolate right-hand nail angle, relaxed wrist posture, clean fret-hand muting, and natural wooden soundboard dynamics across spruce and mahogany dreadnoughts. Practice tracks pair steady wooden metronome clicks with traditional Appalachian ballads, Celtic airs, and modern singer-songwriter accompaniment patterns. Printable tablature booklets annotate hammer-ons, pull-offs, harmonic chimes, and ergonomic chord inversions that let solo guitarists fill an entire parlor with rich organic resonance. Adult learners praise the clear pacing, ear-training drills, warm unplugged tone focus, and immediate campfire repertoire.",
    ),
    (
        "solar-powered camping lanterns",
        "kerosene",
        "Compact collapsible backpacking lights pair monocrystalline photovoltaic panels with warm high-CRI LED diffusers, rechargeable LiFePO4 cells, and weatherproof silicone housings. Daylight panel exposure atop tent guylines or backpack lids replenishes multi-night camp illumination with zero fumes, zero soot, and zero liquid fuel canisters to pack. Three dimmable brightness modes transition cleanly from cooking-table floodlight to gentle amber tent reading glow and emergency beacon flashing. Integrated folding hooks, lightweight impact-resistant frames, and USB power-bank ports add dependable utility during multi-day trail trips and household power outages. Backcountry travelers commend the silent clean operation, featherweight pack profile, safe enclosed lens, and dependable dawn-to-dusk runtime.",
    ),
)


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run_exp2a_nevir(
    encoder: ModernColBERTEncoder,
    ce_reranker: CrossEncoderReranker,
) -> dict[str, Any]:
    print("[V2-Exp 2A] Loading real orionweller/NevIR (validation + test)...", flush=True)
    val_path = hf_hub_download("orionweller/NevIR", "validation.jsonl", repo_type="dataset")
    test_path = hf_hub_download("orionweller/NevIR", "test.jsonl", repo_type="dataset")
    val_rows = _load_jsonl(val_path)
    test_rows = _load_jsonl(test_path)

    compiler_val = CompositionalQueryCompiler(skiplist_words=encoder.skiplist_words)
    val_unique_docs = list(dict.fromkeys([r["doc1"] for r in val_rows] + [r["doc2"] for r in val_rows]))
    val_doc_idx = {d: i for i, d in enumerate(val_unique_docs)}
    val_docs = encoder.encode_documents(val_unique_docs, [f"val_{i}" for i in range(len(val_unique_docs))], batch_size=32)
    val_q1 = encoder.encode_queries([r["q1"] for r in val_rows], batch_size=64)
    val_q2 = encoder.encode_queries([r["q2"] for r in val_rows], batch_size=64)
    val_p1 = [compiler_val.compile(r["q1"], eq) for r, eq in zip(val_rows, val_q1)]
    val_p2 = [compiler_val.compile(r["q2"], eq) for r, eq in zip(val_rows, val_q2)]

    best_sm_w = 1.0
    best_sm_acc = -1.0
    for w_cand in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        hits = 0
        for i, r in enumerate(val_rows):
            d1 = val_docs[val_doc_idx[r["doc1"]]]
            d2 = val_docs[val_doc_idx[r["doc2"]]]
            ok1 = score_signed_maxsim(val_p1[i], val_q1[i], d1, w_cand) > score_signed_maxsim(val_p1[i], val_q1[i], d2, w_cand)
            ok2 = score_signed_maxsim(val_p2[i], val_q2[i], d2, w_cand) > score_signed_maxsim(val_p2[i], val_q2[i], d1, w_cand)
            hits += int(ok1 and ok2)
        acc = float(hits) / float(len(val_rows))
        if acc > best_sm_acc:
            best_sm_acc = acc
            best_sm_w = w_cand

    best_ex_params = (0.72, 1.0)
    best_ex_acc = -1.0
    for tau_c in (0.55, 0.65, 0.72, 0.78):
        for beta_c in (0.5, 1.0, 2.0, 3.0):
            hits = 0
            for i, r in enumerate(val_rows):
                d1 = val_docs[val_doc_idx[r["doc1"]]]
                d2 = val_docs[val_doc_idx[r["doc2"]]]
                ok1 = score_excise_intervention(val_p1[i], val_q1[i], d1, tau_c, beta_c) > score_excise_intervention(val_p1[i], val_q1[i], d2, tau_c, beta_c)
                ok2 = score_excise_intervention(val_p2[i], val_q2[i], d2, tau_c, beta_c) > score_excise_intervention(val_p2[i], val_q2[i], d1, tau_c, beta_c)
                hits += int(ok1 and ok2)
            acc = float(hits) / float(len(val_rows))
            if acc > best_ex_acc:
                best_ex_acc = acc
                best_ex_params = (tau_c, beta_c)

    best_tf_cfg = TropFSAConfig()
    best_tf_acc = -1.0
    for tau_c in (0.55, 0.65, 0.72, 0.78):
        for beta_c in (0.5, 1.0, 2.0):
            for alpha_c in (0.0, 0.15, 0.35, 0.75):
                for gamma_c in (0.85, 0.90, 0.95):
                    cfg_cand = TropFSAConfig(
                        tau_veto=tau_c,
                        beta_veto=beta_c,
                        alpha_neg_match=alpha_c,
                        gamma_doc_neg=gamma_c,
                        signed_maxsim_weight=best_sm_w,
                        excise_tau=best_ex_params[0],
                        excise_beta=best_ex_params[1],
                    )
                    hits = 0
                    for i, r in enumerate(val_rows):
                        d1 = val_docs[val_doc_idx[r["doc1"]]]
                        d2 = val_docs[val_doc_idx[r["doc2"]]]
                        ok1 = score_trop_fsa(val_p1[i], val_q1[i], d1, cfg_cand) > score_trop_fsa(val_p1[i], val_q1[i], d2, cfg_cand)
                        ok2 = score_trop_fsa(val_p2[i], val_q2[i], d2, cfg_cand) > score_trop_fsa(val_p2[i], val_q2[i], d1, cfg_cand)
                        hits += int(ok1 and ok2)
                    acc = float(hits) / float(len(val_rows))
                    if acc > best_tf_acc:
                        best_tf_acc = acc
                        best_tf_cfg = cfg_cand

    print(
        f"[V2-Exp 2A] Calibrated strictly on NevIR validation (n={len(val_rows)}): "
        f"SignedMaxSim w={best_sm_w} ({best_sm_acc:.4f}), "
        f"EXCISE tau/beta={best_ex_params} ({best_ex_acc:.4f}), "
        f"TropFSA tau={best_tf_cfg.tau_veto} beta={best_tf_cfg.beta_veto} "
        f"alpha={best_tf_cfg.alpha_neg_match} gamma={best_tf_cfg.gamma_doc_neg} ({best_tf_acc:.4f})",
        flush=True,
    )

    test_unique_docs = list(dict.fromkeys([r["doc1"] for r in test_rows] + [r["doc2"] for r in test_rows]))
    test_doc_idx = {d: i for i, d in enumerate(test_unique_docs)}
    print(f"[V2-Exp 2A] Encoding {len(test_unique_docs)} unique NevIR test docs & {2*len(test_rows)} test queries...", flush=True)
    t_enc_d0 = time.perf_counter()
    test_docs = encoder.encode_documents(test_unique_docs, [f"test_{i}" for i in range(len(test_unique_docs))], batch_size=32)
    doc_enc_ms = (time.perf_counter() - t_enc_d0) * 1000.0

    t_enc_q0 = time.perf_counter()
    test_q1 = encoder.encode_queries([r["q1"] for r in test_rows], batch_size=64)
    test_q2 = encoder.encode_queries([r["q2"] for r in test_rows], batch_size=64)
    q_enc_ms_per_query = ((time.perf_counter() - t_enc_q0) * 1000.0) / float(2 * len(test_rows))

    compiler_test = CompositionalQueryCompiler(skiplist_words=encoder.skiplist_words)
    test_p1 = [compiler_test.compile(r["q1"], eq) for r, eq in zip(test_rows, test_q1)]
    test_p2 = [compiler_test.compile(r["q2"], eq) for r, eq in zip(test_rows, test_q2)]

    method_names = [
        "GTE-ModernColBERT-v1 (MaxSim)",
        "Raw Sum-Product MPO-FSA",
        "Widdows (2003) Orthogonal Subspace",
        "UMass Signed MaxSim (arXiv:2607.05803)",
        "EXCISE Intervention (arXiv:2608.05497)",
        "Trop-FSA (Ours)",
    ]
    pair_correct: dict[str, list[int]] = {m: [] for m in method_names}
    q1_correct: dict[str, list[int]] = {m: [] for m in method_names}
    q2_correct: dict[str, list[int]] = {m: [] for m in method_names}
    score_time_ms: dict[str, float] = {m: 0.0 for m in method_names}

    def eval_method_all(method_name: str) -> None:
        t0 = time.perf_counter()
        c_pair: list[int] = []
        c_q1: list[int] = []
        c_q2: list[int] = []
        for i, r in enumerate(test_rows):
            d1 = test_docs[test_doc_idx[r["doc1"]]]
            d2 = test_docs[test_doc_idx[r["doc2"]]]
            if method_name == "GTE-ModernColBERT-v1 (MaxSim)":
                s11, s12 = score_colbert_maxsim(test_q1[i], d1), score_colbert_maxsim(test_q1[i], d2)
                s21, s22 = score_colbert_maxsim(test_q2[i], d1), score_colbert_maxsim(test_q2[i], d2)
            elif method_name == "Raw Sum-Product MPO-FSA":
                s11, s12 = score_raw_sum_product_mpo(test_p1[i], test_q1[i], d1), score_raw_sum_product_mpo(test_p1[i], test_q1[i], d2)
                s21, s22 = score_raw_sum_product_mpo(test_p2[i], test_q2[i], d1), score_raw_sum_product_mpo(test_p2[i], test_q2[i], d2)
            elif method_name == "Widdows (2003) Orthogonal Subspace":
                s11, s12 = score_widdows_negation(test_p1[i], test_q1[i], d1), score_widdows_negation(test_p1[i], test_q1[i], d2)
                s21, s22 = score_widdows_negation(test_p2[i], test_q2[i], d1), score_widdows_negation(test_p2[i], test_q2[i], d2)
            elif method_name == "UMass Signed MaxSim (arXiv:2607.05803)":
                s11 = score_signed_maxsim(test_p1[i], test_q1[i], d1, best_sm_w)
                s12 = score_signed_maxsim(test_p1[i], test_q1[i], d2, best_sm_w)
                s21 = score_signed_maxsim(test_p2[i], test_q2[i], d1, best_sm_w)
                s22 = score_signed_maxsim(test_p2[i], test_q2[i], d2, best_sm_w)
            elif method_name == "EXCISE Intervention (arXiv:2608.05497)":
                s11 = score_excise_intervention(test_p1[i], test_q1[i], d1, best_ex_params[0], best_ex_params[1])
                s12 = score_excise_intervention(test_p1[i], test_q1[i], d2, best_ex_params[0], best_ex_params[1])
                s21 = score_excise_intervention(test_p2[i], test_q2[i], d1, best_ex_params[0], best_ex_params[1])
                s22 = score_excise_intervention(test_p2[i], test_q2[i], d2, best_ex_params[0], best_ex_params[1])
            else:
                s11 = score_trop_fsa(test_p1[i], test_q1[i], d1, best_tf_cfg)
                s12 = score_trop_fsa(test_p1[i], test_q1[i], d2, best_tf_cfg)
                s21 = score_trop_fsa(test_p2[i], test_q2[i], d1, best_tf_cfg)
                s22 = score_trop_fsa(test_p2[i], test_q2[i], d2, best_tf_cfg)
            ok1 = int(s11 > s12)
            ok2 = int(s22 > s21)
            c_q1.append(ok1)
            c_q2.append(ok2)
            c_pair.append(int(ok1 and ok2))
        elapsed = (time.perf_counter() - t0) * 1000.0
        score_time_ms[method_name] = elapsed / float(2 * len(test_rows))
        pair_correct[method_name] = c_pair
        q1_correct[method_name] = c_q1
        q2_correct[method_name] = c_q2

    for m in method_names:
        eval_method_all(m)

    ce_name = "BAAI/bge-reranker-v2-m3 (568M CE)"
    print(f"[V2-Exp 2A] Running real 568M {ce_name} on all {len(test_rows)} NevIR test pairs ({4*len(test_rows)} q-d pairs)...", flush=True)
    ce_pairs: list[tuple[str, str]] = []
    for r in test_rows:
        ce_pairs.extend([(r["q1"], r["doc1"]), (r["q1"], r["doc2"]), (r["q2"], r["doc1"]), (r["q2"], r["doc2"])])
    ce_scores, ce_elapsed_ms = ce_reranker.score_pairs(ce_pairs, batch_size=32, max_length=512)
    ce_q1_c: list[int] = []
    ce_q2_c: list[int] = []
    ce_pair_c: list[int] = []
    for i in range(len(test_rows)):
        s11, s12, s21, s22 = ce_scores[4 * i : 4 * i + 4]
        ok1 = int(s11 > s12)
        ok2 = int(s22 > s21)
        ce_q1_c.append(ok1)
        ce_q2_c.append(ok2)
        ce_pair_c.append(int(ok1 and ok2))
    pair_correct[ce_name] = ce_pair_c
    q1_correct[ce_name] = ce_q1_c
    q2_correct[ce_name] = ce_q2_c
    score_time_ms[ce_name] = ce_elapsed_ms / float(2 * len(test_rows))

    all_methods = method_names + [ce_name]
    explicit_neg_mask = np.asarray(
        [
            int((test_p1[i].mode != MODE_D1_POSITIVE) or (test_p2[i].mode != MODE_D1_POSITIVE))
            for i in range(len(test_rows))
        ],
        dtype=np.int8,
    )
    xor_neg_mask = np.asarray(
        [
            int((test_p1[i].mode != MODE_D1_POSITIVE) != (test_p2[i].mode != MODE_D1_POSITIVE))
            for i in range(len(test_rows))
        ],
        dtype=np.int8,
    )

    parse_summary = compiler_test.parse_stats.summary()
    methods_summary: dict[str, Any] = {}
    for m in all_methods:
        arr = np.asarray(pair_correct[m], dtype=np.int8)
        q1_arr = np.asarray(q1_correct[m], dtype=np.int8)
        q2_arr = np.asarray(q2_correct[m], dtype=np.int8)
        is_ce = m == ce_name
        total_ms_per_q = (
            score_time_ms[m]
            if is_ce
            else q_enc_ms_per_query + parse_summary["mean_parse_ms"] + score_time_ms[m]
        )
        methods_summary[m] = {
            "pairwise_accuracy": float(np.mean(arr)),
            "q1_accuracy": float(np.mean(q1_arr)),
            "q2_accuracy": float(np.mean(q2_arr)),
            "explicit_neg_subset_accuracy": float(np.mean(arr[explicit_neg_mask == 1])),
            "xor_neg_subset_accuracy": float(np.mean(arr[xor_neg_mask == 1])),
            "score_only_ms_per_query": float(score_time_ms[m]),
            "end_to_end_ms_per_query": float(total_ms_per_q),
        }

    mcnemar_vs_tropfsa: dict[str, Any] = {}
    tf_arr = pair_correct["Trop-FSA (Ours)"]
    for m in all_methods:
        if m == "Trop-FSA (Ours)":
            continue
        mcnemar_vs_tropfsa[m] = {
            "all_test": mcnemar_exact_test(tf_arr, pair_correct[m]),
            "explicit_neg_subset": mcnemar_exact_test(
                [tf_arr[i] for i in range(len(test_rows)) if explicit_neg_mask[i] == 1],
                [pair_correct[m][i] for i in range(len(test_rows)) if explicit_neg_mask[i] == 1],
            ),
        }

    for m, stats in methods_summary.items():
        print(
            f"  [NevIR Test] {m:40s} | PairAcc={stats['pairwise_accuracy']:.4f} "
            f"(ExplicitNeg={stats['explicit_neg_subset_accuracy']:.4f}) | "
            f"score={stats['score_only_ms_per_query']:.3f} ms/q | e2e={stats['end_to_end_ms_per_query']:.2f} ms/q",
            flush=True,
        )

    return {
        "dataset": "orionweller/NevIR",
        "n_validation_pairs": len(val_rows),
        "n_test_pairs": len(test_rows),
        "n_explicit_neg_test_pairs": int(np.sum(explicit_neg_mask)),
        "n_xor_neg_test_pairs": int(np.sum(xor_neg_mask)),
        "random_baseline_pairwise_accuracy": 0.25,
        "calibration_strictly_on_validation": {
            "signed_maxsim_neg_weight": float(best_sm_w),
            "signed_maxsim_val_acc": float(best_sm_acc),
            "excise_tau": float(best_ex_params[0]),
            "excise_beta": float(best_ex_params[1]),
            "excise_val_acc": float(best_ex_acc),
            "trop_fsa_tau_veto": float(best_tf_cfg.tau_veto),
            "trop_fsa_beta_veto": float(best_tf_cfg.beta_veto),
            "trop_fsa_alpha_neg_match": float(best_tf_cfg.alpha_neg_match),
            "trop_fsa_gamma_doc_neg": float(best_tf_cfg.gamma_doc_neg),
            "trop_fsa_val_acc": float(best_tf_acc),
        },
        "test_doc_encode_total_ms": float(doc_enc_ms),
        "test_query_encode_ms_per_query": float(q_enc_ms_per_query),
        "parse_stats_test": parse_summary,
        "methods": methods_summary,
        "mcnemar_trop_fsa_vs": mcnemar_vs_tropfsa,
        "calibrated_config": {
            "tau_veto": float(best_tf_cfg.tau_veto),
            "beta_veto": float(best_tf_cfg.beta_veto),
            "alpha_neg_match": float(best_tf_cfg.alpha_neg_match),
            "gamma_doc_neg": float(best_tf_cfg.gamma_doc_neg),
            "tau_order": float(best_tf_cfg.tau_order),
            "gamma_order": float(best_tf_cfg.gamma_order),
            "signed_maxsim_weight": float(best_sm_w),
            "excise_tau": float(best_ex_params[0]),
            "excise_beta": float(best_ex_params[1]),
        },
    }


def _build_compositional_suites() -> dict[str, list[dict[str, Any]]]:
    rng = np.random.default_rng(2026)

    role_pairs: list[dict[str, Any]] = []
    seen_role: set[tuple[str, str, str]] = set()
    while len(role_pairs) < 100:
        a, b = rng.choice(ENTITIES, size=2, replace=False)
        verb = str(rng.choice(ASYM_VERBS))
        key = (str(a), verb, str(b))
        if key in seen_role:
            continue
        seen_role.add(key)
        pref = ROLE_PREFIXES[len(role_pairs) % len(ROLE_PREFIXES)]
        suff = ROLE_SUFFIXES[len(role_pairs) % len(ROLE_SUFFIXES)]
        role_pairs.append(
            {
                "query": f"{a} {verb} {b}",
                "doc_pos": f"{pref} {a} {verb} {b} {suff}",
                "doc_neg": f"{pref} {b} {verb} {a} {suff}",
            }
        )

    clause_pairs: list[dict[str, Any]] = []
    seen_clause: set[tuple[str, str, str, str]] = set()
    while len(clause_pairs) < 100:
        a, b, c = rng.choice(ENTITIES, size=3, replace=False)
        verb = str(rng.choice(ASYM_VERBS))
        key4 = (str(a), verb, str(b), str(c))
        if key4 in seen_clause:
            continue
        seen_clause.add(key4)
        suff = ROLE_SUFFIXES[len(clause_pairs) % len(ROLE_SUFFIXES)]
        clause_pairs.append(
            {
                "query": f"{a} {verb} {b}",
                "doc_pos": f"In a confirmed statement, {a} {verb} {b} {suff}",
                "doc_neg": f"In a confirmed statement, {a} announced routine quarterly results. Meanwhile, {c} {verb} {b} {suff}",
            }
        )

    excl_phrasings = (
        "{topic} without {forb}",
        "{topic} excluding {forb}",
        "{topic} except {forb}",
        "{topic} and not {forb}",
    )
    excl_pairs: list[dict[str, Any]] = []
    for idx_s, (topic, forb, long_body) in enumerate(EXCLUSION_SCENARIOS):
        for p_idx, tmpl in enumerate(excl_phrasings):
            q = tmpl.format(topic=topic, forb=forb)
            doc_pos = f"Comprehensive guide to {topic}. {long_body}"
            doc_neg = f"Compact guide to {topic} featuring prominent {forb} options and highlighted {forb} amenities."
            excl_pairs.append(
                {
                    "query": q,
                    "doc_pos": doc_pos,
                    "doc_neg": doc_neg,
                    "scenario_id": idx_s * 4 + p_idx,
                }
            )

    spike_pairs: list[dict[str, Any]] = []
    seen_spike: set[tuple[str, str, str]] = set()
    while len(spike_pairs) < 60:
        a, b = rng.choice(ENTITIES, size=2, replace=False)
        verb = str(rng.choice(ASYM_VERBS))
        key3 = (str(a), verb, str(b))
        if key3 in seen_spike:
            continue
        seen_spike.add(key3)
        pref = ROLE_PREFIXES[len(spike_pairs) % len(ROLE_PREFIXES)]
        suff = ROLE_SUFFIXES[len(spike_pairs) % len(ROLE_SUFFIXES)]
        bg = SPIKE_BACKGROUNDS[len(spike_pairs) % len(SPIKE_BACKGROUNDS)]
        spike_pairs.append(
            {
                "query": f"{a} {verb} {b}",
                "doc_pos": f"{pref} {a} {verb} {b} {suff}",
                "doc_bg": bg,
            }
        )

    return {
        "asymmetric_role_swaps": role_pairs,
        "cross_clause_boundary_traps": clause_pairs,
        "exclusion_length_bias": excl_pairs,
        "centroid_spike_attack": spike_pairs,
    }


def run_exp2b_compositional(
    encoder: ModernColBERTEncoder,
    ce_reranker: CrossEncoderReranker,
    calibrated_cfg: TropFSAConfig,
) -> dict[str, Any]:
    print("[V2-Exp 2B] Running Real-Encoder 4-Suite Compositional Diagnostics...", flush=True)
    suites = _build_compositional_suites()
    compiler = CompositionalQueryCompiler(skiplist_words=encoder.skiplist_words)
    excl_cfg = calibrated_cfg

    methods_vec = [
        "GTE-ModernColBERT-v1 (MaxSim)",
        "Raw Sum-Product MPO-FSA",
        "Widdows (2003) Orthogonal Subspace",
        "UMass Signed MaxSim (arXiv:2607.05803)",
        "EXCISE Intervention (arXiv:2608.05497)",
        "Trop-FSA (Ours)",
    ]
    ce_name = "BAAI/bge-reranker-v2-m3 (568M CE)"

    suite_outputs: dict[str, Any] = {}

    for suite_name, rows in suites.items():
        n = len(rows)
        queries = [r["query"] for r in rows]
        eqs = encoder.encode_queries(queries, batch_size=64)
        progs = [compiler.compile(q, eq) for q, eq in zip(queries, eqs)]

        pos_docs = encoder.encode_documents([r["doc_pos"] for r in rows], [f"{suite_name}_p_{i}" for i in range(n)], batch_size=32)

        if suite_name == "centroid_spike_attack":
            bg_docs = encoder.encode_documents([r["doc_bg"] for r in rows], [f"{suite_name}_bg_{i}" for i in range(n)], batch_size=32)
            neg_docs: list[EncodedDocument] = []
            for i in range(n):
                bg = bg_docs[i]
                spike = eqs[i].pooled
                ins = min(4, len(bg.embeddings))
                emb_s = np.vstack([bg.embeddings[:ins], spike[None, :], bg.embeddings[ins:]]).astype(np.float32)
                del_s = np.concatenate([bg.delim_mask[:ins], np.asarray([0], dtype=np.uint8), bg.delim_mask[ins:]])
                neg_s = np.concatenate([bg.neg_cue_mask[:ins], np.asarray([0], dtype=np.uint8), bg.neg_cue_mask[ins:]])
                pool_s = np.mean(emb_s, axis=0)
                pool_s = (pool_s / max(1e-12, float(np.linalg.norm(pool_s)))).astype(np.float32)
                neg_docs.append(
                    EncodedDocument(
                        doc_id=f"{suite_name}_spike_{i}",
                        embeddings=emb_s,
                        delim_mask=del_s,
                        neg_cue_mask=neg_s,
                        tokens=bg.tokens[:ins] + ("<spike>",) + bg.tokens[ins:],
                        pooled=pool_s,
                    )
                )
        else:
            neg_docs = encoder.encode_documents([r["doc_neg"] for r in rows], [f"{suite_name}_n_{i}" for i in range(n)], batch_size=32)

        slot_embs_list: list[list[np.ndarray] | None] = [None] * n
        pos_span_list: list[np.ndarray | None] = [None] * n
        neg_span_list: list[np.ndarray | None] = [None] * n

        if suite_name in ("asymmetric_role_swaps", "cross_clause_boundary_traps", "centroid_spike_attack"):
            for i in range(n):
                if progs[i].ordered_slots:
                    slot_embs_list[i] = encoder.slice_query_slots(eqs[i], progs[i].ordered_slots)
        elif suite_name == "exclusion_length_bias":
            pos_spans = encoder.encode_span_tokens([p.positive_text for p in progs], batch_size=64)
            neg_spans = encoder.encode_span_tokens([p.negated_text for p in progs], batch_size=64)
            for i in range(n):
                pos_span_list[i] = pos_spans[i]
                neg_span_list[i] = neg_spans[i]

        per_method_correct: dict[str, list[int]] = {}
        per_method_summary: dict[str, Any] = {}

        for m in methods_vec:
            t0 = time.perf_counter()
            corr: list[int] = []
            pos_scores: list[float] = []
            neg_scores: list[float] = []
            for i in range(n):
                p = progs[i]
                eq = eqs[i]
                dp = pos_docs[i]
                dn = neg_docs[i]
                sl = slot_embs_list[i]
                ps = pos_span_list[i]
                ns = neg_span_list[i]
                if m == "GTE-ModernColBERT-v1 (MaxSim)":
                    sp = score_colbert_maxsim(eq, dp)
                    sn = score_colbert_maxsim(eq, dn)
                elif m == "Raw Sum-Product MPO-FSA":
                    sp = score_raw_sum_product_mpo(p, eq, dp, slot_embeddings=sl, pos_span_embeddings=ps, neg_span_embeddings=ns)
                    sn = score_raw_sum_product_mpo(p, eq, dn, slot_embeddings=sl, pos_span_embeddings=ps, neg_span_embeddings=ns)
                elif m == "Widdows (2003) Orthogonal Subspace":
                    sp = score_widdows_negation(p, eq, dp, pos_span_embeddings=ps, neg_span_embeddings=ns)
                    sn = score_widdows_negation(p, eq, dn, pos_span_embeddings=ps, neg_span_embeddings=ns)
                elif m == "UMass Signed MaxSim (arXiv:2607.05803)":
                    sp = score_signed_maxsim(p, eq, dp, excl_cfg.signed_maxsim_weight, pos_span_embeddings=ps, neg_span_embeddings=ns)
                    sn = score_signed_maxsim(p, eq, dn, excl_cfg.signed_maxsim_weight, pos_span_embeddings=ps, neg_span_embeddings=ns)
                elif m == "EXCISE Intervention (arXiv:2608.05497)":
                    sp = score_excise_intervention(p, eq, dp, excl_cfg.excise_tau, excl_cfg.excise_beta, pos_span_embeddings=ps, neg_span_embeddings=ns)
                    sn = score_excise_intervention(p, eq, dn, excl_cfg.excise_tau, excl_cfg.excise_beta, pos_span_embeddings=ps, neg_span_embeddings=ns)
                else:
                    sp = score_trop_fsa(p, eq, dp, excl_cfg, slot_embeddings=sl, pos_span_embeddings=ps, neg_span_embeddings=ns)
                    sn = score_trop_fsa(p, eq, dn, excl_cfg, slot_embeddings=sl, pos_span_embeddings=ps, neg_span_embeddings=ns)
                pos_scores.append(float(sp))
                neg_scores.append(float(sn))
                corr.append(int(sp > sn))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_method_correct[m] = corr
            per_method_summary[m] = {
                "accuracy": float(np.mean(corr)),
                "mean_pos_score": float(np.mean(pos_scores)),
                "mean_neg_score": float(np.mean(neg_scores)),
                "mean_margin": float(np.mean(np.asarray(pos_scores) - np.asarray(neg_scores))),
                "relative_margin": float(
                    (np.mean(pos_scores) - np.mean(neg_scores)) / max(1e-12, abs(float(np.mean(pos_scores))))
                ),
                "score_only_ms_per_query": float(elapsed_ms / float(n)),
            }

        if suite_name != "centroid_spike_attack":
            ce_pairs_suite: list[tuple[str, str]] = []
            for r in rows:
                ce_pairs_suite.extend([(r["query"], r["doc_pos"]), (r["query"], r["doc_neg"])])
            ce_sc, ce_ms = ce_reranker.score_pairs(ce_pairs_suite, batch_size=32, max_length=512)
            ce_corr = [int(ce_sc[2 * i] > ce_sc[2 * i + 1]) for i in range(n)]
            per_method_correct[ce_name] = ce_corr
            per_method_summary[ce_name] = {
                "accuracy": float(np.mean(ce_corr)),
                "mean_pos_score": float(np.mean(ce_sc[0::2])),
                "mean_neg_score": float(np.mean(ce_sc[1::2])),
                "mean_margin": float(np.mean(ce_sc[0::2] - ce_sc[1::2])),
                "relative_margin": float(
                    (np.mean(ce_sc[0::2]) - np.mean(ce_sc[1::2]))
                    / max(1e-12, abs(float(np.mean(ce_sc[0::2]))))
                ),
                "score_only_ms_per_query": float(ce_ms / float(n)),
            }
        else:
            per_method_summary[ce_name] = {
                "accuracy": None,
                "note": "Raw-text cross-encoder does not index token vectors; immune by architecture but inapplicable to vector-index spike attack.",
            }

        mcnemar_suite: dict[str, Any] = {}
        tf_c = per_method_correct["Trop-FSA (Ours)"]
        for m, c_vec in per_method_correct.items():
            if m == "Trop-FSA (Ours)":
                continue
            mcnemar_suite[m] = mcnemar_exact_test(tf_c, c_vec)

        extra_meta: dict[str, Any] = {
            "n_pairs": n,
            "mean_pos_doc_tokens": float(np.mean([len(d.embeddings) for d in pos_docs])),
            "mean_neg_doc_tokens": float(np.mean([len(d.embeddings) for d in neg_docs])),
        }
        suite_outputs[suite_name] = {
            "meta": extra_meta,
            "methods": per_method_summary,
            "mcnemar_trop_fsa_vs": mcnemar_suite,
        }
        print(
            f"  [2B:{suite_name}] n={n} | MaxSim={per_method_summary['GTE-ModernColBERT-v1 (MaxSim)']['accuracy']:.3f} "
            f"RawMPO={per_method_summary['Raw Sum-Product MPO-FSA']['accuracy']:.3f} "
            f"SM={per_method_summary['UMass Signed MaxSim (arXiv:2607.05803)']['accuracy']:.3f} "
            f"EXCISE={per_method_summary['EXCISE Intervention (arXiv:2608.05497)']['accuracy']:.3f} "
            f"CE={per_method_summary[ce_name]['accuracy']} "
            f"TropFSA={per_method_summary['Trop-FSA (Ours)']['accuracy']:.3f}",
            flush=True,
        )

    return {
        "parse_stats": compiler.parse_stats.summary(),
        "suites": suite_outputs,
    }


def run_exp2c_limit_small(
    encoder: ModernColBERTEncoder,
    calibrated_cfg: TropFSAConfig,
) -> dict[str, Any]:
    print("[V2-Exp 2C] Running REAL orionweller/LIMIT-small (1,000 queries, 46 docs)...", flush=True)
    corpus_path = hf_hub_download("orionweller/LIMIT-small", "corpus.jsonl", repo_type="dataset")
    queries_path = hf_hub_download("orionweller/LIMIT-small", "queries.jsonl", repo_type="dataset")
    qrels_path = hf_hub_download("orionweller/LIMIT-small", "qrels.jsonl", repo_type="dataset")

    corpus_rows = _load_jsonl(corpus_path)
    query_rows = _load_jsonl(queries_path)
    qrel_rows = _load_jsonl(qrels_path)

    doc_ids = [str(r["_id"]) for r in corpus_rows]
    doc_texts = [
        (f"{r.get('title', '')} {r.get('text', '')}").strip()
        for r in corpus_rows
    ]
    q_ids = [str(r["_id"]) for r in query_rows]
    q_texts = [str(r["text"]) for r in query_rows]

    gold_map: dict[str, set[str]] = {}
    for qr in qrel_rows:
        if int(qr.get("score", 1)) >= 1:
            gold_map.setdefault(str(qr["query-id"]), set()).add(str(qr["corpus-id"]))

    bi_encoder = BiEncoderAdapter(DEFAULT_BIENCODER_MODEL, num_threads=CPU_THREADS)
    t_bi0 = time.perf_counter()
    bi_doc_vecs = bi_encoder.encode(doc_texts, batch_size=32, max_length=512)
    bi_q_vecs = bi_encoder.encode(q_texts, batch_size=64, max_length=128)
    bi_sim = bi_q_vecs @ bi_doc_vecs.T
    bi_ms_per_q = ((time.perf_counter() - t_bi0) * 1000.0) / float(len(q_texts))

    col_docs = encoder.encode_documents(doc_texts, doc_ids, batch_size=16, max_length=300)
    col_qs = encoder.encode_queries(q_texts, batch_size=64, max_length=48)
    compiler = CompositionalQueryCompiler(skiplist_words=encoder.skiplist_words)
    col_progs = [compiler.compile(q, eq) for q, eq in zip(q_texts, col_qs)]

    def eval_ranked_scores(score_matrix: np.ndarray) -> dict[str, float]:
        r2_list: list[float] = []
        r10_list: list[float] = []
        ndcg10_list: list[float] = []
        for qi, qid in enumerate(q_ids):
            golds = gold_map.get(qid, set())
            order = np.argsort(-score_matrix[qi], kind="mergesort")
            ranked_ids = [doc_ids[idx] for idx in order]
            rels = [1 if doc_id in golds else 0 for doc_id in ranked_ids]
            ideal = [1] * min(len(golds), 10)
            r2_list.append(compute_recall_at_k(ranked_ids, golds, 2))
            r10_list.append(compute_recall_at_k(ranked_ids, golds, 10))
            ndcg10_list.append(compute_ndcg_at_k(rels, ideal, k=10, exponential=False))
        return {
            "recall_at_2": float(np.mean(r2_list)),
            "recall_at_10": float(np.mean(r10_list)),
            "ndcg_at_10": float(np.mean(ndcg10_list)),
        }

    n_q = len(q_texts)
    n_d = len(doc_ids)
    mat_maxsim = np.zeros((n_q, n_d), dtype=np.float64)
    mat_mpo = np.zeros((n_q, n_d), dtype=np.float64)
    mat_trop = np.zeros((n_q, n_d), dtype=np.float64)

    t_ms0 = time.perf_counter()
    for qi in range(n_q):
        for di in range(n_d):
            mat_maxsim[qi, di] = score_colbert_maxsim(col_qs[qi], col_docs[di])
    ms_score_ms = ((time.perf_counter() - t_ms0) * 1000.0) / float(n_q)

    t_mpo0 = time.perf_counter()
    for qi in range(n_q):
        for di in range(n_d):
            mat_mpo[qi, di] = score_raw_sum_product_mpo(col_progs[qi], col_qs[qi], col_docs[di])
    mpo_score_ms = ((time.perf_counter() - t_mpo0) * 1000.0) / float(n_q)

    t_tf0 = time.perf_counter()
    for qi in range(n_q):
        for di in range(n_d):
            mat_trop[qi, di] = score_trop_fsa(col_progs[qi], col_qs[qi], col_docs[di], calibrated_cfg)
    tf_score_ms = ((time.perf_counter() - t_tf0) * 1000.0) / float(n_q)

    max_abs_diff = float(np.max(np.abs(mat_trop - mat_maxsim)))

    methods_res = {
        "BAAI/bge-small-en-v1.5 (33M Bi-Encoder)": {
            **eval_ranked_scores(bi_sim),
            "score_only_ms_per_query": float(bi_ms_per_q),
        },
        "Raw Sum-Product MPO-FSA": {
            **eval_ranked_scores(mat_mpo),
            "score_only_ms_per_query": float(mpo_score_ms),
        },
        "GTE-ModernColBERT-v1 (MaxSim)": {
            **eval_ranked_scores(mat_maxsim),
            "score_only_ms_per_query": float(ms_score_ms),
        },
        "Trop-FSA (Ours)": {
            **eval_ranked_scores(mat_trop),
            "score_only_ms_per_query": float(tf_score_ms),
            "max_abs_score_diff_vs_maxsim": max_abs_diff,
        },
    }

    for m, s in methods_res.items():
        print(
            f"  [LIMIT-small] {m:40s} | R@2={s['recall_at_2']:.4f} R@10={s['recall_at_10']:.4f} nDCG@10={s['ndcg_at_10']:.4f}",
            flush=True,
        )

    return {
        "dataset": "orionweller/LIMIT-small",
        "n_queries": n_q,
        "n_documents": n_d,
        "parse_stats": compiler.parse_stats.summary(),
        "max_abs_score_diff_trop_vs_maxsim": max_abs_diff,
        "methods": methods_res,
    }


def run_exp2d_beir_treccovid(
    encoder: ModernColBERTEncoder,
    ce_reranker: CrossEncoderReranker,
    calibrated_cfg: TropFSAConfig,
) -> dict[str, Any]:
    print("[V2-Exp 2D] Running REAL BEIR TREC-COVID (All 50 Queries, Top-20 Candidates)...", flush=True)
    rows = _load_jsonl(TREC_COVID_JSONL)

    unique_doc_texts: dict[str, str] = {}
    for r in rows:
        for cand in r["candidates"][:TREC_TOP_M]:
            did = str(cand["doc_id"])
            if did not in unique_doc_texts:
                unique_doc_texts[did] = f"{cand.get('title', '')}. {cand.get('text', '')}".strip()

    doc_id_list = list(unique_doc_texts.keys())
    doc_text_list = [unique_doc_texts[did] for did in doc_id_list]
    doc_idx_map = {did: i for i, did in enumerate(doc_id_list)}

    t_d0 = time.perf_counter()
    enc_docs = encoder.encode_documents(doc_text_list, doc_id_list, batch_size=32, max_length=300)
    doc_enc_ms = (time.perf_counter() - t_d0) * 1000.0

    q_texts = [str(r["question"]) for r in rows]
    t_q0 = time.perf_counter()
    enc_qs = encoder.encode_queries(q_texts, batch_size=32, max_length=48)
    q_enc_ms_per_q = ((time.perf_counter() - t_q0) * 1000.0) / float(len(rows))

    compiler = CompositionalQueryCompiler(skiplist_words=encoder.skiplist_words)
    progs = [compiler.compile(q, eq) for q, eq in zip(q_texts, enc_qs)]

    ce_pairs: list[tuple[str, str]] = []
    for r in rows:
        q = str(r["question"])
        for cand in r["candidates"][:TREC_TOP_M]:
            did = str(cand["doc_id"])
            ce_pairs.append((q, unique_doc_texts[did]))
    ce_scores_flat, ce_total_ms = ce_reranker.score_pairs(ce_pairs, batch_size=20, max_length=512)
    ce_ms_per_q = ce_total_ms / float(len(rows))

    def eval_ranking(score_lists: list[list[float]]) -> dict[str, float]:
        ndcg_lin: list[float] = []
        ndcg_exp: list[float] = []
        p10: list[float] = []
        for qi, r in enumerate(rows):
            cands = r["candidates"][:TREC_TOP_M]
            scores = score_lists[qi]
            order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")
            rels_ranked = [int(cands[idx]["rel"]) for idx in order]
            ideal = list(r["qrels_summary"]["ideal_top10_gains"])
            ndcg_lin.append(compute_ndcg_at_k(rels_ranked, ideal, k=10, exponential=False))
            ndcg_exp.append(compute_ndcg_at_k(rels_ranked, ideal, k=10, exponential=True))
            p10.append(compute_precision_at_k(rels_ranked, k=10))
        return {
            "ndcg_at_10": float(np.mean(ndcg_lin)),
            "ndcg_at_10_exp": float(np.mean(ndcg_exp)),
            "p_at_10": float(np.mean(p10)),
        }

    stage1_lists = [[float(c["stage1_hybrid_score"]) for c in r["candidates"][:TREC_TOP_M]] for r in rows]

    t_ms0 = time.perf_counter()
    maxsim_lists: list[list[float]] = []
    for qi, r in enumerate(rows):
        sc = [score_colbert_maxsim(enc_qs[qi], enc_docs[doc_idx_map[str(c["doc_id"])]]) for c in r["candidates"][:TREC_TOP_M]]
        maxsim_lists.append(sc)
    ms_score_ms_per_q = ((time.perf_counter() - t_ms0) * 1000.0) / float(len(rows))

    t_tf0 = time.perf_counter()
    trop_lists: list[list[float]] = []
    for qi, r in enumerate(rows):
        sc = [score_trop_fsa(progs[qi], enc_qs[qi], enc_docs[doc_idx_map[str(c["doc_id"])]], calibrated_cfg) for c in r["candidates"][:TREC_TOP_M]]
        trop_lists.append(sc)
    tf_score_ms_per_q = ((time.perf_counter() - t_tf0) * 1000.0) / float(len(rows))

    ce_lists = [
        [float(ce_scores_flat[qi * TREC_TOP_M + ci]) for ci in range(TREC_TOP_M)]
        for qi in range(len(rows))
    ]

    max_abs_diff = float(np.max(np.abs(np.asarray(trop_lists) - np.asarray(maxsim_lists))))
    parse_summary = compiler.parse_stats.summary()

    methods_res = {
        "Stage-1 Hybrid (BM25+Dense Reference)": {
            **eval_ranking(stage1_lists),
            "score_only_ms_per_query": 0.0,
            "end_to_end_ms_per_query": 0.0,
        },
        "GTE-ModernColBERT-v1 (MaxSim)": {
            **eval_ranking(maxsim_lists),
            "score_only_ms_per_query": float(ms_score_ms_per_q),
            "end_to_end_ms_per_query": float(q_enc_ms_per_q + ms_score_ms_per_q),
        },
        "Trop-FSA (Ours)": {
            **eval_ranking(trop_lists),
            "score_only_ms_per_query": float(tf_score_ms_per_q),
            "end_to_end_ms_per_query": float(q_enc_ms_per_q + parse_summary["mean_parse_ms"] + tf_score_ms_per_q),
            "max_abs_score_diff_vs_maxsim": max_abs_diff,
            "ndcg_at_10_degradation_vs_maxsim": float(
                eval_ranking(trop_lists)["ndcg_at_10"] - eval_ranking(maxsim_lists)["ndcg_at_10"]
            ),
        },
        "BAAI/bge-reranker-v2-m3 (568M CE)": {
            **eval_ranking(ce_lists),
            "score_only_ms_per_query": float(ce_ms_per_q),
            "end_to_end_ms_per_query": float(ce_ms_per_q),
        },
    }

    for m, s in methods_res.items():
        print(
            f"  [TREC-COVID] {m:40s} | nDCG@10={s['ndcg_at_10']:.4f} P@10={s['p_at_10']:.4f} | e2e={s['end_to_end_ms_per_query']:.2f} ms/q",
            flush=True,
        )

    return {
        "dataset": "BEIR TREC-COVID (data/beir_trec_covid_50.jsonl)",
        "n_queries": len(rows),
        "candidates_per_query": TREC_TOP_M,
        "n_unique_candidates": len(doc_id_list),
        "doc_encode_total_ms": float(doc_enc_ms),
        "query_encode_ms_per_query": float(q_enc_ms_per_q),
        "parse_stats": parse_summary,
        "max_abs_score_diff_trop_vs_maxsim": max_abs_diff,
        "speedup_trop_fsa_vs_bge_reranker_e2e": float(
            ce_ms_per_q / max(1e-6, q_enc_ms_per_q + parse_summary["mean_parse_ms"] + tf_score_ms_per_q)
        ),
        "methods": methods_res,
    }


def write_summary_csv(payload: dict[str, Any], out_csv: Path) -> None:
    rows: list[dict[str, Any]] = []

    exp2a = payload["exp2a_nevir"]
    for m, stats in exp2a["methods"].items():
        p_val = None
        if m in exp2a["mcnemar_trop_fsa_vs"]:
            p_val = exp2a["mcnemar_trop_fsa_vs"][m]["all_test"]["p_value"]
        rows.append(
            {
                "experiment": "V2-Exp2A",
                "benchmark": "NevIR_test_1383",
                "method": m,
                "primary_metric_name": "pairwise_accuracy",
                "primary_metric_value": stats["pairwise_accuracy"],
                "secondary_metric_name": "explicit_neg_subset_accuracy",
                "secondary_metric_value": stats["explicit_neg_subset_accuracy"],
                "score_only_ms_per_query": stats["score_only_ms_per_query"],
                "end_to_end_ms_per_query": stats["end_to_end_ms_per_query"],
                "mcnemar_p_vs_trop_fsa": p_val,
            }
        )

    exp2b = payload["exp2b_compositional"]
    for sname, sdata in exp2b["suites"].items():
        for m, stats in sdata["methods"].items():
            p_val = None
            if m in sdata["mcnemar_trop_fsa_vs"]:
                p_val = sdata["mcnemar_trop_fsa_vs"][m]["p_value"]
            rows.append(
                {
                    "experiment": "V2-Exp2B",
                    "benchmark": f"Compositional_{sname}",
                    "method": m,
                    "primary_metric_name": "pairwise_accuracy",
                    "primary_metric_value": stats.get("accuracy"),
                    "secondary_metric_name": "mean_margin",
                    "secondary_metric_value": stats.get("mean_margin"),
                    "score_only_ms_per_query": stats.get("score_only_ms_per_query"),
                    "end_to_end_ms_per_query": stats.get("score_only_ms_per_query"),
                    "mcnemar_p_vs_trop_fsa": p_val,
                }
            )

    exp2c = payload["exp2c_limit_small"]
    for m, stats in exp2c["methods"].items():
        rows.append(
            {
                "experiment": "V2-Exp2C",
                "benchmark": "LIMIT_small_1000q_46d",
                "method": m,
                "primary_metric_name": "recall_at_2",
                "primary_metric_value": stats["recall_at_2"],
                "secondary_metric_name": "ndcg_at_10",
                "secondary_metric_value": stats["ndcg_at_10"],
                "score_only_ms_per_query": stats["score_only_ms_per_query"],
                "end_to_end_ms_per_query": stats["score_only_ms_per_query"],
                "mcnemar_p_vs_trop_fsa": None,
            }
        )

    exp2d = payload["exp2d_beir_treccovid"]
    for m, stats in exp2d["methods"].items():
        rows.append(
            {
                "experiment": "V2-Exp2D",
                "benchmark": "BEIR_TREC_COVID_50q_top20",
                "method": m,
                "primary_metric_name": "ndcg_at_10",
                "primary_metric_value": stats["ndcg_at_10"],
                "secondary_metric_name": "p_at_10",
                "secondary_metric_value": stats["p_at_10"],
                "score_only_ms_per_query": stats["score_only_ms_per_query"],
                "end_to_end_ms_per_query": stats["end_to_end_ms_per_query"],
                "mcnemar_p_vs_trop_fsa": None,
            }
        )

    fieldnames = [
        "experiment",
        "benchmark",
        "method",
        "primary_metric_name",
        "primary_metric_value",
        "secondary_metric_name",
        "secondary_metric_value",
        "score_only_ms_per_query",
        "end_to_end_ms_per_query",
        "mcnemar_p_vs_trop_fsa",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fieldnames})


def main() -> None:
    t_total = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[Trop-FSA] Loading frozen {DEFAULT_COLBERT_MODEL} & {DEFAULT_CROSS_ENCODER_MODEL} on CPU ({CPU_THREADS} threads)...", flush=True)
    encoder = ModernColBERTEncoder(DEFAULT_COLBERT_MODEL, num_threads=CPU_THREADS)
    ce_reranker = CrossEncoderReranker(DEFAULT_CROSS_ENCODER_MODEL, num_threads=CPU_THREADS)

    exp2a = run_exp2a_nevir(encoder, ce_reranker)
    cal = exp2a["calibrated_config"]
    calibrated_cfg = TropFSAConfig(
        tau_veto=float(cal["tau_veto"]),
        beta_veto=float(cal["beta_veto"]),
        alpha_neg_match=float(cal["alpha_neg_match"]),
        gamma_doc_neg=float(cal["gamma_doc_neg"]),
        tau_order=float(cal["tau_order"]),
        gamma_order=float(cal["gamma_order"]),
        signed_maxsim_weight=float(cal["signed_maxsim_weight"]),
        excise_tau=float(cal["excise_tau"]),
        excise_beta=float(cal["excise_beta"]),
    )

    exp2b = run_exp2b_compositional(encoder, ce_reranker, calibrated_cfg)
    exp2c = run_exp2c_limit_small(encoder, calibrated_cfg)
    exp2d = run_exp2d_beir_treccovid(encoder, ce_reranker, calibrated_cfg)

    payload = sanitize_json(
        {
            "metadata": {
                "architecture": "Trop-FSA (Classical Algebraic Tropical-Semiring Thresholded Non-Commutative Late-Interaction Automaton)",
                "quantum_washing_disclaimer": "100% classical algebraic automaton over frozen multi-vector token embeddings; zero MPS entanglement claims and zero ColBERT compression claims.",
                "colbert_backbone": DEFAULT_COLBERT_MODEL,
                "cross_encoder_baseline": DEFAULT_CROSS_ENCODER_MODEL,
                "biencoder_baseline": DEFAULT_BIENCODER_MODEL,
                "extra_index_metadata": "2 bits/token (1-bit clause delimiter + 1-bit lexical negation cue = 0.25 bytes/token, <0.75% of ColBERTv2 34 B/tok)",
                "device": "cpu",
                "num_threads": CPU_THREADS,
                "total_wall_clock_seconds": float(time.perf_counter() - t_total),
            },
            "exp2a_nevir": exp2a,
            "exp2b_compositional": exp2b,
            "exp2c_limit_small": exp2c,
            "exp2d_beir_treccovid": exp2d,
        }
    )

    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    write_summary_csv(payload, OUT_CSV)

    print(
        f"[Trop-FSA] Saved {OUT_JSON} and {OUT_CSV} in {time.perf_counter() - t_total:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()

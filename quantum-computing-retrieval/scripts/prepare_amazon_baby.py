import collections
import hashlib
import itertools
import json
import math
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

os.environ.setdefault("UV_CACHE_DIR", "/Volumes/SSD2/.cache/uv")
os.environ.setdefault("HF_HOME", "/Volumes/SSD2/.cache/huggingface")
os.environ.setdefault("TMPDIR", "/Volumes/SSD2/.tmp")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

ROOT_DIR = Path("/Volumes/SSD2/quantum-computing-retrieval")
DATA_DIR = ROOT_DIR / "data" / "amazon_baby_registry"

LOWRANK_BASE_URL = (
    "https://raw.githubusercontent.com/cgartrel/LowRankDPP.jl/master/"
    "data/Amazon-baby-registry"
)
SCALABLE_BASE_URL = (
    "https://raw.githubusercontent.com/cgartrel/scalable-nonsymmetric-DPPs/main/data"
)

SINGLE_CATEGORIES = (
    "apparel",
    "bath",
    "bedding",
    "carseats",
    "decor",
    "diaper",
    "feeding",
    "furniture",
    "gear",
    "gifts",
    "health",
    "media",
    "moms",
    "pottytrain",
    "safety",
    "strollers",
    "toys",
)

COMBINED_CATEGORIES = (
    "apparel-diaper-feeding",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size == 0:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "qbridge-v2-exp1f/1.0"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = resp.read()
        dest.write_bytes(payload)
    return {
        "file": dest.name,
        "url": url,
        "bytes": int(dest.stat().st_size),
        "sha256": sha256_file(dest),
    }


def parse_baskets_csv(path: Path) -> list[tuple[int, ...]]:
    baskets: list[tuple[int, ...]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            tokens = line.replace(",", " ").split()
            ids = sorted({int(tok) for tok in tokens})
            if ids:
                baskets.append(tuple(ids))
    return baskets


def parse_item_names(path: Path) -> dict[int, str]:
    if not path.exists():
        return {}
    mapping: dict[int, str] = {}
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) == 2 and parts[0].isdigit():
                mapping[int(parts[0])] = parts[1].strip()
    return mapping


def compute_top_m_forensics(
    baskets: list[tuple[int, ...]],
    item_names: dict[int, str],
    m: int,
    k: int = 3,
    min_triple_support: int = 5,
) -> dict[str, Any]:
    item_freq: collections.Counter[int] = collections.Counter()
    for b in baskets:
        for item in b:
            item_freq[item] += 1

    top_items = [item for item, _ in item_freq.most_common(m)]
    if len(top_items) < m:
        return {
            "m": int(m),
            "available_items": int(len(top_items)),
            "eligible": False,
        }

    top_set = set(top_items)
    remap = {orig_id: idx for idx, orig_id in enumerate(top_items)}

    exact_k_baskets: list[tuple[int, ...]] = []
    induced_k_baskets: list[tuple[int, ...]] = []
    for b in baskets:
        inter = tuple(sorted(remap[x] for x in b if x in top_set))
        if len(inter) == k:
            induced_k_baskets.append(inter)
            if len(b) == k:
                exact_k_baskets.append(inter)

    def _analyze_k_baskets(sub_baskets: list[tuple[int, ...]]) -> dict[str, Any]:
        n = len(sub_baskets)
        if n == 0:
            return {
                "n_baskets": 0,
                "n_unique_baskets": 0,
                "zero_cooccur_pairs": [],
                "n_zero_cooccur_pairs": 0,
                "top_r3_triples": [],
                "max_r3_supported": 0.0,
                "max_r3_over_max1_r2_supported": 0.0,
            }
        c1 = [0] * m
        c2: dict[tuple[int, int], int] = collections.defaultdict(int)
        c3: collections.Counter[tuple[int, int, int]] = collections.Counter()
        for b in sub_baskets:
            for x in b:
                c1[x] += 1
            for u, v in itertools.combinations(b, 2):
                c2[(u, v)] += 1
            c3[b] += 1

        zero_pairs: list[dict[str, Any]] = []
        for u, v in itertools.combinations(range(m), 2):
            if c2[(u, v)] == 0:
                zero_pairs.append(
                    {
                        "pair": [u, v],
                        "orig_ids": [top_items[u], top_items[v]],
                        "counts": [c1[u], c1[v]],
                        "names": [
                            item_names.get(top_items[u], str(top_items[u])),
                            item_names.get(top_items[v], str(top_items[v])),
                        ],
                    }
                )

        tri_stats: list[dict[str, Any]] = []
        for tri, cnt in c3.items():
            if cnt < min_triple_support:
                continue
            p3 = cnt / float(n)
            p1_prod = (c1[tri[0]] / float(n)) * (c1[tri[1]] / float(n)) * (c1[tri[2]] / float(n))
            r3 = p3 / p1_prod if p1_prod > 1e-15 else 0.0
            r2_vals = []
            for u, v in itertools.combinations(tri, 2):
                p2 = c2[(u, v)] / float(n)
                d2 = (c1[u] / float(n)) * (c1[v] / float(n))
                r2_vals.append(p2 / d2 if d2 > 1e-15 else 0.0)
            r2_max = max(r2_vals)
            ratio = r3 / max(1.0, r2_max)
            tri_stats.append(
                {
                    "triple": list(tri),
                    "orig_ids": [top_items[x] for x in tri],
                    "count": int(cnt),
                    "r3": float(r3),
                    "r2_max": float(r2_max),
                    "r3_over_max1_r2": float(ratio),
                    "names": [item_names.get(top_items[x], str(top_items[x])) for x in tri],
                }
            )

        tri_stats.sort(key=lambda x: x["r3_over_max1_r2"], reverse=True)
        max_r3 = max((x["r3"] for x in tri_stats), default=0.0)
        max_ratio = max((x["r3_over_max1_r2"] for x in tri_stats), default=0.0)
        return {
            "n_baskets": int(n),
            "n_unique_baskets": int(len(c3)),
            "zero_cooccur_pairs": zero_pairs,
            "n_zero_cooccur_pairs": int(len(zero_pairs)),
            "top_r3_triples": tri_stats[:5],
            "max_r3_supported": float(max_r3),
            "max_r3_over_max1_r2_supported": float(max_ratio),
        }

    return {
        "m": int(m),
        "eligible": True,
        "top_items_orig_ids": [int(x) for x in top_items],
        "top_items_counts": [int(item_freq[x]) for x in top_items],
        "top_items_names": [item_names.get(x, str(x)) for x in top_items],
        "exact_raw_k3": _analyze_k_baskets(exact_k_baskets),
        "induced_top_m_k3": _analyze_k_baskets(induced_k_baskets),
    }


def analyze_category(
    name: str,
    regs_path: Path,
    names_path: Path | None,
) -> dict[str, Any]:
    baskets = parse_baskets_csv(regs_path)
    item_names = parse_item_names(names_path) if names_path is not None else {}
    all_items = {x for b in baskets for x in b}
    size_hist: collections.Counter[int] = collections.Counter(len(b) for b in baskets)

    k1 = int(size_hist.get(1, 0))
    k2 = int(size_hist.get(2, 0))
    k3 = int(size_hist.get(3, 0))
    k4 = int(size_hist.get(4, 0))
    k5p = int(sum(cnt for sz, cnt in size_hist.items() if sz >= 5))

    m12 = compute_top_m_forensics(baskets, item_names, m=12, k=3)
    m16 = compute_top_m_forensics(baskets, item_names, m=16, k=3)

    return {
        "category": name,
        "regs_file": regs_path.name,
        "names_file": names_path.name if (names_path is not None and names_path.exists()) else None,
        "n_unique_items": int(len(all_items)),
        "min_item_id": int(min(all_items)) if all_items else None,
        "max_item_id": int(max(all_items)) if all_items else None,
        "n_baskets_total": int(len(baskets)),
        "mean_basket_size": float(sum(len(b) for b in baskets) / max(1, len(baskets))),
        "size_dist": {
            "k1": k1,
            "k2": k2,
            "k3": k3,
            "k4": k4,
            "k5_plus": k5p,
        },
        "top_m12": m12,
        "top_m16": m16,
    }


def main() -> None:
    t0 = time.perf_counter()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    downloads: list[dict[str, Any]] = []
    forensics: dict[str, Any] = {}

    for cat in SINGLE_CATEGORIES:
        regs_name = f"1_100_100_100_{cat}_regs.csv"
        names_name = f"1_100_100_100_{cat}_item_names.txt"
        regs_path = DATA_DIR / regs_name
        names_path = DATA_DIR / names_name
        downloads.append(download_file(f"{LOWRANK_BASE_URL}/{regs_name}", regs_path))
        downloads.append(download_file(f"{LOWRANK_BASE_URL}/{names_name}", names_path))
        forensics[cat] = analyze_category(cat, regs_path, names_path)

    for cat in COMBINED_CATEGORIES:
        regs_name = f"1_100_100_100_{cat}_regs.csv"
        regs_path = DATA_DIR / regs_name
        downloads.append(download_file(f"{SCALABLE_BASE_URL}/{regs_name}", regs_path))
        forensics[cat] = analyze_category(cat, regs_path, None)

    ranked_single = sorted(
        SINGLE_CATEGORIES,
        key=lambda c: (
            forensics[c]["top_m12"].get("induced_top_m_k3", {}).get("n_baskets", 0),
            forensics[c]["size_dist"]["k3"],
            forensics[c]["n_baskets_total"],
        ),
        reverse=True,
    )

    manifest = {
        "dataset": "Amazon Baby Registry (Gillenwater et al. NeurIPS 2014; Gartrell et al. NeurIPS 2019 / ICML 2020)",
        "sources": {
            "single_categories_repo": "https://github.com/cgartrel/LowRankDPP.jl/tree/master/data/Amazon-baby-registry",
            "combined_categories_repo": "https://github.com/cgartrel/scalable-nonsymmetric-DPPs/tree/main/data",
        },
        "downloads": downloads,
        "ranked_single_categories_by_m12_induced_k3": ranked_single,
        "forensics": forensics,
        "elapsed_seconds": float(time.perf_counter() - t0),
    }

    manifest_path = DATA_DIR / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"{'Category':<24} {'Items':>5} {'Total':>6} {'k=2':>5} {'k=3':>5} {'k=4':>5} {'k>=5':>5} "
        f"| {'M12_ind':>7} {'M12_raw':>7} {'Z0_12':>5} {'R3/R2_12':>8} "
        f"| {'M16_ind':>7} {'M16_raw':>7} {'Z0_16':>5} {'R3/R2_16':>8}"
    )
    print("-" * 128)
    for cat in list(ranked_single) + list(COMBINED_CATEGORIES):
        info = forensics[cat]
        sd = info["size_dist"]
        m12 = info["top_m12"]
        m16 = info["top_m16"]
        m12_ind = m12.get("induced_top_m_k3", {}).get("n_baskets", 0) if m12.get("eligible") else 0
        m12_raw = m12.get("exact_raw_k3", {}).get("n_baskets", 0) if m12.get("eligible") else 0
        m12_z0 = m12.get("induced_top_m_k3", {}).get("n_zero_cooccur_pairs", 0) if m12.get("eligible") else 0
        m12_rr = m12.get("induced_top_m_k3", {}).get("max_r3_over_max1_r2_supported", 0.0) if m12.get("eligible") else 0.0
        m16_ind = m16.get("induced_top_m_k3", {}).get("n_baskets", 0) if m16.get("eligible") else 0
        m16_raw = m16.get("exact_raw_k3", {}).get("n_baskets", 0) if m16.get("eligible") else 0
        m16_z0 = m16.get("induced_top_m_k3", {}).get("n_zero_cooccur_pairs", 0) if m16.get("eligible") else 0
        m16_rr = m16.get("induced_top_m_k3", {}).get("max_r3_over_max1_r2_supported", 0.0) if m16.get("eligible") else 0.0
        print(
            f"{cat:<24} {info['n_unique_items']:>5} {info['n_baskets_total']:>6} "
            f"{sd['k2']:>5} {sd['k3']:>5} {sd['k4']:>5} {sd['k5_plus']:>5} "
            f"| {m12_ind:>7} {m12_raw:>7} {m12_z0:>5} {m12_rr:>8.3f} "
            f"| {m16_ind:>7} {m16_raw:>7} {m16_z0:>5} {m16_rr:>8.3f}"
        )
    print(f"\nSaved {manifest_path} ({len(downloads)} files verified) in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()

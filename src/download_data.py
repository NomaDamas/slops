"""
download_data.py — Zero-auth programmatic download & integrity audit of:
  1. JetNet30 (zenodo.6975118: g, q, w, z, t.hdf5, ~416 MB)
  2. MOD CMS 2011A Real LHC Open Data Jets (zenodo.3340205, shard 0, ~106 MB)
  3. MOD CMS 2011A Pythia 6 MC SIM & GEN (zenodo.3341419, 1 SIM + 1 GEN shard, ~333 MB)
Total download footprint: ~855 MB inside /data1/hyunwook/micro_manifold_exp/data/.
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path
import h5py
import numpy as np


FILES = {
    # JetNet30 (5 controlled quark/gluon/W/Z/top jet classes)
    "jetnet_g.hdf5": "https://zenodo.org/api/records/6975118/files/g.hdf5/content",
    "jetnet_q.hdf5": "https://zenodo.org/api/records/6975118/files/q.hdf5/content",
    "jetnet_w.hdf5": "https://zenodo.org/api/records/6975118/files/w.hdf5/content",
    "jetnet_z.hdf5": "https://zenodo.org/api/records/6975118/files/z.hdf5/content",
    "jetnet_t.hdf5": "https://zenodo.org/api/records/6975118/files/t.hdf5/content",
    # MOD CMS 2011A Real Detector Data (sqrt(s)=7 TeV, pT > 375 GeV)
    "cms2011a_data_0.h5": "https://zenodo.org/api/records/3340205/files/CMS_Jet300_pT375-infGeV_0_compressed.h5/content",
    # MOD CMS 2011A Pythia 6 MC Detector-Simulated (SIM) & Particle-Level Truth (GEN)
    "cms2011a_sim_5.h5": "https://zenodo.org/api/records/3341419/files/SIM470_Jet300_pT375-infGeV_5_compressed.h5/content",
    "cms2011a_gen_6.h5": "https://zenodo.org/api/records/3341419/files/GEN470_pT375-infGeV_6_compressed.h5/content",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_all(data_dir: Path) -> dict:
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for fname, url in FILES.items():
        dst = data_dir / fname
        if dst.exists() and dst.stat().st_size > 1_000_000:
            print(f"[SKIP] {fname} already exists ({dst.stat().st_size / 1e6:.1f} MB)")
        else:
            print(f"[GET ] {fname} <- {url}")
            tmp = dst.with_suffix(dst.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dst)
            print(f"[DONE] {fname} ({dst.stat().st_size / 1e6:.1f} MB)")

        info = {
            "url": url,
            "size_bytes": dst.stat().st_size,
            "sha256": sha256_file(dst),
            "h5_keys": {},
        }
        with h5py.File(dst, "r") as f:
            def _walk(name, obj):
                if isinstance(obj, h5py.Dataset):
                    info["h5_keys"][name] = {"shape": list(obj.shape), "dtype": str(obj.dtype)}
            f.visititems(_walk)
        manifest[fname] = info
        print(f"       keys: {list(info['h5_keys'].keys())[:6]}")

    manifest_path = data_dir / "data_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[OK] Saved data manifest to {manifest_path}")
    return manifest


if __name__ == "__main__":
    base = Path(os.environ.get("EXP_DATA_DIR", "/data1/hyunwook/micro_manifold_exp/data"))
    download_all(base)

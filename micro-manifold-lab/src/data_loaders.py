"""
data_loaders.py — Clean, deterministic loaders for JetNet30 (zenodo.6975118)
and MOD CMS 2011A Open Data / Pythia 6 MC SIM & GEN (zenodo.3340205, 3341419).
Verified directly against downloaded HDF5 schemas on 2026-12-27.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple, List
import h5py
import numpy as np


def load_jetnet30_classes(
    data_dir: Path,
    classes: List[str] = ["q", "g", "w", "z", "t"],
    n_per_class: int = 6000,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Load balanced JetNet30 samples across (q, g, w, z, t).
    JetNet30 HDF5 `particle_features` has shape [N, 30, 4]:
      (eta_rel, phi_rel, pt_rel, mask)
    and `jet_features` has shape [N, 4]: (pt, eta, mass, num_particles).
    """
    rng = np.random.default_rng(seed)
    all_eta, all_phi, all_pt, all_mask = [], [], [], []
    all_jpt, all_jmass, all_y = [], [], []

    for cid, cname in enumerate(classes):
        path = data_dir / f"jetnet_{cname}.hdf5"
        with h5py.File(path, "r") as f:
            pf = f["particle_features"]
            jf = f["jet_features"]
            n_tot = pf.shape[0]
            idx_pool = rng.choice(n_tot, size=min(n_per_class * 2, n_tot), replace=False)
            idx_pool.sort()
            pf_sub = pf[idx_pool]
            jf_sub = jf[idx_pool]

        mask = (pf_sub[:, :, 3] > 0.5) & (pf_sub[:, :, 2] > 0)
        n_valid = np.sum(mask, axis=1)
        keep = (n_valid >= 4) & (jf_sub[:, 0] > 400.0)
        keep_idx = np.where(keep)[0][:n_per_class]

        pf_k = pf_sub[keep_idx]
        jf_k = jf_sub[keep_idx]
        eta_k = pf_k[:, :, 0].astype(np.float32)
        phi_k = pf_k[:, :, 1].astype(np.float32)
        pt_k = (pf_k[:, :, 2] * jf_k[:, 0:1]).astype(np.float32)
        mask_k = (pf_k[:, :, 3] > 0.5) & (pt_k > 0)

        all_eta.append(eta_k)
        all_phi.append(phi_k)
        all_pt.append(pt_k)
        all_mask.append(mask_k)
        all_jpt.append(jf_k[:, 0].astype(np.float32))
        all_jmass.append(jf_k[:, 2].astype(np.float32))
        all_y.append(np.full(len(keep_idx), cid, dtype=np.int32))

    return {
        "eta": np.concatenate(all_eta, axis=0),
        "phi": np.concatenate(all_phi, axis=0),
        "pt": np.concatenate(all_pt, axis=0),
        "mask": np.concatenate(all_mask, axis=0),
        "jet_pt": np.concatenate(all_jpt, axis=0),
        "jet_mass": np.concatenate(all_jmass, axis=0),
        "labels": np.concatenate(all_y, axis=0),
        "class_names": np.array(classes),
    }


def load_mod_cms_h5(
    h5_path: Path,
    n_jets: int = 6000,
    max_particles: int = 30,
    pt_range: Tuple[float, float] = (450.0, 650.0),
    abs_eta_max: float = 1.9,
    min_const_pt: float = 0.5,
    use_gen: bool = False,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Load MOD CMS 2011A Open Data / SIM / GEN HDF5 file using verified exact keys:
      - `jets_f`: cols [jet_pt, jet_y, jet_phi, jet_m, jet_eta, ...]
      - `pfcs` / `pfcs_index` (for CMS Data & SIM) OR `gens` / `gens_index` (for GEN)
        with particle columns [pt, y, phi, m, pid, vertex].
    Applies standard CHS pileup mitigation (vertex <= 0 for PFCs, i.e., primary vertex +
    neutrals) and pT_const >= min_const_pt (0.5 GeV), keeping top `max_particles` by pT.
    """
    rng = np.random.default_rng(seed)
    with h5py.File(h5_path, "r") as f:
        jf = f["jets_f"][:]
        if use_gen or ("pfcs" not in f):
            p_ds = f["gens"]
            offsets = f["gens_index"][:]
            is_pfc = False
        else:
            p_ds = f["pfcs"]
            offsets = f["pfcs_index"][:]
            is_pfc = True

        jpt = jf[:, 0]
        jy = jf[:, 1]
        jmass = jf[:, 3]
        jeta = jf[:, 4]

        starts = offsets[:-1]
        ends = offsets[1:]
        counts = ends - starts

        sel = (jpt >= pt_range[0]) & (jpt <= pt_range[1]) & (np.abs(jeta) <= abs_eta_max) & (counts >= 4)
        idx_all = np.where(sel)[0]
        if len(idx_all) > int(n_jets * 1.2):
            idx_pool = rng.choice(idx_all, size=int(n_jets * 1.2), replace=False)
            idx_pool.sort()
        else:
            idx_pool = idx_all

        eta_list, phi_list, pt_list, mask_list = [], [], [], []
        jpt_list, jmass_list = [], []

        for ji in idx_pool:
            if len(eta_list) >= n_jets:
                break
            s0, s1 = int(starts[ji]), int(ends[ji])
            chunk = p_ds[s0:s1]  # [m, 6]: (pt, y, phi, m, pid, vertex)
            c_pt = chunk[:, 0]
            c_y = chunk[:, 1]
            c_phi = chunk[:, 2]
            c_vtx = chunk[:, 5]
            if is_pfc:
                valid = (c_pt >= min_const_pt) & (c_vtx <= 0.5)
            else:
                valid = c_pt >= min_const_pt
            if np.sum(valid) < 4:
                continue
            c_pt = c_pt[valid]
            c_y = c_y[valid]
            c_phi = c_phi[valid]

            order = np.argsort(-c_pt)[:max_particles]
            K = len(order)
            e_row = np.zeros(max_particles, dtype=np.float32)
            p_row = np.zeros(max_particles, dtype=np.float32)
            t_row = np.zeros(max_particles, dtype=np.float32)
            m_row = np.zeros(max_particles, dtype=bool)
            t_row[:K] = c_pt[order]
            e_row[:K] = c_y[order]
            p_row[:K] = c_phi[order]
            m_row[:K] = True

            eta_list.append(e_row)
            phi_list.append(p_row)
            pt_list.append(t_row)
            mask_list.append(m_row)
            jpt_list.append(float(jpt[ji]))
            jmass_list.append(float(jmass[ji]))

    return {
        "eta": np.stack(eta_list, axis=0),
        "phi": np.stack(phi_list, axis=0),
        "pt": np.stack(pt_list, axis=0),
        "mask": np.stack(mask_list, axis=0),
        "jet_pt": np.array(jpt_list, dtype=np.float32),
        "jet_mass": np.array(jmass_list, dtype=np.float32),
    }

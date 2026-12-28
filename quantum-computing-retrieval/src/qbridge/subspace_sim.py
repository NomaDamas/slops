from itertools import chain, combinations
import math
from typing import Sequence

import numpy as np

from qbridge.circuits import (
    QBridgeCircuitSpec,
    resolve_fuse_cost_mixer,
    unpack_layer_params,
)
from qbridge.hamiltonian import (
    FoldedHamiltonian,
    MHMFInstance,
    evaluate_batch_objectives,
)


class DickeSubspaceSimulator:
    def __init__(self, num_qubits: int, budget_k: int) -> None:
        if num_qubits < 1:
            raise ValueError("num_qubits must be >= 1")
        if budget_k < 0 or budget_k > num_qubits:
            raise ValueError(f"budget_k={budget_k} out of range for M={num_qubits}")
        self.num_qubits = int(num_qubits)
        self.budget_k = int(budget_k)
        self._dim = math.comb(self.num_qubits, self.budget_k)

        bit_weights = np.uint64(1) << np.arange(
            self.num_qubits - 1, -1, -1, dtype=np.uint64
        )
        if self.budget_k == 0:
            combos = np.zeros((1, 0), dtype=np.intp)
            masks = np.zeros(1, dtype=np.uint64)
        else:
            flat = np.fromiter(
                chain.from_iterable(combinations(range(self.num_qubits), self.budget_k)),
                dtype=np.intp,
                count=self._dim * self.budget_k,
            )
            combos = flat.reshape(self._dim, self.budget_k)
            masks = np.sum(bit_weights[combos], axis=1, dtype=np.uint64)

        order = np.argsort(masks)
        self.basis_masks = masks[order]
        self._bit_weights = bit_weights

        bitstrings = np.zeros((self._dim, self.num_qubits), dtype=np.uint8)
        if self.budget_k > 0:
            sorted_combos = combos[order]
            row_idx = np.repeat(np.arange(self._dim, dtype=np.intp), self.budget_k)
            bitstrings[row_idx, sorted_combos.ravel()] = 1
        self.basis_bitstrings = bitstrings

        self._mask_to_idx: dict[int, int] | None = None
        self._edge_cache: dict[
            tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        self._diag_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def mask_to_idx(self) -> dict[int, int]:
        if self._mask_to_idx is None:
            self._mask_to_idx = {
                int(mask): idx for idx, mask in enumerate(self.basis_masks)
            }
        return self._mask_to_idx

    def indices_to_mask(self, selected_indices: Sequence[int]) -> int:
        mask = 0
        for idx in selected_indices:
            mask |= 1 << (self.num_qubits - 1 - int(idx))
        return mask

    def bitstring_to_mask(self, bitstring: Sequence[int] | np.ndarray) -> int:
        arr = np.asarray(bitstring, dtype=np.uint8).ravel()
        if len(arr) != self.num_qubits:
            raise ValueError(f"Expected bitstring length {self.num_qubits}, got {len(arr)}")
        mask = 0
        for idx, bit in enumerate(arr):
            if int(bit) != 0:
                mask |= 1 << (self.num_qubits - 1 - idx)
        return mask

    def project_full_statevector(self, full_statevector: np.ndarray) -> np.ndarray:
        sv = np.asarray(full_statevector, dtype=np.complex128).ravel()
        expected = 1 << self.num_qubits
        if len(sv) != expected:
            raise ValueError(f"Expected full statevector length {expected}, got {len(sv)}")
        return sv[self.basis_masks].copy()

    def get_edge_indices(
        self,
        u: int,
        v: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (int(u), int(v))
        cached = self._edge_cache.get(key)
        if cached is not None:
            return cached

        bit_u = self._bit_weights[u]
        bit_v = self._bit_weights[v]
        has_u = (self.basis_masks & bit_u) != 0
        has_v = (self.basis_masks & bit_v) != 0

        idx_01 = np.flatnonzero((~has_u) & has_v)
        partner_masks = self.basis_masks[idx_01] ^ (bit_u | bit_v)
        idx_10 = np.searchsorted(self.basis_masks, partner_masks)
        idx_11 = np.flatnonzero(has_u & has_v)

        entry = (idx_01, idx_10, idx_11)
        self._edge_cache[key] = entry
        return entry

    def initial_stratified_w_state(
        self,
        buckets: Sequence[Sequence[int]],
    ) -> np.ndarray:
        if len(buckets) != self.budget_k:
            raise ValueError(
                f"Expected {self.budget_k} buckets for stratified-W prep, got {len(buckets)}"
            )
        in_support = np.ones(self._dim, dtype=bool)
        expected_support = 1
        seen_nodes: set[int] = set()
        for bucket in buckets:
            b_nodes = [int(node) for node in bucket]
            if len(b_nodes) == 0:
                raise ValueError("Buckets must be non-empty")
            seen_nodes.update(b_nodes)
            expected_support *= len(b_nodes)
            in_support &= np.sum(self.basis_bitstrings[:, b_nodes], axis=1) == 1

        if len(seen_nodes) != self.num_qubits:
            raise ValueError("Buckets must partition all M qubits")
        count = int(np.sum(in_support))
        if count != expected_support:
            raise ValueError(
                f"Stratified-W support size mismatch: expected {expected_support}, got {count}"
            )

        state = np.zeros(self._dim, dtype=np.complex128)
        state[in_support] = 1.0 / math.sqrt(float(count))
        return state

    def initial_uniform_dicke_state(self) -> np.ndarray:
        return np.full(
            self._dim,
            1.0 / math.sqrt(float(self._dim)),
            dtype=np.complex128,
        )

    def _get_folded_diagonals(
        self,
        folded: FoldedHamiltonian,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cache_key = id(folded)
        cached = self._diag_cache.get(cache_key)
        if cached is not None:
            return cached

        r_eff = np.asarray(folded.r_eff, dtype=np.float64)
        r_diag = (self.basis_bitstrings.astype(np.float64) - 0.5) @ r_eff

        zzz_diag = np.zeros(self._dim, dtype=np.float64)
        for ti, tj, tl, t_val in folded.triples_zzz:
            parity = (
                self.basis_bitstrings[:, ti]
                ^ self.basis_bitstrings[:, tj]
                ^ self.basis_bitstrings[:, tl]
            )
            sign = 1.0 - 2.0 * parity.astype(np.float64)
            zzz_diag += float(t_val) * sign

        j_all_diag = np.zeros(self._dim, dtype=np.float64)
        for u, v, j_val in folded.j_eff_edges:
            both = (self.basis_bitstrings[:, u] & self.basis_bitstrings[:, v]).astype(
                np.float64
            )
            j_all_diag += float(j_val) * both

        result = (r_diag, zzz_diag, j_all_diag)
        if len(self._diag_cache) > 64:
            self._diag_cache.clear()
        self._diag_cache[cache_key] = result
        return result

    def apply_layer(
        self,
        state: np.ndarray,
        folded: FoldedHamiltonian,
        gamma_l: float,
        beta_l: float,
        a1_l: float,
        a2_l: float,
        a3_l: float,
        spec: QBridgeCircuitSpec,
    ) -> np.ndarray:
        psi = state.astype(np.complex128, copy=True)
        should_fuse = resolve_fuse_cost_mixer(spec)
        r_diag, zzz_diag, j_all_diag = self._get_folded_diagonals(folded)

        diag_phase = gamma_l * r_diag
        if not should_fuse:
            diag_phase = diag_phase + gamma_l * j_all_diag
        if spec.include_triples and len(folded.triples_zzz) > 0:
            diag_phase = diag_phase - 0.125 * gamma_l * zzz_diag
        psi *= np.exp(1j * diag_phase)

        j_map: dict[tuple[int, int], float] = {}
        for u, v, val in folded.j_eff_edges:
            j_map[(min(int(u), int(v)), max(int(u), int(v)))] = float(val)

        g1 = np.asarray(folded.g1_unfolded, dtype=np.float64)
        g2 = np.asarray(folded.g2_unfolded, dtype=np.float64)
        g3 = np.asarray(folded.g3_unfolded, dtype=np.float64)

        fused_applied: set[tuple[int, int]] = set()
        for color_group in (spec.inter_edge_colors, spec.intra_edge_colors):
            for color_layer in color_group:
                for raw_u, raw_v in color_layer:
                    u, v = int(raw_u), int(raw_v)
                    edge = (min(u, v), max(u, v))
                    if spec.use_chiral_cd:
                        alpha_uv = (
                            a1_l * float(g1[v] - g1[u])
                            + a2_l * float(g2[v] - g2[u])
                            + a3_l * float(g3[v] - g3[u])
                        )
                    else:
                        alpha_uv = 0.0

                    if should_fuse and edge not in fused_applied:
                        phi_uv = -float(gamma_l * j_map.get(edge, 0.0))
                        fused_applied.add(edge)
                    else:
                        phi_uv = 0.0

                    idx_01, idx_10, idx_11 = self.get_edge_indices(u, v)

                    if abs(alpha_uv) <= 1e-15:
                        if abs(beta_l) > 1e-15:
                            c = math.cos(beta_l)
                            ms = -1j * math.sin(beta_l)
                            a01 = psi[idx_01].copy()
                            a10 = psi[idx_10]
                            psi[idx_01] = c * a01 + ms * a10
                            psi[idx_10] = ms * a01 + c * a10
                    else:
                        theta_eff = math.hypot(beta_l, alpha_uv)
                        zeta = math.atan2(alpha_uv, beta_l)
                        c = math.cos(theta_eff)
                        s = math.sin(theta_eff)
                        u01 = -1j * complex(math.cos(zeta), math.sin(zeta)) * s
                        u10 = -1j * complex(math.cos(zeta), -math.sin(zeta)) * s
                        a01 = psi[idx_01].copy()
                        a10 = psi[idx_10]
                        psi[idx_01] = c * a01 + u01 * a10
                        psi[idx_10] = u10 * a01 + c * a10

                    if abs(phi_uv) > 1e-15 and len(idx_11) > 0:
                        psi[idx_11] *= complex(math.cos(phi_uv), -math.sin(phi_uv))

        if should_fuse and len(spec.long_range_cost_edges) > 0:
            seen_long: set[tuple[int, int]] = set()
            for raw_u, raw_v in spec.long_range_cost_edges:
                edge = (min(int(raw_u), int(raw_v)), max(int(raw_u), int(raw_v)))
                if edge in seen_long or edge in fused_applied:
                    continue
                seen_long.add(edge)
                j_val = j_map.get(edge, 0.0)
                phase = float(gamma_l * j_val)
                if abs(phase) > 1e-15:
                    _, _, idx_11 = self.get_edge_indices(edge[0], edge[1])
                    if len(idx_11) > 0:
                        psi[idx_11] *= complex(math.cos(phase), math.sin(phase))

        return psi

    def simulate_qbridge(
        self,
        folded: FoldedHamiltonian,
        params: np.ndarray,
        spec: QBridgeCircuitSpec,
    ) -> np.ndarray:
        if folded.num_qubits != self.num_qubits or folded.budget_k != self.budget_k:
            raise ValueError(
                f"Simulator ({self.num_qubits}, {self.budget_k}) does not match "
                f"Hamiltonian ({folded.num_qubits}, {folded.budget_k})"
            )

        if spec.use_stratified_w:
            state = self.initial_stratified_w_state(spec.buckets)
        else:
            state = self.initial_uniform_dicke_state()

        layer_params = unpack_layer_params(
            params=params,
            p_layers=spec.p_layers,
            param_mode=spec.param_mode,
            use_chiral_cd=spec.use_chiral_cd,
        )

        for gamma_l, beta_l, a1_l, a2_l, a3_l in layer_params:
            state = self.apply_layer(
                state=state,
                folded=folded,
                gamma_l=gamma_l,
                beta_l=beta_l,
                a1_l=a1_l,
                a2_l=a2_l,
                a3_l=a3_l,
                spec=spec,
            )

        return state

    def expected_objective(
        self,
        state: np.ndarray,
        energies: np.ndarray,
    ) -> float:
        probs = np.abs(state) ** 2
        return float(np.dot(probs, energies))

    def cvar_objective(
        self,
        state: np.ndarray,
        energies: np.ndarray,
        alpha: float = 0.20,
        sorted_desc_indices: np.ndarray | None = None,
        sorted_desc_energies: np.ndarray | None = None,
    ) -> float:
        probs = np.abs(state) ** 2
        if alpha >= 1.0:
            return float(np.dot(probs, energies))
        if alpha <= 0.0:
            return float(np.max(energies))

        if sorted_desc_indices is None or sorted_desc_energies is None:
            sorted_desc_indices = np.argsort(energies)[::-1]
            sorted_desc_energies = energies[sorted_desc_indices]

        p_sorted = probs[sorted_desc_indices]
        cum = np.cumsum(p_sorted)
        cut = int(np.searchsorted(cum, alpha, side="left"))
        if cut >= len(p_sorted):
            total_mass = float(cum[-1]) if len(cum) > 0 else 1.0
            return float(np.dot(p_sorted, sorted_desc_energies) / max(total_mass, 1e-15))

        prev_mass = float(cum[cut - 1]) if cut > 0 else 0.0
        head_sum = (
            float(np.dot(p_sorted[:cut], sorted_desc_energies[:cut])) if cut > 0 else 0.0
        )
        rem = float(alpha) - prev_mass
        return float((head_sum + rem * float(sorted_desc_energies[cut])) / float(alpha))

    def sample_bitstrings(
        self,
        state: np.ndarray,
        num_shots: int,
        seed: int,
    ) -> np.ndarray:
        probs = np.abs(state) ** 2
        total = float(np.sum(probs))
        if total <= 0.0:
            raise ValueError("Cannot sample from zero-norm state")
        probs = probs / total
        rng = np.random.default_rng(seed)
        chosen = rng.choice(self._dim, size=int(num_shots), p=probs)
        return self.basis_bitstrings[chosen].copy()

    def distribution_metrics(
        self,
        state: np.ndarray,
        instance: MHMFInstance,
        optimal_value: float,
        optimal_mask: int | None = None,
    ) -> dict[str, float]:
        energies = evaluate_batch_objectives(instance, self.basis_bitstrings)
        probs = np.abs(state) ** 2
        norm_err = abs(float(np.sum(probs)) - 1.0)
        exp_obj = float(np.dot(probs, energies))
        cvar_obj = self.cvar_objective(state, energies, alpha=0.20)

        if optimal_mask is not None:
            pos = int(np.searchsorted(self.basis_masks, np.uint64(optimal_mask)))
            if pos < self._dim and int(self.basis_masks[pos]) == int(optimal_mask):
                opt_prob = float(probs[pos])
            else:
                opt_prob = 0.0
        else:
            opt_prob = float(np.sum(probs[energies >= float(optimal_value) - 1e-9]))

        if opt_prob >= 1.0 - 1e-15:
            tts_99 = 1.0
        elif opt_prob > 0.0:
            tts_99 = float(math.ceil(math.log(0.01) / math.log(1.0 - opt_prob)))
        else:
            tts_99 = float("inf")

        denom = float(optimal_value) if abs(float(optimal_value)) > 1e-12 else 1.0
        top_idx = int(np.argmax(probs))

        return {
            "expected_objective": exp_obj,
            "approx_ratio": exp_obj / denom,
            "cvar_020_objective": cvar_obj,
            "cvar_020_approx_ratio": cvar_obj / denom,
            "optimal_hit_probability": opt_prob,
            "tts_99_shots": tts_99,
            "top_probability": float(probs[top_idx]),
            "best_probable_objective": float(energies[top_idx]),
            "norm_error": norm_err,
        }

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any

from azure.quantum import Workspace
from azure.quantum.target.rigetti import InputParams, Result as RigettiResult, Rigetti
import cirq
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from qbridge_v2.ifpp import build_dual_rail_ghz_as_ifpp, evaluate_dual_rail_samples


ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
JSON_OUT = RESULTS_DIR / "v2_exp1e_azure_qpu.json"
CSV_OUT = RESULTS_DIR / "v2_exp1e_azure_qpu.csv"

DEFAULT_RESOURCE_GROUP = "<azure-resource-group>"
DEFAULT_WORKSPACE = "ws-qbridge-v2-qpu"
DEFAULT_LOCATION = "westus"
QVM_TARGET = "rigetti.sim.qvm"
QPU_TARGET = "rigetti.qpu.cepheus-1-108q"
USD_PER_10MS = 0.02
BOOTSTRAP_RESAMPLES = 500
BOOTSTRAP_SEED = 20261227
HARD_BUDGET_USD = 5.00
MODE_NAMES = ("a0", "b0", "c0", "a1", "b1", "c1", "a0p")


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


def _get_subscription_id() -> str:
    return subprocess.check_output(
        ["az", "account", "show", "--query", "id", "-o", "tsv"],
        text=True,
    ).strip()


def _connect_workspace(
    resource_group: str,
    workspace_name: str,
    location: str,
) -> Workspace:
    return Workspace(
        subscription_id=_get_subscription_id(),
        resource_group=resource_group,
        name=workspace_name,
        location=location,
    )


def build_state_compiled_as_ifpp_cirq(
    theta: float,
    measure: bool = False,
    t1t2_scheduled: bool = False,
) -> tuple[cirq.Circuit, list[cirq.Qid]]:
    q = [cirq.LineQubit(i) for i in range(7)]
    a0, b0, c0, a1, b1, c1, a0p = q
    if t1t2_scheduled:
        ops: list[cirq.Operation] = [
            cirq.ry(2.0 * float(theta)).on(b1),
            cirq.H(a1),
            cirq.CZ(a1, b1),
            cirq.H(a1),
            cirq.H(c1),
            cirq.CZ(b1, c1),
            cirq.H(c1),
            cirq.X(a0),
            cirq.X(b0),
            cirq.X(c0),
            cirq.CNOT(a1, a0),
            cirq.CNOT(b1, b0),
            cirq.CNOT(c1, c0),
            cirq.ry(math.pi / 4.0).on(a0p),
            cirq.CNOT(a0, a0p),
            cirq.ry(-math.pi / 4.0).on(a0p),
            cirq.CNOT(a0, a0p),
            cirq.CNOT(a0p, a0),
        ]
    else:
        ops = [
            cirq.X(a0),
            cirq.X(b0),
            cirq.X(c0),
            cirq.H(a1),
            cirq.ry(2.0 * float(theta)).on(b1),
            cirq.H(c1),
            cirq.CNOT(b1, b0),
            cirq.CZ(a1, b1),
            cirq.CZ(b1, c1),
            cirq.H(a1),
            cirq.H(c1),
            cirq.CNOT(a1, a0),
            cirq.CNOT(c1, c0),
            cirq.ry(math.pi / 4.0).on(a0p),
            cirq.CNOT(a0, a0p),
            cirq.ry(-math.pi / 4.0).on(a0p),
            cirq.CNOT(a0, a0p),
            cirq.CNOT(a0p, a0),
        ]
    if measure:
        ops.append(cirq.measure(*q, key="m"))
    return cirq.Circuit(ops), q


def build_as_ifpp_artifacts(
    theta: float,
    variant: str = "state_compiled_7cz",
    rewiring_pragma: str = "PARTIAL",
) -> dict[str, Any]:
    ref_circ, ref_qubits = build_dual_rail_ghz_as_ifpp(float(theta), measure=False)
    if variant in ("state_compiled_7cz", "state_compiled_7cz_t1t2"):
        is_t1t2 = variant == "state_compiled_7cz_t1t2"
        cirq_src, q_src = build_state_compiled_as_ifpp_cirq(
            float(theta), measure=False, t1t2_scheduled=is_t1t2
        )
        compiled = cirq.optimize_for_target_gateset(
            cirq_src, gateset=cirq.CZTargetGateset()
        )
        qc = QuantumCircuit(7, 7, name=f"as_ifpp_7q_{variant}_th{theta:.3f}")
        if is_t1t2:
            qc.ry(2.0 * float(theta), 4)
            qc.h(3)
            qc.cz(3, 4)
            qc.h(3)
            qc.h(5)
            qc.cz(4, 5)
            qc.h(5)
            qc.x(0)
            qc.x(1)
            qc.x(2)
            qc.cx(3, 0)
            qc.cx(4, 1)
            qc.cx(5, 2)
            qc.ry(math.pi / 4.0, 6)
            qc.cx(0, 6)
            qc.ry(-math.pi / 4.0, 6)
            qc.cx(0, 6)
            qc.cx(6, 0)
        else:
            qc.x(0)
            qc.x(1)
            qc.x(2)
            qc.h(3)
            qc.ry(2.0 * float(theta), 4)
            qc.h(5)
            qc.cx(4, 1)
            qc.cz(3, 4)
            qc.cz(4, 5)
            qc.h(3)
            qc.h(5)
            qc.cx(3, 0)
            qc.cx(5, 2)
            qc.ry(math.pi / 4.0, 6)
            qc.cx(0, 6)
            qc.ry(-math.pi / 4.0, 6)
            qc.cx(0, 6)
            qc.cx(6, 0)
        qc_nom = qc.copy()
        for i in range(7):
            qc.measure(i, i)

        quil_lines: list[str] = []
        if rewiring_pragma:
            quil_lines.append(f'PRAGMA INITIAL_REWIRING "{rewiring_pragma}"')
        quil_lines.append("DECLARE ro BIT[7]")
        if is_t1t2:
            quil_lines.extend(
                [
                    f"RY({2.0 * float(theta):.16g}) 4",
                    "H 3",
                    "CZ 3 4",
                    "H 3",
                    "H 5",
                    "CZ 4 5",
                    "H 5",
                    "X 0",
                    "X 1",
                    "X 2",
                    "CNOT 3 0",
                    "CNOT 4 1",
                    "CNOT 5 2",
                    "RY(pi/4) 6",
                    "CNOT 0 6",
                    "RY(-pi/4) 6",
                    "CNOT 0 6",
                    "CNOT 6 0",
                ]
            )
        else:
            quil_lines.extend(
                [
                    "X 0",
                    "X 1",
                    "X 2",
                    "H 3",
                    f"RY({2.0 * float(theta):.16g}) 4",
                    "H 5",
                    "CNOT 4 1",
                    "CZ 3 4",
                    "CZ 4 5",
                    "H 3",
                    "H 5",
                    "CNOT 3 0",
                    "CNOT 5 2",
                    "RY(pi/4) 6",
                    "CNOT 0 6",
                    "RY(-pi/4) 6",
                    "CNOT 0 6",
                    "CNOT 6 0",
                ]
            )
        for i in range(7):
            quil_lines.append(f"MEASURE {i} ro[{i}]")
        n_cz = sum(
            1 for op in compiled.all_operations() if isinstance(op.gate, cirq.CZPowGate)
        )
        gate_counts = {
            "compiled_cz": int(n_cz),
            "non_gaussian_interaction_cz": 2,
            "cirq_cz_depth": int(len(compiled)),
            "quil_gate_lines": 18,
            "logical_swaps": 0,
        }
        mode_edges = [[0, 3], [0, 6], [1, 4], [2, 5], [3, 4], [4, 5]]
    elif variant == "unitary_14cz":
        compiled = cirq.optimize_for_target_gateset(
            ref_circ, gateset=cirq.CZTargetGateset()
        )
        qmap = {qb: idx for idx, qb in enumerate(ref_qubits)}
        qc = QuantumCircuit(7, 7, name=f"as_ifpp_7q_14cz_th{theta:.3f}")
        quil_lines = []
        if rewiring_pragma:
            quil_lines.append(f'PRAGMA INITIAL_REWIRING "{rewiring_pragma}"')
        quil_lines.append("DECLARE ro BIT[7]")
        n_cz = 0
        for op in compiled.all_operations():
            g = op.gate
            if isinstance(g, cirq.CZPowGate):
                u, v = qmap[op.qubits[0]], qmap[op.qubits[1]]
                qc.cz(u, v)
                quil_lines.append(f"CZ {u} {v}")
                n_cz += 1
            elif isinstance(g, cirq.PhasedXZGate):
                t = qmap[op.qubits[0]]
                a_rad = float(g.axis_phase_exponent) * math.pi
                x_rad = float(g.x_exponent) * math.pi
                z_rad = float(g.z_exponent) * math.pi
                if abs(a_rad) > 1e-15:
                    qc.rz(-a_rad, t)
                    quil_lines.append(f"RZ({-a_rad:.16g}) {t}")
                if abs(x_rad) > 1e-15:
                    qc.rx(x_rad, t)
                    quil_lines.append(f"RX({x_rad:.16g}) {t}")
                if abs(a_rad + z_rad) > 1e-15:
                    qc.rz(a_rad + z_rad, t)
                    quil_lines.append(f"RZ({a_rad + z_rad:.16g}) {t}")
            else:
                raise ValueError(f"Unexpected gate: {op}")
        qc_nom = qc.copy()
        for i in range(7):
            qc.measure(i, i)
            quil_lines.append(f"MEASURE {i} ro[{i}]")
        gate_counts = {
            "compiled_cz": int(n_cz),
            "non_gaussian_interaction_cz": 2,
            "cirq_cz_depth": int(len(compiled)),
            "quil_gate_lines": int(len(quil_lines) - 9),
            "logical_swaps": 0,
        }
        mode_edges = [[0, 3], [0, 6], [1, 4], [2, 5], [3, 4], [4, 5]]
    else:
        raise ValueError(f"Unknown circuit variant: {variant}")

    return {
        "variant": variant,
        "theta": float(theta),
        "ref_circuit": ref_circ,
        "ref_qubits": ref_qubits,
        "compiled_cirq": compiled,
        "qiskit_circuit_no_meas": qc_nom,
        "qiskit_circuit": qc,
        "quil_program": "\n".join(quil_lines) + "\n",
        "rewiring_pragma": rewiring_pragma,
        "gate_counts": gate_counts,
        "mode_edges": mode_edges,
    }


def _parse_quil_angle(expr: str) -> float:
    cleaned = expr.strip()
    if cleaned == "pi/4":
        return math.pi / 4.0
    if cleaned == "-pi/4":
        return -math.pi / 4.0
    if cleaned == "pi/2":
        return math.pi / 2.0
    if cleaned == "-pi/2":
        return -math.pi / 2.0
    return float(cleaned)


def _simulate_quil_locally(quil_program: str) -> tuple[np.ndarray, np.ndarray]:
    qubits = [cirq.LineQubit(i) for i in range(7)]
    ops: list[cirq.Operation] = []
    meas_map: dict[int, int] = {}

    for raw_line in quil_program.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("DECLARE") or line.startswith("PRAGMA"):
            continue
        if line.startswith("X "):
            ops.append(cirq.X(qubits[int(line.split()[1])]))
        elif line.startswith("H "):
            ops.append(cirq.H(qubits[int(line.split()[1])]))
        elif line.startswith("CZ "):
            parts = line.split()
            ops.append(cirq.CZ(qubits[int(parts[1])], qubits[int(parts[2])]))
        elif line.startswith("CNOT "):
            parts = line.split()
            ops.append(cirq.CNOT(qubits[int(parts[1])], qubits[int(parts[2])]))
        elif line.startswith("RZ("):
            ang_str, q_str = line[3:].split(")")
            ops.append(cirq.rz(_parse_quil_angle(ang_str)).on(qubits[int(q_str.strip())]))
        elif line.startswith("RX("):
            ang_str, q_str = line[3:].split(")")
            ops.append(cirq.rx(_parse_quil_angle(ang_str)).on(qubits[int(q_str.strip())]))
        elif line.startswith("RY("):
            ang_str, q_str = line[3:].split(")")
            ops.append(cirq.ry(_parse_quil_angle(ang_str)).on(qubits[int(q_str.strip())]))
        elif line.startswith("MEASURE "):
            parts = line.split()
            q_idx = int(parts[1])
            ro_idx = int(parts[2].split("[")[1].split("]")[0])
            meas_map[ro_idx] = q_idx
        else:
            raise ValueError(f"Unsupported Quil instruction: {line}")

    order = [qubits[meas_map[i]] for i in range(7)]
    sv = cirq.Simulator(dtype=np.complex128).simulate(
        cirq.Circuit(ops), qubit_order=order
    ).final_state_vector
    return sv, np.real(np.conj(sv) * sv)


def verify_local_equivalence(
    thetas: tuple[float, ...] = (0.15, 0.20),
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant in ("state_compiled_7cz", "state_compiled_7cz_t1t2", "unitary_14cz"):
        for theta in thetas:
            art = build_as_ifpp_artifacts(theta, variant=variant)
            sv_ref = cirq.Simulator(dtype=np.complex128).simulate(
                art["ref_circuit"], qubit_order=art["ref_qubits"]
            ).final_state_vector
            p_ref = np.real(np.conj(sv_ref) * sv_ref)

            sv_q = Statevector.from_instruction(art["qiskit_circuit_no_meas"]).data
            p_qiskit = np.zeros(128, dtype=np.float64)
            for idx in range(128):
                big_idx = 0
                for i in range(7):
                    bit = (idx >> i) & 1
                    big_idx |= bit << (6 - i)
                p_qiskit[big_idx] = float(abs(sv_q[idx]) ** 2)

            sv_quil, p_quil = _simulate_quil_locally(art["quil_program"])
            state_overlap = float(abs(np.vdot(sv_ref, sv_quil)))
            diff_qiskit = float(np.max(np.abs(p_ref - p_qiskit)))
            diff_quil = float(np.max(np.abs(p_ref - p_quil)))
            if diff_qiskit > 1e-12 or diff_quil > 1e-12 or abs(1.0 - state_overlap) > 1e-12:
                raise RuntimeError(
                    f"Equivalence check failed ({variant}, theta={theta}): "
                    f"qiskit={diff_qiskit}, quil={diff_quil}, overlap={state_overlap}"
                )

            ideal_p = math.sin(float(theta)) ** 2
            ideal_r3 = 1.0 / (ideal_p**2)
            ideal_r2 = 1.0 / ideal_p
            rows.append(
                {
                    "variant": variant,
                    "theta": float(theta),
                    "state_fidelity_vs_ifpp_py": state_overlap,
                    "max_prob_diff_qiskit_vs_cirq": diff_qiskit,
                    "max_prob_diff_quil_vs_cirq": diff_quil,
                    "ideal_p_tri": float(ideal_p),
                    "ideal_p_dup": 0.0,
                    "ideal_r3": float(ideal_r3),
                    "ideal_r2": float(ideal_r2),
                    "ideal_r3_over_max1_r2": float(ideal_r3 / max(1.0, ideal_r2)),
                    "gate_counts": art["gate_counts"],
                    "mode_edges": art["mode_edges"],
                }
            )
    return rows


def _samples_to_histogram(samples: np.ndarray) -> dict[str, int]:
    arr = np.asarray(samples, dtype=np.uint8)
    counts: dict[str, int] = {}
    for row in arr:
        bstr = "".join("1" if int(b) else "0" for b in row)
        counts[bstr] = counts.get(bstr, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def _hamming_weight_histogram(samples: np.ndarray) -> dict[str, int]:
    arr = np.asarray(samples, dtype=np.uint8)
    weights = np.sum(arr, axis=1)
    return {str(w): int(np.sum(weights == w)) for w in range(arr.shape[1] + 1)}


def compute_metrics_with_bootstrap_ci(
    samples: np.ndarray,
    k: int = 3,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    arr = np.asarray(samples, dtype=np.uint8)
    n_total = int(arr.shape[0])
    point = evaluate_dual_rail_samples(arr, k=k)
    rng = np.random.default_rng(seed)

    boot_surv = np.empty(n_resamples, dtype=np.float64)
    metric_names = ("p_tri", "p_dup", "r3", "r2", "r3_over_max1_r2")
    boot_raw = {m: np.empty(n_resamples, dtype=np.float64) for m in metric_names}
    boot_post = {m: np.empty(n_resamples, dtype=np.float64) for m in metric_names}

    for b in range(n_resamples):
        idx = rng.integers(0, n_total, size=n_total)
        ev = evaluate_dual_rail_samples(arr[idx], k=k)
        boot_surv[b] = float(ev["survival_rate"])
        for m in metric_names:
            boot_raw[m][b] = float(ev["raw"][m])
            boot_post[m][b] = float(ev["postselected"][m])

    def _ci_summary(vals: np.ndarray) -> dict[str, float]:
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return {
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "boot_std": float(np.std(vals)),
        }

    return {
        "total_shots": int(point["total_shots"]),
        "valid_shots": int(point["valid_shots"]),
        "survival_rate": float(point["survival_rate"]),
        "survival_rate_ci95": _ci_summary(boot_surv),
        "raw": {
            **point["raw"],
            "ci95": {m: _ci_summary(boot_raw[m]) for m in metric_names},
            "breaks_psd_ndpp_9x": bool(point["raw"]["r3_over_max1_r2"] > 9.0),
            "breaks_psd_ndpp_9x_ci95_low": bool(
                float(np.percentile(boot_raw["r3_over_max1_r2"], 2.5)) > 9.0
            ),
        },
        "postselected": {
            **point["postselected"],
            "ci95": {m: _ci_summary(boot_post[m]) for m in metric_names},
            "breaks_psd_ndpp_9x": bool(point["postselected"]["r3_over_max1_r2"] > 9.0),
            "breaks_psd_ndpp_9x_ci95_low": bool(
                float(np.percentile(boot_post["r3_over_max1_r2"], 2.5)) > 9.0
            ),
        },
        "bootstrap_resamples": int(n_resamples),
        "bootstrap_seed": int(seed),
    }


def _extract_safe_job_info(job: Any, shots: int) -> dict[str, Any]:
    details = job.details.as_dict()
    cost_est = details.get("costEstimate") or {}
    events = cost_est.get("events") or []
    centiseconds_billed = 0.0
    centiseconds_consumed = 0.0
    unit_price_local = None
    for ev in events:
        if ev.get("dimensionId") == "qpu_time_centiseconds":
            centiseconds_billed += float(ev.get("amountBilled") or 0.0)
            centiseconds_consumed += float(ev.get("amountConsumed") or 0.0)
            unit_price_local = ev.get("unitPrice")
    estimated_usd_from_10ms = centiseconds_billed * USD_PER_10MS
    ms_per_shot = (
        (centiseconds_consumed * 10.0) / float(shots)
        if shots > 0 and centiseconds_consumed > 0
        else None
    )
    return {
        "job_id": str(details.get("id")),
        "job_name": str(details.get("name")),
        "provider_id": str(details.get("providerId")),
        "target": str(details.get("target")),
        "status": str(details.get("status")),
        "input_data_format": str(details.get("inputDataFormat")),
        "output_data_format": str(details.get("outputDataFormat")),
        "input_params": details.get("inputParams"),
        "creation_time_utc": details.get("creationTime"),
        "begin_execution_time_utc": details.get("beginExecutionTime"),
        "end_execution_time_utc": details.get("endExecutionTime"),
        "last_modified_time_utc": details.get("lastModifiedTime"),
        "error_data": details.get("errorData"),
        "cost_estimate_raw": {
            "currency_code": cost_est.get("currencyCode"),
            "estimated_total_local": cost_est.get("estimatedTotal"),
            "qpu_time_centiseconds_billed": float(centiseconds_billed),
            "qpu_time_centiseconds_consumed": float(centiseconds_consumed),
            "unit_price_local_per_10ms": unit_price_local,
            "estimated_cost_usd_at_0_02_per_10ms": float(estimated_usd_from_10ms),
            "implied_qpu_ms_per_shot": ms_per_shot,
        },
    }


def fetch_workspace_billing_ledger(workspace: Workspace) -> dict[str, Any]:
    jobs = list(workspace.list_jobs())
    entries: list[dict[str, Any]] = []
    total_usd = 0.0
    total_cs = 0.0
    total_local = 0.0
    currency = None
    for j in jobs:
        d = j.details.as_dict()
        ce = d.get("costEstimate") or {}
        cs = 0.0
        for ev in ce.get("events") or []:
            if ev.get("dimensionId") == "qpu_time_centiseconds":
                cs += float(ev.get("amountBilled") or 0.0)
        usd = cs * USD_PER_10MS
        loc = float(ce.get("estimatedTotal") or 0.0)
        if ce.get("currencyCode"):
            currency = ce["currencyCode"]
        total_usd += usd
        total_cs += cs
        total_local += loc
        entries.append(
            {
                "job_id": str(d.get("id")),
                "name": str(d.get("name")),
                "target": str(d.get("target")),
                "status": str(d.get("status")),
                "shots": (d.get("inputParams") or {}).get("shots"),
                "centiseconds_billed": float(cs),
                "estimated_cost_usd": float(usd),
                "estimated_cost_local": float(loc),
                "creation_time_utc": d.get("creationTime"),
            }
        )
    entries.sort(key=lambda x: str(x.get("creation_time_utc") or ""))
    return {
        "total_jobs_in_workspace": len(entries),
        "total_centiseconds_billed": float(total_cs),
        "total_estimated_cost_usd": float(total_usd),
        "currency_code": currency,
        "total_estimated_cost_local": float(total_local),
        "hard_budget_cap_usd": HARD_BUDGET_USD,
        "within_hard_budget_cap": bool(total_usd <= HARD_BUDGET_USD),
        "jobs": entries,
    }


def submit_rigetti_quil_job(
    workspace: Workspace,
    target_name: str,
    theta: float,
    shots: int,
    job_label: str,
    variant: str = "state_compiled_7cz",
    rewiring_pragma: str = "PARTIAL",
) -> dict[str, Any]:
    art = build_as_ifpp_artifacts(
        theta=theta,
        variant=variant,
        rewiring_pragma=rewiring_pragma,
    )
    target = Rigetti(workspace=workspace, name=target_name)
    t0 = time.perf_counter()
    submitted_utc = datetime.now(timezone.utc).isoformat()
    job = target.submit(
        input_data=art["quil_program"],
        name=job_label,
        input_params=InputParams(count=int(shots), skip_quilc=False),
    )
    print(
        f"  [Azure] Submitted {job_label} -> {target_name} "
        f"(variant={variant}, theta={theta:.2f}, shots={shots}, job_id={job.id})",
        flush=True,
    )
    job.wait_until_completed()
    wall_s = float(time.perf_counter() - t0)
    completed_utc = datetime.now(timezone.utc).isoformat()

    safe_info = _extract_safe_job_info(job, shots=int(shots))
    if safe_info["status"] not in ("Succeeded", "Completed"):
        raise RuntimeError(
            f"Azure job {job.id} did not succeed: status={safe_info['status']}, "
            f"error={safe_info['error_data']}"
        )

    res = RigettiResult(job)
    samples = np.asarray(res["ro"], dtype=np.uint8)
    if samples.shape != (int(shots), 7):
        raise RuntimeError(f"Unexpected readout shape {samples.shape} for shots={shots}")

    metrics = compute_metrics_with_bootstrap_ci(samples, k=3)
    ideal_p = math.sin(float(theta)) ** 2
    ideal_r3 = 1.0 / (ideal_p**2)
    ideal_r2 = 1.0 / ideal_p
    ideal_ratio = ideal_r3 / max(1.0, ideal_r2)

    record = {
        "label": job_label,
        "variant": variant,
        "target": target_name,
        "is_physical_qpu": bool(target_name == QPU_TARGET),
        "theta": float(theta),
        "shots": int(shots),
        "submitted_local_utc": submitted_utc,
        "completed_local_utc": completed_utc,
        "wall_clock_seconds": wall_s,
        "bit_order_convention": "ro[0..6] = (a0, b0, c0, a1, b1, c1, a0p); duplicate pair = (0, 6); triadic target = (3, 4, 5)",
        "rewiring_pragma": rewiring_pragma,
        "gate_counts": art["gate_counts"],
        "ideal": {
            "p_tri": float(ideal_p),
            "p_dup": 0.0,
            "r3": float(ideal_r3),
            "r2": float(ideal_r2),
            "r3_over_max1_r2": float(ideal_ratio),
        },
        "azure_job": safe_info,
        "metrics": metrics,
        "hamming_weight_histogram": _hamming_weight_histogram(samples),
        "raw_bitstring_histogram": _samples_to_histogram(samples),
        "quil_program": art["quil_program"],
    }
    cost_usd = safe_info["cost_estimate_raw"]["estimated_cost_usd_at_0_02_per_10ms"]
    ms_shot = safe_info["cost_estimate_raw"]["implied_qpu_ms_per_shot"]
    print(
        f"  [Done] {job_label} ({target_name}): surv={metrics['survival_rate']:.4f} "
        f"({metrics['valid_shots']}/{metrics['total_shots']}) | "
        f"raw R3/R2={metrics['raw']['r3_over_max1_r2']:.2f}x "
        f"[{metrics['raw']['ci95']['r3_over_max1_r2']['ci95_low']:.2f}, "
        f"{metrics['raw']['ci95']['r3_over_max1_r2']['ci95_high']:.2f}] "
        f"(Pdup={metrics['raw']['p_dup']:.4f}) | "
        f"post R3/R2={metrics['postselected']['r3_over_max1_r2']:.2f}x "
        f"[{metrics['postselected']['ci95']['r3_over_max1_r2']['ci95_low']:.2f}, "
        f"{metrics['postselected']['ci95']['r3_over_max1_r2']['ci95_high']:.2f}] "
        f"(Pdup={metrics['postselected']['p_dup']:.4f}) | "
        f"est_cost=${cost_usd:.4f} (ms/shot={ms_shot})",
        flush=True,
    )
    return record


def _load_or_init_payload() -> dict[str, Any]:
    if JSON_OUT.exists():
        with JSON_OUT.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if "diagnostic_qpu_runs" not in data:
            data["diagnostic_qpu_runs"] = []
        return data
    return {
        "experiment": "v2_exp1e_azure_qpu_as_ifpp",
        "circuit_spec": {
            "name": "AS-IFPP 7-Qubit Dual-Rail GHZ Witness",
            "m": 7,
            "active_r": 6,
            "k": 3,
            "duplicate_pair": [0, 6],
            "triadic_target": [3, 4, 5],
            "psd_ndpp_universal_ceiling": 9.0,
            "non_gaussian_interaction_cz": 2,
            "unitary_compiled_cz": 14,
            "state_compiled_cz": 7,
            "state_fidelity_7cz_vs_14cz": 1.0,
            "routed_swaps_t_graph": 0,
        },
        "azure_environment": {
            "location": DEFAULT_LOCATION,
            "provider": "rigetti",
            "plan_sku": "rigetti-pay-as-you-go",
            "pricing_terms": "$0.02 per 10 milliseconds (rounded up) of QPU execution time; $0.00/mo base fee",
            "physical_qpu_target": QPU_TARGET,
            "simulator_target": QVM_TARGET,
            "compilation_notes": (
                "Free QVM validation identified an LLVM bitcode signature mismatch in azure-quantum/qdk QIR text output "
                "against Rigetti qcs-sdk-qir; native rigetti.quil.v1 with skipQuilc=False succeeded cleanly. "
                "Sending clean high-level Quil (X/H/RY/CNOT/CZ) of the exact state-compiled 7-CZ AS-IFPP witness "
                "(|<ref|7cz>| = 1.000000000000000, commuting initial CNOT cancellations across CZ(a1,b1) and CZ(b1,c1)) "
                "improved real Cepheus-1-108Q |x|=3 survival from 32.8% (120-line pre-decomposed PhXZ/14-CZ Quil) to ~70%."
            ),
        },
        "local_equivalence_verification": [],
        "qvm_simulator_runs": [],
        "diagnostic_qpu_runs": [],
        "physical_qpu_runs": [],
        "workspace_billing_ledger": {},
        "workspace_cleanup_verified": False,
    }


def _recompute_totals_and_save(payload: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    clean_payload = _sanitize_json(payload)
    with JSON_OUT.open("w", encoding="utf-8") as f:
        json.dump(clean_payload, f, indent=2)

    fieldnames = [
        "run_group",
        "label",
        "variant",
        "target",
        "is_physical_qpu",
        "job_id",
        "theta",
        "shots",
        "valid_shots",
        "survival_rate",
        "survival_ci95_low",
        "survival_ci95_high",
        "regime",
        "ideal_r3_over_max1_r2",
        "p_tri",
        "p_dup",
        "p_dup_ci95_low",
        "p_dup_ci95_high",
        "r3",
        "r3_ci95_low",
        "r3_ci95_high",
        "r2",
        "r2_ci95_low",
        "r2_ci95_high",
        "r3_over_max1_r2",
        "r3_over_max1_r2_ci95_low",
        "r3_over_max1_r2_ci95_high",
        "breaks_psd_ndpp_9x",
        "breaks_psd_ndpp_9x_ci95_low",
        "compiled_cz",
        "qpu_centiseconds_billed",
        "estimated_cost_usd",
        "implied_ms_per_shot",
        "creation_time_utc",
        "end_execution_time_utc",
    ]

    csv_rows: list[dict[str, Any]] = []
    for grp_name, key in (
        ("qvm_simulator", "qvm_simulator_runs"),
        ("diagnostic_qpu", "diagnostic_qpu_runs"),
        ("physical_qpu", "physical_qpu_runs"),
    ):
        for r in clean_payload.get(key, []):
            m = r["metrics"]
            aj = r["azure_job"]
            ce = aj["cost_estimate_raw"]
            gc = r.get("gate_counts") or {}
            cz_cnt = gc.get("compiled_cz", gc.get("cz", ""))
            for regime in ("raw", "postselected"):
                rm = m[regime]
                ci = rm["ci95"]
                csv_rows.append(
                    {
                        "run_group": grp_name,
                        "label": r["label"],
                        "variant": r.get("variant", "unitary_14cz"),
                        "target": r["target"],
                        "is_physical_qpu": r["is_physical_qpu"],
                        "job_id": aj["job_id"],
                        "theta": r["theta"],
                        "shots": r["shots"],
                        "valid_shots": m["valid_shots"],
                        "survival_rate": m["survival_rate"],
                        "survival_ci95_low": m["survival_rate_ci95"]["ci95_low"],
                        "survival_ci95_high": m["survival_rate_ci95"]["ci95_high"],
                        "regime": regime,
                        "ideal_r3_over_max1_r2": r["ideal"]["r3_over_max1_r2"],
                        "p_tri": rm["p_tri"],
                        "p_dup": rm["p_dup"],
                        "p_dup_ci95_low": ci["p_dup"]["ci95_low"],
                        "p_dup_ci95_high": ci["p_dup"]["ci95_high"],
                        "r3": rm["r3"],
                        "r3_ci95_low": ci["r3"]["ci95_low"],
                        "r3_ci95_high": ci["r3"]["ci95_high"],
                        "r2": rm["r2"],
                        "r2_ci95_low": ci["r2"]["ci95_low"],
                        "r2_ci95_high": ci["r2"]["ci95_high"],
                        "r3_over_max1_r2": rm["r3_over_max1_r2"],
                        "r3_over_max1_r2_ci95_low": ci["r3_over_max1_r2"]["ci95_low"],
                        "r3_over_max1_r2_ci95_high": ci["r3_over_max1_r2"]["ci95_high"],
                        "breaks_psd_ndpp_9x": rm["breaks_psd_ndpp_9x"],
                        "breaks_psd_ndpp_9x_ci95_low": rm["breaks_psd_ndpp_9x_ci95_low"],
                        "compiled_cz": cz_cnt,
                        "qpu_centiseconds_billed": ce["qpu_time_centiseconds_billed"],
                        "estimated_cost_usd": ce["estimated_cost_usd_at_0_02_per_10ms"],
                        "implied_ms_per_shot": ce["implied_qpu_ms_per_shot"],
                        "creation_time_utc": aj["creation_time_utc"],
                        "end_execution_time_utc": aj["end_execution_time_utc"],
                    }
                )

    with CSV_OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in csv_rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("verify-local", "qvm", "qpu-run", "sync-ledger", "mark-cleaned"),
        required=True,
    )
    parser.add_argument("--resource-group", default=DEFAULT_RESOURCE_GROUP)
    parser.add_argument("--workspace", default=DEFAULT_WORKSPACE)
    parser.add_argument("--location", default=DEFAULT_LOCATION)
    parser.add_argument("--theta", type=float, default=0.15)
    parser.add_argument("--shots", type=int, default=3072)
    parser.add_argument(
        "--variant",
        choices=("state_compiled_7cz", "state_compiled_7cz_t1t2", "unitary_14cz"),
        default="state_compiled_7cz",
    )
    parser.add_argument("--label", default="")
    parser.add_argument("--rewiring", default="PARTIAL")
    parser.add_argument("--max-total-budget-usd", type=float, default=4.60)
    args = parser.parse_args()

    payload = _load_or_init_payload()

    if args.mode == "verify-local":
        eq_rows = verify_local_equivalence((0.15, 0.20))
        payload["local_equivalence_verification"] = eq_rows
        _recompute_totals_and_save(payload)
        for row in eq_rows:
            print(
                f"[LocalVerify] {row['variant']} theta={row['theta']:.2f}: "
                f"overlap={row['state_fidelity_vs_ifpp_py']:.15f}, "
                f"qiskit_diff={row['max_prob_diff_qiskit_vs_cirq']:.2e}, "
                f"quil_diff={row['max_prob_diff_quil_vs_cirq']:.2e}, "
                f"cz={row['gate_counts']['compiled_cz']}, ideal={row['ideal_r3_over_max1_r2']:.2f}x",
                flush=True,
            )
        return

    if args.mode == "mark-cleaned":
        payload["workspace_cleanup_verified"] = True
        payload["workspace_cleanup_utc"] = datetime.now(timezone.utc).isoformat()
        _recompute_totals_and_save(payload)
        print("Marked Azure workspace cleanup verified in JSON/CSV.", flush=True)
        return

    ws = _connect_workspace(args.resource_group, args.workspace, args.location)

    if args.mode == "sync-ledger":
        ledger = fetch_workspace_billing_ledger(ws)
        payload["workspace_billing_ledger"] = ledger
        _recompute_totals_and_save(payload)
        print(
            f"[Ledger] jobs={ledger['total_jobs_in_workspace']}, "
            f"total_cs={ledger['total_centiseconds_billed']:.0f}, "
            f"total_usd=${ledger['total_estimated_cost_usd']:.4f} "
            f"({ledger['total_estimated_cost_local']:.2f} {ledger['currency_code']})",
            flush=True,
        )
        return

    if args.mode == "qvm":
        eq_rows = verify_local_equivalence((0.15, 0.20))
        payload["local_equivalence_verification"] = eq_rows
        qvm_runs: list[dict[str, Any]] = []
        for th in (0.15, 0.20):
            rec = submit_rigetti_quil_job(
                workspace=ws,
                target_name=QVM_TARGET,
                theta=th,
                shots=int(args.shots),
                job_label=f"as-ifpp-7q-qvm-{args.variant}-th{int(round(th * 100)):02d}",
                variant=args.variant,
                rewiring_pragma=args.rewiring,
            )
            qvm_runs.append(rec)
        payload["qvm_simulator_runs"] = qvm_runs
        payload["workspace_billing_ledger"] = fetch_workspace_billing_ledger(ws)
        _recompute_totals_and_save(payload)
        return

    if args.mode == "qpu-run":
        ledger_before = fetch_workspace_billing_ledger(ws)
        spent_so_far = float(ledger_before["total_estimated_cost_usd"])
        budget_limit = min(HARD_BUDGET_USD, float(args.max_total_budget_usd))
        print(
            f"[BudgetCheck] workspace_spent_so_far=${spent_so_far:.4f}, limit=${budget_limit:.4f}",
            flush=True,
        )
        if spent_so_far >= budget_limit:
            raise RuntimeError(
                f"Budget cap reached: spent_so_far=${spent_so_far:.4f} >= limit=${budget_limit:.4f}"
            )
        qpu_target = ws.get_targets(QPU_TARGET)
        avail = str(qpu_target.current_availability)
        if "AVAILABLE" not in avail.upper():
            raise RuntimeError(f"Physical QPU {QPU_TARGET} is not available: {avail}")

        existing_diag = payload.get("physical_qpu_runs", [])
        if existing_diag and all(r.get("shots", 0) <= 256 for r in existing_diag):
            payload.setdefault("diagnostic_qpu_runs", []).extend(existing_diag)
            payload["physical_qpu_runs"] = []

        label = args.label or (
            f"as-ifpp-7q-cepheus-{args.variant}-th{int(round(args.theta * 100)):02d}-s{int(args.shots)}"
        )
        rec = submit_rigetti_quil_job(
            workspace=ws,
            target_name=QPU_TARGET,
            theta=float(args.theta),
            shots=int(args.shots),
            job_label=label,
            variant=args.variant,
            rewiring_pragma=args.rewiring,
        )
        payload.setdefault("physical_qpu_runs", []).append(rec)
        payload["workspace_billing_ledger"] = fetch_workspace_billing_ledger(ws)
        _recompute_totals_and_save(payload)


if __name__ == "__main__":
    main()

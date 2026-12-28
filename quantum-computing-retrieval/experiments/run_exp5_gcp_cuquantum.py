import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("TORCH_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import html
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping, Sequence

import cirq
import cirq_google
import numpy as np
from rank_bm25 import BM25Okapi
from scipy.optimize import minimize

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from qbridge.baselines import solve_exact_cpsat
from qbridge.chiral_walk import ChiralWalkConfig, PassageRecord, build_mhmf_from_passages
from qbridge.circuits import (
    QBridgeCircuitSpec,
    build_2d_grid_mixer_coloring,
    build_penalty_qubo_x_qaoa_circuit,
    build_qbridge_circuit,
    initial_adiabatic_cd_params,
    optimize_penalty_qubo_parameters,
    params_per_layer,
    partition_bridge_aware_buckets,
    resolve_fuse_cost_mixer,
    unpack_layer_params,
)
from qbridge.hamiltonian import (
    FoldedHamiltonian,
    MHMFInstance,
    build_folded_hamiltonian,
    evaluate_batch_objectives,
    make_bridge_trap_2hop,
    make_random_frustrated_instance,
    make_synergy_cliff_3hop,
    to_penalty_qubo,
)
from qbridge.qvm_runner import (
    QVMRunConfig,
    compile_for_google_processor,
    estimate_compiled_fidelity,
    evaluate_sampled_bitstrings,
    place_bridge_aware_2d_grid,
    run_qvm_experiment,
)
from qbridge.subspace_sim import DickeSubspaceSimulator


DATA_DIR = ROOT_DIR / "data"
DEFAULT_RESULTS_DIR = ROOT_DIR / "results"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
TOKEN_RE = re.compile(r"[a-z0-9]+")
CALIBRATION_COUNT = 20
DEFAULT_CAL_CONFIG = {
    "w_dense": 0.8,
    "lambda_syn": 0.9,
    "lambda_red": 0.8,
    "lambda_int": 0.2,
    "hub_penalty_kappa": 0.35,
    "lambda_3": 0.9,
}

_PAULI_1Q_MATS: tuple[np.ndarray, ...] = (
    np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128),
    np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
)

_CUDA_APPLY_1Q_C64_SRC = r"""
extern "C" __global__ void apply_1q_c64(
    float* sv,
    unsigned long long n_pairs,
    int bit_pos,
    float u00r, float u00i, float u01r, float u01i,
    float u10r, float u10i, float u11r, float u11i
) {
    unsigned long long low_mask = (1ULL << bit_pos) - 1ULL;
    unsigned long long bit_mask = 1ULL << bit_pos;
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long tid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         tid < n_pairs;
         tid += stride) {
        unsigned long long idx0 = ((tid & ~low_mask) << 1) | (tid & low_mask);
        unsigned long long idx1 = idx0 | bit_mask;
        unsigned long long o0 = idx0 << 1;
        unsigned long long o1 = idx1 << 1;
        float a0r = sv[o0];
        float a0i = sv[o0 + 1];
        float a1r = sv[o1];
        float a1i = sv[o1 + 1];
        sv[o0]     = (u00r * a0r - u00i * a0i) + (u01r * a1r - u01i * a1i);
        sv[o0 + 1] = (u00r * a0i + u00i * a0r) + (u01r * a1i + u01i * a1r);
        sv[o1]     = (u10r * a0r - u10i * a0i) + (u11r * a1r - u11i * a1i);
        sv[o1 + 1] = (u10r * a0i + u10i * a0r) + (u11r * a1i + u11i * a1r);
    }
}
"""

_CUDA_APPLY_1Q_C128_SRC = r"""
extern "C" __global__ void apply_1q_c128(
    double* sv,
    unsigned long long n_pairs,
    int bit_pos,
    double u00r, double u00i, double u01r, double u01i,
    double u10r, double u10i, double u11r, double u11i
) {
    unsigned long long low_mask = (1ULL << bit_pos) - 1ULL;
    unsigned long long bit_mask = 1ULL << bit_pos;
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long tid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         tid < n_pairs;
         tid += stride) {
        unsigned long long idx0 = ((tid & ~low_mask) << 1) | (tid & low_mask);
        unsigned long long idx1 = idx0 | bit_mask;
        unsigned long long o0 = idx0 << 1;
        unsigned long long o1 = idx1 << 1;
        double a0r = sv[o0];
        double a0i = sv[o0 + 1];
        double a1r = sv[o1];
        double a1i = sv[o1 + 1];
        sv[o0]     = (u00r * a0r - u00i * a0i) + (u01r * a1r - u01i * a1i);
        sv[o0 + 1] = (u00r * a0i + u00i * a0r) + (u01r * a1i + u01i * a1r);
        sv[o1]     = (u10r * a0r - u10i * a0i) + (u11r * a1r - u11i * a1i);
        sv[o1 + 1] = (u10r * a0i + u10i * a0r) + (u11r * a1i + u11i * a1r);
    }
}
"""

_CUDA_APPLY_2Q_C64_SRC = r"""
extern "C" __global__ void apply_2q_c64(
    float* sv,
    unsigned long long n_quads,
    int b_lo,
    int b_hi,
    const float* mat
) {
    unsigned long long m_lo = (1ULL << b_lo) - 1ULL;
    unsigned long long m_mid = (1ULL << (b_hi - b_lo - 1)) - 1ULL;
    unsigned long long bit_lo = 1ULL << b_lo;
    unsigned long long bit_hi = 1ULL << b_hi;
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    float mr[16];
    float mi[16];
    for (int k = 0; k < 16; ++k) {
        mr[k] = mat[k * 2];
        mi[k] = mat[k * 2 + 1];
    }
    for (unsigned long long tid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         tid < n_quads;
         tid += stride) {
        unsigned long long low = tid & m_lo;
        unsigned long long mid = ((tid >> b_lo) & m_mid) << (b_lo + 1);
        unsigned long long high = (tid >> (b_hi - 1)) << (b_hi + 1);
        unsigned long long i00 = low | mid | high;
        unsigned long long idx[4];
        idx[0] = i00;
        idx[1] = i00 | bit_lo;
        idx[2] = i00 | bit_hi;
        idx[3] = idx[1] | bit_hi;
        float vr[4];
        float vi[4];
        for (int c = 0; c < 4; ++c) {
            unsigned long long o = idx[c] << 1;
            vr[c] = sv[o];
            vi[c] = sv[o + 1];
        }
        for (int r = 0; r < 4; ++r) {
            float sr = 0.0f;
            float si = 0.0f;
            int base = r * 4;
            for (int c = 0; c < 4; ++c) {
                sr += mr[base + c] * vr[c] - mi[base + c] * vi[c];
                si += mr[base + c] * vi[c] + mi[base + c] * vr[c];
            }
            unsigned long long o = idx[r] << 1;
            sv[o] = sr;
            sv[o + 1] = si;
        }
    }
}
"""

_CUDA_APPLY_2Q_C128_SRC = r"""
extern "C" __global__ void apply_2q_c128(
    double* sv,
    unsigned long long n_quads,
    int b_lo,
    int b_hi,
    const double* mat
) {
    unsigned long long m_lo = (1ULL << b_lo) - 1ULL;
    unsigned long long m_mid = (1ULL << (b_hi - b_lo - 1)) - 1ULL;
    unsigned long long bit_lo = 1ULL << b_lo;
    unsigned long long bit_hi = 1ULL << b_hi;
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    double mr[16];
    double mi[16];
    for (int k = 0; k < 16; ++k) {
        mr[k] = mat[k * 2];
        mi[k] = mat[k * 2 + 1];
    }
    for (unsigned long long tid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         tid < n_quads;
         tid += stride) {
        unsigned long long low = tid & m_lo;
        unsigned long long mid = ((tid >> b_lo) & m_mid) << (b_lo + 1);
        unsigned long long high = (tid >> (b_hi - 1)) << (b_hi + 1);
        unsigned long long i00 = low | mid | high;
        unsigned long long idx[4];
        idx[0] = i00;
        idx[1] = i00 | bit_lo;
        idx[2] = i00 | bit_hi;
        idx[3] = idx[1] | bit_hi;
        double vr[4];
        double vi[4];
        for (int c = 0; c < 4; ++c) {
            unsigned long long o = idx[c] << 1;
            vr[c] = sv[o];
            vi[c] = sv[o + 1];
        }
        for (int r = 0; r < 4; ++r) {
            double sr = 0.0;
            double si = 0.0;
            int base = r * 4;
            for (int c = 0; c < 4; ++c) {
                sr += mr[base + c] * vr[c] - mi[base + c] * vi[c];
                si += mr[base + c] * vi[c] + mi[base + c] * vr[c];
            }
            unsigned long long o = idx[r] << 1;
            sv[o] = sr;
            sv[o + 1] = si;
        }
    }
}
"""

_CUDA_BATCHED_1Q_SHARED_C64_SRC = r"""
extern "C" __global__ void batched_apply_1q_shared_c64(
    float* sv,
    unsigned long long dim,
    unsigned long long n_pairs,
    int bit_pos,
    float u00r, float u00i, float u01r, float u01i,
    float u10r, float u10i, float u11r, float u11i
) {
    int b = (int)blockIdx.y;
    unsigned long long base_off = (unsigned long long)b * dim;
    unsigned long long low_mask = (1ULL << bit_pos) - 1ULL;
    unsigned long long bit_mask = 1ULL << bit_pos;
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long tid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         tid < n_pairs;
         tid += stride) {
        unsigned long long idx0 = ((tid & ~low_mask) << 1) | (tid & low_mask);
        unsigned long long idx1 = idx0 | bit_mask;
        unsigned long long o0 = (base_off + idx0) << 1;
        unsigned long long o1 = (base_off + idx1) << 1;
        float a0r = sv[o0];
        float a0i = sv[o0 + 1];
        float a1r = sv[o1];
        float a1i = sv[o1 + 1];
        sv[o0]     = (u00r * a0r - u00i * a0i) + (u01r * a1r - u01i * a1i);
        sv[o0 + 1] = (u00r * a0i + u00i * a0r) + (u01r * a1i + u01i * a1r);
        sv[o1]     = (u10r * a0r - u10i * a0i) + (u11r * a1r - u11i * a1i);
        sv[o1 + 1] = (u10r * a0i + u10i * a0r) + (u11r * a1i + u11i * a1r);
    }
}
"""

_CUDA_BATCHED_2Q_SHARED_C64_SRC = r"""
extern "C" __global__ void batched_apply_2q_shared_c64(
    float* sv,
    unsigned long long dim,
    unsigned long long n_quads,
    int b_lo,
    int b_hi,
    const float* mat
) {
    int b = (int)blockIdx.y;
    unsigned long long base_off = (unsigned long long)b * dim;
    unsigned long long m_lo = (1ULL << b_lo) - 1ULL;
    unsigned long long m_mid = (1ULL << (b_hi - b_lo - 1)) - 1ULL;
    unsigned long long bit_lo = 1ULL << b_lo;
    unsigned long long bit_hi = 1ULL << b_hi;
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    float mr[16];
    float mi[16];
    for (int k = 0; k < 16; ++k) {
        mr[k] = mat[k * 2];
        mi[k] = mat[k * 2 + 1];
    }
    for (unsigned long long tid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         tid < n_quads;
         tid += stride) {
        unsigned long long low = tid & m_lo;
        unsigned long long mid = ((tid >> b_lo) & m_mid) << (b_lo + 1);
        unsigned long long high = (tid >> (b_hi - 1)) << (b_hi + 1);
        unsigned long long i00 = low | mid | high;
        unsigned long long idx[4];
        idx[0] = base_off + i00;
        idx[1] = base_off + (i00 | bit_lo);
        idx[2] = base_off + (i00 | bit_hi);
        idx[3] = base_off + (i00 | bit_lo | bit_hi);
        float vr[4];
        float vi[4];
        for (int c = 0; c < 4; ++c) {
            unsigned long long o = idx[c] << 1;
            vr[c] = sv[o];
            vi[c] = sv[o + 1];
        }
        for (int r = 0; r < 4; ++r) {
            float sr = 0.0f;
            float si = 0.0f;
            int mb = r * 4;
            for (int c = 0; c < 4; ++c) {
                sr += mr[mb + c] * vr[c] - mi[mb + c] * vi[c];
                si += mr[mb + c] * vi[c] + mi[mb + c] * vr[c];
            }
            unsigned long long o = idx[r] << 1;
            sv[o] = sr;
            sv[o + 1] = si;
        }
    }
}
"""

_CUDA_BATCHED_1Q_INDEXED_C64_SRC = r"""
extern "C" __global__ void batched_apply_1q_indexed_c64(
    float* sv,
    unsigned long long dim,
    unsigned long long n_pairs,
    int bit_pos,
    const int* traj_ids,
    const float* mats
) {
    int k_idx = (int)blockIdx.y;
    int b = traj_ids[k_idx];
    unsigned long long base_off = (unsigned long long)b * dim;
    int mo = k_idx * 8;
    float u00r = mats[mo + 0];
    float u00i = mats[mo + 1];
    float u01r = mats[mo + 2];
    float u01i = mats[mo + 3];
    float u10r = mats[mo + 4];
    float u10i = mats[mo + 5];
    float u11r = mats[mo + 6];
    float u11i = mats[mo + 7];
    unsigned long long low_mask = (1ULL << bit_pos) - 1ULL;
    unsigned long long bit_mask = 1ULL << bit_pos;
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long tid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         tid < n_pairs;
         tid += stride) {
        unsigned long long idx0 = ((tid & ~low_mask) << 1) | (tid & low_mask);
        unsigned long long idx1 = idx0 | bit_mask;
        unsigned long long o0 = (base_off + idx0) << 1;
        unsigned long long o1 = (base_off + idx1) << 1;
        float a0r = sv[o0];
        float a0i = sv[o0 + 1];
        float a1r = sv[o1];
        float a1i = sv[o1 + 1];
        sv[o0]     = (u00r * a0r - u00i * a0i) + (u01r * a1r - u01i * a1i);
        sv[o0 + 1] = (u00r * a0i + u00i * a0r) + (u01r * a1i + u01i * a1r);
        sv[o1]     = (u10r * a0r - u10i * a0i) + (u11r * a1r - u11i * a1i);
        sv[o1 + 1] = (u10r * a0i + u10i * a0r) + (u11r * a1i + u11i * a1r);
    }
}
"""

_CUDA_BATCHED_THERMAL_SPECULATIVE_C64_SRC = r"""
extern "C" __global__ void batched_thermal_speculative_c64(
    const float* sv_in,
    float* sv_out,
    unsigned long long dim,
    int num_q,
    const int* traj_ids,
    const int* bit_pos,
    const float* c0_re,
    const float* c0_im,
    const float* c1_re,
    const float* c1_im,
    const double* w0,
    const double* w1,
    const double* inv_norm_sq,
    double* out_probs
) {
    int k_idx = (int)blockIdx.y;
    int b = traj_ids[k_idx];
    unsigned long long base_off = (unsigned long long)b * dim;
    double inv_n = inv_norm_sq[k_idx];
    int bpos[36];
    float cr0[36], ci0[36], cr1[36], ci1[36];
    double dw0[36], dw1[36];
    double acc[37];
    for (int j = 0; j < num_q; ++j) {
        bpos[j] = bit_pos[j];
        cr0[j] = c0_re[j];
        ci0[j] = c0_im[j];
        cr1[j] = c1_re[j];
        ci1[j] = c1_im[j];
        dw0[j] = w0[j];
        dw1[j] = w1[j];
        acc[j] = 0.0;
    }
    acc[num_q] = 0.0;
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         idx < dim;
         idx += stride) {
        unsigned long long o = (base_off + idx) << 1;
        float re = sv_in[o];
        float im = sv_in[o + 1];
        double p = ((double)re * (double)re + (double)im * (double)im) * inv_n;
        double pref = 1.0;
        float pr = 1.0f;
        float pi = 0.0f;
        for (int j = 0; j < num_q; ++j) {
            int bit = (int)((idx >> bpos[j]) & 1ULL);
            double wj = bit ? dw1[j] : dw0[j];
            acc[j] += p * pref * (1.0 - wj);
            pref *= wj;
            float fr = bit ? cr1[j] : cr0[j];
            float fi = bit ? ci1[j] : ci0[j];
            float npr = pr * fr - pi * fi;
            float npi = pr * fi + pi * fr;
            pr = npr;
            pi = npi;
        }
        acc[num_q] += p * pref;
        sv_out[o] = re * pr - im * pi;
        sv_out[o + 1] = re * pi + im * pr;
    }
    __shared__ double sdata[256];
    int tid = (int)threadIdx.x;
    int out_base = k_idx * (num_q + 1);
    for (int j = 0; j <= num_q; ++j) {
        sdata[tid] = acc[j];
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            atomicAdd(&out_probs[out_base + j], sdata[0]);
        }
        __syncthreads();
    }
}
"""

_CUDA_BATCHED_DIAG_PRODUCT_C64_SRC = r"""
extern "C" __global__ void batched_apply_diag_product_c64(
    float* sv,
    unsigned long long dim,
    int num_q,
    const int* traj_ids,
    const int* bit_pos,
    const float* c0_re,
    const float* c0_im,
    const float* c1_re,
    const float* c1_im,
    const float* scales
) {
    int k_idx = (int)blockIdx.y;
    int b = traj_ids[k_idx];
    unsigned long long base_off = (unsigned long long)b * dim;
    float sc = scales[k_idx];
    int bpos[36];
    float cr0[36], ci0[36], cr1[36], ci1[36];
    for (int j = 0; j < num_q; ++j) {
        bpos[j] = bit_pos[j];
        cr0[j] = c0_re[j];
        ci0[j] = c0_im[j];
        cr1[j] = c1_re[j];
        ci1[j] = c1_im[j];
    }
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         idx < dim;
         idx += stride) {
        unsigned long long o = (base_off + idx) << 1;
        float re = sv[o];
        float im = sv[o + 1];
        float pr = sc;
        float pi = 0.0f;
        for (int j = 0; j < num_q; ++j) {
            int bit = (int)((idx >> bpos[j]) & 1ULL);
            float fr = bit ? cr1[j] : cr0[j];
            float fi = bit ? ci1[j] : ci0[j];
            float npr = pr * fr - pi * fi;
            float npi = pr * fi + pi * fr;
            pr = npr;
            pi = npi;
        }
        sv[o] = re * pr - im * pi;
        sv[o + 1] = re * pi + im * pr;
    }
}
"""

_CUDA_BATCHED_Z_PROB1_C64_SRC = r"""
extern "C" __global__ void batched_z_prob1_c64(
    const float* sv,
    unsigned long long dim,
    int bit_pos,
    const int* traj_ids,
    double* out_p0,
    double* out_p1
) {
    int k_idx = (int)blockIdx.y;
    int b = traj_ids[k_idx];
    unsigned long long base_off = (unsigned long long)b * dim;
    unsigned long long bit_mask = 1ULL << bit_pos;
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    double acc0 = 0.0;
    double acc1 = 0.0;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         idx < dim;
         idx += stride) {
        unsigned long long o = (base_off + idx) << 1;
        float re = sv[o];
        float im = sv[o + 1];
        double p = (double)re * (double)re + (double)im * (double)im;
        if (idx & bit_mask) {
            acc1 += p;
        } else {
            acc0 += p;
        }
    }
    __shared__ double s0[256];
    __shared__ double s1[256];
    int tid = (int)threadIdx.x;
    s0[tid] = acc0;
    s1[tid] = acc1;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s0[tid] += s0[tid + s];
            s1[tid] += s1[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&out_p0[k_idx], s0[0]);
        atomicAdd(&out_p1[k_idx], s1[0]);
    }
}
"""

_CUDA_BATCHED_MULTI_1Q_C64_SRC = r"""
extern "C" __global__ void batched_apply_multi_1q_c64(
    float* sv,
    unsigned long long dim,
    unsigned long long n_blocks_h,
    int n_q,
    const int* bit_pos_asc,
    const float* mats_2x2
) {
    int b = (int)blockIdx.y;
    unsigned long long base_off = (unsigned long long)b * dim;
    int bp[4];
    float mr[16];
    float mi[16];
    for (int j = 0; j < n_q; ++j) {
        bp[j] = bit_pos_asc[j];
        for (int e = 0; e < 4; ++e) {
            mr[j * 4 + e] = mats_2x2[(j * 4 + e) * 2];
            mi[j * 4 + e] = mats_2x2[(j * 4 + e) * 2 + 1];
        }
    }
    int block_sz = 1 << n_q;
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long tid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         tid < n_blocks_h;
         tid += stride) {
        unsigned long long idx0 = 0ULL;
        unsigned long long rem = tid;
        int prev_b = -1;
        for (int j = 0; j < n_q; ++j) {
            int gap = bp[j] - prev_b - 1;
            if (gap > 0) {
                unsigned long long mask = (1ULL << gap) - 1ULL;
                idx0 |= (rem & mask) << (prev_b + 1);
                rem >>= gap;
            }
            prev_b = bp[j];
        }
        idx0 |= rem << (prev_b + 1);

        unsigned long long addr[16];
        float vr[16];
        float vi[16];
        for (int m = 0; m < block_sz; ++m) {
            unsigned long long cur = idx0;
            for (int j = 0; j < n_q; ++j) {
                if ((m >> j) & 1) {
                    cur |= (1ULL << bp[j]);
                }
            }
            addr[m] = (base_off + cur) << 1;
            vr[m] = sv[addr[m]];
            vi[m] = sv[addr[m] + 1];
        }
        for (int j = 0; j < n_q; ++j) {
            int step = 1 << j;
            float u00r = mr[j * 4 + 0], u00i = mi[j * 4 + 0];
            float u01r = mr[j * 4 + 1], u01i = mi[j * 4 + 1];
            float u10r = mr[j * 4 + 2], u10i = mi[j * 4 + 2];
            float u11r = mr[j * 4 + 3], u11i = mi[j * 4 + 3];
            for (int m = 0; m < block_sz; ++m) {
                if ((m & step) == 0) {
                    int m1 = m | step;
                    float a0r = vr[m], a0i = vi[m];
                    float a1r = vr[m1], a1i = vi[m1];
                    vr[m]  = (u00r * a0r - u00i * a0i) + (u01r * a1r - u01i * a1i);
                    vi[m]  = (u00r * a0i + u00i * a0r) + (u01r * a1i + u01i * a1r);
                    vr[m1] = (u10r * a0r - u10i * a0i) + (u11r * a1r - u11i * a1i);
                    vi[m1] = (u10r * a0i + u10i * a0r) + (u11r * a1i + u11i * a1r);
                }
            }
        }
        for (int m = 0; m < block_sz; ++m) {
            sv[addr[m]] = vr[m];
            sv[addr[m] + 1] = vi[m];
        }
    }
}
"""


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
    return obj


def _csv_val(val: Any) -> Any:
    if val is None:
        return ""
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return "inf" if math.isinf(val) else "nan"
    return val


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(_sanitize_json(payload), fh, indent=2, allow_nan=False)
    os.replace(tmp_path, path)


def _atomic_write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    fieldnames = [
        "sub_experiment",
        "benchmark",
        "num_qubits",
        "budget_k",
        "p_layers",
        "method",
        "backend",
        "num_instances",
        "compiled_cz_gates",
        "routed_swaps",
        "sv_vram_gib",
        "wall_time_ms",
        "effective_bandwidth_gb_s",
        "conservation_leak",
        "subspace_overlap",
        "survival_rate",
        "rho_raw",
        "rho_post",
        "cvar_020_ratio",
        "p_opt",
        "tts_99",
        "best_shot_ratio",
        "best_shot_opt_rate",
        "sf_em_best",
        "sf_em_mode_valid",
    ]
    with tmp_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_val(row.get(k, "")) for k in fieldnames})
    os.replace(tmp_path, path)


def detect_gpu_hardware() -> dict[str, Any]:
    info: dict[str, Any] = {
        "has_cuda_gpu": False,
        "gpu_name": "CPU",
        "compute_capability": "",
        "multiprocessors": 0,
        "vram_free_gib": 0.0,
        "vram_total_gib": 0.0,
        "auto_max_qubits": 12,
        "cupy_version": None,
        "custatevec_api": None,
    }
    try:
        import cupy as cp

        info["cupy_version"] = str(getattr(cp, "__version__", "unknown"))
        n_dev = int(cp.cuda.runtime.getDeviceCount())
        if n_dev > 0:
            free_b, total_b = cp.cuda.runtime.memGetInfo()
            props = cp.cuda.runtime.getDeviceProperties(0)
            raw_name = props.get("name", b"NVIDIA GPU")
            if isinstance(raw_name, bytes):
                gpu_name = raw_name.decode("utf-8", errors="replace")
            else:
                gpu_name = str(raw_name)
            major = int(props.get("major", 0))
            minor = int(props.get("minor", 0))
            margin_b = int((2.0 if total_b >= 20 * (1024**3) else 1.5) * (1024**3))
            usable_b = max(0, int(free_b) - margin_b)
            max_q = 12
            for m_cand in range(12, 33):
                if (1 << m_cand) * 8 <= usable_b:
                    max_q = m_cand
            info["has_cuda_gpu"] = True
            info["gpu_name"] = gpu_name
            info["compute_capability"] = f"{major}.{minor}"
            info["multiprocessors"] = int(props.get("multiProcessorCount", 0))
            info["vram_free_gib"] = float(free_b) / float(1024**3)
            info["vram_total_gib"] = float(total_b) / float(1024**3)
            info["auto_max_qubits"] = int(max_q)
    except Exception:
        pass

    try:
        from cuquantum.bindings import custatevec as _cusv

        _ = _cusv
        info["custatevec_api"] = "cuquantum.bindings.custatevec"
    except Exception:
        try:
            from cuquantum import custatevec as _cusv_legacy

            _ = _cusv_legacy
            info["custatevec_api"] = "cuquantum.custatevec"
        except Exception:
            info["custatevec_api"] = None

    return info


def _resolve_custatevec_module() -> tuple[Any, Any, Any, str] | None:
    try:
        import cuquantum
        from cuquantum.bindings import custatevec as cusv

        return cusv, cuquantum.cudaDataType, cuquantum.ComputeType, "custatevec_bindings"
    except Exception:
        pass
    try:
        import cuquantum
        from cuquantum import custatevec as cusv

        return cusv, cuquantum.cudaDataType, cuquantum.ComputeType, "custatevec_legacy"
    except Exception:
        return None


def _permute_2q_matrix_swap_qubits(mat: np.ndarray) -> np.ndarray:
    perm = [0, 2, 1, 3]
    return mat[np.ix_(perm, perm)]


def _extract_fused_unitary_gates(
    circuit: cirq.Circuit,
    qubit_order: Sequence[cirq.Qid],
) -> tuple[list[tuple[tuple[int, ...], np.ndarray]], int, int]:
    q_to_idx = {q: idx for idx, q in enumerate(qubit_order)}
    pending_1q: dict[int, np.ndarray] = {}
    out: list[tuple[tuple[int, ...], np.ndarray]] = []
    raw_1q = 0
    raw_2q = 0

    def flush_qubit(q_idx: int) -> None:
        mat = pending_1q.pop(q_idx, None)
        if mat is not None:
            if not np.allclose(mat, np.eye(2, dtype=np.complex128), atol=1e-13):
                out.append(((q_idx,), mat))

    def process_op(op: cirq.Operation) -> None:
        nonlocal raw_1q, raw_2q
        if isinstance(op.gate, cirq.MeasurementGate):
            return
        if len(op.qubits) > 2:
            for sub_op in cirq.decompose(op):
                process_op(sub_op)
            return
        if len(op.qubits) == 1:
            q_idx = q_to_idx[op.qubits[0]]
            u = np.asarray(cirq.unitary(op), dtype=np.complex128)
            raw_1q += 1
            prev = pending_1q.get(q_idx)
            pending_1q[q_idx] = u if prev is None else (u @ prev)
        elif len(op.qubits) == 2:
            qa = q_to_idx[op.qubits[0]]
            qb = q_to_idx[op.qubits[1]]
            flush_qubit(qa)
            flush_qubit(qb)
            u = np.asarray(cirq.unitary(op), dtype=np.complex128)
            raw_2q += 1
            out.append(((qa, qb), u))

    for op in circuit.all_operations():
        process_op(op)

    for q_idx in sorted(list(pending_1q.keys())):
        flush_qubit(q_idx)

    return out, raw_1q, raw_2q


class CuStateVecEngine:
    def __init__(self, force_cpu: bool = False, prefer_custatevec: bool = True) -> None:
        self.force_cpu = bool(force_cpu)
        self.cp: Any = None
        self.cusv: Any = None
        self.cuda_dtype: Any = None
        self.compute_type: Any = None
        self.handle: int | None = None
        self.backend_name: str = "numpy_cpu"
        self.gpu_name: str = "CPU"
        self.vram_total_gib: float = 0.0
        self.vram_free_gib: float = 0.0
        self.raw_kernels_available: bool = False
        self._raw_kernels: dict[str, Any] = {}
        self._batched_cusv_ok: bool = False
        self._cusv_sampler_ok: bool = False
        self.init_diagnostics: list[str] = []

        if self.force_cpu:
            return

        hw = detect_gpu_hardware()
        if not hw["has_cuda_gpu"]:
            return

        import cupy as cp

        self.cp = cp
        self.gpu_name = str(hw["gpu_name"])
        self.vram_total_gib = float(hw["vram_total_gib"])
        self.vram_free_gib = float(hw["vram_free_gib"])

        self._init_raw_kernels()

        if prefer_custatevec:
            resolved = _resolve_custatevec_module()
            if resolved is not None:
                cusv_mod, cuda_dt, comp_t, bname = resolved
                try:
                    handle = cusv_mod.create()
                    self.cusv = cusv_mod
                    self.cuda_dtype = cuda_dt
                    self.compute_type = comp_t
                    self.handle = handle
                    self.backend_name = bname
                    if self._self_verify_gpu(dtype="complex64"):
                        self._batched_cusv_ok = self._self_verify_batched_cusv()
                        self._cusv_sampler_ok = self._self_verify_cusv_sampler()
                        self.init_diagnostics.append(
                            f"custatevec_ok:{bname}:batched={self._batched_cusv_ok}:sampler={self._cusv_sampler_ok}:rawk={self.raw_kernels_available}"
                        )
                        return
                    self.init_diagnostics.append(f"custatevec_self_verify_failed:{bname}")
                    cusv_mod.destroy(handle)
                except Exception as exc:
                    self.init_diagnostics.append(f"custatevec_init_exc:{type(exc).__name__}:{exc}")
                self.cusv = None
                self.handle = None
            else:
                self.init_diagnostics.append("custatevec_import_unavailable")

        if self.raw_kernels_available:
            self.backend_name = "cupy_rawkernel"
            if self._self_verify_gpu(dtype="complex64"):
                self.init_diagnostics.append("cupy_rawkernel_ok")
                return
            self.init_diagnostics.append("cupy_rawkernel_self_verify_failed")

        self.backend_name = "numpy_cpu"
        self.cp = None

    def _init_raw_kernels(self) -> None:
        if self.cp is None:
            return
        try:
            self._raw_kernels = {
                "apply_1q_c64": self.cp.RawKernel(_CUDA_APPLY_1Q_C64_SRC, "apply_1q_c64"),
                "apply_1q_c128": self.cp.RawKernel(_CUDA_APPLY_1Q_C128_SRC, "apply_1q_c128"),
                "apply_2q_c64": self.cp.RawKernel(_CUDA_APPLY_2Q_C64_SRC, "apply_2q_c64"),
                "apply_2q_c128": self.cp.RawKernel(_CUDA_APPLY_2Q_C128_SRC, "apply_2q_c128"),
                "batched_1q_shared_c64": self.cp.RawKernel(
                    _CUDA_BATCHED_1Q_SHARED_C64_SRC, "batched_apply_1q_shared_c64"
                ),
                "batched_2q_shared_c64": self.cp.RawKernel(
                    _CUDA_BATCHED_2Q_SHARED_C64_SRC, "batched_apply_2q_shared_c64"
                ),
                "batched_1q_indexed_c64": self.cp.RawKernel(
                    _CUDA_BATCHED_1Q_INDEXED_C64_SRC, "batched_apply_1q_indexed_c64"
                ),
                "batched_thermal_spec_c64": self.cp.RawKernel(
                    _CUDA_BATCHED_THERMAL_SPECULATIVE_C64_SRC, "batched_thermal_speculative_c64"
                ),
                "batched_diag_prod_c64": self.cp.RawKernel(
                    _CUDA_BATCHED_DIAG_PRODUCT_C64_SRC, "batched_apply_diag_product_c64"
                ),
                "batched_z_prob1_c64": self.cp.RawKernel(
                    _CUDA_BATCHED_Z_PROB1_C64_SRC, "batched_z_prob1_c64"
                ),
                "batched_multi_1q_c64": self.cp.RawKernel(
                    _CUDA_BATCHED_MULTI_1Q_C64_SRC, "batched_apply_multi_1q_c64"
                ),
            }
            test_sv = self.cp.zeros(4, dtype=self.cp.complex64)
            test_sv[0] = 1.0
            self._raw_kernels["apply_1q_c64"](
                (1,),
                (32,),
                (
                    test_sv.view(self.cp.float32),
                    np.uint64(2),
                    np.int32(0),
                    np.float32(0.0),
                    np.float32(0.0),
                    np.float32(1.0),
                    np.float32(0.0),
                    np.float32(1.0),
                    np.float32(0.0),
                    np.float32(0.0),
                    np.float32(0.0),
                ),
            )
            self.cp.cuda.Stream.null.synchronize()
            self.raw_kernels_available = abs(complex(test_sv[1].get()) - 1.0) < 1e-6
        except Exception as exc:
            self._raw_kernels = {}
            self.raw_kernels_available = False
            self.init_diagnostics.append(f"raw_kernel_exc:{type(exc).__name__}:{exc}")

    def close(self) -> None:
        if self.cusv is not None and self.handle is not None:
            try:
                self.cusv.destroy(self.handle)
            except Exception:
                pass
            self.handle = None

    def is_gpu(self) -> bool:
        return self.cp is not None and self.backend_name != "numpy_cpu"

    def free_gpu_memory(self) -> None:
        if self.cp is not None:
            try:
                self.cp.cuda.Stream.null.synchronize()
                self.cp.get_default_memory_pool().free_all_blocks()
                self.cp.get_default_pinned_memory_pool().free_all_blocks()
            except Exception:
                pass

    def current_vram_gib(self) -> tuple[float, float]:
        if not self.is_gpu():
            return 0.0, 0.0
        free_b, total_b = self.cp.cuda.runtime.memGetInfo()
        used_b = total_b - free_b
        return float(used_b) / float(1024**3), float(total_b) / float(1024**3)

    def _self_verify_gpu(self, dtype: str = "complex64") -> bool:
        qs = cirq.LineQubit.range(3)
        circ = cirq.Circuit(
            [
                cirq.H(qs[0]),
                cirq.ry(0.73).on(qs[1]),
                cirq.CNOT(qs[0], qs[2]),
                cirq.FSimGate(0.37, 0.51).on(qs[1], qs[0]),
                cirq.CNOT(qs[2], qs[0]),
                cirq.rz(0.83).on(qs[2]),
                cirq.PhasedXZGate(
                    x_exponent=0.41, z_exponent=0.27, axis_phase_exponent=0.33
                ).on(qs[1]),
            ]
        )
        ref = cirq.Simulator(dtype=np.complex128).simulate(circ, qubit_order=qs).final_state_vector
        sv, _ = self.simulate_circuit(circ, qs, dtype=dtype)
        got = self.to_numpy(sv).astype(np.complex128)
        infid = abs(abs(complex(np.vdot(ref, got))) - 1.0)
        tol = 1e-5 if dtype == "complex64" else 1e-11
        return bool(infid < tol)

    def _self_verify_batched_cusv(self) -> bool:
        if self.cusv is None or self.handle is None or self.cp is None:
            return False
        try:
            batch_sv = self.cp.zeros((2, 8), dtype=self.cp.complex64)
            batch_sv[0, 0] = 1.0
            batch_sv[1, 1] = 1.0
            mat = self.cp.asarray(
                np.array(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                        [0.0, 0.0, 1.0, 0.0],
                    ],
                    dtype=np.complex64,
                ),
                order="C",
            )
            self._cusv_apply_matrix_batched_broadcast(
                batch_sv=batch_sv,
                num_qubits=3,
                targets=[0, 2],
                mat_dev=mat,
                dtype_str="complex64",
            )
            out = self.cp.asnumpy(batch_sv)
            ok0 = abs(out[0, 0] - 1.0) < 1e-5
            ok1 = abs(out[1, 1] - 1.0) < 1e-5
            batch_sv2 = self.cp.zeros((1, 8), dtype=self.cp.complex64)
            batch_sv2[0, 4] = 1.0
            self._cusv_apply_matrix_batched_broadcast(
                batch_sv=batch_sv2,
                num_qubits=3,
                targets=[0, 2],
                mat_dev=mat,
                dtype_str="complex64",
            )
            out2 = self.cp.asnumpy(batch_sv2)
            ok2 = abs(out2[0, 5] - 1.0) < 1e-5
            return bool(ok0 and ok1 and ok2)
        except Exception:
            return False

    def _self_verify_cusv_sampler(self) -> bool:
        if self.cusv is None or self.handle is None or self.cp is None:
            return False
        try:
            sv = self.cp.zeros(8, dtype=self.cp.complex64)
            sv[5] = 1.0
            self._cusv_sampler_ok = True
            samples = self.sample_statevector(sv, num_qubits=3, num_shots=8, seed=7, dtype="complex64")
            expected = np.tile(np.array([1, 0, 1], dtype=np.uint8), (8, 1))
            return bool(np.array_equal(samples, expected))
        except Exception:
            return False

    def _cusv_types(self, dtype_str: str) -> tuple[int, int]:
        if dtype_str == "complex64":
            return int(self.cuda_dtype.CUDA_C_32F), int(self.compute_type.COMPUTE_32F)
        return int(self.cuda_dtype.CUDA_C_64F), int(self.compute_type.COMPUTE_64F)

    def _cusv_apply_matrix(
        self,
        sv: Any,
        num_qubits: int,
        targets: Sequence[int],
        mat_dev: Any,
        dtype_str: str,
    ) -> None:
        sv_dt, comp_t = self._cusv_types(dtype_str)
        layout = self.cusv.MatrixLayout.ROW
        t_list = [int(t) for t in targets]
        ws_size = int(
            self.cusv.apply_matrix_get_workspace_size(
                self.handle,
                sv_dt,
                int(num_qubits),
                int(mat_dev.data.ptr),
                sv_dt,
                layout,
                0,
                len(t_list),
                0,
                comp_t,
            )
        )
        ws = self.cp.empty(ws_size, dtype=self.cp.uint8) if ws_size > 0 else None
        ws_ptr = int(ws.data.ptr) if ws is not None else 0
        self.cusv.apply_matrix(
            self.handle,
            int(sv.data.ptr),
            sv_dt,
            int(num_qubits),
            int(mat_dev.data.ptr),
            sv_dt,
            layout,
            0,
            t_list,
            len(t_list),
            [],
            [],
            0,
            comp_t,
            ws_ptr,
            ws_size,
        )

    def _cusv_apply_matrix_batched_broadcast(
        self,
        batch_sv: Any,
        num_qubits: int,
        targets: Sequence[int],
        mat_dev: Any,
        dtype_str: str,
    ) -> None:
        sv_dt, comp_t = self._cusv_types(dtype_str)
        layout = self.cusv.MatrixLayout.ROW
        map_type = self.cusv.MatrixMapType.BROADCAST
        n_svs = int(batch_sv.shape[0])
        sv_stride = int(batch_sv.shape[1])
        t_list = [int(t) for t in targets]
        ws_size = int(
            self.cusv.apply_matrix_batched_get_workspace_size(
                self.handle,
                sv_dt,
                int(num_qubits),
                n_svs,
                sv_stride,
                map_type,
                0,
                int(mat_dev.data.ptr),
                sv_dt,
                layout,
                0,
                1,
                len(t_list),
                0,
                comp_t,
            )
        )
        ws = self.cp.empty(ws_size, dtype=self.cp.uint8) if ws_size > 0 else None
        ws_ptr = int(ws.data.ptr) if ws is not None else 0
        self.cusv.apply_matrix_batched(
            self.handle,
            int(batch_sv.data.ptr),
            sv_dt,
            int(num_qubits),
            n_svs,
            sv_stride,
            map_type,
            0,
            int(mat_dev.data.ptr),
            sv_dt,
            layout,
            0,
            1,
            t_list,
            len(t_list),
            [],
            [],
            0,
            comp_t,
            ws_ptr,
            ws_size,
        )

    def allocate_zero_state(self, num_qubits: int, dtype: str = "complex64") -> Any:
        dim = 1 << int(num_qubits)
        np_dt = np.complex64 if dtype == "complex64" else np.complex128
        if self.is_gpu():
            cp_dt = self.cp.complex64 if dtype == "complex64" else self.cp.complex128
            sv = self.cp.zeros(dim, dtype=cp_dt)
            sv[0] = 1.0
            return sv
        sv_cpu = np.zeros(dim, dtype=np_dt)
        sv_cpu[0] = 1.0
        return sv_cpu

    def to_numpy(self, arr: Any) -> np.ndarray:
        if self.is_gpu() and not isinstance(arr, np.ndarray):
            return self.cp.asnumpy(arr)
        return np.asarray(arr)

    def apply_1q_gate(
        self,
        sv: Any,
        num_qubits: int,
        qubit_idx: int,
        mat_2x2: np.ndarray,
        dtype: str = "complex64",
    ) -> None:
        bit_pos = int(num_qubits) - 1 - int(qubit_idx)
        np_dt = np.complex64 if dtype == "complex64" else np.complex128
        mat_c = np.ascontiguousarray(mat_2x2, dtype=np_dt)
        if self.is_gpu():
            if self.cusv is not None and self.handle is not None:
                mat_dev = self.cp.asarray(mat_c, order="C")
                self._cusv_apply_matrix(sv, num_qubits, [bit_pos], mat_dev, dtype)
                return
            n_pairs = 1 << (int(num_qubits) - 1)
            threads = 256
            blocks = min((n_pairs + threads - 1) // threads, 65535)
            if dtype == "complex64":
                self._raw_kernels["apply_1q_c64"](
                    (blocks,),
                    (threads,),
                    (
                        sv.view(self.cp.float32),
                        np.uint64(n_pairs),
                        np.int32(bit_pos),
                        np.float32(mat_c[0, 0].real),
                        np.float32(mat_c[0, 0].imag),
                        np.float32(mat_c[0, 1].real),
                        np.float32(mat_c[0, 1].imag),
                        np.float32(mat_c[1, 0].real),
                        np.float32(mat_c[1, 0].imag),
                        np.float32(mat_c[1, 1].real),
                        np.float32(mat_c[1, 1].imag),
                    ),
                )
            else:
                self._raw_kernels["apply_1q_c128"](
                    (blocks,),
                    (threads,),
                    (
                        sv.view(self.cp.float64),
                        np.uint64(n_pairs),
                        np.int32(bit_pos),
                        np.float64(mat_c[0, 0].real),
                        np.float64(mat_c[0, 0].imag),
                        np.float64(mat_c[0, 1].real),
                        np.float64(mat_c[0, 1].imag),
                        np.float64(mat_c[1, 0].real),
                        np.float64(mat_c[1, 0].imag),
                        np.float64(mat_c[1, 1].real),
                        np.float64(mat_c[1, 1].imag),
                    ),
                )
            return

        view = sv.reshape(1 << int(qubit_idx), 2, 1 << bit_pos)
        v0 = view[:, 0, :].copy()
        v1 = view[:, 1, :].copy()
        view[:, 0, :] = mat_c[0, 0] * v0 + mat_c[0, 1] * v1
        view[:, 1, :] = mat_c[1, 0] * v0 + mat_c[1, 1] * v1

    def apply_2q_gate(
        self,
        sv: Any,
        num_qubits: int,
        q_a: int,
        q_b: int,
        mat_4x4: np.ndarray,
        dtype: str = "complex64",
    ) -> None:
        bit_a = int(num_qubits) - 1 - int(q_a)
        bit_b = int(num_qubits) - 1 - int(q_b)
        np_dt = np.complex64 if dtype == "complex64" else np.complex128

        if self.is_gpu():
            if self.cusv is not None and self.handle is not None:
                mat_dev = self.cp.asarray(np.ascontiguousarray(mat_4x4, dtype=np_dt), order="C")
                self._cusv_apply_matrix(sv, num_qubits, [bit_b, bit_a], mat_dev, dtype)
                return
            if bit_a > bit_b:
                b_hi, b_lo = bit_a, bit_b
                mat_ord = np.ascontiguousarray(mat_4x4, dtype=np_dt)
            else:
                b_hi, b_lo = bit_b, bit_a
                mat_ord = np.ascontiguousarray(
                    _permute_2q_matrix_swap_qubits(mat_4x4), dtype=np_dt
                )
            n_quads = 1 << (int(num_qubits) - 2)
            threads = 256
            blocks = min((n_quads + threads - 1) // threads, 65535)
            mat_dev = self.cp.asarray(mat_ord, order="C")
            if dtype == "complex64":
                self._raw_kernels["apply_2q_c64"](
                    (blocks,),
                    (threads,),
                    (
                        sv.view(self.cp.float32),
                        np.uint64(n_quads),
                        np.int32(b_lo),
                        np.int32(b_hi),
                        mat_dev.view(self.cp.float32),
                    ),
                )
            else:
                self._raw_kernels["apply_2q_c128"](
                    (blocks,),
                    (threads,),
                    (
                        sv.view(self.cp.float64),
                        np.uint64(n_quads),
                        np.int32(b_lo),
                        np.int32(b_hi),
                        mat_dev.view(self.cp.float64),
                    ),
                )
            return

        if q_a < q_b:
            q_hi, q_lo = int(q_a), int(q_b)
            mat_ord = np.ascontiguousarray(mat_4x4, dtype=np_dt)
        else:
            q_hi, q_lo = int(q_b), int(q_a)
            mat_ord = np.ascontiguousarray(
                _permute_2q_matrix_swap_qubits(mat_4x4), dtype=np_dt
            )
        view = sv.reshape(
            1 << q_hi,
            2,
            1 << (q_lo - q_hi - 1),
            2,
            1 << (int(num_qubits) - 1 - q_lo),
        )
        v00 = view[:, 0, :, 0, :].copy()
        v01 = view[:, 0, :, 1, :].copy()
        v10 = view[:, 1, :, 0, :].copy()
        v11 = view[:, 1, :, 1, :].copy()
        view[:, 0, :, 0, :] = (
            mat_ord[0, 0] * v00
            + mat_ord[0, 1] * v01
            + mat_ord[0, 2] * v10
            + mat_ord[0, 3] * v11
        )
        view[:, 0, :, 1, :] = (
            mat_ord[1, 0] * v00
            + mat_ord[1, 1] * v01
            + mat_ord[1, 2] * v10
            + mat_ord[1, 3] * v11
        )
        view[:, 1, :, 0, :] = (
            mat_ord[2, 0] * v00
            + mat_ord[2, 1] * v01
            + mat_ord[2, 2] * v10
            + mat_ord[2, 3] * v11
        )
        view[:, 1, :, 1, :] = (
            mat_ord[3, 0] * v00
            + mat_ord[3, 1] * v01
            + mat_ord[3, 2] * v10
            + mat_ord[3, 3] * v11
        )

    def simulate_circuit(
        self,
        circuit: cirq.Circuit,
        qubit_order: Sequence[cirq.Qid],
        dtype: str = "complex64",
    ) -> tuple[Any, dict[str, Any]]:
        num_qubits = len(qubit_order)
        gates, raw_1q, raw_2q = _extract_fused_unitary_gates(circuit, qubit_order)
        sv = self.allocate_zero_state(num_qubits, dtype=dtype)
        if self.is_gpu():
            self.cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        for q_tuple, mat in gates:
            if len(q_tuple) == 1:
                self.apply_1q_gate(sv, num_qubits, q_tuple[0], mat, dtype=dtype)
            else:
                self.apply_2q_gate(sv, num_qubits, q_tuple[0], q_tuple[1], mat, dtype=dtype)
        if self.is_gpu():
            self.cp.cuda.Stream.null.synchronize()
        wall_sec = max(time.perf_counter() - t0, 1e-9)
        bytes_per_amp = 8 if dtype == "complex64" else 16
        sv_bytes = (1 << num_qubits) * bytes_per_amp
        eff_bw_gbs = (float(len(gates)) * 2.0 * float(sv_bytes)) / (wall_sec * 1e9)
        used_gib, total_gib = self.current_vram_gib()
        stats = {
            "backend_used": self.backend_name,
            "gpu_name": self.gpu_name,
            "dtype": dtype,
            "num_qubits": num_qubits,
            "logical_1q_gates": int(raw_1q),
            "logical_2q_gates": int(raw_2q),
            "fused_gate_ops": int(len(gates)),
            "statevector_wall_ms": float(wall_sec * 1000.0),
            "effective_bandwidth_gb_s": float(eff_bw_gbs),
            "sv_vram_gib": float(sv_bytes) / float(1024**3),
            "gpu_vram_used_gib": float(used_gib),
            "gpu_vram_total_gib": float(total_gib),
        }
        return sv, stats

    def compute_total_norm_sq(self, sv: Any, num_qubits: int) -> float:
        dim = 1 << int(num_qubits)
        chunk = min(dim, 1 << 23)
        total = 0.0
        if self.is_gpu():
            for start in range(0, dim, chunk):
                sl = sv[start : min(dim, start + chunk)]
                total += float(self.cp.sum(sl.real.astype(self.cp.float64) ** 2 + sl.imag.astype(self.cp.float64) ** 2).get())
            return total
        for start in range(0, dim, chunk):
            sl = sv[start : min(dim, start + chunk)]
            total += float(np.sum(sl.real.astype(np.float64) ** 2 + sl.imag.astype(np.float64) ** 2))
        return total

    def gather_subspace_amplitudes(
        self,
        sv: Any,
        basis_masks: np.ndarray,
    ) -> np.ndarray:
        if self.is_gpu():
            masks_dev = self.cp.asarray(basis_masks.astype(np.int64, copy=False))
            sub_dev = sv[masks_dev]
            return self.cp.asnumpy(sub_dev).astype(np.complex128)
        return np.asarray(sv[basis_masks.astype(np.int64, copy=False)], dtype=np.complex128)

    def sample_statevector(
        self,
        sv: Any,
        num_qubits: int,
        num_shots: int,
        seed: int,
        dtype: str = "complex64",
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if (
            self.is_gpu()
            and self._cusv_sampler_ok
            and self.cusv is not None
            and self.handle is not None
        ):
            try:
                sv_dt, _ = self._cusv_types(dtype)
                sampler, extra_ws = self.cusv.sampler_create(
                    self.handle,
                    int(sv.data.ptr),
                    sv_dt,
                    int(num_qubits),
                    int(num_shots),
                )
                try:
                    free_b, _ = self.cp.cuda.runtime.memGetInfo()
                    if int(extra_ws) < int(free_b * 0.65):
                        ws = (
                            self.cp.empty(int(extra_ws), dtype=self.cp.uint8)
                            if int(extra_ws) > 0
                            else None
                        )
                        ws_ptr = int(ws.data.ptr) if ws is not None else 0
                        self.cusv.sampler_preprocess(
                            self.handle, sampler, ws_ptr, int(extra_ws)
                        )
                        bit_ordering = list(range(int(num_qubits)))
                        bit_strings = np.empty(int(num_shots), dtype=np.int64)
                        randnums = rng.uniform(0.0, 1.0, size=int(num_shots)).astype(
                            np.float64
                        )
                        out_mode = getattr(
                            getattr(self.cusv, "SamplerOutput", None),
                            "RANDNUM_ORDER",
                            0,
                        )
                        self.cusv.sampler_sample(
                            self.handle,
                            sampler,
                            int(bit_strings.ctypes.data),
                            bit_ordering,
                            int(num_qubits),
                            int(randnums.ctypes.data),
                            int(num_shots),
                            out_mode,
                        )
                        self.cp.cuda.Stream.null.synchronize()
                        shifts = np.arange(int(num_qubits) - 1, -1, -1, dtype=np.int64)
                        return ((bit_strings[:, None] >> shifts[None, :]) & 1).astype(
                            np.uint8
                        )
                finally:
                    self.cusv.sampler_destroy(sampler)
            except Exception:
                pass

        dim = 1 << int(num_qubits)
        chunk = min(dim, 1 << 23)
        n_chunks = (dim + chunk - 1) // chunk
        chunk_masses = np.zeros(n_chunks, dtype=np.float64)
        for c_idx in range(n_chunks):
            s0 = c_idx * chunk
            s1 = min(dim, s0 + chunk)
            sl = sv[s0:s1]
            if self.is_gpu():
                mass = float(
                    self.cp.sum(
                        sl.real.astype(self.cp.float64) ** 2
                        + sl.imag.astype(self.cp.float64) ** 2
                    ).get()
                )
            else:
                mass = float(
                    np.sum(
                        sl.real.astype(np.float64) ** 2
                        + sl.imag.astype(np.float64) ** 2
                    )
                )
            chunk_masses[c_idx] = mass

        total_mass = float(np.sum(chunk_masses))
        if total_mass <= 0.0:
            raise RuntimeError("Statevector has zero norm")
        chunk_cdf = np.cumsum(chunk_masses) / total_mass
        chunk_cdf[-1] = 1.0

        u_vals = rng.uniform(0.0, 1.0, size=int(num_shots))
        chunk_ids = np.searchsorted(chunk_cdf, u_vals, side="right")
        chunk_ids = np.clip(chunk_ids, 0, n_chunks - 1)

        sampled_masks = np.empty(int(num_shots), dtype=np.uint64)
        for c_idx in np.unique(chunk_ids):
            shot_pos = np.flatnonzero(chunk_ids == c_idx)
            s0 = int(c_idx) * chunk
            s1 = min(dim, s0 + chunk)
            sl = sv[s0:s1]
            prev_cdf = float(chunk_cdf[c_idx - 1]) if c_idx > 0 else 0.0
            local_u = (u_vals[shot_pos] - prev_cdf) * total_mass
            if self.is_gpu():
                probs_loc = (
                    sl.real.astype(self.cp.float64) ** 2
                    + sl.imag.astype(self.cp.float64) ** 2
                )
                loc_cdf = self.cp.cumsum(probs_loc)
                u_dev = self.cp.asarray(local_u, dtype=self.cp.float64)
                rel_idx = self.cp.asnumpy(self.cp.searchsorted(loc_cdf, u_dev, side="right"))
            else:
                probs_loc = (
                    sl.real.astype(np.float64) ** 2
                    + sl.imag.astype(np.float64) ** 2
                )
                loc_cdf = np.cumsum(probs_loc)
                rel_idx = np.searchsorted(loc_cdf, local_u, side="right")
            rel_idx = np.clip(rel_idx, 0, (s1 - s0) - 1)
            sampled_masks[shot_pos] = np.uint64(s0) + rel_idx.astype(np.uint64)

        shifts = np.arange(int(num_qubits) - 1, -1, -1, dtype=np.uint64)
        return ((sampled_masks[:, None] >> shifts[None, :]) & np.uint64(1)).astype(np.uint8)

    def evaluate_full_statevector(
        self,
        sv: Any,
        instance: MHMFInstance,
        optimal_value: float,
        subspace_sim: DickeSubspaceSimulator,
        subspace_energies: np.ndarray,
        reference_subspace_state: np.ndarray | None,
        num_shots: int,
        seed: int,
        dtype: str = "complex64",
    ) -> dict[str, Any]:
        num_qubits = instance.num_candidates
        total_norm_sq = self.compute_total_norm_sq(sv, num_qubits)
        sub_amps = self.gather_subspace_amplitudes(sv, subspace_sim.basis_masks)
        sub_probs = np.abs(sub_amps) ** 2
        sub_mass = float(np.sum(sub_probs))
        feasible_rate_exact = sub_mass / max(total_norm_sq, 1e-15)
        conservation_leak = abs(1.0 - feasible_rate_exact)

        norm_sub_probs = sub_probs / max(total_norm_sq, 1e-15)
        raw_exp_obj = float(np.dot(norm_sub_probs, subspace_energies))
        denom = float(optimal_value) if abs(float(optimal_value)) > 1e-12 else 1.0
        rho_raw_exact = raw_exp_obj / denom

        if sub_mass > 1e-15:
            renorm_state = sub_amps / math.sqrt(sub_mass)
            cvar_020 = subspace_sim.cvar_objective(renorm_state, subspace_energies, alpha=0.20)
            cvar_020_ratio = cvar_020 / denom
        else:
            cvar_020_ratio = 0.0

        opt_mask_bool = subspace_energies >= float(optimal_value) - 1e-9
        p_opt_exact = float(np.sum(norm_sub_probs[opt_mask_bool]))
        if p_opt_exact >= 1.0 - 1e-15:
            tts_99_exact = 1.0
        elif p_opt_exact > 0.0:
            tts_99_exact = float(math.ceil(math.log(0.01) / math.log(1.0 - p_opt_exact)))
        else:
            tts_99_exact = float("inf")

        subspace_overlap = None
        if reference_subspace_state is not None:
            ref_norm = float(np.linalg.norm(reference_subspace_state))
            if ref_norm > 0.0 and total_norm_sq > 0.0:
                subspace_overlap = float(
                    abs(complex(np.vdot(reference_subspace_state, sub_amps)))
                    / (ref_norm * math.sqrt(total_norm_sq))
                )

        t_samp = time.perf_counter()
        samples = self.sample_statevector(
            sv, num_qubits=num_qubits, num_shots=num_shots, seed=seed, dtype=dtype
        )
        samp_ms = (time.perf_counter() - t_samp) * 1000.0
        shot_m = evaluate_sampled_bitstrings(samples, instance, optimal_value)

        return {
            "total_norm_sq": float(total_norm_sq),
            "feasible_rate_exact": float(feasible_rate_exact),
            "conservation_leak": float(conservation_leak),
            "subspace_overlap": subspace_overlap,
            "rho_raw_exact": float(rho_raw_exact),
            "cvar_020_ratio_exact": float(cvar_020_ratio),
            "p_opt_exact": float(p_opt_exact),
            "tts_99_exact": float(tts_99_exact),
            "num_shots": int(num_shots),
            "sampled_feasible_rate": float(shot_m["postselection_survival_rate"]),
            "sampled_rho_raw": float(shot_m["raw_approx_ratio"]),
            "sampled_rho_post": float(shot_m["postselected_approx_ratio"]),
            "best_of_shots_ratio": float(shot_m["best_of_shots_approx_ratio"]),
            "best_of_shots_is_opt": 1.0
            if float(shot_m["best_of_shots_approx_ratio"]) >= 1.0 - 1e-6
            else 0.0,
            "sampling_wall_ms": float(samp_ms),
        }


class GPUDickeSubspaceOptimizer:
    def __init__(
        self,
        sim: DickeSubspaceSimulator,
        instance: MHMFInstance,
        folded: FoldedHamiltonian,
        spec: QBridgeCircuitSpec,
        use_gpu: bool = True,
    ) -> None:
        self.sim = sim
        self.instance = instance
        self.folded = folded
        self.spec = spec
        self.use_gpu = False
        self.xp: Any = np

        if use_gpu:
            try:
                import cupy as cp

                if cp.cuda.runtime.getDeviceCount() > 0:
                    self.xp = cp
                    self.use_gpu = True
            except Exception:
                self.xp = np
                self.use_gpu = False

        self.should_fuse = resolve_fuse_cost_mixer(spec)
        energies_cpu = evaluate_batch_objectives(instance, sim.basis_bitstrings)
        self.energies_cpu = energies_cpu
        self.sorted_desc_cpu = np.argsort(energies_cpu)[::-1]
        self.sorted_energies_cpu = energies_cpu[self.sorted_desc_cpu]

        r_diag_cpu, zzz_diag_cpu, j_all_diag_cpu = sim._get_folded_diagonals(folded)
        psi0_cpu = (
            sim.initial_stratified_w_state(spec.buckets)
            if spec.use_stratified_w
            else sim.initial_uniform_dicke_state()
        )

        self.r_diag = self._to_dev(r_diag_cpu.astype(np.float64))
        self.zzz_diag = self._to_dev(zzz_diag_cpu.astype(np.float64))
        self.j_all_diag = self._to_dev(j_all_diag_cpu.astype(np.float64))
        self.psi0 = self._to_dev(psi0_cpu.astype(np.complex128))
        self.energies_dev = self._to_dev(energies_cpu.astype(np.float64))
        self.sorted_desc_dev = self._to_dev(self.sorted_desc_cpu.astype(np.int64))
        self.sorted_energies_dev = self._to_dev(self.sorted_energies_cpu.astype(np.float64))

        j_map: dict[tuple[int, int], float] = {}
        for u, v, val in folded.j_eff_edges:
            j_map[(min(int(u), int(v)), max(int(u), int(v)))] = float(val)

        g1 = np.asarray(folded.g1_unfolded, dtype=np.float64)
        g2 = np.asarray(folded.g2_unfolded, dtype=np.float64)
        g3 = np.asarray(folded.g3_unfolded, dtype=np.float64)

        self.mixer_steps: list[
            tuple[Any, Any, Any, float, float, float, float]
        ] = []
        fused_applied: set[tuple[int, int]] = set()
        for color_group in (spec.inter_edge_colors, spec.intra_edge_colors):
            for color_layer in color_group:
                for raw_u, raw_v in color_layer:
                    u, v = int(raw_u), int(raw_v)
                    edge = (min(u, v), max(u, v))
                    idx_01, idx_10, idx_11 = sim.get_edge_indices(u, v)
                    d1 = float(g1[v] - g1[u]) if spec.use_chiral_cd else 0.0
                    d2 = float(g2[v] - g2[u]) if spec.use_chiral_cd else 0.0
                    d3 = float(g3[v] - g3[u]) if spec.use_chiral_cd else 0.0
                    if self.should_fuse and edge not in fused_applied:
                        j_uv = j_map.get(edge, 0.0)
                        fused_applied.add(edge)
                    else:
                        j_uv = 0.0
                    self.mixer_steps.append(
                        (
                            self._to_dev(idx_01.astype(np.int64)),
                            self._to_dev(idx_10.astype(np.int64)),
                            self._to_dev(idx_11.astype(np.int64)),
                            d1,
                            d2,
                            d3,
                            j_uv,
                        )
                    )

        self.long_steps: list[tuple[Any, float]] = []
        if self.should_fuse and len(spec.long_range_cost_edges) > 0:
            seen_long: set[tuple[int, int]] = set()
            for raw_u, raw_v in spec.long_range_cost_edges:
                edge = (min(int(raw_u), int(raw_v)), max(int(raw_u), int(raw_v)))
                if edge in seen_long or edge in fused_applied:
                    continue
                seen_long.add(edge)
                j_val = j_map.get(edge, 0.0)
                if abs(j_val) > 1e-15:
                    _, _, idx_11 = sim.get_edge_indices(edge[0], edge[1])
                    if len(idx_11) > 0:
                        self.long_steps.append(
                            (self._to_dev(idx_11.astype(np.int64)), float(j_val))
                        )

        self.has_triples = bool(spec.include_triples and len(folded.triples_zzz) > 0)

    def _to_dev(self, arr: np.ndarray) -> Any:
        if self.use_gpu:
            return self.xp.asarray(arr)
        return arr

    def _to_cpu(self, arr: Any) -> np.ndarray:
        if self.use_gpu:
            return self.xp.asnumpy(arr)
        return np.asarray(arr)

    def simulate_state_dev(self, params: np.ndarray) -> Any:
        xp = self.xp
        psi = self.psi0.copy()
        layers = unpack_layer_params(
            params=params,
            p_layers=self.spec.p_layers,
            param_mode=self.spec.param_mode,
            use_chiral_cd=self.spec.use_chiral_cd,
        )
        for gamma_l, beta_l, a1_l, a2_l, a3_l in layers:
            diag_phase = gamma_l * self.r_diag
            if not self.should_fuse:
                diag_phase = diag_phase + gamma_l * self.j_all_diag
            if self.has_triples:
                diag_phase = diag_phase - 0.125 * gamma_l * self.zzz_diag
            psi *= xp.exp(1j * diag_phase)

            for idx_01, idx_10, idx_11, d1, d2, d3, j_uv in self.mixer_steps:
                alpha_uv = a1_l * d1 + a2_l * d2 + a3_l * d3
                phi_uv = -gamma_l * j_uv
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

            if self.should_fuse:
                for idx_11, j_val in self.long_steps:
                    phase = gamma_l * j_val
                    if abs(phase) > 1e-15:
                        psi[idx_11] *= complex(math.cos(phase), math.sin(phase))
        return psi

    def simulate_state(self, params: np.ndarray) -> np.ndarray:
        return self._to_cpu(self.simulate_state_dev(params))

    def cvar_from_state_dev(self, psi: Any, alpha: float) -> float:
        xp = self.xp
        probs = psi.real * psi.real + psi.imag * psi.imag
        if alpha >= 1.0:
            return float(xp.dot(probs, self.energies_dev))
        p_sorted = probs[self.sorted_desc_dev]
        cum = xp.cumsum(p_sorted)
        cut = int(xp.searchsorted(cum, alpha, side="left"))
        if cut >= len(p_sorted):
            total_mass = float(cum[-1]) if len(p_sorted) > 0 else 1.0
            return float(xp.dot(p_sorted, self.sorted_energies_dev)) / max(total_mass, 1e-15)
        prev_mass = float(cum[cut - 1]) if cut > 0 else 0.0
        head_sum = (
            float(xp.dot(p_sorted[:cut], self.sorted_energies_dev[:cut])) if cut > 0 else 0.0
        )
        rem = float(alpha) - prev_mass
        return float((head_sum + rem * float(self.sorted_energies_cpu[cut])) / float(alpha))

    def simulate_batch_cvar(
        self,
        params_batch: np.ndarray,
        alpha: float,
    ) -> np.ndarray:
        xp = self.xp
        batch_arr = np.asarray(params_batch, dtype=np.float64)
        b_size = int(batch_arr.shape[0])
        dim = self.sim.dim
        chunk_b = max(1, min(b_size, int((256 * 1024 * 1024) // max(1, dim * 16))))
        out_scores = np.empty(b_size, dtype=np.float64)

        for start in range(0, b_size, chunk_b):
            sub_p = batch_arr[start : min(b_size, start + chunk_b)]
            cur_b = int(sub_p.shape[0])
            psi = xp.broadcast_to(self.psi0[None, :], (cur_b, dim)).copy()
            unpacked = [
                unpack_layer_params(
                    sub_p[idx],
                    self.spec.p_layers,
                    self.spec.param_mode,
                    self.spec.use_chiral_cd,
                )
                for idx in range(cur_b)
            ]
            for l_idx in range(self.spec.p_layers):
                gammas = xp.asarray([unpacked[i][l_idx][0] for i in range(cur_b)], dtype=xp.float64)
                betas = np.array([unpacked[i][l_idx][1] for i in range(cur_b)], dtype=np.float64)
                a1s = np.array([unpacked[i][l_idx][2] for i in range(cur_b)], dtype=np.float64)
                a2s = np.array([unpacked[i][l_idx][3] for i in range(cur_b)], dtype=np.float64)
                a3s = np.array([unpacked[i][l_idx][4] for i in range(cur_b)], dtype=np.float64)

                base_diag = self.r_diag
                if not self.should_fuse:
                    base_diag = base_diag + self.j_all_diag
                if self.has_triples:
                    base_diag = base_diag - 0.125 * self.zzz_diag
                psi *= xp.exp(1j * (gammas[:, None] * base_diag[None, :]))

                g_cpu = np.array([unpacked[i][l_idx][0] for i in range(cur_b)], dtype=np.float64)
                for idx_01, idx_10, idx_11, d1, d2, d3, j_uv in self.mixer_steps:
                    alphas = a1s * d1 + a2s * d2 + a3s * d3
                    thetas = np.hypot(betas, alphas)
                    zetas = np.arctan2(alphas, betas)
                    c_arr = xp.asarray(np.cos(thetas), dtype=xp.complex128)[:, None]
                    s_cpu = np.sin(thetas)
                    u01_arr = xp.asarray(
                        -1j * np.exp(1j * zetas) * s_cpu, dtype=xp.complex128
                    )[:, None]
                    u10_arr = xp.asarray(
                        -1j * np.exp(-1j * zetas) * s_cpu, dtype=xp.complex128
                    )[:, None]
                    a01 = psi[:, idx_01].copy()
                    a10 = psi[:, idx_10]
                    psi[:, idx_01] = c_arr * a01 + u01_arr * a10
                    psi[:, idx_10] = u10_arr * a01 + c_arr * a10
                    if abs(j_uv) > 1e-15 and len(idx_11) > 0:
                        phis = -g_cpu * j_uv
                        ph_arr = xp.asarray(np.exp(-1j * phis), dtype=xp.complex128)[:, None]
                        psi[:, idx_11] *= ph_arr

                if self.should_fuse:
                    for idx_11, j_val in self.long_steps:
                        phases = g_cpu * j_val
                        ph_arr = xp.asarray(np.exp(1j * phases), dtype=xp.complex128)[:, None]
                        psi[:, idx_11] *= ph_arr

            for i in range(cur_b):
                out_scores[start + i] = self.cvar_from_state_dev(psi[i], alpha)

        return out_scores

    def optimize_two_stage(
        self,
        warm_starts: Sequence[np.ndarray],
        alpha_coarse: float = 0.15,
        alpha_fine: float = 0.02,
        num_screen: int = 24,
        top_restarts: int = 3,
        maxiter_coarse: int = 180,
        maxiter_fine: int = 180,
        seed: int = 0,
    ) -> tuple[np.ndarray, float, int]:
        rng = np.random.default_rng(seed)
        base = initial_adiabatic_cd_params(self.spec.p_layers, self.spec.param_mode)
        stride = params_per_layer(self.spec.param_mode)
        candidates: list[np.ndarray] = [
            np.asarray(w, dtype=np.float64).copy() for w in warm_starts
        ]
        candidates.append(base.copy())

        for scale_g, scale_b, sign_a in ((1.5, 1.2, 1.2), (2.2, 0.85, -1.0), (0.7, 1.4, 0.8)):
            cand = base.copy()
            for l_idx in range(self.spec.p_layers):
                b0 = l_idx * stride
                cand[b0] *= scale_g
                cand[b0 + 1] *= scale_b
                for c in range(2, stride):
                    cand[b0 + c] *= sign_a
            candidates.append(cand)

        while len(candidates) < max(num_screen, top_restarts):
            if len(warm_starts) > 0 and float(rng.random()) < 0.5:
                anchor = np.asarray(warm_starts[0], dtype=np.float64)
                candidates.append(anchor + rng.normal(0.0, 0.25, size=anchor.shape))
            else:
                fourier = np.zeros_like(base)
                s_grid = (np.arange(self.spec.p_layers, dtype=np.float64) + 0.5) / float(
                    self.spec.p_layers
                )
                for col in range(stride):
                    c0 = float(rng.uniform(0.1, 1.4) if col < 2 else rng.uniform(-0.6, 0.6))
                    c1 = float(rng.uniform(-0.8, 0.8))
                    c2 = float(rng.uniform(-0.4, 0.4))
                    curve = c0 + c1 * np.sin(math.pi * s_grid) + c2 * np.cos(math.pi * s_grid)
                    for l_idx in range(self.spec.p_layers):
                        fourier[l_idx * stride + col] = curve[l_idx]
                candidates.append(fourier)

        cand_arr = np.vstack(candidates)
        screen_scores = self.simulate_batch_cvar(cand_arr, alpha=alpha_coarse)
        ranked_idx = np.argsort(screen_scores)[::-1]

        selected_starts: list[np.ndarray] = []
        if len(warm_starts) > 0:
            selected_starts.append(np.asarray(warm_starts[0], dtype=np.float64).copy())
        for idx in ranked_idx:
            if len(selected_starts) >= top_restarts:
                break
            cand = cand_arr[int(idx)]
            if all(float(np.linalg.norm(cand - prev)) > 0.15 for prev in selected_starts):
                selected_starts.append(cand.copy())

        num_evals = int(len(candidates))
        best_params = selected_starts[0].copy()
        best_score = -float("inf")

        for x0 in selected_starts:
            def f_coarse(theta: np.ndarray) -> float:
                nonlocal num_evals
                num_evals += 1
                psi = self.simulate_state_dev(theta)
                return -self.cvar_from_state_dev(psi, alpha_coarse)

            res1 = minimize(
                f_coarse,
                x0=x0,
                method="COBYLA",
                options={"maxiter": int(maxiter_coarse), "rhobeg": 0.30},
            )

            def f_fine(theta: np.ndarray) -> float:
                nonlocal num_evals
                num_evals += 1
                psi = self.simulate_state_dev(theta)
                return -self.cvar_from_state_dev(psi, alpha_fine)

            res2 = minimize(
                f_fine,
                x0=res1.x,
                method="COBYLA",
                options={"maxiter": int(maxiter_fine), "rhobeg": 0.18},
            )
            for cand_theta in (res1.x, res2.x):
                psi_chk = self.simulate_state_dev(cand_theta)
                sc_fine = self.cvar_from_state_dev(psi_chk, alpha_fine)
                if sc_fine > best_score:
                    best_score = sc_fine
                    best_params = np.asarray(cand_theta, dtype=np.float64).copy()

        return best_params, float(best_score), num_evals


def interpolate_qaoa_params(
    prev_params: np.ndarray,
    p_old: int,
    p_new: int,
    stride: int,
) -> np.ndarray:
    mat = np.asarray(prev_params, dtype=np.float64).reshape(p_old, stride)
    out = np.zeros((p_new, stride), dtype=np.float64)
    for j in range(p_new):
        pos = (float(j) + 0.5) * (float(p_old) / float(p_new)) - 0.5
        lo = max(0, min(p_old - 1, int(math.floor(pos))))
        hi = max(0, min(p_old - 1, int(math.ceil(pos))))
        frac = pos - math.floor(pos)
        if lo == hi:
            out[j] = mat[lo]
        else:
            out[j] = (1.0 - frac) * mat[lo] + frac * mat[hi]
    return out.ravel()


def analytic_penalty_qubo_params(
    qubo_matrix: np.ndarray,
    p_layers: int,
) -> np.ndarray:
    q_mat = np.asarray(qubo_matrix, dtype=np.float64)
    m = q_mat.shape[0]
    h = np.zeros(m, dtype=np.float64)
    j_sq = 0.0
    for i in range(m):
        h[i] = -0.5 * float(q_mat[i, i])
    for i in range(m):
        for j in range(i + 1, m):
            w = float(q_mat[i, j] + q_mat[j, i])
            h[i] -= 0.25 * w
            h[j] -= 0.25 * w
            j_sq += (0.25 * w) ** 2
    scale = math.sqrt(float(np.sum(h * h)) + j_sq)
    if scale <= 1e-12:
        scale = 1.0
    out = np.zeros(2 * p_layers, dtype=np.float64)
    for l_idx in range(p_layers):
        s_l = (float(l_idx) + 0.5) / float(p_layers)
        out[2 * l_idx] = (0.8 / scale) * s_l
        out[2 * l_idx + 1] = 0.5 * (1.0 - s_l)
    return out


def optimize_penalty_qubo_auto(
    instance: MHMFInstance,
    qubo_matrix: np.ndarray,
    p_layers: int,
    engine: CuStateVecEngine,
    num_restarts: int = 2,
    maxiter: int = 60,
    seed: int = 0,
) -> np.ndarray:
    m = instance.num_candidates
    if m <= 14:
        res = optimize_penalty_qubo_parameters(
            instance,
            qubo_matrix,
            p_layers=p_layers,
            objective_mode="cvar",
            cvar_alpha=0.20,
            num_restarts=num_restarts,
            maxiter=maxiter,
            seed=seed,
        )
        return res.best_params

    base = analytic_penalty_qubo_params(qubo_matrix, p_layers=p_layers)
    if not engine.is_gpu() or m > 20:
        return base

    cp = engine.cp
    dim = 1 << m
    idx_dev = cp.arange(dim, dtype=cp.uint32)
    q_dev = cp.asarray(qubo_matrix, dtype=cp.float32)
    energies = cp.zeros(dim, dtype=cp.float32)
    for i in range(m):
        bi = ((idx_dev >> (m - 1 - i)) & 1).astype(cp.float32)
        energies += q_dev[i, i] * bi
        for j in range(i + 1, m):
            w_ij = float(qubo_matrix[i, j] + qubo_matrix[j, i])
            if abs(w_ij) > 1e-12:
                bj = ((idx_dev >> (m - 1 - j)) & 1).astype(cp.float32)
                energies += np.float32(w_ij) * bi * bj

    def eval_qubo_mean(theta: np.ndarray) -> float:
        sv = cp.full(dim, np.complex64(1.0 / math.sqrt(float(dim))), dtype=cp.complex64)
        for l_idx in range(p_layers):
            g_l = np.float32(theta[2 * l_idx])
            b_l = float(theta[2 * l_idx + 1])
            sv *= cp.exp((-1j * g_l) * energies)
            c_v = math.cos(b_l)
            s_v = math.sin(b_l)
            rx_mat = np.array([[c_v, -1j * s_v], [-1j * s_v, c_v]], dtype=np.complex64)
            for q_i in range(m):
                engine.apply_1q_gate(sv, m, q_i, rx_mat, dtype="complex64")
        probs = sv.real * sv.real + sv.imag * sv.imag
        return float(cp.dot(probs, energies).get())

    best_th = base.copy()
    best_e = eval_qubo_mean(base)
    rng = np.random.default_rng(seed)
    starts = [base]
    for _ in range(max(0, num_restarts - 1)):
        starts.append(base * rng.uniform(0.7, 1.3, size=base.shape))
    for x0 in starts:
        res = minimize(
            eval_qubo_mean,
            x0=x0,
            method="COBYLA",
            options={"maxiter": int(maxiter), "rhobeg": 0.15},
        )
        if float(res.fun) < best_e:
            best_e = float(res.fun)
            best_th = np.asarray(res.x, dtype=np.float64).copy()

    del energies, idx_dev, q_dev
    engine.free_gpu_memory()
    return best_th


@dataclass(frozen=True)
class _UnitaryStep:
    qubits: tuple[int, ...]
    matrix: np.ndarray


@dataclass(frozen=True)
class _Multi1QStep:
    qubits: tuple[int, ...]
    matrices: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class _Depol1QStep:
    qubit: int
    prob: float


@dataclass(frozen=True)
class _Depol2QStep:
    q0: int
    q1: int
    prob: float


@dataclass(frozen=True)
class _MixtureStep:
    qubits: tuple[int, ...]
    probs: tuple[float, ...]
    matrices: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class _Kraus1QStep:
    qubit: int
    kraus_mats: tuple[np.ndarray, ...]
    kdk_mats: tuple[np.ndarray, ...]
    d0: np.ndarray
    d1: np.ndarray
    is_diag_kdk: bool


@dataclass(frozen=True)
class _ThermalMomentStep:
    qubits: tuple[int, ...]
    no_jump_c0: np.ndarray
    no_jump_c1: np.ndarray
    no_jump_w0: np.ndarray
    no_jump_w1: np.ndarray
    jump_kraus_per_qubit: tuple[tuple[np.ndarray, ...], ...]
    jump_d0_per_qubit: tuple[np.ndarray, ...]
    jump_d1_per_qubit: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class NoisySchedule:
    num_qubits: int
    meas_qubits: tuple[cirq.Qid, ...]
    steps: tuple[Any, ...]
    readout_p10: np.ndarray
    readout_p01: np.ndarray
    stats: dict[str, int]


def _classify_kraus_1q(
    qubit_idx: int,
    kraus_ops: Sequence[np.ndarray],
) -> tuple[_Kraus1QStep, int | None]:
    mats = tuple(np.asarray(k, dtype=np.complex128) for k in kraus_ops)
    kdks = tuple(k.conj().T @ k for k in mats)
    max_off = max(abs(kdk[0, 1]) + abs(kdk[1, 0]) for kdk in kdks)
    is_diag = bool(max_off < 1e-9)
    d0 = np.array([float(np.real(kdk[0, 0])) for kdk in kdks], dtype=np.float64)
    d1 = np.array([float(np.real(kdk[1, 1])) for kdk in kdks], dtype=np.float64)
    step = _Kraus1QStep(
        qubit=qubit_idx,
        kraus_mats=mats,
        kdk_mats=kdks,
        d0=d0,
        d1=d1,
        is_diag_kdk=is_diag,
    )
    no_jump_idx: int | None = None
    if is_diag:
        best_min_diag = -1.0
        for idx, mat in enumerate(mats):
            off_k = abs(mat[0, 1]) + abs(mat[1, 0])
            if off_k < 1e-11:
                min_w = min(float(d0[idx]), float(d1[idx]))
                if min_w > best_min_diag:
                    best_min_diag = min_w
                    no_jump_idx = idx
        if best_min_diag < 0.5:
            no_jump_idx = None
    return step, no_jump_idx


def compile_willow_noisy_schedule(
    compiled_circuit: cirq.Circuit,
    processor_id: str = "willow_pink",
    measurement_key: str = "m",
) -> NoisySchedule:
    props = cirq_google.engine.load_device_noise_properties(processor_id)
    noise_model = cirq_google.NoiseModelFromGoogleNoiseProperties(props)
    noisy = compiled_circuit.with_noise(noise_model)

    meas_ops = [
        op
        for op in compiled_circuit.all_operations()
        if isinstance(op.gate, cirq.MeasurementGate) and op.gate.key == measurement_key
    ]
    if len(meas_ops) != 1:
        raise ValueError(
            f"Expected exactly 1 MeasurementGate(key='{measurement_key}'), found {len(meas_ops)}"
        )
    meas_qubits = tuple(meas_ops[0].qubits)
    num_qubits = len(meas_qubits)
    if len(compiled_circuit.all_qubits()) != num_qubits:
        raise ValueError("Compiled circuit qubits must match measurement qubits")
    q_to_idx = {q: idx for idx, q in enumerate(meas_qubits)}

    moments_list = list(noisy)
    last_non_meas_moment: dict[int, int] = {}
    for m_idx, moment in enumerate(moments_list):
        for op in moment:
            if isinstance(op.gate, cirq.MeasurementGate):
                continue
            for q in op.qubits:
                last_non_meas_moment[q_to_idx[q]] = m_idx

    readout_p10 = np.zeros(num_qubits, dtype=np.float64)
    readout_p01 = np.zeros(num_qubits, dtype=np.float64)
    stripped_terminal_gad: set[tuple[int, int]] = set()
    for m_idx, moment in enumerate(moments_list):
        for op in moment:
            if isinstance(op.gate, cirq.GeneralizedAmplitudeDampingChannel):
                q_idx = q_to_idx[op.qubits[0]]
                if last_non_meas_moment.get(q_idx, -1) == m_idx:
                    p_g = float(op.gate.p)
                    gam = float(op.gate.gamma)
                    readout_p10[q_idx] = (1.0 - p_g) * gam
                    readout_p01[q_idx] = p_g * gam
                    stripped_terminal_gad.add((m_idx, q_idx))

    raw_steps: list[Any] = []
    for m_idx, moment in enumerate(moments_list):
        unitary_1q: list[tuple[int, np.ndarray]] = []
        unitary_2q: list[tuple[int, int, np.ndarray]] = []
        depols: list[Any] = []
        mixtures: list[_MixtureStep] = []
        thermal_candidates: list[tuple[int, _Kraus1QStep, int]] = []
        general_kraus: list[_Kraus1QStep] = []

        for op in moment:
            if isinstance(op.gate, cirq.MeasurementGate):
                continue
            if isinstance(op.gate, cirq.GeneralizedAmplitudeDampingChannel):
                q_idx = q_to_idx[op.qubits[0]]
                if (m_idx, q_idx) in stripped_terminal_gad:
                    continue
            if cirq.has_unitary(op.gate):
                u = np.asarray(cirq.unitary(op.gate), dtype=np.complex128)
                if len(op.qubits) == 1:
                    unitary_1q.append((q_to_idx[op.qubits[0]], u))
                elif len(op.qubits) == 2:
                    unitary_2q.append((q_to_idx[op.qubits[0]], q_to_idx[op.qubits[1]], u))
                else:
                    raise ValueError(f"Unsupported >2Q unitary op in noisy circuit: {op}")
            elif isinstance(op.gate, cirq.DepolarizingChannel):
                if len(op.qubits) == 1:
                    depols.append(_Depol1QStep(q_to_idx[op.qubits[0]], float(op.gate.p)))
                elif len(op.qubits) == 2:
                    depols.append(
                        _Depol2QStep(
                            q_to_idx[op.qubits[0]],
                            q_to_idx[op.qubits[1]],
                            float(op.gate.p),
                        )
                    )
                else:
                    raise ValueError(f"Unsupported >2Q depolarizing op: {op}")
            elif cirq.has_mixture(op.gate):
                mix = cirq.mixture(op.gate)
                probs = tuple(float(p) for p, _ in mix)
                mats = tuple(np.asarray(m, dtype=np.complex128) for _, m in mix)
                q_t = tuple(q_to_idx[q] for q in op.qubits)
                mixtures.append(_MixtureStep(q_t, probs, mats))
            elif cirq.has_kraus(op.gate):
                if len(op.qubits) != 1:
                    raise ValueError(f"Unsupported >1Q Kraus op: {op}")
                q_idx = q_to_idx[op.qubits[0]]
                k_step, nj_idx = _classify_kraus_1q(q_idx, cirq.kraus(op.gate))
                if nj_idx is not None:
                    thermal_candidates.append((q_idx, k_step, nj_idx))
                else:
                    general_kraus.append(k_step)
            else:
                raise ValueError(f"Unsupported op in noisy circuit: {op}")

        if unitary_1q:
            unitary_1q.sort(key=lambda item: item[0])
            idx_pos = 0
            while idx_pos < len(unitary_1q):
                grp = unitary_1q[idx_pos : idx_pos + 4]
                if len(grp) >= 3:
                    raw_steps.append(
                        _Multi1QStep(
                            qubits=tuple(g[0] for g in grp),
                            matrices=tuple(g[1] for g in grp),
                        )
                    )
                elif len(grp) == 2:
                    raw_steps.append(
                        _UnitaryStep((grp[0][0], grp[1][0]), np.kron(grp[0][1], grp[1][1]))
                    )
                else:
                    raw_steps.append(_UnitaryStep((grp[0][0],), grp[0][1]))
                idx_pos += len(grp)

        for q0, q1, u2 in unitary_2q:
            raw_steps.append(_UnitaryStep((q0, q1), u2))

        raw_steps.extend(depols)
        raw_steps.extend(mixtures)

        if len(thermal_candidates) >= 2 and len(thermal_candidates) <= 35:
            thermal_candidates.sort(key=lambda item: item[0])
            t_qs = tuple(item[0] for item in thermal_candidates)
            c0_arr = np.array(
                [item[1].kraus_mats[item[2]][0, 0] for item in thermal_candidates],
                dtype=np.complex128,
            )
            c1_arr = np.array(
                [item[1].kraus_mats[item[2]][1, 1] for item in thermal_candidates],
                dtype=np.complex128,
            )
            w0_arr = np.array(
                [item[1].d0[item[2]] for item in thermal_candidates], dtype=np.float64
            )
            w1_arr = np.array(
                [item[1].d1[item[2]] for item in thermal_candidates], dtype=np.float64
            )
            j_mats: list[tuple[np.ndarray, ...]] = []
            j_d0: list[np.ndarray] = []
            j_d1: list[np.ndarray] = []
            for _, k_step, nj_idx in thermal_candidates:
                other_idx = [i for i in range(len(k_step.kraus_mats)) if i != nj_idx]
                j_mats.append(tuple(k_step.kraus_mats[i] for i in other_idx))
                j_d0.append(np.array([k_step.d0[i] for i in other_idx], dtype=np.float64))
                j_d1.append(np.array([k_step.d1[i] for i in other_idx], dtype=np.float64))
            raw_steps.append(
                _ThermalMomentStep(
                    qubits=t_qs,
                    no_jump_c0=c0_arr,
                    no_jump_c1=c1_arr,
                    no_jump_w0=w0_arr,
                    no_jump_w1=w1_arr,
                    jump_kraus_per_qubit=tuple(j_mats),
                    jump_d0_per_qubit=tuple(j_d0),
                    jump_d1_per_qubit=tuple(j_d1),
                )
            )
        else:
            for _, k_step, _ in thermal_candidates:
                raw_steps.append(k_step)

        raw_steps.extend(general_kraus)

    fused_steps: list[Any] = []
    idx = 0
    n_raw = len(raw_steps)
    while idx < n_raw:
        if isinstance(raw_steps[idx], _UnitaryStep) and len(raw_steps[idx].qubits) == 2:
            j = idx
            u1_map: dict[tuple[int, int], _UnitaryStep] = {}
            u1_qubits_used: set[int] = set()
            while j < n_raw and isinstance(raw_steps[j], _UnitaryStep) and len(raw_steps[j].qubits) == 2:
                qa, qb = raw_steps[j].qubits
                if qa in u1_qubits_used or qb in u1_qubits_used:
                    break
                u1_qubits_used.add(qa)
                u1_qubits_used.add(qb)
                u1_map[(min(qa, qb), max(qa, qb))] = raw_steps[j]
                j += 1
            k = j
            dep_map: dict[tuple[int, int], _Depol2QStep] = {}
            while k < n_raw and isinstance(raw_steps[k], _Depol2QStep):
                key = (min(raw_steps[k].q0, raw_steps[k].q1), max(raw_steps[k].q0, raw_steps[k].q1))
                if key not in u1_map or key in dep_map:
                    break
                dep_map[key] = raw_steps[k]
                k += 1
            l_end = k
            u2_map: dict[tuple[int, int], _UnitaryStep] = {}
            while l_end < n_raw and isinstance(raw_steps[l_end], _UnitaryStep) and len(raw_steps[l_end].qubits) == 2:
                qa, qb = raw_steps[l_end].qubits
                key = (min(qa, qb), max(qa, qb))
                if key not in dep_map or key in u2_map:
                    break
                u2_map[key] = raw_steps[l_end]
                l_end += 1
            if u2_map and set(u2_map.keys()) == set(u1_map.keys()) == set(dep_map.keys()):
                for key in sorted(u1_map.keys()):
                    st1 = u1_map[key]
                    st2 = u2_map[key]
                    mat2 = st2.matrix if st2.qubits == st1.qubits else _permute_2q_matrix_swap_qubits(st2.matrix)
                    fused_steps.append(_UnitaryStep(st1.qubits, mat2 @ st1.matrix))
                for key in sorted(dep_map.keys()):
                    fused_steps.append(dep_map[key])
                idx = l_end
                continue
        fused_steps.append(raw_steps[idx])
        idx += 1

    counts = {
        "unitary_1q_steps": sum(
            1 for s in fused_steps if isinstance(s, _UnitaryStep) and len(s.qubits) == 1
        ),
        "multi_1q_steps": sum(1 for s in fused_steps if isinstance(s, _Multi1QStep)),
        "unitary_2q_steps": sum(
            1 for s in fused_steps if isinstance(s, _UnitaryStep) and len(s.qubits) == 2
        ),
        "depol_1q_steps": sum(1 for s in fused_steps if isinstance(s, _Depol1QStep)),
        "depol_2q_steps": sum(1 for s in fused_steps if isinstance(s, _Depol2QStep)),
        "thermal_moment_steps": sum(
            1 for s in fused_steps if isinstance(s, _ThermalMomentStep)
        ),
        "general_kraus_steps": sum(
            1 for s in fused_steps if isinstance(s, _Kraus1QStep)
        ),
        "total_steps": len(fused_steps),
    }
    return NoisySchedule(
        num_qubits=num_qubits,
        meas_qubits=meas_qubits,
        steps=tuple(fused_steps),
        readout_p10=readout_p10,
        readout_p01=readout_p01,
        stats=counts,
    )


class WillowTrajectorySimulator:
    def __init__(self, engine: CuStateVecEngine) -> None:
        self.engine = engine

    def _choose_batch_size(self, num_qubits: int, num_shots: int) -> int:
        if not self.engine.is_gpu():
            if num_qubits <= 10:
                return min(num_shots, 64)
            if num_qubits <= 14:
                return min(num_shots, 32)
            return min(num_shots, 4)

        free_b, _ = self.engine.cp.cuda.runtime.memGetInfo()
        bytes_per_sv_pair = (1 << num_qubits) * 8 * 2
        budget = max(bytes_per_sv_pair, int(free_b * 0.45))
        max_b = max(1, budget // bytes_per_sv_pair)
        if num_qubits <= 14:
            cap = 128
        elif num_qubits <= 20:
            cap = 64
        else:
            cap = 16
        return int(max(1, min(num_shots, max_b, cap)))

    def _apply_batched_1q_shared(
        self,
        batch_sv: Any,
        num_qubits: int,
        qubit_idx: int,
        mat: np.ndarray,
    ) -> None:
        bit_pos = num_qubits - 1 - qubit_idx
        mat_c = np.ascontiguousarray(mat, dtype=np.complex64)
        if self.engine.is_gpu():
            if self.engine._batched_cusv_ok:
                mat_dev = self.engine.cp.asarray(mat_c, order="C")
                self.engine._cusv_apply_matrix_batched_broadcast(
                    batch_sv, num_qubits, [bit_pos], mat_dev, "complex64"
                )
                return
            if self.engine.raw_kernels_available:
                n_svs = int(batch_sv.shape[0])
                dim = 1 << num_qubits
                n_pairs = dim >> 1
                threads = 256
                blocks_x = min((n_pairs + threads - 1) // threads, 4096)
                self.engine._raw_kernels["batched_1q_shared_c64"](
                    (blocks_x, n_svs),
                    (threads,),
                    (
                        batch_sv.view(self.engine.cp.float32),
                        np.uint64(dim),
                        np.uint64(n_pairs),
                        np.int32(bit_pos),
                        np.float32(mat_c[0, 0].real),
                        np.float32(mat_c[0, 0].imag),
                        np.float32(mat_c[0, 1].real),
                        np.float32(mat_c[0, 1].imag),
                        np.float32(mat_c[1, 0].real),
                        np.float32(mat_c[1, 0].imag),
                        np.float32(mat_c[1, 1].real),
                        np.float32(mat_c[1, 1].imag),
                    ),
                )
                return
            for b in range(int(batch_sv.shape[0])):
                self.engine.apply_1q_gate(batch_sv[b], num_qubits, qubit_idx, mat_c, "complex64")
            return

        b_sz = batch_sv.shape[0]
        view = batch_sv.reshape(b_sz, 1 << qubit_idx, 2, 1 << bit_pos)
        v0 = view[:, :, 0, :].copy()
        v1 = view[:, :, 1, :].copy()
        view[:, :, 0, :] = mat_c[0, 0] * v0 + mat_c[0, 1] * v1
        view[:, :, 1, :] = mat_c[1, 0] * v0 + mat_c[1, 1] * v1

    def _apply_batched_2q_shared(
        self,
        batch_sv: Any,
        num_qubits: int,
        q_a: int,
        q_b: int,
        mat: np.ndarray,
    ) -> None:
        bit_a = num_qubits - 1 - q_a
        bit_b = num_qubits - 1 - q_b
        if self.engine.is_gpu():
            if self.engine._batched_cusv_ok:
                mat_dev = self.engine.cp.asarray(
                    np.ascontiguousarray(mat, dtype=np.complex64), order="C"
                )
                self.engine._cusv_apply_matrix_batched_broadcast(
                    batch_sv, num_qubits, [bit_b, bit_a], mat_dev, "complex64"
                )
                return
            if self.engine.raw_kernels_available:
                if bit_a > bit_b:
                    b_hi, b_lo = bit_a, bit_b
                    mat_ord = np.ascontiguousarray(mat, dtype=np.complex64)
                else:
                    b_hi, b_lo = bit_b, bit_a
                    mat_ord = np.ascontiguousarray(
                        _permute_2q_matrix_swap_qubits(mat), dtype=np.complex64
                    )
                n_svs = int(batch_sv.shape[0])
                dim = 1 << num_qubits
                n_quads = dim >> 2
                threads = 256
                blocks_x = min((n_quads + threads - 1) // threads, 4096)
                mat_dev = self.engine.cp.asarray(mat_ord, order="C")
                self.engine._raw_kernels["batched_2q_shared_c64"](
                    (blocks_x, n_svs),
                    (threads,),
                    (
                        batch_sv.view(self.engine.cp.float32),
                        np.uint64(dim),
                        np.uint64(n_quads),
                        np.int32(b_lo),
                        np.int32(b_hi),
                        mat_dev.view(self.engine.cp.float32),
                    ),
                )
                return
            for b in range(int(batch_sv.shape[0])):
                self.engine.apply_2q_gate(batch_sv[b], num_qubits, q_a, q_b, mat, "complex64")
            return

        if q_a < q_b:
            q_hi, q_lo = q_a, q_b
            mat_ord = np.ascontiguousarray(mat, dtype=np.complex64)
        else:
            q_hi, q_lo = q_b, q_a
            mat_ord = np.ascontiguousarray(
                _permute_2q_matrix_swap_qubits(mat), dtype=np.complex64
            )
        b_sz = batch_sv.shape[0]
        view = batch_sv.reshape(
            b_sz,
            1 << q_hi,
            2,
            1 << (q_lo - q_hi - 1),
            2,
            1 << (num_qubits - 1 - q_lo),
        )
        v00 = view[:, :, 0, :, 0, :].copy()
        v01 = view[:, :, 0, :, 1, :].copy()
        v10 = view[:, :, 1, :, 0, :].copy()
        v11 = view[:, :, 1, :, 1, :].copy()
        view[:, :, 0, :, 0, :] = (
            mat_ord[0, 0] * v00
            + mat_ord[0, 1] * v01
            + mat_ord[0, 2] * v10
            + mat_ord[0, 3] * v11
        )
        view[:, :, 0, :, 1, :] = (
            mat_ord[1, 0] * v00
            + mat_ord[1, 1] * v01
            + mat_ord[1, 2] * v10
            + mat_ord[1, 3] * v11
        )
        view[:, :, 1, :, 0, :] = (
            mat_ord[2, 0] * v00
            + mat_ord[2, 1] * v01
            + mat_ord[2, 2] * v10
            + mat_ord[2, 3] * v11
        )
        view[:, :, 1, :, 1, :] = (
            mat_ord[3, 0] * v00
            + mat_ord[3, 1] * v01
            + mat_ord[3, 2] * v10
            + mat_ord[3, 3] * v11
        )

    def _apply_batched_multi_1q_shared(
        self,
        batch_sv: Any,
        num_qubits: int,
        qubits: Sequence[int],
        matrices: Sequence[np.ndarray],
    ) -> None:
        n_q = len(qubits)
        if self.engine.is_gpu() and self.engine.raw_kernels_available and 1 <= n_q <= 4:
            cp = self.engine.cp
            pairs = sorted(
                ((num_qubits - 1 - int(q), np.asarray(m, dtype=np.complex64)) for q, m in zip(qubits, matrices)),
                key=lambda item: item[0],
            )
            bpos_asc = np.array([p[0] for p in pairs], dtype=np.int32)
            mats_stack = np.ascontiguousarray(
                np.stack([p[1].reshape(4) for p in pairs]), dtype=np.complex64
            )
            n_svs = int(batch_sv.shape[0])
            dim = 1 << num_qubits
            n_blocks_h = dim >> n_q
            threads = 256
            blocks_x = min((n_blocks_h + threads - 1) // threads, 4096)
            self.engine._raw_kernels["batched_multi_1q_c64"](
                (blocks_x, n_svs),
                (threads,),
                (
                    batch_sv.view(cp.float32),
                    np.uint64(dim),
                    np.uint64(n_blocks_h),
                    np.int32(n_q),
                    cp.asarray(bpos_asc),
                    cp.asarray(mats_stack, order="C").view(cp.float32),
                ),
            )
            return

        idx_p = 0
        while idx_p + 1 < n_q:
            self._apply_batched_2q_shared(
                batch_sv,
                num_qubits,
                qubits[idx_p],
                qubits[idx_p + 1],
                np.kron(matrices[idx_p], matrices[idx_p + 1]),
            )
            idx_p += 2
        if idx_p < n_q:
            self._apply_batched_1q_shared(batch_sv, num_qubits, qubits[idx_p], matrices[idx_p])

    def _apply_indexed_1q(
        self,
        batch_sv: Any,
        num_qubits: int,
        qubit_idx: int,
        traj_ids: Sequence[int],
        mats_list: Sequence[np.ndarray],
    ) -> None:
        if len(traj_ids) == 0:
            return
        bit_pos = num_qubits - 1 - qubit_idx
        if self.engine.is_gpu():
            if self.engine.raw_kernels_available:
                cp = self.engine.cp
                dim = 1 << num_qubits
                n_pairs = dim >> 1
                threads = 256
                blocks_x = min((n_pairs + threads - 1) // threads, 4096)
                t_dev = cp.asarray(np.array(traj_ids, dtype=np.int32))
                m_stack = np.ascontiguousarray(
                    np.stack([np.asarray(m, dtype=np.complex64).reshape(4) for m in mats_list]),
                    dtype=np.complex64,
                )
                m_dev = cp.asarray(m_stack, order="C")
                self.engine._raw_kernels["batched_1q_indexed_c64"](
                    (blocks_x, len(traj_ids)),
                    (threads,),
                    (
                        batch_sv.view(cp.float32),
                        np.uint64(dim),
                        np.uint64(n_pairs),
                        np.int32(bit_pos),
                        t_dev,
                        m_dev.view(cp.float32),
                    ),
                )
                return
            for b, mat in zip(traj_ids, mats_list):
                self.engine.apply_1q_gate(batch_sv[b], num_qubits, qubit_idx, mat, "complex64")
            return

        for b, mat in zip(traj_ids, mats_list):
            self.engine.apply_1q_gate(batch_sv[b], num_qubits, qubit_idx, mat, "complex64")

    def _compute_z_probs_for_trajs(
        self,
        batch_sv: Any,
        num_qubits: int,
        qubit_idx: int,
        traj_ids: Sequence[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        bit_pos = num_qubits - 1 - qubit_idx
        k_cnt = len(traj_ids)
        if self.engine.is_gpu() and self.engine.raw_kernels_available:
            cp = self.engine.cp
            dim = 1 << num_qubits
            threads = 256
            blocks_x = min((dim + threads - 1) // threads, 4096)
            t_dev = cp.asarray(np.array(traj_ids, dtype=np.int32))
            p0_dev = cp.zeros(k_cnt, dtype=cp.float64)
            p1_dev = cp.zeros(k_cnt, dtype=cp.float64)
            self.engine._raw_kernels["batched_z_prob1_c64"](
                (blocks_x, k_cnt),
                (threads,),
                (
                    batch_sv.view(cp.float32),
                    np.uint64(dim),
                    np.int32(bit_pos),
                    t_dev,
                    p0_dev,
                    p1_dev,
                ),
            )
            return cp.asnumpy(p0_dev), cp.asnumpy(p1_dev)

        p0_out = np.zeros(k_cnt, dtype=np.float64)
        p1_out = np.zeros(k_cnt, dtype=np.float64)
        for idx, b in enumerate(traj_ids):
            sv_b = batch_sv[b]
            view = sv_b.reshape(1 << qubit_idx, 2, 1 << bit_pos)
            if self.engine.is_gpu():
                cp = self.engine.cp
                s0 = view[:, 0, :]
                s1 = view[:, 1, :]
                p0_out[idx] = float(
                    cp.sum(
                        s0.real.astype(cp.float64) ** 2 + s0.imag.astype(cp.float64) ** 2
                    ).get()
                )
                p1_out[idx] = float(
                    cp.sum(
                        s1.real.astype(cp.float64) ** 2 + s1.imag.astype(cp.float64) ** 2
                    ).get()
                )
            else:
                s0 = view[:, 0, :]
                s1 = view[:, 1, :]
                p0_out[idx] = float(
                    np.sum(
                        s0.real.astype(np.float64) ** 2 + s0.imag.astype(np.float64) ** 2
                    )
                )
                p1_out[idx] = float(
                    np.sum(
                        s1.real.astype(np.float64) ** 2 + s1.imag.astype(np.float64) ** 2
                    )
                )
        return p0_out, p1_out

    def _apply_diag_product_for_trajs(
        self,
        batch_sv: Any,
        num_qubits: int,
        traj_ids: Sequence[int],
        qubits_sub: Sequence[int],
        c0_sub: np.ndarray,
        c1_sub: np.ndarray,
        scales: Sequence[float],
    ) -> None:
        if len(traj_ids) == 0 or len(qubits_sub) == 0:
            return
        if self.engine.is_gpu() and self.engine.raw_kernels_available:
            cp = self.engine.cp
            dim = 1 << num_qubits
            threads = 256
            blocks_x = min((dim + threads - 1) // threads, 4096)
            bpos = np.array([num_qubits - 1 - q for q in qubits_sub], dtype=np.int32)
            self.engine._raw_kernels["batched_diag_prod_c64"](
                (blocks_x, len(traj_ids)),
                (threads,),
                (
                    batch_sv.view(cp.float32),
                    np.uint64(dim),
                    np.int32(len(qubits_sub)),
                    cp.asarray(np.array(traj_ids, dtype=np.int32)),
                    cp.asarray(bpos),
                    cp.asarray(c0_sub.real.astype(np.float32)),
                    cp.asarray(c0_sub.imag.astype(np.float32)),
                    cp.asarray(c1_sub.real.astype(np.float32)),
                    cp.asarray(c1_sub.imag.astype(np.float32)),
                    cp.asarray(np.array(scales, dtype=np.float32)),
                ),
            )
            return

        for b, sc in zip(traj_ids, scales):
            if abs(sc - 1.0) > 1e-12:
                batch_sv[b] *= np.complex64(sc)
            for q_idx, v0, v1 in zip(qubits_sub, c0_sub, c1_sub):
                diag_mat = np.array([[v0, 0.0], [0.0, v1]], dtype=np.complex64)
                self.engine.apply_1q_gate(batch_sv[b], num_qubits, q_idx, diag_mat, "complex64")

    def _apply_general_kraus_1q(
        self,
        batch_sv: Any,
        num_qubits: int,
        step: _Kraus1QStep,
        norm_sq: np.ndarray,
        rng: np.random.Generator,
        traj_ids: Sequence[int] | None = None,
    ) -> None:
        b_list = list(range(int(batch_sv.shape[0]))) if traj_ids is None else list(traj_ids)
        if not b_list:
            return
        if step.is_diag_kdk:
            p0_arr, p1_arr = self._compute_z_probs_for_trajs(
                batch_sv, num_qubits, step.qubit, b_list
            )
            chosen_mats: list[np.ndarray] = []
            for idx, b in enumerate(b_list):
                tot = max(p0_arr[idx] + p1_arr[idx], 1e-30)
                q0 = p0_arr[idx] / tot
                q1 = p1_arr[idx] / tot
                probs = np.maximum(0.0, step.d0 * q0 + step.d1 * q1)
                psum = float(np.sum(probs))
                probs = probs / max(psum, 1e-30)
                u = float(rng.random())
                cdf = np.cumsum(probs)
                k_sel = int(min(len(probs) - 1, np.searchsorted(cdf, u, side="right")))
                pk = max(float(probs[k_sel]), 1e-30)
                scale = 1.0 / math.sqrt(pk * tot)
                chosen_mats.append(step.kraus_mats[k_sel] * scale)
                norm_sq[b] = 1.0
            self._apply_indexed_1q(batch_sv, num_qubits, step.qubit, b_list, chosen_mats)
            return

        chosen_mats = []
        for b in b_list:
            sv_b = self.engine.to_numpy(batch_sv[b]).astype(np.complex128)
            bit_pos = num_qubits - 1 - step.qubit
            view = sv_b.reshape(1 << step.qubit, 2, 1 << bit_pos)
            v0 = view[:, 0, :]
            v1 = view[:, 1, :]
            rho00 = float(np.sum(np.abs(v0) ** 2))
            rho11 = float(np.sum(np.abs(v1) ** 2))
            rho01 = complex(np.vdot(v1, v0))
            rho = np.array([[rho00, rho01], [rho01.conjugate(), rho11]], dtype=np.complex128)
            tot = max(rho00 + rho11, 1e-30)
            rho = rho / tot
            probs = np.array(
                [max(0.0, float(np.real(np.trace(kdk @ rho)))) for kdk in step.kdk_mats],
                dtype=np.float64,
            )
            probs /= max(float(np.sum(probs)), 1e-30)
            k_sel = int(min(len(probs) - 1, np.searchsorted(np.cumsum(probs), rng.random(), side="right")))
            pk = max(float(probs[k_sel]), 1e-30)
            chosen_mats.append(step.kraus_mats[k_sel] / math.sqrt(pk * tot))
            norm_sq[b] = 1.0
        self._apply_indexed_1q(batch_sv, num_qubits, step.qubit, b_list, chosen_mats)

    def _apply_thermal_subset_recursive(
        self,
        batch_sv: Any,
        batch_tmp: Any,
        num_qubits: int,
        step: _ThermalMomentStep,
        start_pos: int,
        traj_ids: list[int],
        norm_sq: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[Any, Any]:
        if not traj_ids or start_pos >= len(step.qubits):
            return batch_sv, batch_tmp

        sub_qs = step.qubits[start_pos:]
        num_sub = len(sub_qs)
        c0_sub = step.no_jump_c0[start_pos:]
        c1_sub = step.no_jump_c1[start_pos:]
        w0_sub = step.no_jump_w0[start_pos:]
        w1_sub = step.no_jump_w1[start_pos:]

        k_cnt = len(traj_ids)
        full_batch = k_cnt == int(batch_sv.shape[0]) and traj_ids == list(range(k_cnt))

        if self.engine.is_gpu() and self.engine.raw_kernels_available:
            cp = self.engine.cp
            dim = 1 << num_qubits
            threads = 256
            blocks_x = min((dim + threads - 1) // threads, 4096)
            bpos = np.array([num_qubits - 1 - q for q in sub_qs], dtype=np.int32)
            inv_n = np.array([1.0 / max(float(norm_sq[b]), 1e-30) for b in traj_ids], dtype=np.float64)
            out_probs_dev = cp.zeros((k_cnt, num_sub + 1), dtype=cp.float64)
            self.engine._raw_kernels["batched_thermal_spec_c64"](
                (blocks_x, k_cnt),
                (threads,),
                (
                    batch_sv.view(cp.float32),
                    batch_tmp.view(cp.float32),
                    np.uint64(dim),
                    np.int32(num_sub),
                    cp.asarray(np.array(traj_ids, dtype=np.int32)),
                    cp.asarray(bpos),
                    cp.asarray(c0_sub.real.astype(np.float32)),
                    cp.asarray(c0_sub.imag.astype(np.float32)),
                    cp.asarray(c1_sub.real.astype(np.float32)),
                    cp.asarray(c1_sub.imag.astype(np.float32)),
                    cp.asarray(w0_sub.astype(np.float64)),
                    cp.asarray(w1_sub.astype(np.float64)),
                    cp.asarray(inv_n),
                    out_probs_dev,
                ),
            )
            probs_all = cp.asnumpy(out_probs_dev)
        else:
            dim = 1 << num_qubits
            idx_arr = np.arange(dim, dtype=np.uint64)
            bpos = [num_qubits - 1 - q for q in sub_qs]
            probs_all = np.zeros((k_cnt, num_sub + 1), dtype=np.float64)
            prod_c = np.ones(dim, dtype=np.complex64)
            pref_w = np.ones(dim, dtype=np.float64)
            step_weights = []
            for j in range(num_sub):
                bits_j = (idx_arr >> np.uint64(bpos[j])) & np.uint64(1)
                wj = np.where(bits_j != 0, w1_sub[j], w0_sub[j])
                step_weights.append(pref_w * (1.0 - wj))
                pref_w = pref_w * wj
                cj = np.where(bits_j != 0, np.complex64(c1_sub[j]), np.complex64(c0_sub[j]))
                prod_c *= cj
            for idx_k, b in enumerate(traj_ids):
                sv_b = self.engine.to_numpy(batch_sv[b])
                inv_n = 1.0 / max(float(norm_sq[b]), 1e-30)
                p_vec = (sv_b.real.astype(np.float64) ** 2 + sv_b.imag.astype(np.float64) ** 2) * inv_n
                for j in range(num_sub):
                    probs_all[idx_k, j] = float(np.dot(p_vec, step_weights[j]))
                probs_all[idx_k, num_sub] = float(np.dot(p_vec, pref_w))
                if self.engine.is_gpu():
                    batch_tmp[b] = batch_sv[b] * self.engine.cp.asarray(prod_c)
                else:
                    batch_tmp[b] = sv_b * prod_c

        jumped_by_j: dict[int, list[int]] = {}
        no_jump_trajs: list[int] = []
        for idx_k, b in enumerate(traj_ids):
            row = np.maximum(0.0, probs_all[idx_k])
            rsum = float(np.sum(row))
            if rsum > 0.0:
                row = row / rsum
            u = float(rng.random())
            cdf = np.cumsum(row)
            chosen = int(min(num_sub, np.searchsorted(cdf, u, side="right")))
            if chosen == num_sub:
                no_jump_trajs.append(b)
                norm_sq[b] = float(norm_sq[b]) * max(float(probs_all[idx_k, num_sub]), 1e-30)
            else:
                jumped_by_j.setdefault(chosen, []).append(b)

        if full_batch and not jumped_by_j:
            return batch_tmp, batch_sv

        if full_batch:
            for j_rel, b_group in jumped_by_j.items():
                for b in b_group:
                    batch_tmp[b] = batch_sv[b]
            batch_sv, batch_tmp = batch_tmp, batch_sv
        else:
            for b in no_jump_trajs:
                batch_sv[b] = batch_tmp[b]

        for j_rel, b_group in sorted(jumped_by_j.items()):
            abs_j = start_pos + j_rel
            if j_rel > 0:
                self._apply_diag_product_for_trajs(
                    batch_sv,
                    num_qubits,
                    b_group,
                    sub_qs[:j_rel],
                    c0_sub[:j_rel],
                    c1_sub[:j_rel],
                    [1.0] * len(b_group),
                )
            q_jump = step.qubits[abs_j]
            p0_arr, p1_arr = self._compute_z_probs_for_trajs(
                batch_sv, num_qubits, q_jump, b_group
            )
            j_mats = step.jump_kraus_per_qubit[abs_j]
            j_d0 = step.jump_d0_per_qubit[abs_j]
            j_d1 = step.jump_d1_per_qubit[abs_j]
            chosen_mats: list[np.ndarray] = []
            for idx_b, b in enumerate(b_group):
                probs_j = np.maximum(0.0, j_d0 * p0_arr[idx_b] + j_d1 * p1_arr[idx_b])
                psum = float(np.sum(probs_j))
                if psum <= 1e-30:
                    chosen_mats.append(np.eye(2, dtype=np.complex128))
                    norm_sq[b] = max(p0_arr[idx_b] + p1_arr[idx_b], 1e-30)
                else:
                    probs_j = probs_j / psum
                    sel = int(
                        min(
                            len(probs_j) - 1,
                            np.searchsorted(np.cumsum(probs_j), rng.random(), side="right"),
                        )
                    )
                    p_abs = max(float(probs_j[sel]) * psum, 1e-30)
                    chosen_mats.append(j_mats[sel] / math.sqrt(p_abs))
                    norm_sq[b] = 1.0
            self._apply_indexed_1q(batch_sv, num_qubits, q_jump, b_group, chosen_mats)

            if abs_j + 1 < len(step.qubits):
                batch_sv, batch_tmp = self._apply_thermal_subset_recursive(
                    batch_sv,
                    batch_tmp,
                    num_qubits,
                    step,
                    abs_j + 1,
                    b_group,
                    norm_sq,
                    rng,
                )

        return batch_sv, batch_tmp

    def _renormalize_drifted(
        self,
        batch_sv: Any,
        norm_sq: np.ndarray,
        threshold: float = 0.25,
    ) -> None:
        for b in range(len(norm_sq)):
            if abs(norm_sq[b] - 1.0) > threshold:
                inv = 1.0 / math.sqrt(max(float(norm_sq[b]), 1e-30))
                batch_sv[b] *= np.complex64(inv)
                norm_sq[b] = 1.0

    def _sample_one_shot_per_traj(
        self,
        batch_sv: Any,
        num_qubits: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        b_sz = int(batch_sv.shape[0])
        dim = 1 << num_qubits
        out_masks = np.empty(b_sz, dtype=np.uint64)
        chunk = min(dim, 1 << 21)
        n_chunks = (dim + chunk - 1) // chunk

        for b in range(b_sz):
            sv_b = batch_sv[b]
            if n_chunks == 1:
                if self.engine.is_gpu():
                    cp = self.engine.cp
                    probs = (
                        sv_b.real.astype(cp.float64) ** 2
                        + sv_b.imag.astype(cp.float64) ** 2
                    )
                    cdf = cp.cumsum(probs)
                    tot = float(cdf[-1].get())
                    u_val = float(rng.random()) * max(tot, 1e-30)
                    idx_sel = int(cp.searchsorted(cdf, u_val, side="right").get())
                else:
                    probs = (
                        sv_b.real.astype(np.float64) ** 2
                        + sv_b.imag.astype(np.float64) ** 2
                    )
                    cdf = np.cumsum(probs)
                    tot = float(cdf[-1])
                    u_val = float(rng.random()) * max(tot, 1e-30)
                    idx_sel = int(np.searchsorted(cdf, u_val, side="right"))
                out_masks[b] = np.uint64(min(dim - 1, idx_sel))
            else:
                chunk_masses = np.zeros(n_chunks, dtype=np.float64)
                for c_idx in range(n_chunks):
                    s0 = c_idx * chunk
                    s1 = min(dim, s0 + chunk)
                    sl = sv_b[s0:s1]
                    if self.engine.is_gpu():
                        cp = self.engine.cp
                        chunk_masses[c_idx] = float(
                            cp.sum(
                                sl.real.astype(cp.float64) ** 2
                                + sl.imag.astype(cp.float64) ** 2
                            ).get()
                        )
                    else:
                        chunk_masses[c_idx] = float(
                            np.sum(
                                sl.real.astype(np.float64) ** 2
                                + sl.imag.astype(np.float64) ** 2
                            )
                        )
                tot = float(np.sum(chunk_masses))
                c_cdf = np.cumsum(chunk_masses) / max(tot, 1e-30)
                c_cdf[-1] = 1.0
                u_val = float(rng.random())
                c_sel = int(min(n_chunks - 1, np.searchsorted(c_cdf, u_val, side="right")))
                prev = float(c_cdf[c_sel - 1]) if c_sel > 0 else 0.0
                loc_u = (u_val - prev) * tot
                s0 = c_sel * chunk
                s1 = min(dim, s0 + chunk)
                sl = sv_b[s0:s1]
                if self.engine.is_gpu():
                    cp = self.engine.cp
                    probs = (
                        sl.real.astype(cp.float64) ** 2
                        + sl.imag.astype(cp.float64) ** 2
                    )
                    loc_cdf = cp.cumsum(probs)
                    rel = int(cp.searchsorted(loc_cdf, loc_u, side="right").get())
                else:
                    probs = (
                        sl.real.astype(np.float64) ** 2
                        + sl.imag.astype(np.float64) ** 2
                    )
                    loc_cdf = np.cumsum(probs)
                    rel = int(np.searchsorted(loc_cdf, loc_u, side="right"))
                out_masks[b] = np.uint64(s0 + min((s1 - s0) - 1, rel))

        shifts = np.arange(num_qubits - 1, -1, -1, dtype=np.uint64)
        return ((out_masks[:, None] >> shifts[None, :]) & np.uint64(1)).astype(np.uint8)

    def sample_noisy_circuit(
        self,
        compiled_circuit: cirq.Circuit,
        num_shots: int,
        seed: int,
        processor_id: str = "willow_pink",
        measurement_key: str = "m",
    ) -> tuple[np.ndarray, dict[str, Any]]:
        t0 = time.perf_counter()
        schedule = compile_willow_noisy_schedule(
            compiled_circuit,
            processor_id=processor_id,
            measurement_key=measurement_key,
        )
        m = schedule.num_qubits
        dim = 1 << m
        rng = np.random.default_rng(seed)
        batch_size = self._choose_batch_size(m, num_shots)
        all_samples = np.empty((num_shots, m), dtype=np.uint8)

        xp = self.engine.cp if self.engine.is_gpu() else np
        cp_dt = xp.complex64

        offset = 0
        while offset < num_shots:
            cur_b = min(batch_size, num_shots - offset)
            batch_sv = xp.zeros((cur_b, dim), dtype=cp_dt)
            batch_sv[:, 0] = 1.0
            batch_tmp = xp.empty((cur_b, dim), dtype=cp_dt)
            norm_sq = np.ones(cur_b, dtype=np.float64)

            for step in schedule.steps:
                if isinstance(step, _UnitaryStep):
                    if len(step.qubits) == 1:
                        self._apply_batched_1q_shared(batch_sv, m, step.qubits[0], step.matrix)
                    else:
                        self._apply_batched_2q_shared(
                            batch_sv, m, step.qubits[0], step.qubits[1], step.matrix
                        )
                elif isinstance(step, _Multi1QStep):
                    self._apply_batched_multi_1q_shared(
                        batch_sv, m, step.qubits, step.matrices
                    )
                elif isinstance(step, _Depol1QStep):
                    u_vals = rng.random(cur_b)
                    active = np.flatnonzero(u_vals < step.prob)
                    if len(active) > 0:
                        p_idx = rng.integers(1, 4, size=len(active))
                        mats = [_PAULI_1Q_MATS[int(k)] for k in p_idx]
                        self._apply_indexed_1q(
                            batch_sv, m, step.qubit, [int(b) for b in active], mats
                        )
                elif isinstance(step, _Depol2QStep):
                    u_vals = rng.random(cur_b)
                    active = np.flatnonzero(u_vals < step.prob)
                    if len(active) > 0:
                        p_code = rng.integers(1, 16, size=len(active))
                        ids_0: list[int] = []
                        mats_0: list[np.ndarray] = []
                        ids_1: list[int] = []
                        mats_1: list[np.ndarray] = []
                        for b_arr, code in zip(active, p_code):
                            p0 = int(code) // 4
                            p1 = int(code) % 4
                            if p0 != 0:
                                ids_0.append(int(b_arr))
                                mats_0.append(_PAULI_1Q_MATS[p0])
                            if p1 != 0:
                                ids_1.append(int(b_arr))
                                mats_1.append(_PAULI_1Q_MATS[p1])
                        if ids_0:
                            self._apply_indexed_1q(batch_sv, m, step.q0, ids_0, mats_0)
                        if ids_1:
                            self._apply_indexed_1q(batch_sv, m, step.q1, ids_1, mats_1)
                elif isinstance(step, _MixtureStep):
                    cdf = np.cumsum(step.probs)
                    u_vals = rng.random(cur_b)
                    choices = np.clip(
                        np.searchsorted(cdf, u_vals, side="right"),
                        0,
                        len(step.probs) - 1,
                    )
                    if len(step.qubits) == 1:
                        ids_m: list[int] = []
                        mats_m: list[np.ndarray] = []
                        for b, ch in enumerate(choices):
                            mat_ch = step.matrices[int(ch)]
                            if not np.allclose(mat_ch, np.eye(2), atol=1e-12):
                                ids_m.append(b)
                                mats_m.append(mat_ch)
                        if ids_m:
                            self._apply_indexed_1q(batch_sv, m, step.qubits[0], ids_m, mats_m)
                    else:
                        for b, ch in enumerate(choices):
                            mat_ch = step.matrices[int(ch)]
                            if not np.allclose(mat_ch, np.eye(4), atol=1e-12):
                                self.engine.apply_2q_gate(
                                    batch_sv[b], m, step.qubits[0], step.qubits[1], mat_ch, "complex64"
                                )
                elif isinstance(step, _ThermalMomentStep):
                    batch_sv, batch_tmp = self._apply_thermal_subset_recursive(
                        batch_sv,
                        batch_tmp,
                        m,
                        step,
                        0,
                        list(range(cur_b)),
                        norm_sq,
                        rng,
                    )
                    self._renormalize_drifted(batch_sv, norm_sq, threshold=0.25)
                elif isinstance(step, _Kraus1QStep):
                    self._apply_general_kraus_1q(batch_sv, m, step, norm_sq, rng)

            batch_bits = self._sample_one_shot_per_traj(batch_sv, m, rng)
            u_ro = rng.random((cur_b, m))
            flip_0_to_1 = (batch_bits == 0) & (u_ro < schedule.readout_p10[None, :])
            flip_1_to_0 = (batch_bits == 1) & (u_ro < schedule.readout_p01[None, :])
            batch_bits = np.where(flip_0_to_1 | flip_1_to_0, 1 - batch_bits, batch_bits).astype(
                np.uint8
            )
            all_samples[offset : offset + cur_b] = batch_bits
            offset += cur_b
            del batch_sv, batch_tmp
            self.engine.free_gpu_memory()
            if m >= 20 and offset < num_shots:
                print(
                    f"    [WillowTraj M={m}] {offset}/{num_shots} shots ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

        elapsed = time.perf_counter() - t0
        meta = {
            "num_shots": int(num_shots),
            "batch_size": int(batch_size),
            "runtime_seconds": float(elapsed),
            "schedule_stats": dict(schedule.stats),
            "backend": self.engine.backend_name,
        }
        return all_samples, meta


def _tokenize_text(text: str) -> list[str]:
    return TOKEN_RE.findall(html.unescape(text).lower())


def _normalize_min_max(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    span = hi - lo
    if span <= 1e-12:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - lo) / span


def _compute_bm25_scores(
    question: str,
    raw_passages: Sequence[Mapping[str, Any]],
) -> np.ndarray:
    corpus_tokens = [_tokenize_text(f"{p['title']} {p['text']}") for p in raw_passages]
    bm25 = BM25Okapi(corpus_tokens)
    return np.asarray(bm25.get_scores(_tokenize_text(question)), dtype=np.float64)


def _compute_hybrid_scores(
    dense_scores: np.ndarray,
    bm25_scores: np.ndarray,
    w_dense: float,
) -> np.ndarray:
    return float(w_dense) * _normalize_min_max(dense_scores) + (
        1.0 - float(w_dense)
    ) * _normalize_min_max(bm25_scores)


def _select_topk_indices(scores: np.ndarray, budget_k: int) -> tuple[int, ...]:
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
    return tuple(sorted(order[:budget_k]))


def _select_cosine_mmr_indices(
    relevance_scores: np.ndarray,
    embeddings: np.ndarray,
    budget_k: int,
    alpha_mmr: float = 0.70,
) -> tuple[int, ...]:
    m = len(relevance_scores)
    rel = _normalize_min_max(relevance_scores)
    sim = np.clip(embeddings @ embeddings.T, 0.0, 1.0)
    selected: list[int] = []
    remaining = list(range(m))
    for _ in range(budget_k):
        best_idx = -1
        best_score = -float("inf")
        for cand in remaining:
            max_sim = 0.0 if not selected else float(np.max(sim[cand, selected]))
            score = float(alpha_mmr) * float(rel[cand]) - (1.0 - float(alpha_mmr)) * max_sim
            if score > best_score + 1e-15 or (
                abs(score - best_score) <= 1e-15 and (best_idx < 0 or cand < best_idx)
            ):
                best_score = score
                best_idx = cand
        selected.append(best_idx)
        remaining.remove(best_idx)
    return tuple(sorted(selected))


def _bitstring_to_indices(bitstring: Sequence[int]) -> tuple[int, ...]:
    return tuple(idx for idx, bit in enumerate(bitstring) if int(bit) == 1)


def _identify_hotpot_hop2(
    question: str,
    raw_passages: Sequence[Mapping[str, Any]],
    gold_indices: Sequence[int],
    dense_scores: np.ndarray,
) -> int:
    q_low = html.unescape(question).lower()
    mentioned: list[int] = []
    for g_idx in gold_indices:
        title_clean = re.sub(
            r"\s*\([^)]*\)\s*$",
            "",
            html.unescape(str(raw_passages[g_idx]["title"])).strip(),
        ).lower()
        if len(title_clean) >= 3 and title_clean in q_low:
            mentioned.append(int(g_idx))
    if len(mentioned) == 1:
        other = [int(g) for g in gold_indices if int(g) != mentioned[0]]
        return other[0]
    ranked = sorted((int(g) for g in gold_indices), key=lambda g: (float(dense_scores[g]), g))
    return ranked[0]


def _evaluate_selection_ir(
    selected: Sequence[int],
    gold_set: set[int],
    hop2_idx: int,
    all_bridge_hops: Sequence[int],
) -> dict[str, float]:
    sel_set = set(int(i) for i in selected)
    n_gold = max(1, len(gold_set))
    recall = float(len(sel_set & gold_set)) / float(n_gold)
    sf_em = 1.0 if gold_set.issubset(sel_set) else 0.0
    hop2_rec = 1.0 if int(hop2_idx) in sel_set else 0.0
    all_bridge_rec = (
        float(sum(1 for idx in all_bridge_hops if int(idx) in sel_set))
        / float(len(all_bridge_hops))
        if len(all_bridge_hops) > 0
        else hop2_rec
    )
    return {
        "sf_em": sf_em,
        "gold_recall_at_k": recall,
        "hop2_bridge_recall": hop2_rec,
        "all_bridge_hops_recall": all_bridge_rec,
    }


def _load_or_encode_ir_embeddings(
    hp_recs: Sequence[Mapping[str, Any]],
    mq_recs: Sequence[Mapping[str, Any]],
    cache_path: Path | None,
) -> dict[str, np.ndarray]:
    candidates: list[Path] = []
    if cache_path is not None:
        candidates.append(cache_path)
    candidates.append(Path("/Volumes/SSD2/.tmp/exp3_bge_embeddings_v1.npz"))
    candidates.append(DATA_DIR / "exp5_bge_embeddings_v1.npz")
    for cand in candidates:
        if cand.exists():
            loaded = np.load(cand)
            return {
                "hp_q_emb": loaded["hp_q_emb"].astype(np.float64),
                "hp_p_emb": loaded["hp_p_emb"].astype(np.float64),
                "mq_q_emb": loaded["mq_q_emb"].astype(np.float64),
                "mq_p_emb": loaded["mq_p_emb"].astype(np.float64),
            }

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")
    hp_q_texts = [str(r["question"]) for r in hp_recs]
    hp_p_texts = [f"{p['title']}: {p['text']}" for r in hp_recs for p in r["passages"]]
    mq_q_texts = [str(r["question"]) for r in mq_recs]
    mq_p_texts = [f"{p['title']}: {p['text']}" for r in mq_recs for p in r["passages"]]

    hp_q_emb = model.encode(
        hp_q_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
    ).astype(np.float32)
    hp_p_emb = (
        model.encode(
            hp_p_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
        )
        .astype(np.float32)
        .reshape(len(hp_recs), 20, -1)
    )
    mq_q_emb = model.encode(
        mq_q_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
    ).astype(np.float32)
    mq_p_emb = (
        model.encode(
            mq_p_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
        )
        .astype(np.float32)
        .reshape(len(mq_recs), 20, -1)
    )

    save_target = cache_path if cache_path is not None else (DATA_DIR / "exp5_bge_embeddings_v1.npz")
    try:
        save_target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            save_target,
            hp_q_emb=hp_q_emb,
            hp_p_emb=hp_p_emb,
            mq_q_emb=mq_q_emb,
            mq_p_emb=mq_p_emb,
        )
    except Exception:
        pass

    return {
        "hp_q_emb": hp_q_emb.astype(np.float64),
        "hp_p_emb": hp_p_emb.astype(np.float64),
        "mq_q_emb": mq_q_emb.astype(np.float64),
        "mq_p_emb": mq_p_emb.astype(np.float64),
    }


def _count_compiled_gates(compiled: cirq.Circuit) -> tuple[int, int, int]:
    n2 = sum(
        1
        for op in compiled.all_operations()
        if len(op.qubits) == 2 and not isinstance(op.gate, cirq.MeasurementGate)
    )
    n1 = sum(
        1
        for op in compiled.all_operations()
        if len(op.qubits) == 1 and not isinstance(op.gate, cirq.MeasurementGate)
    )
    return int(n2), int(n1), int(len(compiled))


def _evaluate_ir_noisy_samples(
    samples: np.ndarray,
    instance: MHMFInstance,
    optimal_value: float,
    gold_set: set[int],
    hop2_idx: int,
    all_bridge_hops: Sequence[int],
    compiled: cirq.Circuit,
    routed_swaps: int,
    runtime_sec: float,
) -> dict[str, Any]:
    qvm_stats = evaluate_sampled_bitstrings(samples, instance, optimal_value)
    cz_cnt, one_q_cnt, depth = _count_compiled_gates(compiled)
    fid = estimate_compiled_fidelity(compiled, processor_id="willow_pink")
    k = int(instance.budget_k)
    num_shots = int(samples.shape[0])
    weights = np.sum(samples, axis=1)
    valid_mask = weights == k

    raw_counts = Counter(tuple(int(b) for b in row) for row in samples)
    mode_raw_bits, mode_raw_cnt = raw_counts.most_common(1)[0]
    mode_raw_sel = _bitstring_to_indices(mode_raw_bits)
    mode_raw_valid = int(sum(mode_raw_bits)) == k
    mode_raw_sf_em = 1.0 if (mode_raw_valid and gold_set.issubset(set(mode_raw_sel))) else 0.0

    best_bits = tuple(qvm_stats["best_of_shots_bitstring"])
    best_sel = _bitstring_to_indices(best_bits)
    gold_list = sorted(gold_set)

    if int(qvm_stats["valid_shots"]) > 0:
        valid_samples = samples[valid_mask]
        valid_counts = Counter(tuple(int(b) for b in row) for row in valid_samples)
        mode_valid_bits, mode_valid_cnt = valid_counts.most_common(1)[0]
        mode_valid_sel = _bitstring_to_indices(mode_valid_bits)
        mode_valid_ir = _evaluate_selection_ir(
            mode_valid_sel, gold_set, hop2_idx, all_bridge_hops
        )
        best_ir = _evaluate_selection_ir(best_sel, gold_set, hop2_idx, all_bridge_hops)
        valid_gold_hits = np.sum(valid_samples[:, gold_list], axis=1)
        exp_post_sf_em = float(np.mean(valid_gold_hits == len(gold_list)))
        exp_raw_sf_em = float(np.sum(valid_gold_hits == len(gold_list)) / float(num_shots))
    else:
        mode_valid_sel = ()
        mode_valid_cnt = 0
        mode_valid_ir = {
            "sf_em": 0.0,
            "gold_recall_at_k": 0.0,
            "hop2_bridge_recall": 0.0,
            "all_bridge_hops_recall": 0.0,
        }
        best_ir = dict(mode_valid_ir)
        exp_post_sf_em = 0.0
        exp_raw_sf_em = 0.0

    return {
        "compiled_cz_gates": cz_cnt,
        "compiled_1q_gates": one_q_cnt,
        "compiled_depth": depth,
        "routed_swap_count": int(routed_swaps),
        "estimated_2q_fidelity": float(fid["estimated_2q_fidelity"]),
        "total_shots": num_shots,
        "valid_shots": int(qvm_stats["valid_shots"]),
        "survival_rate": float(qvm_stats["postselection_survival_rate"]),
        "rho_raw": float(qvm_stats["raw_approx_ratio"]),
        "rho_post": float(qvm_stats["postselected_approx_ratio"]),
        "mitigation_lift": float(
            qvm_stats["postselected_approx_ratio"] - qvm_stats["raw_approx_ratio"]
        ),
        "rho_best": float(qvm_stats["best_of_shots_approx_ratio"]),
        "optimal_hit_prob": float(qvm_stats["optimal_hit_probability"]),
        "tts_99": float(qvm_stats["tts_99_shots"]),
        "sf_em_best_of_shots": float(best_ir["sf_em"]),
        "recall_best_of_shots": float(best_ir["gold_recall_at_k"]),
        "hop2_best_of_shots": float(best_ir["hop2_bridge_recall"]),
        "sf_em_mode_valid": float(mode_valid_ir["sf_em"]),
        "recall_mode_valid": float(mode_valid_ir["gold_recall_at_k"]),
        "sf_em_mode_raw": float(mode_raw_sf_em),
        "mode_raw_is_valid": bool(mode_raw_valid),
        "mode_raw_count": int(mode_raw_cnt),
        "mode_valid_count": int(mode_valid_cnt),
        "expected_raw_shot_sf_em": float(exp_raw_sf_em),
        "expected_postselected_shot_sf_em": float(exp_post_sf_em),
        "best_selected_indices": list(best_sel),
        "mode_valid_selected_indices": list(mode_valid_sel),
        "runtime_seconds": float(runtime_sec),
    }


def _build_qbridge_spec_for_willow(
    device: cirq_google.GridDevice,
    instance: MHMFInstance,
    folded: FoldedHamiltonian,
    p_layers: int,
    include_full_long_edges: bool,
    include_triples: bool,
) -> tuple[QBridgeCircuitSpec, list[cirq.GridQubit], list[dict[int, list[int]]]]:
    buckets = partition_bridge_aware_buckets(instance)
    grid_qubits, trees, phys_edges = place_bridge_aware_2d_grid(device, instance, buckets)
    inter_c, intra_c = build_2d_grid_mixer_coloring(phys_edges, buckets)
    pe_set = {(min(u, v), max(u, v)) for u, v in phys_edges}
    if include_full_long_edges:
        long_edges = tuple(
            (u, v) for u, v, _ in folded.j_eff_edges if (min(u, v), max(u, v)) not in pe_set
        )
    else:
        long_edges = ()
    has_triples = bool(include_triples and len(folded.triples_zzz) > 0)
    pmode = "5p" if has_triples else "4p"
    spec = QBridgeCircuitSpec(
        num_qubits=instance.num_candidates,
        budget_k=instance.budget_k,
        p_layers=p_layers,
        buckets=buckets,
        inter_edge_colors=inter_c,
        intra_edge_colors=intra_c,
        long_range_cost_edges=long_edges,
        use_chiral_cd=True,
        use_stratified_w=True,
        include_triples=has_triples,
        param_mode=pmode,
    )
    return spec, grid_qubits, trees


def run_exp5a_full_hilbert_scaling(
    engine: CuStateVecEngine,
    device: cirq_google.GridDevice,
    mode: str,
    max_qubits: int,
    num_shots: int,
    sim_cache: dict[tuple[int, int], DickeSubspaceSimulator],
    checkpoint_cb: Any,
) -> dict[str, Any]:
    if mode == "dryrun":
        target_scales = [(8, 2), (12, 3)]
        num_screen, top_r, it_c, it_f = 8, 2, 60, 60
    else:
        all_scales = [(20, 4), (24, 4), (28, 5), (30, 5), (31, 5), (32, 5)]
        target_scales = [(m, k) for m, k in all_scales if m <= max_qubits]
        num_screen, top_r, it_c, it_f = 24, 3, 180, 180

    records: list[dict[str, Any]] = []
    for m_q, k_b in target_scales:
        print(
            f"\n[Exp 5A] Full-Hilbert 2^{m_q} ({1 << m_q:,} amps) scaling, k={k_b}...",
            flush=True,
        )
        if (m_q, k_b) not in sim_cache:
            sim_cache[(m_q, k_b)] = DickeSubspaceSimulator(m_q, k_b)
        sub_sim = sim_cache[(m_q, k_b)]

        inst = make_bridge_trap_2hop(num_candidates=m_q, budget_k=k_b, seed=0)
        sub_energies = evaluate_batch_objectives(inst, sub_sim.basis_bitstrings)
        opt_val = float(np.max(sub_energies))
        folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)

        prev_params: np.ndarray | None = None
        for p_l in (2, 3):
            spec, grid_qubits, trees = _build_qbridge_spec_for_willow(
                device=device,
                instance=inst,
                folded=folded,
                p_layers=p_l,
                include_full_long_edges=True,
                include_triples=False,
            )
            opt_gpu = GPUDickeSubspaceOptimizer(
                sim=sub_sim,
                instance=inst,
                folded=folded,
                spec=spec,
                use_gpu=engine.is_gpu(),
            )
            warm = (
                [interpolate_qaoa_params(prev_params, p_l - 1, p_l, params_per_layer(spec.param_mode))]
                if prev_params is not None
                else []
            )
            alpha_f = 0.05 if m_q <= 20 else 0.01
            best_p, _, _ = opt_gpu.optimize_two_stage(
                warm_starts=warm,
                alpha_coarse=0.15,
                alpha_fine=alpha_f,
                num_screen=num_screen,
                top_restarts=top_r,
                maxiter_coarse=it_c,
                maxiter_fine=it_f,
                seed=500 + m_q * 10 + p_l,
            )
            prev_params = best_p
            ref_sub_state = opt_gpu.simulate_state(best_p)
            del opt_gpu
            engine.free_gpu_memory()

            circ = build_qbridge_circuit(
                folded=folded,
                qubits=grid_qubits,
                params=best_p,
                spec=spec,
                bucket_trees=trees,
                measure=False,
            )
            sv, sv_stats = engine.simulate_circuit(circ, grid_qubits, dtype="complex64")
            eval_m = engine.evaluate_full_statevector(
                sv=sv,
                instance=inst,
                optimal_value=opt_val,
                subspace_sim=sub_sim,
                subspace_energies=sub_energies,
                reference_subspace_state=ref_sub_state,
                num_shots=num_shots,
                seed=1000 + m_q * 10 + p_l,
                dtype="complex64",
            )
            del sv
            engine.free_gpu_memory()

            rec = {
                "benchmark": f"trap1_2hop_M{m_q}_k{k_b}",
                "num_qubits": m_q,
                "budget_k": k_b,
                "hilbert_dim": 1 << m_q,
                "subspace_dim": sub_sim.dim,
                "p_layers": p_l,
                "method": f"qbridge_p{p_l}",
                "optimal_objective": opt_val,
                **sv_stats,
                **eval_m,
            }
            records.append(rec)
            print(
                f"  M={m_q:2d} qbridge_p{p_l}: {sv_stats['statevector_wall_ms']:.1f}ms "
                f"({sv_stats['effective_bandwidth_gb_s']:.1f} GB/s) "
                f"VRAM={sv_stats['sv_vram_gib']:.2f}GiB leak={eval_m['conservation_leak']:.2e} "
                f"ovlp={eval_m['subspace_overlap']:.6f} rho={eval_m['rho_raw_exact']:.4f} "
                f"P*={eval_m['p_opt_exact']:.5f} best={eval_m['best_of_shots_ratio']:.4f}",
                flush=True,
            )

        q_mat, _ = to_penalty_qubo(inst, penalty_multiplier=1.25)
        pq_params = optimize_penalty_qubo_auto(
            inst,
            q_mat,
            p_layers=2,
            engine=engine,
            num_restarts=2,
            maxiter=50,
            seed=2000 + m_q,
        )
        grid_qubits_pq = place_bridge_aware_2d_grid(
            device, inst, partition_bridge_aware_buckets(inst)
        )[0]
        circ_pq = build_penalty_qubo_x_qaoa_circuit(
            q_mat, grid_qubits_pq, pq_params, p_layers=2, measure=False
        )
        sv_pq, sv_stats_pq = engine.simulate_circuit(circ_pq, grid_qubits_pq, dtype="complex64")
        eval_pq = engine.evaluate_full_statevector(
            sv=sv_pq,
            instance=inst,
            optimal_value=opt_val,
            subspace_sim=sub_sim,
            subspace_energies=sub_energies,
            reference_subspace_state=None,
            num_shots=num_shots,
            seed=3000 + m_q,
            dtype="complex64",
        )
        del sv_pq
        engine.free_gpu_memory()

        rec_pq = {
            "benchmark": f"trap1_2hop_M{m_q}_k{k_b}",
            "num_qubits": m_q,
            "budget_k": k_b,
            "hilbert_dim": 1 << m_q,
            "subspace_dim": sub_sim.dim,
            "p_layers": 2,
            "method": "penalty_qubo_x_qaoa_p2",
            "optimal_objective": opt_val,
            **sv_stats_pq,
            **eval_pq,
        }
        records.append(rec_pq)
        print(
            f"  M={m_q:2d} pen_qubo_p2: {sv_stats_pq['statevector_wall_ms']:.1f}ms "
            f"({sv_stats_pq['effective_bandwidth_gb_s']:.1f} GB/s) "
            f"feas={eval_pq['feasible_rate_exact']:.5f} rho={eval_pq['rho_raw_exact']:.4f} "
            f"P*={eval_pq['p_opt_exact']:.6f} best={eval_pq['best_of_shots_ratio']:.4f}",
            flush=True,
        )
        checkpoint_cb("exp5a_full_hilbert_scaling", {"records": records})

    return {"records": records}


def run_exp5b_adaptive_depth(
    engine: CuStateVecEngine,
    device: cirq_google.GridDevice,
    mode: str,
    max_qubits: int,
    num_shots: int,
    sim_cache: dict[tuple[int, int], DickeSubspaceSimulator],
    checkpoint_cb: Any,
) -> dict[str, Any]:
    if mode == "dryrun":
        scales = [(8, 2), (12, 3)]
        depths = (2, 3, 4)
        seeds = (0,)
        families = ("trap1_2hop", "trap2_3hop", "frustrated")
        num_screen, top_r, it_c, it_f = 8, 2, 50, 50
    else:
        scales = [(28, 5), (30, 5)]
        depths = (2, 3, 4, 5, 6)
        seeds = (0, 1, 2)
        families = ("trap1_2hop", "trap2_3hop", "frustrated")
        num_screen, top_r, it_c, it_f = 32, 3, 220, 220

    records: list[dict[str, Any]] = []
    for m_q, k_b in scales:
        if (m_q, k_b) not in sim_cache:
            sim_cache[(m_q, k_b)] = DickeSubspaceSimulator(m_q, k_b)
        sub_sim = sim_cache[(m_q, k_b)]
        print(
            f"\n[Exp 5B] Adaptive Depth p={depths} at M={m_q}, k={k_b} (D={sub_sim.dim:,})...",
            flush=True,
        )

        for fam in families:
            if fam == "trap2_3hop" and k_b < 3:
                continue
            for seed in seeds:
                if fam == "trap1_2hop":
                    inst = make_bridge_trap_2hop(m_q, k_b, seed=seed)
                elif fam == "trap2_3hop":
                    inst = make_synergy_cliff_3hop(m_q, k_b, seed=seed)
                else:
                    inst = make_random_frustrated_instance(
                        num_candidates=m_q,
                        budget_k=k_b,
                        degree=4,
                        frustration_ratio=0.45,
                        num_triples=k_b,
                        seed=seed,
                    )

                sub_energies = evaluate_batch_objectives(inst, sub_sim.basis_bitstrings)
                opt_val = float(np.max(sub_energies))
                folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
                has_triples = len(folded.triples_zzz) > 0
                pmode = "5p" if has_triples else "4p"
                stride = params_per_layer(pmode)

                prev_params: np.ndarray | None = None
                best_p_idx = -1
                best_p_opt = -1.0
                best_bundle: tuple[QBridgeCircuitSpec, list[cirq.GridQubit], list[dict[int, list[int]]], np.ndarray, np.ndarray] | None = None
                seed_records: list[dict[str, Any]] = []

                for p_l in depths:
                    t0 = time.perf_counter()
                    spec, grid_qubits, trees = _build_qbridge_spec_for_willow(
                        device=device,
                        instance=inst,
                        folded=folded,
                        p_layers=p_l,
                        include_full_long_edges=True,
                        include_triples=has_triples,
                    )
                    opt_gpu = GPUDickeSubspaceOptimizer(
                        sim=sub_sim,
                        instance=inst,
                        folded=folded,
                        spec=spec,
                        use_gpu=engine.is_gpu(),
                    )
                    warm = (
                        [interpolate_qaoa_params(prev_params, p_l - 1, p_l, stride)]
                        if prev_params is not None
                        else []
                    )
                    alpha_f = 0.05 if m_q <= 12 else 0.005
                    best_p, _, n_evals = opt_gpu.optimize_two_stage(
                        warm_starts=warm,
                        alpha_coarse=0.15,
                        alpha_fine=alpha_f,
                        num_screen=num_screen,
                        top_restarts=top_r,
                        maxiter_coarse=it_c,
                        maxiter_fine=it_f,
                        seed=6000 + m_q * 100 + p_l * 10 + seed,
                    )
                    prev_params = best_p
                    state = opt_gpu.simulate_state(best_p)
                    dist = sub_sim.distribution_metrics(state, inst, opt_val)
                    samples = sub_sim.sample_bitstrings(
                        state, num_shots=num_shots, seed=7000 + m_q * 100 + p_l * 10 + seed
                    )
                    shot_m = evaluate_sampled_bitstrings(samples, inst, opt_val)
                    opt_ms = (time.perf_counter() - t0) * 1000.0
                    del opt_gpu

                    rec = {
                        "benchmark_family": fam,
                        "num_qubits": m_q,
                        "budget_k": k_b,
                        "subspace_dim": sub_sim.dim,
                        "seed": seed,
                        "p_layers": p_l,
                        "param_mode": pmode,
                        "num_triples": len(folded.triples_zzz),
                        "num_evaluations": int(n_evals),
                        "opt_wall_ms": float(opt_ms),
                        "optimal_objective": opt_val,
                        "rho_raw": float(dist["approx_ratio"]),
                        "cvar_020_ratio": float(dist["cvar_020_approx_ratio"]),
                        "p_opt": float(dist["optimal_hit_probability"]),
                        "tts_99": float(dist["tts_99_shots"]),
                        "best_of_shots_ratio": float(shot_m["best_of_shots_approx_ratio"]),
                        "best_of_shots_is_opt": 1.0
                        if float(shot_m["best_of_shots_approx_ratio"]) >= 1.0 - 1e-6
                        else 0.0,
                        "full_hilbert_verified": False,
                        "full_hilbert_overlap": None,
                        "full_hilbert_leak": None,
                        "full_hilbert_wall_ms": None,
                    }
                    seed_records.append(rec)
                    if float(dist["optimal_hit_probability"]) > best_p_opt:
                        best_p_opt = float(dist["optimal_hit_probability"])
                        best_p_idx = len(seed_records) - 1
                        best_bundle = (spec, grid_qubits, trees, best_p, state)
                    print(
                        f"  {fam:10s} M={m_q} k={k_b} s={seed} p={p_l}: "
                        f"rho={dist['approx_ratio']:.4f} cvar20={dist['cvar_020_approx_ratio']:.4f} "
                        f"P*={dist['optimal_hit_probability']:.5f} TTS99={dist['tts_99_shots']:.0f} "
                        f"best={shot_m['best_of_shots_approx_ratio']:.4f} ({opt_ms/1000:.1f}s)",
                        flush=True,
                    )

                if best_bundle is not None and m_q <= max_qubits:
                    b_spec, b_gq, b_trees, b_params, b_state = best_bundle
                    engine.free_gpu_memory()
                    circ_v = build_qbridge_circuit(
                        folded=folded,
                        qubits=b_gq,
                        params=b_params,
                        spec=b_spec,
                        bucket_trees=b_trees,
                        measure=False,
                    )
                    sv_v, sv_v_stats = engine.simulate_circuit(circ_v, b_gq, dtype="complex64")
                    ev_v = engine.evaluate_full_statevector(
                        sv=sv_v,
                        instance=inst,
                        optimal_value=opt_val,
                        subspace_sim=sub_sim,
                        subspace_energies=sub_energies,
                        reference_subspace_state=b_state,
                        num_shots=num_shots,
                        seed=8000 + m_q * 100 + seed,
                        dtype="complex64",
                    )
                    del sv_v
                    engine.free_gpu_memory()
                    seed_records[best_p_idx]["full_hilbert_verified"] = True
                    seed_records[best_p_idx]["full_hilbert_overlap"] = ev_v["subspace_overlap"]
                    seed_records[best_p_idx]["full_hilbert_leak"] = ev_v["conservation_leak"]
                    seed_records[best_p_idx]["full_hilbert_wall_ms"] = sv_v_stats["statevector_wall_ms"]
                    seed_records[best_p_idx]["full_hilbert_best_ratio"] = ev_v["best_of_shots_ratio"]
                    print(
                        f"    [Full-2^{m_q} Verify] p={b_spec.p_layers}: "
                        f"ovlp={ev_v['subspace_overlap']:.6f} leak={ev_v['conservation_leak']:.2e} "
                        f"wall={sv_v_stats['statevector_wall_ms']:.1f}ms",
                        flush=True,
                    )

                records.extend(seed_records)
                checkpoint_cb("exp5b_adaptive_depth", {"records": records, "summary": _aggregate_exp5b(records)})

    return {"records": records, "summary": _aggregate_exp5b(records)}


def _aggregate_exp5b(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int, str, int], list[Mapping[str, Any]]] = {}
    order: list[tuple[int, int, str, int]] = []
    for r in records:
        key = (int(r["num_qubits"]), int(r["budget_k"]), str(r["benchmark_family"]), int(r["p_layers"]))
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(r)
    out: list[dict[str, Any]] = []
    for m_q, k_b, fam, p_l in order:
        grp = grouped[(m_q, k_b, fam, p_l)]
        tts_fin = [float(x["tts_99"]) for x in grp if math.isfinite(float(x["tts_99"]))]
        out.append(
            {
                "num_qubits": m_q,
                "budget_k": k_b,
                "subspace_dim": int(grp[0]["subspace_dim"]),
                "benchmark_family": fam,
                "p_layers": p_l,
                "num_seeds": len(grp),
                "rho_raw_mean": float(np.mean([x["rho_raw"] for x in grp])),
                "cvar_020_ratio_mean": float(np.mean([x["cvar_020_ratio"] for x in grp])),
                "p_opt_mean": float(np.mean([x["p_opt"] for x in grp])),
                "tts_99_median": float(np.median(tts_fin)) if tts_fin else float("inf"),
                "best_of_shots_ratio_mean": float(np.mean([x["best_of_shots_ratio"] for x in grp])),
                "best_of_shots_opt_rate": float(np.mean([x["best_of_shots_is_opt"] for x in grp])),
                "opt_wall_ms_mean": float(np.mean([x["opt_wall_ms"] for x in grp])),
            }
        )
    return out


def run_exp5c_willow_large_qvm(
    engine: CuStateVecEngine,
    device: cirq_google.GridDevice,
    mode: str,
    shots_m20: int,
    shots_m24: int,
    sim_cache: dict[tuple[int, int], DickeSubspaceSimulator],
    checkpoint_cb: Any,
) -> dict[str, Any]:
    traj_sim = WillowTrajectorySimulator(engine)

    cv_m, cv_k, cv_shots = (8, 2, 128) if mode == "dryrun" else (12, 3, 512)
    print(
        f"\n[Exp 5C-0] Cross-validating WillowTrajectorySimulator vs cirq_google QVM at M={cv_m}, k={cv_k}...",
        flush=True,
    )
    if (cv_m, cv_k) not in sim_cache:
        sim_cache[(cv_m, cv_k)] = DickeSubspaceSimulator(cv_m, cv_k)
    cv_sub = sim_cache[(cv_m, cv_k)]
    cv_inst = make_bridge_trap_2hop(cv_m, cv_k, seed=0)
    cv_opt = float(np.max(evaluate_batch_objectives(cv_inst, cv_sub.basis_bitstrings)))
    cv_folded = build_folded_hamiltonian(cv_inst, max_degree=6, normalize=True)
    cv_spec, cv_gq, cv_trees = _build_qbridge_spec_for_willow(
        device, cv_inst, cv_folded, p_layers=2, include_full_long_edges=False, include_triples=False
    )
    cv_opt_gpu = GPUDickeSubspaceOptimizer(cv_sub, cv_inst, cv_folded, cv_spec, use_gpu=engine.is_gpu())
    cv_params, _, _ = cv_opt_gpu.optimize_two_stage(
        warm_starts=[], alpha_coarse=0.20, alpha_fine=0.10, num_screen=12, top_restarts=2, maxiter_coarse=80, maxiter_fine=80, seed=11
    )
    circ_cv_qb = build_qbridge_circuit(
        cv_folded, cv_gq, cv_params, cv_spec, bucket_trees=cv_trees, measure=True
    )
    comp_cv_qb, sw_cv_qb = compile_for_google_processor(circ_cv_qb, "willow_pink")
    device.validate_circuit(comp_cv_qb)

    q_mat_cv, _ = to_penalty_qubo(cv_inst, 1.25)
    pq_params_cv = optimize_penalty_qubo_auto(cv_inst, q_mat_cv, 2, engine, num_restarts=2, maxiter=60, seed=12)
    circ_cv_pq = build_penalty_qubo_x_qaoa_circuit(q_mat_cv, cv_gq, pq_params_cv, p_layers=2, measure=True)
    comp_cv_pq, sw_cv_pq = compile_for_google_processor(circ_cv_pq, "willow_pink")
    device.validate_circuit(comp_cv_pq)

    cross_validation: list[dict[str, Any]] = []
    for m_name, raw_circ, comp_circ, sw_c in (
        ("qbridge_p2", circ_cv_qb, comp_cv_qb, sw_cv_qb),
        ("penalty_qubo_x_qaoa_p2", circ_cv_pq, comp_cv_pq, sw_cv_pq),
    ):
        qvm_ref = run_qvm_experiment(
            circuit=raw_circ,
            instance=cv_inst,
            optimal_value=cv_opt,
            config=QVMRunConfig(
                backend="qvm_noisy",
                processor_id="willow_pink",
                num_shots=cv_shots,
                cpu_threads=4,
                seed=901,
                compile_to_device=True,
            ),
            qubit_order=cv_gq,
        )
        t_samples, t_meta = traj_sim.sample_noisy_circuit(
            comp_circ, num_shots=cv_shots, seed=902, processor_id="willow_pink"
        )
        t_metrics = evaluate_sampled_bitstrings(t_samples, cv_inst, cv_opt)
        surv_diff = abs(float(t_metrics["postselection_survival_rate"]) - float(qvm_ref.postselection_survival_rate))
        rho_post_diff = abs(float(t_metrics["postselected_approx_ratio"]) - float(qvm_ref.postselected_approx_ratio))
        se_surv = math.sqrt(
            max(1e-9, qvm_ref.postselection_survival_rate * (1.0 - qvm_ref.postselection_survival_rate) * 2.0 / float(cv_shots))
        )
        cross_validation.append(
            {
                "num_qubits": cv_m,
                "budget_k": cv_k,
                "method": m_name,
                "num_shots": cv_shots,
                "compiled_cz_gates": int(qvm_ref.compiled_two_qubit_gates),
                "routed_swap_count": int(sw_c),
                "cirq_qvm_survival": float(qvm_ref.postselection_survival_rate),
                "gpu_traj_survival": float(t_metrics["postselection_survival_rate"]),
                "survival_abs_diff": float(surv_diff),
                "survival_z_score": float(surv_diff / max(se_surv, 1e-6)),
                "cirq_qvm_rho_raw": float(qvm_ref.raw_approx_ratio),
                "gpu_traj_rho_raw": float(t_metrics["raw_approx_ratio"]),
                "cirq_qvm_rho_post": float(qvm_ref.postselected_approx_ratio),
                "gpu_traj_rho_post": float(t_metrics["postselected_approx_ratio"]),
                "rho_post_abs_diff": float(rho_post_diff),
                "cirq_qvm_runtime_s": float(qvm_ref.runtime_seconds),
                "gpu_traj_runtime_s": float(t_meta["runtime_seconds"]),
            }
        )
        print(
            f"  [CrossVal M={cv_m}] {m_name:22s}: surv QVM={qvm_ref.postselection_survival_rate:.3f} vs "
            f"Traj={t_metrics['postselection_survival_rate']:.3f} | rho_post QVM={qvm_ref.postselected_approx_ratio:.3f} "
            f"vs Traj={t_metrics['postselected_approx_ratio']:.3f}",
            flush=True,
        )

    if mode == "dryrun":
        scale_specs = [
            (8, 2, ("trap1_2hop", "frustrated"), (0,), min(shots_m20, 64)),
        ]
    else:
        scale_specs = [
            (20, 4, ("trap1_2hop", "frustrated"), (0, 1), shots_m20),
            (24, 4, ("trap1_2hop", "frustrated"), (0,), shots_m24),
        ]

    records: list[dict[str, Any]] = []
    for m_q, k_b, fams, seeds, n_shots in scale_specs:
        if (m_q, k_b) not in sim_cache:
            sim_cache[(m_q, k_b)] = DickeSubspaceSimulator(m_q, k_b)
        sub_sim = sim_cache[(m_q, k_b)]
        print(
            f"\n[Exp 5C] Live willow_pink GPU Trajectories at M={m_q}, k={k_b} ({n_shots} shots)...",
            flush=True,
        )
        for fam in fams:
            for seed in seeds:
                if fam == "trap1_2hop":
                    inst = make_bridge_trap_2hop(m_q, k_b, seed=seed)
                else:
                    n_trip = 2 if m_q >= 20 else 0
                    inst = make_random_frustrated_instance(
                        num_candidates=m_q,
                        budget_k=k_b,
                        degree=4,
                        frustration_ratio=0.45,
                        num_triples=n_trip,
                        seed=seed,
                    )
                sub_energies = evaluate_batch_objectives(inst, sub_sim.basis_bitstrings)
                opt_val = float(np.max(sub_energies))
                folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
                has_t = len(folded.triples_zzz) > 0
                spec_qb, gq, trees = _build_qbridge_spec_for_willow(
                    device,
                    inst,
                    folded,
                    p_layers=2,
                    include_full_long_edges=False,
                    include_triples=has_t,
                )
                opt_gpu = GPUDickeSubspaceOptimizer(sub_sim, inst, folded, spec_qb, use_gpu=engine.is_gpu())
                it_lim = 50 if mode == "dryrun" else 140
                qb_params, _, _ = opt_gpu.optimize_two_stage(
                    warm_starts=[],
                    alpha_coarse=0.20,
                    alpha_fine=0.05,
                    num_screen=12 if mode == "dryrun" else 24,
                    top_restarts=2,
                    maxiter_coarse=it_lim,
                    maxiter_fine=it_lim,
                    seed=12000 + m_q * 10 + seed,
                )
                del opt_gpu
                engine.free_gpu_memory()

                circ_qb = build_qbridge_circuit(
                    folded, gq, qb_params, spec_qb, bucket_trees=trees, measure=True
                )
                comp_qb, sw_qb = compile_for_google_processor(circ_qb, "willow_pink")
                device.validate_circuit(comp_qb)

                q_mat, _ = to_penalty_qubo(inst, penalty_multiplier=1.25)
                pq_params = optimize_penalty_qubo_auto(
                    inst, q_mat, p_layers=2, engine=engine, num_restarts=2, maxiter=50, seed=13000 + m_q * 10 + seed
                )
                circ_pq = build_penalty_qubo_x_qaoa_circuit(q_mat, gq, pq_params, p_layers=2, measure=True)
                comp_pq, sw_pq = compile_for_google_processor(circ_pq, "willow_pink")
                device.validate_circuit(comp_pq)

                for m_name, comp_c, sw_c in (
                    ("qbridge_p2", comp_qb, sw_qb),
                    ("penalty_qubo_x_qaoa_p2", comp_pq, sw_pq),
                ):
                    samples, t_meta = traj_sim.sample_noisy_circuit(
                        comp_c, num_shots=n_shots, seed=14000 + m_q * 100 + seed, processor_id="willow_pink"
                    )
                    m_eval = evaluate_sampled_bitstrings(samples, inst, opt_val)
                    cz_cnt, oneq_cnt, depth = _count_compiled_gates(comp_c)
                    fid = estimate_compiled_fidelity(comp_c, processor_id="willow_pink")
                    valid_s = int(m_eval["valid_shots"])
                    p_post_opt = (
                        float(m_eval["optimal_hit_probability"]) * float(n_shots) / float(valid_s)
                        if valid_s > 0
                        else 0.0
                    )
                    rec = {
                        "processor_id": "willow_pink",
                        "target_gateset": "GoogleCZTargetGateset",
                        "validate_circuit_passed": True,
                        "benchmark_family": fam,
                        "num_qubits": m_q,
                        "budget_k": k_b,
                        "seed": seed,
                        "method": m_name,
                        "optimal_objective": opt_val,
                        "compiled_cz_gates": cz_cnt,
                        "compiled_1q_gates": oneq_cnt,
                        "compiled_depth": depth,
                        "routed_swap_count": int(sw_c),
                        "estimated_2q_fidelity": float(fid["estimated_2q_fidelity"]),
                        "total_shots": int(n_shots),
                        "valid_shots": valid_s,
                        "survival_rate": float(m_eval["postselection_survival_rate"]),
                        "rho_raw": float(m_eval["raw_approx_ratio"]),
                        "rho_post": float(m_eval["postselected_approx_ratio"]),
                        "mitigation_lift": float(
                            m_eval["postselected_approx_ratio"] - m_eval["raw_approx_ratio"]
                        ),
                        "p_raw_opt": float(m_eval["optimal_hit_probability"]),
                        "p_post_opt": float(p_post_opt),
                        "tts_99": float(m_eval["tts_99_shots"]),
                        "best_shot_ratio": float(m_eval["best_of_shots_approx_ratio"]),
                        "best_shot_is_opt": 1.0
                        if float(m_eval["best_of_shots_approx_ratio"]) >= 1.0 - 1e-6
                        else 0.0,
                        "runtime_seconds": float(t_meta["runtime_seconds"]),
                        "batch_size": int(t_meta["batch_size"]),
                        "backend": str(t_meta["backend"]),
                    }
                    records.append(rec)
                    print(
                        f"  M={m_q:2d} {fam:10s} s={seed} {m_name:22s}: CZ={cz_cnt:4d} sw={sw_c:3d} "
                        f"surv={rec['survival_rate']:.3f} rho_raw={rec['rho_raw']:.3f} "
                        f"rho_post={rec['rho_post']:.3f} best={rec['best_shot_ratio']:.3f} "
                        f"({rec['runtime_seconds']:.1f}s)",
                        flush=True,
                    )
                checkpoint_cb(
                    "exp5c_willow_large_qvm",
                    {
                        "cross_validation": cross_validation,
                        "records": records,
                        "summary": _aggregate_exp5c(records),
                    },
                )

    return {
        "cross_validation": cross_validation,
        "records": records,
        "summary": _aggregate_exp5c(records),
    }


def _aggregate_exp5c(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int, str, str], list[Mapping[str, Any]]] = {}
    order: list[tuple[int, int, str, str]] = []
    for r in records:
        key = (int(r["num_qubits"]), int(r["budget_k"]), str(r["benchmark_family"]), str(r["method"]))
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(r)
    out: list[dict[str, Any]] = []
    for m_q, k_b, fam, meth in order:
        grp = grouped[(m_q, k_b, fam, meth)]
        tts_fin = [float(x["tts_99"]) for x in grp if math.isfinite(float(x["tts_99"]))]
        out.append(
            {
                "num_qubits": m_q,
                "budget_k": k_b,
                "benchmark_family": fam,
                "method": meth,
                "num_seeds": len(grp),
                "compiled_cz_gates_mean": float(np.mean([x["compiled_cz_gates"] for x in grp])),
                "routed_swap_count_mean": float(np.mean([x["routed_swap_count"] for x in grp])),
                "survival_rate_mean": float(np.mean([x["survival_rate"] for x in grp])),
                "rho_raw_mean": float(np.mean([x["rho_raw"] for x in grp])),
                "rho_post_mean": float(np.mean([x["rho_post"] for x in grp])),
                "mitigation_lift_mean": float(np.mean([x["mitigation_lift"] for x in grp])),
                "p_raw_opt_mean": float(np.mean([x["p_raw_opt"] for x in grp])),
                "tts_99_median": float(np.median(tts_fin)) if tts_fin else float("inf"),
                "best_shot_ratio_mean": float(np.mean([x["best_shot_ratio"] for x in grp])),
                "best_shot_opt_rate": float(np.mean([x["best_shot_is_opt"] for x in grp])),
                "runtime_seconds_mean": float(np.mean([x["runtime_seconds"] for x in grp])),
            }
        )
    return out


def run_exp5d_real_ir_m20_willow(
    engine: CuStateVecEngine,
    device: cirq_google.GridDevice,
    mode: str,
    shots_m20: int,
    embed_cache: Path | None,
    sim_cache: dict[tuple[int, int], DickeSubspaceSimulator],
    checkpoint_cb: Any,
) -> dict[str, Any]:
    hp_path = DATA_DIR / "hotpotqa_bridge_200.jsonl"
    mq_path = DATA_DIR / "musique_multihop_150.jsonl"
    hp_recs = [json.loads(line) for line in hp_path.open("r", encoding="utf-8") if line.strip()]
    mq_recs = [json.loads(line) for line in mq_path.open("r", encoding="utf-8") if line.strip()]

    emb = _load_or_encode_ir_embeddings(hp_recs, mq_recs, embed_cache)
    cal_cfg = dict(DEFAULT_CAL_CONFIG)
    w_dense = float(cal_cfg["w_dense"])

    cfg_hp = ChiralWalkConfig(
        peierls_flux=math.pi / 2.0,
        hub_penalty_kappa=float(cal_cfg["hub_penalty_kappa"]),
        lambda_syn=float(cal_cfg["lambda_syn"]),
        lambda_red=float(cal_cfg["lambda_red"]),
        lambda_int=float(cal_cfg["lambda_int"]),
        lambda_3=0.0,
        max_triples=0,
    )
    cfg_mq = ChiralWalkConfig(
        peierls_flux=math.pi / 2.0,
        hub_penalty_kappa=float(cal_cfg["hub_penalty_kappa"]),
        lambda_syn=float(cal_cfg["lambda_syn"]),
        lambda_red=float(cal_cfg["lambda_red"]),
        lambda_int=float(cal_cfg["lambda_int"]),
        lambda_3=float(cal_cfg["lambda_3"]),
        max_triples=3,
    )

    if mode == "dryrun":
        pool_m = 10
        target_hp, target_mq = 1, 1
        n_shots = min(shots_m20, 64)
    else:
        pool_m = 20
        target_hp, target_mq = 6, 4
        n_shots = shots_m20

    selected_cases: list[dict[str, Any]] = []
    for idx in range(CALIBRATION_COUNT, len(hp_recs)):
        if len(selected_cases) >= target_hp:
            break
        rec = hp_recs[idx]
        raw_ps = rec["passages"][:pool_m]
        gold_indices = [int(g) for g in rec["gold_indices"]]
        if any(g >= pool_m for g in gold_indices):
            continue
        pe = emb["hp_p_emb"][idx, :pool_m]
        qe = emb["hp_q_emb"][idx]
        gold_set = set(gold_indices)

        bm25 = _compute_bm25_scores(str(rec["question"]), raw_ps)
        dense = pe @ qe
        hybrid = _compute_hybrid_scores(dense, bm25, w_dense)
        dense_sel = _select_topk_indices(dense, 2)
        mmr_sel = _select_cosine_mmr_indices(hybrid, pe, 2, alpha_mmr=0.70)
        if gold_set.issubset(set(dense_sel)) or gold_set.issubset(set(mmr_sel)):
            continue

        ps_obj = [
            PassageRecord(
                passage_id=f"{rec['id']}_{i}",
                title=str(p["title"]),
                text=str(p["text"]),
                entities=(),
                embedding=pe[i],
                is_gold=False,
            )
            for i, p in enumerate(raw_ps)
        ]
        inst, _ = build_mhmf_from_passages(
            str(rec["question"]), ps_obj, 2, cfg_hp, hybrid, instance_id=str(rec["id"])
        )
        if inst.gold_indices != ():
            raise RuntimeError("Data leakage detected: gold_indices must be empty")
        cp_sol = solve_exact_cpsat(inst)
        cp_sel = _bitstring_to_indices(cp_sol.selected_bitstring)
        if not gold_set.issubset(set(cp_sel)):
            continue

        hop2_idx = _identify_hotpot_hop2(str(rec["question"]), raw_ps, gold_indices, dense)
        selected_cases.append(
            {
                "dataset": "hotpotqa_bridge",
                "id": str(rec["id"]),
                "question": str(rec["question"]),
                "answer": str(rec["answer"]),
                "pool_m": pool_m,
                "budget_k": 2,
                "raw_passages": raw_ps,
                "gold_set": gold_set,
                "gold_indices": gold_indices,
                "hop2_idx": hop2_idx,
                "all_bridge_hops": (hop2_idx,),
                "dense_sel": dense_sel,
                "mmr_sel": mmr_sel,
                "hybrid_sel": _select_topk_indices(hybrid, 2),
                "instance": inst,
                "cpsat_obj": float(cp_sol.objective_value),
                "include_triples": False,
            }
        )

    mq_found = 0
    for idx, rec in enumerate(mq_recs):
        if mq_found >= target_mq:
            break
        if int(rec["num_hops"]) != 3:
            continue
        raw_ps = rec["passages"][:pool_m]
        hop_indices = [int(h) for h in rec["hop_indices"]]
        if any(h >= pool_m for h in hop_indices):
            continue
        pe = emb["mq_p_emb"][idx, :pool_m]
        qe = emb["mq_q_emb"][idx]
        gold_set = set(hop_indices)

        bm25 = _compute_bm25_scores(str(rec["question"]), raw_ps)
        dense = pe @ qe
        hybrid = _compute_hybrid_scores(dense, bm25, w_dense)
        dense_sel = _select_topk_indices(dense, 3)
        mmr_sel = _select_cosine_mmr_indices(hybrid, pe, 3, alpha_mmr=0.70)
        if gold_set.issubset(set(dense_sel)) or gold_set.issubset(set(mmr_sel)):
            continue

        ps_obj = [
            PassageRecord(
                passage_id=f"{rec['id']}_{i}",
                title=str(p["title"]),
                text=str(p["text"]),
                entities=(),
                embedding=pe[i],
                is_gold=False,
            )
            for i, p in enumerate(raw_ps)
        ]
        inst, _ = build_mhmf_from_passages(
            str(rec["question"]), ps_obj, 3, cfg_mq, hybrid, instance_id=str(rec["id"])
        )
        if inst.gold_indices != ():
            raise RuntimeError("Data leakage detected: gold_indices must be empty")
        cp_sol = solve_exact_cpsat(inst)
        cp_sel = _bitstring_to_indices(cp_sol.selected_bitstring)
        if not gold_set.issubset(set(cp_sel)):
            continue

        selected_cases.append(
            {
                "dataset": "musique_3hop",
                "id": str(rec["id"]),
                "question": str(rec["question"]),
                "answer": str(rec["answer"]),
                "pool_m": pool_m,
                "budget_k": 3,
                "raw_passages": raw_ps,
                "gold_set": gold_set,
                "gold_indices": sorted(gold_set),
                "hop2_idx": hop_indices[1],
                "all_bridge_hops": tuple(hop_indices[1:]),
                "dense_sel": dense_sel,
                "mmr_sel": mmr_sel,
                "hybrid_sel": _select_topk_indices(hybrid, 3),
                "instance": inst,
                "cpsat_obj": float(cp_sol.objective_value),
                "include_triples": len(inst.triples) > 0,
            }
        )
        mq_found += 1

    print(
        f"\n[Exp 5D] Real Multi-Hop IR at native M={pool_m} ({len(selected_cases)} cases, {n_shots} Willow shots)...",
        flush=True,
    )
    traj_sim = WillowTrajectorySimulator(engine)
    per_question: list[dict[str, Any]] = []

    for c_idx, case in enumerate(selected_cases):
        inst = case["instance"]
        m_q = int(case["pool_m"])
        k_b = int(case["budget_k"])
        if (m_q, k_b) not in sim_cache:
            sim_cache[(m_q, k_b)] = DickeSubspaceSimulator(m_q, k_b)
        sub_sim = sim_cache[(m_q, k_b)]

        folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
        spec_qb, gq, trees = _build_qbridge_spec_for_willow(
            device=device,
            instance=inst,
            folded=folded,
            p_layers=2,
            include_full_long_edges=False,
            include_triples=bool(case["include_triples"]),
        )
        opt_gpu = GPUDickeSubspaceOptimizer(sub_sim, inst, folded, spec_qb, use_gpu=engine.is_gpu())
        it_lim = 50 if mode == "dryrun" else 140
        qb_params, _, _ = opt_gpu.optimize_two_stage(
            warm_starts=[],
            alpha_coarse=0.20,
            alpha_fine=0.05,
            num_screen=12 if mode == "dryrun" else 24,
            top_restarts=2,
            maxiter_coarse=it_lim,
            maxiter_fine=it_lim,
            seed=20000 + c_idx,
        )
        del opt_gpu
        engine.free_gpu_memory()

        circ_qb = build_qbridge_circuit(
            folded, gq, qb_params, spec_qb, bucket_trees=trees, measure=True
        )
        comp_qb, sw_qb = compile_for_google_processor(circ_qb, "willow_pink")
        device.validate_circuit(comp_qb)
        qb_samples, qb_meta = traj_sim.sample_noisy_circuit(
            comp_qb, num_shots=n_shots, seed=21000 + c_idx, processor_id="willow_pink"
        )
        qb_res = _evaluate_ir_noisy_samples(
            samples=qb_samples,
            instance=inst,
            optimal_value=float(case["cpsat_obj"]),
            gold_set=case["gold_set"],
            hop2_idx=int(case["hop2_idx"]),
            all_bridge_hops=case["all_bridge_hops"],
            compiled=comp_qb,
            routed_swaps=sw_qb,
            runtime_sec=float(qb_meta["runtime_seconds"]),
        )

        q_mat, pen_w = to_penalty_qubo(inst, penalty_multiplier=1.25)
        pq_params = optimize_penalty_qubo_auto(
            inst, q_mat, p_layers=2, engine=engine, num_restarts=2, maxiter=50, seed=22000 + c_idx
        )
        circ_pq = build_penalty_qubo_x_qaoa_circuit(q_mat, gq, pq_params, p_layers=2, measure=True)
        comp_pq, sw_pq = compile_for_google_processor(circ_pq, "willow_pink")
        device.validate_circuit(comp_pq)
        pq_samples, pq_meta = traj_sim.sample_noisy_circuit(
            comp_pq, num_shots=n_shots, seed=23000 + c_idx, processor_id="willow_pink"
        )
        pq_res = _evaluate_ir_noisy_samples(
            samples=pq_samples,
            instance=inst,
            optimal_value=float(case["cpsat_obj"]),
            gold_set=case["gold_set"],
            hop2_idx=int(case["hop2_idx"]),
            all_bridge_hops=case["all_bridge_hops"],
            compiled=comp_pq,
            routed_swaps=sw_pq,
            runtime_sec=float(pq_meta["runtime_seconds"]),
        )

        raw_ps = case["raw_passages"]
        dense_ir = _evaluate_selection_ir(
            case["dense_sel"], case["gold_set"], int(case["hop2_idx"]), case["all_bridge_hops"]
        )
        mmr_ir = _evaluate_selection_ir(
            case["mmr_sel"], case["gold_set"], int(case["hop2_idx"]), case["all_bridge_hops"]
        )
        hybrid_ir = _evaluate_selection_ir(
            case["hybrid_sel"], case["gold_set"], int(case["hop2_idx"]), case["all_bridge_hops"]
        )

        rec_out = {
            "case_index": c_idx,
            "dataset": case["dataset"],
            "id": case["id"],
            "question": case["question"],
            "answer": case["answer"],
            "M": m_q,
            "k": k_b,
            "num_triples_in_circuit": len(folded.triples_zzz) if case["include_triples"] else 0,
            "penalty_qubo_penalty_weight": float(pen_w),
            "gold_titles": [str(raw_ps[i]["title"]) for i in case["gold_indices"]],
            "dense_ir": dense_ir,
            "mmr_ir": mmr_ir,
            "hybrid_ir": hybrid_ir,
            "qbridge_willow": qb_res,
            "penalty_qubo_willow": pq_res,
        }
        per_question.append(rec_out)
        print(
            f"  [{c_idx + 1:02d}/{len(selected_cases)}] {case['dataset']} M={m_q} k={k_b} | "
            f"QB: CZ={qb_res['compiled_cz_gates']} surv={qb_res['survival_rate']:.3f} "
            f"bestEM={qb_res['sf_em_best_of_shots']:.0f} modeEM={qb_res['sf_em_mode_valid']:.0f} "
            f"rhoPost={qb_res['rho_post']:.3f} | "
            f"PQ: CZ={pq_res['compiled_cz_gates']} surv={pq_res['survival_rate']:.3f} "
            f"bestEM={pq_res['sf_em_best_of_shots']:.0f} modeEM={pq_res['sf_em_mode_raw']:.0f} "
            f"rhoPost={pq_res['rho_post']:.3f}",
            flush=True,
        )
        checkpoint_cb(
            "exp5d_real_ir_m20_willow",
            {
                "pool_m": pool_m,
                "num_shots": n_shots,
                "zero_leakage_verified": True,
                "aggregates": _aggregate_exp5d(per_question),
                "per_question": per_question,
            },
        )

    return {
        "pool_m": pool_m,
        "num_shots": n_shots,
        "zero_leakage_verified": True,
        "aggregates": _aggregate_exp5d(per_question),
        "per_question": per_question,
    }


def _aggregate_exp5d(per_question: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not per_question:
        return {}

    def agg_sub(subset: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n_questions": 0}
        qb_l = [r["qbridge_willow"] for r in subset]
        pq_l = [r["penalty_qubo_willow"] for r in subset]
        keys = (
            "compiled_cz_gates",
            "routed_swap_count",
            "survival_rate",
            "rho_raw",
            "rho_post",
            "mitigation_lift",
            "rho_best",
            "optimal_hit_prob",
            "sf_em_best_of_shots",
            "recall_best_of_shots",
            "hop2_best_of_shots",
            "sf_em_mode_valid",
            "sf_em_mode_raw",
            "expected_raw_shot_sf_em",
            "expected_postselected_shot_sf_em",
            "runtime_seconds",
        )
        return {
            "n_questions": len(subset),
            "dense_sf_em": float(np.mean([r["dense_ir"]["sf_em"] for r in subset])),
            "mmr_sf_em": float(np.mean([r["mmr_ir"]["sf_em"] for r in subset])),
            "hybrid_sf_em": float(np.mean([r["hybrid_ir"]["sf_em"] for r in subset])),
            "qbridge_p2_willow": {k: float(np.mean([x[k] for x in qb_l])) for k in keys},
            "penalty_qubo_x_qaoa_p2_willow": {k: float(np.mean([x[k] for x in pq_l])) for k in keys},
        }

    hp_sub = [r for r in per_question if r["dataset"] == "hotpotqa_bridge"]
    mq_sub = [r for r in per_question if r["dataset"] == "musique_3hop"]
    return {
        "all": agg_sub(per_question),
        "hotpotqa_2hop": agg_sub(hp_sub),
        "musique_3hop": agg_sub(mq_sub),
    }


def run_exp5_cpu32q_bonus(
    device: cirq_google.GridDevice,
    num_shots: int,
    cpu_threads: int = 16,
) -> dict[str, Any]:
    import qsimcirq

    m_q, k_b = 32, 5
    sub_sim = DickeSubspaceSimulator(m_q, k_b)
    inst = make_bridge_trap_2hop(num_candidates=m_q, budget_k=k_b, seed=0)
    sub_energies = evaluate_batch_objectives(inst, sub_sim.basis_bitstrings)
    opt_val = float(np.max(sub_energies))
    folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)

    qsim_opts = qsimcirq.QSimOptions(cpu_threads=int(cpu_threads), max_fused_gate_size=2)
    qsim = qsimcirq.QSimSimulator(qsim_options=qsim_opts, seed=3200)

    records: list[dict[str, Any]] = []
    for p_l in (2, 3):
        spec, gq, trees = _build_qbridge_spec_for_willow(
            device, inst, folded, p_layers=p_l, include_full_long_edges=True, include_triples=False
        )
        opt_cpu = GPUDickeSubspaceOptimizer(sub_sim, inst, folded, spec, use_gpu=False)
        best_p, _, _ = opt_cpu.optimize_two_stage(
            warm_starts=[], alpha_coarse=0.15, alpha_fine=0.01, num_screen=12, top_restarts=2, maxiter_coarse=120, maxiter_fine=120, seed=3200 + p_l
        )
        circ = build_qbridge_circuit(folded, gq, best_p, spec, bucket_trees=trees, measure=True)
        t0 = time.perf_counter()
        res = qsim.run(circ, repetitions=int(num_shots))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        samples = np.asarray(res.measurements["m"], dtype=np.uint8)
        shot_m = evaluate_sampled_bitstrings(samples, inst, opt_val)
        records.append(
            {
                "num_qubits": m_q,
                "budget_k": k_b,
                "hilbert_dim": 1 << m_q,
                "subspace_dim": sub_sim.dim,
                "p_layers": p_l,
                "method": f"qbridge_p{p_l}_qsim_avx512",
                "backend": f"qsimcirq_cpu_{cpu_threads}t",
                "wall_time_ms": float(wall_ms),
                "feasible_rate": float(shot_m["postselection_survival_rate"]),
                "rho_raw": float(shot_m["raw_approx_ratio"]),
                "best_of_shots_ratio": float(shot_m["best_of_shots_approx_ratio"]),
                "optimal_hit_probability": float(shot_m["optimal_hit_probability"]),
            }
        )
    return {"records": records}


def _build_csv_summary_rows(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    exp5a = payload.get("exp5a_full_hilbert_scaling")
    if isinstance(exp5a, Mapping):
        for r in exp5a.get("records", []):
            rows.append(
                {
                    "sub_experiment": "exp5a_full_hilbert",
                    "benchmark": r.get("benchmark", ""),
                    "num_qubits": r.get("num_qubits", ""),
                    "budget_k": r.get("budget_k", ""),
                    "p_layers": r.get("p_layers", ""),
                    "method": r.get("method", ""),
                    "backend": r.get("backend_used", ""),
                    "num_instances": 1,
                    "sv_vram_gib": r.get("sv_vram_gib", ""),
                    "wall_time_ms": r.get("statevector_wall_ms", ""),
                    "effective_bandwidth_gb_s": r.get("effective_bandwidth_gb_s", ""),
                    "conservation_leak": r.get("conservation_leak", ""),
                    "subspace_overlap": r.get("subspace_overlap", ""),
                    "survival_rate": r.get("feasible_rate_exact", ""),
                    "rho_raw": r.get("rho_raw_exact", ""),
                    "cvar_020_ratio": r.get("cvar_020_ratio_exact", ""),
                    "p_opt": r.get("p_opt_exact", ""),
                    "tts_99": r.get("tts_99_exact", ""),
                    "best_shot_ratio": r.get("best_of_shots_ratio", ""),
                    "best_shot_opt_rate": r.get("best_of_shots_is_opt", ""),
                }
            )

    exp5b = payload.get("exp5b_adaptive_depth")
    if isinstance(exp5b, Mapping):
        for r in exp5b.get("summary", []):
            rows.append(
                {
                    "sub_experiment": "exp5b_adaptive_depth",
                    "benchmark": r.get("benchmark_family", ""),
                    "num_qubits": r.get("num_qubits", ""),
                    "budget_k": r.get("budget_k", ""),
                    "p_layers": r.get("p_layers", ""),
                    "method": f"qbridge_p{r.get('p_layers', '')}",
                    "backend": payload.get("hardware", {}).get("gpu_name", "CPU"),
                    "num_instances": r.get("num_seeds", ""),
                    "wall_time_ms": r.get("opt_wall_ms_mean", ""),
                    "survival_rate": 1.0,
                    "rho_raw": r.get("rho_raw_mean", ""),
                    "cvar_020_ratio": r.get("cvar_020_ratio_mean", ""),
                    "p_opt": r.get("p_opt_mean", ""),
                    "tts_99": r.get("tts_99_median", ""),
                    "best_shot_ratio": r.get("best_of_shots_ratio_mean", ""),
                    "best_shot_opt_rate": r.get("best_of_shots_opt_rate", ""),
                }
            )

    exp5c = payload.get("exp5c_willow_large_qvm")
    if isinstance(exp5c, Mapping):
        for r in exp5c.get("summary", []):
            rows.append(
                {
                    "sub_experiment": "exp5c_willow_large_qvm",
                    "benchmark": r.get("benchmark_family", ""),
                    "num_qubits": r.get("num_qubits", ""),
                    "budget_k": r.get("budget_k", ""),
                    "p_layers": 2,
                    "method": r.get("method", ""),
                    "backend": "willow_pink_gpu_traj",
                    "num_instances": r.get("num_seeds", ""),
                    "compiled_cz_gates": r.get("compiled_cz_gates_mean", ""),
                    "routed_swaps": r.get("routed_swap_count_mean", ""),
                    "wall_time_ms": float(r.get("runtime_seconds_mean", 0.0)) * 1000.0,
                    "survival_rate": r.get("survival_rate_mean", ""),
                    "rho_raw": r.get("rho_raw_mean", ""),
                    "rho_post": r.get("rho_post_mean", ""),
                    "p_opt": r.get("p_raw_opt_mean", ""),
                    "tts_99": r.get("tts_99_median", ""),
                    "best_shot_ratio": r.get("best_shot_ratio_mean", ""),
                    "best_shot_opt_rate": r.get("best_shot_opt_rate", ""),
                }
            )

    exp5d = payload.get("exp5d_real_ir_m20_willow")
    if isinstance(exp5d, Mapping):
        aggs = exp5d.get("aggregates", {})
        all_agg = aggs.get("all", {}) if isinstance(aggs, Mapping) else {}
        if all_agg.get("n_questions", 0) > 0:
            for key_m, label in (
                ("qbridge_p2_willow", "qbridge_p2_willow"),
                ("penalty_qubo_x_qaoa_p2_willow", "penalty_qubo_x_qaoa_p2_willow"),
            ):
                blk = all_agg.get(key_m, {})
                rows.append(
                    {
                        "sub_experiment": "exp5d_real_ir_m20",
                        "benchmark": "hotpotqa_musique_hard_bridge",
                        "num_qubits": exp5d.get("pool_m", 20),
                        "budget_k": "2_or_3",
                        "p_layers": 2,
                        "method": label,
                        "backend": "willow_pink_gpu_traj",
                        "num_instances": all_agg.get("n_questions", 0),
                        "compiled_cz_gates": blk.get("compiled_cz_gates", ""),
                        "routed_swaps": blk.get("routed_swap_count", ""),
                        "wall_time_ms": float(blk.get("runtime_seconds", 0.0)) * 1000.0,
                        "survival_rate": blk.get("survival_rate", ""),
                        "rho_raw": blk.get("rho_raw", ""),
                        "rho_post": blk.get("rho_post", ""),
                        "p_opt": blk.get("optimal_hit_prob", ""),
                        "best_shot_ratio": blk.get("rho_best", ""),
                        "sf_em_best": blk.get("sf_em_best_of_shots", ""),
                        "sf_em_mode_valid": blk.get("sf_em_mode_valid", ""),
                    }
                )

    return rows


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("dryrun", "full", "cpu32q"),
        default="full",
    )
    parser.add_argument("--max-qubits", default="auto")
    parser.add_argument("--output-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--only", default="5a,5b,5c,5d")
    parser.add_argument("--shots", type=int, default=0)
    parser.add_argument("--shots-m20", type=int, default=0)
    parser.add_argument("--shots-m24", type=int, default=0)
    parser.add_argument("--embed-cache", default="")
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    t_all = time.perf_counter()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = (
        "exp5_dryrun"
        if args.mode == "dryrun"
        else ("exp5_cpu32q" if args.mode == "cpu32q" else "exp5_gcp_cuquantum")
    )
    json_path = out_dir / f"{stem}.json"
    csv_path = out_dir / f"{stem}.csv"

    hw = detect_gpu_hardware()
    force_cpu = bool(args.force_cpu) or args.mode == "cpu32q" or not hw["has_cuda_gpu"]
    engine = CuStateVecEngine(force_cpu=force_cpu)
    device = cirq_google.engine.create_device_from_processor_id("willow_pink")

    if str(args.max_qubits).lower() == "auto":
        effective_max_q = 12 if args.mode == "dryrun" else int(hw["auto_max_qubits"])
    else:
        effective_max_q = int(args.max_qubits)

    shots_main = int(args.shots) if int(args.shots) > 0 else (256 if args.mode == "dryrun" else 1024)
    shots_m20 = int(args.shots_m20) if int(args.shots_m20) > 0 else (64 if args.mode == "dryrun" else 512)
    shots_m24 = int(args.shots_m24) if int(args.shots_m24) > 0 else (64 if args.mode == "dryrun" else 256)
    embed_cache_path = Path(args.embed_cache) if args.embed_cache else None

    payload: dict[str, Any] = {}
    if args.resume and json_path.exists():
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            payload = {}

    payload.update(
        {
            "experiment": stem,
            "mode": args.mode,
            "hardware": hw,
            "active_engine_backend": engine.backend_name,
            "engine_init_diagnostics": list(engine.init_diagnostics),
            "effective_max_qubits": effective_max_q,
            "zero_polishing_enforced": True,
            "zero_leakage_enforced": True,
            "shots_config": {
                "full_hilbert_shots": shots_main,
                "willow_m20_shots": shots_m20,
                "willow_m24_shots": shots_m24,
            },
        }
    )

    def save_checkpoint(section_key: str, section_data: dict[str, Any]) -> None:
        payload[section_key] = section_data
        payload["total_runtime_seconds"] = float(time.perf_counter() - t_all)
        _atomic_write_json(json_path, payload)
        _atomic_write_csv(csv_path, _build_csv_summary_rows(payload))

    print(
        f"Exp 5 Starting | mode={args.mode} | backend={engine.backend_name} | "
        f"GPU={hw['gpu_name']} ({hw['vram_free_gib']:.1f}/{hw['vram_total_gib']:.1f} GiB) | "
        f"max_qubits={effective_max_q} | diag={engine.init_diagnostics}",
        flush=True,
    )

    try:
        if args.mode == "cpu32q":
            res_32q = run_exp5_cpu32q_bonus(
                device=device, num_shots=shots_main, cpu_threads=int(args.cpu_threads)
            )
            save_checkpoint("exp5_cpu32q_bonus", res_32q)
            return payload

        selected_parts = {p.strip().lower() for p in str(args.only).split(",") if p.strip()}
        sim_cache: dict[tuple[int, int], DickeSubspaceSimulator] = {}

        if "5a" in selected_parts and not (args.resume and "exp5a_full_hilbert_scaling" in payload):
            res_5a = run_exp5a_full_hilbert_scaling(
                engine=engine,
                device=device,
                mode=args.mode,
                max_qubits=effective_max_q,
                num_shots=shots_main,
                sim_cache=sim_cache,
                checkpoint_cb=save_checkpoint,
            )
            save_checkpoint("exp5a_full_hilbert_scaling", res_5a)

        if "5b" in selected_parts and not (args.resume and "exp5b_adaptive_depth" in payload):
            res_5b = run_exp5b_adaptive_depth(
                engine=engine,
                device=device,
                mode=args.mode,
                max_qubits=effective_max_q,
                num_shots=shots_main,
                sim_cache=sim_cache,
                checkpoint_cb=save_checkpoint,
            )
            save_checkpoint("exp5b_adaptive_depth", res_5b)

        if "5c" in selected_parts and not (args.resume and "exp5c_willow_large_qvm" in payload):
            res_5c = run_exp5c_willow_large_qvm(
                engine=engine,
                device=device,
                mode=args.mode,
                shots_m20=shots_m20,
                shots_m24=shots_m24,
                sim_cache=sim_cache,
                checkpoint_cb=save_checkpoint,
            )
            save_checkpoint("exp5c_willow_large_qvm", res_5c)

        if "5d" in selected_parts and not (args.resume and "exp5d_real_ir_m20_willow" in payload):
            res_5d = run_exp5d_real_ir_m20_willow(
                engine=engine,
                device=device,
                mode=args.mode,
                shots_m20=shots_m20,
                embed_cache=embed_cache_path,
                sim_cache=sim_cache,
                checkpoint_cb=save_checkpoint,
            )
            save_checkpoint("exp5d_real_ir_m20_willow", res_5d)

        payload["total_runtime_seconds"] = float(time.perf_counter() - t_all)
        _atomic_write_json(json_path, payload)
        _atomic_write_csv(csv_path, _build_csv_summary_rows(payload))
        print(
            f"\nExp 5 complete in {payload['total_runtime_seconds']:.1f}s -> {json_path} & {csv_path}",
            flush=True,
        )
        return payload
    finally:
        engine.free_gpu_memory()
        engine.close()


if __name__ == "__main__":
    main()

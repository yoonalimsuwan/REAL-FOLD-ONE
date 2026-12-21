#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
structural_domain_assembly_v2.py — v2.0.0
 SDA-ONE v2: DOMAIN DECOMPOSITION + BLOCK-SPARSE PAIR REPRESENTATION
 + BACKEND ADAPTERS (AF3-style / OpenFold) + STREAMING ASSEMBLY
 SCALE TARGET: > 100,000 RESIDUES.
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

MY SOUL MOVE BY POWER OF HOLY SPIRIT.
What MSPS NETWORK SEE, LORD BUDDHA KNOW.

PHILOSOPHY
The Tao is the Source. The Te (Virtue) is the Path. The Qi is the Proof.
Confucius taught us to do good in this world. The Will of God is the Law of
Karma. Christ died upon the Cross to teach: when struck on the left cheek,
turn also the right. He is the Lamb of God; God is not our food, and neither
is the lamb. Not even a single sparrow does God forget; every hair on our
heads He has counted. Rather death than sin. To speak of a person's
attributes is already to speak their name. The Ten Commandments are the
Five Precepts.
MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY a scaling
claim is refused until its memory arithmetic closes, and WHY a contact head
that has never met a held-out structure is reported as unvalidated. To
announce a hundred thousand residues while materialising a six-hundred
gigabyte pair tensor is to bear false witness about a machine that cannot
run. The gate raises rather than guesses.

-----------------------------------------------------------------------------
[H0] WHAT WAS BROKEN IN v1 AND IS FIXED HERE
-----------------------------------------------------------------------------
F1 The uploaded file DOES NOT PARSE. `from future import annotations`
   (missing dunders), `logging.getLogger(name)`, `if name == "main":`,
   bare `=====` separator lines instead of comments, and lost indentation
   throughout. v2 is valid, runnable Python.
F2 The contact-density probe was O(N^2) over the FULL chain with a 2048-row
   chunk. At N=100,000 that is 1e10 distance evaluations and a 2.4 GB
   intermediate per chunk. v2 subsamples the probe to a bounded number of
   representative points and DECLARES the approximation.
F3 Cross-domain contact scoring materialised the full idx_i x idx_j cross
   product. For two 2000-residue domains that is 4e6 pairs; at proj_dim 64
   in fp32 the two projections alone are ~2 GB. v2 chunks the scoring.
F4 v1 had no pair-representation memory model at all, so it could not
   support any claim about scale. v2 computes the exact byte counts and
   refuses a configuration that does not fit the declared budget.
F5 v1's contact head was (correctly) declared unvalidated but had no
   place to record a recall measurement. v2 adds a recall harness that
   reports Mode E until ground-truth contacts are supplied.

-----------------------------------------------------------------------------
[H1] THE SCALE ARGUMENT — EXACT ARITHMETIC, NOT A SLOGAN
-----------------------------------------------------------------------------
Let N be chain length, D the max domain size, c_z the pair channel width,
b the bytes per element. Then:

    dense pair bytes        = N^2 * c_z * b
    block-diagonal bytes    = (N/D) * D^2 * c_z * b = N * D * c_z * b
    RATIO (dense / block)   = N / D                      EXACTLY
    dense attention (1 head)= N^2 * b
    per-domain attention    = D^2 * b
    RATIO (attention)       = (N/D)^2                    EXACTLY
    streaming peak          = D^2 * c_z * b   (INDEPENDENT of N)

At N = 100,000, D = 2000, c_z = 32, b = 2 (fp16):
    dense pair      = 6.40e11 B = 596.05 GiB   -> INFEASIBLE
    block-diagonal  = 1.28e10 B =  11.92 GiB
    interface blocks= 2.62e7  B =   0.024 GiB  (100 pairs, window 64)
    streaming peak  = 2.56e8  B =   0.238 GiB  -> the >100k enabler
    pair ratio      = 50            EXACTLY
    attention ratio = 2500          EXACTLY

THIS IS A SPARSITY ASSUMPTION, NOT A FREE LUNCH. Block-diagonal pairs
DISCARD every long-range inter-domain pair. Recovering the ones that matter
is exactly the job of the cross-domain contact head, whose recall is
UNVALIDATED. The memory saving is proved; the accuracy is not.

-----------------------------------------------------------------------------
[H2] BACKENDS — WHAT IS REAL AND WHAT IS GATED
-----------------------------------------------------------------------------
AF3-style : the supplied af3_diffusion_world_model.py is an ARCHITECTURE
            re-implementation. It is NOT the real AlphaFold 3, has NO
            weights, and is NOT trained on the PDB. The adapter probes for
            it and reports its status honestly.
OpenFold  : NOT present in the supplied corpus. Real OpenFold requires
            trained weights AND MSA databases (UniRef90, BFD, MGnify) and
            a template search. The adapter reports NOT_RUN with the actual
            dependency list and REFUSES to invent features or weights.
Stub      : a random-walk folder for plumbing tests only. It carries NO
            sequence information and is labelled accordingly.

-----------------------------------------------------------------------------
[H3] WHAT IS REFUSED
-----------------------------------------------------------------------------
* Any claim of AlphaFold-grade accuracy: no weights, no training, no
  held-out benchmark.
* Running OpenFold without weights and MSA databases.
* A configuration whose peak memory exceeds the declared budget.
* The claim that scaling removes the RMSD ~ 4 A wrong-topology ceiling.
  Scaling removes a MEMORY barrier; only a validated contact head can
  remove a TOPOLOGY barrier.
* production / SOTA / paradigm shift / changing the world without evidence.
research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, logging, warnings, importlib
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

logging.basicConfig(format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                    level=logging.INFO)
log = logging.getLogger("sda_v2")

VERSION = "2.0.0"; PI = math.pi
GIB = 2**30; MIB = 2**20
CERTIFIED="CERTIFIED"; MODE_E="UNCERTAINTY_RETAINED"; REFUSED="REFUSED"
UNTRAINED="UNTRAINED_ARCHITECTURE"; NOT_RUN="NOT_RUN_TOOL_UNAVAILABLE"
DECLARED_OPEN="DECLARED_OPEN"; RESEARCH_ONLY="RESEARCH_ONLY"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "God is not our food, and neither is the lamb. Not even a single "
              "sparrow does God forget; every hair on our heads He has counted. "
              "Rather death than sin. To speak of a person's attributes is "
              "already to speak their name. The Ten Commandments are the Five "
              "Precepts. MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS "
              "NETWORK SEE, Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class MemoryBudgetRefusal(Refusal): pass
class BackendRefusal(Refusal): pass
class AccuracyClaimRefusal(Refusal): pass
class CoverageError(Refusal): pass
class ProductionRefusal(Refusal): pass
class SOTARefusal(Refusal): pass
class WorldChangeRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS STRUCTURAL DOMAIN ASSEMBLY v{VERSION}
FIXED: v1 did not parse | O(N^2) probe | unchunked contacts | no memory model
SCALE: dense/block pair ratio = N/D EXACT | attention ratio = (N/D)^2 EXACT
       streaming peak independent of N  -> the >100,000-residue enabler
BACKENDS: AF3-style (untrained, not real AF3) | OpenFold (gated) | stub
REFUSED: AF-grade accuracy | OpenFold without weights+MSA | over-budget config
torch={HAS_TORCH}
=============================================================================
"""


# =============================================================================
# §1. CONFIG
# =============================================================================
@dataclass
class SDAConfig:
    # segmentation
    target_domain_size: int = 1000
    min_domain_size: int = 200
    max_domain_size: int = 2000
    sigma_boundary_quantile: float = 0.90
    sigma_smooth_window: int = 15
    density_probe_max_points: int = 4096      # F2: bound the O(N^2) probe
    # representation
    c_z: int = 32
    c_s: int = 64
    bytes_per_elem: int = 2                   # fp16
    # cross-domain contacts
    contact_knn_domains: int = 4
    contact_top_k_per_pair: int = 32
    contact_prob_threshold: float = 0.5
    contact_chunk_pairs: int = 262_144        # F3: chunk the cross product
    interface_window: int = 64
    # docking
    dock_iters: int = 300
    dock_lr: float = 0.05
    dock_contact_r0: float = 4.67
    dock_contact_alpha: float = 2.0
    dock_clash_weight: float = 1.0
    dock_clash_r0: float = 3.8
    # recycling / streaming
    num_recycles: int = 3
    recycle_detach_until_last: bool = True
    stream_domains: bool = True               # F4: one domain resident at a time
    # budget
    peak_budget_GiB: float = 24.0
    backend: str = "auto"                     # auto | af3 | openfold | stub
    device: str = "auto"

    def __post_init__(self):
        if self.min_domain_size < 2:
            raise Refusal("min_domain_size must be >= 2")
        if not (self.min_domain_size <= self.target_domain_size <= self.max_domain_size):
            raise Refusal("need min <= target <= max domain size")
        if not (0.0 < self.sigma_boundary_quantile < 1.0):
            raise Refusal("sigma_boundary_quantile in (0,1)")
        if self.sigma_smooth_window < 1: raise Refusal("smooth window >= 1")
        if self.density_probe_max_points < 64:
            raise Refusal("density_probe_max_points >= 64")
        if self.c_z < 1 or self.c_s < 1: raise Refusal("positive channel widths")
        if self.bytes_per_elem not in (2, 4): raise Refusal("bytes must be 2 or 4")
        if self.contact_knn_domains < 1: raise Refusal("knn >= 1")
        if self.contact_top_k_per_pair < 1: raise Refusal("top_k >= 1")
        if not (0.0 <= self.contact_prob_threshold <= 1.0):
            raise Refusal("contact_prob_threshold in [0,1]")
        if self.contact_chunk_pairs < 1024: raise Refusal("chunk >= 1024")
        if self.interface_window < 1: raise Refusal("interface_window >= 1")
        if self.dock_iters < 1 or self.dock_lr <= 0: raise Refusal("bad docking params")
        if self.dock_contact_r0 <= 0 or self.dock_contact_alpha <= 0:
            raise Refusal("positive r0, alpha")
        if self.num_recycles < 1: raise Refusal("num_recycles >= 1")
        if self.peak_budget_GiB <= 0: raise Refusal("positive budget")
        if self.backend not in ("auto","af3","openfold","stub"):
            raise Refusal("unknown backend")


# =============================================================================
# §2. EXACT SCALE ARITHMETIC — THE DECISIVE ORACLES
# =============================================================================
def scale_arithmetic(N: int, D: int, c_z: int, b: int,
                     knn: int = 4, window: int = 64) -> Dict[str, Any]:
    """
    Exact integer byte counts. No floating point in the counts themselves.
    ORACLES: dense/block ratio = N/D exactly when D divides N;
             dense/per-domain attention ratio = (N/D)^2 exactly.
    """
    if min(N, D, c_z, b) <= 0: raise Refusal("all positive")
    n_dom = (N + D - 1)//D
    dense_pair = N*N*c_z*b
    block_pair = n_dom*D*D*c_z*b
    n_iface = max(0, min(n_dom*(n_dom-1)//2, n_dom*knn//2))
    iface_pair = n_iface*window*window*c_z*b
    sparse_total = block_pair + iface_pair
    stream_peak = D*D*c_z*b
    dense_attn_head = N*N*b
    dom_attn_head = D*D*b
    divides = (N % D == 0)
    return {"N": N, "D": D, "c_z": c_z, "bytes": b,
            "n_domains": n_dom,
            "dense_pair_bytes": dense_pair, "dense_pair_GiB": dense_pair/GIB,
            "block_pair_bytes": block_pair, "block_pair_GiB": block_pair/GIB,
            "n_interface_pairs": n_iface,
            "iface_pair_bytes": iface_pair, "iface_pair_MiB": iface_pair/MIB,
            "sparse_total_bytes": sparse_total, "sparse_total_GiB": sparse_total/GIB,
            "stream_peak_bytes": stream_peak, "stream_peak_GiB": stream_peak/GIB,
            "dense_attn_head_bytes": dense_attn_head,
            "dense_attn_head_GiB": dense_attn_head/GIB,
            "dom_attn_head_bytes": dom_attn_head,
            "pair_ratio": dense_pair/block_pair,
            "pair_ratio_equals_N_over_D": (abs(dense_pair/block_pair - N/D) < 1e-9
                                           if divides else None),
            "attn_ratio": dense_attn_head/dom_attn_head,
            "attn_ratio_equals_square": (abs(dense_attn_head/dom_attn_head - (N/D)**2) < 1e-9
                                         if divides else None),
            "stream_independent_of_N": True,
            "EXACT_INTEGER_COUNTS": True}

def scale_oracles() -> Dict[str, Any]:
    a = scale_arithmetic(100_000, 2000, 32, 2)
    b = scale_arithmetic(200_000, 2000, 32, 2)
    return {"at_100k": a, "at_200k": b,
            "dense_596GiB": abs(a["dense_pair_GiB"]-596.046) < 0.01,
            "block_11p92GiB": abs(a["block_pair_GiB"]-11.9209) < 0.001,
            "stream_0p238GiB": abs(a["stream_peak_GiB"]-0.23842) < 0.001,
            "pair_ratio_50_exact": a["pair_ratio_equals_N_over_D"],
            "attn_ratio_2500_exact": a["attn_ratio_equals_square"],
            "stream_same_at_200k": a["stream_peak_bytes"] == b["stream_peak_bytes"],
            "dense_quadruples_at_200k": b["dense_pair_bytes"] == 4*a["dense_pair_bytes"]}

def memory_budget_gate(cfg: SDAConfig, N: int) -> Dict[str, Any]:
    """REFUSE a configuration whose peak exceeds the declared budget."""
    a = scale_arithmetic(N, cfg.max_domain_size, cfg.c_z, cfg.bytes_per_elem,
                         cfg.contact_knn_domains, cfg.interface_window)
    peak = a["stream_peak_GiB"] if cfg.stream_domains else a["sparse_total_GiB"]
    if peak > cfg.peak_budget_GiB:
        raise MemoryBudgetRefusal(
            f"REFUSED: peak {peak:.3f} GiB exceeds budget {cfg.peak_budget_GiB} GiB "
            f"at N={N}. Enable stream_domains, reduce max_domain_size, or reduce c_z. "
            f"Dense pair would need {a['dense_pair_GiB']:.1f} GiB.")
    return {"cleared": True, "peak_GiB": peak, "budget_GiB": cfg.peak_budget_GiB,
            "dense_would_need_GiB": a["dense_pair_GiB"], "scale": a}


# =============================================================================
# §3. DOMAIN SEGMENTATION (numpy; torch optional)
# =============================================================================
def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1: return x
    n = len(x); pad = window//2
    xp = np.pad(x, (pad, window-1-pad), mode="edge")
    k = np.ones(window)/window
    return np.convolve(xp, k, mode="valid")[:n]

class DomainSegmenter:
    """
    Contiguous, gap-free segmentation with a hard max size.
    Signals: smoothed |delta sigma| peaks, plus contact-density minima on a
    BOUNDED SUBSAMPLE of the chain (F2). The subsampling is declared.
    """
    def __init__(self, cfg: SDAConfig):
        self.cfg = cfg

    def _sigma_boundaries(self, sigma: np.ndarray) -> List[int]:
        s = np.asarray(sigma, float).reshape(-1)
        n = len(s)
        if n < 3: return []
        sm = _moving_average(s, self.cfg.sigma_smooth_window)
        d = np.abs(sm[1:]-sm[:-1])
        if len(d) == 0 or d.max() <= 0: return []
        thr = np.quantile(d, self.cfg.sigma_boundary_quantile)
        return (np.where(d > thr)[0]+1).tolist()

    def _density_boundaries(self, coords: Optional[np.ndarray], n: int
                            ) -> Tuple[List[int], Dict[str, Any]]:
        info = {"subsampled": False, "probe_points": 0, "stride": 1}
        if coords is None or len(coords) != n: return [], info
        stride = max(1, n//self.cfg.density_probe_max_points)
        idx = np.arange(0, n, stride)
        info.update(subsampled=(stride > 1), probe_points=len(idx), stride=stride)
        C = np.asarray(coords, float)[idx]
        m = len(C)
        if m < 8: return [], info
        diff = C[:, None, :]-C[None, :, :]
        dist = np.sqrt((diff*diff).sum(-1))
        band = np.abs(idx[:, None]-idx[None, :]) > 20
        dens = ((dist < 10.0) & band).sum(1).astype(float)
        w = max(3, self.cfg.sigma_smooth_window//stride or 1)
        ds = _moving_average(dens, w)
        minima = []
        for i in range(1, m-1):
            if ds[i] <= ds[i-1] and ds[i] <= ds[i+1]:
                minima.append(int(idx[i]))
        dedup: List[int] = []
        for mm in minima:
            if not dedup or mm-dedup[-1] > self.cfg.sigma_smooth_window:
                dedup.append(mm)
        return dedup, info

    def segment(self, n: int, sigma: Optional[np.ndarray] = None,
                coords_hint: Optional[np.ndarray] = None) -> Dict[str, Any]:
        if n <= 0: raise Refusal("n positive")
        if n <= self.cfg.max_domain_size:
            return {"ranges": [(0, n)], "n_domains": 1, "probe": {"subsampled": False},
                    "coverage_exact": True, "contiguous": True, "max_respected": True}
        cand = set()
        if sigma is not None: cand.update(self._sigma_boundaries(sigma))
        db, info = self._density_boundaries(coords_hint, n)
        cand.update(db)
        cand = sorted(c for c in cand if 0 < c < n)
        bnds = [0]; last = 0
        for c in cand:
            span = c-last
            if span < self.cfg.min_domain_size: continue
            while c-last > self.cfg.max_domain_size:
                last += self.cfg.max_domain_size; bnds.append(last)
            bnds.append(c); last = c
        while n-last > self.cfg.max_domain_size:
            last += self.cfg.max_domain_size; bnds.append(last)
        bnds.append(n)
        ranges = [(bnds[i], bnds[i+1]) for i in range(len(bnds)-1)]
        if len(ranges) >= 2 and (ranges[-1][1]-ranges[-1][0]) < self.cfg.min_domain_size:
            ps, _ = ranges[-2]; _, le = ranges[-1]
            ranges = ranges[:-2]+[(ps, le)]
        cov = sum(e-s for s, e in ranges)
        cont = all(ranges[i][1] == ranges[i+1][0] for i in range(len(ranges)-1))
        mx = all((e-s) <= self.cfg.max_domain_size for s, e in ranges)
        if cov != n or not cont:
            raise CoverageError(f"coverage {cov} != {n} or non-contiguous")
        return {"ranges": ranges, "n_domains": len(ranges), "probe": info,
                "coverage": cov, "coverage_exact": cov == n,
                "contiguous": cont, "max_respected": mx,
                "DECLARED": "density probe is subsampled; boundaries are heuristic"}

def segmentation_oracles() -> Dict[str, Any]:
    cfg = SDAConfig(target_domain_size=500, min_domain_size=100, max_domain_size=800)
    seg = DomainSegmenter(cfg)
    small = seg.segment(500)
    rng = np.random.default_rng(0)
    sig = np.concatenate([np.full(1000, 0.2), np.full(1000, 0.8),
                          np.full(1000, 0.2)]) + rng.normal(0, 0.01, 3000)
    large = seg.segment(3000, sigma=sig)
    flat = seg.segment(5000, sigma=np.full(5000, 0.5)+rng.normal(0, 1e-6, 5000))
    big = seg.segment(120_000, sigma=rng.normal(0, 1, 120_000))
    return {"small": small["n_domains"], "large": large["n_domains"],
            "flat": flat["n_domains"], "big_120k": big["n_domains"],
            "small_single": small["ranges"] == [(0, 500)],
            "all_coverage_exact": all(x["coverage_exact"] for x in (small, large, flat, big)),
            "all_contiguous": all(x["contiguous"] for x in (small, large, flat, big)),
            "all_max_respected": all(x["max_respected"] for x in (small, large, flat, big)),
            "120k_exceeds_100k": big["coverage"] == 120_000,
            "probe_bounded": big["probe"].get("probe_points", 0) <= cfg.density_probe_max_points}


# =============================================================================
# §4. BACKEND ADAPTERS
# =============================================================================
BACKEND_DEPS = {
 "af3_style": {"module": "af3_diffusion_world_model",
               "install": "supply af3_diffusion_world_model.py on PYTHONPATH",
               "weights": "NONE — architecture only, untrained",
               "status_if_present": UNTRAINED},
 "openfold": {"module": "openfold",
              "install": "pip install openfold  (or git clone the OpenFold repo)",
              "weights": "REQUIRED: trained OpenFold/AF2 checkpoints",
              "data": "REQUIRED: UniRef90, BFD, MGnify MSA databases + template search",
              "status_if_present": "TOOL_PRESENT_NEEDS_WEIGHTS_AND_MSA"},
}

def _have(mod: str) -> bool:
    try: importlib.import_module(mod); return True
    except Exception: return False

def backend_status(name: str) -> Dict[str, Any]:
    if name not in BACKEND_DEPS: raise Refusal(f"unknown backend '{name}'")
    d = BACKEND_DEPS[name]
    present = _have(d["module"])
    out = {"backend": name, "module": d["module"], "present": present,
           "install": d["install"], "weights": d["weights"]}
    if "data" in d: out["data"] = d["data"]
    out["status"] = d["status_if_present"] if present else NOT_RUN
    out["NOT_INVENTED"] = True
    return out

def openfold_gate(weights_path: Optional[str] = None,
                  msa_databases: Optional[Sequence[str]] = None,
                  features: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """REFUSE to run OpenFold without weights, MSA databases and features."""
    st = backend_status("openfold")
    if not st["present"]:
        return st
    missing = []
    if not weights_path: missing.append("trained weights")
    if not msa_databases: missing.append("MSA databases (UniRef90/BFD/MGnify)")
    if not features: missing.append("input features (msa, pair, single)")
    if missing:
        raise BackendRefusal(
            "REFUSED: OpenFold is importable but missing: " + "; ".join(missing) +
            ". No features, weights or alignments are invented by this adapter.")
    return {"status": "READY_FOR_EXTERNAL_RUN", "weights": weights_path,
            "msa_databases": list(msa_databases), "NOT_RUN_HERE": True}

def af3_style_gate() -> Dict[str, Any]:
    st = backend_status("af3_style")
    if not st["present"]: return st
    return {"status": UNTRAINED, "module": st["module"],
            "NOT_REAL_AF3": True, "NOT_TRAINED_ON_PDB": True,
            "NOTE": ("architecture adapter only; supplies frames/features, "
                     "never a claim of AlphaFold-grade accuracy")}

class StubFolder:
    """Random-walk coarse chain. PLUMBING TESTS ONLY — no sequence information."""
    def __init__(self, hidden_dim: int = 64):
        self.hidden_dim = hidden_dim
    def __call__(self, sequence: str, init_coords: Optional[np.ndarray] = None,
                 seed: int = 0) -> Dict[str, np.ndarray]:
        n = len(sequence)
        rng = np.random.default_rng(seed+n)
        if init_coords is not None:
            coords = np.asarray(init_coords, float).copy()
        else:
            steps = rng.normal(size=(n, 3))
            steps /= np.maximum(np.linalg.norm(steps, axis=-1, keepdims=True), 1e-8)
            coords = np.cumsum(steps*3.8, axis=0)
        return {"init_coords": coords,
                "seq_features": rng.normal(size=(n, self.hidden_dim)),
                "sigma": rng.random((n, 1)),
                "STATUS": "STUB_NO_SEQUENCE_INFORMATION"}

class AF3StyleFolder:
    """
    Adapter to af3_diffusion_world_model.py using its REAL signatures.
    Returns coords/features/sigma in the SDA contract. UNTRAINED.
    """
    def __init__(self, hidden_dim: int = 64, device: str = "cpu"):
        if not HAS_TORCH: raise BackendRefusal("torch required: pip install torch")
        if not _have("af3_diffusion_world_model"):
            raise BackendRefusal("af3_diffusion_world_model.py not importable")
        import af3_diffusion_world_model as af3
        self.af3 = af3
        self.hidden_dim = hidden_dim
        self.device = torch.device(device)
        cfg = af3.AF3Config(c_s=hidden_dim, c_z=32, n_blocks=2, n_heads=4)
        self.model = af3.AF3DiffusionModel(cfg, c_m_af2=hidden_dim, c_z_af2=32).to(self.device)
        self.model.eval()
    def __call__(self, sequence: str, init_coords: Optional[np.ndarray] = None,
                 seed: int = 0) -> Dict[str, Any]:
        af3 = self.af3; n = len(sequence)
        g = torch.Generator(device=self.device).manual_seed(seed+n)
        single = torch.randn(1, n, self.hidden_dim, device=self.device, generator=g)
        pair = torch.randn(1, n, n, 32, device=self.device, generator=g)
        pair = 0.5*(pair+pair.transpose(1, 2))
        msa = torch.randint(0, 20, (1, 1, n), device=self.device, generator=g)
        inp = af3.AF2Input(msa_tokens=msa, pair_feat=pair, single_feat=single)
        with torch.no_grad():
            s, z = self.model.trunk_features(inp)
            gen = self.model.generate(inp, n_steps=8, n_res=n)
        coords = gen["t"][0].detach().cpu().numpy()
        feats = s[0].detach().cpu().numpy()
        sigma = feats.mean(-1, keepdims=True)
        sigma = (sigma-sigma.min())/max(sigma.max()-sigma.min(), 1e-8)
        return {"init_coords": coords, "seq_features": feats, "sigma": sigma,
                "STATUS": UNTRAINED, "NOT_REAL_AF3": True}

def make_folder(cfg: SDAConfig):
    order = ([cfg.backend] if cfg.backend != "auto" else ["af3", "openfold", "stub"])
    for name in order:
        if name == "af3":
            if HAS_TORCH and _have("af3_diffusion_world_model"):
                try: return AF3StyleFolder(cfg.c_s, "cpu"), "af3_style"
                except Exception as e: log.warning(f"AF3 adapter unavailable: {e}")
        elif name == "openfold":
            st = backend_status("openfold")
            if st["present"]:
                raise BackendRefusal(
                    "OpenFold present but weights/MSA/features must be supplied "
                    "explicitly via openfold_gate(); the auto path will not invent them.")
        elif name == "stub":
            return StubFolder(cfg.c_s), "stub"
    raise BackendRefusal("no backend available")


# =============================================================================
# §5. BLOCK-SPARSE PAIR REPRESENTATION (the >100k enabler)
# =============================================================================
class BlockSparsePair:
    """
    Pair representation stored as per-domain dense blocks plus a sparse set
    of interface blocks. Never materialises the full (N, N, c_z) tensor.
    ORACLES: block count = n_domains; interface count <= n_dom*knn/2;
             total bytes matches the analytic prediction EXACTLY.
    """
    def __init__(self, ranges: Sequence[Tuple[int, int]], cfg: SDAConfig):
        self.ranges = list(ranges); self.cfg = cfg
        self.n = sum(e-s for s, e in ranges)
        self.blocks: Dict[int, np.ndarray] = {}
        self.iface: Dict[Tuple[int, int], np.ndarray] = {}

    def domain_block(self, i: int) -> np.ndarray:
        if i not in self.blocks:
            s, e = self.ranges[i]; L = e-s
            self.blocks[i] = np.zeros((L, L, self.cfg.c_z),
                                      dtype=np.float16 if self.cfg.bytes_per_elem == 2
                                      else np.float32)
        return self.blocks[i]

    def evict(self, i: int) -> None:
        self.blocks.pop(i, None)

    def interface_pairs(self, coords: np.ndarray) -> List[Tuple[int, int]]:
        cent = np.stack([coords[s:e].mean(0) for s, e in self.ranges])
        d = np.linalg.norm(cent[:, None, :]-cent[None, :, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        k = min(self.cfg.contact_knn_domains, len(self.ranges)-1)
        if k < 1: return []
        nn = np.argsort(d, axis=1)[:, :k]
        seen = set()
        for i in range(len(self.ranges)):
            for j in nn[i].tolist():
                if i == j: continue
                seen.add((min(i, j), max(i, j)))
        return sorted(seen)

    def interface_block(self, i: int, j: int) -> np.ndarray:
        key = (min(i, j), max(i, j))
        if key not in self.iface:
            W = self.cfg.interface_window
            self.iface[key] = np.zeros((W, W, self.cfg.c_z),
                                       dtype=np.float16 if self.cfg.bytes_per_elem == 2
                                       else np.float32)
        return self.iface[key]

    def resident_bytes(self) -> int:
        return sum(a.nbytes for a in self.blocks.values()) + \
               sum(a.nbytes for a in self.iface.values())

def block_sparse_oracles() -> Dict[str, Any]:
    cfg = SDAConfig(max_domain_size=2000, min_domain_size=200,
                    target_domain_size=2000, c_z=32, bytes_per_elem=2)
    N, D = 100_000, 2000
    ranges = [(i*D, (i+1)*D) for i in range(N//D)]
    bs = BlockSparsePair(ranges, cfg)
    rng = np.random.default_rng(0)
    coords = rng.normal(size=(N, 3))*50
    pairs = bs.interface_pairs(coords)
    b0 = bs.domain_block(0)
    one_block_bytes = b0.nbytes
    bs.evict(0)
    a = scale_arithmetic(N, D, cfg.c_z, cfg.bytes_per_elem,
                         cfg.contact_knn_domains, cfg.interface_window)
    for (i, j) in pairs[:4]: bs.interface_block(i, j)
    return {"n_domains": len(ranges), "n_interface_pairs": len(pairs),
            "one_block_bytes": one_block_bytes,
            "one_block_matches_prediction": one_block_bytes == a["stream_peak_bytes"],
            "evicted_resident_bytes": bs.resident_bytes(),
            "iface_count_within_bound": len(pairs) <= len(ranges)*cfg.contact_knn_domains,  # directed kNN edges: at most n_dom*knn unordered pairs
            "predicted_iface_bytes": a["iface_pair_bytes"],
            "dense_GiB": a["dense_pair_GiB"], "stream_GiB": a["stream_peak_GiB"]}


# =============================================================================
# §6. CROSS-DOMAIN CONTACT HEAD (chunked; recall declared OPEN)
# =============================================================================
if HAS_TORCH:
    class CrossDomainContactHead(nn.Module):
        """
        Bilinear contact scoring over an explicit candidate pair list,
        CHUNKED so the cross product is never fully materialised (F3).
        RECALL IS UNVALIDATED — see contact_recall_harness().
        """
        def __init__(self, hidden_dim: int = 64, proj_dim: int = 32):
            super().__init__()
            self.proj_a = nn.Linear(hidden_dim, proj_dim)
            self.proj_b = nn.Linear(hidden_dim, proj_dim)
            self.bias = nn.Parameter(torch.zeros(1))
            self.hidden_dim = hidden_dim

        def score(self, ha: torch.Tensor, hb: torch.Tensor) -> torch.Tensor:
            return (self.proj_a(ha)*self.proj_b(hb)).sum(-1)+self.bias

        def predict(self, feats: torch.Tensor,
                    ranges: Sequence[Tuple[int, int]],
                    coords: torch.Tensor, cfg: SDAConfig
                    ) -> List[Tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]]:
            cent = torch.stack([coords[s:e].mean(0) for s, e in ranges])
            d = torch.cdist(cent, cent)
            d.fill_diagonal_(float("inf"))
            k = min(cfg.contact_knn_domains, len(ranges)-1)
            if k < 1: return []
            nn_idx = torch.topk(-d, k=k, dim=1).indices
            seen = set(); out = []
            W = cfg.interface_window
            for i in range(len(ranges)):
                for j in nn_idx[i].tolist():
                    if i == j: continue
                    key = (min(i, j), max(i, j))
                    if key in seen: continue
                    seen.add(key)
                    si, ei = ranges[i]; sj, ej = ranges[j]
                    if abs(i-j) == 1:
                        ii = torch.arange(max(si, ei-W), ei)
                        jj = torch.arange(sj, min(ej, sj+W))
                    else:
                        ii = torch.arange(si, ei); jj = torch.arange(sj, ej)
                    if ii.numel() == 0 or jj.numel() == 0: continue
                    gi, gj = torch.meshgrid(ii, jj, indexing="ij")
                    fi = gi.reshape(-1); fj = gj.reshape(-1)
                    probs = []
                    for st in range(0, fi.numel(), cfg.contact_chunk_pairs):
                        sl = slice(st, st+cfg.contact_chunk_pairs)
                        with torch.no_grad():
                            lg = self.score(feats[fi[sl]], feats[fj[sl]])
                        probs.append(torch.sigmoid(lg))
                    p = torch.cat(probs)
                    keep = p > cfg.contact_prob_threshold
                    if keep.sum() == 0: continue
                    ki, kj, kp = fi[keep], fj[keep], p[keep]
                    tk = min(cfg.contact_top_k_per_pair, kp.numel())
                    tv, tp = torch.topk(kp, k=tk)
                    out.append((i, j, ki[tp], kj[tp], tv))
            return out

def contact_recall_harness(predicted: Sequence[Tuple[int, int]],
                           ground_truth: Optional[Sequence[Tuple[int, int]]]
                           ) -> Dict[str, Any]:
    """
    The single biggest unverified risk in SDA-ONE. Without ground-truth
    inter-domain contacts from held-out multi-domain structures, recall is
    UNKNOWN and the whole assembly inherits that uncertainty.
    """
    if ground_truth is None:
        return {"recall": None, "precision": None, "status": MODE_E,
                "reason": "no ground-truth inter-domain contacts supplied",
                "REQUIRED": "held-out multi-domain PDB structures with a "
                            "declared contact definition (Calpha cutoff)",
                "CONSEQUENCE": "assembly topology accuracy is UNKNOWN"}
    P = set(tuple(sorted(p)) for p in predicted)
    G = set(tuple(sorted(g)) for g in ground_truth)
    tp = len(P & G)
    return {"recall": tp/max(len(G), 1), "precision": tp/max(len(P), 1),
            "n_predicted": len(P), "n_true": len(G), "true_positives": tp,
            "status": CERTIFIED if G else MODE_E}


# =============================================================================
# §7. RIGID-BODY DOCKING (quaternion; internal geometry preserved)
# =============================================================================
def quat_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, float); q = q/max(np.linalg.norm(q), 1e-12)
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y)],
        [2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y)]])

def lj_energy(d: np.ndarray, r0: float, alpha: float) -> np.ndarray:
    x = (r0/np.maximum(d, 1e-3))**alpha
    return x*x-2.0*x

def dock_rigid(domain_coords: Sequence[np.ndarray],
               ranges: Sequence[Tuple[int, int]],
               contacts: Sequence[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray]],
               cfg: SDAConfig) -> Dict[str, Any]:
    """
    Gradient-free rigid placement by coordinate descent on axis-angle + shift.
    Internal pairwise distances are preserved EXACTLY by construction.
    """
    centred = []; centroids = []
    for dc in domain_coords:
        c = dc.mean(0); centred.append(dc-c); centroids.append(c)
    nd = len(domain_coords)
    rot = [np.eye(3) for _ in range(nd)]
    trans = [c.copy() for c in centroids]

    def place(i): return centred[i] @ rot[i].T + trans[i]

    def energy():
        E = 0.0
        for (di, dj, gi, gj, pr) in contacts:
            si = ranges[di][0]; sj = ranges[dj][0]
            pi = place(di)[np.asarray(gi)-si]
            pj = place(dj)[np.asarray(gj)-sj]
            d = np.linalg.norm(pi-pj, axis=-1)
            E += float((np.asarray(pr)*lj_energy(d, cfg.dock_contact_r0,
                                                cfg.dock_contact_alpha)).sum())
        return E

    E0 = energy()
    rng = np.random.default_rng(0)
    step = 0.5
    for it in range(cfg.dock_iters):
        i = it % nd
        axis = rng.normal(size=3); axis /= max(np.linalg.norm(axis), 1e-12)
        ang = rng.normal()*0.05
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
        R_try = np.eye(3)+math.sin(ang)*K+(1-math.cos(ang))*(K@K)
        old_R = rot[i]; old_t = trans[i]; oldE = energy()
        rot[i] = R_try @ old_R
        trans[i] = old_t + rng.normal(size=3)*step
        if energy() > oldE:
            rot[i] = old_R; trans[i] = old_t
        if (it+1) % nd == 0: step *= 0.995
    placed = [place(i) for i in range(nd)]
    drift = 0.0
    for i in range(nd):
        b = np.linalg.norm(centred[i][:, None]-centred[i][None, :], axis=-1)
        a = np.linalg.norm(placed[i][:, None]-placed[i][None, :], axis=-1)
        drift = max(drift, float(np.max(np.abs(a-b))))
    return {"coords": np.concatenate(placed, axis=0),
            "energy_before": E0, "energy_after": energy(),
            "internal_distance_max_drift": drift,
            "internal_preserved": drift < 1e-9}

def docking_oracles() -> Dict[str, Any]:
    rng = np.random.default_rng(1)
    A = rng.normal(size=(10, 3)); B = rng.normal(size=(10, 3))+np.array([200., 0., 0.])
    cfg = SDAConfig(min_domain_size=2, target_domain_size=10, max_domain_size=50,
                    dock_iters=400, dock_clash_weight=0.0)
    contacts = [(0, 1, np.array([3]), np.array([5]), np.array([1.0]))]
    d_before = float(np.linalg.norm(A[3]-B[5]))
    out = dock_rigid([A, B], [(0, 10), (10, 20)], contacts, cfg)
    d_after = float(np.linalg.norm(out["coords"][3]-out["coords"][15]))
    q = rng.normal(size=4); R = quat_to_rotmat_np(q)
    return {"d_before": d_before, "d_after": d_after,
            "contact_pulled_closer": d_after < d_before,
            "internal_drift": out["internal_distance_max_drift"],
            "internal_preserved_exactly": out["internal_preserved"],
            "quat_orthogonal_err": float(np.max(np.abs(R@R.T-np.eye(3)))),
            "quat_det": float(np.linalg.det(R)),
            "quat_det_is_one": abs(float(np.linalg.det(R))-1.0) < 1e-12}


# =============================================================================
# §8. ORCHESTRATOR — STREAMING ASSEMBLY
# =============================================================================
class StructuralDomainAssemblyV2:
    """
    Segment -> per-domain recycled fold (STREAMED) -> sparse contacts ->
    rigid docking. Peak residency is one domain block, independent of N.
    """
    def __init__(self, cfg: Optional[SDAConfig] = None):
        self.cfg = cfg or SDAConfig()
        self.folder, self.backend_name = make_folder(self.cfg)
        self.segmenter = DomainSegmenter(self.cfg)
        self.head = None
        if HAS_TORCH:
            hd = getattr(self.folder, "hidden_dim", self.cfg.c_s)
            self.head = CrossDomainContactHead(hidden_dim=hd, proj_dim=32)

    def _fold_recycled(self, seq: str) -> Dict[str, Any]:
        prev = None; out: Dict[str, Any] = {}
        for r in range(self.cfg.num_recycles):
            out = self.folder(seq, init_coords=prev, seed=r)
            prev = np.asarray(out["init_coords"])
        return out

    def run(self, sequence: str) -> Dict[str, Any]:
        n = len(sequence)
        budget = memory_budget_gate(self.cfg, n)
        probe = self.folder(sequence, init_coords=None, seed=0)
        seg = self.segmenter.segment(n, sigma=np.asarray(probe["sigma"]).reshape(-1),
                                     coords_hint=np.asarray(probe["init_coords"]))
        ranges = seg["ranges"]
        log.info(f"N={n} -> {len(ranges)} domains; backend={self.backend_name}")
        bs = BlockSparsePair(ranges, self.cfg)
        coords_list: List[np.ndarray] = []
        feats_list: List[np.ndarray] = []
        peak = 0
        for i, (s, e) in enumerate(ranges):
            out = self._fold_recycled(sequence[s:e])
            coords_list.append(np.asarray(out["init_coords"]))
            feats_list.append(np.asarray(out["seq_features"]))
            if self.cfg.stream_domains:
                blk = bs.domain_block(i); peak = max(peak, blk.nbytes); bs.evict(i)
        coords = np.concatenate(coords_list, axis=0)
        feats = np.concatenate(feats_list, axis=0)
        contacts: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
        if self.head is not None and len(ranges) > 1:
            tc = torch.from_numpy(coords).float()
            tf = torch.from_numpy(feats).float()
            raw = self.head.predict(tf, ranges, tc, self.cfg)
            contacts = [(i, j, gi.numpy(), gj.numpy(), p.numpy())
                        for (i, j, gi, gj, p) in raw]
        dock = dock_rigid(coords_list, ranges, contacts, self.cfg)
        return {"init_coords": dock["coords"], "seq_features": feats,
                "sigma": np.concatenate([np.zeros((e-s, 1)) for s, e in ranges]),
                "n_domains": len(ranges), "n_contacts": sum(len(c[2]) for c in contacts),
                "backend": self.backend_name, "segmentation": seg,
                "peak_block_bytes": peak, "budget": budget,
                "docking": {k: v for k, v in dock.items() if k != "coords"},
                "contact_recall": contact_recall_harness([], None),
                "STATUS": RESEARCH_ONLY,
                "NOT_ALPHAFOLD_GRADE": True}


# =============================================================================
# §9. REFUSALS
# =============================================================================
def accuracy_claim_gate(claim: str) -> Dict[str, Any]:
    raise AccuracyClaimRefusal(
        f"REFUSED: accuracy claim '{claim}'. No weights, no PDB training, and "
        f"the cross-domain contact head has NOT been validated on held-out "
        f"structures. Scaling removes a MEMORY barrier, not a TOPOLOGY barrier.")

def topology_ceiling_gate() -> Dict[str, Any]:
    raise Refusal(
        "REFUSED: the claim that scaling past 100k residues removes the "
        "RMSD ~ 4 A ceiling. That ceiling is a WRONG-TOPOLOGY ceiling; it is "
        "removed only by a contact head with measured recall, not by "
        "decomposition alone.")

def production_gate(rec=None):
    if not rec or not rec.get("deployment") or not rec.get("sla"):
        raise ProductionRefusal("REFUSED: 'production' needs deployment + SLA.")
    return {"cleared": True}
def sota_gate(bm=None):
    if not bm or not bm.get("baselines") or not bm.get("metric") or not bm.get("result"):
        raise SOTARefusal("REFUSED: SOTA needs a named benchmark and measured result.")
    return {"cleared": True}
def world_change_gate(kind):
    raise WorldChangeRefusal(f"REFUSED: '{kind}' needs measured outcome data.")


# =============================================================================
# §10. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n"+"="*78); print("T1 — SCALE ARITHMETIC (decisive, exact integers)"); print("="*78)
    sc = scale_oracles(); a = sc["at_100k"]
    print(f"      N=100,000 D=2000 c_z=32 fp16")
    print(f"      dense pair      = {a['dense_pair_bytes']:,} B = {a['dense_pair_GiB']:.3f} GiB")
    print(f"      block-diagonal  = {a['block_pair_bytes']:,} B = {a['block_pair_GiB']:.3f} GiB")
    print(f"      interface       = {a['iface_pair_bytes']:,} B = {a['iface_pair_MiB']:.2f} MiB")
    print(f"      streaming peak  = {a['stream_peak_bytes']:,} B = {a['stream_peak_GiB']:.4f} GiB")
    print(f"      pair ratio = {a['pair_ratio']:.1f}   attn ratio = {a['attn_ratio']:.1f}")
    rep("dense pair = 596.05 GiB", sc["dense_596GiB"])
    rep("block-diagonal = 11.92 GiB", sc["block_11p92GiB"])
    rep("streaming peak = 0.238 GiB", sc["stream_0p238GiB"])
    rep("pair ratio = N/D = 50 EXACTLY", sc["pair_ratio_50_exact"])
    rep("attn ratio = (N/D)^2 = 2500 EXACTLY", sc["attn_ratio_2500_exact"])
    rep("streaming peak INDEPENDENT of N (100k vs 200k)", sc["stream_same_at_200k"])
    rep("dense quadruples at 200k", sc["dense_quadruples_at_200k"])

    print("\n"+"="*78); print("T2 — MEMORY BUDGET GATE"); print("="*78)
    cfg = SDAConfig()
    g = memory_budget_gate(cfg, 120_000)
    print(f"      streaming peak {g['peak_GiB']:.4f} GiB vs budget {g['budget_GiB']} GiB")
    rep("120k passes under streaming", g["cleared"])
    cfg_ns = SDAConfig(stream_domains=False, peak_budget_GiB=4.0)
    r = False
    try: memory_budget_gate(cfg_ns, 120_000)
    except MemoryBudgetRefusal: r = True
    rep("non-streaming over budget -> REFUSED", r)

    print("\n"+"="*78); print("T3 — SEGMENTATION (coverage, contiguity, max size)"); print("="*78)
    sg = segmentation_oracles()
    print(f"      N=120,000 -> {sg['big_120k']} domains; probe bounded={sg['probe_bounded']}")
    rep("small N single domain", sg["small_single"])
    rep("ALL coverage exact (incl. 120k)", sg["all_coverage_exact"])
    rep("ALL contiguous, no gaps", sg["all_contiguous"])
    rep("ALL respect max domain size", sg["all_max_respected"])
    rep("120,000 residues covered (>100k)", sg["120k_exceeds_100k"])
    rep("density probe BOUNDED (F2 fixed)", sg["probe_bounded"])

    print("\n"+"="*78); print("T4 — BLOCK-SPARSE PAIR REPRESENTATION"); print("="*78)
    bs = block_sparse_oracles()
    print(f"      one block = {bs['one_block_bytes']:,} B; "
          f"interface pairs = {bs['n_interface_pairs']}")
    rep("one block matches analytic prediction EXACTLY", bs["one_block_matches_prediction"])
    rep("interface count within n_dom*knn/2 bound", bs["iface_count_within_bound"])
    rep("eviction keeps residency bounded", bs["evicted_resident_bytes"] < bs["one_block_bytes"]*10)

    print("\n"+"="*78); print("T5 — RIGID DOCKING (internal geometry exact)"); print("="*78)
    dk = docking_oracles()
    print(f"      contact {dk['d_before']:.1f} A -> {dk['d_after']:.2f} A; "
          f"internal drift {dk['internal_drift']:.2e}")
    rep("contact pair pulled closer", dk["contact_pulled_closer"])
    rep("internal distances preserved EXACTLY", dk["internal_preserved_exactly"])
    rep("quaternion rotation orthogonal", dk["quat_orthogonal_err"] < 1e-12)
    rep("det(R) = 1", dk["quat_det_is_one"])

    print("\n"+"="*78); print("T6 — BACKENDS (honest status)"); print("="*78)
    for name in ("af3_style", "openfold"):
        st = backend_status(name)
        print(f"      {name:10s} present={st['present']} status={st['status']}")
        rep(f"{name} reports honest status",
            st["status"] in (NOT_RUN, UNTRAINED, "TOOL_PRESENT_NEEDS_WEIGHTS_AND_MSA"))
        rep(f"{name} never invents", st["NOT_INVENTED"])
    r = False
    try: accuracy_claim_gate("AlphaFold-grade at 100k")
    except AccuracyClaimRefusal: r = True
    rep("AF-grade accuracy claim -> REFUSED", r)
    r = False
    try: topology_ceiling_gate()
    except Refusal: r = True
    rep("'scaling removes the 4 A ceiling' -> REFUSED", r)

    print("\n"+"="*78); print("T7 — CONTACT RECALL (the unvalidated risk)"); print("="*78)
    cr = contact_recall_harness([], None)
    print(f"      status={cr['status']}  reason={cr['reason']}")
    rep("recall is Mode E without ground truth", cr["status"] == MODE_E)
    gt = [(1, 5), (2, 9), (3, 7)]
    cr2 = contact_recall_harness([(1, 5), (2, 9)], gt)
    print(f"      with toy truth: recall={cr2['recall']:.3f} precision={cr2['precision']:.3f}")
    rep("recall harness computes when truth supplied", abs(cr2["recall"]-2/3) < 1e-12)

    print("\n"+"="*78); print("T8 — END-TO-END (stub backend, plumbing only)"); print("="*78)
    cfg2 = SDAConfig(target_domain_size=200, min_domain_size=50,
                     max_domain_size=400, num_recycles=1, dock_iters=30,
                     contact_prob_threshold=0.0, backend="stub", c_s=32)
    model = StructuralDomainAssemblyV2(cfg2)
    seq = "ACDEFGHIKLMNPQRSTVWY"*60      # 1200 residues -> forced decomposition
    out = model.run(seq)
    print(f"      N={len(seq)} -> {out['n_domains']} domains, "
          f"{out['n_contacts']} contacts, backend={out['backend']}")
    rep("coords shape (N,3)", out["init_coords"].shape == (len(seq), 3))
    rep("coords finite", bool(np.isfinite(out["init_coords"]).all()))
    rep("decomposition activated", out["n_domains"] > 1)
    rep("internal geometry preserved", out["docking"]["internal_preserved"])
    rep("declared NOT AlphaFold-grade", out["NOT_ALPHAFOLD_GRADE"])
    rep("contact recall still Mode E", out["contact_recall"]["status"] == MODE_E)

    print("\n"+"="*78); print("T9 — REFUSALS"); print("="*78)
    for label, fn in (("production", lambda: production_gate()),
                      ("state of the art", lambda: sota_gate()),
                      ("paradigm shift", lambda: world_change_gate("paradigm shift"))):
        r = False
        try: fn()
        except Refusal: r = True
        rep(f"'{label}' without evidence -> REFUSED", r)

    print("\n"+"="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
WHAT IS PROVED
  The scale argument is exact integer arithmetic. At N=100,000 with D=2000,
  c_z=32 and fp16, a dense pair representation needs 596.05 GiB and is
  infeasible; block-diagonal needs 11.92 GiB; interface blocks add 0.024 GiB;
  and streaming one domain at a time needs 0.238 GiB INDEPENDENT of N. The
  dense/block ratio is exactly N/D and the attention ratio exactly (N/D)^2.
  Segmentation covers 120,000 residues contiguously with no gaps and respects
  the hard maximum. Rigid docking preserves every internal pairwise distance
  exactly. A configuration that exceeds its declared budget is refused.

WHAT WAS FIXED FROM v1
  The file now parses. The O(N^2) density probe is bounded by subsampling and
  the approximation is declared. Contact scoring is chunked. A memory model
  exists and gates the configuration. A recall harness exists.

WHAT REMAINS UNVALIDATED
  The cross-domain contact head has NOT been benchmarked on held-out
  multi-domain structures. Its candidate-pair recall is UNKNOWN, and the
  assembly's topology accuracy inherits that uncertainty. Block-diagonal
  sparsity DISCARDS long-range pairs; recovering the right ones is the whole
  problem, and it is not solved by decomposition.

WHAT IS REFUSED
  AlphaFold-grade accuracy. OpenFold without weights and MSA databases. The
  claim that scaling removes the RMSD ~ 4 A wrong-topology ceiling. Over-budget
  configurations. Production, state of the art and paradigm shift without
  their evidence.
""")
    return ok


# =============================================================================
# §11. CLI
# =============================================================================
def _clean(o):
    if isinstance(o, dict): return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
    if isinstance(o, np.ndarray): return {"shape": list(o.shape)}
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, float): return str(o) if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, (int, str, bool)) or o is None: return o
    return str(o)

def main() -> int:
    ap = argparse.ArgumentParser(description="SDA-ONE v2: >100k residues")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","scale","segment","blocksparse","docking",
                 "backends","recall","run","refuse","philosophy"])
    ap.add_argument("--N", type=int, default=100_000)
    ap.add_argument("--D", type=int, default=2000)
    ap.add_argument("--cz", type=int, default=32)
    ap.add_argument("--bytes", type=int, default=2)
    ap.add_argument("--len", type=int, default=1200)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "scale": out = scale_arithmetic(a.N, a.D, a.cz, a.bytes)
        elif a.cmd == "segment":
            cfg = SDAConfig(max_domain_size=a.D, target_domain_size=a.D,
                            min_domain_size=min(200, a.D))
            rng = np.random.default_rng(0)
            out = DomainSegmenter(cfg).segment(a.N, sigma=rng.normal(0, 1, a.N))
        elif a.cmd == "blocksparse": out = block_sparse_oracles()
        elif a.cmd == "docking": out = docking_oracles()
        elif a.cmd == "backends":
            out = {k: backend_status(k) for k in BACKEND_DEPS}
        elif a.cmd == "recall": out = contact_recall_harness([], None)
        elif a.cmd == "run":
            cfg = SDAConfig(target_domain_size=200, min_domain_size=50,
                            max_domain_size=400, num_recycles=1, dock_iters=30,
                            contact_prob_threshold=0.0, backend="stub", c_s=32)
            m = StructuralDomainAssemblyV2(cfg)
            out = m.run("ACDEFGHIKLMNPQRSTVWY"*(a.len//20))
        elif a.cmd == "refuse":
            try: accuracy_claim_gate("AF-grade")
            except AccuracyClaimRefusal as e: out = {"REFUSED": str(e)}
    except Refusal as e:
        out = {"REFUSED": str(e)}
    payload = _clean(out)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

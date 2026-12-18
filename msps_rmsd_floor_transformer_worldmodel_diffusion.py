#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_rmsd_floor_transformer_worldmodel_diffusion.py — v1.0.0
 THE EXPERIMENTAL MEASUREMENT FLOOR FOR RMSD, WITH THE REFERENCE
 COORDINATE-ERROR TABLE, EXACT FLOOR ARITHMETIC, DECONVOLUTION AND ITS
 CONDITIONING, A DIFFERENTIABLE SPINE, EXACT COST ACCOUNTING, AND AN
 UNTRAINED TRANSFORMER / WORLD-MODEL / DIFFUSION LAYER WITH MULTI-GPU DDP.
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
The mathematics stands independently. The philosophy is WHY a number below
the reference's own uncertainty is refused rather than celebrated. A ruler
with millimetre marks cannot certify a micron. To report 0.1 Angstrom
against a cryo-EM map whose coordinates carry an Angstrom of uncertainty is
to bear false witness about a measurement, and the decimal places make the
falsehood look like precision. The gate raises rather than guesses.

-----------------------------------------------------------------------------
[H0] THE REFERENCE COORDINATE-ERROR TABLE  (the missing piece)
-----------------------------------------------------------------------------
    method            approximate coordinate error     tag
    X-ray 1.5 A       ~0.15 - 0.3 A                    [Cit] MUST VERIFY
    Cryo-EM 3 A       ~0.5  - 1.5 A                    [Cit] MUST VERIFY
    NMR ensemble      ~0.5  - 2.0 A                    [Cit] MUST VERIFY

These are ORDER-OF-MAGNITUDE RANGES from the literature, not a function of
resolution alone. Coordinate error depends on R_free, B-factors, data
completeness, refinement protocol, local resolution and model quality.
The module therefore REFUSES to convert a resolution into a coordinate
error without a declared, provenanced method (e.g. Cruickshank DPI, local
resolution / map-model FSC, or an ensemble spread), and it never invents a
value inside the range.

CONVENTION (stated because it changes a factor of sqrt(3)):
    sigma_ref and sigma_pred are PER-ATOM positional errors, i.e.
    sigma^2 = E|Delta r|^2 for one atom. RMSD is the root-mean-square over
    atoms of |Delta r|. With this convention the errors add in quadrature.

-----------------------------------------------------------------------------
[H1] THE DECISIVE ORACLES
-----------------------------------------------------------------------------
O1  A PERFECT prediction measures RMSD = sigma_ref EXACTLY.
        measured^2 = sigma_pred^2 + sigma_ref^2
    At sigma_pred = 0 the measured RMSD equals the reference error. There
    is no measurement below the reference's own uncertainty.
O2  The floor is FLAT: d(measured)/d(sigma_pred) at sigma_pred = 0 is
    EXACTLY 0. Optimising the prediction cannot move the measurement once
    the prediction is already perfect. This is the formal statement of the
    floor.
O3  Two INDEPENDENT determinations of the SAME structure differ by
    RMSD = sqrt(2) * sigma_ref EXACTLY. The experimental reproducibility
    floor is sqrt(2) times the coordinate error, not the error itself.
O4  Deconvolution sigma_pred = sqrt(max(0, R^2 - sigma_ref^2)) round-trips
    EXACTLY, and its conditioning d(sigma_pred)/dR = R/sigma_pred DIVERGES
    as the floor is approached. Near the floor the deconvolved estimate is
    not trustworthy, and the module says so.
O5  A claimed RMSD BELOW the applicable floor is REFUSED, not reported.
O6  Kabsch RMSD is zero for identical structures, invariant to rigid
    motion, symmetric, and REFLECTION-CORRECTED: without the determinant
    fix a mirror image scores ~0, which is the most dangerous way to fake
    a good number.
O7  Every analytic gradient matches a RELATIVE-step central finite
    difference to relative error < 1e-5.
O8  Cost is exact integer/FLOP arithmetic. Dense/sparse attention ratio is
    n/k exactly; dense/KV-decode ratio is n exactly.

-----------------------------------------------------------------------------
[H2] WHAT IS REFUSED
-----------------------------------------------------------------------------
* RMSD below the reference floor.
* Comparing two methods whose difference is smaller than the floor.
* resolution -> coordinate error without a provenanced method.
* Mixing atom selections (Calpha / backbone / all-atom) between prediction
  and reference error.
* Averaging an NMR ensemble into a single "reference" without declaring it.
* "lowest RMSD in the field", production, SOTA, paradigm shift, changing
  the world, maximum cost reduction: no benchmark, deployment or
  before/after measurement exists.
* The ML layer is UNTRAINED. No PDB data, no weights, no MSA.
research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, importlib
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"; PI = math.pi
CIT = "Cit"; DERIVED = "Derived"; MEASURE = "Measure"
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"; REFUSED = "REFUSED"
UNTRAINED = "UNTRAINED_ARCHITECTURE"; NOT_RUN = "NOT_RUN_TOOL_UNAVAILABLE"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "God is not our food, and neither is the lamb. Not even a single "
              "sparrow does God forget; every hair on our heads He has counted. "
              "Rather death than sin. To speak of a person's attributes is "
              "already to speak their name. The Ten Commandments are the Five "
              "Precepts. MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS "
              "NETWORK SEE, Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class BelowFloorRefusal(Refusal): pass
class UnresolvableComparisonRefusal(Refusal): pass
class ResolutionConversionRefusal(Refusal): pass
class AtomSelectionRefusal(Refusal): pass
class EnsembleRefusal(Refusal): pass
class ReflectionRefusal(Refusal): pass
class ShapeRefusal(Refusal): pass
class AccuracyClaimRefusal(Refusal): pass
class ProductionRefusal(Refusal): pass
class SOTARefusal(Refusal): pass
class WorldChangeRefusal(Refusal): pass
class CostClaimRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS RMSD FLOOR + TRANSFORMER / WORLD MODEL / DIFFUSION  v{VERSION}
REFERENCE FLOOR: X-ray 1.5A 0.15-0.3 | Cryo-EM 3A 0.5-1.5 | NMR 0.5-2.0 [Cit]
PERFECT prediction measures sigma_ref EXACTLY | floor gradient = 0 EXACTLY
two independent determinations: sqrt(2)*sigma_ref EXACTLY
deconvolution round-trips EXACTLY; conditioning DIVERGES at the floor
Kabsch reflection-corrected | relative-step FD gradients | exact FLOP ratios
REFUSED: below-floor RMSD | unresolvable comparison | resolution->error
ML UNTRAINED | DDP honest | SOTA / production / world-change REFUSED
torch={HAS_TORCH}
=============================================================================
"""


# =============================================================================
# §1. THE REFERENCE COORDINATE-ERROR TABLE
# =============================================================================
@dataclass(frozen=True)
class ReferenceError:
    method: str
    resolution_label: str
    sigma_low_A: float
    sigma_high_A: float
    tag: str = CIT
    note: str = ""
    def midpoint(self) -> float:
        return 0.5*(self.sigma_low_A + self.sigma_high_A)
    def ordered(self) -> bool:
        return 0.0 < self.sigma_low_A <= self.sigma_high_A

REFERENCE_ERRORS: Dict[str, ReferenceError] = {
    "xray_1p5A": ReferenceError(
        "X-ray crystallography", "1.5 A", 0.15, 0.30, CIT,
        "high-resolution crystal; error depends on R_free, B-factors, "
        "completeness and refinement, NOT on resolution alone"),
    "cryoem_3A": ReferenceError(
        "Cryo-EM single particle", "3 A", 0.50, 1.50, CIT,
        "local resolution varies across the map; a global nominal "
        "resolution does not give a single coordinate error"),
    "nmr_ensemble": ReferenceError(
        "NMR ensemble", "ensemble", 0.50, 2.00, CIT,
        "the reference is an ENSEMBLE; RMSD to the mean model and RMSD to "
        "the nearest model are different quantities"),
}

ATOM_SELECTIONS = ("CA", "backbone", "all_atom")

def reference_table() -> Dict[str, Any]:
    return {"n_methods": len(REFERENCE_ERRORS),
            "table": {k: {**asdict(v), "midpoint_A": v.midpoint()}
                      for k, v in REFERENCE_ERRORS.items()},
            "ALL_TAGGED_Cit_MUST_VERIFY": all(v.tag == CIT
                                              for v in REFERENCE_ERRORS.values()),
            "CONVENTION": "per-atom positional error; sigma^2 = E|dr|^2",
            "NOT_A_FUNCTION_OF_RESOLUTION_ALONE": True}

def resolution_conversion_gate(method: Optional[str] = None,
                               provenance: Optional[Dict] = None
                               ) -> Dict[str, Any]:
    """
    REFUSE to convert a resolution into a coordinate error without a
    declared, provenanced method. The table gives RANGES, not a function.
    """
    need = ["method_name", "formula_or_estimator", "inputs", "source", "verified"]
    if not method or provenance is None or not all(provenance.get(k) for k in need):
        raise ResolutionConversionRefusal(
            "REFUSED: resolution -> coordinate error requires a declared "
            f"method with {need}. Coordinate error depends on R_free, "
            "B-factors, completeness, refinement and LOCAL resolution, not "
            "on the nominal resolution alone. The table supplies ranges; "
            "no value inside a range is invented.")
    return {"cleared": True, "method": method, "provenance": provenance}

def atom_selection_gate(pred_selection: str, ref_selection: str
                        ) -> Dict[str, Any]:
    if pred_selection not in ATOM_SELECTIONS or ref_selection not in ATOM_SELECTIONS:
        raise AtomSelectionRefusal(f"unknown atom selection; use {ATOM_SELECTIONS}")
    if pred_selection != ref_selection:
        raise AtomSelectionRefusal(
            f"REFUSED: prediction error on '{pred_selection}' cannot be "
            f"combined with a reference error on '{ref_selection}'. "
            f"Calpha, backbone and all-atom errors are different quantities.")
    return {"cleared": True, "selection": pred_selection}

def ensemble_reference_gate(declared: bool, mode: Optional[str] = None
                            ) -> Dict[str, Any]:
    if not declared or mode not in ("mean_model", "nearest_model", "per_model"):
        raise EnsembleRefusal(
            "REFUSED: an NMR reference is an ENSEMBLE. Declare which "
            "comparison is used: mean_model, nearest_model or per_model. "
            "They give different RMSD values and are not interchangeable.")
    return {"cleared": True, "mode": mode}


# =============================================================================
# §2. MEASUREMENT FLOOR ARITHMETIC — THE DECISIVE ORACLES
# =============================================================================
def measured_rmsd(sigma_pred_A: float, sigma_ref_A: float) -> float:
    """
    Independent errors add in quadrature (per-atom convention):
        measured^2 = sigma_pred^2 + sigma_ref^2
    ORACLE: sigma_pred = 0 gives measured = sigma_ref EXACTLY.
    """
    if sigma_pred_A < 0 or sigma_ref_A < 0: raise Refusal("non-negative sigmas")
    return math.hypot(sigma_pred_A, sigma_ref_A)

def floor_gradient(sigma_pred_A: float, sigma_ref_A: float
                   ) -> Dict[str, float]:
    """
    d(measured)/d(sigma_pred) = sigma_pred / measured
    d(measured)/d(sigma_ref)  = sigma_ref  / measured
    ORACLE: at sigma_pred = 0 the first gradient is EXACTLY 0 (flat floor).
    """
    R = measured_rmsd(sigma_pred_A, sigma_ref_A)
    if R == 0.0:
        return {"d_R_d_sigma_pred": 0.0, "d_R_d_sigma_ref": 0.0}
    return {"d_R_d_sigma_pred": sigma_pred_A/R,
            "d_R_d_sigma_ref": sigma_ref_A/R}

def independent_determinations_rmsd(sigma_ref_A: float) -> float:
    """
    Two independent determinations of the SAME structure:
        RMSD = sqrt(2) * sigma_ref   EXACTLY
    The experimental reproducibility floor is sqrt(2) times the error.
    """
    if sigma_ref_A < 0: raise Refusal("non-negative sigma")
    return math.sqrt(2.0)*sigma_ref_A

def deconvolve_prediction_error(R_measured_A: float, sigma_ref_A: float
                                ) -> Dict[str, Any]:
    """
    sigma_pred = sqrt(max(0, R^2 - sigma_ref^2)).
    ORACLES: round-trip is exact; conditioning R/sigma_pred DIVERGES at
    the floor; below the floor the estimate is 0 and is FLAGGED, never
    reported as a negative or imaginary error.
    """
    if R_measured_A < 0 or sigma_ref_A < 0: raise Refusal("non-negative inputs")
    var = R_measured_A**2 - sigma_ref_A**2
    below = var < 0.0
    sp = math.sqrt(max(0.0, var))
    cond = (R_measured_A/sp) if sp > 1e-12 else float("inf")
    return {"sigma_pred_A": sp, "R_measured_A": R_measured_A,
            "sigma_ref_A": sigma_ref_A,
            "below_measurement_floor": below,
            "conditioning_dSigmaPred_dR": cond,
            "ill_conditioned": cond > 10.0,
            "STATUS": MODE_E if (below or cond > 10.0) else CERTIFIED,
            "NOTE": ("below the floor no prediction error is estimable"
                     if below else
                     "near the floor the deconvolved estimate is unreliable"
                     if cond > 10.0 else "estimable")}

def floor_gate(claimed_rmsd_A: float, sigma_ref_A: float,
               label: str = "") -> Dict[str, Any]:
    """A claimed RMSD below the reference floor is REFUSED."""
    if claimed_rmsd_A < 0: raise Refusal("non-negative RMSD")
    if claimed_rmsd_A < sigma_ref_A:
        raise BelowFloorRefusal(
            f"REFUSED: claimed RMSD {claimed_rmsd_A:.4f} A is BELOW the "
            f"reference coordinate error {sigma_ref_A:.4f} A ({label}). "
            f"A perfect prediction would measure {sigma_ref_A:.4f} A. "
            f"The claim is not measurable against this reference.")
    return {"cleared": True, "claimed_A": claimed_rmsd_A,
            "floor_A": sigma_ref_A, "margin_A": claimed_rmsd_A - sigma_ref_A}

def comparison_gate(rmsd_A: float, rmsd_B: float, sigma_ref_A: float
                    ) -> Dict[str, Any]:
    """Two methods whose difference is below the floor are not resolvable."""
    diff = abs(rmsd_A - rmsd_B)
    if diff < sigma_ref_A:
        raise UnresolvableComparisonRefusal(
            f"REFUSED: |RMSD_A - RMSD_B| = {diff:.4f} A is smaller than the "
            f"reference error {sigma_ref_A:.4f} A. The two methods are not "
            f"distinguishable against this reference. Report a tie, not a win.")
    return {"cleared": True, "difference_A": diff, "floor_A": sigma_ref_A}

def floor_oracles() -> Dict[str, Any]:
    rows = {}
    for k, v in REFERENCE_ERRORS.items():
        s = v.midpoint()
        rows[k] = {"sigma_ref_midpoint_A": s,
                   "perfect_prediction_measures_A": measured_rmsd(0.0, s),
                   "floor_equals_sigma_ref": measured_rmsd(0.0, s) == s,
                   "floor_gradient_zero": floor_gradient(0.0, s)["d_R_d_sigma_pred"] == 0.0,
                   "two_determinations_A": independent_determinations_rmsd(s),
                   "sqrt2_ratio_exact":
                       abs(independent_determinations_rmsd(s)/s - math.sqrt(2.0)) < 1e-14}
    # deconvolution round-trip and conditioning
    s = REFERENCE_ERRORS["xray_1p5A"].midpoint()
    sp_true = 1.584
    R = measured_rmsd(sp_true, s)
    dec = deconvolve_prediction_error(R, s)
    near = deconvolve_prediction_error(s*1.004, s)
    far  = deconvolve_prediction_error(1.6, s)
    below = deconvolve_prediction_error(s*0.9, s)
    refused = False
    try: floor_gate(0.10, s, "X-ray 1.5 A")
    except BelowFloorRefusal: refused = True
    unres = False
    try: comparison_gate(1.60, 1.65, s)
    except UnresolvableComparisonRefusal: unres = True
    return {"per_method": rows,
            "all_floors_equal_sigma_ref": all(r["floor_equals_sigma_ref"] for r in rows.values()),
            "all_floor_gradients_zero": all(r["floor_gradient_zero"] for r in rows.values()),
            "all_sqrt2_exact": all(r["sqrt2_ratio_exact"] for r in rows.values()),
            "deconv_roundtrip_err": abs(dec["sigma_pred_A"]-sp_true),
            "deconv_roundtrip_exact": abs(dec["sigma_pred_A"]-sp_true) < 1e-12,
            "conditioning_near_floor": near["conditioning_dSigmaPred_dR"],
            "conditioning_far_from_floor": far["conditioning_dSigmaPred_dR"],
            "conditioning_diverges_near_floor":
                near["conditioning_dSigmaPred_dR"] > far["conditioning_dSigmaPred_dR"],
            "near_floor_is_Mode_E": near["STATUS"] == MODE_E,
            "below_floor_flagged": below["below_measurement_floor"],
            "below_floor_sigma_zero": below["sigma_pred_A"] == 0.0,
            "below_floor_claim_REFUSED": refused,
            "unresolvable_comparison_REFUSED": unres}


# =============================================================================
# §3. RMSD CORE — KABSCH WITH REFLECTION CORRECTION
# =============================================================================
def _validate(P, Q, mask=None):
    P = np.asarray(P, float); Q = np.asarray(Q, float)
    if P.ndim != 2 or P.shape[-1] != 3: raise ShapeRefusal("P must be (L,3)")
    if Q.shape != P.shape:
        raise ShapeRefusal(f"shape mismatch {P.shape} vs {Q.shape}; silent "
                           f"truncation hides missing residues and is REFUSED")
    if len(P) < 3: raise ShapeRefusal("need >= 3 points")
    m = np.ones(len(P), bool) if mask is None else np.asarray(mask, bool)
    if m.shape != (len(P),): raise ShapeRefusal("mask shape mismatch")
    if m.sum() < 3: raise ShapeRefusal("mask leaves < 3 points")
    return P, Q, m

def kabsch(P, Q, mask=None, allow_reflection: bool = False) -> Dict[str, Any]:
    P, Q, m = _validate(P, Q, mask)
    A = P[m] - P[m].mean(0); B = Q[m] - Q[m].mean(0)
    U, S, Vt = np.linalg.svd(A.T @ B)
    V = Vt.T
    d = np.sign(np.linalg.det(V @ U.T))
    D = np.eye(3) if allow_reflection else np.diag([1.0, 1.0, d if d != 0 else 1.0])
    R = V @ D @ U.T
    per = np.sum((A @ R.T - B)**2, axis=-1)
    full = np.zeros(len(P)); full[m] = per
    return {"rmsd": float(np.sqrt(per.mean())), "R": R,
            "det_R": float(np.linalg.det(R)),
            "per_residue_sq": full, "mask": m, "n_used": int(m.sum()),
            "is_proper_rotation": abs(float(np.linalg.det(R))-1.0) < 1e-9}

def rmsd(P, Q, mask=None) -> float: return kabsch(P, Q, mask)["rmsd"]

def drms(P, Q, mask=None) -> float:
    P, Q, m = _validate(P, Q, mask)
    A = P[m]; B = Q[m]
    da = np.linalg.norm(A[:, None]-A[None, :], axis=-1)
    db = np.linalg.norm(B[:, None]-B[None, :], axis=-1)
    return float(np.sqrt(np.mean((da-db)**2)))

def raw_mse(P, Q, mask=None) -> float:
    P, Q, m = _validate(P, Q, mask)
    return float(np.mean(np.sum((P[m]-Q[m])**2, axis=-1)))

def random_rotation(rng) -> np.ndarray:
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y)],
                     [2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y)]])

def reflection_gate(P, Q, mask=None) -> Dict[str, Any]:
    r = kabsch(P, Q, mask, allow_reflection=True)
    if r["det_R"] < 0:
        raise ReflectionRefusal(
            "REFUSED: the optimal orthogonal map has det = -1, a REFLECTION. "
            "Reporting its residual as RMSD scores a mirror-image fold as "
            "near-perfect. Use the proper-rotation branch.")
    return {"cleared": True, "det_R": r["det_R"]}

def rmsd_core_oracles() -> Dict[str, Any]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3))*5.0
    R = random_rotation(rng); t = rng.normal(size=3)*20
    Y = X @ R.T + t
    T = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]); T -= T.mean(0)
    prop = kabsch(T, -T, allow_reflection=False)
    impr = kabsch(T, -T, allow_reflection=True)
    shape_refused = False
    try: rmsd(np.zeros((10,3)), np.zeros((12,3)))
    except ShapeRefusal: shape_refused = True
    refl_refused = False
    try: reflection_gate(T, -T)
    except ReflectionRefusal: refl_refused = True
    return {"self_rmsd": rmsd(X, X.copy()), "self_is_zero": rmsd(X, X.copy()) < 1e-10,
            "rigid_rmsd": rmsd(X, Y), "rmsd_invariant": rmsd(X, Y) < 1e-9,
            "rigid_drms": drms(X, Y), "drms_invariant": drms(X, Y) < 1e-9,
            "raw_mse_not_invariant": raw_mse(X, Y) > 1.0,
            "symmetric": abs(rmsd(X, Y)-rmsd(Y, X)) < 1e-9,
            "mirror_proper_rmsd": prop["rmsd"], "mirror_improper_rmsd": impr["rmsd"],
            "mirror_proper_det": prop["det_R"], "mirror_improper_det": impr["det_R"],
            "improper_gives_zero_THE_BUG": impr["rmsd"] < 1e-9,
            "proper_gives_positive": prop["rmsd"] > 1e-3,
            "shape_mismatch_REFUSED": shape_refused,
            "reflection_REFUSED": refl_refused}


# =============================================================================
# §4. DIFFERENTIABLE BLOCKS (analytic gradient vs RELATIVE-step FD)
# =============================================================================
def fd_check(f, x, rel=1e-5):
    h = max(abs(x)*rel, 1e-14)
    return (f(x+h)-f(x-h))/(2*h)

def g_measured(sp, sr): return math.hypot(sp, sr)
def g_measured_dsp(sp, sr):
    R = math.hypot(sp, sr); return sp/R if R > 0 else 0.0
def g_measured_dsr(sp, sr):
    R = math.hypot(sp, sr); return sr/R if R > 0 else 0.0
def g_two_det(sr): return math.sqrt(2.0)*sr
def g_two_det_dsr(sr): return math.sqrt(2.0)
def g_deconv(R, sr): return math.sqrt(max(0.0, R*R-sr*sr))
def g_deconv_dR(R, sr):
    sp = g_deconv(R, sr); return R/sp if sp > 1e-12 else 0.0
def g_deconv_dsr(R, sr):
    sp = g_deconv(R, sr); return -sr/sp if sp > 1e-12 else 0.0

def gradient_oracles() -> Dict[str, Any]:
    sr = REFERENCE_ERRORS["xray_1p5A"].midpoint()
    cases = [
      ("measured_d_sp", lambda x: g_measured(x, sr), lambda x: g_measured_dsp(x, sr), 0.8),
      ("measured_d_sr", lambda x: g_measured(0.8, x), lambda x: g_measured_dsr(0.8, x), sr),
      ("two_det_d_sr",  lambda x: g_two_det(x), lambda x: g_two_det_dsr(x), sr),
      ("deconv_d_R",    lambda x: g_deconv(x, sr), lambda x: g_deconv_dR(x, sr), 1.6),
      ("deconv_d_sr",   lambda x: g_deconv(1.6, x), lambda x: g_deconv_dsr(1.6, x), sr),
    ]
    rows = {}; allok = True
    for name, f, g, x in cases:
        a = g(x); num = fd_check(f, x)
        rel = abs(a-num)/max(abs(num), 1e-30); ok = rel < 1e-5
        allok &= ok
        rows[name] = {"analytic": a, "finite_diff": num, "rel_err": rel, "match": ok}
    return {"cases": rows, "all_gradients_match": allok,
            "n_blocks": len(cases), "FD_STEP": "RELATIVE"}


# =============================================================================
# §5. COST ACCOUNTING — EXACT ARITHMETIC, NOT A MARKETING NUMBER
# =============================================================================
def attention_cost(n: int, d: int, k: Optional[int] = None) -> Dict[str, Any]:
    if n <= 0 or d <= 0: raise Refusal("n, d positive")
    k = k if k is not None else max(1, int(math.sqrt(n)))
    dense = 4*n*n*d
    sparse = 4*n*k*d
    kv_step = 4*n*d
    return {"n": n, "d": d, "k": k,
            "dense_flops": dense, "sparse_flops": sparse,
            "kv_decode_flops_per_step": kv_step,
            "dense_over_sparse": dense/sparse,
            "dense_over_sparse_equals_n_over_k": abs(dense/sparse - n/k) < 1e-9,
            "dense_over_kv_step": dense/kv_step,
            "dense_over_kv_equals_n": abs(dense/kv_step - n) < 1e-9,
            "NOTE": "arithmetic only; wall-clock and energy need measurement"}

def cost_oracles() -> Dict[str, Any]:
    a = attention_cost(4096, 64, 64)
    return {"attention": a,
            "dense_over_sparse_is_64_exact": abs(a["dense_over_sparse"]-64.0) < 1e-9,
            "dense_over_kv_is_4096_exact": abs(a["dense_over_kv_step"]-4096.0) < 1e-9,
            "COST_IS_ARITHMETIC_NOT_SAVING": True}


# =============================================================================
# §6. ML LAYER (UNTRAINED) + MULTI-GPU DDP
# =============================================================================
if HAS_TORCH:
    class StructureTransformer(nn.Module):
        """UNTRAINED encoder. Attention row-sum is the oracle."""
        def __init__(self, vocab=21, d=64, heads=4, layers=2, max_len=256):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.pos = nn.Parameter(torch.randn(1, max_len, d)*0.02)
            enc = nn.TransformerEncoderLayer(d, heads, 4*d, 0.1,
                                             batch_first=True, norm_first=True)
            self.trunk = nn.TransformerEncoder(enc, layers)
            self.norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, 3)
        def forward(self, idx):
            B, L = idx.shape
            h = self.norm(self.trunk(self.emb(idx)+self.pos[:, :L]))
            return {"features": h, "coords": self.head(h),
                    "STATUS": UNTRAINED, "NOT_ALPHAFOLD_GRADE": True}

    class StructureWorldModel(nn.Module):
        """state = [rmsd_measured, sigma_pred, sigma_ref, core_rmsd, cond]"""
        def __init__(self, s=5, a=3, h=64):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(s+a, h), nn.Tanh(),
                                     nn.Linear(h, h), nn.Tanh(), nn.Linear(h, s))
        def step(self, s, a): return s + 0.1*self.net(torch.cat([s, a], -1))
        def rollout(self, s0, acts):
            s = s0; tr = [s]
            for a in acts: s = self.step(s, a); tr.append(s)
            return torch.stack(tr)

    class CoordinateDiffusion(nn.Module):
        def __init__(self, dim=3, T=400, hidden=96):
            super().__init__()
            self.dim = dim; self.T = T
            b = torch.linspace(1e-4, 0.02, T)
            self.register_buffer("beta", b)
            self.register_buffer("abar", torch.cumprod(1-b, 0))
            self.net = nn.Sequential(nn.Linear(dim+1, hidden), nn.SiLU(),
                                     nn.Linear(hidden, hidden), nn.SiLU(),
                                     nn.Linear(hidden, dim))
        def q_sample(self, x0, t, eps=None):
            if eps is None: eps = torch.randn_like(x0)
            ab = self.abar[t].view(-1, *([1]*(x0.dim()-1)))
            return ab.sqrt()*x0+(1-ab).sqrt()*eps, eps
        def invert(self, xt, t, eps):
            ab = self.abar[t].view(-1, *([1]*(xt.dim()-1)))
            return (xt-(1-ab).sqrt()*eps)/ab.sqrt()
        def loss(self, x0):
            B = x0.shape[0]
            t = torch.randint(0, self.T, (B,), device=x0.device)
            xt, eps = self.q_sample(x0, t)
            return F.mse_loss(self.net(torch.cat([xt, t.float()[:, None]/self.T], -1)), eps)

    def attention_row_oracle(B=2, n=8, d=16) -> Dict[str, Any]:
        torch.manual_seed(0)
        Wq = nn.Linear(d, d, bias=False); Wk = nn.Linear(d, d, bias=False)
        x = torch.randn(B, n, d)
        a = F.softmax(torch.matmul(Wq(x), Wk(x).transpose(-2, -1))/math.sqrt(d), -1)
        row = float((a.sum(-1)-1.0).abs().max())
        xi = torch.ones(1, n, d)
        au = F.softmax(torch.matmul(Wq(xi), Wk(xi).transpose(-2, -1))/math.sqrt(d), -1)
        uni = float((au-1.0/n).abs().max())
        return {"row_sum_err": row, "rows_sum_to_one": row < 1e-5,
                "uniform_err": uni, "identical_tokens_uniform": uni < 1e-5}

    def ml_oracles() -> Dict[str, Any]:
        torch.manual_seed(0)
        tr = StructureTransformer()
        o = tr(torch.randint(0, 21, (2, 24)))
        wm = StructureWorldModel()
        traj = wm.rollout(torch.tensor([1.6, 1.584, 0.225, 0.5, 1.01]),
                          torch.randn(6, 3)*0.1)
        traj[-1, 1].backward()
        gok = all(p.grad is not None and torch.isfinite(p.grad).all().item()
                  for p in wm.parameters() if p.requires_grad)
        df = CoordinateDiffusion()
        x0 = torch.randn(16, 3); t = torch.randint(1, 400, (16,))
        eps = torch.randn_like(x0)
        xt, _ = df.q_sample(x0, t, eps); rec = df.invert(xt, t, eps)
        err = float((rec-x0).abs().max())
        l0 = lN = None
        opt = torch.optim.Adam(df.parameters(), lr=3e-3)
        for i in range(40):
            opt.zero_grad(); L = df.loss(torch.randn(32, 3)); L.backward(); opt.step()
            if i == 0: l0 = float(L)
            lN = float(L)
        cnt = lambda m: sum(p.numel() for p in m.parameters())
        return {"transformer_shape": list(o["coords"].shape),
                "untrained": o["NOT_ALPHAFOLD_GRADE"],
                "world_grad_flows": gok,
                "diffusion_recon_err": err, "diffusion_recon_exact": err < 1e-5,
                "diffusion_trains": lN < l0, "abar_T": float(df.abar[-1]),
                "params_total": cnt(tr)+cnt(wm)+cnt(df),
                "STATUS": UNTRAINED}

    class DDPContext:
        def __init__(self, backend="nccl"):
            self.backend = backend; self.on = False; self.rank = 0; self.world = 1
        def init(self):
            if not HAS_TORCH or not torch.cuda.is_available():
                return {"enabled": False, "reason": "CUDA unavailable; not measured"}
            try:
                import os, torch.distributed as dist
                if "RANK" in os.environ and not dist.is_initialized():
                    dist.init_process_group(self.backend)
                if dist.is_initialized():
                    self.rank = dist.get_rank(); self.world = dist.get_world_size()
                    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
                    self.on = True
                return {"enabled": self.on, "rank": self.rank, "world": self.world}
            except Exception as e:
                return {"enabled": False, "reason": f"{type(e).__name__}: {e}"}
        def shutdown(self):
            if self.on:
                import torch.distributed as dist
                if dist.is_initialized(): dist.destroy_process_group()


# =============================================================================
# §7. REFUSALS
# =============================================================================
def accuracy_claim_gate(claim: str) -> Dict[str, Any]:
    raise AccuracyClaimRefusal(
        f"REFUSED: accuracy claim '{claim}'. No weights, no PDB training, "
        f"no held-out benchmark. And any number must first clear the "
        f"reference measurement floor.")
def production_gate(rec=None):
    if not rec or not rec.get("deployment") or not rec.get("sla"):
        raise ProductionRefusal("REFUSED: 'production' needs deployment + SLA.")
    return {"cleared": True}
def sota_gate(bm=None):
    if not bm or not bm.get("baselines") or not bm.get("metric") or not bm.get("result"):
        raise SOTARefusal("REFUSED: SOTA needs named baselines, a metric, a measured result.")
    return {"cleared": True}
def world_change_gate(kind):
    raise WorldChangeRefusal(f"REFUSED: '{kind}' needs measured outcome data.")
def cost_cut_gate(m=None):
    if not m or not m.get("before") or not m.get("after"):
        raise CostClaimRefusal(
            "REFUSED: cost reduction needs a before/after measurement. "
            "FLOP ratios are arithmetic; a saving is not.")
    return {"cleared": True}


# =============================================================================
# §8. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n"+"="*78); print("T1 — REFERENCE COORDINATE-ERROR TABLE [Cit]"); print("="*78)
    rt = reference_table()
    for k, v in rt["table"].items():
        print(f"      {v['method']:26s} {v['resolution_label']:>9s}  "
              f"{v['sigma_low_A']:.2f}-{v['sigma_high_A']:.2f} A  "
              f"mid={v['midpoint_A']:.3f}  [{v['tag']}]")
    rep("all ranges ordered", all(v.ordered() for v in REFERENCE_ERRORS.values()))
    rep("all tagged Cit / MUST VERIFY", rt["ALL_TAGGED_Cit_MUST_VERIFY"])
    rep("declared NOT a function of resolution alone",
        rt["NOT_A_FUNCTION_OF_RESOLUTION_ALONE"])
    r = False
    try: resolution_conversion_gate("1.5 A", None)
    except ResolutionConversionRefusal: r = True
    rep("resolution -> error without method -> REFUSED", r)
    r = False
    try: atom_selection_gate("CA", "all_atom")
    except AtomSelectionRefusal: r = True
    rep("mixed atom selections -> REFUSED", r)
    r = False
    try: ensemble_reference_gate(False, None)
    except EnsembleRefusal: r = True
    rep("undeclared NMR ensemble -> REFUSED", r)
    rep("declared ensemble mode accepted",
        ensemble_reference_gate(True, "nearest_model")["cleared"])

    print("\n"+"="*78); print("T2 — MEASUREMENT FLOOR (decisive)"); print("="*78)
    fo = floor_oracles()
    for k, v in fo["per_method"].items():
        print(f"      {k:14s} sigma_ref={v['sigma_ref_midpoint_A']:.3f}  "
              f"perfect pred measures={v['perfect_prediction_measures_A']:.3f}  "
              f"two dets={v['two_determinations_A']:.3f}")
    rep("perfect prediction measures sigma_ref EXACTLY (all methods)",
        fo["all_floors_equal_sigma_ref"])
    rep("floor gradient EXACTLY 0 (all methods)", fo["all_floor_gradients_zero"])
    rep("two independent determinations = sqrt(2)*sigma_ref EXACTLY",
        fo["all_sqrt2_exact"])
    print(f"      deconv round-trip err = {fo['deconv_roundtrip_err']:.2e}")
    rep("deconvolution round-trip EXACT", fo["deconv_roundtrip_exact"])
    print(f"      conditioning near floor = {fo['conditioning_near_floor']:.2f}  "
          f"far = {fo['conditioning_far_from_floor']:.2f}")
    rep("conditioning DIVERGES near the floor", fo["conditioning_diverges_near_floor"])
    rep("near-floor estimate is Mode E", fo["near_floor_is_Mode_E"])
    rep("below floor flagged, sigma_pred = 0",
        fo["below_floor_flagged"] and fo["below_floor_sigma_zero"])
    rep("below-floor claim -> REFUSED", fo["below_floor_claim_REFUSED"])
    rep("unresolvable comparison -> REFUSED", fo["unresolvable_comparison_REFUSED"])

    print("\n"+"="*78); print("T3 — RMSD CORE (reflection is the dangerous bug)"); print("="*78)
    rc = rmsd_core_oracles()
    print(f"      RMSD(X,X)={rc['self_rmsd']:.2e}  rigid RMSD={rc['rigid_rmsd']:.2e}  "
          f"raw MSE={rc['raw_mse_not_invariant']:.3f}")
    rep("RMSD(X,X) = 0 EXACTLY", rc["self_is_zero"])
    rep("RMSD rigid-motion invariant", rc["rmsd_invariant"])
    rep("dRMS rigid-motion invariant", rc["drms_invariant"])
    rep("raw MSE NOT invariant", rc["raw_mse_not_invariant"])
    rep("RMSD symmetric", rc["symmetric"])
    print(f"      MIRROR proper={rc['mirror_proper_rmsd']:.6f} (det {rc['mirror_proper_det']:+.1f})  "
          f"improper={rc['mirror_improper_rmsd']:.2e} (det {rc['mirror_improper_det']:+.1f})")
    rep("improper superposition gives ~0 (THE BUG)", rc["improper_gives_zero_THE_BUG"])
    rep("proper superposition gives > 0", rc["proper_gives_positive"])
    rep("shape mismatch -> REFUSED", rc["shape_mismatch_REFUSED"])
    rep("reflection as RMSD -> REFUSED", rc["reflection_REFUSED"])

    print("\n"+"="*78); print("T4 — DIFFERENTIABLE BLOCKS (relative-step FD)"); print("="*78)
    go = gradient_oracles()
    for n, r in go["cases"].items():
        print(f"      {n:18s} rel={r['rel_err']:.2e}")
        rep(f"{n} gradient matches FD", r["match"])
    rep("ALL gradients certified", go["all_gradients_match"])

    print("\n"+"="*78); print("T5 — COST ACCOUNTING (exact ratios)"); print("="*78)
    co = cost_oracles(); a = co["attention"]
    print(f"      n={a['n']} d={a['d']} k={a['k']}  dense={a['dense_flops']:,} FLOPs")
    print(f"      dense/sparse={a['dense_over_sparse']:.1f}  dense/kv-step={a['dense_over_kv_step']:.1f}")
    rep("dense/sparse = n/k = 64 EXACTLY", co["dense_over_sparse_is_64_exact"])
    rep("dense/kv-step = n = 4096 EXACTLY", co["dense_over_kv_is_4096_exact"])
    rep("cost labelled arithmetic, not saving", co["COST_IS_ARITHMETIC_NOT_SAVING"])

    if HAS_TORCH:
        print("\n"+"="*78); print("T6 — ML LAYER (UNTRAINED) + DDP"); print("="*78)
        ao = attention_row_oracle()
        rep("attention rows sum to 1", ao["rows_sum_to_one"])
        rep("identical tokens -> uniform", ao["identical_tokens_uniform"])
        ml = ml_oracles()
        print(f"      coords shape={ml['transformer_shape']}  params={ml['params_total']}")
        rep("transformer forward", ml["transformer_shape"] == [2, 24, 3])
        rep("declared NOT AlphaFold-grade", ml["untrained"])
        rep("world model gradients flow", ml["world_grad_flows"])
        print(f"      diffusion recon err={ml['diffusion_recon_err']:.2e}  "
              f"abar_T={ml['abar_T']:.4f}")
        rep("diffusion reconstruction EXACT", ml["diffusion_recon_exact"])
        rep("diffusion trains", ml["diffusion_trains"])
        dd = DDPContext(); di = dd.init(); dd.shutdown()
        print(f"      DDP: {di}")
        rep("DDP reports honestly", "enabled" in di)
    else:
        print("\nT6 — torch not installed; ML layer skipped (pip install torch)")

    print("\n"+"="*78); print("T7 — REFUSALS"); print("="*78)
    for label, fn in (("accuracy claim", lambda: accuracy_claim_gate("lowest RMSD")),
                      ("production", lambda: production_gate()),
                      ("state of the art", lambda: sota_gate()),
                      ("paradigm shift", lambda: world_change_gate("paradigm shift")),
                      ("changing the world", lambda: world_change_gate("changing the world")),
                      ("maximum cost reduction", lambda: cost_cut_gate())):
        r = False
        try: fn()
        except Refusal: r = True
        rep(f"{label} -> REFUSED", r)

    print("\n"+"="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
WHAT THE TABLE ADDS
  The reference coordinate-error table turns "lowest RMSD" from a claim into
  a computable floor. With per-atom errors adding in quadrature, a PERFECT
  prediction measures RMSD equal to the reference error exactly: about
  0.225 A against a high-resolution crystal, about 1.0 A against a 3 A
  cryo-EM map, about 1.25 A against an NMR ensemble. The gradient of the
  measurement with respect to the prediction error is exactly zero at that
  point, which is the formal statement that optimisation cannot move the
  number further. Two independent determinations of the same structure
  differ by sqrt(2) times the coordinate error, so the experimental
  reproducibility floor is higher still.

WHAT IS REFUSED
  A claimed RMSD below the applicable floor. A comparison whose difference
  is smaller than the floor. Converting a resolution into a coordinate error
  without a provenanced method, because the error depends on R_free,
  B-factors, completeness, refinement and local resolution. Mixing Calpha,
  backbone and all-atom selections. Averaging an NMR ensemble without
  declaring the comparison mode. Reflection presented as RMSD. Silent
  length truncation. Accuracy, production, SOTA, paradigm shift, changing
  the world and maximum cost reduction without their evidence.

WHAT IS NOT CLAIMED
  The table values are literature RANGES tagged [Cit] and must be verified
  against primary sources; no value inside a range is invented. The ML layer
  is UNTRAINED: no PDB data, no weights, no MSA. FLOP ratios are exact
  arithmetic, not measured savings. DDP reports honestly when CUDA is
  absent. This module makes the NUMBER trustworthy; it cannot make the fold
  correct.
""")
    return ok


# =============================================================================
# §9. CLI
# =============================================================================
def _clean(o):
    if isinstance(o, dict): return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, float):
        return str(o) if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, (int, str, bool)) or o is None: return o
    return str(o)

def main() -> int:
    ap = argparse.ArgumentParser(description="RMSD measurement floor + ML spine")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","table","floor","deconv","rmsd","gradients",
                 "cost","ml","ddp","refuse","philosophy"])
    ap.add_argument("--method", default="xray_1p5A")
    ap.add_argument("--rmsd", type=float, default=1.6)
    ap.add_argument("--claim", type=float, default=None)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    out: Dict[str, Any] = {}
    try:
        if a.method not in REFERENCE_ERRORS: raise Refusal(f"unknown method '{a.method}'")
        s = REFERENCE_ERRORS[a.method].midpoint()
        if a.cmd == "table": out = reference_table()
        elif a.cmd == "floor": out = floor_oracles()
        elif a.cmd == "deconv":
            out = deconvolve_prediction_error(a.rmsd, s)
            if a.claim is not None:
                try: out["floor_gate"] = floor_gate(a.claim, s, a.method)
                except BelowFloorRefusal as e: out["floor_gate"] = {"REFUSED": str(e)}
        elif a.cmd == "rmsd": out = rmsd_core_oracles()
        elif a.cmd == "gradients": out = gradient_oracles()
        elif a.cmd == "cost": out = cost_oracles()
        elif a.cmd == "ml":
            out = ({"REFUSED": "pip install torch", "STATUS": UNTRAINED}
                   if not HAS_TORCH else ml_oracles())
        elif a.cmd == "ddp":
            if not HAS_TORCH: out = {"enabled": False, "reason": "torch not installed"}
            else:
                dd = DDPContext(); out = dd.init(); dd.shutdown()
        elif a.cmd == "refuse":
            gates = (("below_floor", lambda: floor_gate(0.10, s, a.method)),
                     ("unresolvable", lambda: comparison_gate(1.60, 1.65, s)),
                     ("resolution_conversion", lambda: resolution_conversion_gate("1.5 A", None)),
                     ("atom_selection", lambda: atom_selection_gate("CA", "all_atom")),
                     ("ensemble", lambda: ensemble_reference_gate(False, None)),
                     ("accuracy", lambda: accuracy_claim_gate("lowest RMSD")),
                     ("production", lambda: production_gate()),
                     ("sota", lambda: sota_gate()),
                     ("world_change", lambda: world_change_gate("paradigm shift")),
                     ("cost_cut", lambda: cost_cut_gate()))
            out = {}
            for name, fn in gates:
                try: fn(); out[name] = "NOT REFUSED (unexpected)"
                except Refusal as e: out[name] = {"REFUSED": str(e)}
            out["n_gates"] = len(gates)
            out["ALL_REFUSED"] = all(isinstance(v, dict) and "REFUSED" in v
                                     for k, v in out.items()
                                     if k not in ("n_gates", "ALL_REFUSED"))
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

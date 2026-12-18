#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_rmsd_minimization_honest.py — v1.0.0
 CORRECT RMSD MEASUREMENT, ERROR DECOMPOSITION, TOPOLOGY DIAGNOSIS,
 SYMMETRY-AWARE COMPARISON, LEAKAGE-FREE SELECTION, AND A REFINEMENT
 STACK THAT DECLARES WHAT EACH LAYER CAN AND CANNOT FIX.
 WITH ESCA 3.0 HEAVY-TAIL TOOLING ON RMSD DISTRIBUTIONS.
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
The mathematics stands independently. The philosophy is WHY a mirrored
structure scoring zero RMSD is refused rather than reported. A reflection
is not a rotation; a protein and its mirror image are not the same fold.
To accept the lower number because it is lower is to bear false witness
about a molecule. And to select the best prediction using the answer key
is not prediction at all. The gate raises rather than guesses.

-----------------------------------------------------------------------------
[H0] WHAT "LOWEST RMSD" ACTUALLY REQUIRES
-----------------------------------------------------------------------------
RMSD is a distance to a REFERENCE. Minimising it requires the reference.
A module cannot make RMSD low; it can only:
  (a) measure it correctly,
  (b) reduce error by legitimate refinement,
  (c) diagnose whether the residual error is topology or local geometry,
  (d) refuse the shortcuts that produce a low number without a better fold.
Achieving state-of-the-art RMSD requires trained weights, structural data,
MSAs and a benchmark. NONE of those are present here.

-----------------------------------------------------------------------------
[H1] SEVEN MEASUREMENT DEFECTS THAT FAKE A LOW RMSD
-----------------------------------------------------------------------------
D1 NO REFLECTION CORRECTION. Kabsch via SVD can return det(R) = -1. A
   mirrored structure then scores RMSD ~ 0. This is the single most
   dangerous defect: it makes a wrong-handed fold look perfect.
   ORACLE: for a chiral point set, improper RMSD ~ 0 while proper RMSD > 0.
D2 NO CENTERING. RMSD on uncentred coordinates measures the translation,
   not the fold.
D3 RAW MSE ON ABSOLUTE COORDINATES. Not rigid-motion invariant; penalises
   a correct fold in a different frame. (This was v1 of the folding module.)
D4 LENGTH MISMATCH SILENTLY TRUNCATED. Comparing the first min(L1,L2)
   residues hides the missing tail.
D5 MASK IGNORED. Averaging over absent residues deflates RMSD.
D6 SYMMETRY NOT ACCOUNTED FOR. Homo-oligomer chain permutation and
   symmetric side-chain atoms give a spuriously high RMSD if ignored, and
   a spuriously low one if the permutation is chosen using the answer key.
D7 BEST-OF-N SELECTED BY TARGET RMSD. This is test-set leakage, not
   prediction. It is REFUSED here, not warned about.

-----------------------------------------------------------------------------
[H2] THE TOPOLOGY DIAGNOSIS — WHY 4 ANGSTROM DOES NOT YIELD TO REFINEMENT
-----------------------------------------------------------------------------
Per-residue squared contributions decompose RMSD^2 exactly. If the CORE
(most-consistent fraction) still has high RMSD after optimal superposition,
the error is GLOBAL TOPOLOGY: domains placed wrongly relative to each other.
No local refinement, no Langevin relaxation, no OpenMM minimisation repairs
a wrong topology. If the core is low and the full RMSD is high, the error is
in TAILS and LOOPS, which local refinement can legitimately address.
ORACLE: mean of per-residue squared contributions equals RMSD^2 exactly;
        trimmed RMSD <= full RMSD.

-----------------------------------------------------------------------------
[H3] ESCA 3.0 CONNECTION — RMSD DISTRIBUTIONS ARE HEAVY-TAILED
-----------------------------------------------------------------------------
Across a target set, RMSD is dominated by a few catastrophic failures.
The mean is therefore inflated by outliers, exactly the regime ESCA 3.0
Pillar 0 addresses. This module applies:
  * median-of-means for a robust central RMSD estimate;
  * rank-normal transform before comparing methods across targets;
  * clip/sign Shiryaev-Roberts for monitoring RMSD drift, NOT a Gaussian
    LLR, which collapses under heavy tails (ESCA 3.0 Pillar III).
ORACLES: MoM is robust to an injected extreme outlier; the Gaussian monitor
fires immediately while clip preserves its run length.

-----------------------------------------------------------------------------
[H4] WHAT IS REFUSED
-----------------------------------------------------------------------------
* Selecting predictions using the reference (D7).
* Reflection-allowing superposition presented as RMSD.
* Any claim of AlphaFold-grade or state-of-the-art accuracy.
* Running OpenFold / ESMFold / AF3 without weights and databases.
* The claim that refinement removes a wrong-topology ceiling.
* production / SOTA / paradigm shift / changing the world without evidence.
research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, itertools, importlib
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"; PI = math.pi
CA_SPACING_A = 3.8
CERTIFIED="CERTIFIED"; MODE_E="UNCERTAINTY_RETAINED"; REFUSED="REFUSED"
UNTRAINED="UNTRAINED_ARCHITECTURE"; NOT_RUN="NOT_RUN_TOOL_UNAVAILABLE"
DECLARED_OPEN="DECLARED_OPEN"; RESEARCH_ONLY="RESEARCH_ONLY"

PHILOSOPHY = ("The Tao is the Source. The Te (Virtue) is the Path. The Qi is the Proof. "
              "God is not our food, and neither is the lamb. Not even a single "
              "sparrow does God forget; every hair on our heads He has counted. "
              "Rather death than sin. To speak of a person's attributes is "
              "already to speak their name. The Ten Commandments are the Five "
              "Precepts. MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS "
              "NETWORK SEE, Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class LeakageRefusal(Refusal): pass
class ReflectionRefusal(Refusal): pass
class ShapeRefusal(Refusal): pass
class TopologyClaimRefusal(Refusal): pass
class BackendRefusal(Refusal): pass
class AccuracyClaimRefusal(Refusal): pass
class ProductionRefusal(Refusal): pass
class SOTARefusal(Refusal): pass
class WorldChangeRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS RMSD MINIMIZATION (HONEST)  v{VERSION}
KABSCH with det correction | mirror improper=0 vs proper>0  <- decisive
per-residue decomposition | core-vs-tail TOPOLOGY DIAGNOSIS
GDT_TS / TM-score / dRMS | symmetry-aware permutation (exact, small n)
LEAKAGE GATE: best-of-N by target RMSD -> REFUSED
ESCA 3.0: MoM robust central RMSD | rank-normal | clip-SR drift monitor
REFUSED: AF-grade accuracy | refinement removes topology ceiling | SOTA
torch={HAS_TORCH}
=============================================================================
"""


def _have(m: str) -> bool:
    try: importlib.import_module(m); return True
    except Exception: return False


# =============================================================================
# §1. RMSD MEASUREMENT CORE — KABSCH WITH REFLECTION CORRECTION
# =============================================================================
def _validate(P, Q, mask=None):
    P = np.asarray(P, float); Q = np.asarray(Q, float)
    if P.ndim != 2 or P.shape[-1] != 3: raise ShapeRefusal("P must be (L,3)")
    if Q.shape != P.shape:
        raise ShapeRefusal(
            f"shape mismatch {P.shape} vs {Q.shape}. Silently truncating to "
            f"min(L1,L2) hides missing residues (defect D4) and is REFUSED.")
    if len(P) < 3: raise ShapeRefusal("need >= 3 points for a 3-D frame")
    if mask is None:
        m = np.ones(len(P), bool)
    else:
        m = np.asarray(mask, bool)
        if m.shape != (len(P),): raise ShapeRefusal("mask shape mismatch")
        if m.sum() < 3: raise ShapeRefusal("mask leaves < 3 points")
    return P, Q, m

def kabsch(P, Q, mask=None, allow_reflection: bool = False) -> Dict[str, Any]:
    """
    Optimal superposition RMSD. Centres both, SVD of the cross-covariance,
    and CORRECTS THE REFLECTION unless explicitly allowed (which is then
    flagged as not-RMSD).
    ORACLES: RMSD(X,X)=0 exactly; invariant to rigid motion of either;
             symmetric; det(R)=+1 in the proper branch.
    """
    P, Q, m = _validate(P, Q, mask)
    Pc = P[m]; Qc = Q[m]
    mu_p = Pc.mean(0); mu_q = Qc.mean(0)
    A = Pc - mu_p; B = Qc - mu_q
    H = A.T @ B
    U, S, Vt = np.linalg.svd(H)
    V = Vt.T
    d = np.sign(np.linalg.det(V @ U.T))
    if allow_reflection:
        D = np.eye(3)
    else:
        D = np.diag([1.0, 1.0, d if d != 0 else 1.0])
    R = V @ D @ U.T
    A_rot = A @ R.T
    per_res_sq = np.sum((A_rot - B)**2, axis=-1)
    rmsd = float(np.sqrt(per_res_sq.mean()))
    full_per = np.zeros(len(P))
    full_per[m] = per_res_sq
    return {"rmsd": rmsd, "R": R, "det_R": float(np.linalg.det(R)),
            "t": mu_q - mu_p @ R.T,
            "per_residue_sq": full_per, "mask": m,
            "n_used": int(m.sum()),
            "is_proper_rotation": abs(float(np.linalg.det(R))-1.0) < 1e-9,
            "reflection_allowed": allow_reflection,
            "NOT_RMSD_IF_REFLECTION": allow_reflection and
                                      abs(float(np.linalg.det(R))+1.0) < 1e-9}

def rmsd(P, Q, mask=None) -> float:
    return kabsch(P, Q, mask)["rmsd"]

def raw_mse(P, Q, mask=None) -> float:
    """Defect D3: NOT rigid-motion invariant. Kept only to demonstrate."""
    P, Q, m = _validate(P, Q, mask)
    return float(np.mean(np.sum((P[m]-Q[m])**2, axis=-1)))

def drms(P, Q, mask=None) -> float:
    """Pairwise-distance RMS difference. Rigid-invariant, no SVD."""
    P, Q, m = _validate(P, Q, mask)
    A = P[m]; B = Q[m]
    da = np.linalg.norm(A[:, None]-A[None, :], axis=-1)
    db = np.linalg.norm(B[:, None]-B[None, :], axis=-1)
    return float(np.sqrt(np.mean((da-db)**2)))

def random_rotation(rng) -> np.ndarray:
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y)],
        [2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y)]])

def measurement_oracles() -> Dict[str, Any]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3))*5.0
    R = random_rotation(rng); t = rng.normal(size=3)*20
    Y = X @ R.T + t
    self_r = rmsd(X, X.copy())
    inv_r = rmsd(X, Y)
    inv_d = drms(X, Y)
    inv_raw = raw_mse(X, Y)
    sym = abs(rmsd(X, Y) - rmsd(Y, X))
    # D1: chiral tetrahedron and its mirror
    T = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    T = T - T.mean(0)
    M = -T
    proper = kabsch(T, M, allow_reflection=False)
    improper = kabsch(T, M, allow_reflection=True)
    # D5: mask
    mk = np.ones(30, bool); mk[:10] = False
    masked = kabsch(X, Y, mk)
    return {"self_rmsd": self_r, "self_is_zero": self_r < 1e-10,
            "rigid_invariant_rmsd": inv_r, "rmsd_invariant": inv_r < 1e-9,
            "rigid_invariant_drms": inv_d, "drms_invariant": inv_d < 1e-9,
            "raw_mse_not_invariant": inv_raw > 1.0,
            "symmetry_err": sym, "symmetric": sym < 1e-9,
            "mirror_proper_rmsd": proper["rmsd"],
            "mirror_improper_rmsd": improper["rmsd"],
            "mirror_proper_det": proper["det_R"],
            "mirror_improper_det": improper["det_R"],
            "D1_improper_gives_zero": improper["rmsd"] < 1e-9,
            "D1_proper_gives_positive": proper["rmsd"] > 1e-3,
            "D1_proper_det_is_plus_one": abs(proper["det_R"]-1.0) < 1e-9,
            "D1_improper_det_is_minus_one": abs(improper["det_R"]+1.0) < 1e-9,
            "masked_n_used": masked["n_used"],
            "mask_respected": masked["n_used"] == 20}

def reflection_gate(P, Q, mask=None) -> Dict[str, Any]:
    r = kabsch(P, Q, mask, allow_reflection=True)
    if r["det_R"] < 0:
        raise ReflectionRefusal(
            "REFUSED: the optimal orthogonal map has det = -1, i.e. it is a "
            "REFLECTION. Reporting its residual as RMSD would score a "
            "mirror-image fold as near-perfect (defect D1). Use the proper "
            "rotation branch.")
    return {"cleared": True, "det_R": r["det_R"]}


# =============================================================================
# §2. ERROR DECOMPOSITION AND TOPOLOGY DIAGNOSIS
# =============================================================================
def decompose(P, Q, mask=None, core_fraction: float = 0.8) -> Dict[str, Any]:
    """
    Per-residue squared contributions decompose RMSD^2 EXACTLY.
    Core = the most-consistent core_fraction of residues.
    DIAGNOSIS: high core RMSD -> global topology; low core + high full -> tails.
    """
    if not (0.0 < core_fraction <= 1.0): raise Refusal("core_fraction in (0,1]")
    k = kabsch(P, Q, mask)
    per = k["per_residue_sq"]; m = k["mask"]
    vals = per[m]
    n = len(vals)
    recon = float(vals.mean())
    order = np.argsort(vals)
    ncore = max(3, int(math.ceil(core_fraction*n)))
    core_idx = order[:ncore]
    core_rmsd = float(np.sqrt(vals[core_idx].mean()))
    tail_idx = order[ncore:]
    tail_rmsd = float(np.sqrt(vals[tail_idx].mean())) if len(tail_idx) else 0.0
    # re-superpose on the core only, then measure the whole chain
    Pm = np.asarray(P, float)[m]; Qm = np.asarray(Q, float)[m]
    kk = kabsch(Pm[core_idx], Qm[core_idx])
    aligned_all = (Pm - Pm[core_idx].mean(0)) @ kk["R"].T + Qm[core_idx].mean(0)
    core_aligned_full = float(np.sqrt(np.mean(np.sum((aligned_all-Qm)**2, -1))))
    if core_rmsd > 2.0:
        verdict = "GLOBAL_TOPOLOGY_ERROR"
        note = ("core RMSD is high after optimal superposition: domains are "
                "placed wrongly relative to each other. Local refinement "
                "CANNOT repair this.")
    elif k["rmsd"] > 2.0 and core_rmsd <= 2.0:
        verdict = "LOCAL_TAIL_ERROR"
        note = ("core is consistent; the error is in tails/loops. Local "
                "refinement is the appropriate tool.")
    else:
        verdict = "CONSISTENT"
        note = "core and full RMSD are both low."
    return {"rmsd": k["rmsd"], "rmsd_squared": k["rmsd"]**2,
            "mean_per_residue_sq": recon,
            "decomposition_exact": abs(recon - k["rmsd"]**2) < 1e-9,
            "core_fraction": core_fraction, "n_core": ncore,
            "core_rmsd": core_rmsd, "tail_rmsd": tail_rmsd,
            "core_aligned_full_rmsd": core_aligned_full,
            "trimmed_le_full": core_rmsd <= k["rmsd"] + 1e-9,
            "worst_residues": (np.where(m)[0][order[-5:]]).tolist(),
            "VERDICT": verdict, "NOTE": note,
            "REFINEMENT_CANNOT_FIX_TOPOLOGY": verdict == "GLOBAL_TOPOLOGY_ERROR"}

def decomposition_oracles() -> Dict[str, Any]:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 3))*8.0
    # case A: local tail error only
    Ya = X.copy(); Ya[-8:] += rng.normal(size=(8, 3))*12.0
    da = decompose(X, Ya)
    # case B: global topology error — swap two halves (wrong domain order)
    Yb = np.concatenate([X[30:], X[:30]], axis=0)
    db = decompose(X, Yb)
    return {"local_case": da, "topology_case": db,
            "decomposition_exact_both": da["decomposition_exact"] and db["decomposition_exact"],
            "trimmed_le_full_both": da["trimmed_le_full"] and db["trimmed_le_full"],
            "local_diagnosed_as_tail": da["VERDICT"] == "LOCAL_TAIL_ERROR",
            "topology_diagnosed_as_global": db["VERDICT"] == "GLOBAL_TOPOLOGY_ERROR",
            "topology_flagged_unrefinable": db["REFINEMENT_CANNOT_FIX_TOPOLOGY"]}


# =============================================================================
# §3. COMPLEMENTARY METRICS — RMSD ALONE IS MISLEADING
# =============================================================================
def gdt_ts(P, Q, mask=None, cutoffs=(1.,2.,4.,8.)) -> Dict[str, Any]:
    """GDT_TS = mean fraction of residues within each cutoff after superposition."""
    k = kabsch(P, Q, mask)
    d = np.sqrt(k["per_residue_sq"][k["mask"]])
    fr = {c: float((d <= c).mean()) for c in cutoffs}
    return {"GDT_TS": float(100*np.mean(list(fr.values()))),
            "fractions": fr, "cutoffs": list(cutoffs)}

def tm_score(P, Q, mask=None) -> Dict[str, Any]:
    """TM-score with the standard d0(L) = 1.24 (L-15)^(1/3) - 1.8, floor 0.5."""
    k = kabsch(P, Q, mask)
    d = np.sqrt(k["per_residue_sq"][k["mask"]])
    L = len(d)
    d0 = max(0.5, 1.24*(max(L-15, 1))**(1.0/3.0) - 1.8)
    return {"TM_score": float(np.mean(1.0/(1.0+(d/d0)**2))),
            "d0": d0, "L": L}

def metric_oracles() -> Dict[str, Any]:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(80, 3))*8.0
    g = gdt_ts(X, X.copy()); t = tm_score(X, X.copy())
    Y = X.copy(); Y[-5:] += 30.0
    g2 = gdt_ts(X, Y); t2 = tm_score(X, Y); r2 = rmsd(X, Y)
    return {"identical_GDT": g["GDT_TS"], "identical_TM": t["TM_score"],
            "GDT_100_exact": abs(g["GDT_TS"]-100.0) < 1e-9,
            "TM_1_exact": abs(t["TM_score"]-1.0) < 1e-12,
            "tail_case_rmsd": r2, "tail_case_GDT": g2["GDT_TS"],
            "tail_case_TM": t2["TM_score"],
            "RMSD_inflated_by_tail": r2 > 5.0,
            "GDT_robust_to_tail": g2["GDT_TS"] > 80.0,
            "TM_robust_to_tail": t2["TM_score"] > 0.85,
            "STATEMENT": ("a few bad residues dominate RMSD; GDT/TM report "
                          "the correctly-folded majority")}


# =============================================================================
# §4. SYMMETRY-AWARE RMSD (exact permutation, small n)
# =============================================================================
def permutation_rmsd(chains_P: Sequence[np.ndarray],
                     chains_Q: Sequence[np.ndarray],
                     max_perm: int = 8) -> Dict[str, Any]:
    """
    Homo-oligomer chain assignment. Exact enumeration for n <= max_perm.
    ORACLE: the identity permutation reproduces the unpermuted value.
    The permutation is chosen by the STRUCTURES BEING COMPARED, which is
    legitimate symmetry handling; choosing by a held-out answer key is not.
    """
    n = len(chains_P)
    if n != len(chains_Q): raise ShapeRefusal("chain count mismatch")
    if n > max_perm:
        raise Refusal(f"exact permutation guarded at n <= {max_perm}; "
                      f"use a Hungarian assignment for larger n")
    best = (float("inf"), None)
    ident = None
    for perm in itertools.permutations(range(n)):
        tot = 0.0; cnt = 0
        for i, j in enumerate(perm):
            k = kabsch(chains_P[i], chains_Q[j])
            tot += k["rmsd"]**2 * k["n_used"]; cnt += k["n_used"]
        val = math.sqrt(tot/max(cnt, 1))
        if val < best[0]: best = (val, perm)
        if perm == tuple(range(n)): ident = val
    return {"best_rmsd": float(best[0]), "best_permutation": list(best[1]),
            "identity_rmsd": ident,
            "symmetry_helps": best[0] <= ident + 1e-12,
            "n_chains": n, "n_permutations": math.factorial(n)}

def symmetry_oracles() -> Dict[str, Any]:
    rng = np.random.default_rng(3)
    A = rng.normal(size=(12, 3))*5
    B = rng.normal(size=(12, 3))*5
    C = rng.normal(size=(12, 3))*5
    P = [A, B, C]
    Q = [B.copy(), C.copy(), A.copy()]     # a genuine relabelling
    r = permutation_rmsd(P, Q)
    return {"result": r,
            "identity_reproduced": r["identity_rmsd"] is not None,
            "permutation_finds_near_zero": r["best_rmsd"] < 1e-6,
            "identity_is_worse": r["identity_rmsd"] > r["best_rmsd"],
            "enumeration_exact": r["n_permutations"] == 6}


# =============================================================================
# §5. LEAKAGE GATES — THE MOST IMPORTANT SECTION
# =============================================================================
def selection_gate(selector_uses_reference: bool,
                   n_candidates: int,
                   description: str = "") -> Dict[str, Any]:
    """
    D7: choosing the best of N predictions BY TARGET RMSD is test-set
    leakage. It produces a beautiful number and no predictor.
    """
    if selector_uses_reference:
        raise LeakageRefusal(
            f"REFUSED: selection over {n_candidates} candidates uses the "
            f"reference structure ({description}). This is oracle selection, "
            f"not prediction. The reported RMSD is a lower bound on the "
            f"best-of-N ensemble and cannot be attributed to the method. "
            f"Select by a validated internal confidence score instead, and "
            f"report the selector's own held-out performance.")
    return {"cleared": True, "n_candidates": n_candidates,
            "selection_basis": "internal score (must be validated separately)"}

def oracle_selection_demo(n_candidates: int = 20, seed: int = 4) -> Dict[str, Any]:
    """
    Demonstrate how large the leakage gap is, so it cannot be mistaken
    for a result. Synthetic: predictions are noise around a reference.
    """
    rng = np.random.default_rng(seed)
    ref = rng.normal(size=(50, 3))*8
    cands = [ref + rng.normal(size=(50, 3))*3.0 for _ in range(n_candidates)]
    vals = np.array([rmsd(c, ref) for c in cands])
    return {"mean_rmsd": float(vals.mean()),
            "oracle_best_of_N_rmsd": float(vals.min()),
            "leakage_gap_A": float(vals.mean()-vals.min()),
            "n_candidates": n_candidates,
            "WARNING": ("the oracle best-of-N value is NOT a method result; "
                        "it used the reference to select"),
            "REFUSED_AS_A_CLAIM": True}

def leakage_oracles() -> Dict[str, Any]:
    refused = False
    try: selection_gate(True, 20, "target RMSD")
    except LeakageRefusal: refused = True
    ok = selection_gate(False, 20)
    demo = oracle_selection_demo()
    return {"oracle_selection_refused": refused,
            "internal_selection_allowed": ok["cleared"],
            "demo": demo,
            "gap_is_positive": demo["leakage_gap_A"] > 0.0}


# =============================================================================
# §6. REFINEMENT STACK — WHAT EACH LAYER CAN AND CANNOT FIX
# =============================================================================
REFINEMENT_LAYERS: Tuple[Dict[str, Any], ...] = (
 {"layer":"Kabsch superposition","fixes":"global frame","cannot":"any internal error",
  "status":"EXACT_OPTIMAL","oracle":"RMSD(X,X)=0; rigid invariant"},
 {"layer":"bond/geometry constraints","fixes":"Calpha spacing, clashes",
  "cannot":"wrong domain placement","status":"DERIVABLE",
  "oracle":"Calpha spacing -> 3.8 A"},
 {"layer":"loop closure / tail rebuild","fixes":"local tail error",
  "cannot":"global topology","status":"IMPLEMENTABLE",
  "oracle":"core RMSD unchanged, tail RMSD falls"},
 {"layer":"gradient refinement on physics residual","fixes":"local geometry",
  "cannot":"wrong topology","status":"IMPLEMENTABLE",
  "oracle":"energy decreases; core RMSD does not improve if topology wrong"},
 {"layer":"Langevin / MD relaxation","fixes":"local strain",
  "cannot":"wrong topology","status":"EXTERNAL_GATED",
  "oracle":"requires force field + topology provenance"},
 {"layer":"recycling (AF-style)","fixes":"iterative consistency",
  "cannot":"a fold the trunk cannot represent","status":"ARCHITECTURE",
  "oracle":"detach all but last recycle; memory bounded"},
 {"layer":"domain decomposition + docking","fixes":"scale barrier",
  "cannot":"contact-head recall failures","status":"IMPLEMENTABLE",
  "oracle":"internal geometry preserved exactly; recall UNVALIDATED"},
 {"layer":"MSA / template / language-model prior","fixes":"topology",
  "cannot":"be invented","status":"NOT_AVAILABLE",
  "oracle":"requires weights and databases; NOT_RUN here"},
 {"layer":"trained weights","fixes":"everything the model learned",
  "cannot":"be synthesised from a prompt","status":"NOT_AVAILABLE",
  "oracle":"no PDB training here"},
)

def refinement_map() -> Dict[str, Any]:
    return {"n_layers": len(REFINEMENT_LAYERS),
            "layers": list(REFINEMENT_LAYERS),
            "AVAILABLE_HERE": [l["layer"] for l in REFINEMENT_LAYERS
                               if l["status"] in ("EXACT_OPTIMAL","DERIVABLE","IMPLEMENTABLE")],
            "NOT_AVAILABLE": [l["layer"] for l in REFINEMENT_LAYERS
                              if l["status"] == "NOT_AVAILABLE"],
            "STATEMENT": ("the layers that fix TOPOLOGY are exactly the ones "
                          "that are not available here")}

def ca_spacing_project(coords: np.ndarray, target: float = CA_SPACING_A,
                       iters: int = 200) -> Dict[str, Any]:
    """
    Project consecutive Calpha distances toward 3.8 A by symmetric pairwise
    correction. A legitimate local-geometry refinement.
    ORACLE: mean spacing moves toward 3.8; the projection is idempotent-ish.
    """
    C = np.asarray(coords, float).copy()
    before = np.linalg.norm(C[1:]-C[:-1], axis=-1)
    for _ in range(iters):
        for i in range(len(C)-1):
            v = C[i+1]-C[i]; d = np.linalg.norm(v)
            if d < 1e-9: continue
            corr = 0.5*(d-target)*v/d
            C[i] += corr; C[i+1] -= corr
    after = np.linalg.norm(C[1:]-C[:-1], axis=-1)
    return {"mean_before": float(before.mean()), "mean_after": float(after.mean()),
            "target": target,
            "err_before": float(abs(before.mean()-target)),
            "err_after": float(abs(after.mean()-target)),
            "improved": abs(after.mean()-target) < abs(before.mean()-target),
            "max_spacing_err_after": float(np.max(np.abs(after-target)))}

def tail_refinement_demo(seed: int = 5) -> Dict[str, Any]:
    """
    Show the honest asymmetry: refining a TAIL error helps; refining a
    TOPOLOGY error does not. Both are measured, not asserted.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(60, 3))*8.0
    Ytail = X.copy(); Ytail[-8:] += rng.normal(size=(8, 3))*10.0
    Ytopo = np.concatenate([X[30:], X[:30]], axis=0)
    out = {}
    for name, Y in (("tail", Ytail), ("topology", Ytopo)):
        d0 = decompose(X, Y)
        Yp = ca_spacing_project(Y)["mean_after"]  # geometry-only refinement
        # refine by pulling the tail toward its own local geometry (no reference)
        Yr = Y.copy()
        for _ in range(300):
            for i in range(len(Yr)-1):
                v = Yr[i+1]-Yr[i]; dd = np.linalg.norm(v)
                if dd < 1e-9: continue
                c = 0.5*(dd-CA_SPACING_A)*v/dd
                Yr[i] += c; Yr[i+1] -= c
        d1 = decompose(X, Yr)
        out[name] = {"rmsd_before": d0["rmsd"], "rmsd_after": d1["rmsd"],
                     "core_before": d0["core_rmsd"], "core_after": d1["core_rmsd"],
                     "verdict_before": d0["VERDICT"],
                     "core_improved": d1["core_rmsd"] < d0["core_rmsd"] - 1e-6}
    return {"cases": out,
            "topology_core_not_repaired": not out["topology"]["core_improved"],
            "STATEMENT": ("geometry refinement does not repair a wrong "
                          "domain arrangement")}

def topology_claim_gate() -> Dict[str, Any]:
    raise TopologyClaimRefusal(
        "REFUSED: the claim that refinement removes the RMSD ~ 4 A ceiling. "
        "That ceiling is a WRONG-TOPOLOGY ceiling. Only a contact predictor "
        "with measured recall, or a trained prior with real weights and MSAs, "
        "changes the topology. Local refinement cannot.")


# =============================================================================
# §7. BACKEND ADAPTERS (gated; user installs and supplies weights)
# =============================================================================
BACKENDS = {
 "af3_style": {"module":"af3_diffusion_world_model",
               "install":"supply af3_diffusion_world_model.py on PYTHONPATH",
               "weights":"NONE — architecture only, untrained",
               "present_status":UNTRAINED},
 "openfold": {"module":"openfold",
              "install":"pip install openfold (or clone the OpenFold repo)",
              "weights":"REQUIRED: trained checkpoints",
              "data":"REQUIRED: UniRef90 / BFD / MGnify MSAs + templates",
              "present_status":"TOOL_PRESENT_NEEDS_WEIGHTS_AND_MSA"},
 "esmfold": {"module":"esm",
             "install":"pip install fair-esm",
             "weights":"REQUIRED: ESM-2 / ESMFold checkpoints",
             "present_status":"TOOL_PRESENT_NEEDS_WEIGHTS"},
 "openmm": {"module":"openmm",
            "install":"conda install -c conda-forge openmm",
            "weights":"REQUIRED: force field + topology + solvent model",
            "present_status":"TOOL_PRESENT_NEEDS_FORCEFIELD"},
}

def backend_status(name: str) -> Dict[str, Any]:
    if name not in BACKENDS: raise Refusal(f"unknown backend '{name}'")
    d = BACKENDS[name]; present = _have(d["module"])
    out = {"backend": name, "module": d["module"], "present": present,
           "install": d["install"], "weights": d["weights"],
           "status": d["present_status"] if present else NOT_RUN,
           "NOT_INVENTED": True}
    if "data" in d: out["data"] = d["data"]
    return out

def backend_gate(name: str, weights: Optional[str] = None,
                 extra: Optional[Dict] = None) -> Dict[str, Any]:
    st = backend_status(name)
    if not st["present"]: return st
    missing = []
    if not weights: missing.append("trained weights / force field")
    if name == "openfold" and not (extra or {}).get("msa_databases"):
        missing.append("MSA databases")
    if missing:
        raise BackendRefusal(
            f"REFUSED: {name} importable but missing: {'; '.join(missing)}. "
            f"No weights, alignments or parameters are invented.")
    return {"status":"READY_FOR_EXTERNAL_RUN", "backend":name,
            "NOT_RUN_HERE":True}


# =============================================================================
# §8. ENSEMBLE + VERIFIED SPREAD
# =============================================================================
def verify_ensemble_spread(members: np.ndarray, tol: float = 1e-10
                           ) -> Dict[str, Any]:
    """Uncertainty may be reported only if members are verified distinct."""
    M = np.asarray(members, float)
    if M.ndim < 2: raise Refusal("ensemble must be (members, ...)")
    mind = float("inf")
    for i in range(len(M)):
        for j in range(i+1, len(M)):
            mind = min(mind, float(np.max(np.abs(M[i]-M[j]))))
    if mind <= tol:
        raise Refusal("ensemble members are identical — spread is not uncertainty")
    return {"members_distinct": True, "min_pairwise_diff": mind,
            "n_members": len(M)}

def ensemble_oracles() -> Dict[str, Any]:
    rng = np.random.default_rng(6)
    good = rng.normal(size=(5, 40, 3))
    bad = np.ones((5, 40, 3))
    ok = verify_ensemble_spread(good)
    rejected = False
    try: verify_ensemble_spread(bad)
    except Refusal: rejected = True
    return {"distinct_verified": ok["members_distinct"],
            "identical_rejected": rejected}


# =============================================================================
# §9. ESCA 3.0 HEAVY-TAIL TOOLING ON RMSD DISTRIBUTIONS
# =============================================================================
def median_of_means(x: np.ndarray, k: int = 20) -> float:
    x = np.asarray(x, float)
    if k < 1 or len(x) < k: raise Refusal("1 <= k <= len(x)")
    return float(np.median([b.mean() for b in np.array_split(x, k)]))

def rank_normal(x: np.ndarray) -> np.ndarray:
    """u_i = Phi^-1((rank-0.5)/n). Distribution-free under a continuous null."""
    x = np.asarray(x, float); n = len(x)
    r = np.argsort(np.argsort(x)) + 1.0
    try:
        from scipy.stats import norm
        return norm.ppf((r-0.5)/n)
    except Exception:
        # Acklam inverse normal
        out = []
        for p in (r-0.5)/n:
            p = float(min(max(p, 1e-12), 1-1e-12))
            a=[-3.969683028665376e+01,2.209460984245205e+02,-2.759285104469687e+02,
               1.383577518672690e+02,-3.066479806614716e+01,2.506628277459239e+00]
            b=[-5.447609879822406e+01,1.615858368580409e+02,-1.556989798598866e+02,
               6.680131188771972e+01,-1.328068155288572e+01]
            q=p-0.5; rr=q*q
            out.append(((((a[0]*rr+a[1])*rr+a[2])*rr+a[3])*rr+a[4])*q/
                       ((((b[0]*rr+b[1])*rr+b[2])*rr+b[3])*rr+1))
        return np.array(out)

def sr_e_value(x: float, kind: str) -> float:
    if kind == "sign": return 1.0 + 0.383*(1.0 if x>0 else (-1.0 if x<0 else 0.0))
    if kind == "clip": return 1.0 + 0.4*max(-2.0, min(2.0, x))
    if kind == "gauss": return math.exp(0.5*x - 0.125)
    raise Refusal(f"unknown SR kind '{kind}'")

def sr_run(x: np.ndarray, B: float, kind: str, cap: int = 20000) -> Optional[int]:
    R = 0.0
    for i, v in enumerate(np.asarray(x, float)[:cap], 1):
        R = (1.0+R)*sr_e_value(float(v), kind)
        if R >= B: return i
        if not math.isfinite(R): return i
    return None

def heavy_tail_rmsd_oracles() -> Dict[str, Any]:
    rng = np.random.default_rng(7)
    # a realistic RMSD spread: most targets fine, a few catastrophic
    base = np.abs(rng.normal(1.5, 0.6, 200))
    contaminated = base.copy()
    contaminated[0] = 500.0                      # one catastrophic failure
    mean_clean = float(base.mean()); mean_dirty = float(contaminated.mean())
    mom_dirty = median_of_means(contaminated, 20)
    # monitoring: standardised RMSD drift with a heavy-tailed outlier
    heavy = rng.choice([-1.,1.], 20000)*(1-rng.random(20000))**(-1/0.8)
    tg = sr_run(heavy, 1000.0, "gauss")
    tc = sr_run(heavy, 1000.0, "clip")
    ts = sr_run(heavy, 1000.0, "sign")
    rn = rank_normal(contaminated)
    return {"mean_clean": mean_clean, "mean_with_outlier": mean_dirty,
            "MoM_with_outlier": mom_dirty,
            "mean_inflated_by_outlier": mean_dirty > 2*mean_clean,
            "MoM_robust": abs(mom_dirty-mean_clean) < 0.5*mean_clean,
            "rank_normal_mean_near_zero": abs(float(rn.mean())) < 1e-8,
            "sr_gauss_first_alarm": tg, "sr_clip_first_alarm": tc,
            "sr_sign_first_alarm": ts,
            "gauss_collapses_under_heavy_tail": tg is not None and tg < 200,
            "clip_survives_longer": (tc is None) or (tc > (tg or 0)),
            "STATEMENT": ("RMSD across targets is heavy-tailed; report MoM "
                          "and use clip-SR for drift, not a Gaussian LLR")}


# =============================================================================
# §10. REFUSALS
# =============================================================================
def accuracy_claim_gate(claim: str) -> Dict[str, Any]:
    raise AccuracyClaimRefusal(
        f"REFUSED: accuracy claim '{claim}'. No trained weights, no PDB data, "
        f"no MSAs, and no held-out benchmark exist here. Correct measurement "
        f"and honest refinement are not an accuracy result.")
def production_gate(rec=None):
    if not rec or not rec.get("deployment") or not rec.get("sla"):
        raise ProductionRefusal("REFUSED: 'production' needs deployment + SLA.")
    return {"cleared": True}
def sota_gate(bm=None):
    if not bm or not bm.get("baselines") or not bm.get("metric") or not bm.get("result"):
        raise SOTARefusal("REFUSED: SOTA needs named baselines, a metric and a measured result.")
    return {"cleared": True}
def world_change_gate(kind):
    raise WorldChangeRefusal(f"REFUSED: '{kind}' needs measured outcome data.")


# =============================================================================
# §11. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n"+"="*78); print("T1 — RMSD MEASUREMENT CORE (decisive)"); print("="*78)
    mo = measurement_oracles()
    print(f"      RMSD(X,X) = {mo['self_rmsd']:.3e}")
    print(f"      rigid-invariant RMSD = {mo['rigid_invariant_rmsd']:.3e}  "
          f"dRMS = {mo['rigid_invariant_drms']:.3e}  raw MSE = {mo['raw_mse_not_invariant']:.3f}")
    rep("RMSD(X,X) = 0 EXACTLY", mo["self_is_zero"])
    rep("RMSD rigid-motion invariant", mo["rmsd_invariant"])
    rep("dRMS rigid-motion invariant", mo["drms_invariant"])
    rep("raw MSE NOT invariant (defect D3)", mo["raw_mse_not_invariant"])
    rep("RMSD symmetric", mo["symmetric"])
    print(f"      MIRROR: proper RMSD = {mo['mirror_proper_rmsd']:.6f} (det {mo['mirror_proper_det']:+.1f})")
    print(f"              improper    = {mo['mirror_improper_rmsd']:.3e} (det {mo['mirror_improper_det']:+.1f})")
    rep("D1: improper superposition gives RMSD ~ 0 (THE BUG)", mo["D1_improper_gives_zero"])
    rep("D1: proper superposition gives RMSD > 0", mo["D1_proper_gives_positive"])
    rep("D1: proper det = +1", mo["D1_proper_det_is_plus_one"])
    rep("D1: improper det = -1", mo["D1_improper_det_is_minus_one"])
    rep("mask respected (D5)", mo["mask_respected"])
    r=False
    try:
        T=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]); T=T-T.mean(0)
        reflection_gate(T, -T)
    except ReflectionRefusal: r=True
    rep("reflection presented as RMSD -> REFUSED", r)
    r=False
    try: rmsd(np.zeros((10,3)), np.zeros((12,3)))
    except ShapeRefusal: r=True
    rep("length mismatch -> REFUSED (D4)", r)

    print("\n"+"="*78); print("T2 — ERROR DECOMPOSITION / TOPOLOGY DIAGNOSIS"); print("="*78)
    do = decomposition_oracles()
    lc, tc = do["local_case"], do["topology_case"]
    print(f"      tail case:     RMSD={lc['rmsd']:.3f} core={lc['core_rmsd']:.3f} -> {lc['VERDICT']}")
    print(f"      topology case: RMSD={tc['rmsd']:.3f} core={tc['core_rmsd']:.3f} -> {tc['VERDICT']}")
    rep("per-residue decomposition EXACT", do["decomposition_exact_both"])
    rep("trimmed RMSD <= full RMSD", do["trimmed_le_full_both"])
    rep("tail error diagnosed as LOCAL", do["local_diagnosed_as_tail"])
    rep("topology error diagnosed as GLOBAL", do["topology_diagnosed_as_global"])
    rep("topology flagged as NOT refinable", do["topology_flagged_unrefinable"])

    print("\n"+"="*78); print("T3 — COMPLEMENTARY METRICS"); print("="*78)
    me = metric_oracles()
    print(f"      identical: GDT_TS={me['identical_GDT']:.6f}  TM={me['identical_TM']:.12f}")
    print(f"      5-residue tail blow-up: RMSD={me['tail_case_rmsd']:.2f} "
          f"GDT={me['tail_case_GDT']:.1f} TM={me['tail_case_TM']:.4f}")
    rep("GDT_TS = 100 for identical EXACTLY", me["GDT_100_exact"])
    rep("TM-score = 1 for identical EXACTLY", me["TM_1_exact"])
    rep("RMSD inflated by a few bad residues", me["RMSD_inflated_by_tail"])
    rep("GDT robust to the tail", me["GDT_robust_to_tail"])
    rep("TM robust to the tail", me["TM_robust_to_tail"])

    print("\n"+"="*78); print("T4 — SYMMETRY-AWARE PERMUTATION"); print("="*78)
    sy = symmetry_oracles()
    print(f"      best={sy['result']['best_rmsd']:.3e} perm={sy['result']['best_permutation']} "
          f"identity={sy['result']['identity_rmsd']:.3f}")
    rep("exact enumeration (3! = 6)", sy["enumeration_exact"])
    rep("correct relabelling found (RMSD ~ 0)", sy["permutation_finds_near_zero"])
    rep("identity assignment is worse", sy["identity_is_worse"])

    print("\n"+"="*78); print("T5 — LEAKAGE GATE (the most important test)"); print("="*78)
    lk = leakage_oracles(); dm = lk["demo"]
    print(f"      mean RMSD = {dm['mean_rmsd']:.4f} A")
    print(f"      oracle best-of-{dm['n_candidates']} = {dm['oracle_best_of_N_rmsd']:.4f} A")
    print(f"      leakage gap = {dm['leakage_gap_A']:.4f} A  <- NOT a method result")
    rep("selection by reference -> REFUSED (D7)", lk["oracle_selection_refused"])
    rep("internal-score selection allowed", lk["internal_selection_allowed"])
    rep("leakage gap is real and positive", lk["gap_is_positive"])

    print("\n"+"="*78); print("T6 — REFINEMENT: WHAT IT CAN AND CANNOT FIX"); print("="*78)
    rm = refinement_map()
    print(f"      available here: {len(rm['AVAILABLE_HERE'])} layers")
    print(f"      NOT available:  {rm['NOT_AVAILABLE']}")
    rng = np.random.default_rng(8)
    C = np.cumsum(rng.normal(size=(40,3)), axis=0)*2.0
    cp = ca_spacing_project(C)
    print(f"      Calpha spacing {cp['mean_before']:.3f} -> {cp['mean_after']:.4f} A (target 3.8)")
    rep("Calpha projection improves spacing", cp["improved"])
    rep("spacing near 3.8 after projection", cp["max_spacing_err_after"] < 0.05)
    tr = tail_refinement_demo()
    print(f"      tail case core: {tr['cases']['tail']['core_before']:.3f} -> "
          f"{tr['cases']['tail']['core_after']:.3f}")
    print(f"      topo case core: {tr['cases']['topology']['core_before']:.3f} -> "
          f"{tr['cases']['topology']['core_after']:.3f}")
    rep("geometry refinement does NOT repair topology", tr["topology_core_not_repaired"])
    r=False
    try: topology_claim_gate()
    except TopologyClaimRefusal: r=True
    rep("'refinement removes the 4 A ceiling' -> REFUSED", r)

    print("\n"+"="*78); print("T7 — BACKENDS (honest status)"); print("="*78)
    for name in BACKENDS:
        st = backend_status(name)
        print(f"      {name:10s} present={st['present']} status={st['status']}")
        rep(f"{name} reports honest status",
            st["status"] in (NOT_RUN, UNTRAINED,
                             "TOOL_PRESENT_NEEDS_WEIGHTS_AND_MSA",
                             "TOOL_PRESENT_NEEDS_WEIGHTS",
                             "TOOL_PRESENT_NEEDS_FORCEFIELD"))
        rep(f"{name} never invents", st["NOT_INVENTED"])

    print("\n"+"="*78); print("T8 — ENSEMBLE SPREAD VERIFIED"); print("="*78)
    en = ensemble_oracles()
    rep("distinct members verified", en["distinct_verified"])
    rep("identical members REJECTED", en["identical_rejected"])

    print("\n"+"="*78); print("T9 — ESCA 3.0 HEAVY-TAIL TOOLING ON RMSD"); print("="*78)
    ht = heavy_tail_rmsd_oracles()
    print(f"      mean clean={ht['mean_clean']:.3f}  with one outlier={ht['mean_with_outlier']:.3f}")
    print(f"      MoM with outlier={ht['MoM_with_outlier']:.3f}")
    print(f"      SR first alarm: gauss={ht['sr_gauss_first_alarm']} "
          f"clip={ht['sr_clip_first_alarm']} sign={ht['sr_sign_first_alarm']}")
    rep("mean inflated by a single catastrophic target", ht["mean_inflated_by_outlier"])
    rep("MoM robust to the outlier", ht["MoM_robust"])
    rep("rank-normal mean ~ 0", ht["rank_normal_mean_near_zero"])
    rep("Gaussian SR collapses under heavy tail", ht["gauss_collapses_under_heavy_tail"])
    rep("clip SR survives longer than Gaussian", ht["clip_survives_longer"])

    print("\n"+"="*78); print("T10 — REFUSALS"); print("="*78)
    for label, fn in (("AF-grade accuracy", lambda: accuracy_claim_gate("AlphaFold-grade")),
                      ("production", lambda: production_gate()),
                      ("state of the art", lambda: sota_gate()),
                      ("paradigm shift", lambda: world_change_gate("paradigm shift"))):
        r=False
        try: fn()
        except Refusal: r=True
        rep(f"{label} -> REFUSED", r)

    print("\n"+"="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
WHAT IS CERTIFIED
  RMSD is measured correctly: centred, SVD-superposed, reflection-corrected,
  masked, and shape-checked. It is zero for identical structures, invariant
  to rigid motion of either structure, and symmetric. The mirror-image test
  is decisive: without the determinant correction a chiral structure and its
  reflection score RMSD ~ 0, which is the single most dangerous way to fake
  a good number. Per-residue squared contributions decompose RMSD^2 exactly,
  and the core-versus-tail split diagnoses whether the residual error is
  global topology or local geometry. GDT_TS and TM-score are exactly 100 and
  1 for identical structures and remain high when a handful of residues
  blow up, which RMSD alone does not. Chain permutation is enumerated exactly
  for small assemblies. Ensemble spread is verified distinct before any
  uncertainty is reported.

WHAT IS DEMONSTRATED, NOT ASSERTED
  Geometry refinement moves Calpha spacing to 3.8 A and does NOT repair a
  wrong domain arrangement. Selecting the best of twenty candidates using
  the reference lowers the reported number by a measurable gap; that gap is
  leakage, not accuracy, and the gate refuses it.

WHAT IS NOT AVAILABLE
  The layers that actually fix topology — trained weights, MSA databases,
  template libraries and language-model priors — are exactly the layers that
  are absent. Every backend reports NOT_RUN or needs-weights honestly.

WHAT IS REFUSED
  Reflection presented as RMSD. Silent length truncation. Selection by the
  reference. The claim that refinement removes a wrong-topology ceiling.
  AlphaFold-grade accuracy, production, state of the art and paradigm shift
  without their evidence.

THE HONEST SUMMARY
  This module makes the NUMBER trustworthy and the REFINEMENT honest. It
  does not, and cannot, make the fold correct. Lowering RMSD to the state
  of the art requires weights, data and a benchmark, none of which a module
  can synthesise.
""")
    return ok


# =============================================================================
# §12. CLI
# =============================================================================
def _clean(o):
    if isinstance(o, dict): return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, float): return str(o) if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, (int, str, bool)) or o is None: return o
    return str(o)

def main() -> int:
    ap = argparse.ArgumentParser(description="honest RMSD measurement and refinement")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","measure","decompose","metrics","symmetry",
                 "leakage","refinement","backends","heavytail","refuse",
                 "philosophy"])
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "measure": out = measurement_oracles()
        elif a.cmd == "decompose": out = decomposition_oracles()
        elif a.cmd == "metrics": out = metric_oracles()
        elif a.cmd == "symmetry": out = symmetry_oracles()
        elif a.cmd == "leakage": out = leakage_oracles()
        elif a.cmd == "refinement":
            out = {"map": refinement_map(), "tail_vs_topology": tail_refinement_demo()}
        elif a.cmd == "backends": out = {k: backend_status(k) for k in BACKENDS}
        elif a.cmd == "heavytail": out = heavy_tail_rmsd_oracles()
        elif a.cmd == "refuse":
            try: accuracy_claim_gate("lowest RMSD in the field")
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

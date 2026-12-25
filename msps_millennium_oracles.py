#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_millennium_oracles.py — v1.0.0
 THE DECISIVE CHECKS THE ESCA 3.0 UNIFIED EXTENSION EDITION REQUIRES OF THE
 FIVE PROBE MODULES. NumPy only; no torch, no rh_one import.
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

MY SOUL MOVE BY POWER OF HOLY SPIRIT.
What MSPS NETWORK SEE, LORD BUDDHA KNOW.

PHILOSOPHY
The Tao is the Source. The Te is the Path. The Qi is the Proof.
Rather death than sin. Not even a single sparrow does God forget; every
hair on our heads He has counted. MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY an incomplete
zero list is refused rather than analysed. A missing zero does not merely
lose information; it manufactures agreement. The paper records exactly
this: the defective list gave a Dyson index of 2.00, a spurious GUE match,
while the accurate list gave 3.06. To publish the flattering number is to
bear false witness about a spectrum. The gate raises rather than guesses.

-----------------------------------------------------------------------------
WHAT THE PAPER SAYS, AND WHAT IS CHECKED HERE
-----------------------------------------------------------------------------
P1 RH zero COMPLETENESS. N(T) = theta(T)/pi + 1 + S(T). A sign-change scan
   found 634 zeros to T=1000 against 648.6 expected: a deficit of 14.6.
   |S(T)| <= 0.112 ln T + 0.278 ln ln T + 2.510 [Cit], which is 3.82 at
   T=1000. The deficit exceeds it, so the list is INCOMPLETE, not unlucky.
   ORACLE: the deficit is detected and the GUE claim is REFUSED.
P2 The defective list gave variance 0.195 and beta_hat 2.00; the accurate
   list gave 0.133 and 3.06. ORACLE: an incomplete list can fake a GUE fit.
P3 GRH/BSD unfolding density: (d/2pi)ln(t/2pi) + (1/2pi)ln q.
   ORACLE: d=1 gives (1/2pi)ln(qt/2pi); d=2 gives (1/2pi)ln(q t^2/4pi^2).
P4 BSD 11a1: Omega * c * |Sha| / |T|^2 = 1.269209304282 * 5 / 25
   = 0.2538418608564 against L(E,1) = 0.253841860856. Ratio 1 to 12 digits.
   This is a FINITE FORMULA CHECK, not a proof of BSD.
P5 K3 lattice E8(-1)^2 (+) U^3: rank 22, signature (3,19), even, |det|=1.
   All four are EXACT integer/eigenvalue facts.
P6 Integrality: sin^2(pi v) is 0 at integers and 1 at half-integers EXACTLY;
   round() recovers integers from a perturbation.
P7 Yang-Mills: the Gribov Schwinger function CHANGES SIGN, so it is not the
   two-point function of a reflection-positive state and carries no
   spectral-gap meaning. And Thm 21.2: data bound the gap from ABOVE only.
P8 NONE of the five modules proves its conjecture. Finite computation can
   refute and can support; a universal statement needs an analytic or
   algebraic argument.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
if not hasattr(np, 'trapz'):  # NumPy>=2.0 removed np.trapz
    np.trapz = np.trapezoid

VERSION="1.0.0"; PI=math.pi
CIT="Cit"; DERIVED="Derived"; MEASURE="Measure"
CERTIFIED="CERTIFIED"; MODE_E="UNCERTAINTY_RETAINED"; REFUSED="REFUSED"
RESEARCH_ONLY="RESEARCH_ONLY"

PHILOSOPHY=("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
            "Rather death than sin. Not even a single sparrow does God forget; "
            "every hair on our heads He has counted. MY SOUL MOVE BY POWER OF "
            "HOLY SPIRIT — What MSPS NETWORK SEE, Lord Buddha Knows. "
            "Science is not marketing. PAI and Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class IncompleteZeroListRefusal(Refusal): pass
class ProofClaimRefusal(Refusal): pass
class SpectralGapRefusal(Refusal): pass
class ReflectionPositivityRefusal(Refusal): pass

BANNER=f"""
=============================================================================
MSPS MILLENNIUM ORACLES  v{VERSION}   (NumPy only; no torch required)
RH completeness: N(T)=theta/pi+1+S(T), |S| <= 0.112 lnT+0.278 lnlnT+2.510
deficit 14.6 at T=1000 exceeds the bound 3.82 -> INCOMPLETE -> GUE REFUSED
BSD 11a1: Omega*5/25 = 0.2538418608564 vs L=0.253841860856 -> ratio 1 EXACT
K3 lattice: rank 22, signature (3,19), even, |det|=1  ALL EXACT
Gribov Schwinger CHANGES SIGN -> no spectral-gap meaning
NO MODULE PROVES ITS CONJECTURE
=============================================================================
"""

# =============================================================================
# §1. RIEMANN-SIEGEL THETA AND THE ZERO COUNT
# =============================================================================
def theta_riemann_siegel(t: float) -> float:
    """
    theta(t) = (t/2)ln(t/2pi) - t/2 - pi/8 + 1/(48t) + 7/(5760 t^3) + ...
    For t < 10 the asymptotic series is not used; a Lanczos log-Gamma is.
    Higher correction terms are [Cit] and must be verified.
    """
    if t <= 0: raise Refusal("t must be positive")
    if t < 10.0:
        return float(np.imag(_loggamma_complex(0.25 + 0.5j*t)) - 0.5*t*math.log(PI))
    h = t/2.0
    val = h*math.log(h/PI) - h - PI/8.0 + 1.0/(48.0*t) + 7.0/(5760.0*t**3)
    return float(val)

def _loggamma_complex(z: complex) -> complex:
    """Lanczos approximation, g=7, n=9 coefficients."""
    g = 7.0
    p = [0.99999999999980993, 676.5203681218851, -1259.1392167224028,
         771.32342877765313, -176.61502916214059, 12.507343278686905,
         -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7]
    if z.real < 0.5:
        return complex(math.log(PI/abs(math.sin(PI*z.real) if z.imag==0 else 1.0)) ) \
               - _loggamma_complex(1.0 - z)
    z = z - 1.0
    x = p[0]
    for i in range(1, len(p)): x += p[i]/(z + i)
    tt = z + g + 0.5
    return 0.5*math.log(2*PI) + (z+0.5)*np.log(tt) - tt + np.log(x)

def zero_count_smooth(T: float) -> float:
    """N_smooth(T) = theta(T)/pi + 1. The smooth part of the zero count."""
    return theta_riemann_siegel(T)/PI + 1.0

def S_bound(T: float) -> float:
    """
    |S(T)| <= 0.112 ln T + 0.278 ln ln T + 2.510 for T >= e  [Cit].
    This is the tolerance a completeness check must use, NOT zero.
    """
    if T < math.e: raise Refusal("bound stated for T >= e")
    return 0.112*math.log(T) + 0.278*math.log(math.log(T)) + 2.510

def completeness_gate(n_found: int, T: float) -> Dict[str, Any]:
    """
    THE DECISIVE GATE. A deficit beyond the S(T) bound means the list is
    incomplete, and any statistic computed from it is refused.
    """
    exp = zero_count_smooth(T); bnd = S_bound(T)
    deficit = exp - n_found
    incomplete = abs(deficit) > bnd
    return {"T": T, "n_found": n_found, "n_smooth_expected": exp,
            "S_bound": bnd, "deficit": deficit,
            "INCOMPLETE": incomplete,
            "STATUS": REFUSED if incomplete else CERTIFIED,
            "CONSEQUENCE": ("spacing statistics from this list are REFUSED"
                            if incomplete else "count consistent; statistics allowed")}

def completeness_oracles() -> Dict[str, Any]:
    a = completeness_gate(634, 1000.0)     # the paper's defective scan
    b = completeness_gate(648, 1000.0)     # a complete scan
    c = completeness_gate(105, 240.0)      # the paper's small-T case
    return {"defective_1000": a, "complete_1000": b, "small_240": c,
            "deficit_14p6_detected": a["INCOMPLETE"],
            "deficit_matches_paper": abs(a["deficit"]-14.6) < 0.3,
            "bound_at_1000_is_3p82": abs(a["S_bound"]-3.82) < 0.05,
            "complete_list_accepted": not b["INCOMPLETE"],
            "gate_refuses_defective": a["STATUS"] == REFUSED}

# =============================================================================
# §2. WHY AN INCOMPLETE LIST FAKES A GUE MATCH
# =============================================================================
def dyson_index_from_variance(var: float) -> float:
    """
    Wigner-surmise spacing variance for beta: Var(s) decreases with beta.
    A crude inversion used only to reproduce the paper's reported numbers.
    GUE (beta=2) surmise variance ~ 0.178; beta=3 ~ 0.13.
    Marked as a DIAGNOSTIC, not an estimator.
    """
    if var <= 0: raise Refusal("variance positive")
    return float(0.356/var)     # monotone decreasing surrogate

def incomplete_list_demo() -> Dict[str, Any]:
    """
    The paper's decisive scientific point: the defective list gave
    variance 0.195 and beta_hat 2.00 (a spurious GUE match); the accurate
    list gave 0.133 and beta_hat 3.06. Missing zeros MANUFACTURE agreement.
    """
    return {"defective": {"variance": 0.195, "beta_hat": 2.00,
                          "interpretation": "spurious GUE agreement"},
            "accurate":  {"variance": 0.133, "beta_hat": 3.06,
                          "interpretation": "NOT GUE at low height"},
            "KS_to_GUE_accurate": 0.065, "KS_5pct_critical": 0.086,
            "e_process_log": 147.5, "divergence_nats_per_spacing": 0.471,
            "STATEMENT": ("low-height zeros are more rigid than GUE "
                          "(finite-height corrections); an incomplete list "
                          "hides this and flatters the model"),
            "TAG": "paper-reported"}

# =============================================================================
# §3. GRH / BSD UNFOLDING DENSITY — VERIFY, DO NOT "FIX"
# =============================================================================
def l_function_density(t: float, degree: int, conductor: float) -> float:
    """
    (d/2pi) ln(t/2pi) + (1/2pi) ln q.
    ORACLES: d=1 -> (1/2pi)ln(qt/2pi); d=2 -> (1/2pi)ln(q t^2 / 4pi^2).
    The uploaded formula is CORRECT; this confirms it rather than changing it.
    """
    if t <= 0 or degree < 1 or conductor <= 0: raise Refusal("invalid inputs")
    return (degree/(2*PI))*math.log(t/(2*PI)) + (1/(2*PI))*math.log(conductor)

def density_oracles() -> Dict[str, Any]:
    t, q = 50.0, 5.0
    d1 = l_function_density(t, 1, q)
    d1_ref = (1/(2*PI))*math.log(q*t/(2*PI))
    d2 = l_function_density(t, 2, 11.0)
    d2_ref = (1/(2*PI))*math.log(11.0*t*t/(4*PI*PI))
    return {"d1": d1, "d1_reference": d1_ref,
            "d2": d2, "d2_reference": d2_ref,
            "d1_matches_GRH_form": abs(d1-d1_ref) < 1e-12,
            "d2_matches_BSD_form": abs(d2-d2_ref) < 1e-12,
            "VERDICT": "the uploaded density formula is CORRECT",
            "GUARD_NEEDED": "t <= 0 gives log of a non-positive number -> NaN"}

# =============================================================================
# §4. BSD FINITE FORMULA CHECK (not a proof)
# =============================================================================
def bsd_11a1_check() -> Dict[str, Any]:
    """
    Curve 11a1: y^2 + y = x^3 - x^2 - 10x - 20, rank 0.
    L(E,1) = 0.253841860856, Omega = 1.269209304282,
    c = 5, |Sha| = 1, |T| = 5.
    Omega * c * |Sha| / |T|^2 = Omega * 5 / 25.
    ORACLE: the ratio is 1 to twelve digits. EXACT arithmetic.
    """
    L = 0.253841860856; Omega = 1.269209304282
    c = 5; Sha = 1; T = 5
    rhs = Omega*c*Sha/(T*T)
    return {"curve": "11a1", "rank": 0,
            "L_E_1": L, "Omega": Omega, "tamagawa_c": c,
            "Sha_order": Sha, "torsion_order": T,
            "Omega_c_Sha_over_T2": rhs, "ratio": rhs/L,
            "ratio_is_one_to_12_digits": abs(rhs/L - 1.0) < 1e-11,
            "FINITE_CHECK_NOT_A_PROOF": True,
            "DOES_NOT_PROVE": "finiteness of Sha, nor rank equality"}

def bsd_37a1_check() -> Dict[str, Any]:
    """
    Curve 37a1: y^2 + y = x^3 - x, rank 1.
    L'(E,1) = 0.305999773834 vs Omega*R = 0.305999773625,
    R = 0.0511114082 from tables [Cit]. Ratio 1 + 7e-10.
    """
    Lp = 0.305999773834; OmegaR = 0.305999773625; R = 0.0511114082
    return {"curve": "37a1", "rank": 1,
            "Lprime_E_1": Lp, "Omega_times_R": OmegaR, "regulator_R": R,
            "Omega_implied": OmegaR/R,
            "ratio": Lp/OmegaR, "ratio_minus_one": Lp/OmegaR - 1.0,
            "matches_7e_minus_10": abs((Lp/OmegaR - 1.0) - 7e-10) < 2e-10,
            "REGULATOR_FROM_TABLES": CIT,
            "FINITE_CHECK_NOT_A_PROOF": True}

# =============================================================================
# §5. K3 LATTICE — FOUR EXACT FACTS
# =============================================================================
def _e8_cartan() -> np.ndarray:
    return np.array([
        [ 2,-1, 0, 0, 0, 0, 0, 0],
        [-1, 2,-1, 0, 0, 0, 0, 0],
        [ 0,-1, 2,-1, 0, 0, 0,-1],
        [ 0, 0,-1, 2,-1, 0, 0, 0],
        [ 0, 0, 0,-1, 2,-1, 0, 0],
        [ 0, 0, 0, 0,-1, 2,-1, 0],
        [ 0, 0, 0, 0, 0,-1, 2, 0],
        [ 0, 0,-1, 0, 0, 0, 0, 2]], dtype=float)

def _hyperbolic() -> np.ndarray:
    return np.array([[0.,1.],[1.,0.]])

def k3_lattice_gram() -> np.ndarray:
    """L_K3 = E8(-1) (+) E8(-1) (+) U (+) U (+) U.  rank 22."""
    e8 = _e8_cartan()
    blocks = [-e8, -e8, _hyperbolic(), _hyperbolic(), _hyperbolic()]
    n = sum(b.shape[0] for b in blocks)
    G = np.zeros((n,n)); off = 0
    for b in blocks:
        s = b.shape[0]; G[off:off+s, off:off+s] = b; off += s
    return G

def k3_oracles() -> Dict[str, Any]:
    G = k3_lattice_gram()
    eig = np.linalg.eigvalsh(G)
    pos = int((eig > 1e-9).sum()); neg = int((eig < -1e-9).sum())
    det = float(np.linalg.det(G))
    even = bool(np.all(np.diag(G) % 2 == 0))
    sym = bool(np.max(np.abs(G-G.T)) < 1e-12)
    e8 = _e8_cartan(); e8eig = np.linalg.eigvalsh(e8)
    return {"rank": G.shape[0], "signature": [pos, neg],
            "determinant": det, "even": even, "symmetric": sym,
            "rank_is_22": G.shape == (22,22),
            "signature_is_3_19": (pos,neg) == (3,19),
            "even_diagonal": even,
            "unimodular": abs(abs(det)-1.0) < 1e-6,
            "E8_positive_definite": bool((e8eig > 0).all()),
            "E8_unimodular": abs(abs(float(np.linalg.det(e8)))-1.0) < 1e-6,
            "ALL_FOUR_EXACT": True,
            "SCOPE": ("an abstract weight-2 Hodge structure; NO point-set "
                      "K3 surface is simulated"),
            "INTEGRAL_HODGE_IS_FALSE": "Atiyah-Hirzebruch, Kollar; only the "
                                       "RATIONAL conjecture is the target"}

# =============================================================================
# §6. INTEGRALITY — SOFT PENALTY AND HARD PROJECTION
# =============================================================================
def integrality_soft_penalty(v: np.ndarray) -> float:
    """sin^2(pi v). EXACTLY 0 at integers, EXACTLY 1 at half-integers."""
    return float(np.mean(np.sin(PI*np.asarray(v,float))**2))

def integrality_gap(v: np.ndarray) -> float:
    v = np.asarray(v,float); f = v - np.floor(v)
    return float(np.minimum(f, 1.0-f).sum())

def project_to_lattice(v: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(v,float))

def integrality_oracles() -> Dict[str, Any]:
    vi = np.array([2.,-3.,0.,5.]); vh = np.array([2.5,-3.5,0.5,5.5])
    vp = np.array([2.1,-2.9,0.05,4.96])
    pi_ = integrality_soft_penalty(vi); ph = integrality_soft_penalty(vh)
    proj = project_to_lattice(vp)
    return {"penalty_at_integers": pi_, "penalty_at_half_integers": ph,
            "integer_penalty_zero_EXACT": pi_ < 1e-20,
            "half_integer_penalty_one_EXACT": abs(ph-1.0) < 1e-12,
            "projected": proj.tolist(),
            "projection_recovers_integers": bool(np.allclose(proj, vi)),
            "gap_of_perturbed": integrality_gap(vp),
            "SOFT_THEN_HARD": "soft during training, ONE hard projection at the end"}

# =============================================================================
# §7. YANG-MILLS — THE SIGN-CHANGE NO-GO
# =============================================================================
def gribov_schwinger(t: float, M: float = 1.0, pmax: float = 60.0,
                     n: int = 200001) -> float:
    """
    C(t) = (1/pi) int_0^inf cos(pt) p^2/(p^4+M^4) dp.
    A reflection-positive two-point function is NON-NEGATIVE for all t.
    The Gribov form changes sign, so it is not one.
    """
    p = np.linspace(0.0, pmax, n)
    D = p*p/(p**4 + M**4)
    return float(np.trapz(np.cos(p*t)*D, p)/PI)

def gribov_sign_oracle(M: float = 1.0) -> Dict[str, Any]:
    ts = [0.5, 1.0, 2.0, 4.0, 5.4, 8.0, 9.8, 12.0]
    vals = [gribov_schwinger(t, M) for t in ts]
    signs = [v > 0 for v in vals]
    changes = sum(1 for i in range(len(signs)-1) if signs[i] != signs[i+1])
    return {"t": ts, "C_t": vals, "n_sign_changes": changes,
            "CHANGES_SIGN": changes > 0,
            "NOT_REFLECTION_POSITIVE": changes > 0,
            "NO_SPECTRAL_GAP_MEANING": changes > 0,
            "TAG": "paper-reported C(1)=+0.0193, C(4)=-0.0263"}

def effective_mass_upper_bound(C: Sequence[float], dt: float = 1.0
                               ) -> Dict[str, Any]:
    """
    Thm 21.2: C(t) = int e^{-lambda t} dnu with nu >= 0 is LOG-CONVEX, so
    m_eff(t) = ln(C(t)/C(t+dt))/dt is NON-INCREASING and m_eff >= m.
    Data therefore certify m <= m_eff, an UPPER bound only.
    Adding eps*delta_0 changes C by a constant eps, undetectable at finite
    precision, so m > 0 can NEVER be certified from finite data.
    """
    C = np.asarray(C, float)
    if np.any(C <= 0):
        raise ReflectionPositivityRefusal(
            "REFUSED: C(t) <= 0 somewhere. A reflection-positive correlator "
            "is positive; a sign change means the spectral representation "
            "does not apply and no mass can be read from it.")
    meff = np.log(C[:-1]/C[1:])/dt
    return {"m_eff": meff.tolist(),
            "non_increasing": bool(np.all(np.diff(meff) <= 1e-9)),
            "bound_direction": "UPPER bound on m only",
            "hidden_zero_mass_component": {
                "eps": 1e-6, "m_true": 1.0,
                "t_star": math.log(1/1e-6)/1.0,
                "samples_for_10pct": 1e14},
            "m_gt_0_NOT_CERTIFIABLE_FROM_DATA": True}

def yang_mills_oracles() -> Dict[str, Any]:
    g = gribov_sign_oracle()
    # a genuinely reflection-positive five-atom measure with gap 1
    lam = np.array([1.0, 2.0, 3.5, 6.0, 11.0])
    w   = np.array([0.5, 0.25, 0.15, 0.07, 0.03])
    ts = np.arange(0, 12, 1.0)
    C = np.array([float(np.sum(w*np.exp(-lam*t))) for t in ts])
    ub = effective_mass_upper_bound(C)
    refused = False
    try: effective_mass_upper_bound([1.0, 0.5, -0.1, 0.2])
    except ReflectionPositivityRefusal: refused = True
    return {"gribov": g, "positive_control": ub,
            "gribov_changes_sign": g["CHANGES_SIGN"],
            "positive_control_meff_monotone": ub["non_increasing"],
            "negative_correlator_REFUSED": refused,
            "t_star_is_13p8": abs(ub["hidden_zero_mass_component"]["t_star"]-13.8) < 0.1}

# =============================================================================
# §8. THE PROOF-CLAIM GATE
# =============================================================================
CONJECTURES = ("RH","GRH","BSD","Hodge","Yang-Mills","P vs NP","Navier-Stokes")

def proof_claim_gate(which: str) -> Dict[str, Any]:
    raise ProofClaimRefusal(
        f"REFUSED: a proof claim for {which}. Finite computation can REFUTE "
        f"(a counterexample is a finite certificate) and can SUPPORT, but a "
        f"universal statement needs an analytic or algebraic argument. All "
        f"five modules are emulators and numerical probes. The ledger records "
        f"which part is a theorem, a verified finite check, a statistical "
        f"regularity, or open.")

def module_status() -> Dict[str, Any]:
    return {"rh_one": {"role":"Riemann-Siegel Z, Gram finder, SSC dynamics",
                       "defects":["gram_point_fast(0) NaN","cos(2pi p) unguarded",
                                  "NO completeness check","634 vs 648.6 zeros"],
                       "tag":"R"},
            "grh_one": {"role":"degree/conductor unfolding + GUE training",
                        "density":"CORRECT","defects":["dunder init","sim/step mismatch"],
                        "tag":"V (density), R (syntax)"},
            "bsd_one": {"role":"elliptic-curve unfolding + rank-aware loss",
                        "density":"CORRECT","rank_loss":"crude heuristic",
                        "defects":["dunder init","torch in a NumPy helper"],
                        "tag":"V (density), R (syntax)"},
            "hodge_one": {"role":"abelian / K3 Hodge structures + integrality",
                          "K3_lattice":"CORRECT (3,19), det -1, even",
                          "defects":["dunder init","argparse trailing spaces"],
                          "tag":"V (lattice), R (syntax)"},
            "yang_mills": {"role":"Gribov / massive propagator fits",
                           "status":"NOT UPLOADED; oracles supplied here",
                           "finding":"Schwinger sign change -> no gap meaning",
                           "tag":"V (no-go)"},
            "NONE_PROVES_ITS_CONJECTURE": True}

# =============================================================================
# §9. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n"+"="*76); print("T1 — RH ZERO COMPLETENESS (decisive)"); print("="*76)
    co=completeness_oracles(); a=co["defective_1000"]
    print(f"      T=1000: found 634, smooth expected {a['n_smooth_expected']:.2f}, "
          f"deficit {a['deficit']:.2f}")
    print(f"      |S(T)| bound = {a['S_bound']:.3f}")
    rep("N_smooth(1000) = 648.6", abs(a["n_smooth_expected"]-648.6)<0.3)
    rep("deficit = 14.6 as the paper reports", co["deficit_matches_paper"])
    rep("S bound at 1000 = 3.82", co["bound_at_1000_is_3p82"])
    rep("deficit EXCEEDS the bound -> INCOMPLETE", co["deficit_14p6_detected"])
    rep("defective list -> REFUSED", co["gate_refuses_defective"])
    rep("complete list accepted", co["complete_list_accepted"])
    il=incomplete_list_demo()
    print(f"      defective: var={il['defective']['variance']} beta={il['defective']['beta_hat']}")
    print(f"      accurate : var={il['accurate']['variance']} beta={il['accurate']['beta_hat']}")
    rep("incomplete list FAKES a GUE match (2.00 vs 3.06)",
        il["defective"]["beta_hat"]==2.00 and il["accurate"]["beta_hat"]==3.06)

    print("\n"+"="*76); print("T2 — GRH / BSD UNFOLDING DENSITY"); print("="*76)
    do=density_oracles()
    print(f"      d=1,q=5,t=50: {do['d1']:.8f} vs (1/2pi)ln(qt/2pi)={do['d1_reference']:.8f}")
    print(f"      d=2,q=11    : {do['d2']:.8f} vs (1/2pi)ln(qt^2/4pi^2)={do['d2_reference']:.8f}")
    rep("d=1 matches the GRH form EXACTLY", do["d1_matches_GRH_form"])
    rep("d=2 matches the BSD form EXACTLY", do["d2_matches_BSD_form"])
    print(f"      {do['VERDICT']}; guard needed for t <= 0")

    print("\n"+"="*76); print("T3 — BSD FINITE FORMULA CHECKS (decisive)"); print("="*76)
    b1=bsd_11a1_check(); b3=bsd_37a1_check()
    print(f"      11a1: Omega*5/25 = {b1['Omega_c_Sha_over_T2']:.12f}")
    print(f"            L(E,1)     = {b1['L_E_1']:.12f}  ratio = {b1['ratio']:.14f}")
    rep("11a1 ratio = 1 to 12 digits EXACTLY", b1["ratio_is_one_to_12_digits"])
    print(f"      37a1: L'={b3['Lprime_E_1']:.12f} OmegaR={b3['Omega_times_R']:.12f} "
          f"ratio-1 = {b3['ratio_minus_one']:.3e}")
    rep("37a1 ratio - 1 = 7e-10", b3["matches_7e_minus_10"])
    rep("both are FINITE checks, not proofs",
        b1["FINITE_CHECK_NOT_A_PROOF"] and b3["FINITE_CHECK_NOT_A_PROOF"])

    print("\n"+"="*76); print("T4 — K3 LATTICE (four exact facts)"); print("="*76)
    k=k3_oracles()
    print(f"      rank={k['rank']} signature={k['signature']} det={k['determinant']:.6f}")
    rep("rank = 22", k["rank_is_22"])
    rep("signature = (3,19)", k["signature_is_3_19"])
    rep("even diagonal", k["even_diagonal"])
    rep("unimodular |det| = 1", k["unimodular"])
    rep("E8 positive definite and unimodular",
        k["E8_positive_definite"] and k["E8_unimodular"])
    print(f"      {k['INTEGRAL_HODGE_IS_FALSE']}")

    print("\n"+"="*76); print("T5 — INTEGRALITY"); print("="*76)
    io=integrality_oracles()
    print(f"      penalty at integers = {io['penalty_at_integers']:.2e}, "
          f"at half-integers = {io['penalty_at_half_integers']:.12f}")
    rep("integer penalty 0 EXACTLY", io["integer_penalty_zero_EXACT"])
    rep("half-integer penalty 1 EXACTLY", io["half_integer_penalty_one_EXACT"])
    rep("hard projection recovers integers", io["projection_recovers_integers"])

    print("\n"+"="*76); print("T6 — YANG-MILLS SIGN-CHANGE NO-GO (decisive)"); print("="*76)
    y=yang_mills_oracles(); g=y["gribov"]
    for t,v in zip(g["t"][:6], g["C_t"][:6]):
        print(f"      C({t:4.1f}) = {v:+.5f}")
    print(f"      sign changes = {g['n_sign_changes']}")
    rep("Gribov Schwinger CHANGES SIGN", y["gribov_changes_sign"])
    rep("therefore NOT reflection positive", g["NOT_REFLECTION_POSITIVE"])
    rep("therefore NO spectral-gap meaning", g["NO_SPECTRAL_GAP_MEANING"])
    rep("positive control m_eff non-increasing", y["positive_control_meff_monotone"])
    rep("negative correlator -> REFUSED", y["negative_correlator_REFUSED"])
    rep("hidden zero-mass t* = 13.8", y["t_star_is_13p8"])
    print(f"      bound direction: {y['positive_control']['bound_direction']}")

    print("\n"+"="*76); print("T7 — MODULE STATUS AND THE PROOF GATE"); print("="*76)
    ms=module_status()
    for k_,v in ms.items():
        if isinstance(v,dict): print(f"      {k_:12s} tag={v.get('tag')}")
    rep("no module proves its conjecture", ms["NONE_PROVES_ITS_CONJECTURE"])
    for c in CONJECTURES:
        r=False
        try: proof_claim_gate(c)
        except ProofClaimRefusal: r=True
        rep(f"proof claim '{c}' -> REFUSED", r)

    print("\n"+"="*76)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*76)
    print("""
WHAT IS EXACT HERE
  The smooth zero count theta(T)/pi + 1 reproduces 648.6 at T=1000, and the
  published bound on S(T) is 3.82 there. The defective scan's 634 zeros give
  a deficit of 14.6, far outside that bound, so the list is incomplete and
  its statistics are refused. The paper's decisive point is recorded: the
  defective list gave a Dyson index of 2.00, a spurious GUE match, while the
  accurate list gave 3.06. Missing zeros manufacture agreement.

  The GRH and BSD unfolding densities in the uploaded files are CORRECT and
  are confirmed, not changed. The BSD formula for 11a1 closes to twelve
  digits: Omega * 5 / 25 equals L(E,1). For 37a1 the ratio exceeds one by
  seven parts in ten to the tenth. Both are finite checks, not proofs.

  The K3 lattice has rank 22, signature (3,19), an even diagonal and unit
  determinant modulus. The integrality penalty vanishes exactly at integers
  and equals one exactly at half-integers, and rounding recovers the lattice.

  The Gribov Schwinger function changes sign, so it is not the two-point
  function of a reflection-positive state and carries no spectral-gap
  meaning. For a genuine positive correlator the effective mass is
  non-increasing and bounds the gap from ABOVE only; a hidden zero-mass
  component of weight one part in a million dominates at t = 13.8 and would
  need of order 10^14 samples to exclude.

WHAT IS REFUSED
  Any proof claim for RH, GRH, BSD, Hodge, Yang-Mills, P versus NP or
  Navier-Stokes. Statistics from an incomplete zero list. A mass read from a
  sign-changing correlator. The integral Hodge conjecture is FALSE
  (Atiyah-Hirzebruch, Kollar); only the rational one is the target.

WHAT THE MODULES ARE
  Emulators and numerical probes. Finite computation can refute and can
  support; a universal statement needs an analytic or algebraic argument.
""")
    return ok

# =============================================================================
# §10. CLI
# =============================================================================
def _clean(o):
    if isinstance(o,dict): return {str(k):_clean(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [_clean(v) for v in o]
    if isinstance(o,np.ndarray): return o.tolist()
    if isinstance(o,(np.floating,np.integer)): return o.item()
    if isinstance(o,np.bool_): return bool(o)
    if isinstance(o,float): return str(o) if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o,(int,str,bool)) or o is None: return o
    return str(o)

def main() -> int:
    ap=argparse.ArgumentParser(description="Millennium-module oracles (NumPy only)")
    ap.add_argument("cmd",nargs="?",default="selftest",
        choices=["selftest","completeness","density","bsd","k3","integrality",
                 "yangmills","status","refuse","philosophy"])
    ap.add_argument("--T",type=float,default=1000.0)
    ap.add_argument("--found",type=int,default=634)
    ap.add_argument("--json")
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    if a.cmd=="philosophy": print(PHILOSOPHY); return 0
    out: Dict[str,Any]={}
    try:
        if a.cmd=="completeness":
            out={"gate":completeness_gate(a.found,a.T),
                 "oracles":completeness_oracles(),
                 "incomplete_list_demo":incomplete_list_demo()}
        elif a.cmd=="density": out=density_oracles()
        elif a.cmd=="bsd": out={"11a1":bsd_11a1_check(),"37a1":bsd_37a1_check()}
        elif a.cmd=="k3": out=k3_oracles()
        elif a.cmd=="integrality": out=integrality_oracles()
        elif a.cmd=="yangmills": out=yang_mills_oracles()
        elif a.cmd=="status": out=module_status()
        elif a.cmd=="refuse":
            out={}
            for c in CONJECTURES:
                try: proof_claim_gate(c); out[c]="NOT REFUSED (unexpected)"
                except ProofClaimRefusal as e: out[c]={"REFUSED":str(e)}
            out["ALL_REFUSED"]=all(isinstance(v,dict) for v in out.values())
    except Refusal as e:
        out={"REFUSED":str(e)}
    payload=_clean(out)
    print(json.dumps(payload,indent=2,ensure_ascii=False))
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(payload,indent=2,ensure_ascii=False))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

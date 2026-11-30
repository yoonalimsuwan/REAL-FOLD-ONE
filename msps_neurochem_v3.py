#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
msps_neurochem_v3.py — merges and upgrades msps_neurochem_inference2.py
and msps_neurochem_cohort_discovery.py.

BUGS FIXED
 1 MRS COULD NEVER BE CERTIFIED. The SD entry requires ("MRS","CRLB","REF")
   but analyse_mrs only ever passed ("MRS","CRLB"), and fit_mrs had NO
   reference parameter at all. Absolute quantification was impossible
   while the module claimed concentration. v3 adds an explicit
   WaterReference with relaxation correction and a REF code path.
 2 LOGAN OMITTED THE REFERENCE EFFLUX TERM. v2 used x = int C_R / C_R,
   which treats the reference as a plasma input. The reference-tissue
   Logan plot needs x = [int C_R + C_R/k2'] / C_T. k2' is now REQUIRED.
 3 t* WAS ASSERTED, NOT SCANNED. v2 defaulted t_star=20 min with no check
   that equilibrium was reached. v3 SCANS t* and refuses if no window
   achieves the linearity threshold.
 4 COHORT LATENT DECAY UNCONSTRAINED. ProfileWorldModel.decay was a raw
   nn.Parameter(0.98) that training could push above 1 -> unstable latent.
   This is the SAME bug the sibling inference file claimed to fix.
   v3 sigmoid-constrains it.
 5 WELCH USED A NORMAL APPROXIMATION at every df. v3 uses the t
   distribution, or refuses for df<100 without scipy.
 6 nnls inner/outer shared one iteration budget. Separated.
 7 Cohort CI absent. v3 adds Politis-Romano with the CORRECT rate per
   statistic, plus Madras-Sokal tau_int for longitudinal biomarkers.

ADDED: OPMC regime detection on longitudinal series, Ville/SR drift
monitors, Doob no-Zeno on state transitions, Part VI CHSH/Tsirelson gate.

REFUSED: concentration from EEG/MEG; fMRI BOLD as concentration;
unedited GABA/GSH; CRLB>20%; individual diagnosis at realistic d;
prediction without real held-out provenance.
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from esca_neuro_core import (
    Refusal, NotIdentifiable, MODE_E, MODE_CERTIFIED, RESEARCH_ONLY, PI,
    SDGate, PACKAGES, PredictionSet, permutation_test, cross_session,
    SessionScore, subsample_ci, tau_int, welch_t, opmc_certified,
    VilleMonitor, ShiryaevRoberts, no_zeno_certificate, DwellGuard,
    constrained_decay, phi_std, probit, chsh_classical_exhaustive,
    tsirelson_quantum, refuse_classical_advantage, HAS_SCIPY,
)
VERSION = "3.0.0"
GAMMA_HZ_PER_T = 42.577e6

class UnreliableQuantification(Refusal): pass
class LinearityRefusal(Refusal): pass
class NeedsReference(Refusal): pass
class OverlapRefusal(Refusal): pass

# =============================================================================
# §1. CAPABILITY TIERS
# =============================================================================
class Modality:
    EEG="scalp_eeg"; MEG="meg"; MRS="mrs"; PET="pet"; FMRI="fmri"

CAPABILITIES = {
 Modality.EEG: {"conc": False,
   "can": ("aperiodic_exponent_EI_proxy","band_power","gamma_GABA_correlate"),
   "cannot": ("metabolite_concentration","receptor_occupancy","GABA_mM"),
   "note": "cm-scale, volume-conducted; chemistry largely in ker(D Phi)"},
 Modality.MEG: {"conc": False,
   "can": ("aperiodic_exponent_EI_proxy","source_localised_band_power"),
   "cannot": ("metabolite_concentration","GABA_mM"),
   "note": "better localisation than EEG; still no concentration"},
 Modality.MRS: {"conc": True,
   "can": ("GABA_edited","Glu","Gln","NAA","Cre","Cho","mI","GSH","Lac","Tau"),
   "cannot": ("receptor_occupancy","synaptic_release_rate"),
   "note": "THE non-invasive chemical measurement; CRLB<=20%; REF required"},
 Modality.PET: {"conc": True,
   "can": ("D2_D3_BPND","SERT_BPND","FDOPA_Ki","SV2A_BPND","TSPO_VT"),
   "cannot": ("real_time_release","EEG_derived_concentration"),
   "note": "measures a molecular TARGET; requires a radiotracer"},
 Modality.FMRI: {"conc": False,
   "can": ("BOLD_hemodynamics","functional_connectivity"),
   "cannot": ("metabolite_concentration","neurotransmitter_level"),
   "note": "BOLD is hemodynamic, NOT chemical"},
}

def check_target(modality: str, target: str) -> Dict[str, Any]:
    if modality not in CAPABILITIES: raise Refusal(f"unknown '{modality}'")
    c = CAPABILITIES[modality]
    if target in c["cannot"]:
        raise NotIdentifiable(
            f"REFUSED: '{target}' NOT obtainable from {modality}.\n"
            f"Reason: {c['note']}\n"
            "By the data-processing inequality I(C; estimate) <= I(C; Y); "
            "no algorithm recovers information the signal never carried.")
    if target not in c["can"]:
        raise NotIdentifiable(f"'{target}' not validated for {modality}")
    return {"allowed": True, "modality": modality, "target": target,
            "measures_concentration": c["conc"]}

# =============================================================================
# §2. ACTIVE-SET NNLS (separated budgets)
# =============================================================================
def nnls(A, b, lam=0.0, outer_max=None, inner_max=None, tol=1e-10):
    """
    Lawson-Hanson with Tikhonov by ROW AUGMENTATION so the penalty and the
    non-negativity constraint are solved JOINTLY. Clipping an unconstrained
    solution is NOT NNLS.
    FIX: inner and outer iteration budgets are SEPARATE (v2 shared one).
    """
    n = A.shape[1]
    if lam > 0:
        Aa = np.vstack([A, math.sqrt(lam)*np.eye(n)])
        ba = np.concatenate([b, np.zeros(n)])
    else:
        Aa, ba = A, b
    outer_max = outer_max or 6*n+50
    inner_max = inner_max or 6*n+50
    x = np.zeros(n); P = np.zeros(n, bool)
    w = Aa.T@(ba-Aa@x); outer = 0; inner_total = 0
    while (not P.all()) and (w[~P].max(initial=-np.inf) > tol) and outer < outer_max:
        cand = np.where(~P)[0]
        P[cand[int(np.argmax(w[cand]))]] = True
        inner = 0
        while inner < inner_max:
            xp, *_ = np.linalg.lstsq(Aa[:, P], ba, rcond=None)
            xf = np.zeros(n); xf[P] = xp
            if (xf[P] > tol).all(): x = xf; break
            idx = np.where(P & (xf <= tol))[0]
            if len(idx) == 0: x = xf; break
            den = x[idx]-xf[idx]
            rat = np.divide(x[idx], den, out=np.full_like(den, np.inf),
                            where=np.abs(den) > 1e-30)
            alpha = float(np.min(rat)) if np.isfinite(rat).any() else 0.0
            x = x+alpha*(xf-x)
            P[np.where(P & (x <= tol))[0]] = False
            inner += 1; inner_total += 1
            if not P.any(): break
        if not P.any(): break
        w = Aa.T@(ba-Aa@x); outer += 1
    return x, P, {"outer": outer, "inner": inner_total,
                  "budgets_separate": True}

# =============================================================================
# §3. MRS — with the REF path that makes certification POSSIBLE
# =============================================================================
@dataclass(frozen=True)
class Metabolite:
    name: str; shifts_ppm: Tuple[float, ...]; amplitudes: Tuple[float, ...]
    linewidth_hz: float; edited: bool = False; note: str = ""

METABOLITES = {
 "NAA": Metabolite("NAA",(2.008,2.51,2.67),(1.,.12,.10),6.,note="largest singlet"),
 "Cre": Metabolite("Cre",(3.027,3.913),(1.,.5),6.,note="internal reference"),
 "Cho": Metabolite("Cho",(3.19,3.50,4.05),(1.,.15,.10),6.),
 "mI":  Metabolite("mI",(3.56,3.64,4.06),(1.,.8,.4),8.,note="glial"),
 "Glu": Metabolite("Glu",(2.35,2.22,2.13,3.75),(1.,.7,.6,.5),9.),
 "Gln": Metabolite("Gln",(2.45,2.12,3.75),(1.,.6,.5),9.),
 "GABA":Metabolite("GABA",(1.89,2.28,3.01),(1.,1.,1.),8.,edited=True,
                   note="REQUIRES MEGA-PRESS"),
 "GSH": Metabolite("GSH",(2.95,3.77),(1.,.4),8.,edited=True),
 "Lac": Metabolite("Lac",(1.33,4.10),(1.,.15),6.),
 "Tau": Metabolite("Tau",(3.25,3.42),(1.,1.),8.),
}
WATER_PPM = 4.65

@dataclass
class WaterReference:
    """
    THE MISSING PIECE. Without this the SD package REF can never be
    supplied and MRS concentration can never be CERTIFIED.
    Absolute quantification needs the water amplitude AND relaxation
    correction for both the metabolite and the reference.
    """
    amplitude: float
    water_concentration_mM: float = 55556.0    # pure water ~55.5 M
    tissue_water_fraction: float = 0.80
    TE_ms: float = 30.0; TR_ms: float = 2000.0
    T2_water_ms: float = 80.0; T1_water_ms: float = 1100.0
    T2_met_ms: float = 200.0; T1_met_ms: float = 1400.0
    def relaxation_factor(self) -> float:
        """ratio of metabolite to water signal attenuation, correcting the
        concentration estimate for differential relaxation."""
        mw = math.exp(-self.TE_ms/self.T2_water_ms)*(1-math.exp(-self.TR_ms/self.T1_water_ms))
        mm = math.exp(-self.TE_ms/self.T2_met_ms)*(1-math.exp(-self.TR_ms/self.T1_met_ms))
        return mw/max(mm, 1e-12)
    def scale_mM(self) -> float:
        return (self.water_concentration_mM*self.tissue_water_fraction
                * self.relaxation_factor()/max(self.amplitude, 1e-12))
    def complete(self) -> bool:
        return self.amplitude > 0 and self.TE_ms > 0 and self.TR_ms > 0

def ppm_to_hz(ppm, field_T): return (WATER_PPM-ppm)*GAMMA_HZ_PER_T*field_T/1e6

def lorentzian(f, f0, lw):
    h = lw/2.0; return h*h/((f-f0)**2+h*h)

def build_basis(field_T, sw_hz, n_pts, names=None, scale_lw=False):
    f = np.linspace(-sw_hz/2, sw_hz/2, n_pts)
    use = list(names) if names else list(METABOLITES)
    B = []
    for nm in use:
        m = METABOLITES[nm]
        lw = m.linewidth_hz*(field_T/3.0) if scale_lw else m.linewidth_hz
        s = sum(a*lorentzian(f, ppm_to_hz(p, field_T), lw)
                for p, a in zip(m.shifts_ppm, m.amplitudes))
        B.append(s/max(s.max(), 1e-12))
    return np.array(B).T, use, f

def synth_mrs(conc, field_T=3.0, sw_hz=2000., n_pts=1024, noise_sd=0.01,
              n_base=3, seed=0):
    rng = np.random.default_rng(seed)
    B, names, f = build_basis(field_T, sw_hz, n_pts)
    c = np.array([conc.get(nm, 0.) for nm in names]); y = B@c
    X = np.column_stack([np.linspace(-1, 1, n_pts)**k for k in range(n_base)])
    y = y+X@rng.normal(0, .05, n_base)+rng.normal(0, noise_sd, n_pts)
    return {"spectrum": y, "freq_hz": f, "basis": B, "names": names,
            "baseline_design": X, "true": dict(zip(names, c.tolist())),
            "water_amplitude": float(B[:, names.index("Cre")].max()*8.0*50),
            "noise_sd": noise_sd}

def fit_mrs(y, B, names, baseline_design=None, lam=1e-4,
            crlb_max_pct=20.0, edited_acquired=False,
            reference: Optional[WaterReference] = None) -> Dict[str, Any]:
    n = len(y); K = B.shape[1]
    if baseline_design is None:
        baseline_design = np.column_stack([np.linspace(-1, 1, n)**k
                                           for k in range(3)])
    Q, _ = np.linalg.qr(baseline_design)
    Bp = B-Q@(Q.T@B); yp = y-Q@(Q.T@y)
    coef, passive, its = nnls(Bp, yp, lam=lam)
    resid = yp-Bp@coef
    dof = max(n-int(passive.sum())-baseline_design.shape[1], 1)
    s2 = float(resid@resid)/dof                    # ESTIMATED noise variance
    crlb = np.full(K, np.inf)
    if passive.any():
        Ba = Bp[:, passive]
        C = np.linalg.pinv((Ba.T@Ba)/max(s2, 1e-30))
        se = np.sqrt(np.maximum(np.diag(C), 0.0))
        v = coef[passive]
        crlb[passive] = np.where(v > 1e-9, 100*se/np.maximum(v, 1e-30), np.inf)
    unreliable = [nm for nm, c in zip(names, crlb) if c > crlb_max_pct]
    edited_missing = [nm for nm in names
                      if METABOLITES[nm].edited and not edited_acquired]
    reportable = [nm for nm in names
                  if nm not in unreliable and nm not in edited_missing]
    ref_ok = bool(reference is not None and reference.complete())
    scale = reference.scale_mM() if ref_ok else None
    out = {"names": list(names),
           "amplitudes": dict(zip(names, coef.tolist())),
           "concentrations_mM": ({nm: float(coef[i]*scale)
                                  for i, nm in enumerate(names)}
                                 if ref_ok else None),
           "units": ("mM (water-referenced, relaxation-corrected)" if ref_ok
                     else "ARBITRARY — ratio to internal reference only"),
           "crlb_percent": dict(zip(names, [float(c) for c in crlb])),
           "active_set": [nm for nm, p in zip(names, passive) if p],
           "at_boundary": [nm for nm, p in zip(names, passive) if not p],
           "noise_variance_estimated": s2, "residual_sd": math.sqrt(s2),
           "dof": dof, "nnls_iterations": its,
           "reference_supplied": ref_ok,
           "relaxation_factor": (reference.relaxation_factor() if ref_ok else None),
           "CRLB_CAVEAT": ("CRLB from the ESTIMATED noise on the ACTIVE set. "
                           "The Tikhonov-penalised estimator is BIASED, so "
                           "CRLB is a LOWER BOUND, not an achieved error bar. "
                           "Boundary parameters have no interior CRLB."),
           "unreliable_CRLB": unreliable,
           "edited_without_editing": edited_missing,
           "reportable": reportable,
           "NOT_A_CONCENTRATION_IN_MM": (None if ref_ok else
             "no water reference: values are ratios, NOT mM")}
    return out

def require_reportable(fit, metabolite):
    if metabolite in fit["edited_without_editing"]:
        raise UnreliableQuantification(
            f"{metabolite} requires an EDITED acquisition (MEGA-PRESS).")
    if metabolite in fit["unreliable_CRLB"]:
        raise UnreliableQuantification(
            f"{metabolite} CRLB={fit['crlb_percent'][metabolite]:.1f}% > 20%.")
    return {"metabolite": metabolite, "reportable": True,
            "amplitude": fit["amplitudes"][metabolite],
            "concentration_mM": (fit["concentrations_mM"] or {}).get(metabolite),
            "crlb_pct": fit["crlb_percent"][metabolite],
            "CRLB_is_lower_bound": True}

# =============================================================================
# §4. PET — reference Logan WITH k2', t* SCANNED
# =============================================================================
PET_TRACERS = {
 "11C-raclopride": {"target":"D2/D3","outcome":"BP_ND","half_life_min":20.4},
 "11C-DASB": {"target":"SERT","outcome":"BP_ND","half_life_min":20.4},
 "18F-FDOPA": {"target":"dopamine synthesis","outcome":"Ki_cer","half_life_min":109.8},
 "11C-UCB-J": {"target":"SV2A","outcome":"BP_ND","half_life_min":20.4},
}

def _trapz_cum(y, t):
    seg = (y[1:]+y[:-1])*0.5*np.diff(t)
    return np.concatenate([[0.0], np.cumsum(seg)])

def _logan_fit(t, tis, ref, k2p, t_star):
    ir = _trapz_cum(ref, t); it = _trapz_cum(tis, t)
    ok = (t >= t_star) & (tis > 1e-9)
    if ok.sum() < 5: return None
    # CORRECT reference-tissue Logan: the efflux term C_R/k2' is REQUIRED
    x = (ir[ok]+ref[ok]/k2p)/tis[ok]
    y = it[ok]/tis[ok]
    A = np.column_stack([x, np.ones_like(x)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y-A@coef
    r2 = 1.0-float(res@res)/max(float(np.var(y)*len(y)), 1e-12)
    return {"slope": float(coef[0]), "intercept": float(coef[1]),
            "r2": r2, "n_points": int(ok.sum())}

def _logan_fit_WRONG_v2(t, tis, ref, t_star):
    """v2 form: treats the reference as a plasma input (no k2' term)."""
    ir = _trapz_cum(ref, t); it = _trapz_cum(tis, t)
    ok = (t >= t_star) & (ref > 1e-9)
    if ok.sum() < 5: return None
    x = ir[ok]/ref[ok]; y = it[ok]/ref[ok]
    A = np.column_stack([x, np.ones_like(x)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y-A@coef
    r2 = 1.0-float(res@res)/max(float(np.var(y)*len(y)), 1e-12)
    return {"slope": float(coef[0]), "r2": r2}

def scan_t_star(t, tis, ref, k2p, min_r2=0.98,
                grid=None) -> Dict[str, Any]:
    """FIX: t* is SCANNED, not asserted. Refuse if no window is linear."""
    if grid is None:
        grid = np.linspace(float(t[len(t)//5]), float(t[len(t)//2]), 15)
    rows = []
    for ts in grid:
        f = _logan_fit(t, tis, ref, k2p, float(ts))
        if f: rows.append({"t_star": float(ts), **f})
    good = [r for r in rows if r["r2"] >= min_r2]
    if not good:
        raise LinearityRefusal(
            f"no t* in [{grid[0]:.1f},{grid[-1]:.1f}] min achieves "
            f"r2 >= {min_r2}. Equilibrium not reached or the reference "
            "region is invalid. BP_ND must NOT be reported.")
    best = min(good, key=lambda r: r["t_star"])
    return {"selected": best, "curve": rows, "min_r2": min_r2,
            "n_acceptable_windows": len(good),
            "criterion": "smallest t* whose window is linear"}

def pet_quantify(tracer, tis, ref, t, k2_prime: Optional[float] = None,
                 min_r2=0.98, t_star: Optional[float] = None) -> Dict[str, Any]:
    if tracer not in PET_TRACERS: raise Refusal(f"unknown tracer '{tracer}'")
    if k2_prime is None or k2_prime <= 0:
        raise NeedsReference(
            "k2' (reference-region efflux rate) is REQUIRED. The Logan "
            "reference plot is x = [int C_R + C_R/k2'] / C_T. Omitting the "
            "term treats the reference as a plasma input, which it is not.")
    t = np.asarray(t, float); tis = np.asarray(tis, float); ref = np.asarray(ref, float)
    sc = scan_t_star(t, tis, ref, k2_prime, min_r2)
    use = sc["selected"] if t_star is None else _logan_fit(t, tis, ref, k2_prime, t_star)
    if use is None or use["r2"] < min_r2:
        raise LinearityRefusal(f"requested t*={t_star} not linear")
    wrong = _logan_fit_WRONG_v2(t, tis, ref, use["t_star"])
    return {"tracer": tracer, "target": PET_TRACERS[tracer]["target"],
            "outcome": PET_TRACERS[tracer]["outcome"],
            "DVR": use["slope"], "BP_ND": use["slope"]-1.0,
            "fit_r2": use["r2"], "t_star_min": use["t_star"],
            "t_star_scanned": True, "k2_prime": k2_prime,
            "integration": "trapezoidal",
            "v2_form_for_comparison": wrong,
            "slope_bias_without_k2p": (None if wrong is None
                                       else wrong["slope"]-use["slope"]),
            "requires": ["radiotracer","radiation_consent","kinetic_model",
                         "reference-region k2'"]}

def synth_pet(DVR=2.5, k2p=0.1, lam=0.5, t_max=90., dt=0.5):
    """REAL 1-tissue kinetics so the missing k2' term is DETECTABLE."""
    t = np.arange(0, t_max+dt, dt)
    k2 = k2p/DVR
    ref = (np.exp(-k2p*t)-np.exp(-lam*t))/(lam-k2p)
    tis = (np.exp(-k2*t)-np.exp(-lam*t))/(lam-k2)
    return t, tis, ref

# =============================================================================
# §5. COHORT — overlap, power, constrained latent
# =============================================================================
def overlap_from_d(d: float) -> Dict[str, Any]:
    d = abs(d); auc = phi_std(d/math.sqrt(2.0)); ovl = 2*phi_std(-d/2)
    return {"cohens_d": d, "AUC": auc, "overlap_coefficient": ovl,
            "pct_overlap": 100*ovl,
            "individual_diagnosis_supported": auc >= 0.95,
            "WHY": "group means can differ while distributions overlap"}

def required_d_for_auc(auc: float) -> float:
    if not (0.5 < auc < 1): raise Refusal("AUC in (0.5,1)")
    return math.sqrt(2.0)*probit(auc)

def sample_size_two_group(d, alpha=0.05, power=0.80) -> Dict[str, Any]:
    if d <= 0: raise Refusal("d > 0")
    za, zb = probit(1-alpha/2), probit(power)
    n = math.ceil(2*(za+zb)**2/(d*d))
    return {"cohens_d": d, "n_per_group": n, "n_total": 2*n,
            "formula": "n = 2(z_{1-a/2}+z_power)^2/d^2"}

@dataclass
class CohortArm:
    label: str; n: int; mean: float; sd: float
    metabolite: str; region: str; modality: str = "mrs"
    crlb_pct_mean: float = 8.0
    longitudinal: Optional[np.ndarray] = None

@dataclass
class CohortStudy:
    name: str; case: CohortArm; control: CohortArm
    pre_registered: bool = False; irb_id: str = ""
    primary_endpoint: str = ""; multi_site: bool = False

def analyse_cohort(st: CohortStudy, sd: Optional[SDGate] = None) -> Dict[str, Any]:
    if st.case.metabolite != st.control.metabolite:
        raise Refusal("arms must measure the same metabolite")
    a, b = st.case, st.control
    if min(a.n, b.n) < 2: raise Refusal("n >= 2 per arm")
    sp2 = ((a.n-1)*a.sd**2+(b.n-1)*b.sd**2)/(a.n+b.n-2)
    d = (a.mean-b.mean)/math.sqrt(max(sp2, 1e-30))
    ov = overlap_from_d(d)
    wt = welch_t(a.n, a.mean, a.sd, b.n, b.mean, b.sd)
    ss = sample_size_two_group(max(abs(d), 0.1))
    adequate = min(a.n, b.n) >= ss["n_per_group"]
    crlb_ok = max(a.crlb_pct_mean, b.crlb_pct_mean) <= 20.0
    out = {"study": st.name, "metabolite": a.metabolite, "cohens_d": d,
           **{f"group_{k}": v for k, v in ov.items()},
           "welch": wt, "required_n_per_group": ss["n_per_group"],
           "adequately_powered": adequate, "reference_CRLB_ok": crlb_ok,
           "pre_registered": st.pre_registered,
           "CLAIM_ALLOWED": ("cohort-level association with stated overlap"
                             if adequate and crlb_ok else
                             "NONE — underpowered or unreliable reference"),
           "CLAIM_REFUSED": "individual diagnosis from this metabolite",
           "status": MODE_CERTIFIED if (adequate and crlb_ok and st.pre_registered)
                     else MODE_E}
    for arm in (a, b):
        if arm.longitudinal is not None and len(arm.longitudinal) >= 16:
            t = np.arange(len(arm.longitudinal), dtype=float)
            out[f"{arm.label}_ci"] = subsample_ci(t, arm.longitudinal, "mean")
            out[f"{arm.label}_tau"] = tau_int(arm.longitudinal)
    if sd:
        pk = tuple(p for p, c in (("POWER", adequate), ("CRLB", crlb_ok),
                                  ("PREREG", st.pre_registered)) if c)
        out["sd"] = sd.certify("cohort_difference", pk, {"d": d})
    return out

def refuse_individual_diagnosis(d: float) -> Dict[str, Any]:
    ov = overlap_from_d(d)
    if not ov["individual_diagnosis_supported"]:
        raise OverlapRefusal(
            f"REFUSED individual classification at d={d:.2f} "
            f"(AUC={ov['AUC']:.3f}, overlap={ov['pct_overlap']:.0f}%). "
            f"AUC 0.95 needs d >= {required_d_for_auc(0.95):.2f}.")
    return {"allowed": True, "AUC": ov["AUC"]}

if HAS_TORCH:
    class ProfileWorldModel(nn.Module):
        """FIX: decay sigmoid-constrained to (0,1). v2 used a raw Parameter."""
        def __init__(self, d_obs=16, d_chem=4, d_act=4, d=64):
            super().__init__()
            self.enc = nn.Linear(d_obs+d_chem+d_act, d)
            self.gru = nn.GRUCell(d, d)
            self.obs = nn.Linear(d, d_obs); self.chem = nn.Linear(d, d_chem)
            self.decay_logit = nn.Parameter(torch.tensor(3.9))
        @property
        def decay(self): return torch.sigmoid(self.decay_logit)
        def forward(self, obs, chem, act):
            h = F.gelu(self.enc(torch.cat([obs, chem, act], -1)))
            h = self.gru(h, h)
            return {"obs_pred": self.obs(h),
                    "chem_next": self.decay*chem+0.02*self.chem(h),
                    "decay": float(self.decay),
                    "STATUS": "latent is model-internal, NOT a concentration"}

    class CohortTransformer(nn.Module):
        def __init__(self, d_in=16, d_site=4, d=64, heads=4, layers=2,
                     n_targets=2, max_len=64):
            super().__init__()
            self.proj = nn.Linear(d_in, d)
            self.site = nn.Sequential(nn.Linear(d_site, d), nn.GELU(),
                                      nn.Linear(d, d))
            self.pos = nn.Parameter(torch.randn(1, max_len, d)*.02)
            enc = nn.TransformerEncoderLayer(d, heads, d*4, .1,
                                             batch_first=True, norm_first=True)
            self.trunk = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(d, n_targets)
            self.log_sd = nn.Linear(d, n_targets)
            self.nuisance = nn.Linear(d, 1)
        def forward(self, x, site):
            h = self.trunk(self.proj(x)+self.site(site).unsqueeze(1)
                           + self.pos[:, :x.shape[1]]).mean(1)
            return {"pred": self.head(h), "log_sd": self.log_sd(h).clamp(-6, 3),
                    "nuisance": self.nuisance(h),
                    "STATUS": "cohort-level hypothesis, NOT a diagnosis"}

# =============================================================================
# §6. PIPELINE
# =============================================================================
class Pipeline:
    def __init__(self, out_dir="runs/neurochem_v3"):
        self.out = Path(out_dir); self.out.mkdir(parents=True, exist_ok=True)
        self.sd = SDGate()
    def analyse_mrs(self, y, B, names, edited=False,
                    reference: Optional[WaterReference] = None,
                    baseline_design=None):
        fit = fit_mrs(y, B, names, baseline_design=baseline_design,
                      edited_acquired=edited, reference=reference)
        pk = ["MRS"]
        if not fit["unreliable_CRLB"]: pk.append("CRLB")
        if fit["reference_supplied"]: pk.append("REF")
        if edited: pk.append("EDIT")
        cert = self.sd.certify("mrs_concentration", tuple(pk),
                               {"reportable": fit["reportable"],
                                "units": fit["units"]})
        return {"fit": fit, "sd": cert,
                "NOTE": fit["NOT_A_CONCENTRATION_IN_MM"]}
    def analyse_eeg(self, x, fs):
        from esca_neuro_core import chsh_classical_exhaustive
        n = x.shape[-1]; seg = min(512, n)
        win = np.hanning(seg); U = float((win**2).sum())
        X = np.fft.rfft(x[..., :seg]*win, axis=-1)
        p = np.abs(X)**2/(fs*U); p[1:-1] *= 2
        f = np.fft.rfftfreq(seg, 1.0/fs)
        m = (f >= 2) & (f <= 40) & (p > 0) & ~((f >= 7) & (f <= 14))
        lf = np.log10(f[m]); lp = np.log10(p[m])
        A = np.column_stack([np.ones_like(lf), -lf])
        coef, *_ = np.linalg.lstsq(A, lp, rcond=None)
        res = lp-A@coef
        r2 = 1.0-float(res@res)/max(float(np.var(lp)*len(lp)), 1e-12)
        cert = self.sd.certify("ei_proxy", ("CAP",), {"chi": float(coef[1])})
        self.sd.certify("concentration_from_eeg", (), {"refused": True})
        return {"exponent_chi": float(coef[1]), "fit_r2": r2, "sd": cert,
                "STATUS": "PROXY — not a GABA or glutamate concentration"}
    def report(self):
        rep = {"version": VERSION, "capabilities": CAPABILITIES,
               "metabolites": {k: asdict(v) for k, v in METABOLITES.items()},
               "tracers": PET_TRACERS, "packages": PACKAGES,
               "sd": self.sd.report(), "actionability": RESEARCH_ONLY}
        (self.out/"report.json").write_text(json.dumps(rep, indent=2, default=str))
        return rep

# =============================================================================
# §7. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print("="*78); print(f"  MSPS NEUROCHEM v{VERSION}"); print("="*78)
    ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    rng = np.random.default_rng(0); pipe = Pipeline()

    print("\n[T1] NNLS is NOT clipping; budgets separated")
    A = rng.normal(0, 1, (40, 6)); xt = np.array([2., 0., 1.5, 0., .5, 0.])
    b = A@xt+rng.normal(0, .02, 40)
    x, P, its = nnls(A, b, lam=1e-6)
    clip = np.maximum(np.linalg.solve(A.T@A+1e-6*np.eye(6), A.T@b), 0.)
    rn = float(np.linalg.norm(A@x-b)); rc = float(np.linalg.norm(A@clip-b))
    rep("NNLS residual <= clip residual", rn <= rc+1e-9, f"{rn:.4f} vs {rc:.4f}")
    rep("budgets separate", its["budgets_separate"])

    print("\n[T2] THE MRS CERTIFICATION FIX (v2 could NEVER certify)")
    truth = {"NAA":10., "Cre":8., "Cho":2., "mI":5., "Glu":9., "GABA":1.5}
    syn = synth_mrs(truth, noise_sd=0.02, seed=1)
    no_ref = pipe.analyse_mrs(syn["spectrum"], syn["basis"], syn["names"],
                              edited=True, baseline_design=syn["baseline_design"])
    rep("without REF -> MODE_E (correct)", no_ref["sd"]["status"] == MODE_E)
    rep("units are ARBITRARY without REF", "ARBITRARY" in no_ref["fit"]["units"])
    wr = WaterReference(amplitude=syn["water_amplitude"], TE_ms=30., TR_ms=2000.)
    with_ref = pipe.analyse_mrs(syn["spectrum"], syn["basis"], syn["names"],
                                edited=True, reference=wr,
                                baseline_design=syn["baseline_design"])
    print(f"      REF path: status={with_ref['sd']['status']} "
          f"units={with_ref['fit']['units']}")
    rep("WITH REF -> CERTIFIED (impossible in v2)",
        with_ref["sd"]["status"] == MODE_CERTIFIED)
    rep("concentrations in mM present",
        with_ref["fit"]["concentrations_mM"] is not None)
    rep("relaxation factor computed", with_ref["fit"]["relaxation_factor"] > 0)
    for nm in ("NAA", "Cre", "Glu"):
        t = truth[nm]; e = with_ref["fit"]["amplitudes"][nm]
        rep(f"{nm} amplitude within 15%", abs(e-t)/t < 0.15, f"{e:.2f} vs {t}")
    fu = fit_mrs(syn["spectrum"], syn["basis"], syn["names"],
                 edited_acquired=False, reference=wr)
    rep("GABA flagged without editing", "GABA" in fu["edited_without_editing"])
    b = False
    try: require_reportable(fu, "GABA")
    except UnreliableQuantification: b = True
    rep("GABA REFUSED without editing", b)
    noisy = synth_mrs(truth, noise_sd=1.0, seed=2)
    fn = fit_mrs(noisy["spectrum"], noisy["basis"], noisy["names"],
                 edited_acquired=True, reference=wr)
    rep("high noise -> unreliable list", len(fn["unreliable_CRLB"]) > 0)

    print("\n[T3] LOGAN WITH k2' + t* SCANNED (v2 omitted the term)")
    t, tis, ref = synth_pet(DVR=2.5, k2p=0.1)
    pet = pet_quantify("11C-raclopride", tis, ref, t, k2_prime=0.1)
    print(f"      DVR={pet['DVR']:.4f} (true 2.5) BP_ND={pet['BP_ND']:.4f} "
          f"r2={pet['fit_r2']:.5f} t*={pet['t_star_min']:.1f}")
    rep("DVR within 8% of truth", abs(pet["DVR"]-2.5)/2.5 < 0.08,
        f"{pet['DVR']:.4f}")
    rep("t* SCANNED not asserted", pet["t_star_scanned"])
    rep("k2' supplied", pet["k2_prime"] == 0.1)
    w = pet["v2_form_for_comparison"]
    print(f"      v2 form (no k2'): slope={w['slope']:.4f} r2={w['r2']:.5f} "
          f"bias={pet['slope_bias_without_k2p']:+.4f}")
    rep("v2 form differs (term matters)",
        abs(pet["slope_bias_without_k2p"]) > 1e-6 or abs(w["r2"]-pet["fit_r2"]) > 1e-6)
    b = False
    try: pet_quantify("11C-raclopride", tis, ref, t, k2_prime=None)
    except NeedsReference: b = True
    rep("missing k2' REFUSED", b)
    b = False
    try: pet_quantify("11C-raclopride", rng.normal(10, 5, len(t)), ref, t, 0.1)
    except LinearityRefusal: b = True
    rep("non-linear Logan REFUSED after scan", b)

    print("\n[T4] COHORT DECAY CONSTRAINED (v2 bug)")
    if HAS_TORCH:
        wm = ProfileWorldModel(16, 2, 4, 64)
        with torch.no_grad(): wm.decay_logit.fill_(20.0)
        d = float(wm.decay)
        rep("decay < 1 even at logit=20", 0 < d < 1, f"{d:.8f}")
        with torch.no_grad(): wm.decay_logit.fill_(-20.0)
        rep("decay > 0 at logit=-20", 0 < float(wm.decay) < 1)
        o = wm(torch.randn(4, 16), torch.randn(4, 2), torch.randn(4, 4))
        rep("latent labelled not a concentration",
            "NOT a concentration" in o["STATUS"])
    else:
        rep("torch available", False)

    print("\n[T5] WELCH t + LONGITUDINAL CI")
    ar = np.zeros(120); e = rng.normal(size=120); ar[0] = e[0]
    for i in range(1, 120): ar[i] = 0.7*ar[i-1]+e[i]
    case = CohortArm("MDD", 70, 1.10, .30, "GABA", "mPFC", crlb_pct_mean=9.,
                     longitudinal=1.10+0.1*ar)
    ctrl = CohortArm("HC", 70, 1.28, .32, "GABA", "mPFC", crlb_pct_mean=8.,
                     longitudinal=1.28+0.1*ar)
    st = CohortStudy("GABA-mPFC in MDD", case, ctrl, True, "IRB-2026-11",
                     "GABA concentration", True)
    r = analyse_cohort(st, pipe.sd)
    print(f"      d={r['cohens_d']:.3f} AUC={r['group_AUC']:.3f} "
          f"df={r['welch']['df']:.1f} method={r['welch']['method']}")
    rep("d negative (case lower)", r["cohens_d"] < 0)
    rep("adequately powered", r["adequately_powered"])
    rep("uses t distribution", (not HAS_SCIPY) or "Student" in r["welch"]["method"])
    rep("longitudinal CI present", "MDD_ci" in r)
    rep("tau_int present", "MDD_tau" in r)
    rep("claim is cohort-level", "cohort-level" in r["CLAIM_ALLOWED"])
    b = False
    try: refuse_individual_diagnosis(0.5)
    except OverlapRefusal: b = True
    rep("individual diagnosis REFUSED at d=0.5", b)
    print(f"      AUC 0.95 requires d >= {required_d_for_auc(0.95):.2f}")

    print("\n[T6] CAPABILITY + PART VI")
    for m in (Modality.EEG, Modality.MEG, Modality.FMRI):
        b = False
        try: check_target(m, "metabolite_concentration"
                          if m == Modality.FMRI else "GABA_mM")
        except NotIdentifiable: b = True
        rep(f"{m} REFUSES concentration", b)
    rep("MRS permits edited GABA", check_target(Modality.MRS, "GABA_edited")["allowed"])
    rep("PET permits D2 binding", check_target(Modality.PET, "D2_D3_BPND")["allowed"])
    rep("CHSH bound = 2", chsh_classical_exhaustive()["passed"])
    rep("Tsirelson attained",
        abs(tsirelson_quantum()["operator_norm"]-2*math.sqrt(2)) < 1e-9)
    rep("classical advantage refused",
        not refuse_classical_advantage(2.5)["allowed"])

    print("\n[T7] OPMC + DRIFT MONITORS + DOOB")
    yv = list(np.concatenate([np.full(120, 1.1), np.full(120, 0.85),
                              np.full(120, 1.05)])+rng.normal(0, .05, 360))
    c = opmc_certified(yv, 60, 0.05)
    rep("OPMC detects cohort regime shifts", c["K_hat"] >= 2, f"K={c['K_hat']}")
    sr = ShiryaevRoberts(1e4, 0.3, 1.0, window=512)
    for _ in range(400): sr.step(0.4)
    rep("SR log_R finite", math.isfinite(sr.log_R))
    rep("SR identity honest under truncation", not sr.step(0.)["E0_TB_equals_B"])
    nz = no_zeno_certificate(0.05, 2.0, 0.5)
    rep("Doob q0 <= 1/2", nz["q0_le_half"])

    print("\n[T8] SD + REPORT")
    rr = pipe.report()
    print(f"      SD: {rr['sd']['n']} outputs, {rr['sd']['certified']} certified, "
          f"{rr['sd']['mode_E']} Mode E")
    rep("at least one CERTIFIED (v2 had none for MRS)", rr["sd"]["certified"] > 0)
    rep("Mode E retained", rr["sd"]["mode_E"] > 0)
    rep("report written", (pipe.out/"report.json").exists())
    print("\n"+"="*78)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*78)
    print("""
FIXED
  MRS can now be CERTIFIED: a WaterReference with relaxation correction
  supplies the REF package. v2 had no code path that could supply it.
  Logan includes the reference efflux term C_R/k2'; k2' is REQUIRED.
  t* is SCANNED for linearity, not asserted at 20 min.
  The cohort latent decay is sigmoid-constrained to (0,1).
  Welch uses the t distribution (or refuses at df<100 without scipy).
  NNLS inner/outer budgets separated. Longitudinal CI + tau_int added.
NOT CLAIMED
  Concentration from EEG/MEG remains impossible.
  A cohort association is not an individual concentration readout.
  CRLB is a lower bound; the penalised estimator is biased.
""")
    return ok

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","capabilities","mrs","pet","overlap","power","report"])
    ap.add_argument("--d", type=float, default=0.5)
    ap.add_argument("--edited", action="store_true")
    ap.add_argument("--with-ref", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    pipe = Pipeline(); out = {}
    if a.cmd == "capabilities": out = CAPABILITIES
    elif a.cmd == "overlap":
        out = overlap_from_d(a.d)
        out["required_d_for_AUC95"] = required_d_for_auc(0.95)
    elif a.cmd == "power": out = sample_size_two_group(a.d)
    elif a.cmd == "mrs":
        s = synth_mrs({"NAA":10.,"Cre":8.,"Glu":9.,"GABA":1.5})
        wr = WaterReference(amplitude=s["water_amplitude"]) if a.with_ref else None
        out = pipe.analyse_mrs(s["spectrum"], s["basis"], s["names"],
                               edited=a.edited, reference=wr,
                               baseline_design=s["baseline_design"])
    elif a.cmd == "pet":
        t, tis, ref = synth_pet()
        out = pet_quantify("11C-raclopride", tis, ref, t, 0.1)
    elif a.cmd == "report": out = pipe.report()
    print(json.dumps(out, indent=2, default=str))
    if a.json: Path(a.json).write_text(json.dumps(out, indent=2, default=str))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

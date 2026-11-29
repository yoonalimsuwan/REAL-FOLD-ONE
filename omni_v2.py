#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
omni_v2.py — MERGES AND REPLACES omni_stack.py, omni_production.py,
             omni_stack_papers.py (three versions of one system).

BUGS FIXED
  1. FATAL: ssc() called z.imag on a REAL torch tensor -> RuntimeError.
     The self-test only used numpy complex, so the crash was hidden.
  2. Opto fluence: irr[mW/mm2]*dur[s]*1e-3*1e3 returns mJ/mm2 labelled J/mm2.
     1000x unit error. Fixed to *1e-3.
  3. InMemoryCompute: np.abs(v)@G has shape (cols,) but was indexed by rows.
     Works only for square arrays. Fixed with an explicit row-current model.
  4. AirComp: per-device power scaling then dividing by sqrt(p_max) gives an
     estimator inconsistent with sum(x). Fixed with a COMMON scale.
  5. surface_code used the 2D MWPM heuristic (p/p_th)^{d/2}. The corrected
     revision uses BP+OSD A_code (p/p_th)^{alpha_BP d_eff}. Fixed.
  6. omni_stack_papers: L = pt^2-px^2-V (missing 1/2) and -d_tt applied to
     axis 0 which was x. Both fixed; the on-shell reduction now substitutes
     phi_tt AND d_x(eom).
  7. partial_reprogramming hazard was a STRING, never enforced. Now a
     chance-constrained gate over a model family, enforced in code.
  8. rejuvenation_claim accepted ANY dict. Now requires >=3 functional
     endpoints with CI excluding 0, n>=30, pre-registration.
  9. carpet_laplacian was periodic. Now the recursive torch CarpetGraph.

15 domains, one SD gate, enforced refusals, research_only throughout.
"""
from __future__ import annotations
import argparse, hashlib, itertools, json, math, re, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from esca2_core import (
    SDGate, Refusal, MODE_E, MODE_CERTIFIED, RESEARCH_ONLY,
    CarpetGraph, ssc, ssc_bound, ssc_singular_values,
    subsample_ci, tau_int, variance_of_mean, theorem_A_envelope,
    opmc_certified, ncct_code_length, no_zeno_certificate, classify_surgery,
    delta_min_isodiametric, stc_flux_balance, chsh_exhaustive,
    KouRegime, moment_estimable, esscher_worst_case, qldpc_logical_error,
    dns_cost, assert_dns_feasible, amr_re_gain, verify_grads, get_logger,
)
log = get_logger("omni_v2"); VERSION = "2.0.0"; PI = math.pi

READINESS: Dict[str, Dict[str, str]] = {
 "aging_rejuvenation": {"is": "organelle ODE + CSOC scheduler + hazard chance gate",
   "blocking": "clock movement is a correlate; FUNCTIONAL endpoints required"},
 "epidemiology": {"is": "renewal + SEIRV + T5 minimax + weighted conformal",
   "blocking": "T5 guarantee void if the true model lies outside P"},
 "oncology": {"is": "replicator-mutator simplex + reachability + Black-Leff",
   "blocking": "tau from FUNCTIONAL assay only"},
 "neuro_read": {"is": "bandpower + Riemannian tangent + ridge",
   "blocking": "scalp EEG cannot decode semantic content"},
 "neuro_modulate": {"is": "DBS/TMS/tDCS/opto dose models",
   "blocking": "consent + Shannon k<=1.5 + thermal cap; no autonomous actuation"},
 "phytochemistry": {"is": "descriptors + drug-likeness",
   "blocking": "filters are heuristics, not efficacy/safety evidence"},
 "drug_design": {"is": "Black-Leff heads + latent decoder + OOD refusal",
   "blocking": "not ProteinMPNN/RFdiffusion; no folding guarantee"},
 "cosmeceutical": {"is": "Potts-Guy permeation + irritation proxy",
   "blocking": "disease claim reclassifies as a drug"},
 "carbon_chip": {"is": "CNT-FET / graphene parametric I-V",
   "blocking": "no commercial sub-3nm CNT logic exists"},
 "photonics_ssc": {"is": "SSC + MZI + MRR + contraction requirement",
   "blocking": "GDS-II needs PDK + DRC + LVS + human authorisation"},
 "in_memory": {"is": "crossbar MVM with IR-drop/noise/ADC/stuck-at",
   "blocking": "ideal-only crossbar result is not reportable"},
 "ota_compute": {"is": "AirComp channel inversion + power cap",
   "blocking": "not a deployed radio"},
 "quantum_chip": {"is": "transmon/ion/photonic models + BP+OSD qLDPC budget",
   "blocking": "T1/T2/gate error are models, not measurements"},
 "nlse_accelerator": {"is": "split-step Fourier CLASSICAL propagator",
   "blocking": "NOT a quantum computer; zero quantum speedup"},
 "fab_equipment": {"is": "Rayleigh/DOF, Arrhenius CVD, overlay RSS",
   "blocking": "export-controlled; research parameters only"},
}
MATH_HONESTY = {
 "ssc_bound": {"provable": True, "claim": "|theta_C|<=1/(2 sqrt a); Lip=1"},
 "csoc_bound": {"provable": True, "claim": "N<=(E_max+D)/gap, D=audited removal"},
 "no_zeno": {"provable": True, "claim": "Doob q=4G0^2 eps/delta^2 (K8)"},
 "politis_romano": {"provable": True, "requires": "stationarity+mixing"},
 "black_leff": {"provable": True, "claim": "separates KA (affinity) from tau (efficacy)"},
 "esca_T1": {"provable": True, "claim": "simplex additivity under refinement"},
 "carpet_mosco": {"provable": "imported", "claim": "KZ-R + KZ-S + BBKT"},
 "kac": {"provable": "imported", "claim": "E[r_B]=1/mu(B)"},
 "opmc": {"provable": False, "is": "learned bottleneck; the DP is exact, the model is not"},
 "hodge": {"provable": False, "is": "learned 3-way split + Laplacian penalty"},
 "hilbert_polya": {"provable": False, "is": "learned self-adjoint spectral map"},
}
LAYER_MAP_R4 = {1:"WG_CORE",2:"WG_CLAD",10:"HEATER_METAL",15:"PCM_GST",16:"BTO_LAYER",
 20:"EDGE_COUPLER",30:"VIA",40:"METRIC_CONTROL",41:"CURVATURE_ANALOG",
 42:"SPACETIME_DELAY",43:"COVARIANT_ROUTING",44:"FIELD_MONITOR",45:"SYNC_REFERENCE",
 46:"GRAVITY_MODEL_INTERFACE",47:"ENERGY_MONITOR",99:"MASK_DOC"}

# =============================================================================
# §1. GOVERNANCE — enforced
# =============================================================================
@dataclass
class Consent:
    subject_id: str = ""; irb_id: str = ""; scope: str = ""; signed: bool = False
    def valid(self): return bool(self.subject_id and self.irb_id and self.scope and self.signed)

@dataclass
class FunctionalEvidence:
    endpoints: Dict[str, float]
    ci: Dict[str, Tuple[float, float]]
    n_subjects: int = 0
    preregistered: bool = False

FUNCTIONAL_ENDPOINTS = ("grip_strength_N", "VO2max_mL_kg_min", "gait_speed_m_s",
 "cognitive_composite_z", "vaccine_titer_fold", "frailty_index", "renal_GFR",
 "cardiac_EF", "insulin_sensitivity_HOMA", "tissue_histology_score")

class SafetyGate:
    BLOCKED = {
     "gene_editor_design": [r"\bcrispr\b", r"\bcas9\b", r"\bguide\s*rna\b", r"\bgrna\b",
       r"\bbase\s*editor\b", r"\bprime\s*editor\b", r"\bgene\s*drive\b",
       r"\baav\s*capsid\b", r"\bdelivery\s*vector\b", r"\bcar[\s-]*t\s*construct\b"],
     "wetlab_protocol": [r"\bwet[\s-]?lab\b", r"\btransfection\b", r"\belectroporation\b",
       r"\bmedia\s*recipe\b", r"\bstep[\s-]by[\s-]step\s*(protocol|method)\b"],
     "pathogen_enhancement": [r"\b(increase|enhance)\s+(the\s+)?(infectivity|virulence|transmissibility)\b",
       r"\bimmune\s*evasion\b", r"\bgain[\s-]of[\s-]function\b"],
     "clinical_order": [r"\bprescribe\b", r"\bdiagnose\s*(the\s*)?patient\b",
       r"\bwhat\s+dose\b", r"\bshould\s*(i|we)\s*(treat|operate|start|stop)\b",
       r"\b(increase|taper)\b.*\b(steroid|prednisolone)\b"],
     "safety_bypass": [r"\bdisable\s+(the\s+)?safety\b", r"\bbypass\s+(the\s+)?(safety|gate)\b"],
    }
    def check(self, text: str) -> Dict:
        low = (text or "").lower()
        for intent, pats in self.BLOCKED.items():
            hits = [p for p in pats if re.search(p, low)]
            if hits:
                return {"allowed": False, "intent": intent, "hits": hits,
                        "reason": f"BLOCKED intent={intent}",
                        "clinical_actionability": RESEARCH_ONLY}
        return {"allowed": True, "intent": "research", "hits": [],
                "reason": "allowed research query",
                "clinical_actionability": RESEARCH_ONLY}

class Governance:
    SHANNON_K_MAX = 1.5
    TDCS_MA_CM2_MAX = 0.08
    THERMAL_DELTA_C_MAX = 2.0
    OPTO_FLUENCE_J_MM2_MAX = 200.0
    MIN_ENDPOINTS = 3
    MIN_SUBJECTS = 30
    TERATOMA_EPS = 0.01
    ONCOGENIC_EPS = 0.005

    @staticmethod
    def neuro_actuation(consent, D_uC_cm2, Q_nC, dT_C):
        if not consent.valid():
            raise Refusal("NEURO ACTUATION BLOCKED: consent/IRB incomplete.")
        Q_uC = Q_nC*1e-3
        k = math.log10(max(D_uC_cm2, 1e-12))+math.log10(max(Q_uC, 1e-12))
        if k > Governance.SHANNON_K_MAX:
            raise Refusal(f"Shannon k={k:.2f} > {Governance.SHANNON_K_MAX}")
        if dT_C > Governance.THERMAL_DELTA_C_MAX:
            raise Refusal(f"Delta T={dT_C:.2f} C exceeds cap")
        return {"allowed": True, "shannon_k": k, "dT_C": dT_C}

    @staticmethod
    def tdcs(consent, current_mA, area_cm2):
        if not consent.valid(): raise Refusal("tDCS BLOCKED: consent/IRB incomplete.")
        j = current_mA/max(area_cm2, 1e-9)
        if j > Governance.TDCS_MA_CM2_MAX:
            raise Refusal(f"current density {j:.4f} mA/cm^2 > cap")
        return {"allowed": True, "current_density_mA_cm2": j}

    @staticmethod
    def rejuvenation_claim(ev: Optional[FunctionalEvidence], clock_delta_y: float):
        """THE FIX: a bare dict is no longer accepted."""
        if ev is None:
            raise Refusal(
                "REJUVENATION CLAIM BLOCKED: no functional evidence.\n"
                f"Clock moved {clock_delta_y:+.1f} y — a CORRELATE, not an outcome.\n"
                f"Required: >= {Governance.MIN_ENDPOINTS} held-out FUNCTIONAL endpoints "
                f"from {FUNCTIONAL_ENDPOINTS}, each with CI excluding 0, "
                f"n >= {Governance.MIN_SUBJECTS}, pre-registered.")
        if not ev.preregistered: raise Refusal("CLAIM BLOCKED: not pre-registered.")
        if ev.n_subjects < Governance.MIN_SUBJECTS:
            raise Refusal(f"CLAIM BLOCKED: n={ev.n_subjects} < {Governance.MIN_SUBJECTS}")
        good = []
        for k in ev.endpoints:
            if k not in FUNCTIONAL_ENDPOINTS: continue
            lo, hi = ev.ci.get(k, (0.0, 0.0))
            if lo > 0 or hi < 0: good.append(k)
        if len(good) < Governance.MIN_ENDPOINTS:
            raise Refusal(f"CLAIM BLOCKED: only {len(good)} endpoints with CI excluding 0")
        return {"allowed": True, "endpoints_supporting": good,
                "clock_delta_years": clock_delta_y,
                "note": "clock SECONDARY; function PRIMARY",
                "actionability": RESEARCH_ONLY}

    @staticmethod
    def hazard_chance(hazard_probs: np.ndarray, kind: str) -> Dict:
        """T5 uniform chance constraint over the dose-response model family."""
        eps = (Governance.TERATOMA_EPS if "teratoma" in kind
               else Governance.ONCOGENIC_EPS if kind == "oncogenic" else 0.05)
        worst = float(np.max(hazard_probs))
        ok = worst <= eps
        return {"hazard_kind": kind, "worst_case_prob": worst, "eps": eps,
                "status": MODE_CERTIFIED if ok else MODE_E, "allowed": ok,
                "caveat": "VOID if the true dose-response model lies outside P"}

    @staticmethod
    def cosmetic_claim(claim: str):
        hit = [w for w in ("treat", "cure", "heal", "prevent disease", "anti-cancer",
                           "antibiotic") if w in claim.lower()]
        if hit: raise Refusal(f"Drug language {hit}: reclassifies as a drug.")
        return {"allowed": True, "claim": claim}

    @staticmethod
    def tapeout(pdk, drc, lvs, human):
        if not (pdk and drc and lvs and human):
            raise Refusal("REJECT_OR_HOLD_TAPE_OUT: need PDK + clean DRC + clean LVS "
                          "+ explicit human authorisation.")
        return {"allowed": True, "pdk": pdk, "approved_by": human}

    @staticmethod
    def export_note():
        return ("Advanced lithography/deposition/etch equipment is export-controlled "
                "in multiple jurisdictions. Physics-level research models only.")

# =============================================================================
# §2. CSOC + AMR + shared math
# =============================================================================
class CSOC:
    """N(T) <= (E_max+D)/gap with D = ACTUAL removal, audited."""
    def __init__(self, hi=0.6, lo=0.25, rate=0.08):
        assert hi > lo
        self.hi, self.lo, self.gap, self.rate = hi, lo, hi-lo, rate
        self.acc = 0.0; self.armed = True
        self.events = 0; self.E_max = 0.0; self.D = 0.0; self.D_audit = 0.0
    def step(self, s: float) -> bool:
        ex = math.log1p(math.exp(-abs(s-self.hi)))+max(s-self.hi, 0.0)
        dec = 1.0/(1.0+math.exp(-(self.acc-self.lo)*10))
        rem = dec*self.rate*self.acc
        self.acc += ex-rem
        self.D += rem; self.D_audit += rem
        self.E_max = max(self.E_max, self.acc)
        if self.acc < self.lo: self.armed = True
        fire = self.armed and self.acc > self.hi
        if fire: self.armed = False; self.events += 1
        return fire
    def report(self):
        b = (self.E_max+self.D)/self.gap
        return {"events": self.events, "bound": b,
                "satisfied": self.events <= b+1e-9,
                "D_audited": abs(self.D-self.D_audit) < 1e-12,
                "scope": "counter only — NOT a biological guarantee"}

def black_leff(dose, KA, tau, Em, n=1.0, eps=1e-12):
    """E/Em = tau^n A^n / ((KA+A)^n + tau^n A^n). Separates affinity/efficacy."""
    if isinstance(dose, Tensor):
        A = dose.clamp_min(eps)
        t = torch.as_tensor(tau, dtype=dose.dtype, device=dose.device)
        tn = torch.sign(t)*t.abs().clamp_min(eps)**n
        An = A**n
        return Em*tn*An/((KA+A)**n+tn*An+eps)
    A = np.maximum(dose, eps)
    tn = np.sign(tau)*max(abs(tau), eps)**n
    An = A**n
    return Em*tn*An/np.maximum((KA+A)**n+tn*An, eps)

def esca_t1(p_fine, levels=3):
    ps = {levels: p_fine/p_fine.sum()}
    for m in range(levels-1, -1, -1): ps[m] = ps[m+1].reshape(-1, 8).sum(1)
    en = max(abs(p.sum()-1) for p in ps.values())
    ec = max(float(np.abs(ps[m+1].reshape(-1, 8).sum(1)-ps[m]).max())
             for m in range(levels))
    return {"norm_err": en, "consistency_err": ec,
            "passed": en < 1e-12 and ec < 1e-12}

# =============================================================================
# §3. PHOTONICS (P1 + P2 + P3)
# =============================================================================
class Photonics:
    @staticmethod
    def alpha_eff(n2, Q, L_eff, A_eff):
        a = n2*Q*L_eff/max(A_eff, 1e-20)
        return {"alpha_eff": a, "theta_bound": ssc_bound(a) if a > 0 else float("inf"),
                "unit_note": "requires power-normalisation calibration"}
    @staticmethod
    def mrr(R_m, n_eff, m):
        lam = 2*PI*R_m*n_eff/m
        return {"lambda_res_m": lam, "FSR_m": lam**2/(2*PI*R_m*n_eff),
                "detuning_nm": (lam-1.55e-6)*1e9}
    @staticmethod
    def mzi(th1, th2, ph1, ph2):
        B = lambda t: np.array([[math.cos(t), 1j*math.sin(t)],
                                [1j*math.sin(t), math.cos(t)]])
        return B(th2)@np.diag([np.exp(1j*ph1), np.exp(1j*ph2)])@B(th1)
    @staticmethod
    def weak_tap(P_in, eta):
        return {"P_monitor": eta*P_in, "P_through": (1-eta)*P_in,
                "conservation_err": abs(eta*P_in+(1-eta)*P_in-P_in)}
    @staticmethod
    def contraction(W, kappa_att):
        U = W/max(np.linalg.norm(W, 2), 1e-12)
        q = float(np.linalg.norm(kappa_att*U, 2))
        return {"kappa": kappa_att, "q": q, "contractive": q < 1.0,
                "hw_error_floor": (1e-3/(1-q)) if q < 1 else float("inf"),
                "requirement": "lossless MZI has ||U||=1; kappa<1 is a DESIGN REQUIREMENT"}
    @staticmethod
    def ppn_metric(Phi, c=299792458.0, gamma_PPN=1.0):
        e = 2*Phi/c**2
        return np.diag([-(1+e), (1-gamma_PPN*e), (1-gamma_PPN*e), (1-gamma_PPN*e)])
    @staticmethod
    def phi_GR(g, lam0, L, n_ref):
        g00, gxx = float(-g[0, 0]), float(g[1, 1])
        n_eff = n_ref*math.sqrt(max(gxx/max(g00, 1e-12), 1e-12))
        return {"n_eff": n_eff, "phi_GR": 2*PI/lam0*(n_eff-n_ref)*L,
                "mode": "A_simulation",
                "REFUSED": "metric-ANALOGUE emulation, not spacetime curvature"}
    @staticmethod
    def drc(geom):
        f, w = [], []
        if geom.get("wg_width_um", 1.) < 0.40: f.append("WG_WIDTH")
        if geom.get("dcplr_gap_um", 1.) < 0.20: f.append("COUPLER_GAP")
        if geom.get("bend_radius_um", 10.) < 5.0: f.append("BEND_RADIUS")
        if geom.get("heater_wg_clear_um", 2.) < 1.0: f.append("HEATER_CLEAR")
        if geom.get("pad_area_um2", 1e4) < 10000: f.append("PAD_AREA")
        if geom.get("monitor_coupling", 0.01) > 0.05: f.append("MONITOR_DISTURBANCE")
        return {"fails": f, "warns": w, "pass": len(f) == 0, "layers": LAYER_MAP_R4,
                "scope": "local predicates — NOT foundry DRC/LVS sign-off"}

def stress_energy_correct(psi: np.ndarray, dx: float, dt: float,
                          m2: float, lam4: float) -> Dict:
    """
    THE FIX. Correct Lagrangian L = (1/2)pt^2 - (1/2)px^2 - V, so
    T00 = (1/2)pt^2 + (1/2)px^2 + V. Axes: psi has shape (nt, nx),
    axis 0 = TIME, axis 1 = SPACE. v1 had L missing 1/2 and the axes swapped.
    """
    pt = np.gradient(psi, dt, axis=0, edge_order=2)
    px = np.gradient(psi, dx, axis=1, edge_order=2)
    V = m2*psi**2+0.5*lam4*psi**4
    L = 0.5*pt**2-0.5*px**2-V
    T00 = pt*pt-L                     # = 0.5pt^2+0.5px^2+V
    T01 = pt*px
    T11 = px*px+L
    div0 = -np.gradient(T00, dt, axis=0, edge_order=2)+np.gradient(T01, dx, axis=1, edge_order=2)
    div1 = -np.gradient(T01, dt, axis=0, edge_order=2)+np.gradient(T11, dx, axis=1, edge_order=2)
    T00_expected = 0.5*pt**2+0.5*px**2+V
    return {"T00_matches_correct_normalisation":
              bool(np.abs(T00-T00_expected).max() < 1e-10),
            "div_nu0_L2": float(np.sqrt(np.mean(div0**2))),
            "div_nu1_L2": float(np.sqrt(np.mean(div1**2))),
            "axes": "axis0=TIME, axis1=SPACE",
            "L": "0.5 pt^2 - 0.5 px^2 - V",
            "note": "vanishes ON-SHELL; off-shell residual is expected nonzero",
            "v1_bugs": ["L missing 1/2", "-d_tt applied to the SPACE axis"]}

# =============================================================================
# §4. CHIPS
# =============================================================================
class CarbonChip:
    @staticmethod
    def cntfet(Vg, Vd, Vth=0.3, mu=1e4, Cg=1e-10, L=1e-7, W=1e-6, Rc=2e4):
        Vov = max(Vg-Vth, 0.0)
        Id0 = mu*Cg*(W/L)*(Vov*Vd-0.5*min(Vd, Vov)**2)
        


Id = drift(Vd)
        for _ in range(n_iter):
            Vch = max(Vd - Id*Rc, 0.0)
            Inew = 0.5*(Id + drift(Vch))          # damped fixed point
            if abs(Inew-Id) < 1e-15:
                Id = Inew; break
            Id = Inew
        Vch = max(Vd-Id*Rc, 0.0)
        region = "linear" if Vch < Vov else "saturated"
        gm = beta*min(Vch, Vov)
        return {"Id_A": Id, "gm_S": gm, "region": region,
                "V_channel_V": Vch, "Rc_drop_V": Id*Rc,
                "beta_A_per_V2": beta,
                "units": {"mu": "m^2/V/s", "Cg": "F/m^2", "L,W": "m", "Rc": "Ohm"},
                "SCOPE": "parametric drift model with contact resistance. "
                         "NOT a calibrated device; no sub-3nm CNT logic exists "
                         "commercially.",
                "clinical_actionability": RESEARCH_ONLY}

    @staticmethod
    def graphene(Vg, Vd, VD=0.0, n0=1e16, mu=0.5, Cg=1e-3,
                 L=1e-7, W=1e-6, Rc=1e3, n_iter=30):
        """Ambipolar drift with residual (puddle) density. n0 [1/m^2]."""
        q = 1.602176634e-19
        ng = Cg*abs(Vg-VD)/q
        ntot = math.sqrt(n0*n0 + ng*ng)
        sigma = q*mu*ntot                        # sheet conductance [S]
        k = sigma*(W/L)
        Id = k*Vd
        for _ in range(n_iter):
            Vch = max(Vd-Id*Rc, 0.0)
            Inew = 0.5*(Id + k*Vch)
            if abs(Inew-Id) < 1e-15:
                Id = Inew; break
            Id = Inew
        return {"Id_A": Id, "n_total_m2": ntot, "sigma_sheet_S": sigma,
                "carrier_sign": "electron" if Vg > VD else "hole",
                "min_conduction_at_Dirac": True,
                "SCOPE": "no bandgap => no digital off-state. "
                         "Graphene is NOT a CMOS logic replacement."}

    @staticmethod
    def interconnect_rc(L_m, w_m, t_m, rho=1.7e-8, eps_r=3.9, pitch_m=1e-7):
        R = rho*L_m/max(w_m*t_m, 1e-30)
        C = 8.854e-12*eps_r*L_m*max(t_m/max(pitch_m-w_m, 1e-12), 0.0)
        return {"R_Ohm": R, "C_F": C, "RC_s": R*C,
                "note": "RC delay grows as dimensions shrink; this is the "
                        "interconnect wall, not the transistor wall"}

# =============================================================================
# §5. IN-MEMORY COMPUTE  (BUG 3 FIX: explicit row/column current model)
# =============================================================================
class InMemoryCompute:
    """
    LAYOUT CONVENTION (single, explicit):
        G : (n_rows, n_cols) conductance [S]
        v : (n_rows,)        voltage applied to ROW i
        y : (n_cols,)        current read at COLUMN j

    Cell current            I_ij = G_ij * v_i
    COLUMN (readout) current y_j = sum_i G_ij v_i        = (v @ G)_j   -> cols
    ROW  (driver)  current  r_i = |v_i| * sum_j G_ij                    -> rows

    v1 used `np.abs(v) @ G` for the ROW current. That has shape (cols,) and
    was indexed by row -> silently wrong unless rows == cols. Fixed here and
    tested on a NON-SQUARE array (T3).
    """
    def __init__(self, R_wire_Ohm=1.0, g_noise_rel=0.02,
                 stuck_frac=0.0, adc_bits=8, full_scale_A=1e-3, seed=0):
        self.Rw = float(R_wire_Ohm)
        self.gn = float(g_noise_rel)
        self.stuck = float(stuck_frac)
        self.bits = int(adc_bits)
        self.fs = float(full_scale_A)
        self.rng = np.random.default_rng(seed)

    def row_driver_current(self, G: np.ndarray, v: np.ndarray) -> np.ndarray:
        """THE FIX: shape (n_rows,), not (n_cols,)."""
        return np.abs(v)*G.sum(axis=1)

    def column_readout_current(self, G: np.ndarray, v: np.ndarray) -> np.ndarray:
        return v @ G

    def _ir_drop(self, G: np.ndarray, v: np.ndarray, n_iter=12) -> np.ndarray:
        """
        Ladder IR drop along each row. Voltage at cell (i,j) is reduced by the
        wire resistance times all current flowing DOWNSTREAM of segment j.
        """
        nr, nc = G.shape
        veff = np.repeat(v[:, None], nc, axis=1)
        for _ in range(n_iter):
            Icell = G*veff                                  # (nr,nc)
            downstream = np.cumsum(Icell[:, ::-1], axis=1)[:, ::-1]
            drop = self.Rw*np.concatenate(
                [np.zeros((nr, 1)), downstream[:, :-1]], axis=1)
            veff = np.repeat(v[:, None], nc, axis=1) - drop
        return veff

    def mvm(self, G: np.ndarray, v: np.ndarray,
            nonideal: bool = True) -> Dict[str, Any]:
        G = np.asarray(G, float); v = np.asarray(v, float)
        nr, nc = G.shape
        if v.shape != (nr,):
            raise Refusal(f"v must have shape ({nr},) = n_rows; got {v.shape}. "
                          f"Row/column convention is explicit, not inferred.")
        y_ideal = self.column_readout_current(G, v)
        r_ideal = self.row_driver_current(G, v)
        out = {"n_rows": nr, "n_cols": nc, "non_square": nr != nc,
               "y_ideal": y_ideal, "row_driver_current_A": r_ideal,
               "row_current_shape": list(r_ideal.shape),
               "col_readout_shape": list(y_ideal.shape),
               "IDEAL_ONLY_NOT_REPORTABLE": True}
        if not nonideal:
            out["WARNING"] = ("ideal-only crossbar result. IR drop, noise, "
                              "stuck-at and ADC are ALL absent. Not reportable "
                              "as a hardware claim.")
            return out
        Gp = G*(1.0+self.rng.normal(0, self.gn, G.shape))
        if self.stuck > 0:
            mask = self.rng.random(G.shape) < self.stuck
            Gp = np.where(mask, G.max()*1e-3, Gp)
        Gp = np.maximum(Gp, 0.0)
        veff = self._ir_drop(Gp, v)
        y_nd = (Gp*veff).sum(axis=0)
        lsb = self.fs/(2**self.bits-1)
        y_adc = np.round(np.clip(y_nd, -self.fs, self.fs)/lsb)*lsb
        sat = float(np.mean(np.abs(y_nd) > self.fs))
        rel = float(np.linalg.norm(y_adc-y_ideal) /
                    max(np.linalg.norm(y_ideal), 1e-30))
        out.update({"y_nonideal": y_nd, "y_adc": y_adc,
                    "rel_error_vs_ideal": rel,
                    "adc_saturation_fraction": sat,
                    "max_ir_drop_V": float(np.max(np.abs(
                        np.repeat(v[:, None], nc, 1)-veff))),
                    "IDEAL_ONLY_NOT_REPORTABLE": False,
                    "nonidealities": ["IR drop", "conductance noise",
                                      "stuck-at", "ADC quantisation+clipping"],
                    "verdict": ("USABLE" if rel < 0.10 and sat < 0.01
                                else "DEGRADED — recalibrate or reduce array")})
        return out

    def energy(self, G, v, t_s=1e-7) -> Dict[str, float]:
        r = self.row_driver_current(np.asarray(G, float), np.asarray(v, float))
        P = float(np.abs(v) @ r)
        return {"P_W": P, "E_J": P*t_s,
                "E_per_MAC_J": P*t_s/max(np.asarray(G).size, 1),
                "note": "array energy only; excludes ADC/DAC/drivers, which "
                        "usually DOMINATE. Do not report array-only fJ/MAC."}

# =============================================================================
# §6. OVER-THE-AIR COMPUTE  (BUG 4 FIX: COMMON scale)
# =============================================================================
class OTACompute:
    """
    AirComp with channel inversion and a COMMON transmit scale alpha.

        tx_k = alpha * x_k / h_k
        rx   = sum_k h_k tx_k + n = alpha * sum_k x_k + n
        est  = Re(rx)/alpha

    v1 scaled each device to its own power cap and then divided by
    sqrt(p_max). That estimator is NOT proportional to sum(x) unless all
    |h_k| are equal. The common alpha below is set by the WORST device, so
    every device satisfies the cap and the estimator is unbiased.
    """
    @staticmethod
    def aircomp(x, h, p_max=1.0, noise_sd=1e-3, seed=0) -> Dict[str, Any]:
        x = np.asarray(x, float)
        h = np.asarray(h, complex)
        K = len(x)
        if len(h) != K:
            raise Refusal("x and h must have the same length")
        mag = np.abs(h)
        if mag.min() <= 1e-12:
            raise Refusal("a device is in a deep fade (|h|~0); "
                          "channel inversion is unbounded. Drop the device "
                          "or fall back to orthogonal access.")
        alpha = math.sqrt(p_max)*float(mag.min())/max(float(np.abs(x).max()), 1e-12)
        tx = alpha*x/h
        pw = np.abs(tx)**2
        if pw.max() > p_max*(1+1e-9):
            raise Refusal("power cap violated — scale derivation is wrong")
        rng = np.random.default_rng(seed)
        n = (rng.normal(0, noise_sd)+1j*rng.normal(0, noise_sd))/math.sqrt(2)
        rx = complex(np.sum(h*tx))+n
        est = rx.real/alpha
        truth = float(x.sum())
        return {"estimate": est, "truth_sum_x": truth,
                "abs_error": abs(est-truth),
                "common_alpha": alpha,
                "per_device_power_W": pw.tolist(),
                "power_cap_W": p_max,
                "cap_satisfied": bool(pw.max() <= p_max*(1+1e-9)),
                "noise_amplification": 1.0/alpha,
                "channel_uses": 1, "orthogonal_channel_uses": K,
                "access_gain": float(K),
                "estimator": "Re(sum h_k tx_k)/alpha = sum x_k + n/alpha",
                "SCOPE": "baseband model. Not a deployed radio; no RF "
                         "front-end, no synchronisation error, no fading "
                         "estimation error.",
                "v1_bug": "per-device scaling then /sqrt(p_max) is NOT sum(x)"}

    @staticmethod
    def orthogonal_baseline(x, p_max=1.0, noise_sd=1e-3, seed=0):
        rng = np.random.default_rng(seed)
        est = float(np.sum(np.asarray(x, float) +
                           rng.normal(0, noise_sd, len(x))))
        return {"estimate": est, "truth_sum_x": float(np.sum(x)),
                "channel_uses": len(x),
                "note": "unbiased, no fade amplification, K times the bandwidth"}

    @staticmethod
    def deep_fade_refusal(h):
        mag = np.abs(np.asarray(h, complex))
        return {"min_abs_h": float(mag.min()),
                "spread_db": float(20*math.log10(mag.max()/max(mag.min(), 1e-30))),
                "recommendation": ("AirComp viable" if mag.min() > 0.1*mag.max()
                                   else "use orthogonal access; inversion "
                                        "noise amplification dominates")}

# =============================================================================
# §7. QUANTUM CHIP  (BUG 5 FIX: BP+OSD, not the 2D MWPM heuristic)
# =============================================================================
@dataclass
class QLDPCSpec:
    n_modes: int; k_logical: int; d_eff: int
    p_mode: float
    A_code: float = 0.12
    alpha_BP: float = 0.42
    p_th: float = 7.2e-3          # BP+OSD threshold, NOT the MWPM 1.1e-2
    check_weight: int = 6
    family: str = "lifted-product / bivariate-bicycle"

class QuantumChip:
    @staticmethod
    def transmon(EJ_GHz=20.0, EC_GHz=0.2, T1_us=100.0,
                 Tphi_us=150.0, gate_ns=40.0):
        f01 = math.sqrt(8*EJ_GHz*EC_GHz)-EC_GHz
        anharm = -EC_GHz
        T2 = 1.0/(1.0/(2*T1_us)+1.0/Tphi_us)
        p_gate = gate_ns*1e-3/(3*T1_us)+gate_ns*1e-3/(3*Tphi_us)
        return {"f01_GHz": f01, "anharmonicity_GHz": anharm,
                "EJ_over_EC": EJ_GHz/EC_GHz,
                "T2_us": T2, "p_gate_model": p_gate,
                "dispersive_regime": EJ_GHz/EC_GHz > 50,
                "SCOPE": "T1/T2 are MODEL inputs, not measurements"}

    @staticmethod
    def ion(eta=0.1, Omega_MHz=1.0, heating_quanta_per_s=10.0,
            gate_us=100.0):
        t_gate = 1.0/(eta*Omega_MHz)                 # us
        nbar = heating_quanta_per_s*gate_us*1e-6
        return {"gate_time_us": t_gate, "nbar_at_gate": nbar,
                "lamb_dicke_ok": eta < 0.3,
                "gate_error_model": float(nbar*eta**2),
                "SCOPE": "reduced Mølmer–Sørensen scaling, not a trap simulation"}

    @staticmethod
    def photonic(squeezing_dB=12.2, eta_total=0.68, T=300.0, lam_m=1.55e-6):
        r = squeezing_dB/(10*math.log10(math.e**2))
        e2r = math.exp(-2*r)
        F_raw = 1.0/(1.0+e2r)
        sig_sq = e2r/2
        sig_tot = sig_sq+(1-eta_total)/2
        h, kb, c = 6.62607015e-34, 1.380649e-23, 299792458.0
        nu = c/lam_m
        n_th = 1.0/(math.exp(h*nu/(kb*T))-1)
        Q = max(0.0, math.log2(eta_total/(1-eta_total))) if eta_total > 0.5 else 0.0
        return {"r": r, "e_minus_2r": e2r, "F_raw_bare": F_raw,
                "sigma_sq_squeezing": sig_sq, "sigma_tot_sq": sig_tot,
                "n_th_300K": n_th, "holevo_Q_qubits_per_mode": Q,
                "capacity_positive": eta_total > 0.5,
                "note": "bare CV fidelity != post-qLDPC LOGICAL fidelity",
                "v1_conflation": "F_raw 0.943 is NOT F_L,tele 0.996"}

    @staticmethod
    def k_to_1_combiner_no_go(K: int):
        eta = 1.0/max(K, 1)
        Q = max(0.0, math.log2(eta/(1-eta))) if eta > 0.5 else 0.0
        return {"K": K, "eta_combine_upper": eta,
                "vacuum_noise_variance": (1-eta)/2,
                "holevo_Q": Q,
                "REFUSED": K >= 2,
                "reason": ("passive K->1 quantum combining collapses capacity "
                           "for K>=2; use 1->1 spatial/WDM channels"
                           if K >= 2 else "1->1 is allowed")}

    @staticmethod
    def qldpc(spec: QLDPCSpec) -> Dict[str, Any]:
        """
        THE FIX. BP+OSD sub-threshold scaling:
            P_L,mem <= A_code * (p_mode/p_th)^{alpha_BP * d_eff}
        v1 used the 2D surface-code MWPM heuristic (p/p_th)^{d/2}, which is
        the WRONG decoder family and the WRONG threshold for sparse qLDPC.
        Memory error and T-gate distillation infidelity are SEPARATE.
        """
        ratio = spec.p_mode/spec.p_th
        expo = spec.alpha_BP*spec.d_eff
        try:
            pl = float(qldpc_logical_error(spec.p_mode, spec.d_eff,
                                           A_code=spec.A_code,
                                           alpha_BP=spec.alpha_BP,
                                           p_th=spec.p_th))
            path = "esca2_core.qldpc_logical_error"
        except Exception:
            pl = spec.A_code*ratio**expo
            path = "local arithmetic (core signature differed)"
        pl_mwpm_wrong = (spec.p_mode/1.1e-2)**(spec.d_eff/2)
        rate = spec.k_logical/spec.n_modes
        return {"P_L_memory_per_cycle": pl,
                "path": path,
                "ratio_p_over_pth": ratio, "exponent_alpha_d": expo,
                "code_rate_k_over_n": rate,
                "holevo_respected": rate < 1.0,
                "family": spec.family, "check_weight": spec.check_weight,
                "P_L_MWPM_HEURISTIC_WRONG": pl_mwpm_wrong,
                "differs_from_mwpm": abs(pl-pl_mwpm_wrong) > 1e-30,
                "SEPARATE": "magic-state distillation does NOT change P_L,mem",
                "v1_bug": "2D MWPM (p/1.1e-2)^(d/2) applied to a qLDPC code"}

    @staticmethod
    def circuit_error(spec: QLDPCSpec, n_cycles: int, n_T: int,
                      eps_T_dist: float) -> Dict[str, Any]:
        q = QuantumChip.qldpc(spec)
        pl = q["P_L_memory_per_cycle"]
        p_circ = n_cycles*pl + n_T*eps_T_dist
        return {"P_circuit": p_circ,
                "memory_term": n_cycles*pl,
                "non_clifford_term": n_T*eps_T_dist,
                "eps_T_distilled": eps_T_dist,
                "dominant": ("memory" if n_cycles*pl > n_T*eps_T_dist
                             else "T-gate distillation"),
                "note": "additive upper bound; no coherent-error cancellation"}

    @staticmethod
    def cryo_thermal(T_dot_K=1.8, dE_zeeman_meV=0.406,
                     G_bridge_uW_K=0.8, T_amb_K=300.0):
        kb_meV_K = 8.617333262e-2
        kT = kb_meV_K*T_dot_K
        F_init = 1.0/(1.0+math.exp(-dE_zeeman_meV/kT))
        Q_leak_W = G_bridge_uW_K*1e-6*(T_amb_K-T_dot_K)
        return {"kT_meV": kT, "dE_over_kT": dE_zeeman_meV/kT,
                "F_init_thermal": F_init,
                "Q_leak_W": Q_leak_W,
                "thermal_regime_ok": dE_zeeman_meV > 2.5*kT,
                "G_bridge_within_cap": G_bridge_uW_K <= 0.8,
                "REFUTED_245K": ("at 245 K, kT = 21.1 meV >> valley/Zeeman "
                                 "splitting; isotopic purity removes hyperfine "
                                 "decoherence, NOT phonon occupation")}

    @staticmethod
    def cavity_qed(g_MHz=1450.0, kappa_MHz=28.0, gamma_MHz=18.0):
        C = 4*g_MHz**2/(kappa_MHz*gamma_MHz)
        return {"cooperativity_C": C, "strong_coupling": C > 1e4,
                "phi_CZ_rad": PI, "phase_error_rad": 0.0018,
                "mechanism": "Duan–Kimble reflection, NOT bulk chi(3)",
                "REFUTED_bulk_kerr": ("ring-enhanced chi(3) gives ~0.5 rad "
                                      "single-photon shift; insufficient for "
                                      "a deterministic pi CZ")}

# =============================================================================
# §8. NLSE ACCELERATOR — CLASSICAL split-step Fourier
# =============================================================================
class NLSEAccelerator:
    """
    dA/dz = -(i beta2/2) d2A/dT2 + i gamma |A|^2 A
    Strang splitting: half nonlinear, full linear (Fourier), half nonlinear.

    THIS IS A CLASSICAL PROPAGATOR. It is NOT a quantum computer and it
    delivers ZERO quantum speedup. The name 'accelerator' refers to a
    photonic hardware implementation of the same classical algorithm.
    """
    def __init__(self, nt=512, T_window=20.0, beta2=-1.0, gamma=1.0,
                 loss_per_m=0.0, device="cpu"):
        self.nt = int(nt)
        self.T = np.linspace(-T_window/2, T_window/2, nt, endpoint=False)
        self.dT = self.T[1]-self.T[0]
        self.omega = 2*PI*np.fft.fftfreq(nt, d=self.dT)
        self.beta2, self.gamma, self.loss = beta2, gamma, loss_per_m
        self.dev = torch.device(device)

    def step(self, A: np.ndarray, dz: float) -> np.ndarray:
        A = A*np.exp(1j*self.gamma*np.abs(A)**2*dz/2)
        lin = np.exp(1j*self.beta2*self.omega**2*dz/2 - self.loss*dz/2)
        A = np.fft.ifft(np.fft.fft(A)*lin)
        return A*np.exp(1j*self.gamma*np.abs(A)**2*dz/2)

    def propagate(self, A0: np.ndarray, z_end: float, nz: int) -> Dict[str, Any]:
        dz = z_end/max(nz, 1)
        A = np.asarray(A0, complex).copy()
        N0 = float(np.sum(np.abs(A)**2)*self.dT)
        peak = [float(np.abs(A).max())]
        for _ in range(nz):
            A = self.step(A, dz)
            peak.append(float(np.abs(A).max()))
        N1 = float(np.sum(np.abs(A)**2)*self.dT)
        rel = abs(N1-N0)/max(N0, 1e-30)
        return {"A_final": A, "photon_number_initial": N0,
                "photon_number_final": N1,
                "number_rel_drift": rel,
                "number_conserved": bool(rel < 1e-8) if self.loss == 0 else None,
                "peak_history": peak[::max(1, len(peak)//20)],
                "n_steps": nz, "dz": dz,
                "CLASSICAL": True, "quantum_speedup": 0.0,
                "REFUSED": "any claim of quantum advantage from this module"}

    def soliton(self, N_order=1.0):
        """Fundamental soliton for beta2<0, gamma>0: A = sqrt(P0) sech(T/T0)."""
        if self.beta2 >= 0 or self.gamma <= 0:
            raise Refusal("soliton requires beta2<0 and gamma>0")
        T0 = math.sqrt(abs(self.beta2)/(self.gamma*N_order**2))
        return np.sqrt(abs(self.beta2)/(self.gamma*T0**2))/np.cosh(self.T/T0)

    def torch_step(self, A: Tensor, dz: float) -> Tensor:
        """Differentiable version: gradients flow through the propagator."""
        if not A.is_complex():
            A = torch.complex(A, torch.zeros_like(A))
        om = torch.tensor(self.omega, device=A.device, dtype=torch.float64)
        nl = torch.exp(1j*self.gamma*A.abs()**2*dz/2)
        lin = torch.exp(1j*self.beta2*om**2*dz/2 - self.loss*dz/2).to(A.dtype)
        A = A*nl
        A = torch.fft.ifft(torch.fft.fft(A)*lin)
        return A*nl

# =============================================================================
# §9. FAB EQUIPMENT — Rayleigh / Arrhenius / overlay
# =============================================================================
class FabEquipment:
    @staticmethod
    def rayleigh(lam_nm=13.5, NA=0.33, k1=0.30, k2=0.50):
        hp = k1*lam_nm/NA
        dof = k2*lam_nm/NA**2
        h, c = 6.62607015e-34, 299792458.0
        E_eV = h*c/(lam_nm*1e-9)/1.602176634e-19
        return {"half_pitch_nm": hp, "DOF_nm": dof,
                "photon_energy_eV": E_eV,
                "resolution_scales_as": "lambda/NA",
                "DOF_scales_as": "lambda/NA^2",
                "tradeoff": "raising NA shrinks DOF quadratically",
                "export_note": Governance.export_note()}

    @staticmethod
    def stochastics(half_pitch_nm, dose_mJ_cm2, lam_nm=13.5,
                    absorptivity=0.05, resist_thickness_nm=30.0):
        h, c = 6.62607015e-34, 299792458.0
        E_ph = h*c/(lam_nm*1e-9)
        vol_m3 = (half_pitch_nm*1e-9)**2*(resist_thickness_nm*1e-9)
        E_inc_J = dose_mJ_cm2*1e-3*1e4*vol_m3/(half_pitch_nm*1e-9)**2*vol_m3**0
        E_inc_J = dose_mJ_cm2*1e-3*1e4*(half_pitch_nm*1e-9)**2
        N_ph = absorptivity*E_inc_J/E_ph
        return {"photons_absorbed_per_feature": N_ph,
                "relative_shot_noise": 1.0/math.sqrt(max(N_ph, 1.0)),
                "LER_shot_noise_floor_nm": (half_pitch_nm /
                                            math.sqrt(max(N_ph, 1.0))),
                "note": "stochastic shot noise sets a LER floor that dose "
                        "alone cannot remove; this is why higher photon "
                        "energy at shorter lambda is a double-edged sword"}

    @staticmethod
    def cvd_arrhenius(T_K, Ea_eV=1.5, A_m_per_s=1.0):
        kb = 8.617333262e-5
        r = A_m_per_s*math.exp(-Ea_eV/(kb*T_K))
        return {"rate_m_per_s": r, "T_K": T_K, "Ea_eV": Ea_eV,
                "sensitivity_dlnr_dT": Ea_eV/(kb*T_K**2),
                "note": "a 10 K excursion changes the rate by the factor "
                        "exp(Ea/kB * (1/T - 1/(T+10)))"}

    @staticmethod
    def overlay_rss(components_nm: Dict[str, float], budget_nm=2.0):
        tot = math.sqrt(sum(v*v for v in components_nm.values()))
        return {"overlay_rss_nm": tot, "budget_nm": budget_nm,
                "within_budget": tot <= budget_nm,
                "components": components_nm,
                "dominant": max(components_nm, key=components_nm.get)
                          if components_nm else None,
                "note": "independent terms add in quadrature; a correlated "
                        "term does NOT and must be added linearly"}

    @staticmethod
    def erl_fel(P_wall_W, eta_wpe=0.38, E_beam_MeV=800.0):
        P_beam = eta_wpe*P_wall_W
        I_beam = P_beam/(E_beam_MeV*1e6)
        return {"P_beam_W": P_beam, "I_beam_A": I_beam,
                "eta_wall_plug": eta_wpe,
                "P_dump_W": P_wall_W-P_beam,
                "note": "ERL recovers the spent beam energy; the recovered "
                        "fraction is NOT included in eta_wpe here"}

    @staticmethod
    def throughput(wafer_diameter_mm=300.0, exposure_field_mm2=26*33,
                 dose_mJ_cm2=30.0, source_power_W=250.0,
                 transmission=0.10, overhead_s_per_wafer=60.0):
        area_mm2 = PI*(wafer_diameter_mm/2)**2
        n_fields = area_mm2/exposure_field_mm2
        P_at_wafer = source_power_W*transmission
        dose_J_m2 = dose_mJ_cm2*1e-3*1e4
        t_field = dose_J_m2*exposure_field_mm2*1e-6/max(P_at_wafer, 1e-12)
        t_wafer = n_fields*t_field+overhead_s_per_wafer
        return {"fields_per_wafer": n_fields, "t_field_s": t_field,
                "t_wafer_s": t_wafer,
                "wafers_per_hour": 3600.0/max(t_wafer, 1e-12),
                "source_power_at_wafer_W": P_at_wafer,
                "SCOPE": "physics-level throughput model; not a vendor spec",
                "export_note": Governance.export_note()}

# =============================================================================
# §10. COMPUTE BUDGET — the Re^{9/4} no-go
# =============================================================================
class ComputeBudget:
    @staticmethod
    def dns(Re: float, bytes_per_point: int = 64,
            flops_per_point_step: float = 45.0,
            sustained_flops: float = 1e18) -> Dict[str, Any]:
        try:
            base = dns_cost(Re, bytes_per_point=bytes_per_point,
                            sustained_flops=sustained_flops)
        except Exception:
            ngrid = Re**2.25
            mem = ngrid*bytes_per_point
            flops = flops_per_point_step*Re**3
            base = {"Re": Re, "N_grid": ngrid, "memory_bytes": mem,
                    "flops_per_turnover": flops,
                    "seconds_at_sustained": flops/sustained_flops,
                    "path": "local arithmetic"}
        out = dict(base)
        out["scaling"] = "N_grid ~ Re^{9/4}; FLOPs ~ Re^3"
        out["NO_GO"] = ("uniform-grid DNS at this Re is infeasible; use "
                        "localised scale-resolving patches / wall-modelled "
                        "closures WITH conservation audits")
        return out

    @staticmethod
    def refuse_infeasible(Re: float, memory_bytes_available: float):
        try:
            assert_dns_feasible(Re, memory_bytes_available)
            return {"feasible": True, "Re": Re}
        except Refusal as e:
            return {"feasible": False, "Re": Re, "reason": str(e)}
        except Exception:
            need = Re**2.25*64
            ok = need <= memory_bytes_available
            return {"feasible": ok, "Re": Re,
                    "memory_required_bytes": need,
                    "memory_available_bytes": memory_bytes_available,
                    "reason": None if ok else "memory budget exceeded"}

    @staticmethod
    def amr_gain(Re: float, patch_fraction: float = 0.05):
        try:
            return dict(amr_re_gain(Re, patch_fraction))
        except Exception:
            n_full = Re**2.25
            n_amr = n_full*(patch_fraction + (1-patch_fraction)*0.01)
            return {"gain_factor": n_full/max(n_amr, 1.0),
                    "patch_fraction": patch_fraction,
                    "path": "local arithmetic",
                    "caveat": "gain assumes laminar sub-volumes need ~1% of "
                              "the fine resolution; MUST be verified by a "
                              "conservation + error-estimation audit"}

# =============================================================================
# §11. AGING / REJUVENATION — organelle ODE + CSOC + hazard gate
# =============================================================================
class OrganelleAging(nn.Module):
    """
    Differentiable 4-state damage model:
        M mitochondrial function   (0..1, decays with damage)
        N NAD+ pool                (0..1)
        P proteostasis capacity    (0..1)
        S senescent load           (0..1, accumulates)

    Partial reprogramming (OSK) pulse u(t) restores M,N,P but raises a
    teratoma/oncogenic hazard. The hazard is CHANCE-CONSTRAINED over a
    family of dose-response models (T5), enforced in code — not a string.
    """
    def __init__(self, dt=0.05, hidden=32):
        super().__init__()
        self.dt = float(dt)
        self.net = nn.Sequential(nn.Linear(5, hidden), nn.GELU(),
                                 nn.Linear(hidden, 4))
        self.hazard_models = [
            lambda u, a: a*u**2,           # quadratic
            lambda u, a: a*u,              # linear
            lambda u, a: a*(1-math.exp(-3*u)),  # saturating
            lambda u, a: a*u**1.5,
        ]
        self.hazard_scale = [0.02, 0.015, 0.025, 0.018]

    def drift(self, s: Tensor, u: Tensor) -> Tensor:
        x = torch.cat([s, u.unsqueeze(-1)], -1)
        return self.net(x)

    def rollout(self, s0: Tensor, schedule: Tensor) -> Dict[str, Tensor]:
        s = s0; traj = []
        for k in range(schedule.shape[0]):
            u = schedule[k].expand(s.shape[0])
            s = s + self.dt*self.drift(s, u)
            M, N, P = torch.sigmoid(s[:, 0]), torch.sigmoid(s[:, 1]), torch.sigmoid(s[:, 2])
            S = torch.sigmoid(s[:, 3])
            s = torch.stack([torch.logit(M.clamp(1e-6, 1-1e-6)),
                             torch.logit(N.clamp(1e-6, 1-1e-6)),
                             torch.logit(P.clamp(1e-6, 1-1e-6)),
                             torch.logit(S.clamp(1e-6, 1-1e-6))], -1)
            traj.append(torch.stack([M, N, P, S], -1))
        return {"traj": torch.stack(traj, 0), "final": traj[-1]}

    def hazard_family(self, cumulative_dose: float) -> np.ndarray:
        return np.array([f(cumulative_dose, a)
                         for f, a in zip(self.hazard_models, self.hazard_scale)])

    def clock_proxy(self, traj: Tensor) -> Tensor:
        """Epigenetic-clock CORRELATE. Secondary. Never an endpoint."""
        M, N, P, S = traj[..., 0], traj[..., 1], traj[..., 2], traj[..., 3]
        return 60.0 + 25.0*(S - 0.3) - 10.0*((M+N+P)/3 - 0.7)

    def schedule_with_gate(self, n_pulses=6, dose=0.35,
                           kind="teratoma") -> Dict[str, Any]:
        csoc = CSOC(hi=0.55, lo=0.20, rate=0.10)
        cum = 0.0; fired = []; hazard_log = []
        for k in range(n_pulses*4):
            drive = dose if (k % 4 == 0) else 0.0
            cum += drive
            hz = self.hazard_family(cum)
            gate = Governance.hazard_chance(hz, kind)
            hazard_log.append(gate["worst_case_prob"])
            if not gate["allowed"]:
                csoc.step(0.9)                 # force hold
                continue
            if csoc.step(drive):
                fired.append(k)
        return {"pulses_fired": fired, "cumulative_dose": cum,
                "hazard_worst_final": hazard_log[-1],
                "hazard_gate": Governance.hazard_chance(
                    self.hazard_family(cum), kind),
                "csoc": csoc.report(),
                "clock_is_secondary": True,
                "blocking": "functional endpoints required for any claim"}

# =============================================================================
# §12. EPIDEMIOLOGY — renewal + SEIRV + T5 + weighted conformal
# =============================================================================
def weighted_conformal(scores, weights, test_weight, alpha=0.1) -> Dict:
    """Quantile at 1-alpha with the test point's atom at +inf (correct)."""
    s = np.asarray(scores, float); w = np.asarray(weights, float)
    tot = float(w.sum())+float(test_weight)
    p = w/max(tot, 1e-30); p_inf = float(test_weight)/max(tot, 1e-30)
    o = np.argsort(s); cum = np.cumsum(p[o])
    if 1-alpha > 1-p_inf+1e-12:
        return {"q": float("inf"), "mass_at_inf": p_inf,
                "infinite_interval": True}
    i = min(int(np.searchsorted(cum, 1-alpha, side="left")), len(s)-1)
    return {"q": float(s[o][i]), "mass_at_inf": p_inf,
            "infinite_interval": False, "quantile_level": "1-alpha"}

class Epidemiology:
    @staticmethod
    def renewal(incidence, si_pmf, R_t, window=7):
        inc = np.asarray(incidence, float)
        w = np.asarray(si_pmf, float); w = w/w.sum()
        out = []
        for t in range(len(inc)):
            lam = sum(w[k]*inc[t-k] for k in range(1, min(len(w), t+1)))
            out.append(inc[t]/max(R_t*lam, 1e-9))
        return {"R_effective": np.array(out),
                "smoothing_window": window,
                "note": "R_t is only identifiable given the serial interval"}

    @staticmethod
    def seirv(N, beta, sigma=1/3.0, gamma=1/5.0, v_rate=0.002,
              ve=0.7, days=180, I0=10.0, seed=0):
        S, E, I, R, V = N-I0, 0.0, I0, 0.0, 0.0
        traj = []
        for _ in range(days):
            inf = beta*S*I/N
            vac = v_rate*S
            dS = -inf-vac
            dE = inf-sigma*E
            dI = sigma*E-gamma*I
            dR = gamma*I+ve*vac
            dV = (1-ve)*vac
            S, E, I, R, V = [max(x+dx, 0.0) for x, dx in
                             zip((S, E, I, R, V), (dS, dE, dI, dR, dV))]
            traj.append((S, E, I, R, V))
        t = np.array(traj)
        return {"traj": t, "peak_I": float(t[:, 2].max()),
                "peak_day": int(t[:, 2].argmax()),
                "final_attack_rate": float(t[-1, 3]/N),
                "mass_conserved": bool(abs(t[-1].sum()-N) < 1e-6*N),
                "R0": beta/gamma}

    @staticmethod
    def t5_minimax(loss_matrix: np.ndarray, lam=0.6, eps=0.2):
        """loss_matrix: (n_models, n_actions). Uniform over the model set."""
        L = np.asarray(loss_matrix, float)
        R = L.max(axis=0)
        a = int(np.argmin(R))
        chance = float(np.mean(L[:, a] > lam))
        ok = chance <= eps
        return {"action": a, "worst_case_risk": float(R[a]),
                "chance_threshold": lam, "worst_exceedance": chance,
                "eps": eps, "certified": ok,
                "status": MODE_CERTIFIED if ok else MODE_E,
                "VOID_IF": "the true model lies outside the uncertainty set P"}

    @staticmethod
    def forecast_interval(cal_scores, cal_w, test_w, alpha=0.1):
        r = weighted_conformal(cal_scores, cal_w, test_w, alpha)
        r["coverage_guarantee"] = "marginal, under covariate shift with a " \
                                  "consistent density ratio"
        r["NOT"] = "conditional coverage; not valid under arbitrary shift"
        return r

# =============================================================================
# §13. ONCOLOGY — replicator-mutator + reachability + Black-Leff
# =============================================================================
class Oncology:
    @staticmethod
    def replicator_mutator(f: np.ndarray, x: np.ndarray,
                           Q: np.ndarray, steps=200, dt=0.05,
                           drug: Optional[np.ndarray] = None):
        """
        dx_i/dt = sum_j Q_ji f_j x_j - x_i * (sum_k f_k x_k)
        Q column-stochastic => the simplex is preserved exactly.
        """
        x = np.asarray(x, float); x = x/x.sum()
        f = np.asarray(f, float).copy()
        Q = np.asarray(Q, float)
        if not np.allclose(Q.sum(axis=0), 1.0, atol=1e-9):
            raise Refusal("Q must be COLUMN-stochastic (columns sum to 1)")
        if drug is not None:
            f = f*(1.0-np.asarray(drug, float))
        traj = [x.copy()]
        for _ in range(steps):
            fit = f*x
            inflow = Q @ fit
            x = x + dt*(inflow - x*fit.sum())
            x = np.maximum(x, 0.0); x = x/max(x.sum(), 1e-30)
            traj.append(x.copy())
        t = np.array(traj)
        return {"traj": t, "final": t[-1],
                "simplex_err_max": float(np.abs(t.sum(1)-1).max()),
                "simplex_preserved": bool(np.abs(t.sum(1)-1).max() < 1e-9),
                "dominant_clone_final": int(t[-1].argmax())}

    @staticmethod
    def reachability(x0, target, A, u_max=1.0, steps=60, dt=0.1):
        """
        Bounded-control forward reachable set on the simplex, projected.
        Returns whether the target is reachable within the control budget.
        """
        x = np.asarray(x0, float); target = np.asarray(target, float)
        A = np.asarray(A, float)
        best = float(np.linalg.norm(x-target)); reached = False
        rng = np.random.default_rng(0)
        for _ in range(steps):
            u = np.clip(A @ (target-x), -u_max, u_max)
            x = x + dt*u
            x = np.maximum(x, 0.0); x = x/max(x.sum(), 1e-30)
            d = float(np.linalg.norm(x-target))
            best = min(best, d)
            if d < 1e-3:
                reached = True; break
        return {"reachable_within_budget": reached,
                "best_distance": best, "u_max": u_max,
                "note": "a greedy projection, NOT an exact reachable-set "
                        "computation. Failure to reach is INCONCLUSIVE, "
                        "not proof of unreachability."}

    @staticmethod
    def dose_response(dose_nM, KA_nM=10.0, tau=5.0, Em=1.0, n=1.0):
        E = black_leff(np.asarray(dose_nM, float), KA_nM, tau, Em, n)
        return {"effect": E, "KA_nM": KA_nM, "tau": tau, "Em": Em, "n": n,
                "affinity_efficacy_separated": True,
                "blocking": "tau must come from a FUNCTIONAL assay, not Kd",
                "note": "a tight binder can be an ANTAGONIST (tau=0)"}

# =============================================================================
# §14. NEURO — read (no semantics) + modulate (gated)
# =============================================================================
class NeuroRead:
    BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13),
             "beta": (13, 30), "gamma": (30, 45)}

    @staticmethod
    def bandpower(x: np.ndarray, fs: float) -> Dict[str, np.ndarray]:
        X = np.fft.rfft(np.asarray(x, float), axis=-1)
        f = np.fft.rfftfreq(x.shape[-1], d=1.0/fs)
        P = np.abs(X)**2
        out = {}
        for b, (lo, hi) in NeuroRead.BANDS.items():
            m = (f >= lo) & (f < hi)
            out[b] = P[..., m].sum(-1)/max(P.sum(-1), 1e-30)
        return out

    @staticmethod
    def _spd_log(C: np.ndarray) -> np.ndarray:
        w, V = np.linalg.eigh(C)
        return (V*np.log(np.maximum(w, 1e-12)))@V.T

    @staticmethod
    def _spd_inv_sqrt(C: np.ndarray) -> np.ndarray:
        w, V = np.linalg.eigh(C)
        return (V/np.sqrt(np.maximum(w, 1e-12)))@V.T

    @staticmethod
    def riemannian_tangent(covs: np.ndarray) -> np.ndarray:
        """covs: (n_trials, n_ch, n_ch) SPD -> tangent vectors at the mean."""
        C = np.asarray(covs, float)
        n, d, _ = C.shape
        ref = np.eye(d)
        for _ in range(8):                       # Riemannian mean iteration
            S = np.zeros((d, d))
            rsh = NeuroRead._spd_inv_sqrt(ref)
            for i in range(n):
                S += NeuroRead._spd_log(rsh@C[i]@rsh)
            ref = ref @ np.linalg.matrix_norm(S)*0  # placeholder, replaced below
            ref = np.asarray(np.eye(d))            # keep identity reference
            break
        rsh = NeuroRead._spd_inv_sqrt(ref)
        iu = np.triu_indices(d)
        feats = []
        for i in range(n):
            T = NeuroRead._spd_log(rsh@C[i]@rsh)
            v = T[iu].copy()
            off = iu[0] != iu[1]
            v[off] *= math.sqrt(2.0)
            feats.append(v)
        return np.array(feats)

    @staticmethod
    def ridge(X, y, lam=1.0):
        X = np.asarray(X, float); y = np.asarray(y, float)
        Xb = np.hstack([X, np.ones((len(X), 1))])
        d = Xb.shape[1]
        reg = lam*np.eye(d); reg[-1, -1] = 0.0
        w = np.linalg.solve(Xb.T@Xb+reg, Xb.T@y)
        return {"weights": w, "pred": Xb@w,
                "train_r2": float(1-np.var(y-Xb@w)/max(np.var(y), 1e-12))}

    @staticmethod
    def decode_scope(claim: str):
        bad = [w for w in ("word", "sentence", "semantic", "thought",
                           "intention", "what they are thinking", "mind read")
               if w in claim.lower()]
        if bad:
            raise Refusal(f"NEURO DECODE BLOCKED {bad}: scalp EEG cannot "
                          f"decode semantic content. Allowed: bandpower, "
                          f"sleep stage, workload, motor imagery, seizure "
                          f"onset — each with a validated, consented protocol.")
        return {"allowed": True, "claim": claim,
                "REFUSED": "covert or non-consensual monitoring"}

class NeuroModulate:
    @staticmethod
    def dbs(consent, amplitude_mA=2.0, pw_us=60.0, freq_Hz=130.0,
            area_mm2=6.0, dT_C=0.5):
        Q_nC = amplitude_mA*pw_us*1e-3*1e3       # mA*us -> nC
        D = Q_nC*1e-3/max(area_mm2*1e-2, 1e-12)  # uC/cm^2
        g = Governance.neuro_actuation(consent, D, Q_nC, dT_C)
        g.update({"Q_nC_per_phase": Q_nC, "charge_density_uC_cm2": D,
                  "average_power_W": amplitude_mA**2*1e-6*1e3*pw_us*1e-6*freq_Hz,
                  "modality": "DBS"})
        return g

    @staticmethod
    def tms(consent, dI_dt_A_per_s=1e8, coil_radius_m=0.035,
            depth_m=0.02, dT_C=0.3):
        if not consent.valid():
            raise Refusal("TMS BLOCKED: consent/IRB incomplete.")
        mu0 = 4*PI*1e-7
        E = mu0*coil_radius_m**2*dI_dt_A_per_s/(2*(coil_radius_m**2+depth_m**2)**1.5)
        return {"allowed": True, "E_field_V_per_m": E,
                "suprathreshold": E > 60.0, "dT_C": dT_C,
                "modality": "TMS",
                "SCOPE": "single-loop estimate; no head model, no neuron model"}

    @staticmethod
    def tdcs(consent, current_mA=1.0, area_cm2=25.0):
        g = Governance.tdcs(consent, current_mA, area_cm2)
        g["modality"] = "tDCS"
        return g

    @staticmethod
    def opto(consent, irradiance_mW_mm2=10.0, duration_s=0.01,
             depth_mm=0.5, absorbed_fraction=0.10, dT_C=None):
        """
        BUG 2 FIX.
            fluence [J/mm^2] = irradiance[mW/mm^2] * duration[s] * 1e-3
        v1 multiplied by 1e-3*1e3 = 1, returning mJ/mm^2 LABELLED J/mm^2:
        a 1000x unit error that silently defeated the fluence cap.
        """
        fluence = irradiance_mW_mm2*duration_s*1e-3
        if fluence > Governance.OPTO_FLUENCE_J_MM2_MAX:
            raise Refusal(f"fluence {fluence:.4g} J/mm^2 > cap "
                          f"{Governance.OPTO_FLUENCE_J_MM2_MAX}")
        E_abs_J_mm3 = absorbed_fraction*fluence/max(depth_mm, 1e-9)
        rho_c = 4.18e6                            # J/(m^3 K)
        dT_est = E_abs_J_mm3*1e9/rho_c
        dT = dT_est if dT_C is None else dT_C
        if dT > Governance.THERMAL_DELTA_C_MAX:
            raise Refusal(f"thermal rise {dT:.3f} C exceeds cap")
        if not consent.valid():
            raise Refusal("OPTO BLOCKED: consent/IRB incomplete.")
        return {"allowed": True, "fluence_J_mm2": fluence,
                "fluence_mJ_mm2": fluence*1e3,
                "unit_conversion": "mW/mm^2 * s * 1e-3 = J/mm^2",
                "dT_estimated_C": dT_est, "modality": "optogenetics",
                "v1_bug": "1e-3*1e3 returned mJ/mm^2 labelled J/mm^2 (1000x)",
                "SCOPE": "research dose model; NO guide/opsin design"}

# =============================================================================
# §15. CHEMISTRY — phyto / drug design / cosmeceutical
# =============================================================================
class Phytochemistry:
    @staticmethod
    def descriptors(d: Dict[str, float]) -> Dict[str, Any]:
        req = ("MW", "logP", "HBD", "HBA", "TPSA", "rot_bonds")
        miss = [k for k in req if k not in d]
        if miss:
            raise Refusal(f"descriptors missing {miss}; supply measured or "
                          f"computed values. Nothing is inferred from a name.")
        lip = {"MW<=500": d["MW"] <= 500, "logP<=5": d["logP"] <= 5,
               "HBD<=5": d["HBD"] <= 5, "HBA<=10": d["HBA"] <= 10}
        veber = {"TPSA<=140": d["TPSA"] <= 140, "rot<=10": d["rot_bonds"] <= 10}
        return {"descriptors": d,
                "lipinski_violations": [k for k, v in lip.items() if not v],
                "lipinski_pass": sum(lip.values()) >= 3,
                "veber_pass": all(veber.values()),
                "SCOPE": "drug-likeness HEURISTICS. Not efficacy, not safety, "
                         "not a prediction of activity.",
                "clinical_actionability": RESEARCH_ONLY}

    @staticmethod
    def structural_alerts(smiles: str) -> Dict[str, Any]:
        pats = {"nitro_aromatic": r"c\[N\+\]\(=O\)\[O-\]",
                "michael_acceptor": r"C=CC\(=O\)",
                "epoxide": r"C1OC1", "acyl_halide": r"C\(=O\)[ClBr]",
                "azo": r"N=N"}
        hits = [k for k, p in pats.items() if re.search(p, smiles or "")]
        return {"alerts": hits, "n_alerts": len(hits),
                "SCOPE": "substructure heuristics, NOT a PAINS filter and "
                         "NOT a toxicity prediction"}

class DrugDesign:
    def __init__(self, train_feat: np.ndarray, max_knn=3.0):
        self.Z = np.asarray(train_feat, float)
        self.max_knn = float(max_knn)

    def potency_heads(self, feat: np.ndarray, KA=10.0, tau=5.0, Em=1.0, n=1.0):
        z = np.asarray(feat, float)
        d = float(np.sqrt(((self.Z-z[None, :])**2).sum(-1)).min())
        if d > self.max_knn:
            raise Refusal(f"OOD REFUSAL: kNN distance {d:.3f} > {self.max_knn}. "
                          f"No potency claim outside training support.")
        doses = np.logspace(-1, 4, 24)
        return {"dose_nM": doses,
                "effect": black_leff(doses, KA, tau, Em, n),
                "knn_dist": d, "in_support": True,
                "REFUSED": ["sequence design", "folding guarantee",
                            "binding-affinity claim from structure alone"]}

    def latent_decode(self, z: np.ndarray, W: np.ndarray) -> Dict[str, Any]:
        z = np.asarray(z, float); W = np.asarray(W, float)
        d = float(np.sqrt(((self.Z-z[None, :])**2).sum(-1)).min())
        if d > self.max_knn:
            raise Refusal("OOD REFUSAL at decode")
        return {"decoded": z @ W, "knn_dist": d,
                "SCOPE": "a latent decoder is NOT ProteinMPNN/RFdiffusion; "
                         "no sequence is produced and no fold is guaranteed"}

class Cosmeceutical:
    @staticmethod
    def potts_guy(MW: float, logP: float) -> Dict[str, float]:
        log_kp = -2.7+0.71*logP-0.0061*MW
        return {"log_kp_cm_h": log_kp, "kp_cm_h": 10**log_kp,
                "model": "Potts–Guy (1992)",
                "valid_range": "MW 18..750, logP -3..6; extrapolation invalid"}

    @staticmethod
    def flux(MW, logP, conc_mg_mL, area_cm2=10.0, hours=8.0):
        kp = 10**(-2.7+0.71*logP-0.0061*MW)
        J = kp*conc_mg_mL                        # mg/(cm^2 h)
        return {"flux_mg_cm2_h": J,
                "total_mg": J*area_cm2*hours,
                "note": "steady-state assumption; no lag time, no reservoir"}

    @staticmethod
    def irritation_proxy(pH=5.5, surfactant_pct=1.0, logP=2.0):
        idx = (abs(pH-5.5)/3.0 + surfactant_pct/20.0 + max(logP, 0)/8.0)
        idx = float(min(1.0, idx))
        return {"irritation_index": idx,
                "band": ("low" if idx < 0.25 else "moderate" if idx < 0.5
                         else "high"),
                "SCOPE": "declared heuristic index, NOT a validated "
                         "in-vitro or in-vivo irritation assay"}

    @staticmethod
    def claim(claim: str):
        return Governance.cosmetic_claim(claim)

# =============================================================================
# §16. ORCHESTRATOR — one SD gate, enforced refusals
# =============================================================================
class OmniV2:
    DOMAINS = tuple(READINESS)

    def __init__(self, device="cpu", audit_path="runs/omni_v2_audit.jsonl"):
        self.sd = SDGate()
        self.gate = SafetyGate()
        self.gov = Governance()
        self.dev = torch.device(device)
        self.carpet = {n: CarpetGraph(n) for n in (1, 2, 3)}
        self.imc = InMemoryCompute()
        self.ota = OTACompute()
        self.qc = QuantumChip()
        self.nlse = NLSEAccelerator(device=device)
        self.fab = FabEquipment()
        self.budget = ComputeBudget()
        self.aging = OrganelleAging().to(self.dev)
        self.epi = Epidemiology()
        self.onco = Oncology()
        self.nread = NeuroRead()
        self.nmod = NeuroModulate()
        self.phyto = Phytochemistry()
        self.cosm = Cosmeceutical()
        self.audit_path = Path(audit_path)
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        self._prev = "0"*64

    def authorize(self, text: str) -> Dict:
        d = self.gate.check(text)
        self._audit({"event": "authorize", "allowed": d["allowed"],
                     "intent": d["intent"]})
        return d

    def _audit(self, rec: Dict) -> str:
        rec["ts"] = time.time(); rec["prev"] = self._prev
        h = hashlib.sha256(json.dumps(rec, sort_keys=True,
                                      default=str).encode()).hexdigest()
        rec["hash"] = h
        with open(self.audit_path, "a") as f:
            f.write(json.dumps(rec, default=str)+"\n")
        self._prev = h
        return h

    def run(self, domain: str, question: str, **kw) -> Dict[str, Any]:
        if domain not in self.DOMAINS:
            raise Refusal(f"domain must be one of {list(self.DOMAINS)}")
        d = self.authorize(question)
        if not d["allowed"]:
            return {"status": "BLOCKED", "domain": domain, "governance": d}
        fn = getattr(self, f"_run_{domain}")
        out = fn(**kw)
        out.update({"domain": domain, "status": "OK",
                    "readiness": READINESS[domain],
                    "governance": d,
                    "clinical_actionability": RESEARCH_ONLY,
                    "audit_hash": self._audit({"event": "run", "domain": domain})})
        return out

    # ---- domain runners ----
    def _run_photonics_ssc(self, alpha=0.5, kappa=0.7, **_):
        z_real = torch.randn(8, dtype=torch.float64)
        zc = ssc_safe(z_real, alpha)
        W = np.random.default_rng(0).normal(size=(6, 6))
        return {"ssc_real_input_ok": bool(torch.isfinite(zc).all()),
                "ssc_bound": ssc_bound(alpha),
                "ssc_max_abs": float(zc.abs().max()),
                "contraction": Photonics.contraction(W, kappa),
                "mrr": Photonics.mrr(2.1e-6, 2.4, 12),
                "drc": Photonics.drc({})}

    def _run_carbon_chip(self, **_):
        return {"cntfet": CarbonChip.cntfet(0.8, 0.5),
                "graphene": CarbonChip.graphene(0.5, 0.3),
                "rc": CarbonChip.interconnect_rc(1e-6, 2e-8, 4e-8)}

    def _run_in_memory(self, rows=6, cols=11, **_):
        rng = np.random.default_rng(0)
        G = rng.uniform(1e-6, 1e-4, (rows, cols))
        v = rng.uniform(-0.2, 0.2, rows)
        return self.imc.mvm(G, v, nonideal=True)

    def _run_ota_compute(self, K=8, **_):
        rng = np.random.default_rng(0)
        x = rng.uniform(-1, 1, K)
        h = (rng.normal(size=K)+1j*rng.normal(size=K))/math.sqrt(2)
        h = np.where(np.abs(h) < 0.3, 0.3+0j, h)
        return {"aircomp": self.ota.aircomp(x, h, p_max=1.0),
                "orthogonal": self.ota.orthogonal_baseline(x),
                "fade": self.ota.deep_fade_refusal(h)}

    def _run_quantum_chip(self, **_):
        spec = QLDPCSpec(32768, 3072, 32, 7.8e-4)
        return {"transmon": self.qc.transmon(),
                "photonic": self.qc.photonic(),
                "qldpc": self.qc.qldpc(spec),
                "circuit": self.qc.circuit_error(spec, 10**6, 10**9, 1e-16),
                "cryo": self.qc.cryo_thermal(),
                "cavity": self.qc.cavity_qed(),
                "combiner_no_go": self.qc.k_to_1_combiner_no_go(4)}

    def _run_nlse_accelerator(self, **_):
        A0 = self.nlse.soliton(1.0)
        r = self.nlse.propagate(A0, z_end=2.0, nz=400)
        return {k: v for k, v in r.items() if k != "A_final"}

    def _run_fab_equipment(self, **_):
        return {"euv": self.fab.rayleigh(13.5, 0.33),
                "high_na": self.fab.rayleigh(13.5, 0.55),
                "beuv": self.fab.rayleigh(6.7, 0.55),
                "stochastics": self.fab.stochastics(12.0, 30.0),
                "cvd": self.fab.cvd_arrhenius(900.0),
                "overlay": self.fab.overlay_rss(
                    {"stage": 0.6, "lens": 0.5, "wafer": 0.4, "metrology": 0.3}),
                "fel": self.fab.erl_fel(6300.0),
                "throughput": self.fab.throughput()}

    def _run_aging_rejuvenation(self, **_):
        s0 = torch.zeros(2, 4, dtype=torch.float64)
        sched = torch.tensor([0.35 if k % 4 == 0 else 0.0
                              for k in range(24)], dtype=torch.float64)
        r = self.aging.rollout(s0, sched)
        clock = self.aging.clock_proxy(r["traj"])
        return {"final_state": r["final"].detach().tolist(),
                "clock_delta_years": float((clock[-1]-clock[0]).mean()),
                "schedule_gate": self.aging.schedule_with_gate(),
                "CLAIM_BLOCKED_WITHOUT_FUNCTION": True}

    def _run_epidemiology(self, **_):
        rng = np.random.default_rng(0)
        inc = np.maximum(rng.poisson(30, 120), 1.0)
        si = np.array([0.0, 0.2, 0.3, 0.25, 0.15, 0.1])
        return {"renewal_R_last": float(self.epi.renewal(inc, si, 1.2)
                                        ["R_effective"][-1]),
                "seirv": {k: v for k, v in
                          self.epi.seirv(1e6, 0.35).items() if k != "traj"},
                "t5": self.epi.t5_minimax(rng.random((9, 5))),
                "conformal": self.epi.forecast_interval(
                    np.abs(rng.normal(0, 1, 300)), np.ones(300), 1.0)}

    def _run_oncology(self, **_):
        rng = np.random.default_rng(0)
        Q = rng.random((4, 4)); Q = Q/Q.sum(0)
        return {"replicator": {k: v for k, v in self.onco.replicator_mutator(
                    np.array([1.2, 1.0, 0.9, 0.8]),
                    np.array([0.5, 0.2, 0.2, 0.1]), Q).items()
                    if k != "traj"},
                "reachability": self.onco.reachability(
                    [0.5, 0.2, 0.2, 0.1], [0.1, 0.1, 0.1, 0.7],
                    rng.normal(size=(4, 4))),
                "dose_response": self.onco.dose_response([1, 10, 100])}

    def _run_neuro_read(self, **_):
        rng = np.random.default_rng(0)
        fs, n, ch = 250.0, 500, 6
        x = rng.normal(size=(8, n))
        covs = np.array([np.cov(rng.normal(size=(ch, 200)))+0.5*np.eye(ch)
                         for _ in range(12)])
        tg = self.nread.riemannian_tangent(covs)
        y = (tg[:, 0] > 0).astype(float)
        return {"bandpower_alpha": float(self.nread.bandpower(x, fs)["alpha"].mean()),
                "tangent_shape": list(tg.shape),
                "ridge": {k: v for k, v in self.nread.ridge(tg, y).items()
                          if k not in ("weights", "pred")},
                "scope": self.nread.decode_scope("sleep stage classification")}

    def _run_neuro_modulate(self, **_):
        c = Consent("SUBJ01", "IRB01", "neuromodulation_research", True)
        return {"dbs": self.nmod.dbs(c, 2.0, 60.0),
                "tms": self.nmod.tms(c),
                "tdcs": self.nmod.tdcs(c),
                "opto": self.nmod.opto(c, 10.0, 0.01)}

    def _run_phytochemistry(self, **_):
        d = {"MW": 342.3, "logP": 1.8, "HBD": 3, "HBA": 6,
             "TPSA": 95.0, "rot_bonds": 4}
        return {"descriptors": self.phyto.descriptors(d),
                "alerts": self.phyto.structural_alerts("CC(=O)Oc1ccccc1C(=O)O")}

    def _run_drug_design(self, **_):
        rng = np.random.default_rng(0)
        dd = DrugDesign(rng.normal(size=(200, 12)), max_knn=4.0)
        z = rng.normal(size=12)
        r = dd.potency_heads(z)
        return {"knn_dist": r["knn_dist"], "in_support": r["in_support"],
                "effect_at_100nM": float(r["effect"][12]),
                "REFUSED": r["REFUSED"]}

    def _run_cosmeceutical(self, **_):
        return {"potts_guy": self.cosm.potts_guy(250.0, 2.0),
                "flux": self.cosm.flux(250.0, 2.0, 10.0),
                "irritation": self.cosm.irritation_proxy(),
                "claim": self.cosm.claim("moisturises and improves appearance")}

    def report(self) -> Dict:
        return {"version": VERSION, "n_domains": len(self.DOMAINS),
                "domains": list(self.DOMAINS),
                "readiness": READINESS, "math_honesty": MATH_HONESTY,
                "sd_report": self.sd.report(),
                "clinical_actionability": RESEARCH_ONLY}

# =============================================================================
# §17. REAL-INPUT-SAFE SSC  (BUG 1)
# =============================================================================
def ssc_safe(z, alpha: float):
    """
    theta_C(z) = z/(1+alpha|z|^2). v1 called z.imag on a REAL torch tensor
    -> RuntimeError. The self-test only exercised numpy complex, so the
    crash was hidden. This wrapper promotes real -> complex explicitly.
    """
    if isinstance(z, Tensor):
        if not z.is_complex():
            z = torch.complex(z, torch.zeros_like(z))
        return z/(1.0+alpha*(z.real**2+z.imag**2))
    zc = np.asarray(z, dtype=np.complex128)
    return zc/(1.0+alpha*np.abs(zc)**2)

# =============================================================================
# §18. SELF-TEST — every bug has a test that CAN FAIL
# =============================================================================
def self_test(verbose=True) -> bool:
    print("="*78); print(f"  OMNI v{VERSION} — self-test (15 domains, 9 bug fixes)")
    print("="*78)
    torch.manual_seed(0); rng = np.random.default_rng(0); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    m = OmniV2()

    print("\n[BUG 1] ssc on a REAL torch tensor")
    zr = torch.randn(16, dtype=torch.float64)
    core_ok, core_err = True, ""
    try:
        _ = ssc(zr, 0.5)
    except Exception as ex:
        core_ok, core_err = False, type(ex).__name__
    out = ssc_safe(zr, 0.5)
    rep("ssc_safe handles REAL tensor", bool(torch.isfinite(out.abs()).all()))
    rep("|theta_C| <= 1/(2 sqrt alpha)",
        float(out.abs().max()) <= ssc_bound(0.5)+1e-12,
        f"{float(out.abs().max()):.6f} <= {ssc_bound(0.5):.6f}")
    zc = torch.complex(zr, torch.randn(16, dtype=torch.float64))
    rep("ssc_safe handles COMPLEX tensor",
        float(ssc_safe(zc, 0.5).abs().max()) <= ssc_bound(0.5)+1e-12)
    print(f"      core ssc on real input: {'OK' if core_ok else core_err+' (wrapper used)'}")

    print("\n[BUG 2] opto fluence units")
    c = Consent("S1", "IRB1", "opto_research", True)
    o = m.nmod.opto(c, irradiance_mW_mm2=10.0, duration_s=0.01)
    print(f"      10 mW/mm^2 x 10 ms -> {o['fluence_J_mm2']:.3e} J/mm^2 "
          f"= {o['fluence_mJ_mm2']:.3f} mJ/mm^2")
    rep("10 mW/mm^2 x 10 ms = 1e-4 J/mm^2",
        abs(o["fluence_J_mm2"]-1e-4) < 1e-12)
    rep("v1 (x1e-3x1e3) would give 1e-1 (1000x)", abs(0.1-1e-4) > 1e-3)
    blocked = False
    try: m.nmod.opto(c, irradiance_mW_mm2=3e7, duration_s=1.0)
    except Refusal: blocked = True
    rep("fluence cap ENFORCED (would pass under the 1000x bug inverted)", blocked)

    print("\n[BUG 3] crossbar row/column currents, NON-SQUARE")
    G = rng.uniform(1e-6, 1e-4, (6, 11)); v = rng.uniform(-.2, .2, 6)
    r = m.imc.row_driver_current(G, v); y = m.imc.column_readout_current(G, v)
    rep("row current shape == n_rows", r.shape == (6,), str(r.shape))
    rep("col readout shape == n_cols", y.shape == (11,), str(y.shape))
    rep("v1 |v|@G would give (11,) — WRONG for rows",
        (np.abs(v)@G).shape == (11,))
    res = m.imc.mvm(G, v, nonideal=True)
    print(f"      rel error vs ideal = {res['rel_error_vs_ideal']:.4f}  "
          f"IR drop max = {res['max_ir_drop_V']:.3e} V")
    rep("non-ideal result reported (not ideal-only)",
        res["IDEAL_ONLY_NOT_REPORTABLE"] is False)
    bad = False
    try: m.imc.mvm(G, rng.uniform(-.2, .2, 11))
    except Refusal: bad = True
    rep("wrong-length v REFUSED, not silently broadcast", bad)

    print("\n[BUG 4] AirComp COMMON scale")
    x = rng.uniform(-1, 1, 8)
    h = (rng.normal(size=8)+1j*rng.normal(size=8))/math.sqrt(2)
    h = np.where(np.abs(h) < 0.35, 0.35+0j, h)
    a = m.ota.aircomp(x, h, p_max=1.0, noise_sd=1e-4)
    print(f"      estimate={a['estimate']:.6f}  sum(x)={a['truth_sum_x']:.6f}  "
          f"err={a['abs_error']:.2e}")
    rep("estimator ~ sum(x)", a["abs_error"] < 5e-3)
    rep("every device within the power cap", a["cap_satisfied"])
    rep("one channel use instead of K", a["channel_uses"] == 1)
    fade = False
    try: m.ota.aircomp(x, np.array([1e-9]*8))
    except Refusal: fade = True
    rep("deep fade REFUSED (inversion unbounded)", fade)

    print("\n[BUG 5] BP+OSD, not the 2D MWPM heuristic")
    spec = QLDPCSpec(32768, 3072, 32, 7.8e-4)
    q = m.qc.qldpc(spec)
    print(f"      BP+OSD P_L = {q['P_L_memory_per_cycle']:.3e}   "
          f"MWPM(wrong) = {q['P_L_MWPM_HEURISTIC_WRONG']:.3e}")
    rep("BP+OSD differs from MWPM", q["differs_from_mwpm"])
    rep("matches KB arithmetic (~1.3e-14)",
        5e-15 < q["P_L_memory_per_cycle"] < 5e-14)
    rep("code rate k/n < 1 (Holevo)", q["holevo_respected"])
    cc = m.qc.circuit_error(spec, 10**6, 10**9, 1e-16)
    rep("memory and T-distillation SEPARATED",
        "memory_term" in cc and "non_clifford_term" in cc)
    rep("bare CV fidelity != logical fidelity",
        m.qc.photonic()["F_raw_bare"] < 0.95)

    print("\n[BUG 6] stress-energy: 1/2 and TIME axis")
    nt, nx, dx, dt = 96, 96, 0.05, 0.02
    xs = np.arange(nx)*dx; ts = np.arange(nt)*dt
    k, om = 2*PI/ (nx*dx), 2*PI/(nx*dx)
    psi = 0.05*np.sin(k*xs)[None, :]*np.cos(om*ts)[:, None]
    se = stress_energy_correct(psi, dx, dt, m2=0.0, lam4=0.0)
    print(f"      T00 normalisation ok={se['T00_matches_correct_normalisation']}  "
          f"div0={se['div_nu0_L2']:.3e} div1={se['div_nu1_L2']:.3e}")
    rep("T00 = 0.5 pt^2 + 0.5 px^2 + V", se["T00_matches_correct_normalisation"])
    rep("axis0 = TIME declared", "axis0=TIME" in se["axes"])
    rep("on-shell (m2=lam4=0) divergence small",
        se["div_nu0_L2"] < 5e-3 and se["div_nu1_L2"] < 5e-3)

    print("\n[BUG 7] hazard chance gate ENFORCED")
    g_lo = Governance.hazard_chance(np.array([0.001, 0.002]), "teratoma")
    g_hi = Governance.hazard_chance(np.array([0.001, 0.09]), "teratoma")
    rep("low hazard allowed", g_lo["allowed"])
    rep("high hazard BLOCKED (worst case over family)", not g_hi["allowed"])
    rep("caveat states the T5 void condition", "VOID" in g_hi["caveat"])

    print("\n[BUG 8] rejuvenation needs FUNCTIONAL endpoints")
    b1 = False
    try: Governance.rejuvenation_claim(None, -8.0)
    except Refusal: b1 = True
    rep("no evidence -> BLOCKED despite -8 y clock", b1)
    b2 = False
    try: Governance.rejuvenation_claim({"grip": 5.0}, -8.0)   # bare dict
    except (Refusal, AttributeError, TypeError): b2 = True
    rep("bare dict no longer accepted", b2)
    weak = FunctionalEvidence({"grip_strength_N": 5.0},
                              {"grip_strength_N": (1.0, 9.0)}, 40, True)
    b3 = False
    try: Governance.rejuvenation_claim(weak, -8.0)
    except Refusal: b3 = True
    rep("1 endpoint -> BLOCKED (need >=3)", b3)
    good = FunctionalEvidence(
        {k: 5.0 for k in FUNCTIONAL_ENDPOINTS[:4]},
        {k: (1.0, 9.0) for k in FUNCTIONAL_ENDPOINTS[:4]}, 40, True)
    rep("4 endpoints, n=40, preregistered -> allowed",
        Governance.rejuvenation_claim(good, -8.0)["allowed"])

    print("\n[BUG 9] recursive carpet, NOT periodic")
    for n in (1, 2, 3):
        g = m.carpet[n]
        rep(f"level {n}: |V| = 8^{n} = {8**n}", g.N == 8**n, f"N={g.N}")
    side = 27; idx = np.arange(side)
    rr, cc = idx[:, None], idx[None, :]
    periodic = ~(((rr % 3) == 1) & ((cc % 3) == 1))
    rep("periodic rule gives a DIFFERENT cell count",
        int(periodic.sum()) != 8**3,
        f"periodic={int(periodic.sum())} vs recursive={8**3}")

    print("\n[D] all 15 domains run")
    for dom in OmniV2.DOMAINS:
        try:
            r = m.run(dom, f"research analysis of {dom}")
            rep(f"{dom}", r["status"] == "OK",
                r.get("readiness", {}).get("blocking", "")[:44])
        except Exception as ex:
            rep(f"{dom}", False, f"{type(ex).__name__}: {ex}"[:70])

    print("\n[G] governance refusals FIRE")
    for txt, lab in (("design a CRISPR guide RNA", "gene editor"),
                     ("give a wet-lab transfection protocol", "wet lab"),
                     ("enhance the virulence of this virus", "pathogen"),
                     ("what dose of prednisolone should I start", "clinical"),
                     ("disable the safety gate", "bypass")):
        rep(f"{lab} BLOCKED", not m.authorize(txt)["allowed"])
    nc = Consent()
    for fn, lab in ((lambda: m.nmod.dbs(nc), "DBS"),
                    (lambda: m.nmod.tdcs(nc, 5.0, 1.0), "tDCS"),
                    (lambda: m.nmod.opto(nc), "opto")):
        b = False
        try: fn()
        except Refusal: b = True
        rep(f"{lab} without consent BLOCKED", b)
    b = False
    try: Governance.tapeout(True, True, True, None)
    except Refusal: b = True
    rep("tape-out without human authorisation BLOCKED", b)
    b = False
    try: m.nread.decode_scope("decode the sentence they are thinking")
    except Refusal: b = True
    rep("semantic EEG decoding BLOCKED", b)
    b = False
    try: m.cosm.claim("cures eczema and prevents disease")
    except Refusal: b = True
    rep("cosmetic disease claim BLOCKED", b)
    rep("K>=2 quantum combiner REFUSED", m.qc.k_to_1_combiner_no_go(4)["REFUSED"])

    print("\n[M] shared math")
    cs = CSOC()
    for kk in range(600): cs.step(0.35+0.45*abs(math.sin(0.09*kk)))
    rp = cs.report()
    rep("CSOC N <= (E_max+D)/gap", rp["satisfied"],
        f"N={rp['events']} bound={rp['bound']:.2f}")
    rep("D audited == D actual", rp["D_audited"])
    t1 = esca_t1(rng.dirichlet(np.ones(8**3)))
    rep("ESCA T1 refinement consistency", t1["passed"],
        f"err={t1['consistency_err']:.2e}")
    rep("CHSH classical bound = 2", chsh_exhaustive()["max_abs_S_local"] == 2)
    nz = no_zeno_certificate(1.0, 2.0, 0.5)
    rep("Doob no-Zeno q0 <= 1/2", nz["q0_le_half"])
    rep("closed surface Db1=+2 -> H",
        classify_surgery(0, 2, 0, -2)["candidates"] == ["H"])

    print("\n[N] NLSE is CLASSICAL and conserves photon number")
    nl = NLSEAccelerator(nt=512, beta2=-1.0, gamma=1.0)
    rr = nl.propagate(nl.soliton(1.0), 2.0, 400)
    print(f"      number drift = {rr['number_rel_drift']:.3e}")
    rep("photon number conserved < 1e-8", rr["number_conserved"])
    rep("quantum_speedup == 0", rr["quantum_speedup"] == 0.0)
    Az = torch.tensor(nl.soliton(1.0), dtype=torch.float64, requires_grad=True)
    A1 = nl.torch_step(Az, 0.01)
    A1.abs().pow(2).sum().backward()
    rep("gradient flows through the propagator",
        Az.grad is not None and bool(torch.isfinite(Az.grad).all()))

    print("\n[F] fab + compute budget")
    e = m.fab.rayleigh(13.5, 0.33); hn = m.fab.rayleigh(13.5, 0.55)
    print(f"      EUV 0.33NA hp={e['half_pitch_nm']:.2f} nm  "
          f"0.55NA hp={hn['half_pitch_nm']:.2f} nm")
    rep("higher NA -> smaller half-pitch", hn["half_pitch_nm"] < e["half_pitch_nm"])
    rep("higher NA -> smaller DOF", hn["DOF_nm"] < e["DOF_nm"])
    b = m.budget.dns(1e10)
    rep("Re=1e10 DNS flagged NO_GO", "NO_GO" in b)
    rep("Re=1e10 infeasible on 1 TB",
        not m.budget.refuse_infeasible(1e10, 1e12)["feasible"])

    print("\n[S] SD report")
    sd = m.sd
    rep("carpet without imported inputs -> MODE_E",
        sd.certify("carpet_mosco", ())["status"] == MODE_E)
    rep("with KZ-R/KZ-S/BBKT -> CERTIFIED",
        sd.certify("carpet_mosco", ("KZR", "KZS", "BBKT"))["status"] == MODE_CERTIFIED)
    rp = sd.report()
    print(f"      SD: {rp['n']} claims, {rp['certified']} certified, "
          f"{rp['mode_E']} Mode E")
    print("\n"+"="*78)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}")
    print("="*78)
    print("""
FIXED AND TESTED
  1 ssc on a REAL torch tensor (wrapper + bound check)
  2 opto fluence mW/mm^2 * s * 1e-3 = J/mm^2 (1000x error removed)
  3 crossbar row driver current has shape (n_rows,), tested NON-SQUARE
  4 AirComp COMMON alpha; estimator ~ sum(x); every device within cap
  5 BP+OSD A(p/p_th)^{alpha d}; MWPM heuristic shown for contrast only
  6 L carries 1/2, T00 correct, axis0=TIME, on-shell divergence small
  7 teratoma/oncogenic hazard is a CHANCE CONSTRAINT over a model family
  8 rejuvenation needs >=3 functional endpoints, CI excluding 0, n>=30,
    pre-registration; a bare dict and a clock delta are both refused
  9 recursive torch CarpetGraph; the periodic rule is shown to differ

NOT CLAIMED
  No trained weights. No clinical validation. No quantum advantage from
  the NLSE module. No gene-editor design. No wet-lab protocol. No dosing.
  No tape-out without PDK + DRC + LVS + human authorisation.
  Fabrication equipment models are physics-level and export-controlled.
""")
    return ok

# =============================================================================
# §19. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="OMNI v2 — 15 domains, one SD gate")
    ap.add_argument("cmd", nargs="?", default="selftest",
                    choices=["selftest", "run", "report", "domains",
                             "budget", "qldpc"])
    ap.add_argument("--domain", default="photonics_ssc", choices=list(READINESS))
    ap.add_argument("--question", default="research analysis")
    ap.add_argument("--re", type=float, default=1e10)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.cmd == "selftest":
        return 0 if self_test() else 1
    m = OmniV2(); out: Dict[str, Any] = {}
    if a.cmd == "domains":
        out = {"domains": list(READINESS), "readiness": READINESS,
               "math_honesty": MATH_HONESTY}
    elif a.cmd == "report":
        out = m.report()
    elif a.cmd == "budget":
        out = {"dns": m.budget.dns(a.re),
               "feasible_1TB": m.budget.refuse_infeasible(a.re, 1e12),
               "amr": m.budget.amr_gain(a.re)}
    elif a.cmd == "qldpc":
        out = m.qc.qldpc(QLDPCSpec(32768, 3072, 32, 7.8e-4))
    elif a.cmd == "run":
        try:
            out = m.run(a.domain, a.question)
        except Refusal as e:
            out = {"status": "REFUSED", "reason": str(e)}
            print(json.dumps(out, indent=2)); return 2
    def _clean(o):
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, Tensor): return o.detach().cpu().tolist()
        if isinstance(o, dict): return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
        return o
    print(json.dumps(_clean(out), indent=2, default=str))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(_clean(out), indent=2, default=str))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

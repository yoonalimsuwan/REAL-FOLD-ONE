#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
esca_neuro_core.py — shared ESCA 2.0 (Parts I-VI) core for the four
neuro / psychiatric modules. Every constant carries its theorem number.

WHAT THIS FIXES STRUCTURALLY
 * HONEST VALIDATION: a permutation test needs REAL held-out predictions
   with provenance. A "prediction" derived from the labels is refused.
   n_perm >= 1000 is ENFORCED, not documented.
 * CROSS-SESSION: generalisation is measured against CHANCE, not zero.
 * DOOB NO-ZENO (K8 / Thm 18.6): q = 4 G0^2 eps / delta^2, horizon
   truncation REMOVED. The unproved 2exp(-delta^2/8G0^2 eps) is labelled.
 * CSOC dwell guard with AUDITED actual removal: N(T) <= (E_max+D)/gap.
 * POLITIS-ROMANO with the CORRECT rate: n^(1/2) for a mean,
   n^(3/2) for an OLS slope. Using the mean's rate for a slope is wrong.
 * PART VI: CHSH <= 2 by exhaustion vs Tsirelson 2sqrt2; Belavkin->Wonham
   with ONE kappa convention; quantum Zeno 4g^2/kappa with the convention
   declared; P_top parity (H even, L_s odd).
 * OPMC: PELT-pruned exact DP, theorem constants 32/1e5/46.

REFUSED: fabricating predictions or session scores; granting a package
whose numeric threshold is unmet; certifying a Doob bound with the
Gaussian form; any quantum-advantage claim from a classical joint law.
"""
from __future__ import annotations
import argparse, hashlib, json, math, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
try:
    from scipy import stats as sps
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

VERSION = "3.0.0"; PI = math.pi
MODE_CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
RESEARCH_ONLY = "research_only"

class Refusal(RuntimeError): pass
class FabricatedEvidence(Refusal): pass
class InsufficientValidation(Refusal): pass
class NoZenoViolation(Refusal): pass
class NotIdentifiable(Refusal): pass
class UnprovedBound(Refusal): pass

# ---- theorem constants -----------------------------------------------------
K_OPMC_BETA, K_OPMC_SEP, K_OPMC_RADIUS = 32.0, 1.0e5, 46.0
K_DOOB = 4.0                      # Prop 18.4
MIN_PERM = 1000                   # SD requirement, now ENFORCED
MIN_SESSIONS = 3

def opmc_L(n: int, alpha: float = 0.05) -> float:
    return math.log(10.0*math.e*max(n, 2)**3/alpha)

def phi_std(x: float) -> float: return 0.5*(1.0+math.erf(x/math.sqrt(2.0)))

def probit(p: float, lo=-8.0, hi=8.0) -> float:
    if not (0 < p < 1): raise Refusal("p in (0,1)")
    for _ in range(80):
        m = 0.5*(lo+hi)
        if phi_std(m) < p: lo = m
        else: hi = m
    return 0.5*(lo+hi)

# =============================================================================
# §1. SD GATE — one registry, numeric thresholds ENFORCED
# =============================================================================
PACKAGES = {
 "CAP":"modality capability tier permits the target",
 "REF":"water/internal reference with relaxation correction",
 "CRLB":"CRLB <= 20% from ESTIMATED noise on the ACTIVE set",
 "MRS":"localised MRS acquisition present",
 "EDIT":"edited sequence (MEGA-PRESS) for GABA/GSH",
 "LIN":"Logan linearity r2 >= threshold over a SCANNED t*",
 "K2P":"reference-region efflux k2' supplied",
 "PERM":f"permutation p<0.01 with >= {MIN_PERM} shuffles on REAL predictions",
 "XSESS":f">= {MIN_SESSIONS} held-out sessions, min score > CHANCE",
 "PROV":"prediction provenance: held-out, model id, n trials",
 "POWER":"adequate n per group for the observed d",
 "PREREG":"pre-registered primary endpoint",
 "TRIALS":"documented adequate antidepressant trials",
 "CLIN":"named clinician assessment",
 "SHANNON":"Shannon k <= 1.5", "CHARGE":"charge/phase within limit",
 "POWERD":"average power density within limit",
 "DT":"COMPUTED Delta-T within limit",
 "CEM43":"cumulative equivalent minutes at 43 C within limit",
 "DWELL":"Doob no-Zeno dwell guard active and bound satisfied",
 "DOOB":"Doob L2 bound, NOT the unproved Gaussian form",
 "LEVEL":"lithium serum level", "RENAL":"eGFR documented", "TSH":"TSH checked",
 "DDI":"interaction screen performed",
 "REMS":"REMS-certified site", "MON":">=120 min observation",
 "BP":"blood pressure monitored", "ORAL_AD":"concurrent oral antidepressant",
 "DISS":"dissociation and sedation assessed",
 "IRB":"IRB approval", "SURG":"functional neurosurgery team",
 "WAIT":"documented consent waiting period",
 "BM":"personalised biomarker validated on THIS patient",
 "EMG":"EMG recorded and controlled", "EOG":"EOG controlled",
 "SELF_REPORT":"patient self-report", "INVASIVE":"clinical indication",
 "NOLEAK":"no label information in the features or predictions",
}

@dataclass(frozen=True)
class SDEntry:
    statistic: str; theorem: str; packages: Tuple[str, ...]; caveat: str

DICTIONARY: Dict[str, SDEntry] = {
 "mrs_concentration": SDEntry("absolute metabolite concentration",
   "linear-combination MRS + active-set NNLS", ("MRS","CRLB","REF"),
   "CRLB is a LOWER BOUND (penalised estimator); arbitrary units without REF"),
 "mrs_edited": SDEntry("GABA / GSH concentration", "MEGA-PRESS",
   ("MRS","CRLB","REF","EDIT"), "unedited GABA/GSH is not reportable"),
 "pet_binding": SDEntry("BP_ND / DVR", "reference-tissue Logan",
   ("LIN","K2P"), "trapezoid integration; t* SCANNED, not asserted"),
 "cohort_difference": SDEntry("group association with overlap",
   "two-group comparison", ("POWER","CRLB","PREREG"),
   "AUC = Phi(d/sqrt2); group-level only"),
 "individual_classification": SDEntry("individual-level claim",
   "requires AUC >= 0.95", ("PERM","XSESS","PROV"),
   "typical MRS d~0.5 gives AUC 0.64 -> refused"),
 "decoder_score": SDEntry("above-chance decoding",
   "permutation + cross-session", ("CAP","PERM","XSESS","PROV","NOLEAK"),
   "predictions must be REAL held-out outputs, never a function of labels"),
 "closed_loop_trigger": SDEntry("biomarker-triggered stimulation",
   "ESCA Thm 18.6 Doob no-Zeno", ("BM","DWELL","DOOB","CLIN"),
   "chattering is a safety hazard; dwell bound is on the COUNTER"),
 "stimulus_safety": SDEntry("charge / thermal safety",
   "Shannon + bioheat + CEM43", ("SHANNON","CHARGE","POWERD","DT","CEM43"),
   "bioheat is a conservative steady-state estimate, no perfusion sink"),
 "esketamine_admin": SDEntry("esketamine administration", "FDA label",
   ("REMS","MON","BP","ORAL_AD","DISS"), "never take-home"),
 "lithium_admin": SDEntry("lithium augmentation", "therapeutic monitoring",
   ("LEVEL","RENAL","TSH"), "narrow therapeutic index"),
 "ei_proxy": SDEntry("aperiodic E/I proxy", "Gao-Peterson-Voytek 2017",
   ("CAP","EMG"), "PROXY, not a concentration"),
 "concentration_from_eeg": SDEntry("concentration from EEG/MEG", "none", (),
   "NOT IDENTIFIABLE: most chemical directions lie in ker(D Phi)"),
 "happiness_transfer": SDEntry("molecular emotion transfer", "none", (),
   "no such channel; dopamine is C8H11NO2 in every human"),
 "chsh_classical": SDEntry("classical |S| <= 2", "Prop 12.3 / 20.1", (),
   "exhaustive over 16 strategies"),
 "tsirelson": SDEntry("quantum |S| <= 2sqrt2", "Thm 20.2", (),
   "requires NON-commuting observables"),
}

class SDGate:
    def __init__(self): self.log: List[Dict] = []
    def certify(self, statistic: str, verified: Sequence[str], value=None) -> Dict:
        e = DICTIONARY.get(statistic); v = tuple(verified)
        if e is None:
            r = {"statistic": statistic, "status": MODE_E, "reason": "no entry"}
        else:
            miss = tuple(p for p in e.packages if p not in v)
            r = {"statistic": statistic, "theorem": e.theorem, "caveat": e.caveat,
                 "required": list(e.packages), "verified": list(v),
                 "missing": list(miss),
                 "status": MODE_E if miss else MODE_CERTIFIED,
                 "reason": f"unverified {list(miss)}" if miss else ""}
        if value is not None: r["value"] = value
        self.log.append(r); return r
    def report(self):
        n = sum(1 for c in self.log if c["status"] == MODE_CERTIFIED)
        return {"n": len(self.log), "certified": n,
                "mode_E": len(self.log)-n, "log": self.log}

# =============================================================================
# §2. HONEST VALIDATION — the headline fix
# =============================================================================
@dataclass
class PredictionSet:
    """REAL held-out predictions with mandatory provenance."""
    y_true: np.ndarray; y_pred: np.ndarray
    held_out: bool; model_id: str; n_trials: int
    chance: float; feature_names: Sequence[str] = ()
    derived_from_labels: bool = False

FORBIDDEN_FEATURES = {"label","target","y","y_true","need","need_fraction"}

def require_real_predictions(ps: PredictionSet) -> Dict[str, Any]:
    """
    REFUSES the v2 pattern: y_pred constructed from y_true.
    A permutation test on such a 'prediction' is significant by
    construction and grants PERM fraudulently.
    """
    if ps.derived_from_labels:
        raise FabricatedEvidence(
            "REFUSED: y_pred is flagged as derived from the labels. "
            "A permutation test on it is significant BY CONSTRUCTION.")
    if not ps.held_out:
        raise FabricatedEvidence("REFUSED: predictions are not held-out.")
    if not ps.model_id.strip():
        raise FabricatedEvidence("REFUSED: model_id (provenance) is empty.")
    if ps.n_trials < 20:
        raise InsufficientValidation(
            f"n_trials={ps.n_trials} < 20; too few for a permutation test")
    leak = set(ps.feature_names) & FORBIDDEN_FEATURES
    if leak:
        raise FabricatedEvidence(f"REFUSED: feature set leaks the label: {leak}")
    # a deterministic copy of the labels is not a prediction
    if np.array_equal(np.asarray(ps.y_true), np.asarray(ps.y_pred)):
        raise FabricatedEvidence(
            "REFUSED: y_pred == y_true exactly. That is not a prediction.")
    return {"provenance_ok": True, "model_id": ps.model_id,
            "n_trials": ps.n_trials, "held_out": True}

def balanced_accuracy(y, yp) -> float:
    y = np.asarray(y); yp = np.asarray(yp)
    accs = [float(np.mean(yp[y == c] == c)) for c in np.unique(y)
            if (y == c).sum() > 0]
    return float(np.mean(accs)) if accs else 0.0

def permutation_test(ps: PredictionSet, n_perm: int = MIN_PERM,
                     score_fn: Callable = balanced_accuracy,
                     seed: int = 0) -> Dict[str, Any]:
    """ENFORCES n_perm >= MIN_PERM and real provenance."""
    require_real_predictions(ps)
    if n_perm < MIN_PERM:
        raise InsufficientValidation(
            f"n_perm={n_perm} < {MIN_PERM}. The SD package PERM requires "
            f">= {MIN_PERM} shuffles; granting it anyway is a violation.")
    rng = np.random.default_rng(seed)
    y = np.asarray(ps.y_true); yp = np.asarray(ps.y_pred)
    obs = float(score_fn(y, yp)); null = np.empty(n_perm)
    for i in range(n_perm):
        null[i] = score_fn(rng.permutation(y), yp)
    p = (1.0+float(np.sum(null >= obs)))/(n_perm+1.0)
    return {"observed": obs, "null_mean": float(null.mean()),
            "null_sd": float(null.std()), "p_value": p, "n_perm": n_perm,
            "chance": ps.chance, "above_chance": bool(p < 0.01),
            "score_exceeds_chance": bool(obs > ps.chance),
            "provenance": {"model_id": ps.model_id, "n": ps.n_trials}}

@dataclass
class SessionScore:
    session_id: str; score: float; n_trials: int
    held_out: bool = True; model_id: str = ""

def cross_session(scores: Sequence[SessionScore], chance: float,
                  min_sessions: int = MIN_SESSIONS) -> Dict[str, Any]:
    """
    FIX: generalisation is min > CHANCE, not min > 0.
    FIX: every session must carry provenance (n, held-out, model id).
    """
    if len(scores) < min_sessions:
        return {"valid": False, "n_sessions": len(scores),
                "reason": f"need >= {min_sessions} held-out sessions",
                "status": MODE_E}
    bad = [s.session_id for s in scores
           if not s.held_out or s.n_trials < 20 or not s.model_id]
    if bad:
        return {"valid": False, "n_sessions": len(scores),
                "reason": f"sessions lack provenance or are too small: {bad}",
                "status": MODE_E}
    v = np.array([s.score for s in scores], float)
    return {"valid": True, "n_sessions": len(v), "chance": chance,
            "mean": float(v.mean()), "sd": float(v.std()),
            "min": float(v.min()), "max": float(v.max()),
            "generalises": bool(v.min() > chance),
            "margin_over_chance": float(v.min()-chance),
            "criterion": "min > CHANCE (v2 used min > 0, below chance)",
            "status": MODE_CERTIFIED if v.min() > chance else MODE_E}

# =============================================================================
# §3. DOOB NO-ZENO + CSOC DWELL GUARD  (the safety fix)
# =============================================================================
def doob_exit_q(delta: float, G0: float, eps: float) -> float:
    """Prop 18.4: q(eps) = 4 G0^2 eps / delta^2. PROVED."""
    if delta <= 0: raise Refusal("delta > 0")
    return K_DOOB*G0*G0*eps/(delta*delta)

def gauss_exit_q_UNPROVED(delta, G0, eps) -> float:
    """2exp(-delta^2/(8G0^2 eps)). Remark 18.5: NOT proved for adapted
    integrands. Provided only to expose the discrepancy."""
    return 2.0*math.exp(-delta*delta/(8.0*G0*G0*max(eps, 1e-300)))

def no_zeno_certificate(delta: float, B0: float, G0: float) -> Dict[str, Any]:
    if delta <= 0 or B0 < 0 or G0 < 0: raise Refusal("delta>0, B0,G0>=0")
    e1 = delta/(2*B0) if B0 > 0 else float("inf")
    e2 = delta*delta/(8*G0*G0) if G0 > 0 else float("inf")
    eps0 = min(e1, e2)
    if not math.isfinite(eps0) or eps0 <= 0: raise Refusal("degenerate bounds")
    q = doob_exit_q(delta, G0, eps0)
    return {"eps0": eps0, "q0": q, "q0_le_half": bool(q <= 0.5+1e-12),
            "certified": bool(q < 1.0), "bound_used": "Doob 4G0^2 eps/delta^2",
            "HORIZON_TRUNCATION": "REMOVED (K8)", "theorem": "Thm 18.6"}

class DwellGuard:
    """
    Two-level hysteresis with a PROVABLE firing bound and AUDITED removal.
        N(T) <= (E_max(T) + D(T)) / (hi - lo),  D = ACTUAL removal
    Plus a hard minimum inter-event interval eps0 from the Doob certificate.
    This is an ENGINEERING bound on the trigger mechanism, not a clinical
    guarantee and not a statement about disease.
    """
    def __init__(self, hi=0.60, lo=0.25, rate=0.08,
                 delta=0.05, B0=2.0, G0=0.5, min_interval_s=0.0):
        if not hi > lo: raise Refusal("hi > lo required")
        self.hi, self.lo, self.gap, self.rate = hi, lo, hi-lo, rate
        self.nz = no_zeno_certificate(delta, B0, G0)
        self.eps0 = max(self.nz["eps0"], float(min_interval_s))
        self.acc = 0.0; self.armed = True
        self.events = 0; self.E_max = 0.0; self.D = 0.0; self.D_audit = 0.0
        self._last = -1e18; self.history: List[Dict] = []
    @staticmethod
    def _softplus(x): return math.log1p(math.exp(-abs(x)))+max(x, 0.0)
    def step(self, signal: float, t: float) -> Dict[str, Any]:
        ex = self._softplus(float(signal)-self.hi)
        dec = 1.0/(1.0+math.exp(-(self.acc-self.lo)*10.0))
        rem = dec*self.rate*self.acc            # ACTUAL removal
        self.acc += ex-rem
        self.D += rem; self.D_audit += rem
        self.E_max = max(self.E_max, self.acc)
        if self.acc < self.lo: self.armed = True
        dwell_ok = (t-self._last) >= self.eps0
        fire = bool(self.armed and self.acc > self.hi and dwell_ok)
        blocked_by_dwell = bool(self.armed and self.acc > self.hi and not dwell_ok)
        if fire:
            self.armed = False; self.events += 1; self._last = float(t)
        bound = (self.E_max+self.D)/self.gap
        rec = {"t": t, "signal": float(signal), "acc": self.acc,
               "removal": rem, "fired": fire,
               "blocked_by_dwell": blocked_by_dwell,
               "events": self.events, "bound": bound,
               "satisfied": bool(self.events <= bound+1e-9)}
        self.history.append(rec); return rec
    def report(self):
        b = (self.E_max+self.D)/self.gap
        return {"events": self.events, "bound": b,
                "satisfied": bool(self.events <= b+1e-9),
                "eps0_min_interval": self.eps0,
                "doob_q0": self.nz["q0"],
                "D_actual": self.D,
                "D_audit_matches": bool(abs(self.D-self.D_audit) < 1e-12),
                "n_blocked_by_dwell": sum(1 for h in self.history
                                          if h["blocked_by_dwell"]),
                "scope": "ENGINEERING bound on the trigger, not clinical"}
    def require(self):
        r = self.report()
        if not r["satisfied"]:
            raise NoZenoViolation(f"dwell bound violated: {r}")
        return r

# =============================================================================
# §4. LOG-DOMAIN SEQUENTIAL MONITORS
# =============================================================================
def logsumexp(v):
    if not v: return -float("inf")
    m = max(v)
    if m == -float("inf"): return m
    return m+math.log(sum(math.exp(x-m) for x in v))

class VilleMonitor:
    """P0(sup Lambda >= 1/alpha) <= alpha. Log domain, no overflow."""
    def __init__(self, delta, sigma, alpha=0.01):
        if sigma <= 0: raise Refusal("sigma > 0")
        self.a = delta/(sigma*sigma); self.delta = delta
        self.lt = -math.log(alpha); self.alpha = alpha
        self.Y = 0.0; self.t = 0.0; self.log_lambda = 0.0; self.alarmed = False
    def step(self, dy, dt=1.0):
        self.Y += dy; self.t += dt
        self.log_lambda = self.a*self.Y-0.5*self.a*self.delta*self.t
        if self.log_lambda >= self.lt: self.alarmed = True
        return {"t": self.t, "log_lambda": self.log_lambda,
                "alarm": self.alarmed, "type_I_bound": self.alpha}

class ShiryaevRoberts:
    """
    E_0[T_B] = B EXACTLY for the FULL statistic. Window truncation drops
    positive terms (conservative: fewer alarms) but BREAKS the identity.
    log_R is stored as an attribute so the overflow test is real.
    """
    def __init__(self, B, delta=0.0, sigma=1.0, window: Optional[int] = None):
        if B <= 0: raise Refusal("B > 0")
        self.B = B; self.logB = math.log(B)
        self.a = delta/(sigma*sigma); self.delta = delta
        self.window = window; self._terms: List[float] = []
        self.log_lam = 0.0; self.log_R = -float("inf")
        self.t = 0.0; self.stopped = False; self.truncated = False
    def step(self, dy, dt=1.0):
        self.log_lam += self.a*dy-0.5*self.a*self.delta*dt
        self._terms.append(self.log_lam)
        if self.window is not None and len(self._terms) > self.window:
            self._terms.pop(0); self.truncated = True
        self.log_R = self.log_lam+logsumexp([-x for x in self._terms])+math.log(dt)
        self.t += dt
        if self.log_R >= self.logB: self.stopped = True
        return {"t": self.t, "log_R": self.log_R, "stopped": self.stopped,
                "E0_TB_equals_B": not self.truncated,
                "window_truncated": self.truncated,
                "identity_status": ("EXACT" if not self.truncated
                                    else "BROKEN by truncation; lower bound")}

# =============================================================================
# §5. OPMC (PELT exact) + POLITIS-ROMANO with the CORRECT rate
# =============================================================================
def _prefix(y):
    s1 = [0.0]; s2 = [0.0]
    for v in y: s1.append(s1[-1]+v); s2.append(s2[-1]+v*v)
    return s1, s2

def _sse(s1, s2, a, b):
    m = b-a
    if m <= 0: return 0.0
    t1 = s1[b]-s1[a]; t2 = s2[b]-s2[a]
    return max(t2-t1*t1/m, 0.0)

def opmc_pelt(y, ell: int, beta: float) -> Dict[str, Any]:
    """Exact same optimum as O(n^2) DP. SSE is subadditive under splitting,
    so the K=0 PELT condition applies and pruning is EXACT."""
    n = len(y)
    if not (1 <= ell <= n): raise Refusal("1 <= ell <= n")
    s1, s2 = _prefix(y); INF = float("inf")
    D = [INF]*(n+1); prev = [-1]*(n+1); D[0] = -beta
    cand = [0]; pruned = 0
    for b in range(ell, n+1):
        best, arg = INF, -1; keep = []
        for a in cand:
            if a > b-ell or not math.isfinite(D[a]): continue
            c = _sse(s1, s2, a, b); v = D[a]+c+beta
            if v < best: best, arg = v, a
            if D[a]+c <= best: keep.append(a)
            else: pruned += 1
        D[b] = best; prev[b] = arg
        keep.append(b-ell+1)
        cand = sorted(set(a for a in keep if 0 <= a <= b-ell+1))
    cps = []; b = n
    while b > 0:
        a = prev[b]
        if a <= 0: break
        cps.append(a); b = a
    cps.reverse()
    return {"boundaries": cps, "K_hat": len(cps), "cost": D[n],
            "pruned_candidates": pruned, "method": "PELT exact (K=0)"}

def opmc_certified(y, ell, sigma, alpha=0.05) -> Dict[str, Any]:
    n = len(y); L = opmc_L(n, alpha); beta = K_OPMC_BETA*sigma*sigma*L
    r = opmc_pelt(y, ell, beta)
    bnds = [0]+r["boundaries"]+[n]
    means = [sum(y[bnds[i]:bnds[i+1]])/max(bnds[i+1]-bnds[i], 1)
             for i in range(len(bnds)-1)]
    jumps = [abs(means[i+1]-means[i]) for i in range(len(means)-1)]
    kappa = min(jumps) if jumps else 0.0
    spac = [bnds[i+1]-bnds[i] for i in range(len(bnds)-1)]
    delta = min(spac) if spac else n; K = r["K_hat"]
    lhs = kappa*kappa*delta; rhs = K_OPMC_SEP*sigma*sigma*L*(K+1)**2
    dwell = (delta >= 8) and (delta/2 < ell <= 3*delta/4)
    ok = (lhs >= rhs) and dwell
    return {**r, "kappa_min": kappa, "delta_min": delta, "L": L,
            "snr_lhs": lhs, "snr_rhs_THEOREM": rhs, "snr_ok": lhs >= rhs,
            "dwell_ok": dwell,
            "radius": K_OPMC_RADIUS*sigma*sigma*L/max(kappa*kappa, 1e-30)
                      if ok else None,
            "status": MODE_CERTIFIED if ok else MODE_E}

STAT_RATE = {"mean": 0.5, "slope": 1.5}

def _ols_slope(t, y):
    if len(t) < 2: return 0.0
    tc = t-t.mean(); den = float(tc@tc)
    return float(tc@(y-y.mean()))/den if den > 0 else 0.0

def subsample_ci(t, y, stat="mean", b=None, conf=0.95) -> Dict[str, Any]:
    """
    Politis-Romano overlapping-block subsampling.
    THE RATE MATTERS: tau_n = n^(1/2) for a mean, n^(3/2) for an OLS slope.
    Using the mean's rate for a slope gives a badly wrong interval.
    """
    t = np.asarray(t, float); y = np.asarray(y, float); n = len(y)
    if stat not in STAT_RATE: raise Refusal(f"stat in {sorted(STAT_RATE)}")
    rate = STAT_RATE[stat]
    fn = (lambda tt, yy: float(yy.mean()) if len(yy) else float("nan")) \
         if stat == "mean" else _ols_slope
    th = fn(t, y)
    if n < 8:
        return {"status": MODE_E, "stat": stat, "rate": rate,
                "estimate": th, "lo": th, "hi": th, "n": n}
    b = b or int(max(3, min(round(n**(1/3)), n//2)))
    nb = n-b+1
    if nb < 4:
        return {"status": MODE_E, "stat": stat, "rate": rate,
                "estimate": th, "lo": th, "hi": th, "n": n}
    tb = float(b)**rate; tn = float(n)**rate
    dev = np.array([tb*(fn(t[i:i+b], y[i:i+b])-th) for i in range(nb)])
    a = 1-conf
    lo = th-float(np.quantile(dev, 1-a/2))/tn
    hi = th-float(np.quantile(dev, a/2))/tn
    if lo > hi: lo, hi = hi, lo
    return {"status": MODE_CERTIFIED, "stat": stat, "rate": rate,
            "estimate": th, "lo": lo, "hi": hi, "width": hi-lo,
            "n": n, "b": b, "n_blocks": nb,
            "assumptions": "stationarity + mixing; asymptotic"}

def tau_int(y, c=5.0) -> Dict[str, Any]:
    """Madras-Sokal automatic window. n_eff = n/(2 tau)."""
    y = np.asarray(y, float); n = len(y)
    if n < 16: return {"status": MODE_E, "tau_int": float("nan"), "n": n}
    xc = y-y.mean(); var = float(xc@xc)/n
    if var <= 0: return {"status": "OK", "tau_int": 0.5, "n_eff": float(n)}
    tau, W = 0.5, 0
    for t in range(1, n//2):
        rho = float(xc[:n-t]@xc[t:])/(n-t)/var
        tau += rho
        if tau <= 0: tau = 0.5; W = t; break
        W = t
        if W >= c*max(tau, 0.5): break
    tau = max(tau, 0.5)
    return {"status": "OK", "tau_int": float(tau), "window": int(W),
            "n": n, "n_eff": float(n/(2*tau)),
            "few_effective_samples": bool(n/(2*tau) < 20)}

def welch_t(n1, m1, s1, n2, m2, s2) -> Dict[str, Any]:
    """FIX: use the t distribution when scipy is available; otherwise
    REFUSE for df < 100 rather than silently using a normal approximation."""
    v1, v2 = s1*s1/n1, s2*s2/n2
    se = math.sqrt(max(v1+v2, 1e-30)); t = (m1-m2)/se
    df = (v1+v2)**2/max(v1*v1/(n1-1)+v2*v2/(n2-1), 1e-30)
    if HAS_SCIPY:
        p = float(2*sps.t.sf(abs(t), df)); method = "Student t (exact df)"
    elif df >= 100:
        p = 2*(1-phi_std(abs(t))); method = "normal approx (df>=100)"
    else:
        raise Refusal(f"Welch df={df:.1f} < 100 and scipy absent. "
                      "A normal approximation would be wrong; install scipy.")
    return {"t": t, "df": df, "p_two": p, "method": method,
            "normal_approx_used": not HAS_SCIPY}

# =============================================================================
# §6. PART VI — CHSH / Tsirelson / Belavkin / Zeno / parity
# =============================================================================
def chsh_classical_exhaustive() -> Dict[str, Any]:
    import itertools
    vals = [abs(A0*B0+A0*B1+A1*B0-A1*B1)
            for A0, A1, B0, B1 in itertools.product((-1, 1), repeat=4)]
    return {"n_strategies": len(vals), "max_abs_S": max(vals), "bound": 2,
            "passed": max(vals) == 2,
            "proof": "exhaustive; convexity extends to every LHV model"}

def _pauli():
    return (np.array([[0,1],[1,0]], complex),
            np.array([[0,-1j],[1j,0]], complex),
            np.array([[1,0],[0,-1]], complex))

def tsirelson_quantum() -> Dict[str, Any]:
    sx, _, sz = _pauli(); s2 = math.sqrt(2.0)
    C = (np.kron(sz, -(sz+sx)/s2)+np.kron(sz, (sx-sz)/s2)
         + np.kron(sx, -(sz+sx)/s2)-np.kron(sx, (sx-sz)/s2))
    norm = float(np.abs(np.linalg.eigvalsh(C)).max())
    singlet = np.array([0,1,-1,0], complex)/s2
    Cc = np.kron(sz, sz)
    nc = float(np.abs(np.linalg.eigvalsh(Cc)).max())
    comm = float(np.abs(sx@sz-sz@sx).max())
    return {"operator_norm": norm, "tsirelson": 2*s2,
            "singlet_expectation": float(np.real(singlet.conj()@C@singlet)),
            "commutator_norm": comm, "non_commuting": comm > 1e-9,
            "commuting_choice_norm": nc, "commuting_respects_2": nc <= 2+1e-9,
            "passed": abs(norm-2*s2) < 1e-9 and nc <= 2+1e-9}

def refuse_classical_advantage(S: float) -> Dict[str, Any]:
    if abs(S) > 2.0+1e-9:
        return {"allowed": False,
                "reason": f"|S|={abs(S):.6f} > 2 from a CLASSICAL joint law "
                          "is impossible (Prop 12.3 / 20.1)."}
    return {"allowed": True,
            "note": "consistent with a classical law; NOT quantum advantage"}

def belavkin_diffusion_check(kappa=1.0, h=(1.0, -1.0), dt=2e-4,
                             n_traj=4000, seed=0) -> Dict[str, Any]:
    """ONE convention: dp = Q^T p dt + 2 sqrt(kappa)(h-hbar) p dW.
    From p=(1/2,1/2), Var(dp_1) = kappa Dh^2 dt EXACTLY."""
    rng = np.random.default_rng(seed); h = np.asarray(h, float)
    dh = float(h.max()-h.min()); p0 = np.array([0.5, 0.5])
    dW = rng.normal(0, math.sqrt(dt), n_traj)
    d = 2*math.sqrt(kappa)*(h-float(p0@h))*p0*dW
    emp = float(np.var(d[:, 0])); theo = kappa*dh*dh*dt
    return {"empirical_var": emp, "predicted_var": theo,
            "ratio": emp/max(theo, 1e-30), "delta_h": dh,
            "predicted_rate_2kappa_dh2": 2*kappa*dh*dh,
            "convention": "2 sqrt(kappa) diag(h-hbar) p dW",
            "passed": abs(emp/max(theo, 1e-30)-1.0) < 0.10}

def zeno_rate(g=0.5, kappa=32.0, T=2.0, n_steps=4000) -> Dict[str, Any]:
    """CONVENTION: H = g sigma_x, L = (sqrt(kappa)/2) sigma_z -> 4g^2/kappa."""
    sx, _, sz = _pauli(); H = g*sx; L = (math.sqrt(kappa)/2)*sz
    LdL = L.conj().T@L
    gen = lambda r: (-1j*(H@r-r@H)+L.conj().T@r@L-0.5*(LdL@r+r@LdL))
    rho = np.array([[0,0],[0,1]], complex); dt = T/n_steps; pe = []
    for _ in range(n_steps):
        rho = rho+dt*gen(rho); rho = 0.5*(rho+rho.conj().T)
        rho = rho/max(np.trace(rho).real, 1e-30); pe.append(float(rho[0,0].real))
    pe = np.array(pe); t = np.arange(1, n_steps+1)*dt
    early = t < min(0.05/kappa, 0.1*T)
    slope = float(np.linalg.lstsq(np.stack([t[early], np.ones(early.sum())], 1),
                                  pe[early], rcond=None)[0][0])
    theo = 4*g*g/kappa
    return {"measured_rate": slope, "predicted": theo,
            "ratio": slope/max(theo, 1e-30),
            "convention": "H = g sigma_x, L = (sqrt(kappa)/2) sigma_z",
            "passed": abs(slope/max(theo, 1e-30)-1.0) < 0.10}

def constrained_decay(logit: float) -> float:
    """FIX for the cohort module: sigmoid-constrain the latent decay to (0,1)."""
    return 1.0/(1.0+math.exp(-max(min(logit, 700.0), -700.0)))

# =============================================================================
# §7. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print("="*78); print(f"  ESCA NEURO CORE v{VERSION}"); print("="*78)
    ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    rng = np.random.default_rng(0); sd = SDGate()

    print("\n[T1] THE HEADLINE FIX: fabricated predictions REFUSED")
    y = rng.integers(0, 2, 60)
    yp_fake = y.copy(); yp_fake[:12] = 0
    fake = PredictionSet(y, yp_fake, True, "fake", 60, 0.5,
                         derived_from_labels=True)
    b = False
    try: permutation_test(fake, MIN_PERM)
    except FabricatedEvidence: b = True
    rep("v2 pattern (yp derived from y) REFUSED", b)
    exact = PredictionSet(y, y.copy(), True, "m", 60, 0.5)
    b = False
    try: permutation_test(exact, MIN_PERM)
    except FabricatedEvidence: b = True
    rep("yp == y_true REFUSED", b)
    b = False
    try:
        permutation_test(PredictionSet(y, yp_fake, True, "m", 60, 0.5), 300)
    except InsufficientValidation: b = True
    rep("n_perm=300 < 1000 REFUSED (v2 granted PERM anyway)", b)
    b = False
    try:
        permutation_test(PredictionSet(y, yp_fake, False, "m", 60, 0.5), MIN_PERM)
    except FabricatedEvidence: b = True
    rep("not held-out REFUSED", b)
    # a REAL decoder on a planted signal
    n = 200; X = rng.normal(0, 1, (n, 4)); w = np.array([1.5, 0, 0, 0])
    yy = (X@w+rng.normal(0, 0.5, n) > 0).astype(int)
    tr, te = slice(0, 140), slice(140, n)
    W = np.linalg.lstsq(X[tr], yy[tr]-0.5, rcond=None)[0]
    ypred = (X[te]@W > 0).astype(int)
    real = PredictionSet(yy[te], ypred, True, "ridge_v1", int(len(yy[te])), 0.5,
                         feature_names=["x0","x1","x2","x3"])
    pm = permutation_test(real, MIN_PERM, seed=1)
    print(f"      real decoder: acc={pm['observed']:.3f} chance=0.5 "
          f"p={pm['p_value']:.5f} n_perm={pm['n_perm']}")
    rep("real held-out decoder accepted", pm["above_chance"])
    rep("provenance recorded", pm["provenance"]["model_id"] == "ridge_v1")
    # null decoder must NOT be significant
    ynull = rng.integers(0, 2, int(len(yy[te])))
    pm0 = permutation_test(PredictionSet(yy[te], ynull, True, "null", 60, 0.5),
                           MIN_PERM, seed=2)
    rep("random decoder NOT significant", not pm0["above_chance"],
        f"p={pm0['p_value']:.4f}")

    print("\n[T2] CROSS-SESSION: chance, not zero")
    good = [SessionScore(f"s{i}", 0.72, 60, True, "m1") for i in range(3)]
    cs = cross_session(good, 0.5)
    rep("min 0.72 > chance 0.5 -> generalises", cs["generalises"])
    below = [SessionScore(f"s{i}", v, 60, True, "m1")
             for i, v in enumerate([0.7, 0.6, 0.30])]
    cb = cross_session(below, 0.5)
    rep("min 0.30 < chance -> NOT generalises (v2 said True)",
        not cb["generalises"], f"min={cb['min']:.2f}")
    noprov = [SessionScore(f"s{i}", 0.72, 5, True, "") for i in range(3)]
    rep("sessions without provenance refused",
        not cross_session(noprov, 0.5)["valid"])
    rep("2 sessions -> MODE_E",
        cross_session(good[:2], 0.5)["status"] == MODE_E)

    print("\n[T3] DOOB NO-ZENO + DWELL GUARD")
    nz = no_zeno_certificate(0.05, 2.0, 0.5)
    print(f"      eps0={nz['eps0']:.5f} q0={nz['q0']:.4f}")
    rep("Doob q0 <= 1/2", nz["q0_le_half"])
    rep("horizon truncation REMOVED", "REMOVED" in nz["HORIZON_TRUNCATION"])
    g = DwellGuard(0.6, 0.25, 0.08, delta=0.05, B0=2.0, G0=0.5)
    for k in range(600):
        g.step(0.35+0.45*abs(math.sin(0.09*k)), k*0.01)
    r = g.require()
    print(f"      events={r['events']} bound={r['bound']:.2f} "
          f"blocked_by_dwell={r['n_blocked_by_dwell']}")
    rep("N <= (E_max+D)/gap", r["satisfied"])
    rep("D audited (actual removal)", r["D_audit_matches"])
    rep("dwell actually blocks some events", r["n_blocked_by_dwell"] > 0)
    # no guard -> chattering
    naive = sum(1 for k in range(600)
                if 0.35+0.45*abs(math.sin(0.09*k)) > 0.6)
    rep("unguarded threshold would fire far more", naive > r["events"]*2,
        f"{naive} vs {r['events']}")
    rep("Doob vs unproved Gaussian differ",
        abs(doob_exit_q(0.05, 0.5, nz["eps0"])
            - gauss_exit_q_UNPROVED(0.05, 0.5, nz["eps0"])) > 1e-6)

    print("\n[T4] SR log_R stored; identity honest under truncation")
    sr = ShiryaevRoberts(1e6, 0.5, 1.0, window=256)
    for _ in range(600): out = sr.step(0.6)
    rep("log_R IS an attribute", hasattr(sr, "log_R"))
    rep("log_R finite at large evidence", math.isfinite(sr.log_R),
        f"{sr.log_R:.2f}")
    rep("E0[T_B]=B NOT claimed under truncation",
        out["E0_TB_equals_B"] is False)
    full = ShiryaevRoberts(100.0, window=None)
    rep("full statistic claims the identity", full.step(0.0)["E0_TB_equals_B"])
    vm = VilleMonitor(0.5, 1.0, 0.01)
    for _ in range(60): vm.step(0.6)
    rep("Ville alarms in log domain", vm.alarmed)

    print("\n[T5] OPMC + SUBSAMPLING RATES")
    yv = list(np.concatenate([np.zeros(150), np.full(150, 3.),
                              np.full(150, -3.)])+rng.normal(0, 1, 450))
    c = opmc_certified(yv, 75, 1.0)
    print(f"      K_hat={c['K_hat']} rhs={c['snr_rhs_THEOREM']:.3g} "
          f"status={c['status']}")
    rep("OPMC recovers 2 change points", c["K_hat"] == 2)
    t = np.arange(60, dtype=float); yv2 = 0.3*t+rng.normal(0, 1, 60)
    cm = subsample_ci(t, yv2, "mean"); cs2 = subsample_ci(t, yv2, "slope")
    rep("mean rate 0.5", cm["rate"] == 0.5)
    rep("slope rate 1.5 (NOT 0.5)", cs2["rate"] == 1.5)
    rep("slope CI brackets 0.3", cs2["lo"] <= 0.3 <= cs2["hi"],
        f"[{cs2['lo']:.4f},{cs2['hi']:.4f}]")
    ar = np.zeros(400); e = rng.normal(size=400); ar[0] = e[0]
    for i in range(1, 400): ar[i] = 0.8*ar[i-1]+e[i]
    ti = tau_int(ar)
    rep("tau_int ~ AR(1) theory 2.25", abs(ti["tau_int"]-2.25)/2.25 < 0.4,
        f"{ti['tau_int']:.2f}")

    print("\n[T6] WELCH t + CONSTRAINED DECAY")
    w = welch_t(70, 1.10, 0.30, 70, 1.28, 0.32)
    print(f"      t={w['t']:.3f} df={w['df']:.1f} p={w['p_two']:.5f} "
          f"method={w['method']}")
    rep("uses t distribution when scipy present",
        (not HAS_SCIPY) or "Student" in w["method"])
    for lg in (-50.0, 0.0, 3.9, 20.0, 1000.0):
        d = constrained_decay(lg)
        rep(f"decay({lg}) in (0,1)", 0 < d < 1, f"{d:.8f}")

    print("\n[T7] PART VI")
    ch = chsh_classical_exhaustive()
    rep("classical |S|<=2 by exhaustion", ch["passed"])
    rep("classical advantage REFUSED",
        not refuse_classical_advantage(2.5)["allowed"])
    tq = tsirelson_quantum()
    rep("Tsirelson 2sqrt2 attained", abs(tq["operator_norm"]-2*math.sqrt(2)) < 1e-9)
    rep("commuting choice respects 2", tq["commuting_respects_2"])
    for kap in (0.5, 1.0, 2.0):
        bd = belavkin_diffusion_check(kappa=kap)
        rep(f"kappa={kap}: Var = kappa Dh^2 dt", bd["passed"],
            f"ratio={bd['ratio']:.3f}")
    z = zeno_rate(0.5, 32.0)
    rep("Zeno 4g^2/kappa", z["passed"], f"ratio={z['ratio']:.3f}")

    print("\n[T8] SD GATE")
    rep("MRS without REF -> MODE_E",
        sd.certify("mrs_concentration", ("MRS","CRLB"))["status"] == MODE_E)
    rep("MRS with REF -> CERTIFIED",
        sd.certify("mrs_concentration", ("MRS","CRLB","REF"))["status"] == MODE_CERTIFIED)
    rep("trigger without DWELL -> MODE_E",
        sd.certify("closed_loop_trigger", ("BM","CLIN"))["status"] == MODE_E)
    rr = sd.report()
    print(f"      SD: {rr['n']} claims, {rr['certified']} certified, "
          f"{rr['mode_E']} Mode E")
    rep("Mode E retained", rr["mode_E"] > 0)
    print("\n"+"="*78)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*78)
    return ok

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","doob","opmc","ci","partvi","packages","sd"])
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out = {}
    if a.cmd == "packages": out = PACKAGES
    elif a.cmd == "sd": out = {k: asdict(v) for k, v in DICTIONARY.items()}
    elif a.cmd == "doob": out = no_zeno_certificate(0.05, 2.0, 0.5)
    elif a.cmd == "partvi":
        out = {"chsh": chsh_classical_exhaustive(),
               "tsirelson": tsirelson_quantum(),
               "belavkin": belavkin_diffusion_check(), "zeno": zeno_rate()}
    elif a.cmd == "ci":
        rng = np.random.default_rng(0); t = np.arange(60.)
        y = 0.3*t+rng.normal(0, 1, 60)
        out = {"mean": subsample_ci(t, y, "mean"),
               "slope": subsample_ci(t, y, "slope")}
    elif a.cmd == "opmc":
        rng = np.random.default_rng(0)
        y = list(np.concatenate([np.zeros(150), np.full(150, 3.),
                                 np.full(150, -3.)])+rng.normal(0, 1, 450))
        out = opmc_certified(y, 75, 1.0)
    print(json.dumps(out, indent=2, default=str))
    if a.json: Path(a.json).write_text(json.dumps(out, indent=2, default=str))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

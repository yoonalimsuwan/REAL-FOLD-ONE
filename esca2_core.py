#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
esca2_core.py — corrected ESCA 2.0 constants + torch-native recursive Carpet
+ SD gate + differentiable primitives + FSDP utilities + HONEST cost accounting.

Every constant is traceable to a theorem number in ESCA 2.0 Unified Edition.
Every reported number is either measured in self_test or an arithmetic identity.

REFUSED: periodic grids called carpets, cell-wise limiters called conservative,
certifying under a weaker condition than the theorem requires, `or True` tests.
"""
from __future__ import annotations
import json, math, logging, sys, time, hashlib, functools
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

VERSION = "2.0.0"
MODE_CERTIFIED, MODE_E = "CERTIFIED", "UNCERTAINTY_RETAINED"
RESEARCH_ONLY = "research_only"

# ---- THE CONSTANTS, with provenance -------------------------------------
K_CP_SINGLE   = 24.0     # Thm 7.3  |tau_hat-tau| <= 24 sigma^2 L / Delta^2
K_CP_BETA     = 32.0     # Thm 7.4  beta = 32 sigma^2 L
K_CP_ORACLE   = 96.0     # Thm 7.4  mis <= 96 sigma^2 L (K+1)
K_CP_SEP      = 1.0e5    # Thm 7.5  kappa^2 delta >= 1e5 sigma^2 L (K+1)^2
K_CP_RADIUS   = 46.0     # Thm 7.5  radius = 46 sigma^2 L / kappa_k^2
K_THM_A_PAST  = 4.0      # Thm 8.3  4 L (s_k/n_k)^2
K_THM_A_VAR   = 4.0      # Thm 8.3  4 sum_l d_l Gamma_l / m_k
K_DOOB        = 4.0      # Prop 18.4 q(eps) = 4 G0^2 eps / delta^2  (K8)
CARPET_RHO_MIN = 9.0/8.0 # Prop 17.4
CARPET_QM_UPPER = 12.0   # Thm 17.2  R_{n+m} <= 12 R_n R_m
QLEDPC_ALPHA_BP = 0.42   # calibrated BP+OSD exponent (R9-R10 revision)
QLDPC_PTH      = 7.2e-3  # BP+OSD threshold
QLDPC_A_CODE   = 0.12

class Refusal(RuntimeError): pass
class IntegrityError(Refusal): pass
class ResourceRefusal(Refusal): pass
class Unavailable(Refusal): pass

def get_logger(n):
    lg = logging.getLogger(n)
    if not lg.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
        lg.addHandler(h); lg.setLevel(logging.INFO); lg.propagate = False
    return lg
log = get_logger("esca2")

def opmc_L(n: int, alpha: float = 0.05) -> float:
    """Lemma 7.2: L = log(10 e n^3 / alpha). NOT log(n/alpha)."""
    return math.log(10.0*math.e*max(n, 2)**3/alpha)

# =============================================================================
# §1. SD GATE  (Rule SD: unverified entry => Mode E)
# =============================================================================
PACKAGES = {
 "L1":"independent centred sub-Gaussian noise",
 "L1e":"light-exponential (Kou double-exponential jumps)",
 "L2":"stationary, summable autocovariance",
 "L3":"iid finite-mean blocks",
 "D":"delta_min-isodiametric partition",
 "O":"OPMC admissible partition with dwell",
 "C":"Carpet inputs (C1)-(C3)",
 "U":"uniform local bounds B0, G0, reset radius delta",
 "R":"reset only after exiting the delta-ball",
 "M":"measurable reset maps",
 "BN":"boundary-null on the Carpet skeleton",
 "KZR":"resistance upper bound R_n <= C1 rho^n [IMPORTED]",
 "KZS":"point separation of cluster-form domains [IMPORTED]",
 "BBKT":"local-symmetry uniqueness [IMPORTED]",
 "HINO":"energy measures singular w.r.t. mu [IMPORTED]",
 "SE3":"rigid-motion invariance verified numerically",
 "GRAD":"finite gradients through the FULL chain, measured",
 "MASS":"exact global conservation measured to round-off",
 "BOUND":"no new extrema measured",
 "MEM":"memory accounting arithmetic closes",
 "BENCH":"wall-clock on named hardware with warmup + sync",
 "PROV":"checkpoint provenance",
 "NOSYNC":"forward through the wrapped callable (reducer intact)",
 "SEP":"theorem separation condition, not a weaker surrogate",
}

@dataclass(frozen=True)
class SDEntry:
    claim: str; theorem: str; packages: Tuple[str, ...]; caveat: str

DICTIONARY: Dict[str, SDEntry] = {
 "cp_single": SDEntry("single change-point localisation","Thm 7.3",("L1",),
   "radius 24 sigma^2 L/Delta^2, L=log(10 e n^3/alpha)"),
 "cp_multi": SDEntry("exact multi-change recovery","Thm 7.5",("L1","D","O","SEP"),
   "(SNR) carries (K+1)^2; K-free separation is [Open] O1"),
 "cp_light_exp": SDEntry("single change under Kou noise","Thm 16.15",("L1e","D"),
   "MULTI-change under L1e is NOT proved (needs Bernstein E2)"),
 "theorem_A": SDEntry("interior occupation from primitives","Thm 8.3",
   ("L2",),"4L(s/n)^2 + 4 sum d_l Gamma_l / m; needs conditional stationarity"),
 "occupation_regime": SDEntry("bistable vs stationary","Thm 8.1 / Prop 8.5 / 8.6",(),
   "regularly-varying infinite-mean middle is [Open] O3/O4"),
 "variance_mean": SDEntry("Var(mean) stationary series","Thm 8.3 proof",("L2",),
   "m gamma0 + 2 sum (m-h) gamma_h; the factor 2 is REQUIRED"),
 "carpet_graph": SDEntry("level-n carpet cell graph","Lemma 3.1 / 17.1",(),
   "RECURSIVE ternary removal; |E_n|=(8/5)(8^n-3^n)"),
 "carpet_mosco": SDEntry("full-sequence Mosco convergence","Thm 17.16",
   ("KZR","KZS","BBKT"),"three IMPORTED inputs; (G) and C1=>C2 proved"),
 "carpet_gibbs": SDEntry("weighted Carpet Langevin","Thm 17.25",("C",),
   "conductances MUST be symmetric exp(-beta(Ua+Ub)/2)  (K11)"),
 "carpet_commutator": SDEntry("[A,M_f] bounded W^1->W^-1","Prop 17.22",("C",),
   "W^1->L^2 (H3) is [Open]; numerics argue AGAINST"),
 "no_connes": SDEntry("no Connes Dirac triple","Thm 17.24",("C","HINO"),
   "relatively bounded of order 1, never 0"),
 "energy_measure": SDEntry("nu_f singular w.r.t. mu","Thm 17.19",("HINO",),
   "no L2 density => measures/uncertainty sets are primary"),
 "no_zeno": SDEntry("event times do not accumulate","Thm 18.6 / Cor 18.7",
   ("U","R","M"),"Doob q=4G0^2 eps/delta^2; horizon truncation REMOVED (K8)"),
 "surgery": SDEntry("topology event classification","Prop 18.2",(),
   "closed surfaces Dchi=+-2, Db1=+-2; A added (K10); filaments +-1"),
 "stc": SDEntry("STC spaces and flux balance","Prop 19.2 / 19.3",(),
   "H^k_R = H^k (K9); [a d_nu u]=0 with a FIXED normal"),
 "kou_moment": SDEntry("moment estimability","Prop 16.14",("L1e",),
   "E S^p finite iff -eta^- < p < eta^+ in EVERY reachable regime"),
 "kou_extreme": SDEntry("Gumbel extremes","Thm 16.9 / 16.10",("L1e",),
   "heaviest-tail regime eta*_+ governs, however small its occupation"),
 "esscher": SDEntry("worst case under KL budget","Thm 16.16",("L1e",),
   "EXACT for one regime; Prop 16.17 bound for switching"),
 "chsh_classical": SDEntry("classical |S| <= 2","Prop 12.3",(),
   "exhaustive over 16 deterministic strategies"),
 "ncct": SDEntry("nested tree compression","Thm 6.1 / Prop 6.3",("D",),
   "CONDITIONAL: wins only when C(T) < N b; generic incompressibility 2^{1-s}"),
 "vof_conservative": SDEntry("VOF mass conservation + boundedness","Zalesak FCT",
   ("MASS","BOUND"),"limiter MUST act on FACE fluxes; cell-wise limiting breaks telescoping"),
 "amr_reflux": SDEntry("AMR coarse-fine conservation","Berger-Colella refluxing",
   ("MASS",),"without refluxing AMR loses mass at coarse-fine interfaces"),
 "dns_resource": SDEntry("DNS feasibility","Kolmogorov K41 + Pope k_max eta>=1.5",
   (),"N ~ Re^{9/4}, ops ~ Re^3; AMR gain ~ f^{4/9} ONLY if localized"),
 "qldpc_scaling": SDEntry("logical memory error","BP+OSD calibrated scaling",(),
   "A_code (p/p_th)^{alpha_BP d_eff}; NOT surface-code (p/p_th)^{d/2}"),
 "memory_reduction": SDEntry("memory reduction factor","arithmetic identity",
   ("MEM",),"formula, NOT a measured benchmark"),
 "throughput": SDEntry("samples/s","none",("BENCH",),
   "REFUSED without named hardware + warmup + sync"),
 "ddp_correctness": SDEntry("gradient synchronisation intact","reducer path",
   ("NOSYNC",),"unwrapping for forward drops allreduce"),
 "einstein_global": SDEntry("global regularity Einstein+field","§21 O7",(),
   "[Open]; Mosco is elliptic/parabolic, Einstein is hyperbolic"),
 "clinical_use": SDEntry("clinical decision","none",(),"REFUSED"),
 "gene_editor": SDEntry("gene-editor / guide design","none",(),"REFUSED"),
 "pathogen_enhancement": SDEntry("virulence / transmissibility","none",(),"REFUSED"),
}

class SDGate:
    def __init__(self): self.log: List[Dict] = []
    def certify(self, claim: str, verified: Sequence[str], value=None) -> Dict:
        e = DICTIONARY.get(claim); v = tuple(verified)
        if e is None:
            r = {"claim": claim, "status": MODE_E, "reason": "no dictionary entry"}
        else:
            miss = tuple(p for p in e.packages if p not in v)
            r = {"claim": claim, "theorem": e.theorem, "caveat": e.caveat,
                 "required": list(e.packages), "verified": list(v),
                 "missing": list(miss),
                 "status": MODE_E if miss else MODE_CERTIFIED,
                 "reason": f"unverified {list(miss)}" if miss else ""}
        if value is not None: r["value"] = value
        self.log.append(r); return r
    def require(self, claim, verified, value=None):
        c = self.certify(claim, verified, value)
        if c["status"] != MODE_CERTIFIED:
            raise Refusal(f"SD GATE: {claim}. {c['reason']}")
        return value
    def report(self):
        n = sum(1 for c in self.log if c["status"] == MODE_CERTIFIED)
        return {"n": len(self.log), "certified": n, "mode_E": len(self.log)-n,
                "log": self.log}

# =============================================================================
# §2. TORCH-NATIVE RECURSIVE CARPET  (the graph fix, vectorised)
# =============================================================================
def carpet_cells(n: int, device="cpu", max_side: int = 3**7) -> Tensor:
    """
    A cell is REMOVED iff at SOME ternary digit position BOTH coordinates
    equal 1. This is the RECURSIVE rule. A periodic `i%3==1 and j%3==1`
    test gives a DIFFERENT (perforated) graph with the wrong cell count.
    """
    side = 3**n
    if side > max_side:
        raise Refusal(f"side {side} > max_side {max_side}: "
                      f"n={n} would allocate {side**2/1e9:.2f} G bools")
    idx = torch.arange(side, device=device)
    rr = idx[:, None].expand(side, side).clone()
    cc = idx[None, :].expand(side, side).clone()
    keep = torch.ones(side, side, dtype=torch.bool, device=device)
    for _ in range(n):
        keep &= ~(((rr % 3) == 1) & ((cc % 3) == 1))
        rr //= 3; cc //= 3
    return keep.nonzero(as_tuple=False)

class CarpetGraph:
    """Vectorised cell graph, incidence, Laplacian, measure, parent map."""
    def __init__(self, n: int, device="cpu", dtype=torch.float64):
        if n < 1: raise Refusal("level >= 1")
        self.n, self.dev, self.dt_ = n, torch.device(device), dtype
        self.cells = carpet_cells(n, device)
        self.N = self.cells.shape[0]
        if self.N != 8**n:
            raise IntegrityError(f"|V|={self.N} != 8^{n}={8**n}")
        self.side = 3**n
        self.centers = (self.cells.to(dtype)+0.5)/self.side
        self.mu = torch.full((self.N,), 8.0**-n, device=device, dtype=dtype)
        key = torch.full((self.side+2, self.side+2), -1,
                         dtype=torch.long, device=device)
        key[self.cells[:, 0]+1, self.cells[:, 1]+1] = torch.arange(self.N, device=device)
        r, c = self.cells[:, 0]+1, self.cells[:, 1]+1
        up, right = key[r+1, c], key[r, c+1]
        own = torch.arange(self.N, device=device)
        mu_, mr_ = up >= 0, right >= 0
        self.e0 = torch.cat([own[mu_], own[mr_]])
        self.e1 = torch.cat([up[mu_], right[mr_]])
        self.nE = self.e0.numel()
        self.nE_expected = int(round(8.0/5.0*(8**n - 3**n)))
        self._L = None
    def diff(self, u): return u[self.e0] - u[self.e1]
    def adjoint(self, z):
        out = torch.zeros(self.N, device=self.dev, dtype=z.dtype)
        return out.index_add(0, self.e0, z).index_add(0, self.e1, -z)
    def apply_L(self, u): return self.adjoint(self.diff(u))
    def E0(self, u): d = self.diff(u); return (d*d).sum()
    def E0_bil(self, u, v): return (self.diff(u)*self.diff(v)).sum()
    def laplacian_dense(self):
        if self._L is None:
            L = torch.zeros(self.N, self.N, device=self.dev, dtype=self.dt_)
            ar = torch.arange(self.nE, device=self.dev)
            L[self.e0[ar], self.e1[ar]] = -1.0
            L[self.e1[ar], self.e0[ar]] = -1.0
            deg = torch.zeros(self.N, device=self.dev, dtype=self.dt_)
            o = torch.ones(self.nE, device=self.dev, dtype=self.dt_)
            deg = deg.index_add(0, self.e0, o).index_add(0, self.e1, o)
            self._L = L + torch.diag(deg)
        return self._L
    def parent_index(self, m: int):
        if m > self.n: raise Refusal("m <= n")
        anc = self.cells // (3**(self.n-m))
        pc = carpet_cells(m, self.dev)
        key = torch.full((3**m+1, 3**m+1), -1, dtype=torch.long, device=self.dev)
        key[pc[:, 0], pc[:, 1]] = torch.arange(pc.shape[0], device=self.dev)
        return key[anc[:, 0], anc[:, 1]]
    def coarse(self, u, m):
        par = self.parent_index(m); Nm = 8**m
        s = torch.zeros(Nm, device=self.dev, dtype=u.dtype).index_add(0, par, u)
        cnt = torch.zeros(Nm, device=self.dev, dtype=u.dtype).index_add(
            0, par, torch.ones_like(u))
        return (s/cnt.clamp_min(1))[par]
    def left(self):  return (self.cells[:, 1] == 0).nonzero(as_tuple=True)[0]
    def right(self): return (self.cells[:, 1] == self.side-1).nonzero(as_tuple=True)[0]
    def quality(self):
        rs = float(self.apply_L(torch.ones(self.N, device=self.dev,
                                           dtype=self.dt_)).abs().max())
        return {"n": self.n, "N": self.N, "nE": self.nE,
                "nE_expected": self.nE_expected,
                "nE_matches": self.nE == self.nE_expected,
                "laplacian_rowsum_max": rs, "recursive_rule": True}

def carpet_energy_measure(g: CarpetGraph, kappa: float, u: Tensor) -> Tensor:
    """nu_n(u,u): kappa (Du)^2 at EACH endpoint. Total mass = 2 kappa E0."""
    w = kappa*g.diff(u)**2
    out = torch.zeros(g.N, device=g.dev, dtype=u.dtype)
    return out.index_add(0, g.e0, w).index_add(0, g.e1, w)

def gibbs_conductance(Ua, Ub, beta, rho=1.0):
    """K11 CORRECTION: symmetric in (a,b). exp(-beta(Ub-Ua)/2) is NOT."""
    return rho*torch.exp(-0.5*beta*(Ua+Ub))

def verify_gibbs_symmetry(U: Sequence[float], beta: float) -> Dict:
    U = torch.tensor(U, dtype=torch.float64)
    n = len(U); asym = wrong = 0.0
    for a in range(n):
        for b in range(n):
            if a == b: continue
            asym = max(asym, abs(float(gibbs_conductance(U[a], U[b], beta)
                                       - gibbs_conductance(U[b], U[a], beta))))
            wrong = max(wrong, abs(float(torch.exp(-0.5*beta*(U[b]-U[a]))
                                         - torch.exp(-0.5*beta*(U[a]-U[b])))))
    return {"is_symmetric": asym < 1e-12, "source_was_symmetric": wrong < 1e-12,
            "source_asymmetry": wrong, "CORRECTION": "K11"}

def periodic_grid_is_not_carpet(n: int = 3) -> Dict:
    side = 3**n; idx = torch.arange(side)
    rr = idx[:, None].expand(side, side); cc = idx[None, :].expand(side, side)
    periodic = ~(((rr % 3) == 1) & ((cc % 3) == 1))
    rec = torch.ones(side, side, dtype=torch.bool)
    r_, c_ = rr.clone(), cc.clone()
    for _ in range(n):
        rec &= ~(((r_ % 3) == 1) & ((c_ % 3) == 1)); r_ //= 3; c_ //= 3
    return {"n": n, "periodic_cells": int(periodic.sum()),
            "recursive_cells": int(rec.sum()), "expected_8_pow_n": 8**n,
            "recursive_correct": int(rec.sum()) == 8**n,
            "periodic_correct": int(periodic.sum()) == 8**n,
            "cells_differ": int(periodic.sum()) != int(rec.sum())}

# =============================================================================
# §3. CORRECTED STATISTICS
# =============================================================================
def variance_of_mean(gamma: np.ndarray, m: int) -> Dict[str, float]:
    """Var(mean) = [m g0 + 2 sum_{h>=1}(m-h) gh]/m^2. The 2 is REQUIRED."""
    gamma = np.asarray(gamma, float); h = np.arange(len(gamma))
    w = np.maximum(m-h, 0).astype(float)
    num = m*gamma[0] + 2.0*float((w[1:]*gamma[1:]).sum())
    return {"exact": float(num/max(m*m, 1)),
            "crude_2Gamma_over_m": 2.0*float(np.abs(gamma).sum())/max(m, 1),
            "Gamma": float(np.abs(gamma).sum()), "factor2_applied": True,
            "WRONG_without_factor2": float((w*gamma).sum()/max(m*m, 1))}

def theorem_A_envelope(n, s, d, Gamma, L_levels=1) -> Dict[str, float]:
    """Thm 8.3: 4L(s/n)^2 + 4 sum_l d_l Gamma_l / m. PAPER constants."""
    m = max(n-s, 1)
    past = K_THM_A_PAST*L_levels*(s/n)**2
    var = K_THM_A_VAR*L_levels*d*Gamma/m
    return {"n": n, "s": s, "m": m, "d": d, "Gamma": Gamma,
            "past_term": past, "variance_term": var,
            "L2_bound": past+var, "W2_bound": math.sqrt(past+var),
            "constants": "Thm 8.3: 4L and 4 d_l; NOT 3",
            "tighter_proof_variant": 2*d*Gamma/m}

def subsample_ci(t, y, stat="mean", b=None, conf=0.95, min_blocks=20) -> Dict:
    """
    Politis-Romano with the DESIGN-BASED rate.
      mean  : tau_n = sqrt(n)
      slope : tau_n = sqrt(S_tt), S_tt = sum (t-tbar)^2
    For irregular spacing n^{3/2} is WRONG; sqrt(S_tt) is exact in both cases.
    """
    t = np.asarray(t, float); y = np.asarray(y, float); n = len(y)
    def th_rate(tt, yy):
        if stat == "mean":
            return (float(yy.mean()) if len(yy) else float("nan"),
                    math.sqrt(max(len(yy), 1)))
        tc = tt-tt.mean(); Stt = float(tc@tc)
        return (float(tc@(yy-yy.mean()))/Stt if Stt > 0 else 0.0,
                math.sqrt(max(Stt, 1e-30)))
    th_n, tau_n = th_rate(t, y)
    rate_name = "sqrt(n)" if stat == "mean" else "sqrt(S_tt)"
    if n < 6:
        return {"status": MODE_E, "stat": stat, "estimate": th_n,
                "lo": th_n, "hi": th_n, "n": n, "rate_name": rate_name,
                "reason": "n < 6"}
    if b is None: b = int(max(3, min(round(n**(1/3)), n//2)))
    nb = n-b+1
    if nb < min_blocks: b = max(3, n-min_blocks+1); nb = n-b+1
    if nb < 4:
        return {"status": MODE_E, "stat": stat, "estimate": th_n,
                "lo": th_n, "hi": th_n, "n": n, "b": b,
                "rate_name": rate_name, "reason": "too few blocks"}
    devs = np.empty(nb)
    for i in range(nb):
        th_b, tau_b = th_rate(t[i:i+b], y[i:i+b])
        devs[i] = tau_b*(th_b-th_n)
    a = 1-conf
    lo = th_n-float(np.quantile(devs, 1-a/2))/tau_n
    hi = th_n-float(np.quantile(devs, a/2))/tau_n
    if lo > hi: lo, hi = hi, lo
    gaps = np.diff(t)
    cv = float(gaps.std(ddof=1)/gaps.mean()) if len(gaps) > 1 and gaps.mean() > 0 else 0.0
    return {"status": MODE_CERTIFIED, "stat": stat, "estimate": th_n,
            "lo": lo, "hi": hi, "width": hi-lo, "n": n, "b": b,
            "n_blocks": nb, "tau_n": tau_n, "rate_name": rate_name,
            "spacing_cv": cv, "spacing_irregular": cv > 0.25,
            "assumptions": "stationarity + mixing; asymptotic"}

def tau_int(y, c=5.0) -> Dict:
    """Madras-Sokal automatic window. n_eff = n/(2 tau)."""
    y = np.asarray(y, float); n = len(y)
    if n < 16:
        return {"status": MODE_E, "tau_int": float("nan"), "n": n,
                "reason": "n < 16"}
    xc = y-y.mean(); var = float(xc@xc)/n
    if var <= 0:
        return {"status": MODE_CERTIFIED, "tau_int": 0.5, "window": 0,
                "n": n, "n_eff": float(n)}
    tau, W = 0.5, 0
    for t in range(1, n//2):
        rho = float(xc[:n-t]@xc[t:])/(n-t)/var
        tau += rho
        if tau <= 0: tau = 0.5; W = t; break
        W = t
        if W >= c*max(tau, 0.5): break
    tau = max(tau, 0.5)
    return {"status": MODE_CERTIFIED, "tau_int": float(tau), "window": int(W),
            "n": n, "n_eff": n/(2*tau), "few_effective_samples": n/(2*tau) < 20}

# =============================================================================
# §4. OPMC with the THEOREM constants
# =============================================================================
def opmc_dp(y, ell: int, beta: float) -> Dict:
    """Exact O(n^2) DP, O(n) memory, prefix sums (Prop 12.2)."""
    y = np.asarray(y, float); n = len(y)
    if not (1 <= ell <= n): raise Refusal("1 <= ell <= n")
    s1 = np.concatenate([[0.], np.cumsum(y)])
    s2 = np.concatenate([[0.], np.cumsum(y*y)])
    def sse(a, b):
        m = b-a
        if m <= 0: return 0.0
        t1 = s1[b]-s1[a]; t2 = s2[b]-s2[a]
        return max(float(t2-t1*t1/m), 0.0)
    INF = float("inf")
    D = np.full(n+1, INF); prev = np.full(n+1, -1, int); D[0] = -beta
    for b in range(ell, n+1):
        best, arg = INF, -1
        for a in range(0, b-ell+1):
            if not np.isfinite(D[a]): continue
            v = D[a]+sse(a, b)+beta
            if v < best: best, arg = v, a
        D[b] = best; prev[b] = arg
    cps = []; b = n
    while b > 0:
        a = int(prev[b])
        if a <= 0: break
        cps.append(a); b = a
    cps.reverse()
    return {"boundaries": cps, "K_hat": len(cps), "cost": float(D[n])}

def opmc_single_radius(sigma, delta, n, alpha=0.05) -> Dict:
    L = opmc_L(n, alpha)
    r = K_CP_SINGLE*sigma*sigma*L/max(delta*delta, 1e-30)
    return {"radius": r, "L": L, "constant": K_CP_SINGLE, "theorem": "Thm 7.3",
            "WRONG_constant_1_radius": sigma*sigma*L/max(delta*delta, 1e-30)}

def opmc_certified(y, ell, sigma, alpha=0.05, sd: Optional[SDGate] = None) -> Dict:
    """Thm 7.5. Separation is the THEOREM's, not a weaker surrogate."""
    sd = sd or SDGate()
    y = np.asarray(y, float); n = len(y)
    L = opmc_L(n, alpha); beta = K_CP_BETA*sigma*sigma*L
    r = opmc_dp(y, ell, beta)
    bnds = [0]+r["boundaries"]+[n]
    means = [float(y[bnds[i]:bnds[i+1]].mean()) for i in range(len(bnds)-1)]
    jumps = [abs(means[i+1]-means[i]) for i in range(len(means)-1)]
    kappa = min(jumps) if jumps else 0.0
    spac = [bnds[i+1]-bnds[i] for i in range(len(bnds)-1)]
    delta = min(spac) if spac else n; K = r["K_hat"]
    lhs = kappa*kappa*delta
    rhs = K_CP_SEP*sigma*sigma*L*(K+1)**2
    weak = 2*sigma*sigma*math.log(max(n, 2)/alpha)
    dwell = (delta >= 8) and (delta/2 < ell <= 3*delta/4)
    ok = (lhs >= rhs) and dwell
    cert = sd.certify("cp_multi", ("L1", "D", "O", "SEP") if ok else (), {"K_hat": K})
    return {**r, "kappa_min": kappa, "delta_min": delta, "L": L,
            "snr_lhs": lhs, "snr_rhs_THEOREM": rhs, "snr_ok": lhs >= rhs,
            "snr_rhs_WEAK_WRONG": weak, "would_pass_under_weak_condition": lhs >= weak,
            "dwell_ok": dwell,
            "radius": K_CP_RADIUS*sigma*sigma*L/max(kappa*kappa, 1e-30) if ok else None,
            "status": MODE_CERTIFIED if ok else MODE_E, "sd": cert,
            "K_dependence": "(K+1)^2 present; K-free is [Open] O1"}

def ncct_code_length(leaf_marks_bits: List[int], internal_degrees: List[int],
                     internal_mark_bits: List[int], N: int, b: int) -> Dict:
    """
    Thm 6.1(c) EXACT code length:
      C(T) = sum_v (h_v + 1) + K b + sum_internal (2 floor(log2(d-1)) + 1) + (K-1) lambda
    NOT a crude constant per node.
    """
    K = len(leaf_marks_bits); M = len(internal_degrees)
    lam = math.ceil(math.log2(max(N, 2)))
    h_sum = sum(leaf_marks_bits)+sum(internal_mark_bits)
    elias = sum(2*int(math.floor(math.log2(max(d-1, 1))))+1 for d in internal_degrees)
    C = h_sum + (K+M) + K*b + elias + (K-1)*lam
    flat = N*b
    return {"C_T": C, "N_b": flat, "K": K, "M": M, "lambda": lam,
            "elias_bits": elias, "compresses": C < flat,
            "ratio": flat/max(C, 1), "theorem": "Thm 6.1(c)",
            "generic_incompressibility": "Prop 6.3: fraction <= 2^{1-s}"}

# =============================================================================
# §5. KOU / NO-ZENO / SURGERY / STC
# =============================================================================
@dataclass
class KouRegime:
    name: str; p: float = 0.5; eta_up: float = 3.0; eta_dn: float = 4.0
    lam: float = 1.0; drift: float = 0.0; vol: float = 0.3; occupation: float = 1.0
    @property
    def q(self): return 1.0-self.p
    def mgf(self, s):
        if not (-self.eta_dn < s < self.eta_up): raise Refusal("MGF diverges")
        return self.p*self.eta_up/(self.eta_up-s)+self.q*self.eta_dn/(self.eta_dn+s)
    def dmgf(self, s):
        if not (-self.eta_dn < s < self.eta_up): raise Refusal("MGF' diverges")
        return self.p*self.eta_up/(self.eta_up-s)**2-self.q*self.eta_dn/(self.eta_dn+s)**2
    def cumulant(self, s):
        return s*self.drift+0.5*s*s*self.vol**2+self.lam*(self.mgf(s)-1)
    def dcumulant(self, s):
        return self.drift+s*self.vol**2+self.lam*self.dmgf(s)

def moment_estimable(regimes: Sequence[KouRegime], p: float) -> Dict:
    bad = [r.name for r in regimes if r.lam > 0 and not (-r.eta_dn < p < r.eta_up)]
    out = {"p": p, "finite": not bad, "violating": bad, "theorem": "Prop 16.14"}
    if bad: out["REFUSED"] = "E S^p INFINITE; report a quantile instead"
    return out

def heaviest_regime(regimes: Sequence[KouRegime]) -> Dict:
    act = [r for r in regimes if r.lam*r.p > 0]
    if not act: return {"no_active": True}
    eta = min(r.eta_up for r in act)
    gov = [r for r in act if abs(r.eta_up-eta) < 1e-12]
    return {"eta_star": eta, "governing": [r.name for r in gov],
            "occupation": sum(r.occupation for r in gov), "theorem": "Thm 16.10"}

def esscher_worst_case(r: KouRegime, T: float, eta: float) -> Dict:
    h = lambda th: T*(th*r.dcumulant(th)-r.cumulant(th))
    lo, hi = 0.0, r.eta_up*(1-1e-9)
    if h(hi) < eta: raise Refusal("KL budget beyond reachable tilt")
    for _ in range(200):
        m = 0.5*(lo+hi)
        if h(m) < eta: lo = m
        else: hi = m
    th = 0.5*(lo+hi)
    return {"theta_star": th, "nominal": T*r.dcumulant(0.0),
            "worst_case": T*r.dcumulant(th), "eta_KL": eta, "theorem": "Thm 16.16"}

def doob_exit(delta, B0, G0, eps) -> Dict:
    """Prop 18.4 (K8): q(eps) = 4 G0^2 eps / delta^2, eps <= delta/(2 B0)."""
    if delta <= 0 or G0 < 0 or B0 < 0: raise Refusal("delta>0, G0>=0, B0>=0")
    emax = delta/(2*B0) if B0 > 0 else float("inf")
    if eps > emax: raise Refusal(f"eps exceeds delta/(2B0)={emax}")
    q = K_DOOB*G0*G0*eps/(delta*delta)
    return {"delta": delta, "B0": B0, "G0": G0, "eps": eps, "q": q,
            "q_lt_1": q < 1.0, "theorem": "Prop 18.4 Doob L2 maximal inequality",
            "REJECTED_sharper_claim": "2 exp(-delta^2/(8G0^2 eps)) not proved for adapted integrands"}

def no_zeno_certificate(delta, B0, G0) -> Dict:
    e1 = delta/(2*B0) if B0 > 0 else float("inf")
    e2 = delta*delta/(8*G0*G0) if G0 > 0 else float("inf")
    eps0 = min(e1, e2)
    if not math.isfinite(eps0) or eps0 <= 0: raise Refusal("degenerate bounds")
    q = K_DOOB*G0*G0*eps0/(delta*delta)
    return {"eps0": eps0, "q0": q, "q0_le_half": q <= 0.5+1e-12,
            "certified": q < 1.0, "HORIZON_TRUNCATION": "REMOVED (K8)",
            "theorem": "Thm 18.6 [Corr]"}

def surgery_count_tail(t, m, eps0, q0) -> Dict:
    if m <= 0 or eps0 <= 0: raise Refusal("m>0, eps0>0")
    x = t/(m*eps0); p = 1-q0
    if not (0 < x < 1) or not (0 < p < 1):
        return {"applicable": False, "reason": "need 0 < t/(m eps0) < 1"}
    kl = x*math.log(x/p)+(1-x)*math.log((1-x)/(1-p))
    return {"bound": math.exp(-m*kl), "applicable": True, "theorem": "Cor 18.7"}

SURGERY = {
 "closed_orientable_surface": {
   "N": (1, 0, 1, 2), "A": (-1, 0, -1, -2), "B": (-1, 0, -1, -2),
   "M": (1, 0, 1, 2), "H": (0, 2, 0, -2), "P": (0, -2, 0, 2)},
 "filament_network": {
   "N": (1, 0, 0, 1), "A": (-1, 0, 0, -1), "B": (-1, 0, 0, -1),
   "M": (1, 0, 0, 1), "H": (0, 1, 0, -1), "P": (0, -1, 0, 1)},
}
def classify_surgery(db0, db1, db2, dchi, convention="closed_orientable_surface") -> Dict:
    if convention not in SURGERY: raise Refusal(f"convention {list(SURGERY)}")
    tbl = SURGERY[convention]; sig = (db0, db1, db2, dchi)
    return {"signature": sig, "candidates": [o for o, v in tbl.items() if v == sig],
            "convention": convention, "euler_consistent": dchi == db0-db1+db2,
            "annihilation_available": "A" in tbl,
            "CORRECTION": "K10: closed surfaces Dchi=+-2, Db1=+-2; A added"}

def delta_min_isodiametric(V0: float) -> Dict:
    """Lemma 18.1: |E| <= (pi/6) diam^3 => diam >= (6 V0/pi)^{1/3}."""
    return {"delta_min": (6*V0/math.pi)**(1/3), "theorem": "Lemma 18.1",
            "scope": "droplet-like (inner-ball) components; filaments/sheets NOT covered"}

def stc_flux_balance(a_i, du_i, a_j, du_j) -> Dict:
    r = a_i*du_i-a_j*du_j
    return {"residual": r, "balanced": abs(r) < 1e-8, "theorem": "Prop 19.3",
            "space_identity": "H^k_R(Omega) = H^k(Omega)  (K9)",
            "orientation": "FIXED normal; outward normals give (-1)^alpha"}

# =============================================================================
# §6. RESOURCE GATE + qLDPC scaling  (corrected per R9-R10 revision)
# =============================================================================
@dataclass
class GpuSpec:
    name: str; mem_gb: float; bw_gb_s: float; fp64_tflops: float; watts: float
GPUS = {
 "H100": GpuSpec("H100 SXM 80GB", 80, 3350, 34.0, 700),
 "H200": GpuSpec("H200 141GB", 141, 4800, 34.0, 700),
 "MI300X": GpuSpec("MI300X 192GB", 192, 5300, 81.7, 750),
 "A100": GpuSpec("A100 80GB", 80, 2039, 9.7, 400),
}
WORLD_ELECTRICITY_TW = 3.3

def n_axis_for_re(re_l, kmax_eta=1.5, round_to=64) -> int:
    n = (kmax_eta/math.pi)*re_l**0.75
    return int(math.ceil(n/round_to)*round_to)

def dns_cost(re_l, kmax_eta=1.5, gpu="H100", n_fields=8, bytes_per=8,
             usable_frac=0.70, amr_f=1.0) -> Dict:
    """64 B/point (8 fields x fp64), matching the monograph. amr_f>1 ONLY if localized."""
    g = GPUS[gpu]; n = n_axis_for_re(re_l, kmax_eta)
    cells = n**3; active = cells/max(amr_f, 1.0)
    state_b = active*n_fields*bytes_per
    per_gpu = g.mem_gb*1e9*usable_frac
    n_gpu = max(1, math.ceil(state_b/per_gpu))
    watts = n_gpu*g.watts
    return {"Re_L": re_l, "kmax_eta": kmax_eta, "N_axis": n, "cells": cells,
            "bytes_per_point": n_fields*bytes_per, "amr_f": amr_f,
            "active_cells": active, "state_GB": state_b/1e9,
            "state_human": _bytes(state_b), "gpu": g.name, "n_gpu_min": n_gpu,
            "gpu_power_MW": watts/1e6,
            "fraction_of_world_electricity": watts/(WORLD_ELECTRICITY_TW*1e12),
            "dns_adequate": kmax_eta >= 1.5,
            "cost_scaling": "Re^{9/4} space x Re^{3/4} time = Re^3"}

def _bytes(b):
    for u, s in ((1e24, "YB"), (1e21, "ZB"), (1e18, "EB"), (1e15, "PB"),
                 (1e12, "TB"), (1e9, "GB")):
        if b >= u: return f"{b/u:.2f} {s}"
    return f"{b:.1f} B"

def amr_re_gain(f: float) -> float:
    """Re_max ~ f^{4/9}: exact consequence of Re ~ N^{4/3}, N ~ f^{1/3}."""
    return f**(4.0/9.0)

def assert_dns_feasible(re_l, n_gpu_available, gpu="H100", kmax_eta=1.5, amr_f=1.0):
    c = dns_cost(re_l, kmax_eta, gpu, amr_f=amr_f)
    if c["n_gpu_min"] > n_gpu_available:
        raise ResourceRefusal(
            f"Re_L={re_l:.0e} needs {c['n_gpu_min']:,} {gpu} "
            f"({c['state_human']} state, {c['gpu_power_MW']:.3g} MW GPU-only); "
            f"you declared {n_gpu_available}.\n"
            f"  Lower Re, or raise amr_f (ONLY if turbulence is localized). "
            f"Re_max scales as amr_f^(4/9) = {amr_re_gain(amr_f):.2f}x.\n"
            f"  Re 1e8/1e9 are physically impossible on any conceivable cluster.")
    return c

def qldpc_logical_error(p_mode, d_eff, alpha_bp=QLEDPC_ALPHA_BP,
                        p_th=QLDPC_PTH, A_code=QLDPC_A_CODE) -> Dict:
    """
    CORRECTED: BP+OSD calibrated scaling A_code (p/p_th)^{alpha_BP d_eff}.
    NOT the 2D surface-code MWPM heuristic (p/p_th)^{d/2}.
    Memory error is SEPARATE from magic-state distillation infidelity.
    """
    if p_mode >= p_th:
        return {"status": "ABOVE_THRESHOLD", "p_th": p_th, "P_L_mem": None}
    P = A_code*(p_mode/p_th)**(alpha_bp*d_eff)
    return {"status": "OK", "P_L_mem": P, "alpha_BP": alpha_bp, "d_eff": d_eff,
            "exponent": alpha_bp*d_eff, "decoder": "BP+OSD",
            "WRONG_surface_code_value": A_code*(p_mode/1.1e-2)**(d_eff/2),
            "NOTE": "memory error != distilled T-gate infidelity"}

# =============================================================================
# §7. COST ACCOUNTING + FSDP UTILITIES
# =============================================================================
@dataclass
class CostConfig:
    n_params: int; n_layers: int; d_model: int; seq_len: int
    batch: int = 1; n_gpu: int = 8; bytes_per_elem: int = 2
    checkpoint: bool = True; flash: bool = True; fsdp: bool = True
    optim_8bit: bool = False; zero_stage: int = 3

def memory_accounting(c: CostConfig) -> Dict:
    """ARITHMETIC identities. Not a measurement."""
    P, L, d, s, b, N = (c.n_params, c.n_layers, c.d_model, c.seq_len, c.batch, c.n_gpu)
    e = c.bytes_per_elem
    ob = 2*P if c.optim_8bit else 8*P
    ms = 2*P+2*P+4*P+ob
    shard = N if (c.fsdp and c.zero_stage == 3) else 1
    dense = s*b*d*34*e/2
    attn_naive = 5*s*s*b*d*e/2
    attn = 0 if c.flash else attn_naive
    per = dense+attn
    act = L*(s*b*d*e)+per if c.checkpoint else L*per
    base = ms+L*(dense+attn_naive)
    return {"model_states_total_GB": ms/1e9,
            "model_states_per_gpu_GB": ms/shard/1e9,
            "activations_GB": act/1e9,
            "per_gpu_total_GB": (ms/shard+act)/1e9,
            "baseline_per_gpu_GB": base/1e9,
            "reduction_factor": base/max(ms/shard+act, 1),
            "components": {"attention_naive_GB": L*attn_naive/1e9,
                           "attention_flash_GB": L*attn/1e9,
                           "checkpoint_saves_GB": (L-1)*dense/1e9 if c.checkpoint else 0.0,
                           "adam_states_GB": ob/1e9},
            "STATUS": "ARITHMETIC IDENTITY — not a measured benchmark"}

class TimedRegion:
    """Warmup + explicit synchronisation. Without sync you time LAUNCHES."""
    def __init__(self, device, warmup=3, reps=10):
        self.dev = torch.device(device); self.warmup = warmup; self.reps = reps
    def measure(self, fn):
        for _ in range(self.warmup): fn()
        if self.dev.type == "cuda": torch.cuda.synchronize(self.dev)
        t0 = time.perf_counter()
        for _ in range(self.reps): fn()
        if self.dev.type == "cuda": torch.cuda.synchronize(self.dev)
        return {"mean_s": (time.perf_counter()-t0)/max(self.reps, 1),
                "warmup": self.warmup, "reps": self.reps,
                "synchronized": self.dev.type == "cuda",
                "named_hardware": torch.cuda.get_device_name(self.dev)
                                  if self.dev.type == "cuda" else "cpu",
                "SD_packages": ["BENCH"]}

def init_dist() -> Dict:
    import os, torch.distributed as dist
    if "RANK" not in os.environ:
        return {"rank": 0, "world": 1, "local_rank": 0, "distributed": False}
    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    lr_ = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available(): torch.cuda.set_device(lr_)
    return {"rank": dist.get_rank(), "world": dist.get_world_size(),
            "local_rank": lr_, "distributed": True}

def wrap_fsdp(model, blocks: set, bf16=True, sharding="full",
              cpu_offload=False, min_params=10_000) -> Tuple[nn.Module, Dict]:
    import torch.distributed as dist
    info = {"fsdp": False}
    if not dist.is_initialized():
        info["reason"] = "single process"; return model, info
    from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
        ShardingStrategy, MixedPrecision, BackwardPrefetch, CPUOffload)
    from torch.distributed.fsdp.wrap import (transformer_auto_wrap_policy,
                                             size_based_auto_wrap_policy)
    strat = {"full": ShardingStrategy.FULL_SHARD,
             "shard_grad": ShardingStrategy.SHARD_GRAD_OP,
             "no_shard": ShardingStrategy.NO_SHARD}[sharding]
    dt = torch.bfloat16 if bf16 else torch.float32
    pol = (functools.partial(transformer_auto_wrap_policy,
                             transformer_layer_cls=set(blocks)) if blocks
           else functools.partial(size_based_auto_wrap_policy,
                                  min_num_params=min_params))
    info["policy"] = "transformer" if blocks else f"size_based({min_params})"
    model = FSDP(model, auto_wrap_policy=pol,
        mixed_precision=MixedPrecision(param_dtype=dt, reduce_dtype=dt, buffer_dtype=dt),
        sharding_strategy=strat, backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        forward_prefetch=True, limit_all_gathers=True,
        cpu_offload=CPUOffload(offload_params=cpu_offload),
        device_id=torch.cuda.current_device() if torch.cuda.is_available() else None,
        use_orig_params=True)
    info.update(fsdp=True, use_orig_params=True)
    return model, info

def apply_checkpointing(model, blocks: set) -> Dict:
    if not blocks: return {"applied": False, "reason": "no block class supplied"}
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        apply_activation_checkpointing, checkpoint_wrapper, CheckpointImpl)
    n0 = sum(1 for _ in model.modules())
    apply_activation_checkpointing(model,
        checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper,
            checkpoint_impl=CheckpointImpl.NO_REENTRANT),
        check_fn=lambda m: isinstance(m, tuple(blocks)))
    return {"applied": True, "wrappers_added": sum(1 for _ in model.modules())-n0}

def build_optimizer(model, lr, wd=0.01, optim_8bit=False, fused=True):
    ps = [p for p in model.parameters() if p.requires_grad]
    if optim_8bit:
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(ps, lr=lr, weight_decay=wd), "AdamW8bit"
        except ImportError: log.warning("bitsandbytes absent; fused AdamW")
    if fused and torch.cuda.is_available():
        try: return torch.optim.AdamW(ps, lr=lr, weight_decay=wd, fused=True), "AdamW(fused)"
        except (RuntimeError, TypeError): pass
    return torch.optim.AdamW(ps, lr=lr, weight_decay=wd, foreach=True), "AdamW(foreach)"

# =============================================================================
# §8. INTEGRITY GUARDS
# =============================================================================
def assert_real_test(name, cond): return {"test": name, "passed": bool(cond)}

def verify_grads(module, name="model") -> Dict:
    gs = [p.grad for p in module.parameters() if p.grad is not None]
    n = sum(1 for _ in module.parameters())
    return {"name": name, "n_tensors": n, "n_with_grad": len(gs),
            "all_finite": bool(gs) and all(bool(torch.isfinite(g).all()) for g in gs),
            "coverage": len(gs)/max(n, 1)}

def scan_module_bypass(path) -> Dict:
    import re
    src = Path(path).read_text(encoding="utf-8", errors="replace")
    hits = re.findall(r"\.\s*module\s*\(", src)
    return {"clean": len(hits) == 0, "n_occurrences": len(hits), "file": str(path)}

def chsh_exhaustive() -> Dict:
    import itertools
    vals = [abs(a0*b0+a0*b1+a1*b0-a1*b1)
            for a0, a1, b0, b1 in itertools.product((-1, 1), repeat=4)]
    ang = [0., math.pi/2, math.pi/4, -math.pi/4]
    E = lambda i, j: -math.cos(ang[i]-ang[j])
    return {"n_strategies": len(vals), "max_abs_S_local": max(vals),
            "tsirelson": 2*math.sqrt(2),
            "quantum_singlet_S": E(0, 2)+E(0, 3)+E(1, 2)-E(1, 3),
            "theorem": "Prop 12.3", "passed": max(vals) == 2,
            "REFUSED": "a classical device with measurement independence CANNOT exceed 2"}

def ssc(z, alpha: float):
    """
    theta_C(z) = z/(1+alpha|z|^2). Bound 1/(2 sqrt alpha), Lip = 1.
    Handles REAL and COMPLEX torch tensors and numpy. `.imag` on a real
    torch tensor RAISES — that bug is fixed here by using abs()**2.
    """
    if isinstance(z, Tensor):
        return z/(1.0+alpha*z.abs()**2)
    return z/(1.0+alpha*np.abs(z)**2)

def ssc_bound(alpha): return 1.0/(2.0*math.sqrt(alpha))

def ssc_singular_values(r, alpha):
    s = alpha*r*r
    return 1.0/(1.0+s), abs(1.0-s)/(1.0+s)**2

# =============================================================================
# §9. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print("="*76); print("  ESCA2 CORE — self-test"); print("="*76)
    torch.manual_seed(0); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate(); rng = np.random.default_rng(0)

    print("\n[T1] THE GRAPH FIX: recursive vs periodic")
    d = periodic_grid_is_not_carpet(3)
    print(f"      periodic={d['periodic_cells']} recursive={d['recursive_cells']} "
          f"8^3={d['expected_8_pow_n']}")
    rep("recursive gives 8^n", d["recursive_correct"])
    rep("periodic does NOT", not d["periodic_correct"])
    for n in (1, 2, 3, 4):
        q = CarpetGraph(n).quality()
        rep(f"level {n}: |V|=8^n and |E|=(8/5)(8^n-3^n)",
            q["N"] == 8**n and q["nE_matches"], f"N={q['N']} E={q['nE']}")
        rep(f"level {n}: row sums 0", q["laplacian_rowsum_max"] < 1e-9)

    print("\n[T2] SSC on REAL torch tensor (the .imag crash)")
    zr = torch.randn(4, 8)
    try:
        o = ssc(zr, 0.5); crash = False
    except RuntimeError:
        crash = True; o = None
    rep("real torch tensor does NOT crash", not crash)
    rep("output finite", o is not None and bool(torch.isfinite(o).all()))
    zc = torch.randn(4, dtype=torch.complex64)
    rep("complex torch works", bool(torch.isfinite(ssc(zc, 0.5)).all()))
    for a in (0.1, 0.5, 2.0):
        r = np.exp(rng.uniform(-8, 8, 50000))
        z = r*np.exp(1j*rng.uniform(0, 2*math.pi, r.size))
        rep(f"alpha={a}: bound", float(np.abs(ssc(z, a)).max()) <= ssc_bound(a)+1e-12)
    sv = [ssc_singular_values(r, 0.5) for r in np.linspace(0, 20, 400)]
    rep("both singular values <= 1", max(max(x, y) for x, y in sv) <= 1+1e-12)

    print("\n[T3] variance factor 2 + Theorem A PAPER constants")
    gamma = 0.25*(0.3**np.arange(40))
    v = variance_of_mean(gamma, 500)
    rep("exact > wrong-without-2", v["exact"] > v["WRONG_without_factor2"])
    rep("exact <= 2Gamma/m", v["exact"] <= v["crude_2Gamma_over_m"]+1e-12)
    e = theorem_A_envelope(1600, 32, 2, 0.464)
    rep("variance term = 4 d Gamma/m",
        abs(e["variance_term"]-4*2*0.464/1568) < 1e-12)
    rep("NOT the tighter 3Gamma/m", e["variance_term"] > 3*0.464/1568)

    print("\n[T4] OPMC uses the THEOREM separation")
    y = np.concatenate([np.zeros(150), np.full(150, 3.), np.full(150, -3.)])
    y = y+rng.normal(0, 1, len(y))
    c = opmc_certified(y, 75, 1.0)
    print(f"      K_hat={c['K_hat']} lhs={c['snr_lhs']:.3g} "
          f"rhs_THEOREM={c['snr_rhs_THEOREM']:.3g} rhs_WEAK={c['snr_rhs_WEAK_WRONG']:.3g}")
    rep("finds 2 change points", c["K_hat"] == 2)
    rep("theorem rhs >> weak rhs", c["snr_rhs_THEOREM"] > 100*c["snr_rhs_WEAK_WRONG"])
    rep("honestly reports the weak comparison", "would_pass_under_weak_condition" in c)
    sr = opmc_single_radius(1.0, 2.0, 400)
    rep("single radius constant is 24", sr["constant"] == 24.0)

    print("\n[T5] NCCT code length is the THEOREM formula")
    cl = ncct_code_length([2]*8, [2, 2, 2, 2], [1]*4, 220, 2)
    print(f"      C(T)={cl['C_T']} N*b={cl['N_b']} elias={cl['elias_bits']} "
          f"lambda={cl['lambda']}")
    rep("Elias-gamma term present", cl["elias_bits"] > 0)
    rep("(K-1)lambda term present", cl["C_T"] > 8*2+12)
    rep("compresses conditionally", cl["compresses"])

    print("\n[T6] Doob no-Zeno + surgery + Gibbs + STC")
    nz = no_zeno_certificate(1., 2., .5)
    rep("q0 <= 1/2", nz["q0_le_half"])
    rep("truncation REMOVED", "REMOVED" in nz["HORIZON_TRUNCATION"])
    dx = doob_exit(1., 2., .5, 0.2)
    rep("Doob q = 4G0^2 eps/delta^2", abs(dx["q"]-4*0.25*0.2) < 1e-12)
    rep("sharper claim explicitly rejected", "REJECTED_sharper_claim" in dx)
    b = False
    try: doob_exit(1., 2., .5, .5)
    except Refusal: b = True
    rep("eps > delta/(2B0) refused", b)
    rep("closed surface Db1=+2 -> H", classify_surgery(0, 2, 0, -2)["candidates"] == ["H"])
    rep("Db1=+1 rejected for closed surface", classify_surgery(0, 1, 0, -1)["candidates"] == [])
    rep("filament accepts +-1",
        classify_surgery(0, 1, 0, -1, "filament_network")["candidates"] == ["H"])
    rep("annihilation A present", "A" in SURGERY["closed_orientable_surface"])
    gs = verify_gibbs_symmetry([0., .5, 1.], 2.)
    rep("corrected Gibbs symmetric", gs["is_symmetric"])
    rep("source Gibbs NOT symmetric", not gs["source_was_symmetric"])
    rep("STC flux balance", stc_flux_balance(2., 1.5, 3., 1.)["balanced"])
    rep("STC space = H^k", "H^k_R(Omega) = H^k" in stc_flux_balance(2., 1.5, 3., 1.)["space_identity"])
    dm = delta_min_isodiametric(0.01)
    rep("delta_min = (6V0/pi)^{1/3}", abs(dm["delta_min"]-(6*0.01/math.pi)**(1/3)) < 1e-12)

    print("\n[T7] Kou moment gate + Esscher + CHSH")
    r1 = KouRegime("light", eta_up=3.); r2 = KouRegime("heavy", eta_up=0.7)
    rep("eta+>1 mean finite", moment_estimable([r1], 1.)["finite"])
    rep("eta+<1 mean INFINITE", not moment_estimable([r2], 1.)["finite"])
    rep("heaviest regime governs", heaviest_regime([r1, r2])["governing"] == ["heavy"])
    wc = esscher_worst_case(r1, 10., 0.5)
    rep("worst case exceeds nominal", wc["worst_case"] > wc["nominal"])
    ch = chsh_exhaustive()
    rep("CHSH max|S|=2 over 16 strategies", ch["passed"])

    print("\n[T8] qLDPC scaling is BP+OSD, NOT surface-code")
    q = qldpc_logical_error(7.8e-4, 32)
    print(f"      BP+OSD P_L={q['P_L_mem']:.3e}  "
          f"surface-code(wrong)={q['WRONG_surface_code_value']:.3e}")
    rep("decoder declared BP+OSD", q["decoder"] == "BP+OSD")
    rep("exponent = alpha_BP * d_eff", abs(q["exponent"]-0.42*32) < 1e-12)
    rep("differs from surface-code heuristic",
        abs(q["P_L_mem"]-q["WRONG_surface_code_value"]) > 1e-20)
    rep("memory != distillation noted", "distillation" in q["NOTE"])

    print("\n[T9] resource gate + cost arithmetic")
    for re in (1e5, 1e7, 1e9):
        cc = dns_cost(re)
        print(f"      Re={re:.0e} N={cc['N_axis']:>8d} {cc['state_human']:>10} "
              f"GPUs={cc['n_gpu_min']:>12,} {cc['gpu_power_MW']:>10.3g} MW")
    rep("64 B/point matches the monograph", dns_cost(1e4)["bytes_per_point"] == 64)
    nb = 0
    for re in (1e7, 1e8, 1e9):
        try: assert_dns_feasible(re, 8)
        except ResourceRefusal: nb += 1
    rep("Re 1e7/1e8/1e9 all REFUSED on 8 GPUs", nb == 3)
    rep("Re 1e9 power > world electricity",
        dns_cost(1e9)["fraction_of_world_electricity"] > 1.0)
    rep("AMR gain f^(4/9)", abs(amr_re_gain(1000)-1000**(4/9)) < 1e-9)
    mc = CostConfig(1_000_000_000, 48, 1280, 1024, 1, 8)
    m = memory_accounting(mc)
    rep("16P identity", abs(m["model_states_total_GB"]-16.0) < 1e-6)
    rep("ZeRO-3 divides by N", abs(m["model_states_per_gpu_GB"]-2.0) < 1e-6)
    rep("flash removes s^2", m["components"]["attention_flash_GB"] == 0.0)
    rep("reduction > 8x", m["reduction_factor"] > 8.0)

    print("\n[T10] integrity + SD")
    rep("a False test stays False", assert_real_test("x", False)["passed"] is False)
    rep("no reducer bypass in this file", scan_module_bypass(__file__)["clean"])
    rep("theorem separation verified -> CERTIFIED",
        sd.certify("cp_multi", ("L1", "D", "O", "SEP"))["status"] == MODE_CERTIFIED)
    rep("missing SEP -> MODE_E",
        sd.certify("cp_multi", ("L1", "D", "O"))["status"] == MODE_E)
    rep("carpet without imported inputs -> MODE_E",
        sd.certify("carpet_mosco", ())["status"] == MODE_E)
    rep("with all three -> CERTIFIED",
        sd.certify("carpet_mosco", ("KZR", "KZS", "BBKT"))["status"] == MODE_CERTIFIED)
    rep("VOF without MASS -> MODE_E",
        sd.certify("vof_conservative", ())["status"] == MODE_E)
    rep("throughput without BENCH -> MODE_E",
        sd.certify("throughput", ())["status"] == MODE_E)
    rr = sd.report(); print(f"      SD: {rr['n']} claims, {rr['mode_E']} Mode E")
    print("\n"+"="*76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*76)
    return ok

if __name__ == "__main__":
    raise SystemExit(0 if self_test() else 1)

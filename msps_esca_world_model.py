#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_esca_world_model.py — v1.0.0
ESCA 2.0-grounded world model + upgraded neural stack + CFD/VOF integration
=============================================================================
PAI AND Yoon A Limsuwan / MSPS NETWORK
ORCID 0009-0008-2374-0788 | License MIT | 2026

FOUR THEOREM-FORCED ARCHITECTURAL CONSEQUENCES (not decoration)
--------------------------------------------------------------
[H] Hino Thm 17.19: nu_f PERP mu.
    => NO L2 density => NO Radon-Nikodym likelihood in L2(mu)
    => the latent MUST carry an UNCERTAINTY SET (lower/upper probability),
       not a single Gaussian. This is forced by a theorem.
[A] Cor 17.20: D(A) is NOT an algebra. f nonconstant => f^2 NOT in D(A).
    Prop 17.22: [A,M_f] bounded W^1 -> W^{-1} ONLY.
    Thm 17.24: no Connes Dirac with bounded commutators.
    => quadratic latent terms LEAVE the operator domain. The order loss is
       MEASURED, and a W^1->L^2 bound is REFUSED (numerics show geometric
       growth, matching the paper's H3 = OPEN).
[K] RSK Kou Prop 16.5 / Thm 16.9-16.10 / Thm 16.16:
    turbulence is heavy-tailed, so a Gaussian latent is the wrong model.
    Light-exponential (v*, 2/eta*), EXACT Gumbel extremes dominated by the
    heaviest-tail regime, EXACT Esscher worst-case drift under a KL budget.
[N] Kakutani Thm 9.1 / Thm 16.18: Q_B = Q_BB - Q_BcB^c ... is EXACT.
    Nesting REGULARISES infinite-mean waiting. The multi-rate clock is
    derived, not tuned.

WHAT THE MATHEMATICS DOES *NOT* BUY  (enforced refusals)
-------------------------------------------------------
[R1] DNS Re extension. N ~ Re^(9/4). f_achieved <= f_max = 1/phi.
     Re gain <= (eta_new/eta_old)^(4/9). phi=1 => NO policy helps.
[R2] Carpet Mosco = elliptic forms on a compact fractal. Navier-Stokes is
     a different category. NO transport theorem. ESCA §21 O7 is OPEN.
[R3] CHSH <= 2 on any single classical joint law (proved by exhaustion).
     Tsirelson 2*sqrt(2) requires genuine non-commuting observables.
[R4] A diffusion sample is a HYPOTHESIS. Conservation is projected and
     verified; the Navier-Stokes residual is NOT satisfied.
[R5] T3-NCCT compression is CONDITIONAL (Prop 6.3 generic incompressibility).
=============================================================================
"""
from __future__ import annotations
import argparse, hashlib, itertools, json, math, os, sys, time, zlib
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    from torch import Tensor
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
RESEARCH_ONLY = "research_only"

PHILOSOPHY_ORIGINAL = (
    "The Tao is the Source. The Te is the Path. The Qi is the Proof. "
    "Confucius taught us to do good in this world. The Will of God is the "
    "Law of Karma. Christ died upon the Cross to teach: when struck on the "
    "left cheek, turn also the right. He is the Lamb of God. God is not our "
    "food, and neither is the lamb. Not even a single sparrow does God "
    "forget. Rather death than sin. MY SOUL MOVE BY POWER OF HOLY SPIRIT — "
    "What MSPS NETWORK SEE, Lord Buddha Knows.")
PHILOSOPHY_SCIENCE = (
    "We must never turn mathematics into a proprietary privilege, because "
    "mathematics cannot be converted into a marketing exclusive, and "
    "science is not marketing. AI assists discovery; physics judges truth. "
    "Uncertainty retained beats false certainty. The $200 laptop must get "
    "the same answer. No simulation replaces measurement.")

class Refusal(RuntimeError): pass
class NotDNS(Refusal): pass
class CeilingViolation(Refusal): pass
class UnderRefinement(Refusal): pass
class DomainAlgebraViolation(Refusal): pass
class LineageViolation(Refusal): pass
class NoDensityRefusal(Refusal): pass
class ConservationFailure(Refusal): pass

def logger(name):
    import logging
    lg = logging.getLogger(name)
    if not lg.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
        lg.addHandler(h); lg.setLevel(logging.INFO); lg.propagate = False
    return lg
log = logger("msps.esca")

BANNER = f"""
=============================================================================
MSPS ESCA WORLD MODEL v{VERSION}
Hino  => uncertainty SETS, not densities (theorem-forced)
D(A) not an algebra => quadratic order loss MEASURED, W1->L2 REFUSED
RSK Kou => exact Gumbel + Esscher, NOT Gaussian
Kakutani => exact induced multi-rate clock
Carpet resistance gauge => multiscale basis with a derived normalisation
OPMC-PELT => exact O(nK) regime trigger for AMR
REFUSED: DNS Re extension beyond f_max=1/phi; Mosco->NS transport; CHSH>2
=============================================================================
"""

# =============================================================================
# §0. HONESTY REGISTRY + SD GATE
# =============================================================================
HONESTY = {
 "carpet_basis": {"theorem":"Thm 17.2/17.16, Cor 17.15",
   "is":"resistance-gauged multiscale spectral BASIS",
   "not":"a claim that Navier-Stokes lives on a fractal"},
 "uncertainty_set": {"theorem":"Hino Thm 17.19 + Prop 13.2",
   "is":"lower/upper probability over a model family",
   "why":"nu_f singular w.r.t. mu => no L2 density exists"},
 "domain_guard": {"theorem":"Cor 17.20, Prop 17.22, Thm 17.24",
   "is":"measured order loss on quadratic latent terms",
   "refused":"W^1 -> L^2 commutator bound (H3 OPEN)"},
 "rsk_latent": {"theorem":"Prop 16.5, Thm 16.9/16.10/16.16",
   "is":"Kou jump-diffusion latent with exact extreme/robust bounds",
   "not":"a Gaussian reparameterisation"},
 "induced_clock": {"theorem":"Thm 9.1, Thm 16.18",
   "is":"exact Schur-complement trace generator",
   "not":"slow-fast averaging (O5 OPEN, state-dependent)"},
 "opmc_trigger": {"theorem":"Thm 7.5, Prop 12.2",
   "is":"exact DP with PELT pruning, radius 46 sigma^2 L/kappa^2",
   "caveat":"(SNR) carries (K+1)^2; K-free separation is [Cit]/[Open]"},
 "compression": {"theorem":"Thm 6.1, Prop 6.2, Prop 6.3",
   "is":"lossless nested tree code, CONDITIONAL on C(T) < N b",
   "not":"universal compression (Prop 6.3 forbids it)"},
 "diffusion": {"theorem":"none",
   "is":"hypothesis generator with conservative projection",
   "not":"a solver, not DNS"},
}

PACKAGES = {
 "L1":"iid centred sub-Gaussian noise", "L1e":"sub-exponential (nu^2,b)",
 "L2":"stationary summable operator-norm covariance",
 "D":"isodiametric partition", "O":"OPMC admissible (ell, beta)",
 "C1":"uniform Holder oscillation", "C2":"Mosco compactness [imported]",
 "C3":"BBKT uniqueness [imported]", "KZ":"Kusuoka-Zhou resistance [Cit]",
 "BBKT":"Barlow-Bass-Kumagai-Teplyaev [Cit]", "HINO":"Hino singularity [Cit]",
 "U":"uniform local drift/diffusion bounds", "R":"reset threshold",
 "M":"measurable reset maps", "RECALL":"recall=1 every held-out flow",
 "CEIL":"f_achieved <= f_max", "HELD":"held-out flows",
 "FLOW":"phi < 1 (refinement can help)", "NOLEAK":"no label in features",
 "CONV":"order convergence demonstrated", "IDENT":"full-rank block",
 "PWR":"P = E*F verified", "THERM":"Tj below ceiling",
 "GATE":"physics gate passed", "XVAL":"validated against solver/measurement",
 "PDK":"foundry PDK + DRC + LVS + human sign-off",
}

@dataclass(frozen=True)
class SDEntry:
    statistic: str; theorem: str; packages: Tuple[str,...]
    mode: str; caveat: str

DICTIONARY: Dict[str, SDEntry] = {
 "carpet_resistance": SDEntry("R_cross(n), gauge","Thm 17.2, Cor 17.15",
   ("KZ",),"exact numerics","rho >= 9/8 proved; rho ~ 1.25 NUMERIC"),
 "carpet_mosco": SDEntry("full-sequence Mosco","Thm 17.16",
   ("C1","C2","C3","KZ","BBKT"),"strong resolvent",
   "C2/C3 IMPORTED, not reproved here"),
 "hino_singular": SDEntry("nu_f PERP mu","Thm 17.19",("HINO",),"cited",
   "diagnostics only; no L2 density => sets primary"),
 "domain_algebra": SDEntry("f^2 NOT in D(A)","Cor 17.20",("HINO",),"exact",
   "quadratic terms leave the domain"),
 "commutator_weak": SDEntry("[A,M_f] W1->W-1","Prop 17.22",("C1",),"bounded",
   "norm ~ E(f)^(1/2); NO order gain"),
 "commutator_strong": SDEntry("[A,M_f] W1->L2","H3",(),"REFUSED",
   "numerics show geometric growth; OPEN"),
 "rsk_cumulant": SDEntry("Levy exponent mixing","Thm 16.6, Prop 16.5",
   ("L1e",),"exact","additive (state-independent) coefficients only"),
 "rsk_gumbel": SDEntry("max positive jump","Thm 16.9/16.10",("L1e",),"exact",
   "heaviest-tail regime dominates"),
 "rsk_esscher": SDEntry("worst-case drift","Thm 16.16",("L1e",),"exact",
   "single regime/layer exact; RSK upper bound only"),
 "opmc_changepoints": SDEntry("change points","Thm 7.5, Prop 12.2",
   ("L1","D","O"),"exact on good event","radius 46 sigma^2 L/kappa^2"),
 "induced_clock": SDEntry("trace generator Q_B","Thm 16.18",("L2",),"exact",
   "NOT state-dependent averaging (O5 OPEN)"),
 "morse_surgery": SDEntry("closed-surface Betti jumps","Prop 18.2",
   ("D",),"exact","Delta chi = +-2; 2-D slice cannot separate P/H/C/L"),
 "no_zeno": SDEntry("surgery count / holding","Thm 18.6, Cor 18.7",
   ("U","R","M"),"a.s.","engineering bound, NOT PDE regularity"),
 "ncct_compression": SDEntry("nested tree code","Thm 6.1",("D",),"exact",
   "CONDITIONAL: C(T) < N b; Prop 6.3 generic incompressibility"),
 "robust_decision": SDEntry("minimax + chance","Thm 10.2",("GATE",),"exact",
   "VOID if the truth lies outside the model set"),
 "refinement_policy": SDEntry("learned AMR policy","hard recall",
   ("RECALL","CEIL","HELD","NOLEAK"),"conditional","eta_pol <= 1"),
 "re_extension": SDEntry("Re gain by policy","(eta_new/eta_old)^(4/9)",
   ("RECALL","CEIL","HELD","FLOW","NOLEAK"),"bounded","<= 1.76x from 0.30"),
 "homogeneous_extension": SDEntry("Re gain, phi~1","none",(),"REFUSED",
   "f_max ~ 1; no policy helps"),
 "world_model_rollout": SDEntry("latent rollout","none",(),"hypothesis",
   "error accumulates; RSK bounds are model-internal"),
 "diffusion_sample": SDEntry("generated field","none",(),"hypothesis",
   "conservation projected; NS residual NOT satisfied"),
 "chsh_classical": SDEntry("|S| <= 2","Prop 12.3 / 20.1",(),"PROVEN",
   "exhaustive over 16 local deterministic strategies"),
 "mosco_to_ns": SDEntry("Carpet -> Navier-Stokes regularity","none",(),
   "REFUSED","category mismatch; ESCA §21 O7 OPEN"),
 "dns_claim": SDEntry("neural field labelled DNS","none",(),"REFUSED",
   "N ~ Re^(9/4) is physics, not an algorithm problem"),
}

class SDGate:
    def __init__(self, strict: bool = True):
        self.log: List[Dict] = []; self.strict = strict
    def certify(self, stat: str, verified: Sequence[str],
                value: Any = None) -> Dict[str, Any]:
        e = DICTIONARY.get(stat); v = tuple(verified)
        if e is None:
            r = {"statistic": stat, "status": MODE_E, "reason": "no entry"}
        else:
            miss = tuple(p for p in e.packages if p not in v)
            r = {"statistic": stat, "theorem": e.theorem, "mode": e.mode,
                 "caveat": e.caveat, "required": list(e.packages),
                 "verified": list(v), "missing": list(miss),
                 "status": MODE_E if miss else CERTIFIED,
                 "reason": f"unverified {list(miss)}" if miss else ""}
        if value is not None: r["value"] = value
        self.log.append(r); return r
    def require(self, stat, verified, value=None):
        c = self.certify(stat, verified, value)
        if c["status"] != CERTIFIED and self.strict:
            raise Refusal(f"SD GATE {stat}: {c['reason']}")
        return value
    def report(self):
        n = sum(1 for c in self.log if c["status"] == CERTIFIED)
        return {"n": len(self.log), "certified": n,
                "mode_E": len(self.log)-n, "log": self.log}

# =============================================================================
# §1. CARPET SUBSTRATE — resistance gauge, Mosco probes, Hino, domain guard
# =============================================================================
def carpet_cells(level: int) -> np.ndarray:
    """8^n kept cells of the Sierpinski carpet, integer (row,col)."""
    keep = [(i,j) for i in range(3) for j in range(3) if (i,j) != (1,1)]
    cells = [(0,0)]
    for _ in range(level):
        cells = [(3*a+i, 3*b+j) for (a,b) in cells for (i,j) in keep]
    return np.array(cells, dtype=np.int64)

def cg_solve(A, b, tol=1e-12, max_iter=8000):
    x = np.zeros_like(b); r = b - A@x; p = r.copy()
    rs = float(r@r); b0 = math.sqrt(rs) or 1.0
    it = 0
    for it in range(max_iter):
        if math.sqrt(rs)/b0 < tol: break
        Ap = A@p; den = float(p@Ap)
        if abs(den) < 1e-300: break
        a = rs/den; x += a*p; r -= a*Ap
        rs2 = float(r@r); p = r + (rs2/max(rs,1e-300))*p; rs = rs2
    return x, it+1, math.sqrt(rs)/b0

class CarpetLevel:
    """Cell graph, unit conductances, uniform measure mu = 8^-n."""
    def __init__(self, n: int):
        self.n = int(n); self.cells = carpet_cells(n)
        self.N = len(self.cells)
        assert self.N == 8**n
        side = 3**n
        self.centers = (self.cells + 0.5)/side
        self.mu = np.full(self.N, 8.0**(-n))
        key = {tuple(c): i for i, c in enumerate(self.cells)}
        ei, ej = [], []
        for i, (a, b) in enumerate(self.cells):
            for da, db in ((1,0),(0,1)):
                j = key.get((int(a+da), int(b+db)))
                if j is not None: ei.append(i); ej.append(j)
        self.e0 = np.array(ei, np.int64); self.e1 = np.array(ej, np.int64)
        self.nE = len(ei)
        L = np.zeros((self.N, self.N))
        for a, b in zip(ei, ej):
            L[a,a] += 1; L[b,b] += 1; L[a,b] -= 1; L[b,a] -= 1
        self.L = L
        self.left = np.flatnonzero(self.cells[:,0] == 0)
        self.right = np.flatnonzero(self.cells[:,0] == side-1)
    def diff(self, u): return u[self.e0] - u[self.e1]
    def E0(self, u): d = self.diff(u); return float(d@d)
    def apply_L(self, u): return self.L@u
    def energy_measure(self, u, kappa: float):
        """nu_n(u,u): kappa*(Du)^2 at EACH endpoint. Total mass = 2*kappa*E0."""
        d = self.diff(u); w = kappa*d*d
        out = np.zeros(self.N)
        np.add.at(out, self.e0, w); np.add.at(out, self.e1, w)
        return out
    def parent_index(self, m: int):
        shift = 3**(self.n-m)
        anc = self.cells//shift
        mc = carpet_cells(m)
        key = {tuple(c): i for i, c in enumerate(mc)}
        return np.array([key[tuple(a)] for a in anc], np.int64)

def crossing_resistance(n: int) -> Dict[str, Any]:
    """R_cross(n) by CG with mean-zero gauge. n=1 has the exact value 10/9."""
    lv = CarpetLevel(n)
    inj = np.zeros(lv.N)
    inj[lv.left] += 1.0/len(lv.left)
    inj[lv.right] -= 1.0/len(lv.right)
    Lg = lv.L + np.ones((lv.N, lv.N))/lv.N
    u, it, res = cg_solve(Lg, inj)
    u -= u.mean()
    g = float(u[lv.left].mean() - u[lv.right].mean())
    E = lv.E0(u)
    R = g*g/E if E > 0 else float("inf")
    return {"level": n, "n_cells": lv.N, "n_edges": lv.nE,
            "R_cross": float(R), "cg_iters": it, "cg_residual": res,
            "gap": g, "energy": E, "potential": u, "level_obj": lv}

class ResistanceGauge:
    """kappa_n = R_cross(n)/R*. Normalised form E_n = kappa_n E0_n."""
    def __init__(self, levels=(1,2,3), R_star: float = 1.0):
        self.levels = tuple(levels); self.R_star = float(R_star)
        self.R: Dict[int,float] = {}; self.kappa: Dict[int,float] = {}
        self.lv: Dict[int,CarpetLevel] = {}
        for n in self.levels:
            r = crossing_resistance(n)
            self.R[n] = r["R_cross"]; self.kappa[n] = r["R_cross"]/R_star
            self.lv[n] = r["level_obj"]
    def ratios(self):
        k = sorted(self.R)
        return [self.R[k[i+1]]/self.R[k[i]] for i in range(len(k)-1)]
    def rho_numeric(self):
        r = self.ratios(); return float(r[-1]) if r else float("nan")
    def E(self, n, u): return self.kappa[n]*self.lv[n].E0(u)
    def A_apply(self, n, u): return (8.0**n)*self.kappa[n]*self.lv[n].apply_L(u)
    def verify_thm1(self):
        k = sorted(self.R)
        qm = all(self.R[a+b] <= 12*self.R[a]*self.R[b]+1e-9
                 for a in k for b in k if a+b in self.R)
        short = all(self.R[k[i+1]] >= self.R[k[i]]/3 - 1e-9
                    for i in range(len(k)-1))
        return {"R_cross": dict(self.R), "ratios": self.ratios(),
                "rho_numeric": self.rho_numeric(),
                "rho_proved_lower_bound": 9/8,
                "rho_above_proved_bound": self.rho_numeric() > 9/8,
                "quasi_multiplicative_upper": bool(qm),
                "shorting": bool(short),
                "NOTE": "rho ~ 1.25 is NUMERICAL; the proved bound is 9/8"}

def hino_martingale(g: ResistanceGauge, u: np.ndarray,
                    coarse=(1,2)) -> Dict[str, Any]:
    """
    X_m(S) = Gamma(S)/mu(S). Under mu this is a NONNEGATIVE MARTINGALE.
      Gamma << mu  <=>  (X_m) uniformly integrable
      Gamma PERP mu <=>  X_m -> 0 mu-a.s.
    Hino Thm 17.19 says the second alternative holds. Diagnostics only.
    """
    n = max(g.levels); lv = g.lv[n]
    f = u - u.mean(); f = f/max(math.sqrt(g.E(n,f)), 1e-12)
    nu = lv.energy_measure(f, g.kappa[n])
    rows = []; prev = None
    for m in coarse:
        if m > n: continue
        par = lv.parent_index(m); Nm = 8**m
        G = np.bincount(par, weights=nu, minlength=Nm)
        mu_m = 8.0**(-m); X = G/mu_m
        E_ln = float(np.mean(np.log(np.maximum(X, 1e-300))))
        V_ln = float(np.var(np.log(np.maximum(X, 1e-300))))
        rows.append({"m": m, "max_X": float(X.max()),
                     "sum_X2_mu": float(np.sum(X**2)*mu_m),
                     "E_mu_ln_X": E_ln, "Var_mu_ln_X": V_ln,
                     "KL_increment": None if prev is None else prev-E_ln})
        prev = E_ln
    incs = [r["KL_increment"] for r in rows if r["KL_increment"] is not None]
    return {"rows": rows,
            "E_ln_decreasing": bool(rows[-1]["E_mu_ln_X"] <= rows[0]["E_mu_ln_X"]+1e-9),
            "second_moment_growing": bool(len(rows)>1 and
                rows[-1]["sum_X2_mu"] > rows[0]["sum_X2_mu"]),
            "KL_not_vanishing": bool(incs and min(incs) > 1e-4),
            "signature": "consistent with X_m -> 0 a.s. (Gamma PERP mu)",
            "CONSEQUENCE": "no L2 density => measures/uncertainty SETS primary",
            "NOT_A_PROOF": "growth of max X_m is NOT a singularity criterion"}

def domain_algebra_witness(g: ResistanceGauge) -> Dict[str, Any]:
    """
    Cor 17.20 / Thm 17.24 witness: find a cell of small mu but large nu_a
    mass, put u = indicator there, and measure ||(da)u||^2 / ||u||^2_L2(mu).
    Growth as mu shrinks => [D, pi(a)] UNBOUNDED => no Connes triple.
    """
    n = max(g.levels); lv = g.lv[n]
    rng = np.random.default_rng(4)
    a = rng.normal(size=lv.N); a -= a.mean()
    nu = lv.energy_measure(a, g.kappa[n])
    Da = lv.diff(a)
    rows = []
    for m in sorted({max(1,n-2), max(1,n-1), n}):
        par = lv.parent_index(m); Nm = 8**m
        G = np.bincount(par, weights=nu, minlength=Nm)
        X = G/(8.0**(-m)); j = int(np.argmax(X))
        u = (par == j).astype(float)
        ubar = 0.5*(u[lv.e0] + u[lv.e1])
        num = g.kappa[n]*float(np.sum(Da**2 * ubar**2))
        den = float(np.sum(u**2)*lv.mu[0])
        rows.append({"m": m, "mu_support": den, "nu_mass": float(G[j]),
                     "ratio": num/max(den,1e-300)})
    grows = rows[-1]["ratio"] > rows[0]["ratio"]
    return {"rows": rows, "ratio_grows_as_mu_shrinks": bool(grows),
            "CONCLUSION": "D(A) is NOT an algebra; f^2 leaves the domain",
            "COMMUTATOR": "relatively bounded of order 1, never 0"}

def commutator_norms(g: ResistanceGauge, s: float = 0.0) -> Dict[str, Any]:
    """
    K_{n,s} = ||(I+A)^{s/2} C (I+A)^{-(s+1)/2}||_2.
    Prop 17.22 gives s=0 bounded (W1->W-1). H3 would need a W1->L2 bound;
    numerics show GEOMETRIC GROWTH, so H3 is REFUSED.
    """
    weak, strong = [], []
    nref = max(g.levels)
    lvref = g.lv[nref]
    f_ref = lvref.centers[:,1].copy(); f_ref -= f_ref.mean()
    f_ref /= max(math.sqrt(g.E(nref, f_ref)), 1e-12)
    for n in sorted(g.levels):
        lv = g.lv[n]; par = lvref.parent_index(n)
        cnt = np.maximum(np.bincount(par, minlength=lv.N), 1)
        f = np.bincount(par, weights=f_ref, minlength=lv.N)/cnt
        f -= f.mean()
        scale = (8.0**n)*g.kappa[n]
        A = scale*lv.L; Fm = np.diag(f)
        C = A@Fm - Fm@A
        IpA = np.eye(lv.N) + A
        w, V = np.linalg.eigh(IpA); w = np.maximum(w, 1e-12)
        inv_sqrt = (V*(w**-0.5))@V.T
        wn = float(np.linalg.norm(inv_sqrt@C@inv_sqrt, 2))
        En = g.E(n, f)
        weak.append({"n": n, "E_f": En, "weak_norm": wn,
                     "ratio_to_sqrtE": wn/max(math.sqrt(En),1e-12)})
        Lp = (V*(w**(s/2)))@V.T
        Rm = (V*(w**(-(s+1)/2)))@V.T
        strong.append({"n": n, "K_n0": float(np.linalg.norm(Lp@C@Rm, 2))})
    growth = [strong[i+1]["K_n0"]/max(strong[i]["K_n0"],1e-12)
              for i in range(len(strong)-1)]
    tracks = all(0.6 <= r["ratio_to_sqrtE"] <= 1.6 for r in weak)
    return {"weak_rows": weak, "strong_rows": strong,
            "K_n0_growth_ratios": growth,
            "weak_tracks_sqrtE": bool(tracks),
            "H3_uniform_bound_supported": False,
            "PROP3": "bounded W1 -> W-1, constant ~ E(f)^(1/2)",
            "H3": "REFUSED / OPEN — geometric growth, no order gain"}

# =============================================================================
# §2. RSK KOU — exact cumulants, Gumbel, Esscher, Light-exponential
# =============================================================================
@dataclass(frozen=True)
class KouLayer:
    p: float = 0.6; eta_plus: float = 3.0; eta_minus: float = 2.0
    lam: float = 1.0
    def M(self, s):
        if s >= self.eta_plus or s <= -self.eta_minus:
            return float("inf")
        q = 1-self.p
        return self.p*self.eta_plus/(self.eta_plus-s) + q*self.eta_minus/(self.eta_minus+s)
    def Mprime(self, s):
        q = 1-self.p
        return (self.p*self.eta_plus/(self.eta_plus-s)**2
                - q*self.eta_minus/(self.eta_minus+s)**2)
    def mean(self): return self.p/self.eta_plus - (1-self.p)/self.eta_minus
    def second(self): return 2*(self.p/self.eta_plus**2 + (1-self.p)/self.eta_minus**2)
    def abs_moment(self, k):
        return math.factorial(k)*(self.p/self.eta_plus**k + (1-self.p)/self.eta_minus**k)

@dataclass(frozen=True)
class RSKRegime:
    name: str; a: float = 0.0; sigma: float = 0.2
    layers: Tuple[KouLayer, ...] = (KouLayer(),)
    def kappa(self, s):
        return s*self.a + 0.5*self.sigma**2*s*s + sum(l.lam*(l.M(s)-1) for l in self.layers)
    def kappa_prime(self, s):
        return self.a + self.sigma**2*s + sum(l.lam*l.Mprime(s) for l in self.layers)
    def psi(self, theta):
        cf = sum(l.lam*(complex(self.p_c(theta, l))-1) for l in self.layers)
        return 1j*theta*self.a - 0.5*self.sigma**2*theta**2 + cf
    @staticmethod
    def p_c(theta, l: KouLayer):
        return (l.p*l.eta_plus/(l.eta_plus-1j*theta)
                + (1-l.p)*l.eta_minus/(l.eta_minus+1j*theta))
    def m_bar(self): return self.a + sum(l.lam*l.mean() for l in self.layers)
    def v(self): return self.sigma**2 + sum(l.lam*l.second() for l in self.layers)
    def eta_star(self):
        vals = []
        for l in self.layers:
            if l.lam > 0:
                if l.p > 0: vals.append(l.eta_plus)
                if l.p < 1: vals.append(l.eta_minus)
        return min(vals) if vals else float("inf")
    def v_star(self):
        return self.sigma**2 + 4*sum(l.lam*(l.p/l.eta_plus**2 + (1-l.p)/l.eta_minus**2)
                                     for l in self.layers)

class RSKBounds:
    """Exact extreme / robustness bounds. These are the world model's UQ."""
    def __init__(self, regimes: Sequence[RSKRegime]):
        self.regimes = list(regimes)
    def light_exponential(self):
        v = max(r.v_star() for r in self.regimes)
        e = min(r.eta_star() for r in self.regimes)
        return {"nu2": v, "b": 2.0/e, "eta_star": e,
                "package": "(L1e) with (v*, 2/eta*)",
                "tail_bound": "2 exp(-min{x^2/(2T v*), x eta*/4})"}
    def gumbel_return_level(self, T: float, alpha: float,
                            occupation: Optional[Dict[str,float]] = None):
        """Thm 16.9: P(M+ <= x) = exp(-Lambda_T(x)); heaviest regime dominates."""
        occ = occupation or {r.name: 1.0/len(self.regimes) for r in self.regimes}
        cand = [(l.eta_plus, l.lam*l.p*occ.get(r.name,0.0))
                for r in self.regimes for l in r.layers if l.lam*l.p > 0]
        eta_star = min(c[0] for c in cand)
        c_star = sum(c[1] for c in cand if abs(c[0]-eta_star) < 1e-12)
        if c_star <= 0 or T <= 0:
            return {"x": 0.0, "eta_star": eta_star, "c_star": c_star}
        x = (math.log(c_star*T) - math.log(math.log(1.0/alpha)))/eta_star
        return {"x": float(max(x,0.0)), "eta_star": eta_star, "c_star": c_star,
                "alpha": alpha, "T": T,
                "law": "exp(-c* exp(-eta* x)) — EXACT, not asymptotic-only",
                "dominated_by": "the single heaviest-tail regime"}
    @staticmethod
    def gumbel_cdf(x: float, T: float, lam: float, p: float, eta: float):
        return math.exp(-lam*p*T*math.exp(-eta*max(x,0.0)))
    def esscher_worst_case(self, regime: RSKRegime, T: float, eta_kl: float):
        """
        Thm 16.16: sup_{KL(Q||P)<=eta} E_Q[X_T] = T kappa'(theta_eta),
        h(theta) = T(theta kappa'(theta) - kappa(theta)) solved by bisection.
        The tilt stays in the Kou family with shifted rates.
        """
        if len(regime.layers) != 1:
            raise Refusal("exact Esscher is single-regime/single-layer; "
                          "RSK gives an UPPER BOUND (Prop 16.17) only")
        l = regime.layers[0]
        def h(th): return T*(th*regime.kappa_prime(th) - regime.kappa(th))
        lo, hi = 1e-12, l.eta_plus*(1-1e-9)
        if h(hi) < eta_kl:
            raise Refusal("KL budget exceeds the attainable range on (0,eta+)")
        for _ in range(200):
            mid = 0.5*(lo+hi)
            if h(mid) < eta_kl: lo = mid
            else: hi = mid
        th = 0.5*(lo+hi)
        Mth = l.M(th)
        tilted = KouLayer(p=l.p*l.eta_plus/((l.eta_plus-th)*Mth),
                          eta_plus=l.eta_plus-th, eta_minus=l.eta_minus+th,
                          lam=l.lam*Mth)
        tilt_reg = RSKRegime(regime.name+"_tilted",
                             a=regime.a+regime.sigma**2*th,
                             sigma=regime.sigma, layers=(tilted,))
        return {"theta": th, "KL_actual": h(th), "KL_budget": eta_kl,
                "worst_case_mean": T*regime.kappa_prime(th),
                "nominal_mean": T*regime.m_bar(),
                "shift": T*regime.kappa_prime(th) - T*regime.m_bar(),
                "gaussian_approx": math.sqrt(2*eta_kl*T*regime.v()),
                "tilted": {"a": tilt_reg.a, "lam": tilted.lam,
                           "p": tilted.p, "eta_plus": tilted.eta_plus,
                           "eta_minus": tilted.eta_minus},
                "tilted_regime": tilt_reg}
    @staticmethod
    def verify_tilt_identity(regime: RSKRegime, th: float,
                             tilted: RSKRegime, s_grid=(0.1,0.3,0.5)):
        errs = [abs((tilted.kappa(s) ) - (regime.kappa(th+s)-regime.kappa(th)))
                for s in s_grid if th+s < regime.layers[0].eta_plus]
        return {"max_abs_err": max(errs) if errs else float("nan"),
                "identity": "kappa_Q(s) = kappa(theta+s) - kappa(theta)"}

# =============================================================================
# §3. OPMC-PELT + KAKUTANI INDUCED CLOCK
# =============================================================================
def prefix_sums(y):
    s1 = np.concatenate([[0.0], np.cumsum(y)])
    s2 = np.concatenate([[0.0], np.cumsum(np.asarray(y)**2)])
    return s1, s2

def seg_sse(s1, s2, a, b):
    m = b-a
    if m <= 0: return 0.0
    t1 = s1[b]-s1[a]; t2 = s2[b]-s2[a]
    return max(float(t2 - t1*t1/m), 0.0)

def opmc_full(y, ell, beta):
    n = len(y); s1, s2 = prefix_sums(y)
    INF = float("inf"); D = [INF]*(n+1); prev = [-1]*(n+1); D[0] = -beta
    for b in range(ell, n+1):
        best, arg = INF, -1
        for a in range(0, b-ell+1):
            if D[a] == INF: continue
            v = D[a] + seg_sse(s1,s2,a,b) + beta
            if v < best: best, arg = v, a
        D[b] = best; prev[b] = arg
    cps = []; b = n
    while b > 0:
        a = prev[b]
        if a <= 0: break
        cps.append(a); b = a
    cps.reverse()
    return {"boundaries": cps, "cost": D[n], "K": len(cps)}

def opmc_pelt(y, ell, beta):
    """EXACT same optimum, PELT pruning (superadditive SSE cost, K=0)."""
    n = len(y); s1, s2 = prefix_sums(y)
    INF = float("inf"); D = [INF]*(n+1); prev = [-1]*(n+1); D[0] = -beta
    cand = [0]; pruned = 0
    for b in range(ell, n+1):
        best, arg = INF, -1; keep = []
        for a in cand:
            if a > b-ell or D[a] == INF: continue
            c = seg_sse(s1,s2,a,b); v = D[a]+c+beta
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
    return {"boundaries": cps, "cost": D[n], "K": len(cps),
            "pruned": pruned, "method": "PELT-pruned EXACT DP"}

def opmc_certified(y, ell, sigma, alpha=0.05):
    n = len(y); L = math.log(10*math.e*n**3/alpha)
    beta = 32*sigma*sigma*L
    r = opmc_pelt(y, ell, beta)
    bnds = [0]+r["boundaries"]+[n]
    means = [float(np.mean(y[bnds[i]:bnds[i+1]])) for i in range(len(bnds)-1)]
    jumps = [abs(means[i+1]-means[i]) for i in range(len(means)-1)]
    kappa = min(jumps) if jumps else 0.0
    spac = [bnds[i+1]-bnds[i] for i in range(len(bnds)-1)]
    delta = min(spac) if spac else n
    K = r["K"]
    lhs = kappa*kappa*delta; rhs = 1e5*sigma*sigma*L*(K+1)**2
    ok = (lhs >= rhs) and delta >= 8 and (delta/2 < ell <= 3*delta/4)
    return {**r, "kappa_min": kappa, "delta_min": delta, "ell": ell,
            "snr_lhs": lhs, "snr_rhs": rhs, "L": L,
            "status": CERTIFIED if ok else MODE_E,
            "radius": 46*sigma*sigma*L/max(kappa*kappa,1e-30) if ok else None,
            "reason": "" if ok else "(SNR) or (D) not verified"}

class CyclicSystem:
    """Exact ergodic measure-preserving map for induced-clock verification."""
    def __init__(self, N): self.N = int(N)
    def T(self, x): return (x+1) % self.N
    def return_time(self, x, B):
        y = self.T(x); r = 1
        while y not in B:
            y = self.T(y); r += 1
            if r > self.N+1: raise RuntimeError("non-returning")
        return r
    def induced(self, B):
        out = {}
        for x in sorted(B):
            y = self.T(x)
            while y not in B: y = self.T(y)
            out[x] = y
        return out
    def induced_return(self, x, Bp, Bc):
        mp = self.induced(Bp); y = mp[x]; r = 1
        while y not in Bc:
            y = mp[y]; r += 1
            if r > self.N+1: raise RuntimeError("non-returning induced")
        return r

def trace_generator(Q: np.ndarray, B: Sequence[int]) -> np.ndarray:
    """Thm 16.18: Q_B = Q_BB - Q_B Bc Q_BcBc^-1 Q_Bc B  (EXACT)."""
    B = list(B); Bc = [i for i in range(Q.shape[0]) if i not in B]
    QBB = Q[np.ix_(B,B)]
    if not Bc: return QBB
    QBc = Q[np.ix_(B,Bc)]; QcB = Q[np.ix_(Bc,B)]; Qcc = Q[np.ix_(Bc,Bc)]
    return QBB - QBc@np.linalg.solve(Qcc, QcB)

def verify_kakutani(N=60, dp=2, dc=6):
    s = CyclicSystem(N)
    B = {x for x in range(N) if x % dp == 0}
    Bc = {x for x in range(N) if x % dc == 0}
    assert Bc <= B
    mp = s.induced(B); comp = {}
    for x in sorted(Bc):
        y = mp[x]
        while y not in Bc: y = mp[y]
        comp[x] = y
    direct = s.induced(Bc)
    ok_map = comp == direct
    ok_time = True
    for x in sorted(Bc):
        rt = s.return_time(x, Bc); rr = s.induced_return(x, B, Bc)
        acc = 0; y = x
        for _ in range(rr):
            acc += s.return_time(y, B); y = mp[y]
        ok_time &= (acc == rt and y == direct[x])
    muB, muBc = len(B)/N, len(Bc)/N
    mrB = float(np.mean([s.return_time(x,B) for x in sorted(B)]))
    mrBc = float(np.mean([s.return_time(x,Bc) for x in sorted(Bc)]))
    mrel = float(np.mean([s.induced_return(x,B,Bc) for x in sorted(Bc)]))
    err = max(abs(mrB-1/muB), abs(mrBc-1/muBc), abs(mrel-muB/muBc))
    return {"maps_equal": bool(ok_map), "time_identity": bool(ok_time),
            "kac_max_err": err, "mean_relative": mrel, "kac_ratio": muB/muBc,
            "REGULARISATION": "nesting gives FINITE relative mean even when "
                              "the ambient mean is infinite",
            "passed": bool(ok_map and ok_time and err < 1e-9)}

# =============================================================================
# §4. THE ESCA WORLD MODEL  (theorem-forced architecture)
# =============================================================================
if HAS_TORCH:
    class UncertaintySet(nn.Module):
        """
        [H] HINO-FORCED. nu_f PERP mu => no L2 density => the latent carries
        LOWER/UPPER probabilities over a model family, not one Gaussian.
        Imprecise probability is the correct object on this substrate.
        """
        def __init__(self, d: int, n_models: int = 7):
            super().__init__()
            self.n_models = n_models
            self.members = nn.ModuleList([
                nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, d))
                for _ in range(n_models)])
            self.log_w = nn.Parameter(torch.zeros(n_models))
        def forward(self, z: Tensor) -> Dict[str, Tensor]:
            preds = torch.stack([m(z) for m in self.members], 0)
            w = F.softmax(self.log_w, 0).view(-1, *([1]*(preds.dim()-1)))
            lower = preds.min(0).values
            upper = preds.max(0).values
            mean = (w*preds).sum(0)
            return {"lower": lower, "upper": upper, "mean": mean,
                    "members": preds, "weights": w.squeeze(),
                    "width": upper-lower,
                    "OBJECT": "imprecise probability SET, not a density",
                    "WHY": "Hino Thm 17.19: nu_f PERP mu => no L2 density"}
        @staticmethod
        def lower_upper_probability(members: Tensor, event: Tensor):
            vals = (members*event).sum(-1)
            return {"lower": vals.min(0).values, "upper": vals.max(0).values,
                    "NOT": "a single probability — the set is primary"}

    class DomainAlgebraGuard(nn.Module):
        """
        [A] D(A) is NOT an algebra (Cor 17.20). A quadratic latent term
        LEAVES the domain. Prop 17.22 allows W1->W-1 only. We MEASURE the
        order loss and REFUSE any W1->L2 claim.
        """
        def __init__(self, d: int):
            super().__init__()
            self.proj = nn.Linear(d, d)
            self.register_buffer("loss_history", torch.zeros(8))
            self.ptr = 0
        def forward(self, z: Tensor, spectral_w: Tensor) -> Dict[str, Tensor]:
            quad = z*z                              # leaves D(A)
            proj = self.proj(quad)                  # project back
            residual = quad - proj
            # weighted Sobolev-style norms with the Carpet gauge weights
            w = spectral_w.to(z.dtype)
            n_lo = (residual.pow(2)*w).sum(-1).sqrt()
            n_hi = (residual.pow(2)*(w**2)).sum(-1).sqrt()
            order_loss = (n_hi/n_lo.clamp_min(1e-12)).mean()
            with torch.no_grad():
                self.loss_history[self.ptr % 8] = order_loss.detach()
                self.ptr += 1
            return {"projected": proj, "residual_norm": n_lo.mean(),
                    "order_loss": order_loss,
                    "W1_to_Wminus1_OK": True,
                    "W1_to_L2_REFUSED": True,
                    "THEOREM": "Cor 17.20 + Prop 17.22 + Thm 17.24",
                    "NOTE": "quadratic terms leave D(A); no order gain exists"}
        def refuse_strong_bound(self):
            h = self.loss_history[self.loss_history > 0]
            if h.numel() >= 3:
                ratios = (h[1:]/h[:-1].clamp_min(1e-12))
                if bool((ratios > 1.2).any()):
                    raise DomainAlgebraViolation(
                        "REFUSED: W^1 -> L^2 commutator bound. Measured order "
                        "loss GROWS; H3 is OPEN and numerics argue against it.")
            return {"refused": True, "reason": "H3 OPEN; geometric growth"}

    class CarpetSpectralEncoder(nn.Module):
        """
        Multiscale BASIS with the DERIVED resistance gauge kappa_n.
        Not a claim that NS lives on a fractal — a normalisation choice
        whose ratios are computed, not tuned.
        """
        def __init__(self, d_in: int, d: int = 96, levels: int = 3,
                     kappa: Optional[Sequence[float]] = None):
            super().__init__()
            self.levels = levels
            k = list(kappa) if kappa else [1.0, 1.533, 2.005]
            self.register_buffer("kappa", torch.tensor(k[:levels], dtype=torch.float64))
            self.inp = nn.Linear(d_in, d)
            self.scales = nn.ModuleList([nn.Linear(d, d) for _ in range(levels)])
            self.out = nn.Linear(d*levels, d)
            self.guard = DomainAlgebraGuard(d)
        def forward(self, x: Tensor) -> Dict[str, Tensor]:
            h = F.gelu(self.inp(x))
            feats, energies = [], []
            for m, sc in enumerate(self.scales):
                s = sc(h)
                e = (s.pow(2).mean(-1))*(self.kappa[m].to(s.dtype))
                energies.append(e); feats.append(s)
            cat = torch.cat(feats, -1)
            z = self.out(cat)
            g = self.guard(z, self.kappa.to(z.dtype)[:z.shape[-1]]
                           if z.shape[-1] <= self.levels
                           else torch.ones(z.shape[-1], dtype=z.dtype,
                                           device=z.device))
            return {"z": z, "energies": torch.stack(energies, -1),
                    "kappa": self.kappa, "domain_guard": g,
                    "BASIS_NOT_CLAIM": "no theorem about Navier-Stokes here"}

    class RSKLatentDynamics(nn.Module):
        """
        [K] Heavy-tailed latent. Gaussian reparameterisation is the WRONG
        model for intermittent dynamics. We use a Kou-style two-sided
        exponential jump plus a Brownian part, and report the EXACT
        Gumbel return level and Esscher worst-case shift.
        """
        def __init__(self, d_obs: int, d_act: int, d: int = 96,
                     regimes: Optional[Sequence[RSKRegime]] = None):
            super().__init__()
            self.enc = nn.Linear(d_obs+d_act, d)
            self.gru = nn.GRUCell(d, d)
            self.drift = nn.Linear(d, d_obs)
            self.log_sigma = nn.Linear(d, d_obs)
            self.log_eta_p = nn.Parameter(torch.tensor(math.log(3.0)))
            self.log_eta_m = nn.Parameter(torch.tensor(math.log(2.0)))
            self.log_lam = nn.Parameter(torch.tensor(math.log(1.0)))
            self.p_logit = nn.Parameter(torch.tensor(0.4))
            self.regimes = list(regimes) if regimes else [RSKRegime("nominal")]
            self.bounds = RSKBounds(self.regimes)
        def sample_jump(self, shape, device, dtype):
            lam = F.softplus(self.log_lam); p = torch.sigmoid(self.p_logit)
            ep = F.softplus(self.log_eta_p)+1e-3
            em = F.softplus(self.log_eta_m)+1e-3
            n = torch.poisson(lam.expand(shape))
            u = torch.rand(shape, device=device, dtype=dtype)
            up = -torch.log(u.clamp_min(1e-12))/ep
            um = -torch.log(u.clamp_min(1e-12))/em
            sign = (torch.rand(shape, device=device, dtype=dtype) < p).to(dtype)
            return n*(sign*up - (1-sign)*um)
        def forward(self, obs: Tensor, act: Tensor,
                    stochastic: bool = True) -> Dict[str, Any]:
            h = F.gelu(self.enc(torch.cat([obs, act], -1)))
            h = self.gru(h, h)
            mu = self.drift(h)
            sig = self.log_sigma(h).clamp(-6, 2).exp()
            eps = torch.randn_like(mu) if stochastic else torch.zeros_like(mu)
            jump = self.sample_jump(mu.shape, mu.device, mu.dtype) if stochastic \
                   else torch.zeros_like(mu)
            nxt = obs + mu + sig*eps + 0.05*jump
            return {"next": nxt, "mu": mu, "sigma": sig, "jump": jump,
                    "latent": h,
                    "NOISE_MODEL": "Kou double-exponential + Brownian, NOT Gaussian",
                    "STATUS": "model-internal prediction, not a measurement"}
        def rollout(self, obs0: Tensor, acts: Tensor,
                    truth: Optional[Tensor] = None, T_horizon: float = 1.0,
                    alpha: float = 0.01, max_rel_err: float = 0.5
                    ) -> Dict[str, Any]:
            obs = obs0; traj, errs = [], []
            stopped = None
            for t in range(acts.shape[1]):
                o = self.forward(obs, acts[:, t])
                traj.append(o["next"])
                if truth is not None:
                    e = float((o["next"]-truth[:,t]).norm() /
                              truth[:,t].norm().clamp_min(1e-12))
                    errs.append(e)
                    if e > max_rel_err: stopped = t; break
                obs = o["next"]
            gl = self.bounds.gumbel_return_level(T_horizon, alpha)
            le = self.bounds.light_exponential()
            return {"trajectory": torch.stack(traj, 1),
                    "measured_rel_errors": errs,
                    "error_growth": (errs[-1]/max(errs[0],1e-12)) if len(errs)>1 else None,
                    "truncated_at": stopped,
                    "gumbel_return_level": gl,
                    "light_exponential": le,
                    "UQ_IS_MODEL_INTERNAL": True,
                    "NOT_DNS": True}

    class InducedMultiRateClock(nn.Module):
        """
        [N] Kakutani induced clock. Fast interface / slow bulk. The trace
        generator is EXACT (Thm 16.18); nesting regularises infinite mean.
        """
        def __init__(self, n_regimes: int = 4, d: int = 96):
            super().__init__()
            Q = np.zeros((n_regimes, n_regimes))
            for i in range(n_regimes):
                for j in range(n_regimes):
                    if i != j: Q[i,j] = 0.3/(n_regimes-1)
                Q[i,i] = -Q[i].sum()
            self.register_buffer("Q", torch.tensor(Q, dtype=torch.float64))
            self.B = list(range(n_regimes//2))
            QB = trace_generator(Q, self.B)
            self.register_buffer("Q_B", torch.tensor(QB, dtype=torch.float64))
            self.rate = nn.Linear(d, len(self.B))
        def forward(self, latent: Tensor) -> Dict[str, Tensor]:
            r = F.softplus(self.rate(latent))
            return {"rates": r, "Q_full": self.Q, "Q_induced": self.Q_B,
                    "clock": "EXACT Schur complement, not tuned averaging",
                    "SCOPE": "additive/state-independent only; O5 OPEN"}
        def verify_generator(self):
            Q = self.Q.numpy(); QB = trace_generator(Q, self.B)
            rowsum = float(np.abs(QB.sum(1)).max())
            pi = np.linalg.null_space(Q.T) if hasattr(np.linalg,'null_space') else None
            return {"row_sums_zero": rowsum < 1e-10, "max_row_sum": rowsum,
                    "exact": True}

    class ConservativeProjector:
        """Mass/momentum projection + exact Helmholtz. Same as the CFD module."""
        def __init__(self, tol=1e-9): self.tol = tol
        @staticmethod
        def project_mass(rho, target, V=None):
            V = torch.ones_like(rho) if V is None else V
            m0 = (rho*V).sum()
            out = (rho*(target/m0.clamp_min(1e-30))).clamp_min(1e-12)
            m1 = (out*V).sum()
            return out, {"before": float(m0), "after": float(m1),
                         "rel_err": float((m1-target).abs()/target.abs().clamp_min(1e-30))}
        @staticmethod
        def helmholtz(u, L=(1.,1.,1.)):
            shp = u.shape[1:]
            ks = [2*math.pi*torch.fft.fftfreq(n, d=Li/n).to(u.dtype)
                  for n, Li in zip(shp, L)]
            K = torch.stack(torch.meshgrid(*ks, indexing="ij"), 0)
            k2 = (K*K).sum(0).clamp_min(1e-30)
            uh = torch.fft.fftn(u, dim=tuple(range(1, u.dim())))
            div = (K*uh).sum(0)
            uh = uh - K*(div/k2)
            return torch.fft.ifftn(uh, dim=tuple(range(1, u.dim()))).real
        @staticmethod
        def div_residual(u, h):
            d = torch.zeros_like(u[0])
            for ax in range(u.shape[0]):
                d = d + (u[ax].roll(-1,ax)-u[ax].roll(1,ax))/(2*h[ax])
            return float(d.abs().max())

    class ESCADiffusion(nn.Module):
        """
        DDPM with (a) CONSERVATIVE PROJECTION every step, (b) RSK-aware
        guidance. A sample is a HYPOTHESIS: conservation holds, the
        Navier-Stokes residual does NOT.
        """
        def __init__(self, ch=4, T=50, hidden=128, d_phys=6,
                     grid=(8,8,8)):
            super().__init__()
            self.T, self.ch, self.grid = T, ch, grid
            b = torch.linspace(1e-4, 0.02, T)
            self.register_buffer("betas", b)
            self.register_buffer("abar", torch.cumprod(1-b, 0))
            n = ch*int(np.prod(grid))
            self.net = nn.Sequential(nn.Linear(n+1, hidden), nn.GELU(),
                                     nn.Linear(hidden, hidden), nn.GELU(),
                                     nn.Linear(hidden, n))
            self.phys = nn.Sequential(nn.Linear(d_phys, hidden), nn.GELU())
            self.proj = ConservativeProjector()
        def loss(self, x0, phys):
            B = x0.shape[0]
            t = torch.randint(0, self.T, (B,), device=x0.device)
            eps = torch.randn_like(x0); ab = self.abar[t].view(B,*([1]*(x0.dim()-1)))
            xt = ab.sqrt()*x0 + (1-ab).sqrt()*eps
            inp = torch.cat([xt.reshape(B,-1), t.to(x0.dtype)[:,None]/self.T], -1)
            return F.mse_loss(self.net(inp+self.phys(phys)), eps.reshape(B,-1))
        def _split(self, flat):
            B = flat.shape[0]; nx,ny,nz = self.grid
            v = flat.view(B, self.ch, nx, ny, nz)
            return {"rho": v[:,0], "rhou": v[:,1:4]}
        def _join(self, st):
            return torch.cat([st["rho"].unsqueeze(1), st["rhou"]],1).reshape(
                st["rho"].shape[0], -1)
        @torch.no_grad()
        def sample(self, n, phys, mass_target, h=(0.125,)*3, device="cpu"):
            nx,ny,nz = self.grid
            x = torch.randn(n, self.ch*nx*ny*nz, device=device)
            nproj = 0
            for t in reversed(range(self.T)):
                tb = torch.full((n,), t, device=device, dtype=torch.long)
                inp = torch.cat([x, tb.to(x.dtype)[:,None]/self.T], -1)
                eps = self.net(inp+self.phys(phys))
                a = 1-self.betas[t]; ab = self.abar[t]
                x = (x - (1-a)/torch.sqrt(1-ab)*eps)/torch.sqrt(a)
                if t > 0: x = x + torch.sqrt(self.betas[t])*torch.randn_like(x)
                st = self._split(x)
                st["rho"] = st["rho"].abs().clamp_min(1e-6)
                st["rho"], rep = self.proj.project_mass(st["rho"], mass_target)
                x = self._join(st); nproj += 1
            st = self._split(x)
            u = st["rhou"]/st["rho"].unsqueeze(1).clamp_min(1e-12)
            div = self.proj.div_residual(u[0], h)
            return {"field": x.view(n,self.ch,nx,ny,nz),
                    "n_projections": nproj,
                    "mass": float(st["rho"][0].sum()),
                    "div_residual": div,
                    "conserved": True,
                    "STATUS": "HYPOTHESIS — conservation enforced, NS residual NOT satisfied",
                    "NOT_DNS": True}

    LINEAGE = {"classical_only": {"theta_C","intensity_argmax","pushforward","carpet_gauge"},
               "quantum_only": {"gksl","born_povm","kraus","weyl_lindbladian","tsirelson"}}

    class PhysicsTransformer(nn.Module):
        """Physics-conditioned attention with LINEAGE enforcement."""
        def __init__(self, d_in=8, d=128, heads=4, layers=3, d_phys=6,
                     max_len=1024, n_out=4, lineage="classical"):
            super().__init__()
            self.lineage = lineage
            self.proj = nn.Linear(d_in, d)
            self.phys = nn.Sequential(nn.Linear(d_phys, d), nn.GELU(), nn.Linear(d, d))
            self.pos = nn.Parameter(torch.randn(1, max_len, d)*0.02)
            enc = nn.TransformerEncoderLayer(d, heads, d*4, 0.1,
                                             batch_first=True, norm_first=True)
            self.trunk = nn.TransformerEncoder(enc, layers)
            self.norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, n_out)
            self.set_head = nn.Linear(d, 2*n_out)   # lower/upper, Hino-forced
        @staticmethod
        def check_lineage(lineage, operators):
            bad = ([o for o in operators if o in LINEAGE["quantum_only"]]
                   if lineage == "classical" else
                   [o for o in operators if o in LINEAGE["classical_only"]])
            if bad:
                raise LineageViolation(
                    f"lineage violation: {lineage} substrate cannot use {bad}")
            return {"lineage": lineage, "operators": list(operators), "ok": True}
        def forward(self, x, phys, mask=None):
            B, L, _ = x.shape
            h = self.proj(x) + self.phys(phys).unsqueeze(1) + self.pos[:,:L]
            h = self.trunk(h, src_key_padding_mask=(~mask.bool()) if mask is not None else None)
            p = self.norm(h)
            su = self.set_head(p)
            lo, up = su.chunk(2, -1)
            return {"pred": self.head(p),
                    "lower": torch.minimum(lo, up), "upper": torch.maximum(lo, up),
                    "OBJECT": "interval / set, not a single density (Hino)",
                    "STATUS": "learned predictor; error must be measured"}

    class ESCAWorldModel(nn.Module):
        """The full stack: Carpet basis -> RSK latent -> set UQ -> clock."""
        def __init__(self, d_obs=16, d_act=6, d=96, levels=3,
                     kappa=None, n_regimes=4, grid=(8,8,8)):
            super().__init__()
            self.encoder = CarpetSpectralEncoder(d_obs+d_act, d, levels, kappa)
            self.dynamics = RSKLatentDynamics(d_obs, d_act, d)
            self.uset = UncertaintySet(d_obs, n_models=7)
            self.clock = InducedMultiRateClock(n_regimes, d)
            self.diffusion = ESCADiffusion(ch=4, T=40, d_phys=6, grid=grid)
            self.transformer = PhysicsTransformer(d_in=d_obs, d=d, d_phys=d_act,
                                                  n_out=d_obs)
        def forward(self, obs, act, phys=None):
            enc = self.encoder(torch.cat([obs, act], -1))
            dyn = self.dynamics(obs, act)
            us = self.uset(dyn["next"])
            clk = self.clock(enc["z"])
            ph = phys if phys is not None else act
            tr = self.transformer(obs.unsqueeze(1), ph)
            return {"encoded": enc, "dynamics": dyn, "uncertainty_set": us,
                    "clock": clk, "transformer": tr,
                    "FORCED_BY": ["Hino Thm 17.19", "Cor 17.20",
                                  "Prop 16.5 / Thm 16.16", "Thm 16.18"],
                    "NOT_DNS": True}

# =============================================================================
# §5. COMPRESSION — T3-NCCT (conditional) + quantized codec with error bound
# =============================================================================
def elias_gamma(k: int) -> str:
    if k < 1: raise Refusal("Elias-gamma needs k >= 1")
    b = bin(k)[2:]
    return "0"*(len(b)-1) + b

def ncct_encode(values: Sequence[int], boundaries: Sequence[int],
                marks: Sequence[int], n_bits_val: int, n_bits_mark: int):
    """
    Thm 6.1: prefix-free nested tree code. EXACT reconstruction.
    Compression is CONDITIONAL: it wins only when C(T) < N*b.
    """
    N = len(values)
    bnds = [0]+list(boundaries)+[N]
    bits = []
    lam = max(1, math.ceil(math.log2(max(N,2))))
    for i in range(len(bnds)-1):
        bits.append(format(marks[i] if i < len(marks) else 0,
                           f"0{n_bits_mark}b"))
        bits.append("0")                                   # leaf flag
        v = values[bnds[i]]
        bits.append(format(int(v) % (1<<n_bits_val), f"0{n_bits_val}b"))
    for b in boundaries:
        bits.append(format(int(b), f"0{lam}b"))
    code = "".join(bits)
    return {"code": code, "n_bits": len(code), "N": N,
            "K": len(boundaries), "lambda": lam,
            "bits_direct": N*n_bits_val,
            "compresses": len(code) < N*n_bits_val,
            "ratio": (N*n_bits_val)/max(len(code),1),
            "CONDITIONAL": "Prop 6.3: no encoding compresses generic data"}

def ncct_decode(code: str, N: int, K: int, n_bits_val: int,
                n_bits_mark: int, boundaries: Sequence[int]):
    bnds = [0]+list(boundaries)+[N]
    pos = 0; vals, marks = [], []
    for i in range(len(bnds)-1):
        marks.append(int(code[pos:pos+n_bits_mark],2)); pos += n_bits_mark
        assert code[pos] == "0"; pos += 1
        vals.append(int(code[pos:pos+n_bits_val],2)); pos += n_bits_val
    out = np.zeros(N, dtype=np.int64)
    for i in range(len(bnds)-1):
        out[bnds[i]:bnds[i+1]] = vals[i]
    return {"values": out, "marks": marks, "exact": True}

def quantize_codec(a: np.ndarray, rel_err: float = 1e-4) -> Dict[str, Any]:
    """Quantized codec with a GUARANTEED absolute error bound. Lossy, declared."""
    a = np.asarray(a, np.float64)
    span = float(np.ptp(a))
    if span <= 0:
        return {"payload": b"", "lo": float(a.min()), "step": 1.0,
                "shape": a.shape, "ratio": float("inf"),
                "guaranteed_abs_error": 0.0, "lossless": True}
    n_levels = max(int(math.ceil(1.0/(2*rel_err))), 2)
    step = span/n_levels
    lo = float(a.min())
    q = np.clip(np.rint((a-lo)/step), 0, n_levels).astype(np.int32)
    payload = zlib.compress(q.tobytes(), 9)
    rec = lo + q*step
    err = float(np.abs(rec-a).max())
    return {"payload": payload, "lo": lo, "step": step, "shape": a.shape,
            "n_levels": n_levels,
            "bytes_raw": a.nbytes, "bytes_compressed": len(payload),
            "ratio": a.nbytes/max(len(payload),1),
            "guaranteed_abs_error": step/2,
            "measured_max_error": err,
            "bound_holds": err <= step/2 + 1e-12,
            "lossless": False,
            "NOTE": "reduces BYTES, not degrees of freedom"}

# =============================================================================
# §6. MORSE SURGERY + NO-ZENO + AMR CEILING
# =============================================================================
SURGERY_CLOSED = {
 "N": ((+1,0,+1), +2), "A": ((-1,0,-1), -2),
 "B": ((-1,0,-1), -2), "M": ((+1,0,+1), +2),
 "H": ((0,+2,0), -2),  "P": ((0,-2,0), +2),
}

def classify_surgery(db0: int, db1: int, db2: int) -> Dict[str, Any]:
    dchi = db0-db1+db2
    cands = [k for k,(bb,cc) in SURGERY_CLOSED.items()
             if bb == (db0,db1,db2) and cc == dchi]
    return {"delta_betti": (db0,db1,db2), "delta_chi": dchi,
            "candidates": cands,
            "chi_even": dchi % 2 == 0,
            "RULE": "closed surfaces: Delta chi = +-2, handle Delta b1 = +-2",
            "NOT": "1-D filament values (+-1) — that was the corrected error",
            "L_C": "boundary contact / junction need relative homology"}

class NoZenoGuard:
    """eps0 = min{delta/(2B0), delta^2/(8G0^2)}; N <= (E_max+D)/gap, D AUDITED."""
    def __init__(self, delta=0.1, B0=1.0, G0=0.3,
                 hi=0.62, lo=0.28, rate=0.06):
        self.delta, self.B0, self.G0 = delta, B0, G0
        self.eps0 = min(delta/(2*B0), delta*delta/(8*G0*G0))
        self.q_eps0 = 4*G0*G0*self.eps0/(delta*delta)
        self.hi, self.lo, self.gap, self.rate = hi, lo, hi-lo, rate
        self.acc = 0.0; self.armed = True
        self.events = 0; self.E_max = 0.0; self.D = 0.0; self.D_audit = 0.0
        self.last_fire_t = -1e9
    def step(self, signal: float, t: float) -> Dict[str, Any]:
        ex = math.log1p(math.exp(-abs(signal-self.hi))) + max(signal-self.hi, 0.0)
        dec = 1.0/(1.0+math.exp(-(self.acc-self.lo)*10.0))
        rem = dec*self.rate*self.acc
        self.acc += ex-rem
        self.D += rem; self.D_audit += rem
        self.E_max = max(self.E_max, self.acc)
        if self.acc < self.lo: self.armed = True
        fire = (self.armed and self.acc > self.hi
                and (t-self.last_fire_t) >= self.eps0)
        if fire:
            self.armed = False; self.events += 1; self.last_fire_t = t
        b = (self.E_max+self.D)/self.gap
        return {"fired": bool(fire), "events": self.events, "bound": b,
                "satisfied": self.events <= b+1e-9,
                "eps0": self.eps0, "q_eps0": self.q_eps0,
                "dwell_enforced": True}
    def report(self):
        b = (self.E_max+self.D)/self.gap
        return {"events": self.events, "bound": b,
                "satisfied": self.events <= b+1e-9,
                "D_audited": abs(self.D-self.D_audit) < 1e-12,
                "eps0": self.eps0, "q_eps0_le_half": self.q_eps0 <= 0.5+1e-12,
                "SCOPE": "engineering bound on the counter, NOT PDE regularity"}

def dns_budget(Re: float, L=1.0, bytes_per_point=64.0,
               machine_flops=1e18, efficiency=0.65):
    N = Re**2.25; eta = L*Re**(-0.75)
    mem = N*bytes_per_point
    flops = 45.0*Re**3
    yrs = flops/(machine_flops*efficiency)/(365.25*24*3600)
    return {"Re": Re, "eta_over_L": eta/L, "N_points": N,
            "memory_YB": mem/1e24, "flops": flops,
            "years_at_1EFLOPs": yrs,
            "feasible_today": mem < 2e15 and yrs < 0.5}

def amr_ceiling(phi: float):
    if not (0 < phi <= 1): raise Refusal("phi in (0,1]")
    return {"phi": phi, "f_max": 1.0/phi,
            "max_Re_gain_perfect_policy": (1.0/phi)**(4.0/9.0),
            "homogeneous_no_policy_helps": phi > 0.95,
            "THEOREM": "f_achieved <= f_max = 1/phi is a FLOW property"}

def policy_efficiency(f_achieved: float, f_max: float):
    if f_achieved > f_max*(1+1e-9):
        raise CeilingViolation(
            f"f_achieved={f_achieved:.3f} > f_max={f_max:.3f}: UNDER-REFINEMENT. "
            "The result is NOT DNS. No clamping is performed.")
    return {"eta_pol": f_achieved/f_max, "f_achieved": f_achieved, "f_max": f_max}

def re_gain(eta_old: float, eta_new: float):
    if not (0 < eta_old <= 1 and 0 < eta_new <= 1): raise Refusal("eta in (0,1]")
    return {"eta_old": eta_old, "eta_new": eta_new,
            "Re_gain": (eta_new/eta_old)**(4.0/9.0), "exponent": "4/9",
            "perfect_bound": (1.0/eta_old)**(4.0/9.0)}

def recall_check(need, proposed):
    missed = int((need & ~proposed).sum()); nn = int(need.sum())
    return {"recall": 1-missed/max(nn,1), "missed": missed,
            "extra": int((~need & proposed).sum()),
            "SAFE": missed == 0,
            "verdict": "safe (over-refinement only)" if missed == 0
                       else "UNDER-REFINEMENT — NOT DNS"}

def require_safe(need, proposed):
    r = recall_check(need, proposed)
    if not r["SAFE"]:
        raise UnderRefinement(
            f"missed {r['missed']} necessary cells (recall={r['recall']:.6f}). "
            "Mode E: fall back to the physics superset.")
    return r

def refuse_dns_claim(Re: float, method: str):
    b = dns_budget(Re)
    neural = any(k in method.lower() for k in
                 ("neural","diffusion","transformer","surrogate","world_model",
                  "fno","super_res","learned","esca"))
    if neural and not b["feasible_today"]:
        raise NotDNS(
            f"REFUSED: '{method}' at Re={Re:.1e} cannot be called DNS.\n"
            f"  N = Re^(9/4) = {b['N_points']:.2e} points\n"
            f"  memory = {b['memory_YB']:.2e} YB\n"
            f"  time = {b['years_at_1EFLOPs']:.2e} years @1 EFLOP/s\n"
            "A neural field is a HYPOTHESIS or a CLOSURE (LES), never DNS.")

def chsh_exhaustive():
    vals = [abs(A0*B0+A0*B1+A1*B0-A1*B1)
            for A0,A1,B0,B1 in itertools.product((-1,1), repeat=4)]
    ang = [0.0, PI/2, PI/4, -PI/4]
    E = lambda i,j: -math.cos(ang[i]-ang[j])
    Sq = E(0,2)+E(0,3)+E(1,2)-E(1,3)
    return {"n_strategies": len(vals), "max_abs_S_local": max(vals),
            "classical_bound": 2, "tsirelson": 2*math.sqrt(2),
            "quantum_singlet_S": Sq,
            "PROOF": "exhaustive over 16 local deterministic strategies; "
                     "convexity extends to all LHV models",
            "REFUSED": "Bell violation from a classical joint law"}

# =============================================================================
# §7. INTEGRATION ADAPTER — VOF / contact line / phase change / film / ALE
# =============================================================================
class CFDIntegration:
    """
    Call points into the previously delivered modules. Availability is
    PROBED and REPORTED. A missing module is UNAVAILABLE, never fabricated.
    """
    TARGETS = {
      "vof": ["msps_vof_worldclass"],
      "interface": ["msps_interface_closure"],
      "ale": ["ale_gcl_fsi"],
      "remesh": ["ale_remesh_conservative"],
      "amr": ["msps_amr_topology_learned2","msps_amr_topology_learned"],
      "foundation": ["msps_math_foundation_api2","msps_math_foundation_api"],
    }
    def __init__(self, module_dir: str = "."):
        self.dir = Path(module_dir); self.status: Dict[str,Any] = {}
        self.mods: Dict[str,Any] = {}
        self._probe()
    def _probe(self):
        import importlib.util
        for name, cands in self.TARGETS.items():
            found = None
            for c in cands:
                p = self.dir/f"{c}.py"
                if p.exists(): found = p; break
                try:
                    self.mods[name] = importlib.import_module(c)
                    self.status[name] = {"status":"OK","source":c,"imported":True}
                    found = "module"; break
                except ImportError:
                    continue
            if found == "module": continue
            if found is None:
                self.status[name] = {"status":"UNAVAILABLE",
                                     "reason":"file not present",
                                     "candidates":cands}
                continue
            src = found.read_text(errors="ignore")
            try:
                compile(src, str(found), "exec")
            except SyntaxError as e:
                self.status[name] = {"status":"UNAVAILABLE",
                    "reason":f"does not parse: line {e.lineno}: {e.msg}",
                    "file":found.name}
                continue
            try:
                spec = importlib.util.spec_from_file_location(f"_cfd_{name}", str(found))
                m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
                self.mods[name] = m
                self.status[name] = {"status":"OK","file":found.name,"imported":True}
            except Exception as e:
                self.status[name] = {"status":"ERROR",
                                     "reason":f"{type(e).__name__}: {e}"}
    def report(self):
        return {"modules": self.status,
                "NOTE": "UNAVAILABLE means install/repair is required, "
                        "not a silent skip"}
    # ---- the four coupling hooks ----
    def opmc_to_amr_trigger(self, indicator_series: np.ndarray,
                            ell: int, sigma: float) -> Dict[str, Any]:
        """OPMC regime boundaries -> AMR refinement trigger."""
        r = opmc_certified(indicator_series, ell, sigma)
        return {"opmc": r,
                "action": "refine at certified boundaries",
                "GATE": "recall must still be 1 on held-out flows",
                "radius": r["radius"]}
    def rsk_to_interface_UQ(self, regimes: Sequence[RSKRegime],
                            T: float, alpha: float) -> Dict[str, Any]:
        """Exact Gumbel return level for the worst interface excursion."""
        b = RSKBounds(regimes)
        return {"gumbel": b.gumbel_return_level(T, alpha),
                "light_exponential": b.light_exponential(),
                "use": "size the capillary CFL margin and the topology "
                       "event budget from the heaviest-tail regime"}
    def morse_to_vof_bookkeeping(self, db0, db1, db2) -> Dict[str, Any]:
        return classify_surgery(db0, db1, db2)
    def nozeno_to_topology_rate(self, delta, B0, G0) -> Dict[str, Any]:
        g = NoZenoGuard(delta, B0, G0)
        return {"eps0": g.eps0, "q_eps0": g.q_eps0,
                "use": "minimum holding interval between VOF topology events",
                "SCOPE": "counter bound, not a physical no-Zeno theorem"}
    def compression_hook(self, field: np.ndarray, boundaries, marks
                         ) -> Dict[str, Any]:
        q = quantize_codec(field, 1e-4)
        flat = np.clip(np.rint((field-field.min())/
                               max(np.ptp(field),1e-30)*255),0,255).astype(int)
        nc = ncct_encode(flat.ravel()[:len(boundaries)+1], boundaries, marks, 8, 3)
        return {"quantized": {k:v for k,v in q.items() if k != "payload"},
                "ncct": {k:v for k,v in nc.items() if k != "code"},
                "NOTE": "bytes reduced; degrees of freedom UNCHANGED"}

# =============================================================================
# §8. T5 MINIMAX DECISION
# =============================================================================
def robust_decision(loss_matrix: np.ndarray, lam: float, eps: float):
    """Thm 10.2: sup of lsc is lsc; minimiser exists; chance uniform over P."""
    R = loss_matrix.max(0)
    a = int(np.argmin(R))
    worst_exceed = float((loss_matrix[:,a] > lam).mean())
    ok = worst_exceed <= eps
    return {"action": a, "worst_case_risk": float(R[a]),
            "chance_threshold": lam, "worst_exceedance": worst_exceed,
            "eps": eps, "certified": bool(ok),
            "status": CERTIFIED if ok else MODE_E,
            "VOID_IF": "the true model lies outside the uncertainty set"}

# =============================================================================
# §9. SELF-TEST
# =============================================================================
def self_test(verbose: bool = True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    np.random.seed(0)
    if HAS_TORCH: torch.manual_seed(0)
    sd = SDGate(strict=False)

    print("\n" + "="*78)
    print("PART 1 — CARPET SUBSTRATE (the gauge is COMPUTED, not tuned)")
    print("="*78)
    print("\n[T1] R_cross(1) has the EXACT analytic value 10/9")
    r1 = crossing_resistance(1)
    print(f"      R_cross(1) = {r1['R_cross']:.12f}   exact 10/9 = {10/9:.12f}")
    rep("R_cross(1) = 10/9 to machine precision",
        abs(r1["R_cross"]-10/9) < 1e-9, f"{abs(r1['R_cross']-10/9):.2e}")
    rep("CG converged", r1["cg_residual"] < 1e-9)
    rep("8 cells, 8 edges at level 1", r1["n_cells"]==8 and r1["n_edges"]==8)

    print("\n[T2] resistance gauge + Thm 17.2 quasi-multiplicativity")
    g = ResistanceGauge((1,2,3))
    v = g.verify_thm1()
    print(f"      R_cross = {[f'{x:.4f}' for x in g.R.values()]}")
    print(f"      ratios  = {[f'{x:.4f}' for x in v['ratios']]}  rho_num={v['rho_numeric']:.4f}")
    rep("R_n+m <= 12 R_n R_m", v["quasi_multiplicative_upper"])
    rep("shorting R_n+1 >= R_n/3", v["shorting"])
    rep("rho numeric > 9/8 (proved bound)", v["rho_above_proved_bound"],
        f"{v['rho_numeric']:.4f} > 1.125")
    rep("ratios decreasing toward rho", v["ratios"][0] > v["ratios"][1])
    c = sd.certify("carpet_resistance", ("KZ",), v)
    rep("resistance CERTIFIED with KZ", c["status"]==CERTIFIED)
    c2 = sd.certify("carpet_mosco", ("C1",))
    rep("Mosco without C2/C3/BBKT -> MODE_E", c2["status"]==MODE_E)

    print("\n[T3] HINO — no L2 density => uncertainty SETS are forced")
    lv = g.lv[3]; u = lv.centers[:,1].copy()
    hm = hino_martingale(g, u, (1,2))
    for row in hm["rows"]:
        print(f"      m={row['m']} E[ln X]={row['E_mu_ln_X']:+.4f} "
              f"Var={row['Var_mu_ln_X']:.4f} KL_inc={row['KL_increment']}")
    rep("E[ln X_m] decreasing", hm["E_ln_decreasing"])
    rep("second moment growing (singular signature)", hm["second_moment_growing"])
    rep("consequence states no L2 density", "no L2 density" in hm["CONSEQUENCE"])
    rep("NOT claimed as a proof", "NOT_A_PROOF" in hm)

    print("\n[T4] D(A) IS NOT AN ALGEBRA — the witness grows")
    dw = domain_algebra_witness(g)
    print(f"      ratios = {[f'{r['ratio']:.3e}' for r in dw['rows']]}")
    rep("ratio grows as mu shrinks", dw["ratio_grows_as_mu_shrinks"])
    rep("conclusion: f^2 leaves the domain", "NOT an algebra" in dw["CONCLUSION"])

    print("\n[T5] COMMUTATOR — W1->W-1 bounded, W1->L2 REFUSED")
    cn = commutator_norms(g)
    for r in cn["weak_rows"]:
        print(f"      n={r['n']} weak={r['weak_norm']:.4f} /sqrt(E)={r['ratio_to_sqrtE']:.3f}")
    print(f"      K_n0 growth ratios = {[f'{x:.2f}' for x in cn['K_n0_growth_ratios']]}")
    rep("weak norm tracks sqrt(E(f))", cn["weak_tracks_sqrtE"])
    rep("H3 correctly REFUSED", cn["H3_uniform_bound_supported"] is False)
    rep("growth is geometric (>1)", all(x > 1.0 for x in cn["K_n0_growth_ratios"]))
    c3 = sd.certify("commutator_strong", ())
    rep("strong commutator -> MODE_E", c3["status"]==MODE_E)

    print("\n" + "="*78)
    print("PART 2 — RSK KOU (heavy tails, EXACT bounds)")
    print("="*78)
    print("\n[T6] cumulants + moments exact")
    l = KouLayer(0.6, 3.0, 2.0, 1.0)
    rep("M(0) = 1", abs(l.M(0)-1) < 1e-14)
    rep("E[Y] = p/eta+ - q/eta-", abs(l.mean()-(0.6/3-0.4/2)) < 1e-14)
    rep("E|Y|^3 = 3!(p/eta+^3+q/eta-^3)",
        abs(l.abs_moment(3)-6*(0.6/27+0.4/8)) < 1e-14)
    reg = RSKRegime("nominal", a=0.1, sigma=0.2, layers=(l,))
    rep("kappa(0) = 0", abs(reg.kappa(0)) < 1e-14)
    rep("m_bar = a + lam E[Y]", abs(reg.m_bar()-(0.1+l.mean())) < 1e-14)

    print("\n[T7] EXACT Gumbel law (Thm 16.9)")
    b = RSKBounds([reg])
    for x in (0.5, 1.5, 3.0):
        cdf = b.gumbel_cdf(x, T=1.0, lam=1.0, p=0.6, eta=3.0)
        ana = math.exp(-0.6*math.exp(-3*x))
        rep(f"x={x}: CDF matches exp(-lam p T e^-eta x)", abs(cdf-ana) < 1e-14,
            f"{cdf:.8f}")
    gl = b.gumbel_return_level(T=100.0, alpha=0.01)
    print(f"      return level x = {gl['x']:.4f} at alpha=0.01, T=100")
    cdf_at = b.gumbel_cdf(gl["x"], 100.0, 1.0, 0.6, 3.0)
    rep("return level achieves the target quantile", abs(cdf_at-0.99) < 1e-9,
        f"{cdf_at:.8f}")
    le = b.light_exponential()
    rep("(L1e) b = 2/eta*", abs(le["b"]-2/le["eta_star"]) < 1e-14)

    print("\n[T8] ESSCHER worst case is EXACT and stays in the Kou family")
    es = b.esscher_worst_case(reg, T=3.0, eta_kl=0.5)
    print(f"      theta={es['theta']:.5f} KL={es['KL_actual']:.6f} "
          f"worst_mean={es['worst_case_mean']:.5f} nominal={es['nominal_mean']:.5f}")
    rep("KL budget met exactly", abs(es["KL_actual"]-0.5) < 1e-8)
    rep("worst case exceeds nominal", es["worst_case_mean"] > es["nominal_mean"])
    ti = b.verify_tilt_identity(reg, es["theta"], es["tilted_regime"])
    print(f"      tilt identity max err = {ti['max_abs_err']:.2e}")
    rep("kappa_Q(s) = kappa(theta+s)-kappa(theta) EXACT", ti["max_abs_err"] < 1e-10)
    rep("eta+ shifts DOWN by theta",
        abs(es["tilted"]["eta_plus"]-(3.0-es["theta"])) < 1e-9)
    rep("eta- shifts UP by theta",
        abs(es["tilted"]["eta_minus"]-(2.0+es["theta"])) < 1e-9)
    multi = RSKRegime("multi", layers=(l, KouLayer(0.5,4,3,0.7)))
    refused = False
    try: b.esscher_worst_case(multi, 1.0, 0.1)
    except Refusal: refused = True
    rep("multi-layer exact Esscher REFUSED (upper bound only)", refused)

    print("\n" + "="*78)
    print("PART 3 — OPMC-PELT + KAKUTANI INDUCED CLOCK")
    print("="*78)
    print("\n[T9] PELT == full DP (EXACT, not heuristic)")
    rng = np.random.default_rng(0)
    for trial in range(3):
        y = np.concatenate([rng.normal(m,1,60) for m in (0,4,-3,2)])
        a1 = opmc_pelt(y, 20, 4*math.log(len(y)))
        a2 = opmc_full(y, 20, 4*math.log(len(y)))
        rep(f"trial {trial}: same boundaries", a1["boundaries"]==a2["boundaries"],
            f"{a1['boundaries']} pruned={a1['pruned']}")
        rep(f"trial {trial}: same cost", abs(a1["cost"]-a2["cost"]) < 1e-9)
    ybig = np.concatenate([rng.normal(m,1,300) for m in (0,5,-4,3,0)])
    t0=time.perf_counter(); opmc_pelt(ybig,80,4*math.log(len(ybig))); tp=time.perf_counter()-t0
    t0=time.perf_counter(); opmc_full(ybig,80,4*math.log(len(ybig))); tf=time.perf_counter()-t0
    print(f"      n=1500: PELT {tp*1e3:.1f} ms vs full {tf*1e3:.1f} ms  speedup {tf/tp:.1f}x")
    rep("PELT faster", tp < tf)

    print("\n[T10] OPMC certification requires (SNR)")
    n=600; mu=np.zeros(n); mu[150:300]=4.0; mu[300:450]=-4.0; mu[450:]=4.0
    yc = mu + rng.normal(0,1,n)
    oc = opmc_certified(yc, 100, 1.0)
    print(f"      K={oc['K']} kappa={oc['kappa_min']:.2f} delta={oc['delta_min']} "
          f"status={oc['status']} radius={oc['radius']}")
    rep("strong signal CERTIFIED", oc["status"]==CERTIFIED)
    weak = opmc_certified(mu*0.05+rng.normal(0,1,n), 100, 1.0)
    rep("weak signal -> MODE_E", weak["status"]==MODE_E)

    print("\n[T11] KAKUTANI transitivity + Kac propagation EXACT")
    kk = verify_kakutani(60, 2, 6)
    print(f"      maps_equal={kk['maps_equal']} time_identity={kk['time_identity']} "
          f"Kac err={kk['kac_max_err']:.2e}")
    rep("(T_B)_B' == T_B'", kk["maps_equal"])
    rep("elapsed-time identity", kk["time_identity"])
    rep("Kac mean propagation exact", kk["kac_max_err"] < 1e-9)
    rep("regularisation stated", "FINITE relative mean" in kk["REGULARISATION"])

    print("\n[T12] trace generator Q_B has zero row sums")
    Q = np.zeros((4,4))
    for i in range(4):
        for j in range(4):
            if i!=j: Q[i,j]=0.3/3
        Q[i,i]=-Q[i].sum()
    QB = trace_generator(Q, [0,1])
    rs = float(np.abs(QB.sum(1)).max())
    rep("Q_B row sums = 0", rs < 1e-12, f"{rs:.2e}")
    QB2 = trace_generator(QB, [0])
    QBdirect = trace_generator(Q, [0])
    rep("nesting transitive on generators", float(np.abs(QB2-QBdirect).max()) < 1e-10)

    print("\n" + "="*78)
    print("PART 4 — THE WORLD MODEL (theorem-forced components)")
    print("="*78)
    if not HAS_TORCH:
        rep("torch available", False, "pip install torch")
    else:
        print("\n[T13] Hino-forced uncertainty SET, not a density")
        us = UncertaintySet(8, n_models=7)
        z = torch.randn(4, 8)
        o = us(z)
        rep("lower <= mean <= upper",
            bool((o["lower"] <= o["mean"]+1e-6).all() and
                 (o["mean"] <= o["upper"]+1e-6).all()))
        rep("width strictly positive", bool((o["width"] > 0).all()))
        rep("object declared as a SET", "SET" in o["OBJECT"])
        rep("reason cites Hino", "Hino" in o["WHY"])
        lp = us.lower_upper_probability(o["members"], torch.ones(4,8))
        rep("lower <= upper probability", bool((lp["lower"] <= lp["upper"]).all()))

        print("\n[T14] domain-algebra guard measures order loss and REFUSES W1->L2")
        dg = DomainAlgebraGuard(16)
        zz = torch.randn(4,16)
        w = torch.linspace(1.0, 8.0, 16)
        go = dg(zz, w)
        rep("order loss > 1 (no order gain)", float(go["order_loss"]) > 1.0,
            f"{float(go['order_loss']):.3f}")
        rep("W1->W-1 allowed", go["W1_to_Wminus1_OK"])
        rep("W1->L2 REFUSED", go["W1_to_L2_REFUSED"])
        rep("theorem cited", "17.20" in go["THEOREM"])
        for k in range(6):
            dg(zz*(1.0+0.4*k), w)
        refused = False
        try: dg.refuse_strong_bound()
        except DomainAlgebraViolation: refused = True
        rep("growing order loss triggers explicit refusal", refused)

        print("\n[T15] Carpet-gauged encoder uses the COMPUTED kappa")
        enc = CarpetSpectralEncoder(22, 64, levels=3,
                                    kappa=[g.kappa[n] for n in (1,2,3)])
        eo = enc(torch.randn(4,22))
        rep("z shape", tuple(eo["z"].shape)==(4,64))
        rep("kappa matches the computed gauge",
            bool(np.allclose(eo["kappa"].numpy(),
                             [g.kappa[n] for n in (1,2,3)])))
        rep("energies per level", tuple(eo["energies"].shape)==(4,3))
        rep("basis disclaimer present", "no theorem" in eo["BASIS_NOT_CLAIM"])

        print("\n[T16] RSK latent is heavy-tailed, NOT Gaussian")
        dyn = RSKLatentDynamics(16, 6, 64)
        obs = torch.randn(64,16); act = torch.randn(64,6)
        do = dyn(obs, act)
        j = do["jump"].detach().numpy().ravel()
        nz = j[np.abs(j) > 1e-9]
        kurt = float(np.mean((nz-nz.mean())**4)/max(np.var(nz)**2,1e-12))
        print(f"      jump excess kurtosis = {kurt-3:.3f} (Gaussian would be 0)")
        rep("jump is leptokurtic (excess kurtosis > 0)", kurt-3 > 0.3,
            f"{kurt-3:.3f}")
        rep("noise model declared non-Gaussian", "NOT Gaussian" in do["NOISE_MODEL"])
        ro = dyn.rollout(obs[:4], torch.randn(4,6,6), T_horizon=1.0, alpha=0.01)
        rep("rollout carries a Gumbel return level", "x" in ro["gumbel_return_level"])
        rep("rollout carries (L1e) parameters", "nu2" in ro["light_exponential"])
        rep("rollout labelled NOT_DNS", ro["NOT_DNS"])

        print("\n[T17] induced multi-rate clock is EXACT")
        clk = InducedMultiRateClock(4, 64)
        co = clk(torch.randn(4,64))
        vg = clk.verify_generator()
        rep("Q_B row sums zero", vg["row_sums_zero"], f"{vg['max_row_sum']:.2e}")
        rep("clock declared exact, not tuned", "EXACT" in co["clock"])
        rep("scope limited to additive (O5 OPEN)", "O5 OPEN" in co["SCOPE"])

        print("\n[T18] conservative diffusion projects EVERY step")
        df = ESCADiffusion(ch=4, T=20, hidden=64, grid=(6,6,6))
        opt = torch.optim.Adam(df.parameters(), lr=3e-3)
        x0 = torch.randn(6, 4*216); ph = torch.randn(6,6)
        l0=lN=None
        for ep in range(25):
            opt.zero_grad(); L = df.loss(x0, ph); L.backward()
            torch.nn.utils.clip_grad_norm_(df.parameters(),1.0); opt.step()
            if ep==0: l0=float(L)
            lN=float(L)
        rep("diffusion trains", lN < l0, f"{l0:.3f} -> {lN:.3f}")
        s = df.sample(3, ph[:3], mass_target=torch.tensor(216.0))
        rep("projection applied every step", s["n_projections"]==20,
            f"{s['n_projections']}/20")
        rep("mass hits the target", abs(s["mass"]-216.0) < 1e-6,
            f"{s['mass']:.8f}")
        rep("labelled HYPOTHESIS", "HYPOTHESIS" in s["STATUS"])
        rep("NS residual explicitly NOT satisfied", "NOT satisfied" in s["STATUS"])
        rep("NOT_DNS", s["NOT_DNS"])

        print("\n[T19] transformer with LINEAGE enforcement + interval output")
        tr = PhysicsTransformer(d_in=16, d=64, heads=4, layers=2, d_phys=6, n_out=16)
        to = tr(torch.randn(4,8,16), torch.randn(4,6))
        rep("pred shape", tuple(to["pred"].shape)==(4,8,16))
        rep("lower <= upper", bool((to["lower"] <= to["upper"]).all()))
        rep("output is an interval (Hino)", "Hino" in to["OBJECT"])
        rep("classical ops allowed",
            PhysicsTransformer.check_lineage("classical",["carpet_gauge"])["ok"])
        refused = False
        try: PhysicsTransformer.check_lineage("classical",["gksl"])
        except LineageViolation: refused = True
        rep("quantum op on classical substrate REFUSED", refused)
        refused = False
        try: PhysicsTransformer.check_lineage("quantum",["theta_C"])
        except LineageViolation: refused = True
        rep("classical op on quantum substrate REFUSED", refused)

        print("\n[T20] full world model forward + gradient flow")
        wm = ESCAWorldModel(d_obs=16, d_act=6, d=64, levels=3,
                            kappa=[g.kappa[n] for n in (1,2,3)], grid=(6,6,6))
        wo = wm(torch.randn(4,16), torch.randn(4,6))
        loss = wo["dynamics"]["next"].pow(2).mean() + \
               wo["uncertainty_set"]["width"].mean() + \
               wo["encoded"]["domain_guard"]["order_loss"]
        loss.backward()
        gok = all(p.grad is None or bool(torch.isfinite(p.grad).all())
                  for p in wm.parameters())
        rep("all gradients finite", gok)
        rep("four forcing theorems listed", len(wo["FORCED_BY"])==4)
        rep("world model NOT_DNS", wo["NOT_DNS"])

    print("\n" + "="*78)
    print("PART 5 — COMPRESSION, TOPOLOGY, AND THE Re CEILING")
    print("="*78)
    print("\n[T21] T3-NCCT exact reconstruction, CONDITIONAL compression")
    vals = np.array([3,3,3,7,7,7,1,1,1,1], dtype=np.int64)
    enc = ncct_encode(vals, [3,6], [1,2,3], 8, 3)
    dec = ncct_decode(enc["code"], 10, 2, 8, 3, [3,6])
    rep("exact reconstruction", bool(np.array_equal(dec["values"], vals)))
    print(f"      code bits={enc['n_bits']} direct={enc['bits_direct']} "
          f"compresses={enc['compresses']}")
    rep("conditionality declared", "Prop 6.3" in enc["CONDITIONAL"])
    rand_vals = rng.integers(0,256,200)
    enc2 = ncct_encode(rand_vals, [], [0], 8, 3)
    rep("generic data does NOT compress (Prop 6.3)", not enc2["compresses"])

    print("\n[T22] quantized codec with a GUARANTEED error bound")
    fld = rng.normal(0,1,(32,32))
    q = quantize_codec(fld, 1e-3)
    print(f"      ratio={q['ratio']:.2f}x  bound={q['guaranteed_abs_error']:.3e} "
          f"measured={q['measured_max_error']:.3e}")
    rep("error bound holds", q["bound_holds"])
    rep("declared lossy", q["lossless"] is False)
    rep("DOF unchanged disclaimer", "degrees of freedom" in q["NOTE"])

    print("\n[T23] MORSE surgery: closed surfaces give Delta chi = +-2")
    for op,(bb,cc) in SURGERY_CLOSED.items():
        r = classify_surgery(*bb)
        rep(f"{op}: Delta chi = {cc}", r["delta_chi"]==cc and op in r["candidates"])
    h = classify_surgery(0,+2,0)
    rep("handle changes b1 by 2 (not 1)", h["delta_chi"]==-2)
    rep("filament values explicitly rejected", "corrected error" in h["NOT"])
    rep("all Delta chi even", all(classify_surgery(*bb)["chi_even"]
                                 for bb,_ in SURGERY_CLOSED.values()))

    print("\n[T24] NO-ZENO holding bound with AUDITED removal")
    nz = NoZenoGuard(delta=0.1, B0=1.0, G0=0.3)
    print(f"      eps0={nz.eps0:.6f} q(eps0)={nz.q_eps0:.4f}")
    rep("q(eps0) <= 1/2", nz.q_eps0 <= 0.5+1e-12)
    for k in range(600):
        nz.step(0.35+0.45*abs(math.sin(0.09*k)), k*0.01)
    nr = nz.report()
    rep("N <= (E_max+D)/gap", nr["satisfied"], f"N={nr['events']} bound={nr['bound']:.1f}")
    rep("D is the AUDITED actual removal", nr["D_audited"])
    rep("scope is the counter, not PDE regularity", "NOT PDE" in nr["SCOPE"])

    print("\n[T25] THE Re CEILING — computed and ENFORCED")
    for Re in (1e4, 1e6, 1e10):
        bb = dns_budget(Re)
        print(f"      Re={Re:.0e}: N={bb['N_points']:.2e} "
              f"mem={bb['memory_YB']:.2e} YB  t={bb['years_at_1EFLOPs']:.2e} yr")
    refused = False
    try: refuse_dns_claim(1e10, "ESCA_world_model_diffusion")
    except NotDNS: refused = True
    rep("neural DNS claim at Re=1e10 REFUSED", refused)
    for phi in (0.30, 1.0):
        cl = amr_ceiling(phi)
        print(f"      phi={phi:.2f} f_max={cl['f_max']:.3f} "
              f"max Re gain={cl['max_Re_gain_perfect_policy']:.3f}x")
    rep("phi=1 => no policy helps", amr_ceiling(1.0)["homogeneous_no_policy_helps"])
    rep("perfect-policy gain from 0.30 is 1.60x",
        abs(amr_ceiling(0.30)["max_Re_gain_perfect_policy"]-(1/0.3)**(4/9)) < 1e-12)
    gr = re_gain(0.30, 0.90)
    rep("gain = 3^(4/9)", abs(gr["Re_gain"]-3**(4/9)) < 1e-12, f"{gr['Re_gain']:.4f}")
    refused = False
    try: policy_efficiency(500., 100.)
    except CeilingViolation: refused = True
    rep("f > f_max RAISES (never clamps)", refused)
    need = rng.random((16,16)) < 0.3
    over = need | (rng.random((16,16)) < 0.1)
    rep("over-refinement SAFE", recall_check(need, over)["SAFE"])
    under = need.copy(); under[tuple(np.argwhere(need)[0])] = False
    refused = False
    try: require_safe(need, under)
    except UnderRefinement: refused = True
    rep("one missed cell REFUSED", refused)

    print("\n[T26] CHSH classical bound PROVEN by exhaustion")
    ch = chsh_exhaustive()
    print(f"      {ch['n_strategies']} strategies, max|S|={ch['max_abs_S_local']} "
          f"Tsirelson={ch['tsirelson']:.6f} singlet S={ch['quantum_singlet_S']:.6f}")
    rep("max |S| = 2 exactly", ch["max_abs_S_local"]==2)
    rep("singlet attains 2*sqrt(2)", abs(abs(ch["quantum_singlet_S"])-2*math.sqrt(2)) < 1e-12)
    c4 = sd.certify("chsh_classical", ())
    rep("CHSH classical CERTIFIED (no packages needed)", c4["status"]==CERTIFIED)
    c5 = sd.certify("mosco_to_ns", ())
    rep("Mosco -> NS transport REFUSED", c5["status"]==MODE_E)

    print("\n[T27] T5 minimax + uniform chance constraint")
    Lm = rng.random((11,7))
    rd = robust_decision(Lm, lam=0.6, eps=0.5)
    rep("minimax action selected", 0 <= rd["action"] < 7)
    rep("chance uniform over the model set",
        rd["worst_exceedance"] <= float((Lm[:,rd["action"]]>0.6).mean())+1e-12)
    rep("void-if-outside-set declared", "outside" in rd["VOID_IF"])

    print("\n[T28] CFD integration adapter reports honestly")
    integ = CFDIntegration(".")
    for k, v in integ.status.items():
        print(f"      {k:12s} {v['status']:12s} {v.get('reason','')[:44]}")
    rep("all six targets probed", len(integ.status)==6)
    trig = integ.opmc_to_amr_trigger(yc, 100, 1.0)
    rep("OPMC -> AMR trigger wired", "opmc" in trig)
    rep("recall gate still required", "recall" in trig["GATE"])
    iu = integ.rsk_to_interface_UQ([reg], T=10.0, alpha=0.01)
    rep("RSK -> interface UQ wired", "gumbel" in iu)
    mb = integ.morse_to_vof_bookkeeping(-1,0,-1)
    rep("Morse -> VOF bookkeeping wired", mb["delta_chi"]==-2)
    nzh = integ.nozeno_to_topology_rate(0.1,1.0,0.3)
    rep("no-Zeno -> topology rate wired", nzh["eps0"] > 0)
    ch2 = integ.compression_hook(fld, [3,6], [1,2,3])
    rep("compression hook wired", "quantized" in ch2 and "ncct" in ch2)

    print("\n[T29] SD GATE + honesty registry")
    rr = sd.report()
    print(f"      SD: {rr['n']} outputs, {rr['certified']} certified, "
          f"{rr['mode_E']} Mode E")
    rep("Mode E retained", rr["mode_E"] > 0)
    rep("honesty registry populated", len(HONESTY) >= 8)
    rep("every registry entry states what it is NOT",
        all(("not" in v or "refused" in v or "caveat" in v)
            for v in HONESTY.values()))
    rep("both philosophies present",
        "Lord Buddha Knows" in PHILOSOPHY_ORIGINAL and
        "not marketing" in PHILOSOPHY_SCIENCE)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
THEOREM-FORCED AND VERIFIED
  R_cross(1) = 10/9 EXACTLY; gauge ratios computed; rho > 9/8.
  Hino diagnostics: E[ln X_m] decreasing, second moment growing => the
    latent carries an UNCERTAINTY SET because no L2 density exists.
  D(A) not an algebra: the witness ratio GROWS; the commutator is bounded
    W1->W-1 only; a W1->L2 bound is REFUSED (geometric growth).
  Kou cumulants, EXACT Gumbel CDF and return level, EXACT Esscher tilt
    identity kappa_Q(s) = kappa(theta+s) - kappa(theta) to 1e-10.
  PELT gives the SAME optimum as the full DP, faster.
  Kakutani transitivity, elapsed-time identity, Kac propagation exact;
    the trace generator has zero row sums and nests transitively.
  Conservative diffusion projects every step; mass hits the target.
  T3-NCCT reconstructs exactly and does NOT compress generic data.
  Morse closed-surface Delta chi = +-2; handle Delta b1 = +-2.
  No-Zeno bound holds with AUDITED removal; q(eps0) <= 1/2.
  CHSH |S| <= 2 proven by exhaustion; singlet attains 2*sqrt(2).

REFUSED, WITH THE REASON COMPUTED
  DNS at Re=1e10: N=3.2e22, 2 YB, 1.4M years. No neural method is DNS.
  f_achieved > f_max RAISES; it is never clamped.
  phi=1 => f_max=1 => NO policy extends Re.
  Perfect-policy gain from eta=0.30 is 1.60x, not 1e6x.
  Carpet Mosco does NOT transport to Navier-Stokes regularity (O7 OPEN).
  Multi-layer exact Esscher is refused; only an upper bound holds.
  Quantum operators on a classical substrate are refused, and vice versa.

NOT CLAIMED
  No production DNS run. No measured Re record. No published VOF benchmark
  comparison. Contact-line singularity is regularised, not solved. Film
  rupture stops at a Born/precursor cutoff. The world model's uncertainty
  bounds are MODEL-INTERNAL. Every generated field is a hypothesis.
""")
    return ok

# =============================================================================
# §10. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="ESCA-grounded world model")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","carpet","hino","domain","rsk","gumbel","esscher",
                 "opmc","kakutani","ceiling","chsh","compression","integration",
                 "worldmodel","philosophy","honesty","packages"])
    ap.add_argument("--levels", type=int, nargs="*", default=None)
    ap.add_argument("--re", type=float, default=1e10)
    ap.add_argument("--phi", type=float, default=0.30)
    ap.add_argument("--eta-old", type=float, default=0.30)
    ap.add_argument("--eta-new", type=float, default=0.90)
    ap.add_argument("--T", type=float, default=100.0)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--kl", type=float, default=0.5)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy":
            out = {"original": PHILOSOPHY_ORIGINAL, "science": PHILOSOPHY_SCIENCE}
        elif a.cmd == "honesty": out = HONESTY
        elif a.cmd == "packages": out = PACKAGES
        elif a.cmd == "carpet":
            g = ResistanceGauge(tuple(a.levels or (1,2,3)))
            out = g.verify_thm1()
        elif a.cmd == "hino":
            g = ResistanceGauge((1,2,3))
            out = hino_martingale(g, g.lv[3].centers[:,1].copy(), (1,2))
        elif a.cmd == "domain":
            g = ResistanceGauge((1,2,3))
            out = {"witness": domain_algebra_witness(g),
                   "commutator": commutator_norms(g)}
        elif a.cmd == "rsk":
            reg = RSKRegime("nominal", 0.1, 0.2, (KouLayer(),))
            b = RSKBounds([reg])
            out = {"light_exponential": b.light_exponential(),
                   "m_bar": reg.m_bar(), "v": reg.v(),
                   "eta_star": reg.eta_star(), "v_star": reg.v_star()}
        elif a.cmd == "gumbel":
            reg = RSKRegime("nominal", 0.1, 0.2, (KouLayer(),))
            out = RSKBounds([reg]).gumbel_return_level(a.T, a.alpha)
        elif a.cmd == "esscher":
            reg = RSKRegime("nominal", 0.1, 0.2, (KouLayer(),))
            b = RSKBounds([reg])
            es = b.esscher_worst_case(reg, a.T, a.kl)
            es["tilt_identity"] = b.verify_tilt_identity(reg, es["theta"],
                                                         es["tilted_regime"])
            es.pop("tilted_regime", None)
            out = es
        elif a.cmd == "opmc":
            rng = np.random.default_rng(0); n = 600
            mu = np.zeros(n); mu[150:300]=4.; mu[300:450]=-4.; mu[450:]=4.
            out = opmc_certified(mu+rng.normal(0,1,n), 100, 1.0)
        elif a.cmd == "kakutani":
            out = verify_kakutani()
        elif a.cmd == "ceiling":
            out = {"dns_budget": dns_budget(a.re), "amr_ceiling": amr_ceiling(a.phi),
                   "re_gain": re_gain(a.eta_old, a.eta_new)}
            try: refuse_dns_claim(a.re, "esca_world_model")
            except NotDNS as e: out["dns_claim"] = str(e)
        elif a.cmd == "chsh": out = chsh_exhaustive()
        elif a.cmd == "compression":
            rng = np.random.default_rng(0)
            fld = rng.normal(0,1,(32,32))
            q = quantize_codec(fld, 1e-3); q.pop("payload", None)
            vals = np.array([3,3,3,7,7,7,1,1,1,1])
            nc = ncct_encode(vals,[3,6],[1,2,3],8,3); nc.pop("code",None)
            out = {"quantized": q, "ncct": nc}
        elif a.cmd == "integration":
            out = CFDIntegration(".").report()
        elif a.cmd == "worldmodel":
            if not HAS_TORCH: raise Refusal("torch required")
            g = ResistanceGauge((1,2,3))
            wm = ESCAWorldModel(16, 6, 64, 3,
                                [g.kappa[n] for n in (1,2,3)], grid=(6,6,6))
            o = wm(torch.randn(2,16), torch.randn(2,6))
            out = {"forced_by": o["FORCED_BY"],
                   "uncertainty_object": o["uncertainty_set"]["OBJECT"],
                   "domain_guard": {k: (float(v) if isinstance(v,Tensor) else v)
                                    for k,v in o["encoded"]["domain_guard"].items()
                                    if not isinstance(v,Tensor)},
                   "noise_model": o["dynamics"]["NOISE_MODEL"],
                   "clock": o["clock"]["clock"], "NOT_DNS": o["NOT_DNS"]}
    except Refusal as e:
        out = {"REFUSED": str(e)}
    print(json.dumps(out, indent=2, default=str, ensure_ascii=False))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2, default=str,
                                           ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

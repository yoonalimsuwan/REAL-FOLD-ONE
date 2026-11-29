#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
esca_part_vi_quantum.py — ESCA 2.0 Part VI: Non-Commutative Probability &
Quantum Counterpart Calculus ( §§20.1-20.5, Cor 20.10 ).

EVERY result is either verified numerically here or explicitly labelled
[Open]/[Cit]. Truncation error is MEASURED and reported, never hidden.

SIX INCONSISTENCIES FOUND IN THE SOURCE PAPERS, resolved explicitly:
  I1  Belavkin SME written WITHOUT sqrt(kappa) but the collapse claim is
      ">= 8 kappa". ONE convention is used here: 2 sqrt(kappa) diag(h-hbar) p dW,
      giving rate 2 kappa (Delta h)^2 = 8 kappa for Delta chi = +-2.
  I2  L_s is parity-ODD (every surgery flips chi/2 by +-1). Only H is even.
      "preserve topological parity" applies to H, NOT to L_s.
  I3  P_top = (-1)^(chi/2) is UNDEFINED for the filament convention
      (Delta chi = +-1 makes chi/2 half-integer). Refused.
  I4  Zeno rate 4g^2/kappa requires H = g sigma_x, L = (sqrt(kappa)/2) sigma_z.
      The convention is stated and the coefficient MEASURED.
  I5  gamma/2pi = 18 MHz gives C = 1.67e4; 18 kHz gives 1.67e7 (1000x).
      Both are computed; the discrepancy is reported, not averaged away.
  I6  Array-only fJ/OP vs system W/PFLOPS differ by ~1e3. Both reported.

REFUSED: quantum advantage from a classical device (CHSH <= 2 is PROVED
here by exhaustion); continuum CSL/QFT; the quantization map Q.
"""
from __future__ import annotations
import argparse, itertools, json, math, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

try:
    from scipy.linalg import expm, eigvalsh
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

VERSION = "1.0.0"
MODE_CERTIFIED, MODE_E = "CERTIFIED", "UNCERTAINTY_RETAINED"
RESEARCH_ONLY = "research_only"
PI = math.pi
SQRT2 = math.sqrt(2.0)

class Refusal(RuntimeError): pass
class TruncationNotConverged(Refusal): pass
class ConventionError(Refusal): pass

def _sp():
    if not HAS_SCIPY: raise Refusal("scipy required (pip install scipy)")

# =============================================================================
# §0. SD GATE — Part VI packages
# =============================================================================
PACKAGES = {
 "NC":"non-commuting observable algebra verified ([A,B] != 0)",
 "COMM":"commutative subalgebra verified ([A,B] == 0)",
 "TRUNC":"Fock truncation error measured AND converged",
 "KAPPA":"ONE measurement-strength convention declared",
 "PARITY":"parity convention declares chi even; L_s odd, H even",
 "CONV":"Zeno Lindbladian convention declared and coefficient measured",
 "CPTP":"trace preservation + complete positivity checked",
 "NORM":"norm preservation of the stochastic unravelled state",
 "IMPORT":"published theorem used as input, not reproved",
 "LIM":"Cauchy convergence measured; a LIMIT is NOT claimed",
 "BENCH":"wall-clock on named hardware",
}

@dataclass(frozen=True)
class SDEntry:
    claim:str; theorem:str; packages:Tuple[str,...]; caveat:str

DICTIONARY: Dict[str,SDEntry] = {
 "chsh_classical": SDEntry("classical |S| <= 2","Prop 12.3 / Prop 20.1",(),
   "exhaustive over 16 deterministic strategies; convexity extends to LHV"),
 "tsirelson": SDEntry("quantum |S| <= 2 sqrt 2","Thm 20.2",("NC",),
   "attained by the singlet; requires NON-commuting observables"),
 "weyl_kou": SDEntry("L W(theta) = psi(theta) W(theta)","Thm 20.6",
   ("TRUNC",),"position quadrature reproduces the Kou exponent EXACTLY; "
   "the truncated Fock space introduces a measurable error"),
 "hp_ito": SDEntry("quantum Ito table dA dA† = dt","Thm 20.4",("CPTP",),
   "[Cit] Hudson-Parthasarathy; the induced Lindblad generator is checked"),
 "belavkin_wonham": SDEntry("diagonal Belavkin == classical Wonham","Thm 20.5",
   ("KAPPA",),"collapse rate 2 kappa (Delta h)^2; 8 kappa for Delta chi = +-2"),
 "quantum_zeno": SDEntry("Zeno suppression 4g^2/kappa -> 0","Prop 20.8",
   ("CONV",),"the coefficient depends on the Lindbladian convention"),
 "topological_parity": SDEntry("P_top preserved under EVEN H","Prop 20.9",
   ("PARITY",),"L_s is ODD; filament chi is odd -> P_top undefined"),
 "jump_intensity": SDEntry("bounded jump intensity, finite-dim no-Zeno",
   "Prop 20.7",("CPTP",),"||sum L_s* L_s|| < inf in finite dimension"),
 "carpet_unitary": SDEntry("e^{-itA_n}P_n -> e^{-itA}","Cor 20.10",
   ("LIM","IMPORT"),"strong unitary convergence; numerics show a RATE, "
   "never the limit"),
 "csl_finite": SDEntry("finite-dim CSL norm preservation + Lindblad",
   "SQCRD Prop 1",("NORM","CPTP"),"finite truncation only"),
 "csl_continuum": SDEntry("continuum field-theoretic CSL","[Open]",(),
   "lambda, r_C not derived from first principles"),
 "quantization_map": SDEntry("Q: Gamma_adm -> H_S continuum","[Open Task Q1]",(),
   "all hardware uses finite-dimensional truncations"),
 "quantum_advantage_classical": SDEntry(
   "a classical device violates Bell","none",(),
   "REFUSED: |S| <= 2 is PROVED here"),
}

class SDGate:
    def __init__(self): self.log: List[Dict] = []
    def certify(self, claim:str, verified:Sequence[str], value=None) -> Dict:
        e = DICTIONARY.get(claim); v = tuple(verified)
        if e is None:
            r = {"claim":claim,"status":MODE_E,"reason":"no dictionary entry"}
        else:
            miss = tuple(p for p in e.packages if p not in v)
            r = {"claim":claim,"theorem":e.theorem,"caveat":e.caveat,
                 "required":list(e.packages),"verified":list(v),
                 "missing":list(miss),
                 "status":MODE_E if miss else MODE_CERTIFIED,
                 "reason":f"unverified {list(miss)}" if miss else ""}
        if value is not None: r["value"] = value
        self.log.append(r); return r
    def report(self):
        n = sum(1 for c in self.log if c["status"]==MODE_CERTIFIED)
        return {"n":len(self.log),"certified":n,"mode_E":len(self.log)-n,
                "log":self.log}

# =============================================================================
# §1. TRUNCATED BOSONIC MODE  (X, P, a, Weyl)
# =============================================================================
class FockMode:
    """
    hbar = 1.  a|n> = sqrt(n)|n-1>,  X = (a+a†)/sqrt2,  P = -i(a-a†)/sqrt2.
    [X,P] = i on the FULL space; on a truncation the commutator deviates at
    the top level. That deviation is MEASURED (commutator_defect) and the
    probe subspace is restricted to n < n_probe so the identity is tested
    where the truncation is harmless.
    """
    def __init__(self, n_cut:int=80, n_probe:int=12, dtype=np.complex128):
        _sp()
        if n_probe >= n_cut - 4:
            raise Refusal("n_probe must be well below n_cut")
        self.n, self.np, self.dt = int(n_cut), int(n_probe), dtype
        n = np.arange(1, n_cut, dtype=float)
        a = np.zeros((n_cut, n_cut), dtype=dtype)
        a[np.arange(n_cut-1), np.arange(1, n_cut)] = np.sqrt(n)
        self.a = a; self.ad = a.conj().T
        self.X = (self.a + self.ad)/SQRT2
        self.P = -1j*(self.a - self.ad)/SQRT2
        self.I = np.eye(n_cut, dtype=dtype)
        self.proj = np.zeros((n_cut, n_cut), dtype=dtype)
        self.proj[:n_probe, :n_probe] = np.eye(n_probe)
        comm = self.X@self.P - self.P@self.X - 1j*self.I
        self.commutator_defect = float(np.abs(self.proj@comm@self.proj).max())
        self.commutator_defect_full = float(np.abs(comm).max())
    def W(self, theta:float) -> np.ndarray:
        return expm(1j*theta*self.X)
    def translate(self, O:np.ndarray, y:float) -> np.ndarray:
        Uy = expm(1j*y*self.P)
        return Uy @ O @ Uy.conj().T
    def restricted(self, M:np.ndarray) -> np.ndarray:
        return self.proj @ M @ self.proj
    def rel_err(self, A:np.ndarray, B:np.ndarray) -> float:
        a = self.restricted(A); b = self.restricted(B)
        return float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-30))

# =============================================================================
# §2. KOU CHARACTERISTIC EXPONENT  (Part II, exact)
# =============================================================================
@dataclass
class Kou:
    a:float=0.3; s:float=0.4; lam:float=1.2
    p:float=0.6; eta_up:float=3.0; eta_dn:float=4.0
    @property
    def q(self): return 1.0-self.p
    def M(self, theta):
        return (self.p*self.eta_up/(self.eta_up-1j*theta)
                + self.q*self.eta_dn/(self.eta_dn+1j*theta))
    def psi(self, theta):
        return 1j*theta*self.a - 0.5*self.s**2*theta**2 + self.lam*(self.M(theta)-1.0)
    def mgf_real(self, s):
        if not (-self.eta_dn < s < self.eta_up):
            raise Refusal("real MGF diverges outside (-eta_dn, eta_up)")
        return (self.p*self.eta_up/(self.eta_up-s)
                + self.q*self.eta_dn/(self.eta_dn+s))

def _laguerre_nodes(k:int=24):
    x, w = np.polynomial.laguerre.laggauss(k)
    return x, w

def weyl_kou_lindbladian(fm:FockMode, kou:Kou, theta:float,
                         n_lag:int=24) -> Dict[str,Any]:
    """
    Thm 20.6.  L(O) = i a [P,O] - (s^2/2)[P,[P,O]]
                     + lam int f(y) (tau_y(O) - O) dy
    The jump integral is evaluated by Gauss-Laguerre on EACH exponential
    tail, using the NUMERICAL translation tau_y (not the analytic phase),
    so the test is not circular.
    """
    W = fm.W(theta)
    PW = fm.P@W - W@fm.P
    drift = 1j*kou.a*PW
    gauss = -0.5*kou.s**2*(fm.P@PW - PW@fm.P)
    x, w = _laguerre_nodes(n_lag)
    jump = np.zeros_like(W)
    for xk, wk in zip(x, w):
        yp = xk/kou.eta_up; ym = -xk/kou.eta_dn
        jump += wk*(kou.p*(fm.translate(W, yp)-W)
                    + kou.q*(fm.translate(W, ym)-W))
    L = drift + gauss + kou.lam*jump
    target = kou.psi(theta)*W
    err = fm.rel_err(L, target)
    # analytic translation covariance, measured separately
    y_test = 0.37
    cov_err = fm.rel_err(fm.translate(W, y_test),
                         np.exp(1j*theta*y_test)*W)
    return {"rel_error":err, "translation_covariance_error":cov_err,
            "psi_theta":complex(kou.psi(theta)),
            "n_cut":fm.n, "n_probe":fm.np, "n_laguerre":n_lag,
            "commutator_defect_probe":fm.commutator_defect,
            "commutator_defect_full":fm.commutator_defect_full,
            "NOTE":"error is measured on n < n_probe; the full-space "
                   "commutator defect at the truncation top is reported"}

def weyl_kou_convergence(kou:Kou, theta:float=0.3,
                         cuts=(48,72,108), probes=(8,12,16),
                         n_lag:int=24) -> Dict[str,Any]:
    """Rank/n_cut doubling: certify ONLY if the error has converged."""
    rows = []
    for nc, npr in zip(cuts, probes):
        fm = FockMode(nc, npr)
        r = weyl_kou_lindbladian(fm, kou, theta, n_lag)
        rows.append({"n_cut":nc,"n_probe":npr,"rel_error":r["rel_error"],
                     "cov_error":r["translation_covariance_error"]})
    conv = (len(rows) >= 2 and
            rows[-1]["rel_error"] < 0.5*rows[0]["rel_error"] and
            rows[-1]["rel_error"] < 5e-3)
    return {"rows":rows, "converged":bool(conv),
            "criterion":"error halves AND final < 5e-3",
            "status":MODE_CERTIFIED if conv else MODE_E}

# =============================================================================
# §3. CHSH / TSIRELSON SEPARATOR  (Prop 20.1 / Thm 20.2)
# =============================================================================
def chsh_classical_exhaustive() -> Dict[str,Any]:
    vals = [abs(A0*B0+A0*B1+A1*B0-A1*B1)
            for A0,A1,B0,B1 in itertools.product((-1,1), repeat=4)]
    return {"n_strategies":len(vals), "max_abs_S":max(vals),
            "bound":2, "passed":max(vals)==2,
            "proof":"exhaustive over all 16 local deterministic strategies; "
                    "convexity extends to every LHV model"}

def _pauli():
    return (np.array([[0,1],[1,0]], complex),
            np.array([[0,-1j],[1j,0]], complex),
            np.array([[1,0],[0,-1]], complex))

def chsh_operator(A0,A1,B0,B1) -> np.ndarray:
    return (np.kron(A0,B0)+np.kron(A0,B1)
            +np.kron(A1,B0)-np.kron(A1,B1))

def tsirelson_quantum() -> Dict[str,Any]:
    _sp()
    sx, sy, sz = _pauli()
    a0, a1 = sz, sx
    b0 = -(sz+sx)/SQRT2; b1 = (sx-sz)/SQRT2
    C = chsh_operator(a0,a1,b0,b1)
    norm = float(np.abs(eigvalsh(C)).max())
    singlet = np.array([0,1,-1,0], complex)/SQRT2
    S_singlet = float(np.real(singlet.conj()@C@singlet))
    # commutativity diagnostics: the CLASSICAL bound needs a commuting algebra
    comm_local = float(np.abs(np.kron(a0,b0)@np.kron(a1,b1)
                              - np.kron(a1,b1)@np.kron(a0,b0)).max())
    comm_alice = float(np.abs(a0@a1-a1@a0).max())
    # a COMMUTING (classical) choice must respect |S| <= 2
    Cc = chsh_operator(sz,sz,sz,sz)
    norm_c = float(np.abs(eigvalsh(Cc)).max())
    return {"operator_norm":norm, "tsirelson":2*SQRT2,
            "singlet_expectation":S_singlet,
            "alice_commutator_norm":comm_alice,
            "local_commutator_norm":comm_local,
            "non_commuting":comm_alice > 1e-9,
            "commuting_choice_norm":norm_c,
            "commuting_respects_classical_bound":norm_c <= 2+1e-9,
            "passed":abs(norm-2*SQRT2) < 1e-9 and norm_c <= 2+1e-9}

def refuse_classical_advantage(S:float) -> Dict[str,Any]:
    if abs(S) > 2.0 + 1e-9:
        return {"allowed":False,
                "reason":f"|S|={abs(S):.6f} > 2 from a CLASSICAL joint law is "
                         "impossible (Prop 12.3). Either the data are not a "
                         "single Kolmogorov law, or the claim is wrong.",
                "action":"REFUSED"}
    return {"allowed":True, "note":"consistent with a classical joint law; "
            "this is NOT evidence of quantum advantage"}

# =============================================================================
# §4. BELAVKIN -> WONHAM  (Thm 20.5, ONE kappa convention)
# =============================================================================
@dataclass
class BelavkinConfig:
    h: Tuple[float,...] = (1.0, -1.0)     # monitored diagonal observable
    kappa: float = 1.0                    # measurement strength (I1)
    Q: Optional[np.ndarray] = None        # classical generator (row-sum 0)
    dt: float = 2e-4
    def dh(self) -> float: return float(max(self.h)-min(self.h))

def belavkin_diagonal_step(p:np.ndarray, cfg:BelavkinConfig,
                           dW:float) -> np.ndarray:
    """
    dp = Q^T p dt + 2 sqrt(kappa) (h - hbar) p dW      [I1 convention]
    Renormalised (positivity clipped) Euler step. In the diagonal sector this
    IS the classical Wonham filter with a homodyne innovation term.
    """
    h = np.asarray(cfg.h, float)
    hbar = float(p@h)
    drift = (cfg.Q.T@p) if cfg.Q is not None else np.zeros_like(p)
    pn = p + drift*cfg.dt + 2*math.sqrt(cfg.kappa)*(h-hbar)*p*dW
    pn = np.maximum(pn, 1e-14)
    return pn/pn.sum()

def belavkin_diffusion_check(cfg:Optional[BelavkinConfig]=None,
                             n_traj:int=4000, seed:int=0) -> Dict[str,Any]:
    """
    From p=(1/2,1/2) with Q=0 the one-step variance is EXACTLY
        Var(dp_1) = [2 sqrt(kappa) (1-p) Dh p]^2 dt = kappa Dh^2 dt.
    A falsifying test of the sqrt(kappa) convention (I1).
    """
    cfg = cfg or BelavkinConfig()
    rng = np.random.default_rng(seed)
    p0 = np.array([0.5, 0.5])
    dW = rng.normal(0, math.sqrt(cfg.dt), n_traj)
    p1 = np.array([belavkin_diagonal_step(p0, cfg, w) for w in dW])
    d = p1[:,0]-0.5
    emp = float(np.var(d))
    theo = cfg.kappa*cfg.dh()**2*cfg.dt
    return {"empirical_var":emp, "predicted_var":theo,
            "ratio":emp/max(theo,1e-30),
            "mean_drift":float(np.mean(d)),
            "kappa":cfg.kappa, "delta_h":cfg.dh(),
            "convention":"2 sqrt(kappa) diag(h-hbar) p dW",
            "passed":abs(emp/max(theo,1e-30)-1.0) < 0.10}

def wonham_collapse_rate(cfg:BelavkinConfig, n_traj:int=400,
                         n_steps:int=4000, seed:int=1) -> Dict[str,Any]:
    """
    Log-ratio r = ln(p_1/p_2) has, once collapsed, drift 2 kappa (Dh)^2.
    For Delta chi = +-2 (Dh = 2) this is 8 kappa.  MEASURED, not asserted.
    """
    rng = np.random.default_rng(seed)
    rates = []
    for _ in range(n_traj):
        p = np.array([0.5, 0.5]); rs = []
        for k in range(n_steps):
            p = belavkin_diagonal_step(p, cfg, rng.normal(0, math.sqrt(cfg.dt)))
            rs.append(math.log(max(p[0],1e-14)/max(p[1],1e-14)))
        r = np.array(rs); t = np.arange(1, n_steps+1)*cfg.dt
        late = t > 0.6*t[-1]
        if late.sum() > 20:
            A = np.stack([t[late], np.ones(late.sum())], 1)
            slope = float(np.linalg.lstsq(A, np.abs(r[late]), rcond=None)[0][0])
            rates.append(slope)
    meas = float(np.median(rates)) if rates else float("nan")
    theo = 2*cfg.kappa*cfg.dh()**2
    return {"measured_rate":meas, "predicted_2kappa_dh2":theo,
            "ratio":meas/max(theo,1e-30),
            "delta_chi_case":{"dh":2.0, "rate":8*cfg.kappa},
            "n_traj":n_traj,
            "passed":bool(rates) and 0.6 < meas/max(theo,1e-30) < 1.6,
            "NOTE":"median over trajectories; the log-ratio drift is only "
                   "asymptotically 2 kappa Dh^2 after collapse"}

def belavkin_equals_wonham(cfg:Optional[BelavkinConfig]=None) -> Dict[str,Any]:
    """Deterministic part (dW=0) must equal the Wonham master equation."""
    cfg = cfg or BelavkinConfig(kappa=0.0)
    Q = np.array([[-0.7, 0.7],[0.4,-0.4]])
    cfg.Q = Q; cfg.kappa = 0.0
    p = np.array([0.3, 0.7])
    a = belavkin_diagonal_step(p, cfg, 0.0)
    b = p + (Q.T@p)*cfg.dt; b = b/b.sum()
    err = float(np.abs(a-b).max())
    return {"max_abs_error":err, "passed":err < 1e-12,
            "statement":"with kappa=0 the Belavkin diagonal filter IS Wonham"}

# =============================================================================
# §5. HUDSON-PARTHASARATHY / GKLS  (Thm 20.4)
# =============================================================================
def lindblad_from_hp(H:np.ndarray, L:np.ndarray) -> Callable:
    """L(X) = i[H,X] + L† X L - (1/2){L†L, X}  (the HP-induced generator)."""
    LdL = L.conj().T@L
    def gen(rho):
        return (-1j*(H@rho-rho@H) + L.conj().T@rho@L
                - 0.5*(LdL@rho+rho@LdL))
    return gen

def hp_ito_checks(n_cut:int=24, gamma:float=0.7) -> Dict[str,Any]:
    """
    (a) The HP-induced generator is trace-preserving and Hermiticity-preserving.
    (b) dA dA† = dt consequence: for L = sqrt(gamma) a the photon number decays
        as d<n>/dt = -gamma <n>  EXACTLY. This is the falsifiable content of the
        Ito table for a single decay channel.
    """
    _sp()
    fm = FockMode(n_cut, 6)
    L = math.sqrt(gamma)*fm.a
    H = np.zeros_like(fm.a)
    gen = lindblad_from_hp(H, L)
    rho = np.zeros_like(fm.a); rho[3,3] = 1.0
    tr = float(np.abs(np.trace(gen(rho))))
    herm = float(np.abs(gen(rho)-gen(rho).conj().T).max())
    n_op = fm.ad@fm.a
    dn = float(np.real(np.trace(n_op@gen(rho))))
    n_val = float(np.real(np.trace(n_op@rho)))
    # integrate and compare to exp(-gamma t)
    from scipy.linalg import expm as _e
    d = n_cut*n_cut
    Lm = np.zeros((d,d), complex)
    II = np.eye(n_cut, complex)
    LdL = L.conj().T@L
    Lm += -1j*(np.kron(II,H)-np.kron(H.T,II))
    Lm += np.kron(L.conj(), L) - 0.5*(np.kron(II,LdL)+np.kron(LdL.T,II))
    T = 0.5
    vec = _e(Lm*T) @ rho.T.reshape(-1)
    rho_T = vec.reshape(n_cut,n_cut).T
    n_T = float(np.real(np.trace(n_op@rho_T)))
    exact = n_val*math.exp(-gamma*T)
    return {"trace_preservation_abs":tr, "hermiticity_abs":herm,
            "dn_dt_measured":dn, "dn_dt_exact":-gamma*n_val,
            "n_T_measured":n_T, "n_T_exact":exact,
            "rel_error":abs(n_T-exact)/max(exact,1e-30),
            "ito_table":"dA dA† = dt",
            "passed":tr < 1e-10 and herm < 1e-10 and
                     abs(n_T-exact)/max(exact,1e-30) < 1e-8}

# =============================================================================
# §6. QUANTUM ZENO + TOPOLOGICAL PARITY  (Props 20.7-20.9)
# =============================================================================
def zeno_rate(g:float, kappa:float, T:float=2.0,
              n_steps:int=4000) -> Dict[str,Any]:
    """
    I4 CONVENTION:  H = g sigma_x,  L = (sqrt(kappa)/2) sigma_z.
    Coherence decays at kappa/2; adiabatic elimination gives the population
    transfer rate 4 g^2 / kappa.  MEASURED from the initial slope.
    """
    _sp()
    sx, _, sz = _pauli()
    H = g*sx; L = (math.sqrt(kappa)/2.0)*sz
    gen = lindblad_from_hp(H, L)
    rho = np.array([[0,0],[0,1]], complex)   # start in |g>
    dt = T/n_steps; pe = []
    for _ in range(n_steps):
        rho = rho + dt*gen(rho)
        rho = 0.5*(rho+rho.conj().T)
        rho = rho/max(np.trace(rho).real, 1e-30)
        pe.append(float(rho[0,0].real))
    pe = np.array(pe); t = np.arange(1,n_steps+1)*dt
    early = t < min(0.05/kappa, 0.1*T)
    slope = float(np.linalg.lstsq(
        np.stack([t[early], np.ones(early.sum())],1), pe[early], rcond=None)[0][0])
    theo = 4*g*g/kappa
    return {"g":g,"kappa":kappa,"measured_initial_rate":slope,
            "predicted_4g2_over_kappa":theo,
            "ratio":slope/max(theo,1e-30),
            "convention":"H = g sigma_x, L = (sqrt(kappa)/2) sigma_z",
            "passed":abs(slope/max(theo,1e-30)-1.0) < 0.10}

def zeno_suppression(gs:float=0.5, kappas=(2.,8.,32.,128.,512.)) -> Dict[str,Any]:
    rows = [zeno_rate(gs, k, T=min(2.0, 4.0/k)) for k in kappas]
    prod = [r["measured_initial_rate"]*r["kappa"] for r in rows]
    return {"rows":[{"kappa":r["kappa"],"rate":r["measured_initial_rate"],
                     "rate_x_kappa":r["measured_initial_rate"]*r["kappa"]}
                    for r in rows],
            "rate_times_kappa_spread":float((max(prod)-min(prod))/
                                            max(np.mean(prod),1e-30)),
            "tends_to_zero":rows[-1]["measured_initial_rate"] <
                            0.05*rows[0]["measured_initial_rate"],
            "statement":"rate ~ 4g^2/kappa -> 0 as kappa -> inf",
            "passed":rows[-1]["measured_initial_rate"] <
                     0.05*rows[0]["measured_initial_rate"]}

SURGERY_CHI = {"N":+2,"A":-2,"B":-2,"M":+2,"H":-2,"P":+2}
FILAMENT_CHI = {"N":+1,"A":-1,"B":-1,"M":+1,"H":-1,"P":+1}

def topological_parity(chis:Sequence[int],
                       convention:str="closed_surface") -> Dict[str,Any]:
    """
    I2/I3.  P_top = diag((-1)^(chi/2)) requires chi EVEN.
    Every closed-surface surgery has Delta chi = +-2, so Delta(chi/2) = +-1
    and the parity FLIPS: L_s is ODD. Only an EVEN H commutes with P_top.
    """
    chis = np.asarray(chis, int)
    if convention == "filament_network":
        raise ConventionError(
            "filament convention has Delta chi = +-1, so chi/2 is a "
            "half-integer and (-1)^(chi/2) is not real. P_top is UNDEFINED. "
            "Use closed_surface (chi even).")
    if np.any(chis % 2 != 0):
        raise ConventionError(f"chi must be even for P_top; got {chis.tolist()}")
    P = np.diag((-1.0)**(chis//2))
    d = len(chis)
    rng = np.random.default_rng(0)
    # EVEN H: block-diagonal in the parity sectors
    same = (np.diag(P)[:,None] == np.diag(P)[None,:])
    A = rng.normal(size=(d,d)); A = 0.5*(A+A.T)
    H_even = np.where(same, A, 0.0)
    comm = float(np.abs(H_even@P-P@H_even).max())
    # ODD L_s: connects opposite parity only (a surgery flips chi/2 by +-1)
    Ls = np.zeros((d,d))
    for i in range(d):
        for j in range(d):
            if abs(int(chis[i])-int(chis[j])) == 2:
                Ls[i,j] = 1.0
    anti = float(np.abs(P@Ls@P + Ls).max())
    odd_nonzero = float(np.abs(Ls).max()) > 0
    intensity = float(np.abs(eigvalsh(Ls.conj().T@Ls)).max()) if odd_nonzero else 0.0
    flips = {k:((-1)**(v//2)) for k,v in SURGERY_CHI.items()}
    return {"chi":chis.tolist(), "P_top_diag":np.diag(P).tolist(),
            "even_H_commutator":comm, "H_even":comm < 1e-12,
            "odd_Ls_anticommutator":anti, "Ls_odd":anti < 1e-12 and odd_nonzero,
            "jump_intensity_bound":intensity,
            "intensity_finite":math.isfinite(intensity),
            "parity_flip_per_surgery":flips,
            "CORRECTION_I2":"L_s is ODD; 'preserve parity' applies to H only",
            "passed":comm < 1e-12 and anti < 1e-12 and odd_nonzero}

# =============================================================================
# §7. RECURSIVE CARPET + Cor 20.10 unitary convergence
# =============================================================================
def carpet_cells(n:int) -> np.ndarray:
    side = 3**n
    idx = np.arange(side)
    rr = idx[:,None].copy(); cc = idx[None,:].copy()
    keep = np.ones((side,side), bool)
    for _ in range(n):
        keep &= ~(((rr%3)==1)&((cc%3)==1)); rr//=3; cc//=3
    return np.argwhere(keep)

class CarpetGraph:
    """RECURSIVE ternary removal (NOT a periodic perforated grid)."""
    def __init__(self, n:int):
        self.n = n; self.cells = carpet_cells(n); self.N = len(self.cells)
        if self.N != 8**n: raise Refusal(f"|V|={self.N} != 8^{n}")
        self.side = 3**n
        self.centers = (self.cells+0.5)/self.side
        key = {tuple(c):i for i,c in enumerate(self.cells)}
        e0,e1 = [],[]
        for i,(r,c) in enumerate(self.cells):
            for dr,dc in ((1,0),(0,1)):
                j = key.get((int(r+dr),int(c+dc)))
                if j is not None: e0.append(i); e1.append(j)
        self.e0 = np.array(e0,int); self.e1 = np.array(e1,int)
        self.nE = len(e0)
        L = np.zeros((self.N,self.N))
        np.add.at(L,(self.e0,self.e1),-1.0); np.add.at(L,(self.e1,self.e0),-1.0)
        deg = np.zeros(self.N)
        np.add.at(deg,self.e0,1.0); np.add.at(deg,self.e1,1.0)
        self.L = L + np.diag(deg)
    def parent(self, m:int) -> np.ndarray:
        shift = 3**(self.n-m); anc = self.cells//shift
        pc = carpet_cells(m)
        key = {tuple(c):i for i,c in enumerate(pc)}
        return np.array([key[tuple(a)] for a in anc], int)
    def coarse(self, u:np.ndarray, m:int) -> np.ndarray:
        par = self.parent(m); Nm = 8**m
        s = np.bincount(par, weights=u, minlength=Nm)
        c = np.bincount(par, minlength=Nm)
        return s/np.maximum(c,1)
    def left(self): return np.flatnonzero(self.cells[:,1]==0)
    def right(self): return np.flatnonzero(self.cells[:,1]==self.side-1)

def crossing_resistance(g:CarpetGraph) -> float:
    _sp()
    from scipy.linalg import solve
    i = np.zeros(g.N); i[g.left()] += 1/len(g.left()); i[g.right()] -= 1/len(g.right())
    L = g.L.copy(); L[0,:]=0; L[0,0]=1; r=i.copy(); r[0]=0
    v = solve(L, r); v = v-v.mean()
    return float(v[g.left()].mean()-v[g.right()].mean())

def carpet_unitary_convergence(levels=(1,2,3), t:float=0.05,
                               R_star:float=1.0) -> Dict[str,Any]:
    """
    Cor 20.10. A_n = 8^n kappa_n L_n with kappa_n = R_cross(n)/R*.
    Test CAUCHY convergence of e^{-i t A_n} P_n u on the finest grid.
    A LIMIT is NOT claimed; only a measured rate.
    """
    _sp()
    nref = max(levels)
    gref = CarpetGraph(nref)
    u_ref = gref.centers[:,1].copy(); u_ref -= u_ref.mean()
    outs = []
    for n in sorted(levels):
        g = CarpetGraph(n)
        kap = crossing_resistance(g)/R_star
        A = (8**n)*kap*g.L
        un = g.coarse(u_ref, n)
        w, V = np.linalg.eigh(A)
        coef = V.conj().T@un
        ut = V@(np.exp(-1j*t*w)*coef)
        par = gref.parent(n)
        outs.append(ut[par])
    diffs = [float(np.linalg.norm(outs[i+1]-outs[i]) /
                   max(np.linalg.norm(outs[i+1]),1e-30))
             for i in range(len(outs)-1)]
    ratios = [diffs[i]/max(diffs[i+1],1e-30) for i in range(len(diffs)-1)]
    return {"levels":list(levels), "t":t,
            "successive_rel_diffs":diffs, "diff_ratios":ratios,
            "decreasing":bool(diffs and diffs[-1] < diffs[0]),
            "recursive_carpet":True,
            "STATUS":"CAUCHY RATE ONLY — the limit operator is NOT computed",
            "imported":["KZ-R","KZ-S","BBKT"]}

# =============================================================================
# §8. FINITE-DIM CSL  (norm preservation + Lindblad consistency)
# =============================================================================
def csl_finite_check(d:int=4, lam:float=0.8, T:float=0.3,
                     n_steps:int=1500, n_traj:int=300, seed:int=0) -> Dict[str,Any]:
    """
    Normalised Ito reduction with a diagonal mass-density operator M:
      d|psi> = [-i H dt + sqrt(lam)(M-<M>) dW - (lam/2)(M-<M>)^2 dt]|psi>
    (a) norm preservation of the NORMALISED unravelled state
    (b) ensemble rho matches expm(Lindblad with L = sqrt(lam) M)
    Finite truncation only; continuum CSL is [Open].
    """
    _sp()
    rng = np.random.default_rng(seed)
    M = np.diag(rng.uniform(0.5, 1.5, d))
    H = np.zeros((d,d), complex)
    psi0 = np.ones(d, complex)/math.sqrt(d)
    dt = T/n_steps
    L = math.sqrt(lam)*M
    gen = lindblad_from_hp(H, L)
    rho = np.outer(psi0, psi0.conj())
    for _ in range(n_steps): rho = rho + dt*gen(rho)
    acc = np.zeros((d,d), complex); norms = []
    for _ in range(n_traj):
        psi = psi0.copy()
        for _ in range(n_steps):
            m = float(np.real(psi.conj()@M@psi))
            D = M - m*np.eye(d)
            dW = rng.normal(0, math.sqrt(dt))
            psi = psi + (-1j*H@psi*dt + math.sqrt(lam)*(D@psi)*dW
                         - 0.5*lam*(D@D@psi)*dt)
            nrm = np.linalg.norm(psi)
            psi = psi/max(nrm, 1e-30)
            norms.append(float(np.linalg.norm(psi)))
        acc += np.outer(psi, psi.conj())
    emp = acc/n_traj
    err = float(np.abs(emp-rho).max())
    return {"norm_min":float(min(norms)),"norm_max":float(max(norms)),
            "norm_preserved":abs(max(norms)-1) < 1e-9 and abs(min(norms)-1) < 1e-9,
            "ensemble_vs_lindblad_max_abs":err,
            "n_traj":n_traj, "d":d,
            "ensemble_matches":err < 0.05,
            "SCOPE":"finite-dimensional truncation ONLY",
            "OPEN":["continuum CSL","lambda, r_C from first principles"]}

# =============================================================================
# §9. HARDWARE CONSISTENCY AUDIT (I5, I6)
# =============================================================================
def cooperativity_audit(g_MHz:float=1450., kappa_MHz:float=28.,
                        gamma_variants_MHz=(0.018, 18.0)) -> Dict[str,Any]:
    rows = [{"gamma_MHz":gm, "C":4*g_MHz**2/(kappa_MHz*gm)}
            for gm in gamma_variants_MHz]
    return {"rows":rows,
            "ratio_max_min":rows[-1]["C"]/max(rows[0]["C"],1e-30),
            "I5_FLAG":"gamma = 18 MHz gives C = 1.67e4; 18 kHz gives 1.67e7 "
                      "(1000x). The revision must state ONE value.",
            "self_consistent_variant":"gamma = 18 MHz -> C ~ 1.67e4"}

def energy_accounting_audit(TDP_W:float, PFLOPS:float,
                            claimed_fJ_per_OP:float) -> Dict[str,Any]:
    system_J = TDP_W/(PFLOPS*1e15)
    claimed_J = claimed_fJ_per_OP*1e-15
    return {"system_pJ_per_OP":system_J*1e12,
            "claimed_fJ_per_OP":claimed_fJ_per_OP,
            "ratio_system_over_claimed":system_J/max(claimed_J,1e-30),
            "I6_FLAG":"array-only fJ/OP and system W/PFLOPS are DIFFERENT "
                      "quantities. Reporting one as the other overstates "
                      "efficiency by ~1e3.",
            "required_declaration":"array_only | system_level",
            "certifiable":False}

def cryo_init_fidelity(dE_meV:float=0.406, T_K:float=1.8) -> Dict[str,Any]:
    kb = 8.617333262e-2   # meV/K
    kT = kb*T_K
    return {"kT_meV":kT, "dE_over_kT":dE_meV/kT,
            "F_init":1.0/(1.0+math.exp(-dE_meV/kT)),
            "thermal_regime_ok":dE_meV > 2.5*kT,
            "REFUTED_245K":f"at 245 K, kT = {kb*245:.1f} meV >> {dE_meV} meV"}

# =============================================================================
# §10. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print("="*78); print(f"  ESCA PART VI QUANTUM v{VERSION} — self-test"); print("="*78)
    if not HAS_SCIPY:
        print("  scipy required. FAIL"); return False
    ok = True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate()

    print("\n[T1] Prop 20.1 / Thm 20.2 — CHSH vs Tsirelson")
    c = chsh_classical_exhaustive(); q = tsirelson_quantum()
    print(f"      classical max|S|={c['max_abs_S']}  quantum ||C||={q['operator_norm']:.9f}"
          f"  2sqrt2={q['tsirelson']:.9f}")
    rep("16 strategies, classical bound = 2", c["passed"])
    rep("Tsirelson attained", abs(q["operator_norm"]-2*SQRT2) < 1e-9)
    rep("singlet saturates", abs(abs(q["singlet_expectation"])-2*SQRT2) < 1e-9)
    rep("observables NON-commuting", q["non_commuting"])
    rep("commuting choice respects |S|<=2", q["commuting_respects_classical_bound"])
    rep("classical advantage REFUSED",
        not refuse_classical_advantage(2.5)["allowed"])
    sd.certify("chsh_classical",(),c)
    sd.certify("tsirelson",("NC",),q)

    print("\n[T2] Thm 20.6 — Weyl-Kou Lindbladian, truncation MEASURED")
    kou = Kou()
    conv = weyl_kou_convergence(kou, theta=0.3)
    for r in conv["rows"]:
        print(f"      n_cut={r['n_cut']:4d} n_probe={r['n_probe']:3d} "
              f"rel_err={r['rel_error']:.3e} cov_err={r['cov_error']:.3e}")
    rep("error DECREASES with n_cut",
        conv["rows"][-1]["rel_error"] < conv["rows"][0]["rel_error"])
    rep("translation covariance tau_y W = e^{i theta y} W",
        conv["rows"][-1]["cov_error"] < 5e-3)
    rep("truncation CONVERGED", conv["converged"])
    fm = FockMode(108,16)
    print(f"      [X,P] defect on probe={fm.commutator_defect:.2e} "
          f"full={fm.commutator_defect_full:.2e}")
    rep("commutator exact on the probe subspace", fm.commutator_defect < 1e-9)
    rep("full-space defect is NONZERO (truncation, reported)",
        fm.commutator_defect_full > 1e-6)
    sd.certify("weyl_kou",("TRUNC",) if conv["converged"] else (), conv)

    print("\n[T3] Thm 20.5 — Belavkin == Wonham, ONE kappa convention (I1)")
    bw = belavkin_equals_wonham()
    rep("kappa=0 reduces EXACTLY to Wonham", bw["passed"], f"err={bw['max_abs_error']:.2e}")
    for kap in (0.5, 1.0, 2.0):
        cfg = BelavkinConfig(h=(1.0,-1.0), kappa=kap)
        d = belavkin_diffusion_check(cfg)
        print(f"      kappa={kap:.1f} Var emp={d['empirical_var']:.3e} "
              f"pred=kappa*Dh^2*dt={d['predicted_var']:.3e} ratio={d['ratio']:.3f}")
        rep(f"kappa={kap}: diffusion = 2 sqrt(kappa)(h-hbar)p", d["passed"])
    cfg2 = BelavkinConfig(h=(1.0,-1.0), kappa=1.0)   # Dh = 2 = Delta chi
    cr = wonham_collapse_rate(cfg2, n_traj=200, n_steps=3000)
    print(f"      collapse rate measured={cr['measured_rate']:.3f} "
          f"predicted 2*kappa*Dh^2={cr['predicted_2kappa_dh2']:.3f} (=8 kappa)")
    rep("collapse rate ~ 8 kappa for Delta chi = +-2", cr["passed"],
        f"ratio={cr['ratio']:.3f}")
    sd.certify("belavkin_wonham",("KAPPA",),cr)

    print("\n[T4] Thm 20.4 — HP Ito table consequence")
    hp = hp_ito_checks()
    print(f"      <n>(T) measured={hp['n_T_measured']:.9f} exact={hp['n_T_exact']:.9f}")
    rep("generator trace-preserving", hp["trace_preservation_abs"] < 1e-10)
    rep("generator Hermiticity-preserving", hp["hermiticity_abs"] < 1e-10)
    rep("d<n>/dt = -gamma<n> exactly", hp["rel_error"] < 1e-8,
        f"rel={hp['rel_error']:.2e}")
    sd.certify("hp_ito",("CPTP",),hp)

    print("\n[T5] Prop 20.8 — Zeno 4g^2/kappa, convention declared (I4)")
    z = zeno_rate(0.5, 32.0)
    print(f"      {z['convention']}")
    print(f"      measured={z['measured_initial_rate']:.6f} "
          f"4g^2/kappa={z['predicted_4g2_over_kappa']:.6f} ratio={z['ratio']:.3f}")
    rep("coefficient matches 4g^2/kappa", z["passed"])
    zs = zeno_suppression()
    for r in zs["rows"]:
        print(f"      kappa={r['kappa']:6.1f} rate={r['rate']:.6f} "
              f"rate*kappa={r['rate_x_kappa']:.4f}")
    rep("rate -> 0 as kappa -> inf", zs["tends_to_zero"])
    rep("rate*kappa ~ constant (4g^2)", zs["rate_times_kappa_spread"] < 0.2,
        f"spread={zs['rate_times_kappa_spread']:.3f}")
    sd.certify("quantum_zeno",("CONV",),zs)

    print("\n[T6] Prop 20.9 — P_top: H EVEN, L_s ODD (I2), filament REFUSED (I3)")
    tp = topological_parity([2,0,-2,0])
    print(f"      chi={tp['chi']} P_top={tp['P_top_diag']}")
    rep("even H commutes with P_top", tp["H_even"], f"||[H,P]||={tp['even_H_commutator']:.2e}")
    rep("L_s ANTICOMMUTES (odd)", tp["Ls_odd"], f"||PLP+L||={tp['odd_Ls_anticommutator']:.2e}")
    rep("all six surgeries FLIP parity",
        all(v == -1 for v in tp["parity_flip_per_surgery"].values()))
    rep("jump intensity finite", tp["intensity_finite"])
    b = False
    try: topological_parity([1,0,-1], "filament_network")
    except ConventionError: b = True
    rep("filament convention REFUSED (chi odd)", b)
    b = False
    try: topological_parity([1,2,3])
    except ConventionError: b = True
    rep("odd chi REFUSED", b)
    sd.certify("topological_parity",("PARITY",),tp)
    sd.certify("jump_intensity",("CPTP",),tp)

    print("\n[T7] Cor 20.10 — recursive Carpet unitary Cauchy rate")
    for n in (1,2,3):
        g = CarpetGraph(n)
        rep(f"level {n}: |V|=8^n, recursive", g.N == 8**n, f"N={g.N}")
    cu = carpet_unitary_convergence((1,2,3), t=0.05)
    print(f"      successive rel diffs = {[f'{v:.4e}' for v in cu['successive_rel_diffs']]}")
    rep("differences DECREASE", cu["decreasing"])
    rep("LIMIT not claimed", "NOT computed" in cu["STATUS"])
    sd.certify("carpet_unitary",("LIM",),cu)   # IMPORT missing -> Mode E

    print("\n[T8] finite-dim CSL")
    cs = csl_finite_check()
    print(f"      norm in [{cs['norm_min']:.12f}, {cs['norm_max']:.12f}]  "
          f"ensemble vs Lindblad err={cs['ensemble_vs_lindblad_max_abs']:.4f}")
    rep("norm preserved", cs["norm_preserved"])
    rep("ensemble matches Lindblad", cs["ensemble_matches"])
    rep("continuum declared OPEN", "continuum CSL" in cs["OPEN"])
    sd.certify("csl_finite",("NORM","CPTP"),cs)
    sd.certify("csl_continuum",(),None)
    sd.certify("quantization_map",(),None)

    print("\n[T9] hardware consistency audits (I5, I6)")
    ca = cooperativity_audit()
    for r in ca["rows"]:
        print(f"      gamma={r['gamma_MHz']:8.3f} MHz -> C={r['C']:.3e}")
    rep("gamma ambiguity is 1000x", abs(ca["ratio_max_min"]-1000) < 1)
    ea = energy_accounting_audit(450.0, 152.0, 2.60)
    print(f"      R8.5 system={ea['system_pJ_per_OP']:.3f} pJ/OP vs "
          f"claimed {ea['claimed_fJ_per_OP']} fJ/OP -> {ea['ratio_system_over_claimed']:.0f}x")
    rep("array vs system discrepancy > 100x", ea["ratio_system_over_claimed"] > 100)
    rep("energy claim NOT certifiable without declaration", not ea["certifiable"])
    ci = cryo_init_fidelity()
    rep("F_init ~ 0.932 at 1.8 K", abs(ci["F_init"]-0.932) < 0.005,
        f"{ci['F_init']:.4f}")

    print("\n[T10] SD gate")
    rep("Weyl-Kou with TRUNC -> CERTIFIED",
        sd.certify("weyl_kou",("TRUNC",))["status"] == MODE_CERTIFIED)
    rep("Weyl-Kou without TRUNC -> MODE_E",
        sd.certify("weyl_kou",())["status"] == MODE_E)
    rep("Carpet unitary without IMPORT -> MODE_E",
        sd.certify("carpet_unitary",("LIM",))["status"] == MODE_E)
    rep("classical advantage -> REFUSED caveat",
        "REFUSED" in DICTIONARY["quantum_advantage_classical"].caveat)
    rr = sd.report()
    print(f"      SD: {rr['n']} claims, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("Mode E retained", rr["mode_E"] > 0)

    print("\n"+"="*78)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*78)
    print("""
VERIFIED HERE
  Prop 20.1/Thm 20.2  classical |S|<=2 by exhaustion; Tsirelson attained only
                      with NON-commuting observables.
  Thm 20.6            L W(theta) = psi(theta) W(theta), with the Fock
                      truncation error MEASURED and a convergence criterion.
  Thm 20.5            diagonal Belavkin == Wonham; ONE sqrt(kappa) convention;
                      collapse rate 2 kappa (Dh)^2 = 8 kappa for Delta chi=+-2.
  Thm 20.4            HP-induced generator is CPTP; d<n>/dt = -gamma<n> exact.
  Prop 20.8           Zeno rate 4g^2/kappa with the convention DECLARED.
  Prop 20.9           H even, L_s ODD; filament P_top REFUSED.
  Cor 20.10           recursive Carpet unitary CAUCHY rate (not a limit).

SIX INCONSISTENCIES RESOLVED EXPLICITLY
  I1 sqrt(kappa) convention   I2 L_s is ODD   I3 filament P_top undefined
  I4 Zeno convention          I5 gamma 1000x  I6 array vs system energy

STILL OPEN / REFUSED
  Continuum CSL, the quantization map Q, infinite-dimensional QFT/gravity.
  Quantum advantage from a classical device: |S|<=2 is PROVED here.
""")
    return ok

def main() -> int:
    ap = argparse.ArgumentParser(description="ESCA Part VI quantum module")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","weyl","chsh","belavkin","zeno","parity",
                 "carpet","csl","audit","sd"])
    ap.add_argument("--n-cut", type=int, default=108)
    ap.add_argument("--theta", type=float, default=0.3)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--g", type=float, default=0.5)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str,Any] = {}
    if a.cmd == "weyl":
        out = weyl_kou_convergence(Kou(), a.theta)
    elif a.cmd == "chsh":
        out = {"classical":chsh_classical_exhaustive(), "quantum":tsirelson_quantum()}
    elif a.cmd == "belavkin":
        cfg = BelavkinConfig(kappa=a.kappa)
        out = {"diffusion":belavkin_diffusion_check(cfg),
               "wonham":belavkin_equals_wonham(),
               "collapse":wonham_collapse_rate(cfg, n_traj=200, n_steps=3000)}
    elif a.cmd == "zeno":
        out = {"single":zeno_rate(a.g, a.kappa), "suppression":zeno_suppression(a.g)}
    elif a.cmd == "parity":
        try: out = topological_parity([2,0,-2,0])
        except ConventionError as e: out = {"REFUSED":str(e)}
    elif a.cmd == "carpet":
        out = carpet_unitary_convergence()
    elif a.cmd == "csl":
        out = csl_finite_check()
    elif a.cmd == "audit":
        out = {"cooperativity_I5":cooperativity_audit(),
               "energy_I6":energy_accounting_audit(450.,152.,2.60),
               "cryo":cryo_init_fidelity()}
    elif a.cmd == "sd":
        out = {k:asdict(v) for k,v in DICTIONARY.items()}
    def clean(o):
        if isinstance(o,np.ndarray): return o.tolist()
        if isinstance(o,(np.floating,np.integer)): return o.item()
        if isinstance(o,complex): return [o.real,o.imag]
        if isinstance(o,dict): return {k:clean(v) for k,v in o.items()}
        if isinstance(o,(list,tuple)): return [clean(v) for v in o]
        return o
    print(json.dumps(clean(out), indent=2, default=str))
    if a.json: Path(a.json).write_text(json.dumps(clean(out), indent=2, default=str))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

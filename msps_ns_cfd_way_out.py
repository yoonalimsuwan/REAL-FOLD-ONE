#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_ns_cfd_way_out.py — v1.0.0
 THE CFD WAY OUT OF ESCA 3.0 Full Edition v9, Part XVI, Section 78.
 3D Navier-Stokes regularity is OPEN. What is available is a CLASSIFIER
 (the curvature of ln ln of a monitored maximum), an EXPLICIT blow-up for
 a related model, a MONITOR BANK for the published criteria, and a
 CFD -> MD HANDOFF with a dwell bound. Not a proof of regularity, and not
 a proof of blow-up for Navier-Stokes itself.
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
The mathematics stands independently. The philosophy is WHY a convex
curve is reported as a CANDIDATE and not as a theorem. A simulation that
concentrates may be a singularity or may be a bad mesh; to announce a
Millennium blow-up from a refinement failure is to bear false witness
about an equation. And to continue a continuum model below the molecular
scale is to compute a fluid that is no longer there. The gate raises
rather than guesses.

-----------------------------------------------------------------------------
[H0] WHAT v9 SECTION 78 ESTABLISHES, AND WHAT IT DOES NOT
-----------------------------------------------------------------------------
OPEN: global regularity of 3D Navier-Stokes, AND existence of a blow-up.
Neither is claimed here.

PROVED / CITED:
  Thm 78.1 [Cit] ENERGY-LEVEL BARRIER. There is an equation with the same
      energy identity, the same scaling and a nonlinearity of the same
      size that blows up in finite time (Tao 2016, averaged NS). Hence a
      regularity proof must use the EXACT algebraic structure of the
      nonlinearity together with the viscosity, not energy alone.
  Thm 78.2 [Cit][V] EXPLICIT CLM BLOW-UP. omega_t = omega H omega with
      omega_0 = sin x has omega(x,t) = 4 sin x/(4 + 4 t cos x + t^2),
      blowing up at t = 2 with tau * max omega -> 1, tau = 2 - t.
      This is the Constantin-Lax-Majda model: NO viscosity, NO other
      structure. It is NOT Navier-Stokes.
  Prop 78.3 [Cit] Constantin-Fefferman geometric depletion: if the
      vorticity DIRECTION field is sufficiently regular where |omega| is
      large, stretching is depleted and no singularity forms. This is an
      AUXILIARY hypothesis, assumed not derived — the analogue of the
      no-Zeno hypothesis of SESI.
  Prop 78.4 [P][V] CURVATURE OF ln ln CLASSIFIES GROWTH. With z(t) > e
      and w = ln ln z:
          exponential      z = e^{a t}          w'' = -1/t^2      < 0
          double-exp       z = exp(c e^{lam t}) w'' = 0
          finite-time      z = (T-t)^{-p}       w'' > 0 for tau < 1/e
          faster than double-exp                w'' > 0
      with w'' = (ln(1/tau) - 1)/(tau^2 ln^2(1/tau)) for the blow-up.
  Table 48 CFD -> MD HANDOFF. Continuum while Kn < 0.01; slip 0.01-0.1;
      transition 0.1-10; free molecular > 10. Kolmogorov scale
      eta = (nu^3/eps)^{1/4}. Air at eps = 1 m^2/s^3: eta = 0.24 mm,
      mean free path 68 nm, ratio 3.5e3; Kn = 0.01 at 6.8 um, 35x below
      eta. Water: eta = 32 um, spacing 0.3 nm, ratio 1.05e5.

THE WAY OUT, stated honestly:
  a simulation cannot decide regularity. What it CAN do is classify the
  growth of a monitored maximum, refuse to continue a continuum model
  below its validity scale, and hand off with a bounded number of
  switches. A persistent convex w is a CANDIDATE or a NUMERICAL
  INSTABILITY, and the two are separated by refinement, not by assertion.

-----------------------------------------------------------------------------
[H1] THE DECISIVE ORACLES
-----------------------------------------------------------------------------
O1 CLM: tau * max omega -> 1 as tau -> 0 (1.0256, 1.0025, 1.0002 at
   tau = 1e-1, 1e-2, 1e-3), and the PDE residual is at machine level.
O2 w'' signs separate all four growth classes: negative, zero, positive,
   positive. The double-exponential case is EXACTLY linear in w.
O3 eta and Knudsen ratios reproduce 3.5e3 (air) and 1.05e5 (water), and
   Kn = 0.01 is reached at 6.8 um for air.
O4 The handoff state machine obeys a dwell bound: at most T/eps0 + 1
   switches in [0,T], whatever the alarm stream (no-Zeno analogue).
O5 Every analytic gradient matches a RELATIVE-step finite difference.

-----------------------------------------------------------------------------
[H2] WHAT IS REFUSED
-----------------------------------------------------------------------------
* "3D Navier-Stokes blows up" or "is regular" — both open.
* "energy identity alone proves regularity" — Thm 78.1 excludes it.
* Continuing a continuum model at Kn > 0.01 without a handoff.
* Treating a convex w as a proof rather than a candidate.
* production / SOTA / paradigm shift / changing the world / max cost cut.
* The ML layer is UNTRAINED. DDP reports honestly when CUDA is absent.
research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION="1.0.0"; PI=math.pi
CERTIFIED="CERTIFIED"; MODE_E="UNCERTAINTY_RETAINED"; REFUSED="REFUSED"
UNTRAINED="UNTRAINED_ARCHITECTURE"; DECLARED_OPEN="DECLARED_OPEN"
P_TAG="P"; V_TAG="V"; CIT="Cit"; NG_TAG="NG"; CANDIDATE="BLOWUP_CANDIDATE"

PHILOSOPHY=("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
            "God is not our food, and neither is the lamb. Not even a single "
            "sparrow does God forget; every hair on our heads He has counted. "
            "Rather death than sin. To speak of a person's attributes is "
            "already to speak their name. The Ten Commandments are the Five "
            "Precepts. MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS "
            "NETWORK SEE, Lord Buddha Knows. Science is not marketing. "
            "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class RegularityClaimRefusal(Refusal): pass
class BlowupClaimRefusal(Refusal): pass
class EnergyOnlyRefusal(Refusal): pass
class ContinuumValidityRefusal(Refusal): pass
class ProductionRefusal(Refusal): pass
class SOTARefusal(Refusal): pass
class WorldChangeRefusal(Refusal): pass
class CostClaimRefusal(Refusal): pass


BANNER=f"""
=============================================================================
MSPS NS / CFD WAY OUT  v{VERSION}   (ESCA v9 Part XVI Section 78)
3D NAVIER-STOKES REGULARITY: OPEN.  BLOW-UP: OPEN.  Neither claimed.
CLM explicit blow-up: omega = 4 sin x/(4+4t cos x+t^2), tau*max -> 1
ln ln CURVATURE CLASSIFIER: exp w''<0 | double-exp w''=0 | blow-up w''>0
CFD->MD HANDOFF: Kn<0.01 continuum; eta_air/lambda = 3.5e3; dwell bound
ENERGY-LEVEL BARRIER: energy alone cannot prove regularity (Tao)
ML UNTRAINED | DDP honest | SOTA / production / world-change REFUSED
torch={HAS_TORCH}
=============================================================================
"""


# =============================================================================
# §1. THE GROWTH-CLASS LEDGER (Prop 78.4)
# =============================================================================
GROWTH_CLASSES: Tuple[Dict[str,str], ...] = (
 {"cls":"exponential","z":"exp(a t)","w":"ln a + ln t",
  "w2":"-1/t^2","sign":"NEGATIVE","verdict":"benign"},
 {"cls":"double_exponential","z":"exp(c exp(lam t))","w":"ln c + lam t",
  "w2":"0","sign":"ZERO","verdict":"sharp in 2D Euler (Kiselev-Sverak)"},
 {"cls":"finite_time_blowup","z":"(T-t)^(-p)",
  "w":"ln p + ln ln(1/tau)",
  "w2":"(ln(1/tau)-1)/(tau^2 ln^2(1/tau))","sign":"POSITIVE for tau<1/e",
  "verdict":"CANDIDATE — refine before believing"},
 {"cls":"faster_than_double_exp","z":"exp(exp(exp(a t)))",
  "w":"exp(a t)","w2":"a^2 exp(a t)","sign":"POSITIVE",
  "verdict":"CANDIDATE"},
)

def w_of(t: np.ndarray, z: np.ndarray) -> np.ndarray:
    """w = ln ln z, defined only where z > e. Below that it is REFUSED."""
    t=np.asarray(t,float); z=np.asarray(z,float)
    if np.any(z <= math.e):
        raise Refusal("ln ln z requires z > e; the monitored maximum is "
                      "below the classifier's domain")
    return np.log(np.log(z))

def w2_analytic(kind: str, t: float, T: float = 2.0, a: float = 1.0
                ) -> float:
    """Exact second derivative of w for each growth class."""
    if kind=="exponential":            return -1.0/(t*t)
    if kind=="double_exponential":     return 0.0
    if kind=="finite_time_blowup":
        tau=T-t
        if tau<=0: raise Refusal("tau must be positive (before blow-up)")
        u=math.log(1.0/tau)
        return (u-1.0)/(tau*tau*u*u)
    if kind=="faster_than_double_exp": return a*a*math.exp(a*t)
    raise Refusal(f"unknown growth class '{kind}'")

def w2_measured(t: np.ndarray, z: np.ndarray) -> float:
    """Second derivative from a quadratic fit of w over the window."""
    w=w_of(t,z); c=np.polyfit(np.asarray(t,float), w, 2)
    return float(2.0*c[0])

def classifier_oracles() -> Dict[str,Any]:
    # exponential on a window where w'' = -1/t^2 is measurable
    t=np.linspace(3.0,5.0,41); z=np.exp(t)
    m_exp=w2_measured(t,z); a_exp=w2_analytic("exponential",4.0)
    # double exponential: w is EXACTLY linear
    t2=np.linspace(1.0,6.0,41); z2=np.exp(np.exp(0.5*t2))
    m_dbl=w2_measured(t2,z2)
    # CLM-type finite-time blow-up approaching T=2
    t3=np.linspace(1.70,1.95,41); z3=(2.0-t3)**(-1.0)  # window with z>e (tau<1/e)
    m_blow=w2_measured(t3,z3); a_blow=w2_analytic("finite_time_blowup",1.825)
    # triple exponential
    t4=np.linspace(0.5,2.0,41); z4=np.exp(np.exp(np.exp(0.3*t4)))
    m_tri=w2_measured(t4,z4)
    return {"exponential":{"measured":m_exp,"analytic_at_t4":a_exp},
            "double_exponential":{"measured":m_dbl},
            "finite_time_blowup":{"measured":m_blow,"analytic_at_t1p7":a_blow},
            "faster_than_double_exp":{"measured":m_tri},
            "exp_negative":m_exp<0,
            "double_exp_zero":abs(m_dbl)<1e-6,
            "blowup_positive":m_blow>0,
            "triple_positive":m_tri>0,
            "all_four_separated":(m_exp<0 and abs(m_dbl)<1e-6
                                  and m_blow>0 and m_tri>0),
            "TAG":V_TAG}


# =============================================================================
# §2. THE CLM EXPLICIT BLOW-UP (Thm 78.2) — NOT NAVIER-STOKES
# =============================================================================
def clm_exact(x: np.ndarray, t: float) -> np.ndarray:
    """omega(x,t) = 4 sin x / (4 + 4 t cos x + t^2); blows up at t = 2."""
    x=np.asarray(x,float)
    return 4.0*np.sin(x)/(4.0+4.0*t*np.cos(x)+t*t)

def clm_dt_exact(x: np.ndarray, t: float) -> np.ndarray:
    """d/dt of the exact solution."""
    x=np.asarray(x,float); den=4.0+4.0*t*np.cos(x)+t*t
    return -4.0*np.sin(x)*(4.0*np.cos(x)+2.0*t)/den**2

def hilbert_periodic(f: np.ndarray) -> np.ndarray:
    """Periodic Hilbert transform, multiplier -i sgn(k). H[sin x] = -cos x."""
    Fh=np.fft.fft(f); k=np.fft.fftfreq(len(f), d=1.0/len(f))
    return np.real(np.fft.ifft(-1j*np.sign(k)*Fh))

def clm_residual(n: int = 4096, times=(0.3,1.0,1.7)) -> Dict[str,Any]:
    """max|omega_t - omega H omega| / max|omega H omega| at each time."""
    x=2*PI*np.arange(n)/n
    rows=[]
    for t in times:
        w=clm_exact(x,t); dt=clm_dt_exact(x,t)
        rhs=w*hilbert_periodic(w)
        rel=float(np.max(np.abs(dt-rhs))/max(np.max(np.abs(rhs)),1e-30))
        rows.append({"t":t,"rel_residual":rel})
    return {"n_grid":n,"rows":rows,
            "all_below_1e-6":all(r["rel_residual"]<1e-6 for r in rows),
            "hilbert_sin_is_minus_cos":bool(
                np.max(np.abs(hilbert_periodic(np.sin(x))+np.cos(x)))<1e-10),
            "MODEL":"Constantin-Lax-Majda: NO viscosity, NOT Navier-Stokes",
            "TAG":V_TAG}

def clm_tau_scan(n: int = 65536, taus=(1e-1,1e-2,1e-3)) -> Dict[str,Any]:
    """tau * max omega -> 1 as tau -> 0, tau = 2 - t."""
    x=2*PI*np.arange(n)/n
    rows=[{"tau":tau,"t":2.0-tau,
           "max_omega":float(np.max(np.abs(clm_exact(x,2.0-tau)))),
           "tau_times_max":float(tau*np.max(np.abs(clm_exact(x,2.0-tau))))}
          for tau in taus]
    return {"n_grid":n,"rows":rows,
            "tends_to_one":abs(rows[-1]["tau_times_max"]-1.0)<0.01,
            "monotone_to_one":all(rows[i]["tau_times_max"]>rows[i+1]["tau_times_max"]
                                  for i in range(len(rows)-1)),
            "paper_values":[1.0256,1.0025,1.0002],
            "GRID_NOTE":"peak width ~ tau/2; the grid must resolve it",
            "TAG":V_TAG}

def clm_oracles() -> Dict[str,Any]:
    return {"residual":clm_residual(),"tau_scan":clm_tau_scan(),
            "blowup_time":2.0,
            "NOT_NAVIER_STOKES":True,
            "NO_VISCOSITY":True}


# =============================================================================
# §3. MONITOR BANK — the published criteria (all [Cit])
# =============================================================================
MONITORS: Tuple[Dict[str,str], ...] = (
 {"name":"omega_max","quantity":"||omega||_inf",
  "criterion":"Beale-Kato-Majda: int_0^T ||omega||_inf dt < inf => no Euler blow-up",
  "tag":CIT},
 {"name":"u_L3","quantity":"||u||_{L^3}",
  "criterion":"Escauriaza-Seregin-Sverak: NS blow-up at T forces ||u(t)||_{L^3} -> inf",
  "tag":CIT},
 {"name":"enstrophy","quantity":"int |omega|^2",
  "criterion":"enstrophy growth is the standard NS diagnostic",
  "tag":CIT},
 {"name":"bkm_integral","quantity":"int ||omega||_inf dt",
  "criterion":"the time-integrated BKM quantity",
  "tag":CIT},
 {"name":"direction_regularity","quantity":"xi = omega/|omega| Lipschitz where large",
  "criterion":"Constantin-Fefferman geometric depletion (AUXILIARY hypothesis)",
  "tag":CIT},
 {"name":"singular_set","quantity":"1D parabolic measure",
  "criterion":"Caffarelli-Kohn-Nirenberg: the singular set has zero measure",
  "tag":CIT},
)

def monitor_bank() -> Dict[str,Any]:
    return {"n_monitors":len(MONITORS),"monitors":list(MONITORS),
            "ALL_CITED_NOT_REPROVED":all(m["tag"]==CIT for m in MONITORS),
            "NONE_DECIDES_REGULARITY":True}

def classify_run(t: np.ndarray, z: np.ndarray,
                 refined_ratio: Optional[float] = None) -> Dict[str,Any]:
    """
    THE WAY OUT in operational form.
    w'' < 0 or ~ 0 : continue.
    w'' > 0        : CANDIDATE. Refine in time and space, compare with a
                     higher-order scheme. Only if the convexity SURVIVES
                     refinement is it a candidate; otherwise it is a
                     numerical instability. Never a theorem either way.
    """
    curv=w2_measured(t,z)
    if curv <= 1e-6:
        verdict="CONTINUE"; note="w concave or linear; growth is at most double-exponential"
    else:
        verdict=CANDIDATE
        note=("persistent convex w: refine in time and space and compare a "
              "higher-order scheme before believing it")
    out={"w2":curv,"verdict":verdict,"note":note,
         "IS_A_PROOF":False,
         "refinement_supplied":refined_ratio is not None}
    if refined_ratio is not None:
        out["curvature_ratio_under_refinement"]=refined_ratio
        out["survives_refinement"]=refined_ratio>0.5
        out["likely_numerical_instability"]=refined_ratio<=0.5
    return out


# =============================================================================
# §4. CONTINUUM VALIDITY AND THE CFD -> MD HANDOFF (Table 48)
# =============================================================================
@dataclass(frozen=True)
class Fluid:
    name:str; nu_m2_s:float; molecular_scale_m:float; scale_label:str
    provenance:str=CIT

FLUIDS: Dict[str,Fluid] = {
 "air":   Fluid("air", 1.5e-5, 68e-9,  "mean free path"),
 "water": Fluid("water", 1.0e-6, 0.3e-9,"molecular spacing"),
}

def kolmogorov_scale(nu: float, eps: float = 1.0) -> float:
    """eta = (nu^3/eps)^{1/4}."""
    if nu<=0 or eps<=0: raise Refusal("nu and eps positive")
    return (nu**3/eps)**0.25

def knudsen(ell_m: float, fluid: Fluid) -> float:
    if ell_m<=0: raise Refusal("length positive")
    return fluid.molecular_scale_m/ell_m

KN_REGIMES=((0.0,0.01,"continuum"),(0.01,0.1,"slip"),
            (0.1,10.0,"transition"),(10.0,float("inf"),"free_molecular"))

def kn_regime(Kn: float) -> str:
    for lo,hi,name in KN_REGIMES:
        if lo<=Kn<hi: return name
    return "free_molecular"

def continuum_gate(ell_m: float, fluid_key: str="air",
                   handoff_declared: bool=False) -> Dict[str,Any]:
    """REFUSE to continue a continuum model at Kn > 0.01 without a handoff."""
    if fluid_key not in FLUIDS: raise Refusal(f"unknown fluid '{fluid_key}'")
    fl=FLUIDS[fluid_key]; Kn=knudsen(ell_m,fl); reg=kn_regime(Kn)
    if reg!="continuum" and not handoff_declared:
        raise ContinuumValidityRefusal(
            f"REFUSED: Kn = {Kn:.4g} is in the '{reg}' regime. A continuum "
            f"closure is not valid here. Declare a handoff to DSMC / "
            f"lattice-Boltzmann (gases) or to molecular dynamics (liquids).")
    return {"cleared":True,"ell_m":ell_m,"Kn":Kn,"regime":reg,
            "fluid":fl.name}

def validity_oracles() -> Dict[str,Any]:
    air=FLUIDS["air"]; wat=FLUIDS["water"]
    eta_a=kolmogorov_scale(air.nu_m2_s); eta_w=kolmogorov_scale(wat.nu_m2_s)
    ell_kn001=air.molecular_scale_m/0.01
    refused=False
    try: continuum_gate(1e-6,"air",False)
    except ContinuumValidityRefusal: refused=True
    return {"eta_air_m":eta_a,"eta_air_mm":eta_a*1e3,
            "eta_water_m":eta_w,"eta_water_um":eta_w*1e6,
            "ratio_air":eta_a/air.molecular_scale_m,
            "ratio_water":eta_w/wat.molecular_scale_m,
            "ell_at_Kn_0p01_m":ell_kn001,"ell_at_Kn_0p01_um":ell_kn001*1e6,
            "eta_over_ell_air":eta_a/ell_kn001,
            "eta_air_is_0p24mm":abs(eta_a*1e3-0.24)<0.01,
            "eta_water_is_32um":abs(eta_w*1e6-31.6)<0.5,
            "ratio_air_3p5e3":abs(eta_a/air.molecular_scale_m-3.5e3)<1e2,
            "ratio_water_1p05e5":abs(eta_w/wat.molecular_scale_m-1.05e5)<2e3,
            "Kn001_at_6p8um":abs(ell_kn001*1e6-6.8)<0.05,
            "eta_over_ell_is_35":abs(eta_a/ell_kn001-35.4)<1.0,
            "sub_continuum_without_handoff_REFUSED":refused,
            "handoff_declared_cleared":continuum_gate(1e-6,"air",True)["cleared"],
            "TAG":V_TAG}


# =============================================================================
# §5. HANDOFF STATE MACHINE WITH A DWELL BOUND (no-Zeno analogue)
# =============================================================================
@dataclass
class HandoffController:
    """
    Switching between continuum and kinetic/atomistic descriptions with a
    MINIMUM DWELL eps0. Whatever the alarm stream, at most T/eps0 + 1
    switches occur in [0,T]. This is the no-Zeno analogue of Prop 82.5,
    and it is an AUXILIARY design rule, not a property of the equation.
    """
    eps0: float = 1.0
    def __post_init__(self):
        if self.eps0<=0: raise Refusal("dwell must be positive")

    def run(self, alarms: Sequence[Tuple[float,str]], T: float
            ) -> Dict[str,Any]:
        state="continuum"; last=-float("inf"); switches=[]
        for t,reg in sorted(alarms):
            if t>T: break
            want = "continuum" if reg=="continuum" else "kinetic_or_md"
            if want!=state and (t-last)>=self.eps0:
                state=want; last=t; switches.append({"t":t,"to":state})
        bound=T/self.eps0+1
        return {"n_switches":len(switches),"switches":switches,
                "final_state":state,"dwell_eps0":self.eps0,
                "bound_T_over_eps0_plus_1":bound,
                "dwell_bound_respected":len(switches)<=bound,
                "AUXILIARY_DESIGN_RULE":True}

def handoff_oracles() -> Dict[str,Any]:
    ctrl=HandoffController(eps0=1.0)
    # an adversarial alarm stream: 1000 alternations in 10 time units
    alarms=[(i*0.01, "continuum" if i%2==0 else "transition")
            for i in range(1000)]
    out=ctrl.run(alarms, T=10.0)
    calm=ctrl.run([(0.0,"continuum"),(5.0,"transition")], T=10.0)
    return {"storm":out,"calm":calm,
            "storm_bounded":out["dwell_bound_respected"],
            "storm_switches_le_11":out["n_switches"]<=11,
            "calm_switches":calm["n_switches"],
            "no_Zeno_by_design":True,
            "TAG":P_TAG}


# =============================================================================
# §6. DIFFERENTIABLE BLOCKS (relative-step FD)
# =============================================================================
def fd_check(f,x,rel=1e-5):
    h=max(abs(x)*rel,1e-14); return (f(x+h)-f(x-h))/(2*h)

def g_w_exp(t): return math.log(t)                 # w for z=e^t, a=1
def g_w_exp_dt(t): return 1.0/t
def g_w_blow(t,T=2.0,p=1.0): return math.log(p)+math.log(math.log(1.0/(T-t)))
def g_w_blow_dt(t,T=2.0):
    tau=T-t; return 1.0/(tau*math.log(1.0/tau))
def g_eta(nu,eps=1.0): return (nu**3/eps)**0.25
def g_eta_dnu(nu,eps=1.0): return 0.75*(nu**3/eps)**0.25/nu
def g_kn(ell,lam): return lam/ell
def g_kn_dell(ell,lam): return -lam/(ell*ell)
def g_clm_max(tau): return 1.0/tau                 # limiting peak height
def g_clm_max_dtau(tau): return -1.0/(tau*tau)

def gradient_oracles() -> Dict[str,Any]:
    cases=[
      ("w_exp_dt",   lambda t: g_w_exp(t),      lambda t: g_w_exp_dt(t), 4.0),
      ("w_blow_dt",  lambda t: g_w_blow(t),     lambda t: g_w_blow_dt(t), 1.7),
      ("eta_dnu",    lambda n: g_eta(n),        lambda n: g_eta_dnu(n), 1.5e-5),
      ("kn_dell",    lambda L: g_kn(L,68e-9),   lambda L: g_kn_dell(L,68e-9), 6.8e-6),
      ("clmmax_dtau",lambda s: g_clm_max(s),    lambda s: g_clm_max_dtau(s), 1e-2),
    ]
    rows={}; allok=True
    for name,f,g,x in cases:
        a=g(x); num=fd_check(f,x)
        rel=abs(a-num)/max(abs(num),1e-30); ok=rel<1e-5
        allok &= ok
        rows[name]={"analytic":a,"finite_diff":num,"rel_err":rel,"match":ok}
    return {"cases":rows,"all_gradients_match":allok,
            "n_blocks":len(cases),"FD_STEP":"RELATIVE"}


# =============================================================================
# §7. ML LAYER (UNTRAINED) + MULTI-GPU DDP
# =============================================================================
if HAS_TORCH:
    class FlowRegimeTransformer(nn.Module):
        """UNTRAINED. Proposes a regime; it is NOT a regularity verdict."""
        def __init__(self,vocab=48,d=64,heads=4,layers=2,max_len=64):
            super().__init__()
            self.emb=nn.Embedding(vocab,d)
            self.pos=nn.Parameter(torch.randn(1,max_len,d)*0.02)
            enc=nn.TransformerEncoderLayer(d,heads,4*d,0.1,
                                           batch_first=True,norm_first=True)
            self.trunk=nn.TransformerEncoder(enc,layers)
            self.head=nn.Linear(d,4)
        def forward(self,idx):
            B,L=idx.shape
            h=self.trunk(self.emb(idx)+self.pos[:,:L]).mean(1)
            return {"regime_logits":self.head(h),"STATUS":UNTRAINED,
                    "NOT_A_REGULARITY_VERDICT":True}

    class FlowWorldModel(nn.Module):
        """state = [log omega_max, log enstrophy, log u_L3, w, w2, log Kn]"""
        def __init__(self,s=6,a=3,h=64):
            super().__init__()
            self.net=nn.Sequential(nn.Linear(s+a,h),nn.Tanh(),
                                   nn.Linear(h,h),nn.Tanh(),nn.Linear(h,s))
        def step(self,s,a): return s+0.1*self.net(torch.cat([s,a],-1))
        def rollout(self,s0,acts):
            s=s0; tr=[s]
            for a in acts: s=self.step(s,a); tr.append(s)
            return torch.stack(tr)

    class RegimeDiffusion(nn.Module):
        def __init__(self,dim=6,T=400,hidden=96):
            super().__init__()
            self.dim=dim; self.T=T
            b=torch.linspace(1e-4,0.02,T)
            self.register_buffer("beta",b)
            self.register_buffer("abar",torch.cumprod(1-b,0))
            self.net=nn.Sequential(nn.Linear(dim+1,hidden),nn.SiLU(),
                                   nn.Linear(hidden,hidden),nn.SiLU(),
                                   nn.Linear(hidden,dim))
        def q_sample(self,x0,t,eps=None):
            if eps is None: eps=torch.randn_like(x0)
            ab=self.abar[t].view(-1,*([1]*(x0.dim()-1)))
            return ab.sqrt()*x0+(1-ab).sqrt()*eps, eps
        def invert(self,xt,t,eps):
            ab=self.abar[t].view(-1,*([1]*(xt.dim()-1)))
            return (xt-(1-ab).sqrt()*eps)/ab.sqrt()
        def loss(self,x0):
            B=x0.shape[0]
            t=torch.randint(0,self.T,(B,),device=x0.device)
            xt,eps=self.q_sample(x0,t)
            return F.mse_loss(self.net(torch.cat([xt,t.float()[:,None]/self.T],-1)),eps)

    def ml_oracles() -> Dict[str,Any]:
        torch.manual_seed(0)
        tr=FlowRegimeTransformer(); o=tr(torch.randint(0,48,(2,12)))
        wm=FlowWorldModel()
        traj=wm.rollout(torch.tensor([1.0,2.0,0.5,0.3,0.0,-3.0]),
                        torch.randn(6,3)*0.1)
        traj[-1,0].backward()
        gok=all(p.grad is not None and torch.isfinite(p.grad).all().item()
                for p in wm.parameters() if p.requires_grad)
        df=RegimeDiffusion()
        x0=torch.randn(16,6); t=torch.randint(1,400,(16,)); eps=torch.randn_like(x0)
        xt,_=df.q_sample(x0,t,eps); rec=df.invert(xt,t,eps)
        err=float((rec-x0).abs().max())
        l0=lN=None
        opt=torch.optim.Adam(df.parameters(),lr=3e-3)
        for i in range(40):
            opt.zero_grad(); L=df.loss(torch.randn(32,6)); L.backward(); opt.step()
            if i==0: l0=float(L)
            lN=float(L)
        cnt=lambda m: sum(p.numel() for p in m.parameters())
        return {"transformer_shape":list(o["regime_logits"].shape),
                "not_a_verdict":o["NOT_A_REGULARITY_VERDICT"],
                "world_grad_flows":gok,
                "diffusion_recon_err":err,"diffusion_recon_exact":err<1e-5,
                "diffusion_trains":lN<l0,
                "params_total":cnt(tr)+cnt(wm)+cnt(df),"STATUS":UNTRAINED}

    class DDPContext:
        def __init__(self,backend="nccl"):
            self.backend=backend; self.on=False; self.rank=0; self.world=1
        def init(self):
            if not HAS_TORCH or not torch.cuda.is_available():
                return {"enabled":False,"reason":"CUDA unavailable; not measured"}
            try:
                import os, torch.distributed as dist
                if "RANK" in os.environ and not dist.is_initialized():
                    dist.init_process_group(self.backend)
                if dist.is_initialized():
                    self.rank=dist.get_rank(); self.world=dist.get_world_size()
                    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK",0)))
                    self.on=True
                return {"enabled":self.on,"rank":self.rank,"world":self.world}
            except Exception as e:
                return {"enabled":False,"reason":f"{type(e).__name__}: {e}"}
        def shutdown(self):
            if self.on:
                import torch.distributed as dist
                if dist.is_initialized(): dist.destroy_process_group()


# =============================================================================
# §8. REFUSALS
# =============================================================================
def regularity_gate() -> Dict[str,Any]:
    raise RegularityClaimRefusal(
        "REFUSED: '3D Navier-Stokes is globally regular'. This is open. "
        "Thm 78.1 shows an equation with the same energy identity and "
        "scaling that blows up, so energy alone cannot decide it.")

def blowup_gate() -> Dict[str,Any]:
    raise BlowupClaimRefusal(
        "REFUSED: '3D Navier-Stokes blows up'. Also open. Thm 78.2 is the "
        "Constantin-Lax-Majda model with NO viscosity and no other "
        "structure; Tao's is an AVERAGED equation. Neither is NS.")

def energy_only_gate() -> Dict[str,Any]:
    raise EnergyOnlyRefusal(
        "REFUSED (Thm 78.1): a regularity proof from the energy identity "
        "and harmonic-analysis bounds alone. A proof must use the exact "
        "algebraic structure of the nonlinearity together with viscosity.")

def production_gate(rec=None):
    if not rec or not rec.get("deployment") or not rec.get("sla"):
        raise ProductionRefusal("REFUSED: 'production' needs deployment + SLA.")
    return {"cleared":True}
def sota_gate(bm=None):
    if not bm or not bm.get("baselines") or not bm.get("metric") or not bm.get("result"):
        raise SOTARefusal("REFUSED: SOTA needs named baselines and a measured result.")
    return {"cleared":True}
def world_change_gate(kind):
    raise WorldChangeRefusal(f"REFUSED: '{kind}' needs measured outcome data.")
def cost_cut_gate(m=None):
    if not m or not m.get("before") or not m.get("after"):
        raise CostClaimRefusal("REFUSED: cost reduction needs before/after measurement.")
    return {"cleared":True}


# =============================================================================
# §9. SELF-TEST
# =============================================================================
def self_test(verbose=True, quick=False) -> bool:
    print(BANNER); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n"+"="*78); print("T1 — ln ln CURVATURE CLASSIFIER (decisive)"); print("="*78)
    co=classifier_oracles()
    print(f"      exponential        w'' = {co['exponential']['measured']:+.5f}")
    print(f"      double-exponential w'' = {co['double_exponential']['measured']:+.3e}")
    print(f"      finite-time blowup w'' = {co['finite_time_blowup']['measured']:+.3f}")
    print(f"      triple-exponential w'' = {co['faster_than_double_exp']['measured']:+.5f}")
    rep("exponential w'' NEGATIVE", co["exp_negative"])
    rep("double-exponential w'' ZERO (w exactly linear)", co["double_exp_zero"])
    rep("finite-time blow-up w'' POSITIVE", co["blowup_positive"])
    rep("faster-than-double-exp w'' POSITIVE", co["triple_positive"])
    rep("ALL FOUR growth classes separated", co["all_four_separated"])

    print("\n"+"="*78); print("T2 — CLM EXPLICIT BLOW-UP (Thm 78.2)"); print("="*78)
    cl=clm_oracles(); rs=cl["residual"]; ts=cl["tau_scan"]
    for r in rs["rows"]:
        print(f"      t={r['t']:.1f}  rel residual = {r['rel_residual']:.2e}")
    for r in ts["rows"]:
        print(f"      tau={r['tau']:.0e}  max|omega|={r['max_omega']:.4f}  "
              f"tau*max = {r['tau_times_max']:.5f}")
    rep("H[sin x] = -cos x EXACTLY", rs["hilbert_sin_is_minus_cos"])
    rep("PDE residual at machine level", rs["all_below_1e-6"])
    rep("tau * max omega -> 1", ts["tends_to_one"])
    rep("monotone approach to 1", ts["monotone_to_one"])
    rep("declared NOT Navier-Stokes", cl["NOT_NAVIER_STOKES"])
    rep("declared NO viscosity", cl["NO_VISCOSITY"])

    print("\n"+"="*78); print("T3 — CLASSIFY A RUN (candidate, not a theorem)"); print("="*78)
    t=np.linspace(1.70,1.95,41); z=(2.0-t)**(-1.0)
    c1=classify_run(t,z)
    c2=classify_run(t,z,refined_ratio=0.05)
    print(f"      w''={c1['w2']:+.3f} -> {c1['verdict']}")
    print(f"      with refinement ratio 0.05 -> "
          f"likely_numerical_instability={c2['likely_numerical_instability']}")
    rep("convex w flagged as CANDIDATE", c1["verdict"]==CANDIDATE)
    rep("never a proof", not c1["IS_A_PROOF"])
    rep("refinement separates instability", c2["likely_numerical_instability"])
    t2=np.linspace(1.0,6.0,41)
    rep("double-exp -> CONTINUE",
        classify_run(t2,np.exp(np.exp(0.5*t2)))["verdict"]=="CONTINUE")

    print("\n"+"="*78); print("T4 — CONTINUUM VALIDITY / Kn (decisive)"); print("="*78)
    vo=validity_oracles()
    print(f"      eta_air   = {vo['eta_air_mm']:.4f} mm ; "
          f"eta_water = {vo['eta_water_um']:.2f} um")
    print(f"      ratio air = {vo['ratio_air']:.1f} ; "
          f"water = {vo['ratio_water']:.3e}")
    print(f"      Kn=0.01 at {vo['ell_at_Kn_0p01_um']:.2f} um ; "
          f"eta/ell = {vo['eta_over_ell_air']:.1f}")
    rep("eta_air = 0.24 mm", vo["eta_air_is_0p24mm"])
    rep("eta_water = 32 um", vo["eta_water_is_32um"])
    rep("air ratio 3.5e3", vo["ratio_air_3p5e3"])
    rep("water ratio 1.05e5", vo["ratio_water_1p05e5"])
    rep("Kn = 0.01 at 6.8 um", vo["Kn001_at_6p8um"])
    rep("eta / ell_Kn001 ~ 35", vo["eta_over_ell_is_35"])
    rep("sub-continuum without handoff -> REFUSED",
        vo["sub_continuum_without_handoff_REFUSED"])
    rep("handoff declared -> cleared", vo["handoff_declared_cleared"])

    print("\n"+"="*78); print("T5 — HANDOFF DWELL BOUND (no-Zeno analogue)"); print("="*78)
    ho=handoff_oracles(); st=ho["storm"]
    print(f"      1000 alarms in T=10, dwell=1 -> {st['n_switches']} switches "
          f"(bound {st['bound_T_over_eps0_plus_1']:.0f})")
    rep("dwell bound respected under an alarm storm", ho["storm_bounded"])
    rep("at most T/eps0 + 1 = 11 switches", ho["storm_switches_le_11"])
    rep("calm stream switches once", ho["calm_switches"]==1)

    print("\n"+"="*78); print("T6 — MONITOR BANK (all cited)"); print("="*78)
    mb=monitor_bank()
    print(f"      {mb['n_monitors']} monitors: BKM, ESS, enstrophy, "
          f"Constantin-Fefferman, CKN")
    rep("all monitors cited, not reproved", mb["ALL_CITED_NOT_REPROVED"])
    rep("none decides regularity", mb["NONE_DECIDES_REGULARITY"])

    print("\n"+"="*78); print("T7 — DIFFERENTIABLE BLOCKS (relative FD)"); print("="*78)
    go=gradient_oracles()
    for n,r in go["cases"].items():
        print(f"      {n:16s} rel={r['rel_err']:.2e}")
        rep(f"{n} gradient matches FD", r["match"])
    rep("ALL gradients certified", go["all_gradients_match"])

    if HAS_TORCH:
        print("\n"+"="*78); print("T8 — ML (UNTRAINED) + DDP"); print("="*78)
        ml=ml_oracles()
        rep("transformer forward", ml["transformer_shape"]==[2,4])
        rep("declared NOT a regularity verdict", ml["not_a_verdict"])
        rep("world model gradients flow", ml["world_grad_flows"])
        print(f"      diffusion recon err={ml['diffusion_recon_err']:.2e} "
              f"params={ml['params_total']}")
        rep("diffusion reconstruction EXACT", ml["diffusion_recon_exact"])
        rep("diffusion trains", ml["diffusion_trains"])
        dd=DDPContext(); di=dd.init(); dd.shutdown()
        print(f"      DDP: {di}")
        rep("DDP reports honestly", "enabled" in di)
    else:
        print("\nT8 — torch not installed; ML layer skipped (pip install torch)")

    print("\n"+"="*78); print("T9 — REFUSALS"); print("="*78)
    for label,fn in (("NS is regular",regularity_gate),
                     ("NS blows up",blowup_gate),
                     ("energy alone proves regularity",energy_only_gate),
                     ("production",lambda: production_gate()),
                     ("state of the art",lambda: sota_gate()),
                     ("paradigm shift",lambda: world_change_gate("paradigm shift")),
                     ("changing the world",lambda: world_change_gate("changing the world")),
                     ("maximum cost reduction",lambda: cost_cut_gate())):
        r=False
        try: fn()
        except Refusal: r=True
        rep(f"{label} -> REFUSED", r)

    print("\n"+"="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
THE WAY OUT, AND ITS LIMITS
  A simulation cannot decide whether 3D Navier-Stokes is regular. What it
  can do is CLASSIFY. With w = ln ln of a monitored maximum, exponential
  growth gives w'' < 0, double-exponential gives w'' = 0 exactly, and a
  finite-time singularity gives w'' > 0 once tau < 1/e. The four classes
  are separated by sign, and the double-exponential case is exactly
  linear, which is the sharp 2D Euler behaviour.

  A convex w is a CANDIDATE, never a theorem. Refinement in time and space,
  and comparison with a higher-order scheme, separates a genuine
  concentration from a numerical instability. The Constantin-Lax-Majda
  model shows what a real blow-up looks like: omega = 4 sin x/(4+4t cos x
  +t^2), tau * max omega tending to 1, with the PDE residual at machine
  level. But it has NO viscosity and is NOT Navier-Stokes, and Tao's
  averaged equation is not Navier-Stokes either. That is the energy-level
  barrier: energy identity and scaling alone cannot decide regularity.

  Below the continuum's validity scale the model must change. Air at
  eps = 1 m^2/s^3 has eta = 0.24 mm against a 68 nm mean free path, a ratio
  of 3.5e3; Kn = 0.01 is reached at 6.8 um, thirty-five times below eta.
  Water gives 32 um against 0.3 nm, a ratio of 1.05e5. The handoff is
  governed by a dwell time, so at most T/eps0 + 1 switches occur whatever
  the alarm stream — an auxiliary design rule, not a property of the
  equation, exactly as geometric depletion is an auxiliary hypothesis.

WHAT IS REFUSED
  That NS is regular. That NS blows up. That energy alone proves
  regularity. Continuing a continuum closure at Kn > 0.01 without a
  handoff. Treating a convex curve as a proof. Production, state of the
  art, paradigm shift, changing the world and maximum cost reduction
  without their evidence. The ML layer is UNTRAINED and is not a verdict.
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

COMMANDS=("selftest","classifier","clm","classify","validity","handoff",
          "monitors","gradients","ml","ddp","refuse","philosophy")

def main() -> int:
    ap=argparse.ArgumentParser(description="NS/CFD way out (ESCA v9 §78)")
    ap.add_argument("cmd",nargs="?",default="selftest",choices=list(COMMANDS))
    ap.add_argument("--quick",action="store_true")
    ap.add_argument("--ell",type=float,default=1e-6)
    ap.add_argument("--fluid",default="air")
    ap.add_argument("--json")
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test(quick=a.quick) else 1
    if a.cmd=="philosophy": print(PHILOSOPHY); return 0
    out: Dict[str,Any]={}
    try:
        if a.cmd=="classifier": out=classifier_oracles()
        elif a.cmd=="clm": out=clm_oracles()
        elif a.cmd=="classify":
            t=np.linspace(1.50,1.90,41); out=classify_run(t,(2.0-t)**(-1.0))
        elif a.cmd=="validity":
            out={"scales":validity_oracles()}
            try: out["gate"]=continuum_gate(a.ell,a.fluid,False)
            except ContinuumValidityRefusal as e: out["gate"]={"REFUSED":str(e)}
        elif a.cmd=="handoff": out=handoff_oracles()
        elif a.cmd=="monitors": out=monitor_bank()
        elif a.cmd=="gradients": out=gradient_oracles()
        elif a.cmd=="ml":
            out=({"REFUSED":"pip install torch","STATUS":UNTRAINED}
                 if not HAS_TORCH else ml_oracles())
        elif a.cmd=="ddp":
            if not HAS_TORCH: out={"enabled":False,"reason":"torch not installed"}
            else:
                dd=DDPContext(); out=dd.init(); dd.shutdown()
        elif a.cmd=="refuse":
            gates=(("NS_regular",regularity_gate),("NS_blowup",blowup_gate),
                   ("energy_only",energy_only_gate),
                   ("sub_continuum",lambda: continuum_gate(1e-6,"air",False)),
                   ("production",lambda: production_gate()),
                   ("sota",lambda: sota_gate()),
                   ("world_change",lambda: world_change_gate("paradigm shift")),
                   ("cost_cut",lambda: cost_cut_gate()))
            out={}
            for name,fn in gates:
                try: fn(); out[name]="NOT REFUSED (unexpected)"
                except Refusal as e: out[name]={"REFUSED":str(e)}
            out["n_gates"]=len(gates)
            out["ALL_REFUSED"]=all(isinstance(v,dict) and "REFUSED" in v
                                   for k,v in out.items()
                                   if k not in ("n_gates","ALL_REFUSED"))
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

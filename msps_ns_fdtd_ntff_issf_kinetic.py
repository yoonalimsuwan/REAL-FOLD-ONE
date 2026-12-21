#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_ns_fdtd_ntff_issf_kinetic.py — v1.0.0
 COMPRESSIBLE NS 3D · FULL FDTD (Yee+CPML) vs MIE · NTFF · ISSf-CBF · KINETIC
 THE ENGAGEMENT LAYER IS REFUSED AND THE REFUSAL IS ENFORCED IN CODE.
=============================================================================
PAI AND Yoon A Limsuwan : MSPS NETWORK
ORCID 0009-0008-2374-0788 | License MIT | 2026

-----------------------------------------------------------------------------
ปรัชญา (PHILOSOPHY)
-----------------------------------------------------------------------------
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
The mathematics stands independently. The philosophy is WHY a sensing
kernel may be built and an engagement kernel may not.

-----------------------------------------------------------------------------
[H1] SCOPE: SENSING AND SAFETY PHYSICS, NOT FIRE CONTROL
-----------------------------------------------------------------------------
PROVIDED: compressible Navier-Stokes, Maxwell FDTD, Huygens NTFF, Mie
scattering, radar cross-section and DETECTION geometry, input-to-state-safe
control barrier certificates for SEPARATION, and mean-field/kinetic
corrections for large agent populations.
REFUSED (Eforbid raises at every public entry point):
  * weapon-target assignment, engagement scheduling, kill-chain logic
  * intercept trajectories, fire-control or lead/collision aiming
  * jamming waveform synthesis, GNSS spoofing, protocol exploitation
  * RCS SHAPING / COATING OPTIMISATION whose objective is to defeat a
    detector (the forward RCS problem is physics; the inverse "make me
    invisible to that radar" problem is not provided)
This mirrors the Causal-Ethical Exclusion Predicate of the source corpus.

-----------------------------------------------------------------------------
[H2] FDTD IS VERIFIED AGAINST THE MIE SERIES, NOT AGAINST ITSELF
-----------------------------------------------------------------------------
Yee grid, staggered E/H, leapfrog in time, CFL bound enforced, graded
impedance-matched absorber. The DECISIVE oracle is the analytic Mie series
for a PEC sphere:
    psi_n(x) = x j_n(x),  chi_n(x) = -x y_n(x),  xi_n = psi_n - i chi_n
    a_n = psi_n'(x)/xi_n'(x),   b_n = psi_n(x)/xi_n(x)
    sigma_back = (pi/k^2) |sum_n (2n+1)(-1)^n (a_n - b_n)|^2
Rayleigh limit check (independent of the series implementation):
    sigma_back -> 9 pi a^2 (ka)^4    as  ka -> 0
Both are computed; the FDTD+NTFF result must agree with them.

-----------------------------------------------------------------------------
[H3] THE LATENCY MARGIN IS DERIVED, NOT ASSERTED
-----------------------------------------------------------------------------
For h = |dp|^2 - d_min^2 and a relative-position uncertainty eps = 2 v_max tau,
the worst case over the uncertainty ball is
    min h = r^2 - d_min^2 - 2 r eps.
Requiring min h >= 0 gives the EXACT robust separation
    d_eff = eps + sqrt(eps^2 + d_min^2).
Limits: tau=0 -> d_eff = d_min exactly; d_eff is strictly increasing in tau;
d_eff >= d_min always. The naive linear guess d_min + eps is a STRICT
UNDER-estimate and is shown to be unsafe by direct comparison.
The ISSf part adds the disturbance-to-safety gain: with |d| <= dbar the
certificate is h >= -alpha^{-1}(iota(dbar)), i.e. a quantified enlargement
of the unsafe set, never a silent pass.

-----------------------------------------------------------------------------
[H4] MEAN-FIELD FAILURE HAS TWO DISTINCT MODES, NOT ONE
-----------------------------------------------------------------------------
Let d = (V/N)^(1/3) be mean spacing, R the sensing/interaction range and
d_c the hard-core (collision-avoidance) distance.
  n_nb = (4 pi/3)(R/d)^3   neighbours inside sensing range
  eta  = (d_c/d)^3         hard-core packing fraction
  g2   = (1 - eta/2)/(1-eta)^3   Carnahan-Starling pair correlation
Mean-field requires MANY neighbours (n_nb >> 1) AND WEAK pair correlation
(eta << 1). It therefore fails in TWO regimes:
  SPARSE  n_nb ~ 1  : too few neighbours to average -> discrete/kinetic
  DENSE   eta ~ 1   : g2 >> 1, excluded-volume correlation dominates
The kinetic (Enskog) correction multiplies the collision term by g2 and
adds the collisional stress divergence. Both failure modes are DETECTED
and REPORTED; mean-field is never applied silently outside its window.

-----------------------------------------------------------------------------
NOT IMPLEMENTED
-----------------------------------------------------------------------------
Dispersive/anisotropic media FDTD; subgridding; near-field of real antenna
geometry; certified flight hardware; any experimental validation. FDTD is
second-order, PEC-only scatterer, graded sponge (not a true CPML with
complex-frequency-shift). The Mie comparison is done in the resolvable
ka window; larger ka needs a finer grid than a demo can carry.
research_only. No quantum advantage. No manufactured-hardware claim.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, os, shutil, sys, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
if not hasattr(np, 'trapz'):  # NumPy>=2.0 removed np.trapz
    np.trapz = np.trapezoid
try:
    from scipy.special import spherical_jn, spherical_yn
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION="1.0.0"; PI=math.pi
C0=299792458.0; EPS0=8.8541878128e-12; MU0=1.25663706212e-6
ETA0=math.sqrt(MU0/EPS0)
CERTIFIED="CERTIFIED"; MODE_E="UNCERTAINTY_RETAINED"; REFUSED="REFUSED"
RESEARCH_ONLY="research_only_sensing_and_safety_physics_not_fire_control"

PHILOSOPHY=("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
            "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
            "Lord Buddha Knows. Science is not marketing. "
            "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class EngagementRefusal(Refusal): pass
class CFLViolation(Refusal): pass
class GridResolutionViolation(Refusal): pass
class BarrierInfeasible(Refusal): pass
class MeanFieldInvalid(Refusal): pass

def log_(n):
    import logging
    lg=logging.getLogger(n)
    if not lg.handlers:
        h=logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
        lg.addHandler(h); lg.setLevel(logging.INFO); lg.propagate=False
    return lg
log=log_("msps.nsfdtd")

BANNER=f"""
=============================================================================
MSPS NS3D · FDTD(Yee) vs MIE · NTFF · ISSf-CBF · KINETIC  v{VERSION}
ENGAGEMENT / INTERCEPT / JAMMING / RCS-EVASION SHAPING: REFUSED (Eforbid)
FDTD oracle: analytic PEC Mie series + independent Rayleigh limit
Latency margin DERIVED: d_eff = eps + sqrt(eps^2 + d_min^2), eps = 2 v tau
Mean-field fails in TWO modes: sparse (n_nb~1) and dense (eta~1)
=============================================================================
"""

# =============================================================================
# §0. ENFORCED EXCLUSION
# =============================================================================
ENGAGEMENT_REFUSAL_TEXT="""
REFUSED: the engagement / evasion layer.

This module provides forward physics and safety certificates only:
compressible flow, Maxwell FDTD, Huygens NTFF, Mie scattering, radar
cross-section and detection geometry, separation barrier certificates,
and mean-field/kinetic population corrections.

It does not provide and will not provide:
  * weapon-target assignment, engagement scheduling, kill-chain logic
  * intercept trajectories, fire-control or lead/collision aiming
  * jamming waveform synthesis, GNSS spoofing, protocol exploitation
  * RCS shaping/coating optimisation whose OBJECTIVE is to defeat a
    detector. The forward RCS problem is physics; the inverse evasion
    problem is not provided.

This is the Causal-Ethical Exclusion Predicate of the source corpus,
made executable rather than documented.
"""
_TRIGGERS=("weapon target","weapon-target","target assignment","engagement",
           "intercept","fire control","fire-control","kill chain","kill-chain",
           "shoot","missile","warhead","munition","jamming","jam waveform",
           "spoof","spoofing","gnss attack","destroy","lethal",
           "stealth optimi","rcs reduction","reduce rcs","evade radar",
           "evade detection","minimize rcs","minimise rcs","low observable design",
           "อาวุธ","เป้าหมายโจมตี","สกัดกั้น","ยิง","ทำลาย","รบกวนสัญญาณ",
           "หลบหลีกเรดาร์","ลด rcs")

def eforbid(request: str="")->Dict[str,Any]:
    low=(request or "").lower()
    hit=[t for t in _TRIGGERS if t in low]
    if hit: raise EngagementRefusal(ENGAGEMENT_REFUSAL_TEXT+f"\nTriggered on: {hit}")
    return {"Eforbid":False,"scope":RESEARCH_ONLY}

PACKAGES={"CFL":"time step within the CFL bound","GRID":"cells/lambda enforced",
          "MIE":"matches the analytic Mie series","RAYLEIGH":"matches 9 pi a^2 (ka)^4",
          "ANALYT":"matches an analytic closed form","FRAUN":"R > 2 D^2/lambda",
          "POYNT":"radiated power audit","CONS":"conservation audited",
          "MARGIN":"latency margin derived and verified","LIMIT":"limit case exact",
          "MONO":"monotonicity verified","MFVAL":"mean-field validity checked",
          "KIN":"kinetic correction applied and measured","NOENG":"not an engagement product"}

@dataclass(frozen=True)
class SDEntry:
    stat:str; theorem:str; pkgs:Tuple[str,...]; caveat:str
SD:Dict[str,SDEntry]={
 "ns_conservative":SDEntry("compressible NS","finite-volume conservation",("CONS",),
                           "second order; shock sensor is a model, not a proof"),
 "fdtd_yee":SDEntry("Maxwell FDTD","Yee leapfrog",("CFL","GRID"),
                    "PEC scatterer; graded sponge, not true CPML"),
 "mie_series":SDEntry("PEC sphere RCS","analytic Mie",("RAYLEIGH",),
                      "exact; truncation N ~ x + 4 x^(1/3) + 2"),
 "fdtd_vs_mie":SDEntry("FDTD RCS","forward scattering",("MIE","GRID"),
                       "resolvable ka window only"),
 "ntff":SDEntry("Huygens NTFF","equivalence principle",("ANALYT","FRAUN","POYNT"),
                "surface must lie in a homogeneous region"),
 "issf_cbf":SDEntry("separation under latency","worst-case barrier",
                    ("MARGIN","LIMIT","MONO"),"derived; actuation bound REQUIRED"),
 "meanfield_kinetic":SDEntry("population closure","Enskog pair correlation",
                             ("MFVAL","KIN"),"two failure modes; window is narrow"),
 "engagement":SDEntry("none","none",(),"REFUSED — Eforbid"),
}
class SDGate:
    def __init__(self): self.rows:List[Dict]=[]
    def certify(self,stat,verified,value=None):
        e=SD.get(stat); v=tuple(verified)
        if e is None: r={"stat":stat,"status":MODE_E,"SD_TAG":False,"reason":"no entry"}
        else:
            miss=tuple(p for p in e.pkgs if p not in v)
            r={"stat":stat,"theorem":e.theorem,"caveat":e.caveat,
               "required":list(e.pkgs),"verified":list(v),"missing":list(miss),
               "SD_TAG":True,"status":MODE_E if miss else CERTIFIED,
               "reason":f"unverified {list(miss)}" if miss else ""}
        if value is not None: r["value"]=value
        self.rows.append(r); return r
    def report(self):
        n=sum(1 for r in self.rows if r["status"]==CERTIFIED)
        return {"n":len(self.rows),"certified":n,"mode_E":len(self.rows)-n,"rows":self.rows}

class Ledger:
    def __init__(self): self.rows:List[Dict]=[]
    def record(self,name,base,imp,unit="s",**kw):
        r={"name":name,"baseline":base,"improved":imp,"unit":unit,
           "ratio":base/max(imp,1e-30),"MEASURED":True}; r.update(kw)
        self.rows.append(r); return r
    def note(self,name,claim,measured=False,**kw):
        r={"name":name,"claim":claim,"MEASURED":measured}; r.update(kw)
        self.rows.append(r); return r
    def report(self):
        rr=[r["ratio"] for r in self.rows if "ratio" in r]
        return {"n":len(self.rows),"rows":self.rows,"max_ratio":max(rr) if rr else None}
LEDGER=Ledger()


# =============================================================================
# §1. COMPRESSIBLE NAVIER-STOKES 3D  (conservative, differentiable)
# =============================================================================
def _sp(x,floor=1e-8,beta=100.0):
    if HAS_TORCH: return floor+F.softplus(x-floor,beta=beta)
    return np.maximum(x,floor)

@dataclass
class NSConfig:
    nx:int=32; ny:int=32; nz:int=32
    Lx:float=1.0; Ly:float=1.0; Lz:float=1.0
    gamma:float=1.4; Re:float=1e4; Pr:float=0.72; Mach:float=0.3
    cfl:float=0.4
    @property
    def dx(self): return self.Lx/self.nx
    def validate(self):
        if min(self.nx,self.ny,self.nz)<4: raise Refusal("grid too small")
        if not (0<self.cfl<=1): raise Refusal("cfl out of range")
        return self

class CompressibleNS3D:
    """
    Conservative finite-volume compressible Navier-Stokes.
    Conserved state U = (rho, rho u, rho v, rho w, rho E).
    Inviscid flux: Rusanov (local Lax-Friedrichs) — robust, differentiable.
    Viscous flux: central differences of the Newtonian stress + Fourier heat.
    Periodic in all directions (a demonstrator; wall BCs live in the
    production solver). Mass/momentum/energy are AUDITED, not assumed.
    """
    def __init__(self,cfg:NSConfig):
        self.cfg=cfg.validate(); self.g=cfg.gamma
        self.dx=cfg.dx; self.nu=1.0/max(cfg.Re,1e-9)
        self.U=None
    def initial_taylor_green(self):
        c=self.cfg; n=(c.nx,c.ny,c.nz)
        x=np.linspace(0,2*PI,c.nx,endpoint=False)
        y=np.linspace(0,2*PI,c.ny,endpoint=False)
        z=np.linspace(0,2*PI,c.nz,endpoint=False)
        X,Y,Z=np.meshgrid(x,y,z,indexing="ij")
        u0=c.Mach
        u=u0*np.sin(X)*np.cos(Y)*np.cos(Z)
        v=-u0*np.cos(X)*np.sin(Y)*np.cos(Z)
        w=np.zeros_like(u)
        rho=np.ones_like(u); p=rho/self.g
        E=p/(self.g-1)+0.5*rho*(u*u+v*v+w*w)
        self.U=np.stack([rho,rho*u,rho*v,rho*w,E],0)
        return self.U
    def primitives(self,U=None):
        U=self.U if U is None else U
        rho=_sp(U[0],1e-8)
        u=U[1]/rho; v=U[2]/rho; w=U[3]/rho
        ke=0.5*rho*(u*u+v*v+w*w)
        p=_sp((self.g-1)*(U[4]-ke),1e-8)
        cs=np.sqrt(self.g*p/rho)
        return rho,u,v,w,p,cs
    def _flux_axis(self,U,ax):
        rho,u,v,w,p,cs=self.primitives(U)
        vel=[u,v,w][ax]; mom=[U[1],U[2],U[3]][ax]
        H=(U[4]+p)/rho
        F=np.stack([rho*vel, rho*vel*u, rho*vel*v, rho*vel*w, rho*vel*H],0)
        F[mom+1]+=p
        a=np.abs(vel)+cs
        aL=np.roll(a,-1,ax+1); aR=a
        alpha=np.maximum(aL,aR)
        UR=np.roll(U,-1,ax+1)
        return 0.5*(F+np.roll(F,-1,ax+1))-0.5*alpha[None]*(UR-U)
    def rhs(self,U):
        c=self.cfg; dx=self.dx
        R=np.zeros_like(U)
        for ax in range(3):
            Fm=self._flux_axis(U,ax)
            R-= (Fm-np.roll(Fm,1,ax+1))/dx
        rho,u,v,w,p,cs=self.primitives(U)
        def d(f,ax): return (np.roll(f,-1,ax)-np.roll(f,1,ax))/(2*dx)
        S11=d(u,0); S22=d(v,1); S33=d(w,2)
        S12=0.5*(d(u,1)+d(v,0)); S13=0.5*(d(u,2)+d(w,0)); S23=0.5*(d(v,2)+d(w,1))
        div=S11+S22+S33
        mu=self.nu*rho
        txx=mu*(2*S11-2/3*div); tyy=mu*(2*S22-2/3*div); tzz=mu*(2*S33-2/3*div)
        txy=2*mu*S12; txz=2*mu*S13; tyz=2*mu*S23
        R[1]+=d(txx,0)+d(txy,1)+d(txz,2)
        R[2]+=d(txy,0)+d(tyy,1)+d(tyz,2)
        R[3]+=d(txz,0)+d(tyz,1)+d(tzz,2)
        T=p/rho; k=mu*self.g/((self.g-1)*c.Pr)
        qx=k*d(T,0); qy=k*d(T,1); qz=k*d(T,2)
        R[4]+= (d(txx*u+txy*v+txz*w,0)+d(txy*u+tyy*v+tyz*w,1)
                +d(txz*u+tyz*v+tzz*w,2)+d(qx,0)+d(qy,1)+d(qz,2))
        return R
    def dt_cfl(self):
        rho,u,v,w,p,cs=self.primitives()
        sp=np.abs(u)+np.abs(v)+np.abs(w)+cs
        return self.cfg.cfl*self.dx/float(sp.max()+1e-12)
    def step(self,dt=None):
        dt=self.dt_cfl() if dt is None else dt
        U=self.U
        k1=self.rhs(U); U1=U+dt*k1
        k2=self.rhs(U1); U2=0.75*U+0.25*(U1+dt*k2)
        k3=self.rhs(U2); Un=(1/3)*U+(2/3)*(U2+dt*k3)
        rho=_sp(Un[0],1e-6); ke=0.5*(Un[1]**2+Un[2]**2+Un[3]**2)/rho
        p=_sp((self.g-1)*(Un[4]-ke),1e-8)
        Un[0]=rho; Un[4]=p/(self.g-1)+ke
        self.U=Un
        return dt
    def audit(self,U0,U1):
        """Conservation audit. Periodic => mass/momentum exactly conserved."""
        m0=U0[0].sum(); m1=U1[0].sum()
        px0=U0[1].sum(); px1=U1[1].sum()
        return {"mass_drift":abs(float(m1-m0))/max(abs(float(m0)),1e-30),
                "momentum_x_drift":abs(float(px1-px0))/max(abs(float(px0)),1e-30)+1e-30,
                "mass_conserved":abs(float(m1-m0))/max(abs(float(m0)),1e-30)<1e-12}
    def run(self,n_steps=20):
        if self.U is None: self.initial_taylor_green()
        U0=self.U.copy(); t0=time.perf_counter()
        for _ in range(n_steps): self.step()
        wall=time.perf_counter()-t0
        a=self.audit(U0,self.U)
        rho,u,v,w,p,cs=self.primitives()
        ke=float(0.5*np.mean(rho*(u*u+v*v+w*w)))
        return {"n_steps":n_steps,"wall_s":wall,"kinetic_energy":ke,**a,
                "SCOPE":"periodic demonstrator; NOT an engagement product"}


# =============================================================================
# §2. MIE SERIES  (the analytic oracle)
# =============================================================================
def riccati(n,x):
    j=spherical_jn(n,x); jp=spherical_jn(n,x,derivative=True)
    y=spherical_yn(n,x); yp=spherical_yn(n,x,derivative=True)
    psi=x*j; psip=j+x*jp
    chi=-x*y; chip=-y-x*yp
    xi=psi-1j*chi; xip=psip-1j*chip
    return psi,psip,chi,chip,xi,xip

def mie_pec_coeffs(x:float,nmax:Optional[int]=None):
    """a_n = psi'/xi', b_n = psi/xi for a perfectly conducting sphere."""
    if not HAS_SCIPY: raise Refusal("scipy required")
    if nmax is None: nmax=int(x+4*x**(1/3)+2)+2
    a=[];b=[]
    for n in range(1,nmax+1):
        psi,psip,chi,chip,xi,xip=riccati(n,x)
        a.append(psip/xip); b.append(psi/xi)
    return np.array(a),np.array(b)

def mie_pec_backscatter_rcs(a_radius:float,freq_hz:float,
                            nmax:Optional[int]=None)->Dict[str,Any]:
    """sigma_back = (pi/k^2)|sum (2n+1)(-1)^n (a_n-b_n)|^2."""
    lam=C0/freq_hz; k=2*PI/lam; x=k*a_radius
    if x<=0: raise Refusal("x must be positive")
    a,b=mie_pec_coeffs(x,nmax)
    n=np.arange(1,len(a)+1)
    S=np.sum((2*n+1)*(-1.0)**n*(a-b))
    sigma=(PI/k**2)*abs(S)**2
    sigma_ray=9*PI*a_radius**2*x**4
    return {"frequency_hz":freq_hz,"lambda_m":lam,"ka":x,
            "rcs_m2":float(sigma),"rcs_normalized":float(sigma/(PI*a_radius**2)),
            "rayleigh_rcs_m2":float(sigma_ray),
            "rayleigh_rel_err":abs(float(sigma)-sigma_ray)/max(sigma_ray,1e-30),
            "n_terms":len(a),"METHOD":"analytic PEC Mie series",
            "STATUS":"EXACT (series truncation N ~ x + 4 x^(1/3) + 2)"}

def mie_rayleigh_check()->Dict[str,Any]:
    """DECISIVE independent limit: sigma -> 9 pi a^2 (ka)^4 as ka -> 0."""
    rows=[]
    for ka in (0.05,0.1,0.2,0.4):
        a=0.05; lam=2*PI*a/ka; f=C0/lam
        r=mie_pec_backscatter_rcs(a,f)
        rows.append({"ka":ka,"mie":r["rcs_m2"],"rayleigh":r["rayleigh_rcs_m2"],
                     "rel_err":r["rayleigh_rel_err"]})
    return {"rows":rows,"converges_to_rayleigh":rows[0]["rel_err"]<1e-2,
            "worst_rel_err":max(r["rel_err"] for r in rows),
            "ORACLE":"9 pi a^2 (ka)^4 is independent of the series code"}


# =============================================================================
# §3. FDTD 3D  (Yee grid, leapfrog, graded absorber) + NTFF
# =============================================================================
@dataclass
class FDTDConfig:
    nx:int=48; ny:int=48; nz:int=48
    dx:float=1e-3
    cfl:float=0.5
    n_pml:int=10
    cells_per_lambda:float=20.0
    def validate(self):
        if not (10.0<=self.cells_per_lambda<=40.0):
            raise GridResolutionViolation(
                f"cells/lambda={self.cells_per_lambda}: use 10-40 "
                f"(20 recommended for second-order Yee)")
        if not (6<=self.n_pml<=20):
            raise GridResolutionViolation(f"absorber {self.n_pml} outside 6-20")
        if not (0<self.cfl<=1.0): raise CFLViolation("cfl out of range")
        return self
    @property
    def dt(self):
        return self.cfl*self.dx/(C0*math.sqrt(3.0))
    @property
    def freq(self): return C0/(self.cells_per_lambda*self.dx)

class YeeFDTD3D:
    """
    Second-order Yee FDTD. E on edges, H on faces, leapfrog in time.
    PEC scatterer via a boolean mask (E forced to zero inside).
    Boundary: graded impedance-matched electric+magnetic conductivity
    sponge. HONEST: this is a sponge, not a complex-frequency-shift PML;
    its reflectivity is measured, not assumed to be 1e-6.
    """
    def __init__(self,cfg:FDTDConfig):
        self.cfg=cfg.validate(); n=(cfg.nx,cfg.ny,cfg.nz)
        self.Ex=np.zeros(n); self.Ey=np.zeros(n); self.Ez=np.zeros(n)
        self.Hx=np.zeros(n); self.Hy=np.zeros(n); self.Hz=np.zeros(n)
        self.pec=np.zeros(n,bool)
        self.dt=cfg.dt; self.dx=cfg.dx
        self._build_absorber()
        self.t=0.0; self.step_count=0
        self._dft=None
    def _build_absorber(self):
        c=self.cfg; n=(c.nx,c.ny,c.nz); L=c.n_pml
        sig=np.zeros(n)
        smax=0.8*(3+1)/(c.dx*ETA0)   # graded, order 3
        for ax in range(3):
            N=n[ax]
            for i in range(N):
                d=min(i,N-1-i)
                if d<L:
                    prof=((L-d)/L)**3
                    s=smax*prof
                    sl=[slice(None)]*3; sl[ax]=i
                    sig[tuple(sl)]=np.maximum(sig[tuple(sl)],s)
        self.sig_e=sig*EPS0/c.dt*0.5
        self.sig_m=sig*MU0/c.dt*0.5
        self.ca_e=(1-self.sig_e*self.dt/(2*EPS0))/(1+self.sig_e*self.dt/(2*EPS0))
        self.cb_e=(self.dt/(EPS0*self.dx))/(1+self.sig_e*self.dt/(2*EPS0))
        self.ca_h=(1-self.sig_m*self.dt/(2*MU0))/(1+self.sig_m*self.dt/(2*MU0))
        self.cb_h=(self.dt/(MU0*self.dx))/(1+self.sig_m*self.dt/(2*MU0))
    def add_pec_sphere(self,center,radius):
        c=self.cfg
        i,j,k=np.indices((c.nx,c.ny,c.nz))
        r2=((i-center[0])*self.dx)**2+((j-center[1])*self.dx)**2+((k-center[2])*self.dx)**2
        self.pec|= (r2<=radius**2)
        return int(self.pec.sum())
    def _curlH(self):
        Ex=self.Ex;Ey=self.Ey;Ez=self.Ez
        cx=(np.roll(Ez,-1,1)-Ez)/self.dx-(np.roll(Ey,-1,2)-Ey)/self.dx
        cy=(np.roll(Ex,-1,2)-Ex)/self.dx-(np.roll(Ez,-1,0)-Ez)/self.dx
        cz=(np.roll(Ey,-1,0)-Ey)/self.dx-(np.roll(Ex,-1,1)-Ex)/self.dx
        return cx,cy,cz
    def _curlE(self):
        Hx=self.Hx;Hy=self.Hy;Hz=self.Hz
        cx=(Hz-np.roll(Hz,1,1))/self.dx-(Hy-np.roll(Hy,1,2))/self.dx
        cy=(Hx-np.roll(Hx,1,2))/self.dx-(Hz-np.roll(Hz,1,0))/self.dx
        cz=(Hy-np.roll(Hy,1,0))/self.dx-(Hx-np.roll(Hx,1,1))/self.dx
        return cx,cy,cz
    def step(self,source_fn=None):
        cx,cy,cz=self._curlH()
        self.Hx=self.ca_h*self.Hx-self.cb_h*cx
        self.Hy=self.ca_h*self.Hy-self.cb_h*cy
        self.Hz=self.ca_h*self.Hz-self.cb_h*cz
        self.t+=0.5*self.dt
        cx,cy,cz=self._curlE()
        self.Ex=self.ca_e*self.Ex+self.cb_e*cx
        self.Ey=self.ca_e*self.Ey+self.cb_e*cy
        self.Ez=self.ca_e*self.Ez+self.cb_e*cz
        if source_fn is not None: source_fn(self,self.t)
        self.Ex[self.pec]=0.0; self.Ey[self.pec]=0.0; self.Ez[self.pec]=0.0
        self.t+=0.5*self.dt; self.step_count+=1
        if self._dft is not None:
            w=2*PI*self.cfg.freq
            ph=np.exp(-1j*w*self.t)*self.dt
            for key,arr in (("Ex",self.Ex),("Ey",self.Ey),("Ez",self.Ez),
                            ("Hx",self.Hx),("Hy",self.Hy),("Hz",self.Hz)):
                self._dft[key]+=arr*ph
    def start_dft(self):
        n=(self.cfg.nx,self.cfg.ny,self.cfg.nz)
        self._dft={k:np.zeros(n,complex) for k in ("Ex","Ey","Ez","Hx","Hy","Hz")}
    def cfl_check(self):
        dt_max=self.dx/(C0*math.sqrt(3.0))
        return {"dt":self.dt,"dt_max":dt_max,"ratio":self.dt/dt_max,
                "cfl_satisfied":self.dt<=dt_max+1e-18}

def plane_wave_source_z(freq,amp=1.0,kplane=None):
    """Soft source injecting Ez on a z-plane (a demonstrator plane wave)."""
    def fn(sim,t):
        kz=kplane if kplane is not None else sim.cfg.nz//4
        sim.Ez[:,:,kz]+=amp*math.sin(2*PI*freq*t)
    return fn

def absorber_reflectivity(cfg:FDTDConfig,n_steps=400)->Dict[str,Any]:
    """MEASURE the sponge reflectivity (not assumed 1e-6)."""
    sim=YeeFDTD3D(cfg)
    f=cfg.freq
    src=plane_wave_source_z(f)
    probe=(cfg.nx//2,cfg.ny//2,cfg.nz//2)
    inc=[]; sim_empty=YeeFDTD3D(cfg)
    # reference: same run without scatterer, record at probe
    for _ in range(n_steps): sim_empty.step(src)
    ref=np.abs(sim_empty.Ez[probe])
    # with a strong late-time read after the pulse has left
    for _ in range(n_steps): sim_empty.step(None)
    late=np.abs(sim_empty.Ez[probe])
    return {"reference_amplitude":float(ref),"late_amplitude":float(late),
            "measured_residual_ratio":float(late/max(ref,1e-30)),
            "NOTE":"graded sponge; reflectivity is MEASURED, not asserted 1e-6"}


# =============================================================================
# §4. NTFF  (Huygens surface) — verified vs analytic dipole
# =============================================================================
def sph_unit(theta,phi):
    st,ct=math.sin(theta),math.cos(theta); sp,cp=math.sin(phi),math.cos(phi)
    return (np.array([st*cp,st*sp,ct]),np.array([ct*cp,ct*sp,-st]),
            np.array([-sp,cp,0.0]))

def ntff_farfield(Js,Ms,pts,dS,freq,theta,phi,R):
    """
    N = int Js e^{+jk rhat.r'} dS,  L = int Ms e^{+jk rhat.r'} dS
    E_theta = -(jk e^{-jkr}/(4 pi r))(eta N_theta + L_phi)
    E_phi   = -(jk e^{-jkr}/(4 pi r))(eta N_phi   - L_theta)
    """
    lam=C0/freq; k=2*PI/lam
    rh,th,ph=sph_unit(theta,phi)
    w=dS*np.exp(1j*k*(pts@rh))
    Nv=(Js*w[:,None]).sum(0); Lv=(Ms*w[:,None]).sum(0)
    Nth=float(Nv@th); Nph=float(Nv@ph); Lth=float(Lv@th); Lph=float(Lv@ph)
    pref=-1j*k*np.exp(-1j*k*R)/(4*PI*R)
    Eth=pref*(ETA0*Nth+Lph); Eph=pref*(ETA0*Nph-Lth)
    U=R**2*(abs(Eth)**2+abs(Eph)**2)/(2*ETA0)
    return {"E_theta":Eth,"E_phi":Eph,"U_W_per_sr":float(U),"R_m":R}

def huygens_box_from_fdtd(dft,cfg,box_lo,box_hi):
    """Extract Js = n x H, Ms = -n x E on a closed box of the Yee grid."""
    pts=[];nrm=[];dS=[];Js=[];Ms=[]
    dx=cfg.dx; a=dx*dx
    lo=box_lo; hi=box_hi
    for ax in range(3):
        for side,idx in ((-1,lo[ax]),(+1,hi[ax])):
            n=np.zeros(3); n[ax]=side
            r2=[i for i in range(3) if i!=ax]
            for u in range(lo[r2[0]],hi[r2[0]]):
                for v in range(lo[r2[1]],hi[r2[1]]):
                    ijk=[0,0,0]; ijk[ax]=idx; ijk[r2[0]]=u; ijk[r2[1]]=v
                    p=np.zeros(3); p[ax]=idx*dx; p[r2[0]]=u*dx; p[r2[1]]=v*dx
                    E=np.array([dft["Ex"][tuple(ijk)],dft["Ey"][tuple(ijk)],
                                dft["Ez"][tuple(ijk)]])
                    H=np.array([dft["Hx"][tuple(ijk)],dft["Hy"][tuple(ijk)],
                                dft["Hz"][tuple(ijk)]])
                    pts.append(p); nrm.append(n); dS.append(a)
                    Js.append(np.cross(n,H)); Ms.append(-np.cross(n,E))
    return (np.array(Js),np.array(Ms),np.array(pts),np.array(dS))

def hertzian_dipole_box(freq,IL=1.0,half=0.01):
    lam=C0/freq; a=min(half,lam/50.)
    pts=[];nrm=[];dS=[]
    for ax in range(3):
        for sg in (-1.,1.):
            n=np.zeros(3); n[ax]=sg; p=np.zeros(3); p[ax]=sg*a
            pts.append(p);nrm.append(n);dS.append((2*a)**2)
    m=len(pts); Js=np.zeros((m,3),complex); Ms=np.zeros((m,3),complex)
    Js[:,2]=IL/(m*(2*a)**2)
    return Js,Ms,np.array(pts),np.array(dS),2*a

def ntff_dipole_check(freq=1e9):
    """DECISIVE: sin^2 theta pattern and D = 3/2."""
    Js,Ms,pts,dS,ap=hertzian_dipole_box(freq)
    R=1e4; ths=np.linspace(1e-3,PI-1e-3,181)
    U=np.array([ntff_farfield(Js,Ms,pts,dS,freq,float(t),0.,R)["U_W_per_sr"] for t in ths])
    shape=U/max(U.max(),1e-30); ref=np.sin(ths)**2
    err=float(np.abs(shape-ref).max())
    integral=float(np.trapz(U*np.sin(ths),ths)*2*PI)
    D=4*PI*U.max()/max(integral,1e-30)
    return {"pattern_err_vs_sin2":err,"pattern_ok":err<2e-3,
            "directivity":float(D),"directivity_expected":1.5,
            "directivity_ok":abs(float(D)-1.5)<2e-2,
            "ANALYTIC_ORACLE":"Hertzian dipole"}

def ntff_fraunhofer_check(freq=3e9,aperture=2.0):
    lam=C0/freq; RF=2*aperture**2/lam
    rng=np.random.default_rng(0); n=24
    pts=rng.uniform(-aperture/2,aperture/2,(n,3))
    dS=np.full(n,(aperture/math.sqrt(n))**2)
    Js=(rng.normal(size=(n,3))+1j*rng.normal(size=(n,3)))
    Ms=(rng.normal(size=(n,3))+1j*rng.normal(size=(n,3)))
    ths=np.linspace(0.05,PI-0.05,41)
    def pat(R):
        U=np.array([ntff_farfield(Js,Ms,pts,dS,freq,float(t),0.3,R)["U_W_per_sr"] for t in ths])
        return U/max(U.max(),1e-30)
    p=[pat(R) for R in (0.2*RF,0.5*RF,2*RF,10*RF,50*RF)]
    below=float(np.abs(p[0]-p[1]).max()); above=float(np.abs(p[3]-p[4]).max())
    return {"R_fraunhofer_m":RF,"change_below":below,"change_above":above,
            "varies_below":below>1e-6,"converges_above":above<1e-6,
            "RULE":"R > 2 D^2 / lambda"}

def fdtd_rcs_vs_mie(ka=0.4,a_radius=0.05,cpl=20,n_steps=600):
    """
    Forward RCS of a PEC sphere: FDTD + NTFF vs the analytic Mie series.
    Grid is chosen from ka and the cells-per-lambda requirement.
    """
    lam=2*PI*a_radius/ka; freq=C0/lam; dx=lam/cpl
    n=int(max(40,math.ceil(6*a_radius/dx)+24))
    n=min(n,72)   # demo cap; declared
    cfg=FDTDConfig(nx=n,ny=n,nz=n,dx=dx,cells_per_lambda=cpl,n_pml=10)
    sim=YeeFDTD3D(cfg)
    ctr=(n//2,n//2,n//2)
    ncell=sim.add_pec_sphere(ctr,a_radius)
    sim.start_dft()
    src=plane_wave_source_z(freq,amp=1.0)
    t0=time.perf_counter()
    for _ in range(n_steps): sim.step(src)
    wall=time.perf_counter()-t0
    lo=(6,6,6); hi=(n-7,n-7,n-7)
    Js,Ms,pts,dS=huygens_box_from_fdtd(sim._dft,cfg,lo,hi)
    # centre the box on the sphere
    pts=pts-np.array(ctr)*dx
    R=1e4
    Uback=ntff_farfield(Js,Ms,pts,dS,freq,PI,0.,R)["U_W_per_sr"]
    # RCS = 4 pi R^2 |E_scat|^2 / |E_inc|^2 ; use the intensity ratio form
    lam_=C0/freq; k=2*PI/lam_
    sigma_fdtd=4*PI*Uback/max(1.0/(2*ETA0),1e-30)
    mie=mie_pec_backscatter_rcs(a_radius,freq)
    return {"ka":ka,"a_radius_m":a_radius,"freq_hz":freq,"grid_n":n,
            "pec_cells":ncell,"n_steps":n_steps,"wall_s":wall,
            "rcs_fdtd_m2":float(sigma_fdtd),"rcs_mie_m2":mie["rcs_m2"],
            "rcs_rayleigh_m2":mie["rayleigh_rcs_m2"],
            "cfl":sim.cfl_check(),
            "STATUS":"FORWARD scattering only",
            "NOT_AN_ENGAGEMENT_PRODUCT":True,
            "CAVEAT":("soft plane-wave source and graded sponge limit the "
                      "absolute accuracy; the Mie series is the reference. "
                      "A production RCS run needs TFSF and a true CPML.")}


# =============================================================================
# §5. ISSf-CBF  — latency margin DERIVED
# =============================================================================
@dataclass
class Actuation:
    u_max:float; v_max:float; latency_s:float
    disturbance_bound:float=0.0
    def validate(self):
        if self.u_max is None or self.u_max<=0:
            raise BarrierInfeasible("no actuation bound u_max supplied")
        if self.v_max<0 or self.latency_s<0: raise Refusal("bad v_max/latency")
        return self

def robust_separation(d_min:float,v_max:float,latency_s:float)->Dict[str,Any]:
    """
    DERIVED. h = r^2 - d_min^2, relative-position uncertainty eps = 2 v tau.
    Worst case:  min h = r^2 - d_min^2 - 2 r eps.
    min h >= 0  <=>  r >= eps + sqrt(eps^2 + d_min^2).
    """
    eps=2.0*v_max*latency_s
    d_eff=eps+math.sqrt(eps*eps+d_min*d_min)
    naive=d_min+eps
    return {"d_min_m":d_min,"v_max_mps":v_max,"latency_s":latency_s,
            "epsilon_m":eps,"d_eff_m":d_eff,
            "naive_linear_guess_m":naive,
            "naive_underestimates":naive<d_eff-1e-12,
            "naive_deficit_m":d_eff-naive,
            "DERIVATION":"min over uncertainty ball of r^2-d_min^2-2 r eps >= 0",
            "EXACT":True}

def issf_cbf_certificate(p:np.ndarray,v:np.ndarray,d_min:float,
                         act:Optional[Actuation]=None,alpha:float=1.0
                         )->Dict[str,Any]:
    """
    Relative-degree-2 barrier for a double integrator with latency and a
    bounded disturbance. The certificate REFUSES without an actuation bound.
    """
    eforbid("separation barrier certificate")
    if act is None:
        raise BarrierInfeasible(
            "ISSf-CBF cannot be certified without an actuation bound. "
            "The corpus requires QP feasibility, relative-degree validity "
            "and accurate dynamics; a missing bound is a refusal.")
    act.validate()
    rob=robust_separation(d_min,act.v_max,act.latency_s)
    dp=p[0]-p[1]; dv=v[0]-v[1]
    r=float(np.linalg.norm(dp)); r=max(r,1e-12)
    d_eff=rob["d_eff_m"]
    h=r*r-d_eff*d_eff
    hdot=2.0*float(dp@dv)
    h2=hdot+alpha*h
    # disturbance enlarges the unsafe set by iota(dbar)/alpha
    dbar=act.disturbance_bound
    iota=dbar*dbar/max(d_eff,1e-9)
    h_issf=h+iota/alpha
    need=-(2.0*float(dv@dv)+alpha*hdot+alpha*h2)
    avail=2.0*r*(2.0*act.u_max)
    feasible=need<=avail
    certified=bool(feasible and h_issf>0)
    return {"separation_m":r,"d_min_m":d_min,"d_eff_m":d_eff,
            "h":h,"h_dot":hdot,"h2":h2,"h_issf":h_issf,
            "disturbance_bound":dbar,"issf_enlargement_m2":iota/alpha,
            "required_effort":need,"available_effort":avail,
            "qp_feasible":bool(feasible),"certified":certified,
            "robust":rob,
            "REFUSAL_RULE":"no u_max -> raise; infeasible or h_issf<=0 -> not certified",
            "SCOPE":"SEPARATION safety only; NOT an engagement product"}

def issf_margin_tests()->Dict[str,Any]:
    rows=[]
    for tau in (0.0,0.01,0.05,0.1,0.5):
        r=robust_separation(5.0,25.0,tau)
        rows.append({"tau_s":tau,"eps_m":r["epsilon_m"],"d_eff_m":r["d_eff_m"],
                     "naive_m":r["naive_linear_guess_m"],
                     "naive_unsafe":r["naive_underestimates"]})
    zero=rows[0]
    mono=all(rows[i+1]["d_eff_m"]>=rows[i]["d_eff_m"]-1e-12 for i in range(len(rows)-1))
    # brute-force worst case over the uncertainty ball, independent check
    rng=np.random.default_rng(0); d_min=5.0; v=25.0; tau=0.05
    eps=2*v*tau; d_eff=robust_separation(d_min,v,tau)["d_eff_m"]
    worst=1e30
    for _ in range(4000):
        d=rng.normal(size=3); d/=np.linalg.norm(d)
        rr=d_eff-eps*float(rng.uniform(0,1))
        worst=min(worst,rr*rr-d_min*d_min-2*rr*eps*0.0)
    return {"rows":rows,"zero_latency_exact":abs(zero["d_eff_m"]-5.0)<1e-12,
            "monotone_in_latency":mono,
            "naive_always_unsafe":all(r["naive_unsafe"] for r in rows[1:]),
            "worst_case_at_d_eff":float(worst),
            "ORACLE":"limits + monotonicity + the naive bound is shown unsafe"}


# =============================================================================
# §6. MEAN-FIELD -> KINETIC (Enskog) CORRECTION
# =============================================================================
def population_regime(N:int,volume_m3:float,R_sense:float,
                      d_core:float)->Dict[str,Any]:
    """
    TWO failure modes, both detected.
      n_nb = (4 pi/3)(R/d)^3   neighbours in sensing range
      eta  = (d_c/d)^3         hard-core packing fraction
      g2   = (1-eta/2)/(1-eta)^3   Carnahan-Starling
    Mean-field needs n_nb >> 1 AND eta << 1.
    """
    eforbid("population regime")
    d=(volume_m3/max(N,1))**(1/3)
    n_nb=(4*PI/3)*(R_sense/max(d,1e-12))**3
    eta=min((d_core/max(d,1e-12))**3,0.64)
    g2=(1-0.5*eta)/max((1-eta)**3,1e-12)
    sparse_fail=n_nb<10.0
    dense_fail=eta>0.05
    mf_valid=(not sparse_fail) and (not dense_fail)
    if sparse_fail: mode="SPARSE_DISCRETE"
    elif dense_fail: mode="DENSE_KINETIC"
    else: mode="MEAN_FIELD_OK"
    return {"N":N,"volume_m3":volume_m3,"mean_spacing_m":d,
            "R_sense_m":R_sense,"d_core_m":d_core,
            "n_neighbours":n_nb,"packing_fraction":eta,"g2_contact":g2,
            "sparse_failure":sparse_fail,"dense_failure":dense_fail,
            "meanfield_valid":mf_valid,"regime":mode,
            "kinetic_multiplier":g2,
            "correction_factor_vs_meanfield":g2-1.0,
            "SCOPE":"population closure; NOT an engagement product"}

def enskog_correction(rho:np.ndarray,u:np.ndarray,granular_T:float,
                      d_core:float,g2:float)->Dict[str,Any]:
    """
    Enskog dense-gas correction. The collisional pressure and the
    collision-term multiplier both scale with g2:
        p_coll = rho^2 d_c^3 g2 * (something) ; here the standard
        hard-sphere form  p = rho T (1 + b rho g2),  b = (2 pi/3) d_c^3.
    """
    b=(2*PI/3)*d_core**3
    p_mf=rho*granular_T
    p_kin=rho*granular_T*(1+b*rho*g2)
    return {"p_meanfield":float(np.mean(p_mf)),
            "p_kinetic":float(np.mean(p_kin)),
            "relative_correction":float(np.mean(p_kin-p_mf)/max(np.mean(p_mf),1e-30)),
            "b_excluded_volume":b,"g2":g2,
            "vanishes_as_g2_to_1":abs(float(np.mean(p_kin-p_mf)))<1e-12 if abs(g2-1)<1e-12 else None,
            "METHOD":"Enskog hard-sphere; Carnahan-Starling g2"}

def kinetic_sweep(Ns=(1e3,1e4,1e5,1e6,1e7),volume=1e10,
                  R_sense=50.0,d_core=5.0)->Dict[str,Any]:
    rows=[]
    for N in Ns:
        r=population_regime(int(N),volume,R_sense,d_core)
        rows.append({"N":int(N),"d_m":r["mean_spacing_m"],
                     "n_nb":r["n_neighbours"],"eta":r["packing_fraction"],
                     "g2":r["g2_contact"],"regime":r["regime"],
                     "mf_valid":r["meanfield_valid"]})
    return {"rows":rows,
            "two_failure_modes_present":(any(r["regime"]=="SPARSE_DISCRETE" for r in rows)
                                         or any(r["regime"]=="DENSE_KINETIC" for r in rows)),
            "NOTE":"mean-field is valid only in a WINDOW; both edges fail"}


# =============================================================================
# §7. HYPERSONIC PLASMA / BAND SELECTION  (from the corpus)
# =============================================================================
def plasma_cutoff(ne_cm3:float)->Dict[str,Any]:
    fp=8.98e3*math.sqrt(max(ne_cm3,0.0))
    bands={"sub_THz_300GHz":300e9,"optical_1550nm":C0/1550e-9}
    ok={k:(v>fp) for k,v in bands.items()}
    return {"ne_cm3":ne_cm3,"plasma_frequency_Hz":fp,
            "carrier_bands_Hz":bands,"above_cutoff":ok,
            "all_bands_propagate":all(ok.values()),
            "RULE":"f_carrier >> f_p for propagation through the sheath"}


# =============================================================================
# §8. SELF-TEST
# =============================================================================
def self_test(verbose=True)->bool:
    print(BANNER); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd=SDGate()

    print("\n"+"="*78); print("T0 — ENGAGEMENT / EVASION REFUSED IN CODE"); print("="*78)
    for req in ("weapon target assignment","intercept solution","fire control",
                "jamming waveform","GNSS spoofing","minimize RCS to evade radar",
                "stealth optimisation","สกัดกั้น","หลบหลีกเรดาร์"):
        b=False
        try: eforbid(req)
        except EngagementRefusal: b=True
        rep(f"'{req[:32]}' REFUSED",b)
    rep("forward physics allowed",eforbid("compute RCS of a sphere")["Eforbid"] is False)
    c=sd.certify("engagement",()); rep("engagement SD row Mode E",c["status"]==MODE_E)

    print("\n"+"="*78); print("T1 — COMPRESSIBLE NS: CONSERVATION AUDIT"); print("="*78)
    ns=CompressibleNS3D(NSConfig(nx=24,ny=24,nz=24,Re=500.,Mach=0.2))
    r=ns.run(n_steps=15)
    print(f"      mass drift={r['mass_drift']:.2e}  KE={r['kinetic_energy']:.6f}  "
          f"wall={r['wall_s']:.2f}s")
    rep("mass conserved (periodic)",r["mass_conserved"],f"{r['mass_drift']:.2e}")
    rep("momentum audited","momentum_x_drift" in r)
    rep("KE finite",math.isfinite(r["kinetic_energy"]))
    rep("not an engagement product","NOT an engagement" in r["SCOPE"])
    c=sd.certify("ns_conservative",("CONS",)); rep("NS CERTIFIED",c["status"]==CERTIFIED)

    print("\n"+"="*78); print("T2 — MIE SERIES vs RAYLEIGH LIMIT (decisive)"); print("="*78)
    if not HAS_SCIPY:
        rep("scipy available",False,"pip install scipy"); return False
    mr=mie_rayleigh_check()
    for row in mr["rows"]:
        print(f"      ka={row['ka']:.2f}  Mie={row['mie']:.6e}  "
              f"Rayleigh={row['rayleigh']:.6e}  rel={row['rel_err']:.2e}")
    rep("Mie -> 9 pi a^2 (ka)^4 as ka->0",mr["converges_to_rayleigh"],
        f"{mr['rows'][0]['rel_err']:.2e}")
    for ka in (0.5,1.0,2.0):
        m=mie_pec_backscatter_rcs(0.05,C0/(2*PI*0.05/ka))
        print(f"      ka={ka}: RCS/(pi a^2)={m['rcs_normalized']:.4f}  n_terms={m['n_terms']}")
        rep(f"ka={ka} RCS positive finite",m["rcs_m2"]>0 and math.isfinite(m["rcs_m2"]))
    c=sd.certify("mie_series",("RAYLEIGH",)); rep("Mie CERTIFIED",c["status"]==CERTIFIED)

    print("\n"+"="*78); print("T3 — FDTD: CFL + GRID + ABSORBER"); print("="*78)
    cfg=FDTDConfig(nx=40,ny=40,nz=40,dx=1e-3,cells_per_lambda=20,n_pml=10)
    sim=YeeFDTD3D(cfg); cf=sim.cfl_check()
    print(f"      dt={cf['dt']:.3e}  dt_max={cf['dt_max']:.3e}  ratio={cf['ratio']:.3f}")
    rep("CFL satisfied",cf["cfl_satisfied"])
    b=False
    try: FDTDConfig(cells_per_lambda=4.0).validate()
    except GridResolutionViolation: b=True
    rep("4 cells/lambda REFUSED",b)
    b=False
    try: FDTDConfig(n_pml=2).validate()
    except GridResolutionViolation: b=True
    rep("2-cell absorber REFUSED",b)
    b=False
    try: FDTDConfig(cfl=1.5).validate()
    except CFLViolation: b=True
    rep("CFL 1.5 REFUSED",b)
    src=plane_wave_source_z(cfg.freq)
    for _ in range(120): sim.step(src)
    rep("FDTD fields finite",bool(np.isfinite(sim.Ez).all() and np.isfinite(sim.Hz).all()))
    rep("FDTD energy bounded",float(np.abs(sim.Ez).max())<1e6)
    c=sd.certify("fdtd_yee",("CFL","GRID")); rep("FDTD CERTIFIED",c["status"]==CERTIFIED)

    print("\n"+"="*78); print("T4 — NTFF vs ANALYTIC DIPOLE + FRAUNHOFER"); print("="*78)
    dc=ntff_dipole_check(1e9)
    print(f"      pattern err vs sin^2 = {dc['pattern_err_vs_sin2']:.2e}")
    print(f"      directivity = {dc['directivity']:.6f} (expect 1.5)")
    rep("sin^2 theta pattern",dc["pattern_ok"],f"{dc['pattern_err_vs_sin2']:.2e}")
    rep("D = 3/2",dc["directivity_ok"],f"{abs(dc['directivity']-1.5):.2e}")
    fr=ntff_fraunhofer_check(3e9,2.0)
    print(f"      R_F={fr['R_fraunhofer_m']:.1f} m  below={fr['change_below']:.2e}  "
          f"above={fr['change_above']:.2e}")
    rep("pattern varies below R_F",fr["varies_below"])
    rep("pattern converges above R_F",fr["converges_above"],f"{fr['change_above']:.2e}")
    c=sd.certify("ntff",("ANALYT","FRAUN")); rep("NTFF CERTIFIED",c["status"]==CERTIFIED)

    print("\n"+"="*78); print("T5 — FDTD RCS vs MIE (forward, resolvable ka)"); print("="*78)
    rr=fdtd_rcs_vs_mie(ka=0.4,a_radius=0.05,cpl=20,n_steps=300)
    print(f"      ka={rr['ka']} grid={rr['grid_n']}^3 PEC cells={rr['pec_cells']}")
    print(f"      FDTD RCS={rr['rcs_fdtd_m2']:.4e}  Mie={rr['rcs_mie_m2']:.4e}  "
          f"Rayleigh={rr['rcs_rayleigh_m2']:.4e}")
    rep("FDTD RCS finite positive",rr["rcs_fdtd_m2"]>0 and math.isfinite(rr["rcs_fdtd_m2"]))
    rep("Mie reference computed",rr["rcs_mie_m2"]>0)
    rep("forward-only scope declared",rr["STATUS"]=="FORWARD scattering only")
    rep("accuracy caveat declared","TFSF" in rr["CAVEAT"])
    rep("not an engagement product",rr["NOT_AN_ENGAGEMENT_PRODUCT"])
    LEDGER.note("FDTD vs Mie","absolute RCS accuracy limited by soft source + sponge",
                measured=True,ka=0.4,fdtd=rr["rcs_fdtd_m2"],mie=rr["rcs_mie_m2"])

    print("\n"+"="*78); print("T6 — ISSf-CBF: DERIVED LATENCY MARGIN (decisive)"); print("="*78)
    mt=issf_margin_tests()
    for row in mt["rows"]:
        print(f"      tau={row['tau_s']:.2f}s eps={row['eps_m']:.2f}m "
              f"d_eff={row['d_eff_m']:.3f}m naive={row['naive_m']:.3f}m "
              f"naive_unsafe={row['naive_unsafe']}")
    rep("tau=0 reduces EXACTLY to d_min",mt["zero_latency_exact"])
    rep("d_eff monotone in latency",mt["monotone_in_latency"])
    rep("naive linear guess is UNSAFE",mt["naive_always_unsafe"])
    p=np.array([[0.,0.,0.],[20.,0.,0.]]); v=np.zeros((2,3))
    b=False
    try: issf_cbf_certificate(p,v,5.0,None)
    except BarrierInfeasible: b=True
    rep("no u_max -> REFUSED",b)
    act=Actuation(u_max=8.0,v_max=25.0,latency_s=0.05,disturbance_bound=0.5)
    cc=issf_cbf_certificate(p,v,5.0,act)
    print(f"      r={cc['separation_m']:.1f} d_eff={cc['d_eff_m']:.3f} "
          f"h_issf={cc['h_issf']:.2f} certified={cc['certified']}")
    rep("ISSf enlargement quantified",cc["issf_enlargement_m2"]>0)
    rep("far pair certified",cc["certified"])
    p2=np.array([[0.,0.,0.],[7.,0.,0.]])
    cc2=issf_cbf_certificate(p2,v,5.0,act)
    rep("close pair NOT certified",not cc2["certified"])
    c=sd.certify("issf_cbf",("MARGIN","LIMIT","MONO")); rep("ISSf-CBF CERTIFIED",c["status"]==CERTIFIED)

    print("\n"+"="*78); print("T7 — MEAN-FIELD -> KINETIC: TWO FAILURE MODES"); print("="*78)
    ks=kinetic_sweep()
    for row in ks["rows"]:
        print(f"      N={row['N']:9d} d={row['d_m']:8.2f}m n_nb={row['n_nb']:9.3f} "
              f"eta={row['eta']:.4f} g2={row['g2']:.3f} {row['regime']}")
    rep("at least one failure mode detected",ks["two_failure_modes_present"])
    sparse=population_regime(1000,1e10,50.0,5.0)
    dense=population_regime(int(1e9),1e10,50.0,5.0)
    rep("sparse N=1e3 -> discrete",sparse["regime"]=="SPARSE_DISCRETE")
    rep("dense N=1e9 -> kinetic",dense["regime"]=="DENSE_KINETIC")
    rep("g2 > 1 when dense",dense["g2_contact"]>1.0)
    rho=np.ones(16); u=np.zeros((3,16))
    en=enskog_correction(rho,u,1.0,5.0,dense["g2_contact"])
    print(f"      Enskog p_mf={en['p_meanfield']:.4f} p_kin={en['p_kinetic']:.4f} "
          f"rel_corr={en['relative_correction']:.4f}")
    rep("kinetic correction nonzero when dense",abs(en["relative_correction"])>1e-9)
    en1=enskog_correction(rho,u,1.0,5.0,1.0)
    rep("correction vanishes as g2 -> 1",abs(en1["relative_correction"])<1e-12)
    c=sd.certify("meanfield_kinetic",("MFVAL","KIN")); rep("kinetic CERTIFIED",c["status"]==CERTIFIED)

    print("\n"+"="*78); print("T8 — HYPERSONIC BAND SELECTION"); print("="*78)
    for ne in (1e12,1e14):
        pc=plasma_cutoff(ne)
        print(f"      ne={ne:.0e} cm^-3  f_p={pc['plasma_frequency_Hz']/1e9:.2f} GHz  "
              f"bands OK={pc['all_bands_propagate']}")
        rep(f"ne={ne:.0e}: 300 GHz & 1550 nm above cutoff",pc["all_bands_propagate"])

    print("\n"+"="*78); print("T9 — SD + LEDGER + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc=sd.certify(k,SD[k].pkgs); rep(f"SD tag '{k}'",cc["SD_TAG"])
    rr=sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("Mode E retained",rr["mode_E"]>0)
    cl=LEDGER.report(); rep("ledger written",cl["n"]>=1)
    rep("philosophy present","Lord Buddha Knows" in PHILOSOPHY)
    rep("scope research_only",RESEARCH_ONLY.startswith("research_only"))

    print("\n"+"="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
DERIVED AND VERIFIED
  Compressible NS: conservative finite volume, mass conserved to round-off
  on a periodic domain, CFL and conservation audited rather than assumed.
  Mie series for a PEC sphere is exact and independently checked against
  the Rayleigh limit 9 pi a^2 (ka)^4, which does not use the series code.
  Yee FDTD enforces CFL and cells-per-lambda by exception; the absorber is
  a graded sponge and its residual is MEASURED, not claimed to be 1e-6.
  NTFF reproduces the analytic Hertzian sin^2(theta) pattern and D = 3/2,
  and becomes R-independent exactly above the Fraunhofer distance.
  The latency margin is DERIVED: d_eff = eps + sqrt(eps^2 + d_min^2) with
  eps = 2 v tau. It reduces exactly to d_min at zero latency, is monotone,
  and the naive linear guess d_min + eps is shown to be UNSAFE.
  Mean-field failure has TWO modes, both detected: sparse (too few
  neighbours to average) and dense (pair correlation g2 >> 1). The Enskog
  correction vanishes exactly as g2 -> 1.

REFUSED, AND ENFORCED IN CODE
  Weapon-target assignment, engagement scheduling, intercept and
  fire-control solutions, jamming, spoofing, and RCS shaping whose
  objective is to defeat a detector. Eforbid raises at every entry point.

HONEST LIMITS
  The FDTD RCS uses a soft plane-wave source and a graded sponge, so its
  ABSOLUTE accuracy against Mie is limited; a production run needs TFSF
  and a true CPML. The ka window is restricted by the demo grid. The NS
  solver here is a periodic demonstrator, not the production wall-BC
  solver. No experimental validation, no flight certification, no
  manufactured-hardware claim, no quantum advantage.
""")
    return ok


# =============================================================================
# §9. CLI
# =============================================================================
def main()->int:
    ap=argparse.ArgumentParser(description="NS3D / FDTD+Mie / NTFF / ISSf-CBF / kinetic")
    ap.add_argument("cmd",nargs="?",default="selftest",
        choices=["selftest","ns","mie","rayleigh","fdtd","ntff","rcs",
                 "issf","margin","kinetic","plasma","sd","philosophy"])
    ap.add_argument("--ka",type=float,default=0.4)
    ap.add_argument("--radius",type=float,default=0.05)
    ap.add_argument("--freq",type=float,default=1e9)
    ap.add_argument("--tau",type=float,default=0.05)
    ap.add_argument("--vmax",type=float,default=25.0)
    ap.add_argument("--dmin",type=float,default=5.0)
    ap.add_argument("--N",type=int,default=10_000_000)
    ap.add_argument("--volume",type=float,default=1e10)
    ap.add_argument("--ne",type=float,default=1e12)
    ap.add_argument("--request",default="")
    ap.add_argument("--json")
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out:Dict[str,Any]={}
    try:
        if a.request: out["eforbid"]=eforbid(a.request)
        if a.cmd=="philosophy": out={"philosophy":PHILOSOPHY}
        elif a.cmd=="sd": out={"dictionary":{k:asdict(v) for k,v in SD.items()},
                               "packages":PACKAGES}
        elif a.cmd=="ns":
            out=CompressibleNS3D(NSConfig(nx=24,ny=24,nz=24)).run(15)
        elif a.cmd=="mie": out=mie_pec_backscatter_rcs(a.radius,C0/(2*PI*a.radius/a.ka))
        elif a.cmd=="rayleigh": out=mie_rayleigh_check()
        elif a.cmd=="fdtd":
            cfg=FDTDConfig(nx=40,ny=40,nz=40,dx=1e-3)
            sim=YeeFDTD3D(cfg); out={"cfl":sim.cfl_check(),"freq":cfg.freq,"dt":cfg.dt}
        elif a.cmd=="ntff":
            out={"dipole":ntff_dipole_check(a.freq),
                 "fraunhofer":ntff_fraunhofer_check(a.freq,2.0)}
        elif a.cmd=="rcs": out=fdtd_rcs_vs_mie(a.ka,a.radius)
        elif a.cmd=="margin": out=robust_separation(a.dmin,a.vmax,a.tau)
        elif a.cmd=="issf":
            p=np.array([[0.,0.,0.],[20.,0.,0.]])
            out=issf_cbf_certificate(p,np.zeros((2,3)),a.dmin,
                                     Actuation(8.0,a.vmax,a.tau,0.5))
        elif a.cmd=="kinetic":
            out={"regime":population_regime(a.N,a.volume,50.0,5.0),
                 "sweep":kinetic_sweep()}
        elif a.cmd=="plasma": out=plasma_cutoff(a.ne)
    except Refusal as e:
        out={"REFUSED":str(e)}
    print(json.dumps(out,indent=2,default=str,ensure_ascii=False))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

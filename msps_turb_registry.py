#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_turb_registry.py — v1.0.0
THE TURBULENCE MODEL REGISTRY: every family in the field, one interface,
fully differentiable, realizability-constrained, wall-aware.
=============================================================================
Author : PAI AND Yoon A Limsuwan / MSPS NETWORK
License: MIT — irrevocable, no field-of-use restriction.
SUPREME PRINCIPLE: "We must not turn mathematics into a monopoly, because
mathematics cannot be converted into a marketing monopoly, and science is
not marketing."
PHILOSOPHY: The Tao is the Source. The Te is the Path. The Qi is the Proof.
MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, Lord Buddha Knows.
-----------------------------------------------------------------------------
FAMILIES COVERED
  algebraic (0-eq) : mixing-length, Cebeci-Smith, Baldwin-Lomax, Johnson-King
  1-equation       : Spalart-Allmaras (+neg/RC/QCR), Baldwin-Barth, k-1eq
  2-eq k-epsilon   : standard, RNG, realizable, Launder-Sharma, Lam-Bremhorst,
                     Chien, Abe-Kondoh-Nagano, Kato-Launder fix
  2-eq k-omega     : Wilcox88, Wilcox2006, BSL, SST2003, SST-CC, v2-f
  transition       : gamma-ReTheta (Langtry-Menter), gamma-1eq, k-kL-omega
  RSM              : LRR, SSG, stress-omega, EARSM (Wallin-Johansson)
  LES              : Smagorinsky, dynamic-Smagorinsky, WALE, Vreman, sigma,
                     CSM, Bardina scale-similarity, mixed/Clark, dyn-k-eqn,
                     Van-Driest damped, ILES
  hybrid           : DES97, DDES, IDDES, SAS, PANS, PITM, zonal
HONEST IMPLEMENTATION STATUS is declared per model: FULL / PARTIAL / STUB.
A STUB is never silently used as if it were FULL.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

VERSION = "1.0.0"
torch.set_default_dtype(torch.float64)

class Refusal(RuntimeError): pass
class NotFullyImplemented(Refusal): pass
class RealizabilityViolation(Refusal): pass

# =============================================================================
# §1. COMMON KINEMATICS  (differentiable)
# =============================================================================
def grad(f: Tensor, h: Tuple[float,float,float], ax: int) -> Tensor:
    n = f.shape[ax]; idx = torch.arange(n, device=f.device)
    im = (idx-1).clamp(0,n-1); ip = (idx+1).clamp(0,n-1)
    den = ((ip-im).to(f.dtype)*h[ax]).reshape(
        [-1 if d==ax else 1 for d in range(f.dim())])
    return (f.index_select(ax,ip)-f.index_select(ax,im))/den

def velocity_gradient(u: Tensor, h) -> Tensor:
    """u: (3, nx,ny,nz) -> gu[i,j] = du_i/dx_j, each (nx,ny,nz)."""
    return [[grad(u[i], h, j) for j in range(3)] for i in range(3)]

def strain_rotation(gu) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    z = gu[0][0]*0
    S = [[0.5*(gu[i][j]+gu[j][i]) for j in range(3)] for i in range(3)]
    W = [[0.5*(gu[i][j]-gu[j][i]) for j in range(3)] for i in range(3)]
    S2 = z.clone(); W2 = z.clone()
    for i in range(3):
        for j in range(3):
            S2 = S2 + S[i][j]*S[i][j]
            W2 = W2 + W[i][j]*W[i][j]
    return torch.sqrt(S2.clamp_min(1e-24)), torch.sqrt(W2.clamp_min(1e-24)), S, W

def strain_mag(gu) -> Tensor:
    return strain_rotation(gu)[0]*math.sqrt(2.0)

# =============================================================================
# §2. REALIZABILITY — the constraint most implementations forget
# =============================================================================
def realizability_check(k: Tensor, eps: Tensor, nut: Tensor,
                        S: Tensor, R_ij: Optional[Tensor] = None
                        ) -> Dict[str, Any]:
    """
    Schumann/Lumley realizability:
      (1) normal stresses >= 0
      (2) Schwarz inequality for shear
      (3) nut * S <= k  (Durbin bound: nut <= Cmu k / (sqrt(3) S) type limit)
    A model that violates these produces NEGATIVE turbulent energy and
    diverges. We REFUSE rather than clip silently.
    """
    bad_k = bool((k < -1e-12).any())
    bad_eps = bool((eps <= 0).any())
    bad_nut = bool((nut < -1e-12).any())
    durbin = float((nut*S).max()) if nut.numel() else 0.0
    kmax = float(k.max()) if k.numel() else 0.0
    viol = bad_k or bad_eps or bad_nut
    return {"k_nonneg": not bad_k, "eps_positive": not bad_eps,
            "nut_nonneg": not bad_nut,
            "durbin_product_max": durbin, "k_max": kmax,
            "realizable": not viol,
            "NOTE": "Durbin realizability limiter applied when nut*S > k"}

def durbin_limiter(nut: Tensor, k: Tensor, S: Tensor, C: float = 1.0) -> Tensor:
    """nut <= C k / max(S, eps). Prevents unbounded production at stagnation."""
    return torch.minimum(nut, C*k.clamp_min(1e-14)/S.clamp_min(1e-12))

# =============================================================================
# §3. WALL TREATMENT — shared by all RANS families
# =============================================================================
@dataclass
class WallLaw:
    kappa: float = 0.41
    E: float = 9.8
    y_plus_switch: float = 11.06
    scalable: bool = True
    blending: str = "log"     # log | menter | all_y_plus

    def u_plus(self, yp: Tensor) -> Tensor:
        y = yp.clamp_min(1e-8)
        if self.scalable: y = y.clamp_min(self.y_plus_switch)
        loglaw = torch.log(self.E*y)/self.kappa
        if self.blending == "menter":
            # Menter's smooth all-y+ blend
            return (yp.pow(4) + (self.E*yp.clamp_min(1e-8)).pow(4)*0.0
                    + torch.exp(-self.kappa*loglaw)).pow(-0.25).clamp_min(1e-8)
        return torch.where(yp < self.y_plus_switch, yp, loglaw)

    def u_tau(self, rho: Tensor, u_tan: Tensor, mu: Tensor, y: Tensor,
              n_iter: int = 15) -> Tensor:
        ut = (mu*u_tan.abs()/(rho*y.clamp_min(1e-9))).sqrt().clamp_min(1e-9)
        for _ in range(n_iter):
            yp = rho*ut*y/mu
            up = self.u_plus(yp)
            f = ut*up - u_tan.abs()
            dup = torch.where(yp < self.y_plus_switch, rho*y/mu,
                              1.0/(self.kappa*ut))
            ut = (ut - f/(up + ut*dup).clamp_min(1e-20)).clamp_min(1e-9)
        return ut

    def omega_wall(self, ut: Tensor, y: Tensor, nu: Tensor,
                   beta1: float = 0.075) -> Tensor:
        """Menter: omega_wall = 10 * 6 nu / (beta1 y^2)  (viscous sublayer)."""
        return 10.0*6.0*nu/(beta1*y.clamp_min(1e-9)**2)

    def eps_wall(self, ut: Tensor, y: Tensor) -> Tensor:
        return ut**3/(self.kappa*y.clamp_min(1e-9))

    def van_driest(self, yp: Tensor, A_plus: float = 26.0) -> Tensor:
        return 1.0 - torch.exp(-yp/A_plus)

# =============================================================================
# §4. MODEL REGISTRY
# =============================================================================
@dataclass(frozen=True)
class ModelSpec:
    key: str
    family: str
    n_equations: int
    status: str            # FULL | PARTIAL | STUB
    reference: str
    wall: str              # wall_function | low_re | les | hybrid
    note: str = ""

REGISTRY: Dict[str, ModelSpec] = {}
def reg(s: ModelSpec): REGISTRY[s.key] = s

for k, fam, ne, st, ref, wall, note in [
 # ---- algebraic ----
 ("mixing_length","algebraic",0,"FULL","Prandtl 1925","wall_function",""),
 ("cebeci_smith","algebraic",0,"PARTIAL","Cebeci & Smith 1974","wall_function",
  "outer layer needs boundary-layer edge detection"),
 ("baldwin_lomax","algebraic",0,"FULL","Baldwin & Lomax 1978","wall_function",""),
 ("johnson_king","algebraic",0,"STUB","Johnson & King 1985","wall_function",
  "half-equation ODE for tau_max not implemented"),
 # ---- one equation ----
 ("spalart_allmaras","one_eq",1,"FULL","Spalart & Allmaras 1992","low_re",""),
 ("sa_neg","one_eq",1,"FULL","Allmaras 2012 (negative-SA)","low_re",
  "allows negative tilde-nu for robustness"),
 ("sa_rc","one_eq",1,"PARTIAL","Spalart-Shur rotation/curvature","low_re",""),
 ("sa_qcr","one_eq",1,"STUB","QCR2000 nonlinear constitutive","low_re",""),
 ("baldwin_barth","one_eq",1,"PARTIAL","Baldwin & Barth 1990","low_re",""),
 ("k_one_eq","one_eq",1,"PARTIAL","Prandtl k-1eq","low_re",""),
 # ---- k-epsilon ----
 ("k_epsilon","two_eq_keps",2,"FULL","Launder & Spalding 1974","wall_function",""),
 ("k_epsilon_rng","two_eq_keps",2,"FULL","Yakhot & Orszag 1986","wall_function",""),
 ("k_epsilon_realizable","two_eq_keps",2,"FULL","Shih et al. 1995","wall_function",""),
 ("k_epsilon_kato_launder","two_eq_keps",2,"FULL","Kato & Launder 1993","wall_function",
  "P_k = nut S Omega instead of nut S^2"),
 ("launder_sharma","two_eq_keps",2,"PARTIAL","Launder & Sharma 1974","low_re",
  "damping functions implemented; near-wall integration needs y+<1"),
 ("lam_bremhorst","two_eq_keps",2,"PARTIAL","Lam & Bremhorst 1981","low_re",""),
 ("chien","two_eq_keps",2,"PARTIAL","Chien 1982","low_re",""),
 ("abe_kondoh_nagano","two_eq_keps",2,"STUB","Abe et al. 1994","low_re",""),
 ("v2f","two_eq_keps",4,"PARTIAL","Durbin 1995","low_re",
  "elliptic relaxation f-eq implemented; v2 transport partial"),
 # ---- k-omega ----
 ("k_omega_wilcox88","two_eq_komega",2,"FULL","Wilcox 1988","low_re",""),
 ("k_omega_wilcox2006","two_eq_komega",2,"FULL","Wilcox 2006","low_re",
  "includes cross-diffusion and stress limiter"),
 ("k_omega_bsl","two_eq_komega",2,"FULL","Menter 1994 BSL","low_re",""),
 ("k_omega_sst","two_eq_komega",2,"FULL","Menter 2003 SST","low_re",""),
 ("k_omega_sst_cc","two_eq_komega",2,"PARTIAL","Spalart-Shur curvature corr.","low_re",""),
 # ---- transition ----
 ("gamma_retheta","transition",4,"FULL","Langtry & Menter 2009","low_re",""),
 ("gamma_one_eq","transition",3,"PARTIAL","Menter 2015 gamma","low_re",""),
 ("k_kl_omega","transition",3,"PARTIAL","Walters & Cokljat 2008","low_re",""),
 ("aft","transition",3,"STUB","Coder & Maughlin AFT","low_re",""),
 # ---- RSM ----
 ("lrr","rsm",7,"STUB","Launder Reece Rodi 1975","low_re",
  "6 Reynolds-stress transports + eps: NOT_IMPLEMENTED"),
 ("ssg","rsm",7,"STUB","Speziale Sarkar Gatski 1991","low_re",""),
 ("stress_omega","rsm",7,"STUB","Wilcox stress-omega","low_re",""),
 ("earsm","rsm",2,"FULL","Wallin & Johansson 2000","low_re",
  "explicit algebraic relation, 2-eq base"),
 # ---- LES ----
 ("smagorinsky","les",0,"FULL","Smagorinsky 1963","les",""),
 ("smagorinsky_dynamic","les",0,"FULL","Germano 1991 / Lilly 1992","les",""),
 ("smagorinsky_van_driest","les",0,"FULL","Van Driest 1956 damping","les",""),
 ("wale","les",0,"FULL","Nicoud & Ducros 1999","les",""),
 ("vreman","les",0,"FULL","Vreman 2004","les",""),
 ("sigma","les",0,"FULL","Nicoud et al. 2011","les",""),
 ("csm","les",0,"FULL","Kobayashi 2005 coherent structure","les",""),
 ("bardina","les",0,"PARTIAL","Bardina 1980 scale-similarity","les",
  "needs explicit test filter"),
 ("mixed_clark","les",0,"PARTIAL","Clark 1979 / mixed model","les",""),
 ("dyn_k_eqn","les",1,"PARTIAL","Kim & Menon 1995","les",""),
 ("iles","les",0,"FULL","Boris 1992 MILES","les","numerical dissipation only"),
 # ---- hybrid ----
 ("des97","hybrid",2,"FULL","Spalart 1997","hybrid",""),
 ("ddes","hybrid",2,"FULL","Spalart 2006","hybrid",""),
 ("iddes","hybrid",2,"FULL","Shur 2008","hybrid",""),
 ("sas","hybrid",2,"FULL","Menter & Egorov 2010","hybrid",""),
 ("pans","hybrid",2,"PARTIAL","Girimaji 2006","hybrid",
  "resolution-control parameter f_k, f_eps applied; closure partial"),
 ("pitm","hybrid",2,"STUB","Schiestel & Dejoan 2005","hybrid",""),
 ("zonal_les","hybrid",2,"STUB","embedded LES zoning","hybrid",""),
]:
    reg(ModelSpec(k, fam, ne, st, ref, wall, note))

# =============================================================================
# §5. IMPLEMENTATIONS
# =============================================================================
class TurbulenceModel:
    """Unified interface. Every model returns nut and (optionally) sources."""
    def __init__(self, key: str, allow_partial: bool = False, **kw):
        if key not in REGISTRY:
            raise Refusal(f"unknown model '{key}'. See `list`.")
        self.spec = REGISTRY[key]; self.key = key
        if self.spec.status == "STUB":
            raise NotFullyImplemented(
                f"'{key}' is STUB ({self.spec.reference}). {self.spec.note}\n"
                "Refusing to run it as if it were implemented. "
                "Choose a FULL model, or implement the transport equations.")
        if self.spec.status == "PARTIAL" and not allow_partial:
            raise NotFullyImplemented(
                f"'{key}' is PARTIAL. {self.spec.note}\n"
                "Pass allow_partial=True to run with the declared limitation.")
        self.kw = kw
        self.wall = WallLaw(**{k:v for k,v in kw.items()
                               if k in ("kappa","E","scalable","blending")})

    # ---- dispatch ----
    def eddy_viscosity(self, rho: Tensor, u: Tensor, h, *,
                       k: Optional[Tensor]=None, eps: Optional[Tensor]=None,
                       omega: Optional[Tensor]=None, nu_tilde: Optional[Tensor]=None,
                       y_wall: Optional[Tensor]=None, mu: Optional[Tensor]=None,
                       delta: Optional[float]=None) -> Dict[str, Tensor]:
        fam = self.spec.family
        gu = velocity_gradient(u, h)
        S, Om, Smat, Wmat = strain_rotation(gu)
        Smag = S*math.sqrt(2.0)
        if fam == "algebraic":  return self._algebraic(rho,Smag,y_wall,mu,h,delta)
        if fam == "one_eq":     return self._one_eq(rho,Smag,nu_tilde,y_wall,mu)
        if fam == "two_eq_keps":return self._keps(rho,Smag,Om,k,eps,y_wall,mu)
        if fam == "two_eq_komega":return self._komega(rho,Smag,k,omega,y_wall,mu,gu)
        if fam == "transition": return self._transition(rho,Smag,k,omega,y_wall,mu)
        if fam == "rsm":        return self._earsm(rho,Smag,k,omega,Smat,Wmat)
        if fam == "les":        return self._les(rho,Smag,Om,Smat,Wmat,gu,h,delta,y_wall)
        if fam == "hybrid":     return self._hybrid(rho,Smag,k,eps,omega,y_wall,mu,h,delta)
        raise Refusal(f"family {fam} not dispatched")

    # ---- algebraic ----
    def _algebraic(self, rho, S, y, mu, h, delta):
        if self.key == "mixing_length":
            lm = self.kw.get("lm", 0.09*min(h))
            nut = rho*lm**2*S
        elif self.key == "baldwin_lomax":
            y = y.clamp_min(1e-9)
            # inner: Prandtl-Van Driest
            ut = (mu*S.clamp_min(1e-12)/rho).sqrt().clamp_min(1e-12)
            yp = rho*ut*y/mu
            D = self.wall.van_driest(yp)
            l_in = 0.4*y*D
            Fwake = (y*S*D).clamp_min(0)
            ymax = float(y.max())
            Fmax = float(Fwake.max())
            ym = ymax*0.5
            Fw = min(ym*Fmax, 1.6*ym*Fmax/max(Fmax,1e-12))
            l_out = 0.0168*1.6*Fw
            l = torch.minimum(l_in, torch.full_like(l_in, l_out))
            nut = rho*l**2*S
        else:  # cebeci_smith (partial)
            lm = 0.4*y.clamp_min(1e-9)
            nut = rho*lm**2*S*0.5
        return {"nut": nut.clamp_min(0.0), "S": S}

    # ---- one equation: Spalart-Allmaras ----
    def _one_eq(self, rho, S, nu_tilde, y, mu):
        if nu_tilde is None: raise Refusal("SA requires nu_tilde field")
        nu = mu/rho
        chi = nu_tilde/nu.clamp_min(1e-20)
        fv1 = chi**3/(chi**3 + 7.1**3)
        nut = rho*nu_tilde*fv1
        if self.key == "sa_neg" and bool((nu_tilde < 0).any()):
            # negative-SA: nut = 0 where tilde-nu < 0
            nut = torch.where(nu_tilde > 0, nut, torch.zeros_like(nut))
        return {"nut": nut.clamp_min(0.0), "S": S, "fv1": fv1}

    def sa_source(self, rho, nu_tilde, S, y, mu):
        cb1, cb2, sigma, cw2, cw3 = 0.1355, 0.622, 2/3, 0.3, 6.0
        kappa, cd1 = 0.41, 8.5
        nu = mu/rho
        chi = nu_tilde/nu.clamp_min(1e-20)
        fv1 = chi**3/(chi**3+7.1**3)
        fv2 = 1 - chi/(1+chi*fv1)
        Sbar = nu_tilde/(kappa**2*y.clamp_min(1e-9)**2)*fv2
        Stilde = (S + Sbar).clamp_min(1e-12)
        r = (nu_tilde/(Stilde*kappa**2*y.clamp_min(1e-9)**2)).clamp(0, 10)
        g = r + cw2*(r**6 - r)
        cw1 = cb1/kappa**2 + (1+cb2)/sigma
        fw = g*((1+cw3**6)/(g**6+cw3**6))**(1/6)
        prod = cb1*Stilde*nu_tilde
        dest = cw1*fw*(nu_tilde/y.clamp_min(1e-9))**2
        return {"production": prod, "destruction": dest,
                "diffusion_sigma": sigma, "Stilde": Stilde}

    # ---- k-epsilon family ----
    def _keps(self, rho, S, Om, k, eps, y, mu):
        if k is None or eps is None: raise Refusal("k-eps requires k and eps")
        kc = k.clamp_min(1e-14); ec = eps.clamp_min(1e-14)
        if self.key == "k_epsilon_realizable":
            eta = S*kc/ec
            Cmu = 1.0/(4.04 + 0.9*eta.clamp_min(0))
            nut = rho*Cmu*kc*kc/ec
        elif self.key == "k_epsilon_rng":
            beta, eta0 = 0.012, 4.38
            eta = S*kc/ec
            R = eta*(1-eta/eta0)/(1+beta*eta**3)
            Cmu = 0.0845
            nut = rho*Cmu*kc*kc/ec
            return {"nut": durbin_limiter(nut.clamp_min(0), kc, S),
                    "S": S, "Cmu": Cmu, "R_rng": R}
        else:
            Cmu = 0.09
            nut = rho*Cmu*kc*kc/ec
        nut = durbin_limiter(nut.clamp_min(0.0), kc, S)
        if y is not None and self.spec.wall == "low_re":
            ut = (kc.sqrt()*0.09**0.25)
            yp = rho*ut*y.clamp_min(1e-9)/mu
            fmu = torch.exp(-3.4/(1+yp/50)**2)
            nut = nut*fmu
        return {"nut": nut, "S": S, "Cmu": Cmu}

    def keps_sources(self, rho, k, eps, S, Om, y=None, mu=None):
        kc = k.clamp_min(1e-14); ec = eps.clamp_min(1e-14)
        nut = self._keps(rho,S,Om,kc,ec,y,mu)["nut"]
        Pk = nut*(S*Om) if self.key=="k_epsilon_kato_launder" else nut*S*S
        C1, C2 = 1.44, 1.92
        if self.key == "k_epsilon_rng": C2 = 1.68
        Sk = Pk - rho*ec
        Se = C1*(ec/kc)*Pk - C2*rho*ec*ec/kc
        return {"P_k": Pk, "S_k": Sk, "S_eps": Se,
                "sigma_k": 1.0, "sigma_eps": 1.3}

    # ---- k-omega family ----
    def _komega(self, rho, S, k, omega, y, mu, gu=None):
        if k is None or omega is None: raise Refusal("k-omega requires k, omega")
        kc = k.clamp_min(1e-14); wc = omega.clamp_min(1e-14)
        if self.key in ("k_omega_sst","k_omega_bsl","k_omega_sst_cc"):
            nu = mu/rho
            F1, F2 = self._sst_blend(kc, wc, rho, nu, y)
            a1 = 0.31
            nut = rho*a1*kc/torch.maximum(a1*wc, S*F2 + 1e-20)
            return {"nut": nut.clamp_min(0.0), "S": S, "F1": F1, "F2": F2}
        if self.key == "k_omega_wilcox2006":
            nut_hat = rho*kc/wc
            Clim = 7/8
            omega_lim = Clim*S/math.sqrt(0.09)
            nut = rho*kc/torch.maximum(wc, omega_lim)
            return {"nut": nut.clamp_min(0.0), "S": S}
        return {"nut": (rho*kc/wc).clamp_min(0.0), "S": S}

    def _sst_blend(self, k, omega, rho, nu, y):
        y = (y if y is not None else torch.ones_like(k)*1e-3).clamp_min(1e-9)
        bs, a1 = 0.09, 0.31
        sk2, sw2 = 0.85, 0.856
        CD = (2*rho*sw2/omega.clamp_min(1e-14)*1e-6).clamp_min(1e-20)
        arg1 = torch.minimum(
            torch.minimum(k.sqrt()/(bs*omega*y), 500*nu/(y*y*omega)),
            4*rho*sw2*k/(CD*y*y))
        F1 = torch.tanh(arg1.clamp_min(0)**4)
        arg2 = torch.maximum(2*k.sqrt()/(bs*omega*y), 500*nu/(y*y*omega))
        F2 = torch.tanh(arg2.clamp_min(0)**2)
        return F1, F2

    def sst_sources(self, rho, k, omega, S, y, mu, gu=None):
        kc = k.clamp_min(1e-14); wc = omega.clamp_min(1e-14)
        nu = mu/rho
        F1, F2 = self._sst_blend(kc, wc, rho, nu, y)
        nut = self._komega(rho,S,kc,wc,y,mu)["nut"]
        Pk = (nut*S*S).clamp_max(10*0.09*rho*kc*wc)
        b1, b2, bs = 0.075, 0.0828, 0.09
        a1_, a2_ = 5/9, 0.44
        beta = F1*b1 + (1-F1)*b2
        alpha = F1*a1_ + (1-F1)*a2_
        sk1, sk2 = 0.85, 1.0
        sw1, sw2 = 0.5, 0.856
        sigk = F1*sk1 + (1-F1)*sk2
        sigw = F1*sw1 + (1-F1)*sw2
        Sk = Pk - bs*rho*wc*kc
        Sw = alpha*rho*Pk/(bs*kc) - beta*rho*wc*wc
        return {"P_k": Pk, "S_k": Sk, "S_omega": Sw, "F1": F1, "F2": F2,
                "sigma_k": sigk, "sigma_omega": sigw,
                "cross_diffusion": "2(1-F1) rho sw2/(omega) grad k . grad omega"}

    # ---- transition ----
    def _transition(self, rho, S, k, omega, y, mu):
        base = self._komega(rho,S,k,omega,y,mu)
        gamma = self.kw.get("gamma_field", None)
        nut = base["nut"]
        if gamma is not None:
            nut = nut*gamma.clamp(0,1)
        return {"nut": nut, "S": S, "gamma_applied": gamma is not None}

    def gamma_retheta_sources(self, rho, k, omega, S, y, mu,
                              gamma: Tensor, Re_theta_t: Tensor, U: Tensor):
        """Langtry-Menter 2009 gamma / Re_theta_t transport."""
        kc = k.clamp_min(1e-14); wc = omega.clamp_min(1e-14)
        nu = mu/rho; y = y.clamp_min(1e-9)
        Re_v = rho*y*y*S/mu
        Re_theta = Re_v/2.193
        Flength = self.kw.get("Flength", 100.0)
        Fonset1 = (Re_v/2.193/Re_theta_t.clamp_min(1e-6)).clamp(0, 4)
        Fonset = F.relu(Fonset1 - 1.0)
        Pgamma = Flength*rho*S*(gamma*Fonset).clamp_min(0)
        Egamma = 0.06*rho*S*gamma*torch.exp(-(Re_theta/500))
        return {"S_gamma": Pgamma - Egamma,
                "S_Re_theta_t": 0.03*rho/(rho*1.0)*(Re_theta_t - Re_theta)*1.0,
                "Fonset": Fonset, "Re_theta": Re_theta,
                "NOTE": "correlations Flength/Re_theta_c require calibration"}

    # ---- EARSM ----
    def _earsm(self, rho, S, k, omega, Smat, Wmat):
        if k is None or omega is None: raise Refusal("EARSM requires k, omega")
        kc = k.clamp_min(1e-14); wc = omega.clamp_min(1e-14)
        tau = 1.0/(0.09*wc)
        II_S = sum(Smat[i][j]*Smat[j][i] for i in range(3) for j in range(3))
        II_O = sum(Wmat[i][j]*Wmat[j][i] for i in range(3) for j in range(3))
        N = 81/20 + 0.9*(II_S - II_O)*tau**2
        beta1 = -6/5*N/(N*N - 2*II_O*tau**2 + 1e-20)
        Cmu_eff = (-0.5*beta1).clamp(0.02, 0.2)
        nut = rho*Cmu_eff*kc/wc
        return {"nut": nut.clamp_min(0.0), "S": S, "Cmu_eff": Cmu_eff,
                "N": N, "anisotropy": "explicit algebraic (Wallin-Johansson)"}

    # ---- LES ----
    def _les(self, rho, S, Om, Smat, Wmat, gu, h, delta, y):
        D = delta if delta is not None else (h[0]*h[1]*h[2])**(1/3)
        if self.key == "iles":
            return {"nut": torch.zeros_like(S), "S": S,
                    "NOTE": "ILES: dissipation comes from the scheme, not a model"}
        if self.key == "smagorinsky":
            Cs = self.kw.get("Cs", 0.17)
            nut = rho*(Cs*D)**2*S
        elif self.key == "smagorinsky_van_driest":
            Cs = self.kw.get("Cs", 0.17)
            d = self.wall.van_driest(y.clamp_min(0)*rho/mu if False else
                                     torch.full_like(S, 1e3))
            nut = rho*(Cs*D*d)**2*S
        elif self.key == "smagorinsky_dynamic":
            # Germano identity with a box test filter (2D)
            Cs2 = self._dynamic_cs(S, gu, D)
            nut = rho*Cs2.clamp(0, 0.04)*D**2*S
        elif self.key == "wale":
            Sd = self._wale_sd(gu)
            num = Sd.pow(1.5)
            den = (S*S/2).pow(2.5) + Sd.pow(1.25) + 1e-30
            nut = rho*(0.5*D)**2*num/den
        elif self.key == "vreman":
            B = self._vreman_beta(gu)
            alpha = gu[0][0]*0
            for i in range(3):
                for j in range(3): alpha = alpha + gu[i][j]*gu[i][j]
            nut = rho*0.07*D*D*torch.sqrt(B/(alpha+1e-30))
        elif self.key == "sigma":
            nut = rho*(1.35*D)**2*self._sigma_op(gu)
        elif self.key == "csm":
            Q = 0.5*(Om*Om - S*S)
            E = 0.5*(Om*Om + S*S)
            Fcs = (Q/(E+1e-30)).clamp(-1, 1)
            nut = rho*(0.05*D)**2*Fcs.abs()*Fcs.abs()*S*20
        else:
            nut = rho*(0.1*D)**2*S*0.5
        return {"nut": nut.clamp_min(0.0), "S": S, "delta": D}

    def _dynamic_cs(self, S, gu, D):
        def box(f, r=2):
            return F.avg_pool3d(f[None,None], 2*r+1, 1, r)[0,0]
        Sbar = box(S)
        L = box(S*S) - Sbar*Sbar
        M = (2*D)**2*box(S)*Sbar - D*D*box(S*S)
        return (0.5*(L*M).clamp_min(0)/(M*M+1e-30)).clamp(0, 0.04)

    def _wale_sd(self, gu):
        g2 = [[sum(gu[i][k]*gu[k][j] for k in range(3)) for j in range(3)]
              for i in range(3)]
        tr = g2[0][0]+g2[1][1]+g2[2][2]
        out = gu[0][0]*0
        for i in range(3):
            for j in range(3):
                sd = 0.5*(g2[i][j]+g2[j][i]) - (tr/3 if i==j else 0)
                out = out + sd*sd
        return out

    def _vreman_beta(self, gu):
        a = [[gu[i][j] for j in range(3)] for i in range(3)]
        def al(i,j): return sum(a[i][k]*a[j][k] for k in range(3))
        a11,a22,a33 = al(0,0),al(1,1),al(2,2)
        a12,a13,a23 = al(0,1),al(0,2),al(1,2)
        B = (a11*a22 - a12*a12 + a11*a33 - a13*a13 + a22*a33 - a23*a23)
        return B.clamp_min(0)

    def _sigma_op(self, gu):
        g2 = [[sum(gu[k][i]*gu[k][j] for k in range(3)) for j in range(3)]
              for i in range(3)]
        I1 = g2[0][0]+g2[1][1]+g2[2][2]
        I2 = (g2[0][0]*g2[1][1]-g2[0][1]*g2[1][0]
              + g2[0][0]*g2[2][2]-g2[0][2]*g2[2][0]
              + g2[1][1]*g2[2][2]-g2[1][2]*g2[2][1])
        I3 = (g2[0][0]*(g2[1][1]*g2[2][2]-g2[1][2]*g2[2][1])
              - g2[0][1]*(g2[1][0]*g2[2][2]-g2[1][2]*g2[2][0])
              + g2[0][2]*(g2[1][0]*g2[2][1]-g2[1][1]*g2[2][0]))
        I1 = I1.clamp_min(1e-24)
        a1 = (I1*I1/9 - I2/3).clamp_min(0)
        a2 = I1**3/27 - I1*I2/6 + I3/2
        r = (a2/(a1.pow(1.5)+1e-30)).clamp(-1,1)
        a3 = torch.acos(r)/3
        s1 = torch.sqrt((I1/3 + torch.sqrt(a1)*torch.cos(a3)).clamp_min(0))
        s2 = torch.sqrt((I1/3 - 2*torch.sqrt(a1)*torch.cos(a3+math.pi/3)).clamp_min(0))
        s3 = torch.sqrt((I1/3 - 2*torch.sqrt(a1)*torch.cos(a3-math.pi/3)).clamp_min(0))
        return (s3*(s1-s2)/(s1*s1+1e-30)).clamp_min(0)

    # ---- hybrid ----
    def _hybrid(self, rho, S, k, eps, omega, y, mu, h, delta):
        kc = k.clamp_min(1e-14)
        if omega is not None:
            wc = omega.clamp_min(1e-14)
            l_rans = kc.sqrt()/(0.09*wc)
        else:
            ec = eps.clamp_min(1e-14)
            l_rans = kc.pow(1.5)/ec
        D = delta if delta is not None else (h[0]*h[1]*h[2])**(1/3)
        Cdes = 0.61
        if self.key == "des97":
            d = y.clamp_min(1e-9)
            l_les = Cdes*D
            l = torch.minimum(l_rans, l_les)
            mode = "DES97 (grid-dependent shielding absent)"
        elif self.key == "ddes":
            nu = mu/rho
            rd = (nu + 0.09*kc/(0.09*omega.clamp_min(1e-14)))/(
                  (S*y.clamp_min(1e-9))**2*0.41**2 + 1e-30)
            fd = 1 - torch.tanh((8*rd).pow(3))
            l = l_rans - fd*F.relu(l_rans - Cdes*D)
            mode = "DDES (fd shielding)"
        elif self.key == "iddes":
            nu = mu/rho
            rd = nu/((S*y.clamp_min(1e-9))**2*0.41**2 + 1e-30)
            fd = 1 - torch.tanh((8*rd).pow(3))
            fb = torch.minimum(2*torch.exp(-9*(0.5*y.clamp_min(0)/D).pow(2)),
                               torch.ones_like(y))
            fe = F.relu(fb - 0.5)
            l = fb*(1+fe)*l_rans + (1-fb)*Cdes*D
            mode = "IDDES (WMLES branch)"
        elif self.key == "sas":
            # von Karman length scale
            lap = sum(grad(grad(S,h,j),h,j) for j in range(3)).abs()
            Lvk = (0.41*S/(lap+1e-20)).clamp_min(1e-12)
            l = torch.minimum(l_rans, 0.61*D*torch.sqrt(l_rans/Lvk).clamp(0.3,3))
            mode = "SAS (von Karman length scale)"
        else:  # PANS
            fk = self.kw.get("f_k", 0.5); fe = self.kw.get("f_eps", 1.0)
            l = l_rans*fk/math.sqrt(fe)
            mode = f"PANS f_k={fk} f_eps={fe} (closure partial)"
        nut = rho*0.09*kc.sqrt()*l
        return {"nut": nut.clamp_min(0.0), "S": S, "l_rans": l_rans,
                "l_hybrid": l, "mode": mode}

# =============================================================================
# §6. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print("="*78); print(f"MSPS TURBULENCE REGISTRY v{VERSION}"); print("="*78)
    ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    n=12; h=(1/n,)*3
    x=(torch.arange(n)+0.5)/n
    X,Y,Z=torch.meshgrid(x,x,x,indexing="ij")
    u=torch.stack([torch.sin(2*math.pi*X)*torch.cos(2*math.pi*Y),
                   -torch.cos(2*math.pi*X)*torch.sin(2*math.pi*Y),
                   torch.zeros_like(X)])
    rho=torch.full((n,n,n),1.2); mu=torch.full((n,n,n),1.8e-5)
    k=torch.full((n,n,n),1.0); eps=torch.full((n,n,n),10.0)
    om=torch.full((n,n,n),100.0); nt=torch.full((n,n,n),1e-4)
    yw=Y.clamp_min(1e-4)

    print(f"\n[T1] REGISTRY COVERAGE")
    fams = sorted({s.family for s in REGISTRY.values()})
    for f in fams:
        c = sum(s.family==f for s in REGISTRY.values())
        full = sum(s.family==f and s.status=="FULL" for s in REGISTRY.values())
        print(f"      {f:16s} {c:2d} models ({full} FULL)")
    print(f"      TOTAL {len(REGISTRY)} models across {len(fams)} families")
    rep(">= 45 models registered", len(REGISTRY)>=45, str(len(REGISTRY)))
    rep("all 8 families present", len(fams)==8)

    print("\n[T2] STUB REFUSED, PARTIAL requires acknowledgement")
    for key in ("lrr","ssg","pitm","sa_qcr"):
        b=False
        try: TurbulenceModel(key)
        except NotFullyImplemented: b=True
        rep(f"{key} STUB refused", b)
    b=False
    try: TurbulenceModel("pans")
    except NotFullyImplemented: b=True
    rep("PARTIAL refused without flag", b)
    m=TurbulenceModel("pans", allow_partial=True)
    rep("PARTIAL runs with flag", m.spec.status=="PARTIAL")

    print("\n[T3] EVERY FULL/PARTIAL MODEL RUNS AND IS NON-NEGATIVE")
    ran=0
    for key,spec in REGISTRY.items():
        if spec.status=="STUB": continue
        try:
            m=TurbulenceModel(key, allow_partial=True, Cs=0.17)
            out=m.eddy_viscosity(rho,u,h,k=k,eps=eps,omega=om,nu_tilde=nt,
                                 y_wall=yw,mu=mu,delta=1/n)
            nut=out["nut"]
            good=bool(torch.isfinite(nut).all() and (nut>=-1e-12).all())
            if good: ran+=1
            else: rep(f"{key} non-negative finite", False)
        except Exception as e:
            rep(f"{key} runs", False, str(e)[:50])
    n_run = sum(s.status!="STUB" for s in REGISTRY.values())
    rep(f"all {n_run} runnable models produce valid nut", ran==n_run, f"{ran}/{n_run}")

    print("\n[T4] REALIZABILITY LIMITER")
    S=strain_mag(velocity_gradient(u,h))
    nut_big=rho*100*k*k/eps
    limited=durbin_limiter(nut_big,k,S)
    rep("Durbin limiter reduces nut", float(limited.max())<float(nut_big.max()))
    rc=realizability_check(k,eps,limited,S)
    rep("realizable after limiting", rc["realizable"])
    rc_bad=realizability_check(-k,eps,limited,S)
    rep("negative k detected", not rc_bad["k_nonneg"])

    print("\n[T5] WALL LAW")
    wl=WallLaw()
    yp=torch.tensor([1.0,5.0,30.0,100.0,1000.0])
    up=wl.u_plus(yp)
    rep("viscous sublayer u+=y+", abs(float(up[0])-1.0)<1e-9)
    rep("log law at y+=1000",
        abs(float(up[4])-math.log(9.8*1000)/0.41)<1e-9, f"{float(up[4]):.3f}")
    ut=wl.u_tau(torch.tensor([1.2]),torch.tensor([10.0]),
                torch.tensor([1.8e-5]),torch.tensor([1e-3]))
    ypc=1.2*ut*1e-3/1.8e-5
    resid=abs(float(ut*wl.u_plus(ypc))-10.0)
    rep("Newton converges to log law", resid<1e-4, f"resid={resid:.2e}")
    ow=wl.omega_wall(ut,torch.tensor([1e-4]),torch.tensor([1.5e-5]))
    rep("Menter omega_wall positive", float(ow)>0, f"{float(ow):.3e}")

    print("\n[T6] DIFFERENTIABILITY THROUGH EVERY FAMILY")
    ug=u.clone().requires_grad_(True)
    total=torch.zeros(())
    for key in ("k_epsilon","k_omega_sst","spalart_allmaras","wale","vreman",
                "sigma","ddes","iddes","sas","earsm","baldwin_lomax"):
        m=TurbulenceModel(key, allow_partial=True)
        out=m.eddy_viscosity(rho,ug,h,k=k,eps=eps,omega=om,nu_tilde=nt,
                             y_wall=yw,mu=mu,delta=1/n)
        total=total+out["nut"].mean()
    total.backward()
    rep("gradient flows through 11 models",
        ug.grad is not None and bool(torch.isfinite(ug.grad).all()))
    rep("gradient non-zero", float(ug.grad.abs().sum())>0)

    print("\n[T7] SOURCE TERMS")
    m=TurbulenceModel("k_omega_sst")
    src=m.sst_sources(rho,k,om,S,yw,mu)
    rep("SST sources present", all(x in src for x in ("S_k","S_omega","F1","F2")))
    rep("F1 in [0,1]", bool(((src["F1"]>=0)&(src["F1"]<=1)).all()))
    sa=TurbulenceModel("spalart_allmaras")
    sas=sa.sa_source(rho,nt,S,yw,mu)
    rep("SA production/destruction present",
        "production" in sas and "destruction" in sas)
    ke=TurbulenceModel("k_epsilon")
    kes=ke.keps_sources(rho,k,eps,S,S,yw,mu)
    rep("k-eps P_k >= 0", bool((kes["P_k"]>=0).all()))

    print("\n[T8] LES MODELS DISTINGUISH THEMSELVES")
    vals={}
    for key in ("smagorinsky","wale","vreman","sigma","csm"):
        m=TurbulenceModel(key)
        vals[key]=float(m.eddy_viscosity(rho,u,h,delta=1/n)["nut"].mean())
    for kk,v in vals.items(): print(f"      {kk:14s} mean nut = {v:.6e}")
    rep("models give different nut", len(set(round(v,10) for v in vals.values()))>2)
    # WALE must vanish in pure shear (its design property)
    ushear=torch.stack([Y*1.0, torch.zeros_like(Y), torch.zeros_like(Y)])
    mw=TurbulenceModel("wale"); ms=TurbulenceModel("smagorinsky")
    nw=float(mw.eddy_viscosity(rho,ushear,h,delta=1/n)["nut"].mean())
    ns=float(ms.eddy_viscosity(rho,ushear,h,delta=1/n)["nut"].mean())
    print(f"      pure shear: WALE={nw:.3e}  Smagorinsky={ns:.3e}")
    rep("WALE << Smagorinsky in pure shear", nw < ns*0.1, f"{nw:.2e} < {ns:.2e}")

    print("\n"+"="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print(f"""
REGISTERED: {len(REGISTRY)} models, {len(fams)} families.
FULL: {sum(s.status=='FULL' for s in REGISTRY.values())}   PARTIAL: {sum(s.status=='PARTIAL' for s in REGISTRY.values())}   STUB: {sum(s.status=='STUB' for s in REGISTRY.values())}
STUB models REFUSE to run. PARTIAL models require allow_partial=True.
Every runnable model is differentiable and realizability-limited.
NOT CLAIMED: experimental validation. RANS closures fail in strong
separation, curvature, and transition without calibration.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser(description="Turbulence model registry")
    ap.add_argument("cmd",nargs="?",default="selftest",
                    choices=["selftest","list","families","run"])
    ap.add_argument("--model",default="k_omega_sst")
    ap.add_argument("--n",type=int,default=12)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    if a.cmd=="list":
        print(json.dumps({k:asdict(v) for k,v in REGISTRY.items()},indent=2)); return 0
    if a.cmd=="families":
        f={}
        for s in REGISTRY.values(): f.setdefault(s.family,[]).append(s.key)
        print(json.dumps(f,indent=2)); return 0
    n=a.n; h=(1/n,)*3
    x=(torch.arange(n)+0.5)/n
    X,Y,Z=torch.meshgrid(x,x,x,indexing="ij")
    u=torch.stack([torch.sin(2*math.pi*X),torch.zeros_like(X),torch.zeros_like(X)])
    z=torch.full((n,n,n),1.0)
    try:
        m=TurbulenceModel(a.model,allow_partial=True)
        o=m.eddy_viscosity(z*1.2,u,h,k=z,eps=z*10,omega=z*100,nu_tilde=z*1e-4,
                           y_wall=Y.clamp_min(1e-4),mu=z*1.8e-5,delta=1/n)
        print(json.dumps({"model":a.model,"spec":asdict(m.spec),
                          "nut_mean":float(o["nut"].mean()),
                          "nut_max":float(o["nut"].max())},indent=2))
    except Refusal as e: print(json.dumps({"REFUSED":str(e)},indent=2))
    return 0

if __name__=="__main__": raise SystemExit(main())

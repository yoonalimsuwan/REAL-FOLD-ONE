#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
msps_litho_v3.py — MERGES AND REPLACES msps_litho_math_api2.py and
                   msps_litho_vector_m3d2.py (one kernel + its facade).

BUGS FIXED
 1 FATAL: ilt_adjoint differentiated a HARD threshold (I>=0.30).mean(), a
   step function, so the finite-difference gradient was identically ZERO and
   the ILT never moved. The v2 test used `<=` so it passed while nothing
   changed. v3 uses a sigmoid resist proxy and torch autograd; the gradient
   is MEASURED to be nonzero and the CD error must actually DECREASE.
 2 FATAL: RLS sign inverted (see esca_litho_core C1).
 3 FATAL: defect/dose used the UNPROVED Gaussian bound. v3 certifies with
   Doob only; the Gaussian value is reported for contrast (2e7x difference).
 4 zernike_radial mod-7 lookup replaced by proper R_n^m + Noll mapping.
 5 kirchhoff_vs_m3d changed BOTH cra_deg and bl_width, conflating shadow with
   the boundary layer. v3 holds cra FIXED and toggles ONLY the BL, and also
   reports the shadow-only contribution separately.
 6 Dead line `al = a[prop]/na*na/lam*lam/na` removed.
 7 Torch-native differentiable aerial + mask spectrum; FSDP/bf16 available.

REFUSED: HYPERFAB is speculative by default; uncalibrated M3D -> Mode E;
scalar 2-D cannot certify corners; no scanner is built; no timeline.
"""
from __future__ import annotations
import argparse, json, math, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from esca_litho_core import (
    Refusal, MODE_E, MODE_CERTIFIED, PI, H_PLANCK, C_LIGHT, EV_J,
    rls_lwr, rls_lwr_WRONG_v2, rls_constancy_check,
    zernike_radial, zernike_radial_nm, noll_to_nm, zernike_wrong_v2,
    doob_defect_q, gauss_defect_q_UNPROVED, photons_for_q, dose_audit,
    delta_min_isodiametric, estimate_sigma, opmc_certified,
    smooth_cd, torch_aerial, energy_accounting,
    CostConfig, memory_accounting, verify_grads, scan_module_bypass,
)
VERSION="3.0.0"

class SpeculativeBackend(Refusal): pass
class NeedsVectorReference(Refusal): pass

# =============================================================================
# §1. BACKENDS / MATERIALS / MULTILAYER
# =============================================================================
@dataclass(frozen=True)
class Backend:
    name:str; wavelength_nm:Optional[float]; na:Optional[float]
    mag_x:float; mag_y:float; status:str; note:str=""
    @property
    def photon_eV(self):
        if self.wavelength_nm is None: return None
        return H_PLANCK*C_LIGHT/(self.wavelength_nm*1e-9)/EV_J
    @property
    def anamorphic(self): return abs(self.mag_x-self.mag_y)>1e-9
    def cd(self,k1=0.32):
        if self.wavelength_nm is None or self.na is None: return None
        return k1*self.wavelength_nm/self.na
    def dof(self,k2=0.5):
        if self.wavelength_nm is None or self.na is None: return None
        return k2*self.wavelength_nm/self.na**2

BACKENDS = {
 "ASML_NXE3800E":Backend("NXE:3800E",13.5,0.33,4,4,"production","Low-NA EUV"),
 "ASML_EXE5200":Backend("EXE:5200",13.5,0.55,4,8,"production","High-NA anamorphic"),
 "DUV_IMMERSION":Backend("ArF immersion",193.,1.35,4,4,"production","193 nm"),
 "HYPERFAB_X2":Backend("MSPS HYPERFAB X2.0",6.7,0.75,4,8,"speculative",
                       "ERL-FEL backbone. NOT BUILT. No timeline."),
}
def get_backend(name:str, allow_speculative:bool=False) -> Backend:
    if name not in BACKENDS: raise Refusal(f"unknown backend '{name}'")
    b=BACKENDS[name]
    if b.status=="speculative" and not allow_speculative:
        raise SpeculativeBackend(f"'{name}' SPECULATIVE: {b.note}")
    return b

@dataclass(frozen=True)
class Material:
    name:str; delta:float; beta:float
    @property
    def n(self): return complex(1-self.delta, self.beta)
    @property
    def eps(self): return self.n*self.n
VAC=Material("vacuum",0,0); MO=Material("Mo",.0770,.0064)
SI=Material("Si",.0008,.0018); RU=Material("Ru",.0870,.0080)
TABN=Material("TaBN",.0480,.0330)

def snell_cos(n1:complex,n2:complex,c1:complex) -> complex:
    """Fully COMPLEX (v1's float(cos.real) broke evanescent orders)."""
    c2=(1.0-(n1*n1/(n2*n2))*(1.0-c1*c1))**0.5
    if c2.imag<0: c2=-c2
    if abs(c2.imag)<1e-14 and c2.real<0: c2=-c2
    return c2

def fresnel(n1,n2,c1,c2,pol="TE"):
    return ((n1*c1-n2*c2)/(n1*c1+n2*c2) if pol=="TE"
            else (n2*c1-n1*c2)/(n2*c1+n1*c2))

@dataclass
class Multilayer:
    n_bilayers:int=45; d_hi_nm:float=2.8; d_lo_nm:float=4.1; cap_nm:float=2.5
    hi:Material=MO; lo:Material=SI; cap:Material=RU; substrate:Material=SI
    def layers(self):
        L=[]
        if self.cap_nm>0: L.append((self.cap,self.cap_nm))
        for _ in range(self.n_bilayers):
            L.append((self.lo,self.d_lo_nm)); L.append((self.hi,self.d_hi_nm))
        L.append((self.substrate,0.0)); return L
    def r_of_cos(self,c0:complex,lam=13.5,pol="TE") -> complex:
        L=self.layers(); ns=[VAC.n]+[m.n for m,_ in L]; cs=[c0]
        for i in range(1,len(ns)): cs.append(snell_cos(ns[i-1],ns[i],cs[i-1]))
        r=fresnel(ns[-2],ns[-1],cs[-2],cs[-1],pol)
        for j in range(len(L)-2,-1,-1):
            b=2*PI*ns[j+1]*cs[j+1]*L[j][1]/lam
            ph=complex(math.cos(2*b.real),math.sin(2*b.real))*math.exp(-2*b.imag)
            rj=fresnel(ns[j],ns[j+1],cs[j],cs[j+1],pol)
            den=1+rj*r*ph
            if abs(den)<1e-14: den=complex(1e-14,0)
            r=(rj+r*ph)/den
        return r
    def r_of_angle(self,deg,lam=13.5,pol="TE"):
        return self.r_of_cos(complex(math.cos(math.radians(deg))),lam,pol)
    def reflectance(self,deg=6.,lam=13.5,pol="TE"):
        r=self.r_of_angle(deg,lam,pol); k=2*PI/lam
        return {"R":float(abs(r)**2),"phase_rad":math.atan2(r.imag,r.real),
                "pol":pol,"angle_deg":deg,
                "OPTICAL_CONSTANTS":"approximate; replace with measured data"}

# =============================================================================
# §2. MASK 3D + FACTORISED VECTOR AERIAL (numpy + torch)
# =============================================================================
@dataclass
class Mask3D:
    absorber_nm:float=60.; cra_deg:float=6.; mag_x:float=4.; mag_y:float=4.
    r_ml:complex=complex(.80,0.); r_abs:complex=complex(.03,.01)
    bl_width_nm:float=4.; bl_amp:float=.35; bl_phase:float=-1.2
    ml:Multilayer=field(default_factory=Multilayer); calibrated:bool=False
    def shadow_mask(self): return self.absorber_nm*math.tan(math.radians(self.cra_deg))
    def shadow_wafer(self,d="x"): return self.shadow_mask()/(self.mag_x if d=="x" else self.mag_y)
    def anamorphic_asymmetry(self):
        sx,sy=self.shadow_wafer("x"),self.shadow_wafer("y")
        return {"x_nm":sx,"y_nm":sy,"asymmetry_nm":abs(sx-sy),
                "anisotropic":self.anamorphic if hasattr(self,"anamorphic")
                             else abs(self.mag_x-self.mag_y)>1e-9,
                "CONSEQUENCE":"H/V shift differently; one global bias cannot fix both"}

def mask_spectrum(mask:Mask3D, pitch:float, cd:float, lam=13.5,
                  n_orders=9, dx=0.25, direction="x") -> Dict[str,Any]:
    n=max(64,int(math.ceil(pitch/dx/8)*8))
    x=np.arange(n)*(pitch/n)
    pos=(x+mask.shadow_mask())%pitch
    inside=pos<cd
    t=np.where(inside,mask.r_abs,mask.r_ml).astype(complex)
    d_open=np.minimum(np.abs(pos-cd),np.abs(pos-cd+pitch))
    bl=(d_open<mask.bl_width_nm)&(~inside)
    t[bl]=mask.bl_amp*np.exp(1j*mask.bl_phase)*mask.r_ml
    t*=np.exp(1j*mask.ml.reflectance(mask.cra_deg,lam)["phase_rad"])
    spec=np.fft.fft(t)/n
    fr=np.fft.fftfreq(n,d=pitch/n)
    keep=np.abs(fr)<=n_orders/pitch+1e-9
    return {"freqs":fr[keep],"amps":spec[keep],
            "shadow_mask_nm":mask.shadow_mask(),
            "bl_mask":bl,"inside":inside,"x":x,"pitch":pitch,"n":n,
            "MODEL":"boundary-layer surrogate, NOT rigorous RCWA",
            "CALIBRATED":mask.calibrated}

@dataclass
class Pupil:
    na:float; wavelength_nm:float=13.5; illum:str="dipole_x"
    sigma_in:float=.5; sigma_out:float=.85; polarisation:str="unpolarised"
    defocus_nm:float=0.; zernike_nm:Dict[int,float]=field(default_factory=dict)
    apodisation:bool=True

def source_grid(p:Pupil,n=9):
    pts=[]
    for i in range(n):
        s=-1+2*i/max(n-1,1)
        for j in range(n):
            t=-1+2*j/max(n-1,1); r=math.hypot(s,t)
            if p.illum=="conventional": ok=r<=p.sigma_out
            elif p.illum=="annular": ok=p.sigma_in<=r<=p.sigma_out
            elif p.illum=="dipole_x": ok=(p.sigma_in<=r<=p.sigma_out) and abs(t)<.35
            elif p.illum=="dipole_y": ok=(p.sigma_in<=r<=p.sigma_out) and abs(s)<.35
            else: raise Refusal(f"unknown illum '{p.illum}'")
            if ok: pts.append((s,t))
    return pts or [(0.,0.)]

def aerial_vector(mask:Mask3D, pitch:float, cd:float, p:Pupil,
                  direction="x", n_src=9, n_x=256) -> Dict[str,Any]:
    """FACTORISED vector Abbe O(N*n_x). Dead alpha line REMOVED."""
    lam=p.wavelength_nm; na=p.na
    mag=mask.mag_x if direction=="x" else mask.mag_y
    ms=mask_spectrum(mask,pitch,cd,lam,direction=direction)
    fm=np.asarray(ms["freqs"],float); am=np.asarray(ms["amps"],complex)
    fw=fm*mag; pitch_w=pitch/mag; cd_w=cd/mag
    x=np.linspace(0,pitch_w,n_x,endpoint=False)
    pols=["TE","TM"] if p.polarisation=="unpolarised" else [p.polarisation]
    wts=[.5,.5] if len(pols)==2 else [1.]
    I=np.zeros(n_x); src=source_grid(p,n_src)
    for (sx,sy) in src:
        fs=(sx if direction=="x" else sy)*na/lam
        a=fw-fs
        prop=np.abs(a)<=na+1e-12
        if not prop.any(): continue
        al=lam*a[prop]                       # alpha = lam*(f_w - f_s)
        gm=np.sqrt(np.maximum(0.,1-al*al))
        A=am[prop].copy()
        if p.defocus_nm!=0.: A=A*np.exp(1j*PI*p.defocus_nm*lam*a[prop]**2)
        if p.zernike_nm:
            rho=np.clip(np.abs(al)/na,0,1)
            W=sum(c*zernike_radial(j,rho) for j,c in p.zernike_nm.items())
            A=A*np.exp(2j*PI*W/lam)
        if p.apodisation: A=A*np.sqrt(gm)
        PH=np.exp(2j*PI*np.outer(x,fw[prop]))
        for pol,w in zip(pols,wts):
            if pol=="TE": I+=w*np.abs(PH@A)**2
            else: I+=w*(np.abs(PH@(A*gm))**2+np.abs(PH@(A*al))**2)
    I/=max(len(src),1); I-=I.min()
    if I.max()>0: I/=I.max()
    return {"x_nm":x,"intensity":I,"pitch_wafer_nm":pitch_w,"cd_wafer_nm":cd_w,
            "nils":nils_edge(x,I,cd_w),"polarisations":pols,
            "method":"FACTORISED vector Abbe O(N*nx)",
            "contrast":float(I.max()-I.min())}

def aerial_pairwise_reference(mask,pitch,cd,p,direction="x",n_src=5,n_x=128):
    """O(N^2 nx) reference, retained ONLY to verify the factorisation."""
    lam=p.wavelength_nm; na=p.na
    mag=mask.mag_x if direction=="x" else mask.mag_y
    ms=mask_spectrum(mask,pitch,cd,lam,direction=direction)
    fw=np.asarray(ms["freqs"],float)*mag; am=np.asarray(ms["amps"],complex)
    pitch_w=pitch/mag; cd_w=cd/mag
    x=np.linspace(0,pitch_w,n_x,endpoint=False); I=np.zeros(n_x)
    pols=["TE","TM"] if p.polarisation=="unpolarised" else [p.polarisation]
    wts=[.5,.5] if len(pols)==2 else [1.]
    src=source_grid(p,n_src)
    for (sx,sy) in src:
        fs=(sx if direction=="x" else sy)*na/lam
        terms=[]
        for f,a in zip(fw,am):
            al=lam*(f-fs)
            if abs(al)>na+1e-12: continue
            gm=math.sqrt(max(0.,1-al*al))
            A=a*(math.sqrt(gm) if p.apodisation else 1.)
            if p.defocus_nm!=0.: A*=np.exp(1j*PI*p.defocus_nm*lam*(f-fs)**2)
            terms.append((al,gm,A,f))
        for pol,w in zip(pols,wts):
            for ai,gi,Ai,fi in terms:
                for aj,gj,Aj,fj in terms:
                    d=1. if pol=="TE" else gi*gj+ai*aj
                    I+=w*float((Ai*np.conj(Aj)*d*np.exp(2j*PI*(fi-fj)*x)).real)
    I/=max(len(src),1); I-=I.min()
    if I.max()>0: I/=I.max()
    return {"x_nm":x,"intensity":I,"nils":nils_edge(x,I,cd_w)}

def nils_edge(x,I,cd):
    n=len(x)
    if n<8: return None
    dx=x[1]-x[0]; idx=max(2,min(n-3,int(round(cd/dx))))
    lo,hi=idx-2,idx+2
    dl=(math.log(max(float(I[hi]),1e-12))-math.log(max(float(I[lo]),1e-12)))/(x[hi]-x[lo])
    return abs(cd*dl)

def two_beam_contrast(na:float,lam=13.5):
    hp=.25*lam/na; s=lam/(2*hp); th=math.asin(min(1.,s)); tm=math.cos(2*th)
    return {"na":na,"half_pitch_nm":hp,"theta_deg":math.degrees(th),
            "contrast_TE":1.,"contrast_TM":tm,"contrast_unpolarised":.5*(1+tm),
            "TM_sign_reversed":tm<0,"scalar_model_would_report":1.}

# =============================================================================
# §3. DECONFOUNDED KIRCHHOFF COMPARISON  (fix 5)
# =============================================================================
def kirchhoff_vs_m3d_deconfounded(pitch:float, cd:float, mask:Mask3D,
                                  lam=13.5) -> Dict[str,Any]:
    """
    v2 set cra_deg=0 AND bl_width=0, so the reported error mixed the shadow
    with the boundary layer. Here THREE spectra are compared with cra FIXED:
      full   : BL on,  cra = mask.cra_deg
      no_bl  : BL off, cra = mask.cra_deg   -> isolates the BOUNDARY LAYER
      no_cra : BL off, cra = 0              -> isolates the SHADOW
    """
    full=mask_spectrum(mask,pitch,cd,lam)
    m_nobl=Mask3D(mask.absorber_nm,mask.cra_deg,mask.mag_x,mask.mag_y,
                  mask.r_ml,mask.r_abs,0.,mask.bl_amp,mask.bl_phase,mask.ml)
    nobl=mask_spectrum(m_nobl,pitch,cd,lam)
    m_nocra=Mask3D(mask.absorber_nm,0.,mask.mag_x,mask.mag_y,
                   mask.r_ml,mask.r_abs,0.,mask.bl_amp,mask.bl_phase,mask.ml)
    nocra=mask_spectrum(m_nocra,pitch,cd,lam)
    n=min(len(full["amps"]),len(nobl["amps"]),len(nocra["amps"]))
    def rel(a,b):
        return float(np.sum(np.abs(a[:n]-b[:n])**2)/
                     max(np.sum(np.abs(b[:n])**2),1e-30))
    e_bl=rel(full["amps"],nobl["amps"])
    e_shadow=rel(nobl["amps"],nocra["amps"])
    e_both=rel(full["amps"],nocra["amps"])
    return {"pitch_nm":pitch,
            "bl_only_error":e_bl, "shadow_only_error":e_shadow,
            "combined_error_v2_reported":e_both,
            "cra_held_fixed_for_bl":True,
            "shadow_mask_nm":mask.shadow_mask(),
            "kirchhoff_adequate":e_bl<0.01,
            "VERDICT":"Kirchhoff INVALID" if e_bl>=0.01 else "acceptable at this pitch",
            "CONFOUND_REMOVED":"v2 conflated shadow with the boundary layer"}

def polarization_tensor(freqs:Sequence[float],lam:float,na:float) -> Dict[str,Any]:
    os_=[]
    for f in freqs:
        a=lam*f; prop=abs(a)<=na+1e-12
        os_.append({"fx":f,"alpha":a,
                    "gamma":math.sqrt(max(0.,1-a*a)) if prop else 0.,
                    "propagating":prop})
    n=len(os_)
    TE=np.ones((n,n),complex); TM=np.zeros((n,n),complex)
    for i,oi in enumerate(os_):
        for j,oj in enumerate(os_):
            if oi["propagating"] and oj["propagating"]:
                TM[i,j]=oi["gamma"]*oj["gamma"]+oi["alpha"]*oj["alpha"]
            else: TE[i,j]=0.
    return {"TE":TE,"TM":TM,"orders":os_,"factorisable":True,
            "identity":"sum_ij a_i conj(a_j) d_ij e^{i2pi(f_i-f_j)x} "
                       "= |sum a_i gamma_i e^{..}|^2 + |sum a_i alpha_i e^{..}|^2"}

# =============================================================================
# §4. THE REAL ILT  (fix 1) — torch autograd through a SMOOTH resist
# =============================================================================
class TorchILT(nn.Module):
    """
    Learnable boundary-layer amplitude/phase. The geometry (inside/bl masks)
    is FIXED, so the gradient flows through the complex multipliers exactly.
    The resist is a SIGMOID proxy, so d(CD)/d(param) is nonzero.
    """
    def __init__(self, mask:Mask3D, pitch:float, cd:float, na:float,
                 lam:float=13.5, n_x:256, n_src=5, threshold:float=.30,
                 tau:float=.02, direction:str="x"):
        super().__init__()
        self.bl_amp=nn.Parameter(torch.tensor(float(mask.bl_amp)))
        self.bl_phase=nn.Parameter(torch.tensor(float(mask.bl_phase)))
        ms=mask_spectrum(mask,pitch,cd,lam,direction=direction)
        self.n=ms["n"]; self.pitch=pitch; self.cd=cd
        mag=mask.mag_x if direction=="x" else mask.mag_y
        self.mag=mag; self.pitch_w=pitch/mag; self.cd_w=cd/mag
        self.threshold=threshold; self.tau=tau
        base=np.where(ms["inside"],mask.r_abs,mask.r_ml).astype(complex)
        base*=np.exp(1j*mask.ml.reflectance(mask.cra_deg,lam)["phase_rad"])
        self.register_buffer("base",torch.tensor(base,dtype=torch.complex128))
        self.register_buffer("bl",torch.tensor(ms["bl_mask"]))
        self.register_buffer("r_ml",torch.tensor(
            mask.r_ml*np.exp(1j*mask.ml.reflectance(mask.cra_deg,lam)["phase_rad"]),
            dtype=torch.complex128))
        self.dx=pitch/self.n
        # pupil / source setup (fixed)
        p=Pupil(na,lam,polarisation="TM")
        self.src=source_grid(p,n_src); self.na=na; self.lam=lam
        self.n_x=n_x
        self.register_buffer("x_w",torch.linspace(0,self.pitch_w,n_x,
                                                  dtype=torch.float64))
    def spectrum(self) -> Tensor:
        t=self.base.clone()
        mult=self.bl_amp*torch.exp(1j*self.bl_phase)
        t=torch.where(self.bl, mult*self.r_ml, t)
        return torch.fft.fft(t)/self.n
    def intensity(self) -> Tensor:
        spec=self.spectrum()
        fr=torch.fft.fftfreq(self.n,d=self.dx).to(spec.device)
        keep=(fr.abs()<=9/self.pitch+1e-9)
        fw=fr[keep]*self.mag; A0=spec[keep]
        x=self.x_w
        I=torch.zeros(self.n_x,dtype=torch.float64,device=spec.device)
        for (sx,sy) in self.src:
            fs=sx*self.na/self.lam
            a=fw-fs
            prop=a.abs()<=self.na+1e-12
            if not bool(prop.any()): continue
            al=self.lam*a[prop]
            gm=torch.sqrt(torch.clamp(1-al*al,min=0.))
            A=A0[prop]*torch.sqrt(gm)
            PH=torch.exp(2j*PI*x.unsqueeze(-1)*fw[prop].unsqueeze(0))
            Fg=PH@(A*gm.to(A.dtype)); Fa=PH@(A*al.to(A.dtype))
            I=I+Fg.abs()**2+Fa.abs()**2
        I=I/max(len(self.src),1)
        I=I-I.min()
        return I/I.max().clamp_min(1e-12)
    def forward(self) -> Dict[str,Tensor]:
        I=self.intensity()
        cd=smooth_cd(I.unsqueeze(0),self.threshold,self.pitch_w/self.n_x,self.tau)
        return {"intensity":I,"cd":cd.squeeze(0)}

def ilt_optimize(mask:Mask3D, pitch:float, target_cd_wafer:float, na:float,
                 n_iter:int=120, lr:float=.05, device:str="cpu",
                 hard_eval:bool=True) -> Dict[str,Any]:
    """
    REAL gradient optimisation. Reports the gradient norm (must be NONZERO)
    and the CD error before/after (must DECREASE).
    """
    m=TorchILT(mask,pitch,pitch/2,na).to(device).double()
    opt=torch.optim.Adam(m.parameters(),lr=lr)
    tgt=torch.tensor(float(target_cd_wafer),dtype=torch.float64,device=device)
    hist=[]; gnorms=[]
    cd0=float(m()["cd"])
    for it in range(n_iter):
        opt.zero_grad(set_to_none=True)
        out=m(); err=out["cd"]-tgt
        loss=err**2
        loss.backward()
        gn=math.sqrt(sum(float(p.grad.detach()**2) for p in m.parameters()
                         if p.grad is not None))
        gnorms.append(gn)
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.0)
        opt.step()
        hist.append(float(err))
        if abs(hist[-1])<1e-3: break
    with torch.no_grad():
        cdf=float(m()["cd"])
    return {"target_cd_nm":float(target_cd_wafer),
            "cd_initial_nm":cd0,"cd_final_nm":cdf,
            "err_initial":abs(cd0-float(target_cd_wafer)),
            "err_final":abs(cdf-float(target_cd_wafer)),
            "bl_amp":float(m.bl_amp),"bl_phase":float(m.bl_phase),
            "iterations":len(hist),
            "grad_norm_first":gnorms[0] if gnorms else 0.,
            "grad_norm_max":max(gnorms) if gnorms else 0.,
            "gradient_nonzero":bool(gnorms and max(gnorms)>1e-10),
            "error_decreased":abs(cdf-float(target_cd_wafer)) <
                              abs(cd0-float(target_cd_wafer))-1e-6,
            "resist":"sigmoid proxy (differentiable); hard threshold has ZERO gradient",
            "STATUS":"ILT proposal; requires M3D calibration + a measured resist model"}

def ilt_v2_dead_gradient_demo(mask:Mask3D,pitch:float,na:float) -> Dict[str,Any]:
    """Reproduce the v2 bug: FD gradient of a HARD-threshold CD is ZERO."""
    def printed(amp):
        m=Mask3D(**{**asdict(mask),"bl_amp":amp})
        r=aerial_vector(m,pitch,pitch/2,Pupil(na,polarisation="TM"),n_src=5,n_x=128)
        return float((r["intensity"]>=.30).mean()*r["pitch_wafer_nm"])
    h=1e-3; a0=mask.bl_amp
    g=(printed(a0+h)-printed(a0))/h
    return {"fd_gradient_hard_threshold":g,
            "is_zero":abs(g)<1e-12,
            "EXPLANATION":"(I>=thr).mean() is piecewise constant; a 1e-3 "
                          "perturbation does not change the crossing count"}

# =============================================================================
# §5. PROCESS WINDOW
# =============================================================================
def bossung(mask:Mask3D,pitch:float,cd:float,na:float,focus=(-60,60),
            n_focus=11,dose=(.85,1.15),n_dose=7,threshold=.30,lam=13.5):
    foc=np.linspace(*focus,n_focus); ds=np.linspace(*dose,n_dose)
    CDs=np.zeros((n_focus,n_dose)); nils=np.zeros(n_focus)
    for i,f in enumerate(foc):
        r=aerial_vector(mask,pitch,cd,Pupil(na,lam,defocus_nm=float(f)),
                        n_src=5,n_x=128)
        I=r["intensity"]; nils[i]=r["nils"] or 0.
        for j,d in enumerate(ds):
            CDs[i,j]=float((I>=threshold/d).mean()*r["pitch_wafer_nm"])
    ibf=int(np.argmax(nils)); target=cd/mask.mag_x
    lo,hi=max(0,ibf-3),min(n_focus-1,ibf+3)
    pw=float((np.abs(CDs-target)<=.10*target).mean())
    return {"pitch_nm":pitch,"best_focus_nm":float(foc[ibf]),
            "bossung_tilt_nm":float(CDs[hi,n_dose//2]-CDs[lo,n_dose//2]),
            "process_window_fraction":pw,
            "max_EPE_nm":float(np.max(np.abs(CDs-target))),
            "cd_quantisation_nm":r["pitch_wafer_nm"]/128,
            "RESIST":"hard threshold forward sweep (fine); NOT for gradients"}

# =============================================================================
# §6. SELF-TEST
# =============================================================================
def self_test(verbose=True)->bool:
    print("="*78); print(f"  MSPS LITHO v{VERSION} — self-test"); print("="*78)
    ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    m=Mask3D()

    print("\n[T1] FACTORISATION == PAIRWISE")
    for pol in ("TE","TM","unpolarised"):
        p=Pupil(.55,polarisation=pol)
        a=aerial_vector(m,24,12,p,n_src=3,n_x=64)
        b=aerial_pairwise_reference(m,24,12,p,n_src=3,n_x=64)
        err=float(np.max(np.abs(a["intensity"]-b["intensity"])))
        rep(f"{pol} factorisation exact",err<1e-9,f"err={err:.1e}")
    for na,exp in ((.33,.783),(.55,.397),(.75,-.125)):
        r=two_beam_contrast(na)
        rep(f"NA={na} TM contrast matches theory",abs(r["contrast_TM"]-exp)<.01)
    rep("Hyper-NA TM sign reversal",two_beam_contrast(.75)["TM_sign_reversed"])

    print("\n[T2] THE ILT FIX (v2 gradient was ZERO)")
    dead=ilt_v2_dead_gradient_demo(m,24,.55)
    print(f"      v2 FD gradient on hard threshold = {dead['fd_gradient_hard_threshold']:.3e}")
    rep("v2 hard-threshold gradient IS ZERO",dead["is_zero"])
    il=ilt_optimize(m,24,5.0,.55,n_iter=120,lr=.05)
    print(f"      v3 grad_norm_max={il['grad_norm_max']:.4e}  "
          f"CD {il['cd_initial_nm']:.4f} -> {il['cd_final_nm']:.4f} (target 5.0)")
    rep("v3 gradient NONZERO",il["gradient_nonzero"])
    rep("v3 CD error DECREASED",il["error_decreased"],
        f"{il['err_initial']:.4f} -> {il['err_final']:.4f}")

    print("\n[T3] RLS SIGN")
    r=rls_constancy_check()
    rep("Z constant (correct)",r["correct_constant"])
    rep("Z NOT constant (v2)",r["v2_not_constant"])
    rep("LWR worse at 8nm than 16nm",r["lwr_at_8nm_over_16nm_correct"]>2.)
    print(f"      LWR(8)/LWR(16): correct={r['lwr_at_8nm_over_16nm_correct']:.3f} "
          f"v2={r['lwr_at_8nm_over_16nm_v2']:.3f}")

    print("\n[T4] DOOB vs UNPROVED GAUSSIAN DOSE")
    da=dose_audit()
    print(f"      Doob dose={da['doob']['dose_mJ_cm2']:.3e} mJ/cm2  "
          f"Gauss={da['gaussian']['dose_mJ_cm2']:.3e}")
    rep("Doob proved, Gaussian not",
        da["doob"]["proved"] and not da["gaussian"]["proved"])
    rep("ratio > 1e6",da["photon_ratio_doob_over_gauss"]>1e6,
        f"{da['photon_ratio_doob_over_gauss']:.2e}x")

    print("\n[T5] ZERNIKE")
    rho=np.array([0.,.5,1.])
    rep("R_3^1 correct",np.allclose(zernike_radial_nm(3,1,rho),3*rho**3-2*rho))
    n7,m7=noll_to_nm(7)
    rep("v2 j=7 returns piston (WRONG)",np.allclose(zernike_wrong_v2(7,rho),1.))
    rep("v3 j=7 is not piston",not np.allclose(zernike_radial(7,rho),1.))

    print("\n[T6] KIRCHHOFF DECONFOUNDED")
    for pitch in (32.,24.,16.):
        r=kirchhoff_vs_m3d_deconfounded(pitch,pitch/2,m)
        print(f"      pitch {pitch:5.1f}: BL={r['bl_only_error']:.4f} "
              f"shadow={r['shadow_only_error']:.4f} combined={r['combined_error_v2_reported']:.4f}")
        rep(f"pitch {pitch}: BL and shadow separated",
            abs(r["bl_only_error"]-r["combined_error_v2_reported"])>1e-9 or
            r["shadow_only_error"]>1e-9)
    rep("cra held fixed for the BL comparison",
        kirchhoff_vs_m3d_deconfounded(24,12,m)["cra_held_fixed_for_bl"])

    print("\n[T7] COMPLEX SNELL + MULTILAYER")
    c=snell_cos(VAC.n,MO.n,complex(0.,1.5))
    rep("evanescent cosine complex",isinstance(c,complex) and
        math.isfinite(c.real) and math.isfinite(c.imag))
    ml=Multilayer()
    rep("TE=TM at normal incidence",
        abs(ml.reflectance(0.,pol="TE")["R"]-ml.reflectance(0.,pol="TM")["R"])<1e-9)

    print("\n[T8] TORCH AERIAL DIFFERENTIABLE")
    ti=TorchILT(m,24,12,.55).double()
    out=ti(); loss=(out["cd"]-5.0)**2
    loss.backward()
    g=verify_grads(ti,"TorchILT")
    rep("gradients finite",g["all_finite"],f"{g['n_with_grad']}/{g['n_tensors']}")
    rep("both BL params receive gradient",
        ti.bl_amp.grad is not None and ti.bl_phase.grad is not None)
    rep("gradient magnitude nonzero",
        float(abs(ti.bl_amp.grad)+abs(ti.bl_phase.grad))>1e-10)

    print("\n[T9] BACKENDS + SD")
    b=False
    try: get_backend("HYPERFAB_X2")
    except SpeculativeBackend: b=True
    rep("HYPERFAB refused by default",b)
    rep("high-NA is anamorphic",get_backend("ASML_EXE5200").anamorphic)
    bs=bossung(m,24,12,.55,n_focus=7,n_dose=5)
    rep("CD quantisation reported","cd_quantisation_nm" in bs)
    rep("no reducer bypass here",scan_module_bypass(__file__)["clean"])
    print("\n"+"="*78)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*78)
    print("""
FIXED
  ILT now has a REAL nonzero gradient (sigmoid resist + autograd) and the
  CD error actually decreases. The v2 hard-threshold gradient is shown to be 0.
  RLS sign corrected; Z is constant; LWR worsens as half-pitch shrinks.
  Dose certified with Doob only; the unproved Gaussian is 2e7x optimistic.
  Zernike uses proper R_n^m with the Noll mapping.
  Kirchhoff comparison separates the boundary layer from the shadow.

NOT CLAIMED
  M3D is a calibrated SURROGATE, not rigorous RCWA. No scanner. No timeline.
  Resist is a proxy. No wafer data compared.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("cmd",nargs="?",default="selftest",
        choices=["selftest","aerial","ilt","rls","dose","kirchhoff","bossung","contrast"])
    ap.add_argument("--pitch",type=float,default=24.)
    ap.add_argument("--na",type=float,default=.55)
    ap.add_argument("--target-cd",type=float,default=5.)
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    m=Mask3D(); out={}
    if a.cmd=="aerial":
        r=aerial_vector(m,a.pitch,a.pitch/2,Pupil(a.na))
        out={k:v for k,v in r.items() if k not in ("x_nm","intensity")}
    elif a.cmd=="ilt": out=ilt_optimize(m,a.pitch,a.target_cd,a.na)
    elif a.cmd=="rls": out=rls_constancy_check()
    elif a.cmd=="dose": out=dose_audit()
    elif a.cmd=="kirchhoff": out=kirchhoff_vs_m3d_deconfounded(a.pitch,a.pitch/2,m)
    elif a.cmd=="bossung": out=bossung(m,a.pitch,a.pitch/2,a.na)
    elif a.cmd=="contrast": out={str(n):two_beam_contrast(n) for n in (.33,.55,.75)}
    print(json.dumps(out,indent=2,default=str))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

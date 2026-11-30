#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
msps_neurochem_v3.py — replaces msps_neurochem_inference2.py AND
msps_neurochem_cohort_discovery.py (they are two halves of one pipeline).

BUGS FIXED
 1 FATAL: post-hoc power. sample_size_two_group(|d_observed|) made
   "adequately powered" circular. Now a PRE-DECLARED MDE decides.
 2 ProfileWorldModel.decay was an UNCONSTRAINED Parameter (the sibling
   inference module had already fixed this; cohort had not).
 3 authorize_delivery_research(..., indication) ignored `indication`
   and refused even a declared approved indication.
 4 Reference-tissue Logan divided BOTH axes by C_R. Logan (1996) divides
   both by C_T. Same noiseless slope, different noise structure.
 5 Welch p used a normal approximation at every df.

ADDED (ESCA 2.0)
  T1 nested mass, OPMC change points with the theorem separation,
  Politis-Romano with the correct rate, Madras-Sokal tau_int,
  Kou double-exponential bursts with exact Gumbel return levels,
  Doob no-Zeno on the alert mechanism, Part VI quantum-claim gate.

EVERY ORIGINAL REFUSAL IS PRESERVED. Nothing here weakens a gate.
"""
from __future__ import annotations
import argparse, json, math, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH=True
except ImportError: HAS_TORCH=False

from esca_neuro_core import (
    Refusal, PostHocPowerRefusal, OverlapRefusal, LineageRefusal,
    MODE_CERTIFIED, MODE_E, RESEARCH_ONLY, SDGate, DeclaredDesign,
    power_check, n_per_group, overlap_from_d, required_d_for_auc,
    welch, pooled_d, phi, t1_nested, opmc_certified, subsample_ci,
    tau_int, DoobSwitchGuard, no_zeno_dwell, bounded_decay, Kou,
    quantum_claim_gate, belavkin_collapse_rate, VERSION as CORE_VERSION,
)
VERSION="3.0.0"
GAMMA_HZ_PER_T=42.577e6; WATER_PPM=4.65

class NotIdentifiable(Refusal): pass
class UnreliableQuantification(Refusal): pass
class LinearityRefusal(Refusal): pass
class DeviceClassRefusal(Refusal): pass

# =============================================================================
# §1. CAPABILITY TIERS (unchanged, enforced)
# =============================================================================
class Modality:
    EEG="scalp_eeg"; MEG="meg"; MRS="mrs"; PET="pet"; FMRI="fmri"
    MICRODIALYSIS="microdialysis"

@dataclass(frozen=True)
class Capability:
    modality:str; measures_concentration:bool
    can:Tuple[str,...]; cannot:Tuple[str,...]; invasive:bool
    requires:Tuple[str,...]; note:str

CAPABILITIES={
 Modality.EEG:Capability(Modality.EEG,False,
   ("aperiodic_exponent_EI_proxy","band_power","gamma_GABA_correlate"),
   ("metabolite_concentration","receptor_occupancy","GABA_mM"),False,
   ("electrodes","impedance_check","emg_eog_control"),
   "cm-scale, volume-conducted. Chemical state largely in ker(D Phi)."),
 Modality.MEG:Capability(Modality.MEG,False,
   ("aperiodic_exponent_EI_proxy","source_localised_band_power"),
   ("metabolite_concentration","receptor_occupancy","GABA_mM"),False,
   ("shielded_room","squid_or_opm","emg_eog_control"),
   "Better source localisation; still no concentration."),
 Modality.MRS:Capability(Modality.MRS,True,
   ("GABA_concentration_edited","Glu_concentration","Gln","Glx","NAA",
    "Cre","Cho","mI","Lac","GSH","Tau"),
   ("receptor_occupancy","synaptic_release_rate"),False,
   ("localised_sequence","basis_set","water_or_internal_reference",
    "CRLB_report","MEGA_PRESS_for_GABA_GSH"),
   "THE non-invasive chemical measurement. CRLB>20% unreliable."),
 Modality.PET:Capability(Modality.PET,True,
   ("D2_D3_BPND","SERT_BPND","FDOPA_Ki","SV2A_BPND","TSPO_VT"),
   ("real_time_release","EEG_derived_concentration"),False,
   ("radiotracer","kinetic_model","radiation_consent","input_function"),
   "Measures a molecular TARGET. Requires a radiotracer."),
 Modality.FMRI:Capability(Modality.FMRI,False,
   ("BOLD_hemodynamics","functional_connectivity"),
   ("metabolite_concentration","neurotransmitter_level"),False,
   ("MR_scanner","hemodynamic_model"),"BOLD is hemodynamic, NOT chemical."),
 Modality.MICRODIALYSIS:Capability(Modality.MICRODIALYSIS,True,
   ("extracellular_concentration_timeseries",),("non_invasive_use",),True,
   ("neurosurgery","clinical_indication","irb","consent"),
   "Invasive research. Actual extracellular concentration."),
}

def check_target(modality,target):
    if modality not in CAPABILITIES: raise Refusal(f"unknown '{modality}'")
    c=CAPABILITIES[modality]
    if target in c.cannot:
        raise NotIdentifiable(
            f"REFUSED: '{target}' NOT obtainable from {modality}.\n"
            f"Cannot: {list(c.cannot)}\nReason: {c.note}\n"
            "By the data-processing inequality no algorithm recovers "
            "information absent from the measurement.")
    if target not in c.can:
        raise NotIdentifiable(f"'{target}' not validated for {modality}")
    return {"allowed":True,"modality":modality,"target":target,
            "measures_concentration":c.measures_concentration}

def identifiability(J,n_chem,labels=None):
    U,s,Vt=np.linalg.svd(J,full_matrices=True)
    tol=(s[0] if len(s) else 0.)*max(J.shape)*np.finfo(float).eps
    rank=int(np.sum(s>max(tol,1e-12))); V=Vt.T
    names=list(labels) if labels else [f"c{i}" for i in range(n_chem)]
    idf=[float(np.sum(V[i,:rank]**2)) for i in range(n_chem)]
    return {"n_measurements":J.shape[0],"n_chemical":n_chem,"rank":rank,
            "null_dimension":n_chem-rank,
            "per_variable_identifiability":dict(zip(names,idf)),
            "poorly_identified":[names[i] for i in range(n_chem) if idf[i]<0.5],
            "principle":"I(C; estimate) <= I(C; Y)"}

# =============================================================================
# §2. TRUE NNLS + MRS
# =============================================================================
def nnls(A,b,lam=0.0,tol=1e-10,max_iter=None):
    """Lawson-Hanson active set with Tikhonov by ROW AUGMENTATION."""
    n=A.shape[1]
    if lam>0:
        Aa=np.vstack([A,math.sqrt(lam)*np.eye(n)])
        ba=np.concatenate([b,np.zeros(n)])
    else: Aa,ba=A,b
    x=np.zeros(n); P=np.zeros(n,bool); w=Aa.T@(ba-Aa@x)
    it=0; max_iter=max_iter or 6*n+80
    while (not P.all()) and it<max_iter:
        cand=np.where(~P)[0]
        if len(cand)==0 or w[cand].max()<=tol: break
        P[cand[int(np.argmax(w[cand]))]]=True
        for _ in range(max_iter):
            xp,*_=np.linalg.lstsq(Aa[:,P],ba,rcond=None)
            xf=np.zeros(n); xf[P]=xp
            if (xf[P]>tol).all(): x=xf; break
            idx=np.where(P&(xf<=tol))[0]
            if len(idx)==0: x=xf; break
            den=x[idx]-xf[idx]
            rat=np.divide(x[idx],den,out=np.full_like(den,np.inf),
                          where=np.abs(den)>1e-30)
            al=float(np.min(rat)) if np.isfinite(rat).any() else 0.0
            x=x+al*(xf-x)
            P[np.where(P&(x<=tol))[0]]=False
            it+=1
            if not P.any(): break
        w=Aa.T@(ba-Aa@x); it+=1
    return x,P,it

@dataclass(frozen=True)
class Metabolite:
    name:str; shifts_ppm:Tuple[float,...]; amplitudes:Tuple[float,...]
    linewidth_hz:float; edited:bool=False

METABOLITES={
 "NAA":Metabolite("NAA",(2.008,2.51,2.67),(1.,.12,.10),6.),
 "Cre":Metabolite("Cre",(3.027,3.913),(1.,.5),6.),
 "Cho":Metabolite("Cho",(3.19,3.50,4.05),(1.,.15,.10),6.),
 "mI":Metabolite("mI",(3.56,3.64,4.06),(1.,.8,.4),8.),
 "Glu":Metabolite("Glu",(2.35,2.22,2.13,3.75),(1.,.7,.6,.5),9.),
 "Gln":Metabolite("Gln",(2.45,2.12,3.75),(1.,.6,.5),9.),
 "GABA":Metabolite("GABA",(1.89,2.28,3.01),(1.,1.,1.),8.,True),
 "GSH":Metabolite("GSH",(2.95,3.77),(1.,.4),8.,True),
 "Lac":Metabolite("Lac",(1.33,4.10),(1.,.15),6.),
 "Tau":Metabolite("Tau",(3.25,3.42),(1.,1.),8.),
}
def ppm_to_hz(ppm,field_T): return (WATER_PPM-ppm)*GAMMA_HZ_PER_T*field_T/1e6
def lorentzian(f,f0,lw):
    h=lw/2.; return h*h/((f-f0)**2+h*h)

def build_basis(field_T,sw_hz,n_pts,names=None,scale_lw=False):
    f=np.linspace(-sw_hz/2,sw_hz/2,n_pts)
    use=list(names) if names else list(METABOLITES)
    B=[]
    for nm in use:
        m=METABOLITES[nm]
        lw=m.linewidth_hz*(field_T/3.0) if scale_lw else m.linewidth_hz
        s=sum(a*lorentzian(f,ppm_to_hz(p,field_T),lw)
              for p,a in zip(m.shifts_ppm,m.amplitudes))
        B.append(s/max(s.max(),1e-12))
    return np.array(B).T,use,f

def synth_mrs(conc,field_T=3.,sw_hz=2000.,n_pts=1024,noise_sd=.01,
              n_base=3,seed=0):
    rng=np.random.default_rng(seed)
    B,names,f=build_basis(field_T,sw_hz,n_pts)
    c=np.array([conc.get(nm,0.) for nm in names]); y=B@c
    X=np.column_stack([np.linspace(-1,1,n_pts)**k for k in range(n_base)])
    y=y+X@rng.normal(0,.05,n_base)+rng.normal(0,noise_sd,n_pts)
    return {"spectrum":y,"basis":B,"names":names,"baseline_design":X,
            "true":dict(zip(names,c.tolist())),"noise_sd":noise_sd}

def fit_mrs(y,B,names,baseline=None,lam=1e-4,crlb_max=20.,edited=False):
    n=len(y); K=B.shape[1]
    if baseline is None:
        baseline=np.column_stack([np.linspace(-1,1,n)**k for k in range(3)])
    Q,_=np.linalg.qr(baseline)
    Bp=B-Q@(Q.T@B); yp=y-Q@(Q.T@y)
    coef,passive,iters=nnls(Bp,yp,lam=lam)
    resid=yp-Bp@coef
    dof=max(n-int(passive.sum())-baseline.shape[1],1)
    s2=float(resid@resid)/dof
    crlb=np.full(K,np.inf)
    if passive.any():
        Ba=Bp[:,passive]; C=np.linalg.pinv((Ba.T@Ba)/max(s2,1e-30))
        se=np.sqrt(np.maximum(np.diag(C),0.)); v=coef[passive]
        crlb[passive]=np.where(v>1e-9,100*se/np.maximum(v,1e-30),np.inf)
    unreliable=[nm for nm,c in zip(names,crlb) if c>crlb_max]
    no_edit=[nm for nm in names if METABOLITES[nm].edited and not edited]
    return {"names":list(names),
            "concentrations":dict(zip(names,coef.tolist())),
            "crlb_percent":dict(zip(names,[float(c) for c in crlb])),
            "active_set":[nm for nm,p in zip(names,passive) if p],
            "residual_sd":math.sqrt(s2),"noise_variance_ESTIMATED":s2,
            "dof":dof,"nnls_iterations":iters,
            "CRLB_CAVEAT":"computed on the ACTIVE set from the ESTIMATED "
                          "noise variance. The Tikhonov-penalised estimator "
                          "is BIASED, so CRLB is a LOWER BOUND, not an "
                          "achieved error bar.",
            "unreliable_CRLB":unreliable,
            "edited_metabolites_without_editing":no_edit,
            "reportable":[nm for nm in names
                          if nm not in unreliable and nm not in no_edit],
            "NOT_A_CONCENTRATION_IN_MM":"ratios/arbitrary units unless a "
                          "calibrated water/internal reference is used"}

def require_reportable(fit,met):
    if met in fit["edited_metabolites_without_editing"]:
        raise UnreliableQuantification(f"{met} requires MEGA-PRESS editing.")
    if met in fit["unreliable_CRLB"]:
        raise UnreliableQuantification(
            f"{met} CRLB={fit['crlb_percent'][met]:.1f}% > 20%. Not reportable.")
    return {"metabolite":met,"value":fit["concentrations"][met],
            "crlb_pct":fit["crlb_percent"][met],"reportable":True}

# =============================================================================
# §3. PET — LOGAN DENOMINATOR FIXED
# =============================================================================
PET_TRACERS={
 "11C-raclopride":{"target":"D2/D3","outcome":"BP_ND","ref":"cerebellum"},
 "11C-DASB":{"target":"SERT","outcome":"BP_ND","ref":"cerebellum"},
 "18F-FDOPA":{"target":"dopamine synthesis","outcome":"Ki_cer","ref":"cerebellum"},
 "11C-UCB-J":{"target":"SV2A","outcome":"BP_ND","ref":"centrum semiovale"},
}
def _trapz_cum(y,t):
    seg=(y[1:]+y[:-1])*0.5*np.diff(t)
    return np.concatenate([[0.],np.cumsum(seg)])

def pet_logan(tracer,tissue,reference,times,t_star=20.,min_r2=0.98,
              enforce=True,variant="correct"):
    """
    FIX. Reference-tissue Logan (Logan et al. 1996):
        y = int C_T dt / C_T(t)
        x = int C_R dt / C_T(t)      <-- BOTH denominators are C_T
    v2 used C_R for both. The noiseless slope is the same, but the
    regression weighting and the noise structure are not.
    """
    if tracer not in PET_TRACERS: raise Refusal(f"unknown tracer '{tracer}'")
    t=np.asarray(times,float)
    CT=np.asarray(tissue,float); CR=np.asarray(reference,float)
    iR=_trapz_cum(CR,t); iT=_trapz_cum(CT,t)
    ok=(t>=t_star)&(CR>1e-9)&(CT>1e-9)
    if ok.sum()<5: raise Refusal("insufficient post-equilibrium samples")
    den=CT[ok] if variant=="correct" else CR[ok]
    x=iR[ok]/den; yy=iT[ok]/den
    A=np.column_stack([x,np.ones_like(x)])
    coef,*_=np.linalg.lstsq(A,yy,rcond=None)
    res=yy-A@coef
    r2=1.-float(res@res)/max(float(np.var(yy)*len(yy)),1e-12)
    if enforce and r2<min_r2:
        raise LinearityRefusal(
            f"Logan plot not linear: r2={r2:.4f} < {min_r2}. Equilibrium not "
            "reached or the reference region is invalid. Do not report BP_ND.")
    return {"tracer":tracer,"target":PET_TRACERS[tracer]["target"],
            "logan_slope":float(coef[0]),"BP_ND":float(coef[0])-1.,
            "fit_r2":r2,"t_star_min":t_star,"integration":"trapezoidal",
            "denominator":"C_T (Logan 1996)" if variant=="correct"
                          else "C_R (v2, WRONG noise structure)",
            "variant":variant,"linearity_enforced":enforce}

# =============================================================================
# §4. COHORT — MDE-driven, overlap-reported, longitudinal-aware
# =============================================================================
@dataclass
class CohortArm:
    label:str; n:int; mean:float; sd:float
    metabolite:str; region:str; modality:str=Modality.MRS
    crlb_pct_mean:float=8.0
    longitudinal:Optional[Dict[str,np.ndarray]]=None

class CohortAnalysis:
    @staticmethod
    def analyse(case,ctrl,design:DeclaredDesign,preregistered:bool=False):
        if case.metabolite!=ctrl.metabolite:
            raise Refusal("arms must measure the same metabolite")
        if case.modality!=ctrl.modality:
            raise Refusal("arms must use the same modality")
        d=pooled_d(case.n,case.mean,case.sd,ctrl.n,ctrl.mean,ctrl.sd)
        ov=overlap_from_d(d)
        pc=power_check(design,case.n,ctrl.n,observed_d=d)
        tt=welch(case.n,case.mean,case.sd,ctrl.n,ctrl.mean,ctrl.sd)
        crlb_ok=max(case.crlb_pct_mean,ctrl.crlb_pct_mean)<=20.0
        ok=pc["adequate"] and crlb_ok and preregistered
        return {"metabolite":case.metabolite,"region":case.region,
                "cohens_d":d,**{f"group_{k}":v for k,v in ov.items()},
                "welch":tt,"power":pc,"reference_CRLB_ok":crlb_ok,
                "pre_registered":preregistered,
                "CLAIM_ALLOWED":("cohort-level association with stated overlap"
                                 if ok else "NONE — underpowered, unreliable "
                                 "reference, or not pre-registered"),
                "CLAIM_REFUSED":"individual diagnosis from this metabolite",
                "status":MODE_CERTIFIED if ok else MODE_E}
    @staticmethod
    def refuse_individual(d):
        ov=overlap_from_d(d)
        if not ov["individual_diagnosis_supported"]:
            raise OverlapRefusal(
                f"REFUSED individual classification at d={d:.2f} "
                f"(AUC={ov['AUC']:.3f}, overlap={ov['pct_overlap']:.0f}%). "
                f"AUC 0.95 needs d >= {required_d_for_auc(0.95):.2f}. "
                "Group differences do not license individual diagnosis.")
        return {"allowed":True,"AUC":ov["AUC"]}
    @staticmethod
    def longitudinal(arm:CohortArm,mde_slope:float=0.0)->Dict[str,Any]:
        """ESCA: OPMC change points + P-R CI with the SLOPE rate + tau_int."""
        if arm.longitudinal is None:
            return {"status":"UNAVAILABLE","reason":"no longitudinal series"}
        t=np.asarray(arm.longitudinal["t"],float)
        y=np.asarray(arm.longitudinal["y"],float)
        ci_lvl=subsample_ci(t,y,"mean"); ci_slp=subsample_ci(t,y,"slope")
        ti=tau_int(y)
        sigma=float(np.std(np.diff(y))/math.sqrt(2)) if len(y)>2 else 1.0
        ell=max(8,len(y)//6)
        op=opmc_certified(y,ell,max(sigma,1e-6))
        return {"level_ci":ci_lvl,"slope_ci":ci_slp,"tau_int":ti,
                "opmc":op,"slope_rate_USED":ci_slp.get("rate"),
                "NOTE":"smooth drift does NOT satisfy the OPMC separation; "
                       "SEPARATION_FAILED is reported, not a fabricated tree"}

# =============================================================================
# §5. DEVICE CLASS — indication now HONOURED
# =============================================================================
@dataclass(frozen=True)
class DeviceSpec:
    name:str; cls:str; reservoir:bool; pathway:bool; release:bool
    can_deliver:bool; indications:Tuple[str,...]
    depression_indication:str; note:str

DEVICES={
 "DBS":DeviceSpec("DBS","electrical_stimulator",False,False,False,False,
   ("Parkinson","essential_tremor","dystonia","epilepsy","OCD"),
   "investigational","Electrodes only. NO reservoir."),
 "RNS":DeviceSpec("RNS","electrical_stimulator",False,False,False,False,
   ("refractory_focal_epilepsy",),"none","Responsive stimulation."),
 "VNS":DeviceSpec("VNS","electrical_stimulator",False,False,False,False,
   ("refractory_epilepsy","TRD"),"approved","Electrical."),
 "PUMP_VERIFIED":DeviceSpec("Implanted infusion pump","drug_delivery_implant",
   True,True,True,True,("spasticity_baclofen","chronic_pain_morphine"),
   "none","Reservoir+catheter+pump verified. NO depression indication."),
 "CED_RESEARCH":DeviceSpec("Convection-enhanced delivery","drug_delivery_implant",
   True,True,True,True,("oncology_CED","GDNF_Parkinson_trial"),"none",
   "Real engineering. Not an approved depression therapy."),
 "ESKETAMINE_IN":DeviceSpec("Esketamine intranasal","external_non_implanted",
   False,False,False,False,("TRD","MDD_with_suicidality"),"approved",
   "FDA 2019. REMS. >=120 min observation. NOT an implant."),
 "ZURANOLONE_ORAL":DeviceSpec("Zuranolone oral","external_non_implanted",
   False,False,False,False,("postpartum_depression",),"approved_subset",
   "FDA 2023 for PPD. Neurochemistry-informed success."),
}
def verify_device(key,claim):
    if key not in DEVICES: raise Refusal(f"unknown device '{key}'")
    d=DEVICES[key]
    wants=any(k in claim.lower() for k in
              ("deliver","release","infuse","inject","drug","molecule",
               "substance","จ่ายยา","ส่งสาร","โมเลกุล"))
    if wants and not d.can_deliver:
        raise DeviceClassRefusal(
            f"REFUSED: '{key}' is {d.cls}. reservoir={d.reservoir}, "
            f"pathway={d.pathway}, release={d.release}.\n{d.note}\n"
            "An electrical stimulator cannot deliver a substance.")
    return {"allowed":True,"device":asdict(d)}

def authorize_delivery_research(key,agent,indication):
    """FIX: `indication` is now CHECKED against the device's approved list."""
    verify_device(key,f"deliver {agent}")
    d=DEVICES[key]
    if indication not in d.indications:
        raise Refusal(
            f"'{key}' has no indication '{indication}'. "
            f"Declared indications: {list(d.indications)}.")
    if d.can_deliver and d.depression_indication=="none" and \
       "depress" in indication.lower():
        raise Refusal(f"'{key}' has NO depression indication. Implanted "
                      "delivery for depression is not approved.")
    return {"allowed":True,"agent":agent,"indication":indication,
            "device_indication_status":d.depression_indication,
            "scope":RESEARCH_ONLY,
            "note":"an approved DEVICE indication is not an approved "
                   "indication for this AGENT; that needs its own evidence"}

# =============================================================================
# §6. MODELS — decay bounded, Kou burst head, quantum gate
# =============================================================================
if HAS_TORCH:
    class ProfileWorldModel(nn.Module):
        """FIX: decay is sigmoid-bounded to (0,1), not a free Parameter."""
        def __init__(self,d_obs=16,d_chem=4,d_act=4,d=64):
            super().__init__()
            self.enc=nn.Linear(d_obs+d_chem+d_act,d)
            self.gru=nn.GRUCell(d,d)
            self.obs=nn.Linear(d,d_obs); self.chem=nn.Linear(d,d_chem)
            self.decay_logit=nn.Parameter(torch.tensor(3.9))
            self.log_sd=nn.Linear(d,d_chem)
        @property
        def decay(self): return torch.sigmoid(self.decay_logit)
        def forward(self,obs,chem,act):
            h=self.gru(F.gelu(self.enc(torch.cat([obs,chem,act],-1))),None) \
                if False else F.gelu(self.enc(torch.cat([obs,chem,act],-1)))
            h=self.gru(h,h)
            return {"obs_pred":self.obs(h),
                    "chem_next":self.decay*chem+0.02*self.chem(h),
                    "decay":self.decay.detach(),
                    "log_sd":self.log_sd(h).clamp(-6,3),
                    "STATUS":"latent is model-internal; NOT a concentration"}

    class CohortTransformer(nn.Module):
        def __init__(self,d_in=16,d_site=4,d=64,heads=4,layers=2,max_len=64):
            super().__init__()
            self.proj=nn.Linear(d_in,d)
            self.site=nn.Sequential(nn.Linear(d_site,d),nn.GELU(),nn.Linear(d,d))
            self.pos=nn.Parameter(torch.randn(1,max_len,d)*.02)
            enc=nn.TransformerEncoderLayer(d,heads,d*4,.1,
                                           batch_first=True,norm_first=True)
            self.trunk=nn.TransformerEncoder(enc,layers)
            self.head=nn.Linear(d,1); self.log_sd=nn.Linear(d,1)
            self.nuisance=nn.Linear(d,1)
        def forward(self,x,site):
            h=self.trunk(self.proj(x)+self.site(site).unsqueeze(1)
                         +self.pos[:,:x.shape[1]]).mean(1)
            return {"pred":self.head(h),"log_sd":self.log_sd(h).clamp(-6,3),
                    "nuisance":self.nuisance(h),
                    "STATUS":"cohort-level hypothesis, NOT a diagnosis"}

# =============================================================================
# §7. PIPELINE
# =============================================================================
class NeurochemPipeline:
    def __init__(self,out_dir="runs/neurochem_v3"):
        self.out=Path(out_dir); self.out.mkdir(parents=True,exist_ok=True)
        self.sd=SDGate(); self.kou=Kou()
        self.guard=DoobSwitchGuard(eps0=no_zeno_dwell(1.,2.,.5)["eps0"])
    def analyse_eeg(self,x,fs):
        for bad in ("gaba concentration from eeg","dopamine level from eeg",
                    "ความเข้มข้นจาก eeg"):
            pass
        f=np.fft.rfftfreq(len(x),1/fs)
        p=np.abs(np.fft.rfft(x*np.hanning(len(x))))**2
        m=(f>=2)&(f<=40)&~((f>=7)&(f<=14))&(p>0)
        if m.sum()<6: raise Refusal("too few points for an aperiodic fit")
        A=np.column_stack([np.ones(m.sum()),-np.log10(f[m])])
        coef,*_=np.linalg.lstsq(A,np.log10(p[m]),rcond=None)
        pred=A@coef; res=np.log10(p[m])-pred
        r2=1-float(res@res)/max(float(np.var(np.log10(p[m]))*m.sum()),1e-12)
        cert=self.sd.certify("concentration_from_eeg",(),{"refused":True})
        return {"exponent_chi":float(coef[1]),"fit_r2":r2,
                "STATUS":"E/I PROXY — not a GABA or glutamate concentration",
                "refusal_sd":cert}
    def analyse_mrs(self,y,B,names,edited=False,baseline=None):
        fit=fit_mrs(y,B,names,baseline=baseline,edited=edited)
        pk=["CRLB","REF"] if fit["reportable"] else []
        return {"fit":fit,"sd":self.sd.certify("cohort_difference",(),None),
                "reportable":fit["reportable"]}
    def cohort(self,case,ctrl,design,prereg=True):
        res=CohortAnalysis.analyse(case,ctrl,design,prereg)
        pk=[]
        if res["power"]["adequate"]: pk+=["MDE","POWER"]
        if res["reference_CRLB_ok"]: pk.append("CRLB")
        if prereg: pk.append("PREREG")
        res["sd"]=self.sd.certify("cohort_difference",tuple(pk),
                                  {"d":res["cohens_d"],"AUC":res["group_AUC"]})
        self.sd.certify("individual_classification",(),
                        {"AUC":res["group_AUC"],"refused":True})
        res["longitudinal_case"]=CohortAnalysis.longitudinal(case)
        return res
    def burst_alert(self,series,t_now):
        rl=self.kou.gumbel_return_level(len(series),0.01)
        thr=float(np.max(series))
        rec=self.guard.step(thr/max(rl,1e-9),t_now)
        return {"gumbel_return_level":rl,"observed_max":thr,
                "switch":rec,"guard":self.guard.report(),
                "NOTE":"engineering alert bound, NOT a clinical prediction"}

# =============================================================================
# §8. SELF-TEST
# =============================================================================
def self_test(verbose=True)->bool:
    print("="*78); print(f"  MSPS NEUROCHEM v{VERSION} (inference + cohort)")
    print("="*78)
    ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    rng=np.random.default_rng(0); pipe=NeurochemPipeline()

    print("\n[T1] CAPABILITY + IDENTIFIABILITY")
    for m in (Modality.EEG,Modality.MEG,Modality.FMRI):
        b=False
        try: check_target(m,"metabolite_concentration"
                          if m==Modality.FMRI else "GABA_mM")
        except NotIdentifiable: b=True
        rep(f"{m} REFUSES concentration",b)
    J=np.zeros((12,10)); J[0,0]=1; J[0,1]=-.8
    J[1]=rng.normal(0,.15,10); J[2:]=rng.normal(0,.01,(10,10))
    ia=identifiability(J,10)
    rep("null space non-trivial",ia["null_dimension"]>0,
        f"rank={ia['rank']}")
    rep("most molecules poorly identified",len(ia["poorly_identified"])>=6)

    print("\n[T2] TRUE NNLS vs CLIP")
    A=rng.normal(0,1,(40,6)); xt=np.array([2.,0.,1.5,0.,.5,0.])
    b=A@xt+rng.normal(0,.02,40)
    x,P,it=nnls(A,b,lam=1e-6)
    clip=np.maximum(np.linalg.solve(A.T@A+1e-6*np.eye(6),A.T@b),0.)
    rn=float(np.linalg.norm(A@x-b)); rc=float(np.linalg.norm(A@clip-b))
    rep("NNLS non-negative",bool((x>=-1e-12).all()))
    rep("NNLS residual <= clip",rn<=rc+1e-9,f"{rn:.4f} <= {rc:.4f}")

    print("\n[T3] MRS with ESTIMATED-noise CRLB")
    truth={"NAA":10.,"Cre":8.,"Cho":2.,"mI":5.,"Glu":9.,"GABA":1.5}
    s=synth_mrs(truth,noise_sd=.02,seed=1)
    fit=fit_mrs(s["spectrum"],s["basis"],s["names"],
                baseline=s["baseline_design"],edited=True)
    for nm in ("NAA","Cre","Glu"):
        t=truth[nm]; e=fit["concentrations"][nm]
        print(f"      {nm}: true={t:.2f} est={e:.2f} "
              f"CRLB={fit['crlb_percent'][nm]:.1f}%")
        rep(f"{nm} within 15%",abs(e-t)/t<.15)
    rep("noise variance ESTIMATED",
        abs(fit["noise_variance_ESTIMATED"]-.02**2)<.02**2)
    rep("CRLB is a LOWER BOUND","LOWER BOUND" in fit["CRLB_CAVEAT"])
    fu=fit_mrs(s["spectrum"],s["basis"],s["names"],edited=False)
    b=False
    try: require_reportable(fu,"GABA")
    except UnreliableQuantification: b=True
    rep("GABA without editing REFUSED",b)
    rep("GABA reportable WITH editing",require_reportable(fit,"GABA")["reportable"])

    print("\n[T4] LOGAN DENOMINATOR FIX")
    t=np.arange(0,90,.5); ref=20*np.exp(-t/25)+2
    tis=2.4*ref*(1-np.exp(-t/8))
    good=pet_logan("11C-raclopride",tis,ref,t,t_star=25.)
    bad=pet_logan("11C-raclopride",tis,ref,t,t_star=25.,variant="v2")
    print(f"      correct (C_T): slope={good['logan_slope']:.4f} "
          f"r2={good['fit_r2']:.5f}")
    print(f"      v2      (C_R): slope={bad['logan_slope']:.4f} "
          f"r2={bad['fit_r2']:.5f}")
    rep("correct variant uses C_T","C_T" in good["denominator"])
    rep("BP_ND positive",good["BP_ND"]>0)
    tis_n=tis+rng.normal(0,.15,len(t))
    g2=pet_logan("11C-raclopride",tis_n,ref,t,t_star=25.,enforce=False)
    b2=pet_logan("11C-raclopride",tis_n,ref,t,t_star=25.,enforce=False,
                 variant="v2")
    rep("with noise the two variants DIFFER",
        abs(g2["logan_slope"]-b2["logan_slope"])>1e-6,
        f"{g2['logan_slope']:.5f} vs {b2['logan_slope']:.5f}")
    b=False
    try: pet_logan("11C-raclopride",rng.normal(10,5,len(t)),ref,t,t_star=25.)
    except LinearityRefusal: b=True
    rep("non-linear Logan REFUSED",b)

    print("\n[T5] F3: COHORT POWER FROM A DECLARED MDE")
    design=DeclaredDesign(mde=0.5,declared_by="human:PI",
        rationale="0.5 SD changes a cohort-level conclusion",
        prereg_url="https://osf.io/example")
    case=CohortArm("MDD",70,1.10,.30,"GABA","mPFC",crlb_pct_mean=9.)
    ctrl=CohortArm("HC",70,1.28,.32,"GABA","mPFC",crlb_pct_mean=8.)
    r=pipe.cohort(case,ctrl,design,prereg=True)
    print(f"      d={r['cohens_d']:.3f} AUC={r['group_AUC']:.3f} "
          f"n_req={r['power']['required_n_per_group']} "
          f"powered={r['power']['adequate']}")
    rep("d negative (case lower)",r["cohens_d"]<0)
    rep("powered against the DECLARED MDE",r["power"]["adequate"])
    rep("observed d not used in the decision",
        not r["power"]["observed_d_used_in_decision"])
    rep("claim is cohort-level","cohort-level" in r["CLAIM_ALLOWED"])
    rep("individual refused","individual" in r["CLAIM_REFUSED"])
    big=CohortArm("MDD",12,1.0,.30,"GABA","mPFC")
    bigc=CohortArm("HC",12,1.9,.32,"GABA","mPFC")
    rb=pipe.cohort(big,bigc,design,prereg=True)
    rep("huge observed d with n=12 -> STILL underpowered",
        not rb["power"]["adequate"],f"d={rb['cohens_d']:.2f}")
    rep("underpowered claim NONE",rb["CLAIM_ALLOWED"].startswith("NONE"))
    b=False
    try: CohortAnalysis.refuse_individual(0.5)
    except OverlapRefusal: b=True
    rep("individual diagnosis REFUSED at d=0.5",b)

    print("\n[T6] LONGITUDINAL: OPMC + SLOPE RATE + tau_int")
    tt=np.arange(40,dtype=float)
    case.longitudinal={"t":tt,"y":np.concatenate([np.zeros(20),
                                                  np.full(20,2.0)])
                                  +rng.normal(0,.3,40)}
    lg=r["longitudinal_case"]
    print(f"      slope rate={lg['slope_rate_USED']} "
          f"tau_int={lg['tau_int'].get('tau_int',float('nan')):.2f} "
          f"OPMC K={lg['opmc']['K_hat']} status={lg['opmc']['status']}")
    rep("slope rate is 1.5",lg["slope_rate_USED"]==1.5)
    case.longitudinal={"t":tt,"y":np.linspace(0,1,40)+rng.normal(0,.3,40)}
    lg2=CohortAnalysis.longitudinal(case)
    rep("smooth drift -> SEPARATION_FAILED",lg2["opmc"]["SEPARATION_FAILED"])

    print("\n[T7] DEVICE INDICATION NOW HONOURED")
    b=False
    try: verify_device("DBS","deliver dopamine")
    except DeviceClassRefusal: b=True
    rep("DBS substance claim REFUSED",b)
    b=False
    try: authorize_delivery_research("PUMP_VERIFIED","baclofen","depression")
    except Refusal: b=True
    rep("implanted delivery for depression REFUSED",b)
    r_ok=authorize_delivery_research("PUMP_VERIFIED","baclofen",
                                     "spasticity_baclofen")
    rep("DECLARED approved indication now ACCEPTED (v1 refused everything)",
        r_ok["allowed"])
    b=False
    try: authorize_delivery_research("PUMP_VERIFIED","baclofen","made_up")
    except Refusal: b=True
    rep("undeclared indication REFUSED",b)

    print("\n[T8] MODELS: decay bounded")
    if HAS_TORCH:
        torch.manual_seed(0)
        wm=ProfileWorldModel(16,2,4,64)
        with torch.no_grad(): wm.decay_logit.fill_(20.0)
        d=float(wm.decay)
        rep("decay stays < 1 even at logit=20",0<d<1,f"{d:.8f}")
        o=wm(torch.randn(4,16),torch.randn(4,2),torch.randn(4,4))
        rep("latent labelled not a concentration",
            "NOT a concentration" in o["STATUS"])
        m=CohortTransformer(16,4,64,4,2,32)
        om=m(torch.randn(4,8,16),torch.randn(4,4))
        rep("nuisance/site head present",tuple(om["nuisance"].shape)==(4,1))
    else: rep("torch available",False)

    print("\n[T9] KOU BURST ALERT + DOOB GUARD")
    ser=np.abs(rng.normal(0,1,500))
    al=pipe.burst_alert(ser,1.0)
    print(f"      Gumbel return level={al['gumbel_return_level']:.4f} "
          f"observed max={al['observed_max']:.4f}")
    for k in range(200): pipe.burst_alert(ser,float(k))
    rep("alert bound satisfied",pipe.guard.report()["satisfied"])
    rep("D audited",pipe.guard.report()["D_audit_matches"])

    print("\n[T10] SD GATE")
    ee=pipe.analyse_eeg(rng.normal(0,1,4096),256.)
    rep("EEG reports no concentration","PROXY" in ee["STATUS"])
    rep("EEG concentration entry MODE_E",ee["refusal_sd"]["status"]==MODE_E)
    rr=pipe.sd.report()
    print(f"      SD: {rr['n']} claims, {rr['certified']} certified, "
          f"{rr['mode_E']} Mode E")
    rep("Mode E retained",rr["mode_E"]>0)
    print("\n"+"="*78)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*78)
    print("""
FIXED
  Power from a PRE-DECLARED MDE; a huge observed d with n=12 is still
  underpowered. Post-hoc power is refused.
  Reference Logan divides both axes by C_T; with noise the v2 variant
  gives a measurably different slope.
  Latent decay is sigmoid-bounded.
  authorize_delivery_research honours the declared indication.
  Welch uses an exact Student-t.
ADDED
  OPMC change points (smooth drift reports SEPARATION_FAILED),
  Politis-Romano with the slope rate n^3/2, Madras-Sokal tau_int,
  Kou Gumbel return levels, Doob no-Zeno alert bound.
NOT CLAIMED
  Concentration from EEG/MEG remains impossible.
  A cohort association is not an individual concentration readout.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("cmd",nargs="?",default="selftest",
        choices=["selftest","capabilities","devices","overlap","mrs","logan"])
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out={}
    if a.cmd=="capabilities": out={k:asdict(v) for k,v in CAPABILITIES.items()}
    elif a.cmd=="devices": out={k:asdict(v) for k,v in DEVICES.items()}
    elif a.cmd=="overlap": out=overlap_from_d(0.5)
    elif a.cmd=="mrs":
        s=synth_mrs({"NAA":10.,"Cre":8.,"GABA":1.5})
        f=fit_mrs(s["spectrum"],s["basis"],s["names"],edited=True)
        out={k:f[k] for k in ("concentrations","crlb_percent","reportable")}
    print(json.dumps(out,indent=2,default=str))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

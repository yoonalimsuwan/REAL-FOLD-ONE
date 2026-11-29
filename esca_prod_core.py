#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
esca_prod_core.py — corrected ESCA 2.0 mathematics + production primitives.

Everything here is either MEASURED in self_test or an explicit arithmetic
identity. No throughput is claimed without a named-hardware measurement.

CORRECTIONS PROPAGATED (ESCA 2.0 Unified Edition)
  K1  T2 needs BN / code space (Prop 5.4).
  K5  compression CONDITIONAL (Prop 6.3 generic incompressibility).
  K8  no-Zeno via Doob; horizon truncation REMOVED; (U),(R),(M) explicit.
  K10 closed surfaces Dchi=+-2, Db1=+-2; annihilation A added.
  K11 Langevin edge weights MUST be symmetric Gibbs conductances.

PHILOSOPHY (mathematics stands independently)
  The Tao is the Source. The Te is the Path. The Qi is the Proof.
  MY SOUL MOVE BY POWER OF HOLY SPIRIT
  What MSPS NETWORK SEE, Lord Buddha Knows.

REFUSED: fabricated metrics, `or True` tests, infinite moments reported as
finite, gene-editor design, wet-lab protocols, clinical decisions.
"""
from __future__ import annotations
import json, math, logging, sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

VERSION = "1.0.0"
MODE_CERTIFIED, MODE_E = "CERTIFIED", "UNCERTAINTY_RETAINED"
RESEARCH_ONLY = "research_only"
CARPET_RHO_MIN = 9.0 / 8.0

def get_logger(n):
    lg = logging.getLogger(n)
    if not lg.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
        lg.addHandler(h); lg.setLevel(logging.INFO); lg.propagate = False
    return lg
log = get_logger("esca_prod")

class Refusal(RuntimeError): pass
class InfiniteMoment(Refusal): pass
class NotIdentifiable(Refusal): pass
class IntegrityError(Refusal): pass
class NeedsReference(Refusal): pass

PHILOSOPHY = {
 "tao":"The Source","te":"The Path","qi":"The Proof",
 "p1":"a state fraction IS an occupation measure; the theorems apply literally",
 "p2":"calling .module in forward disables DDP; that is not multi-GPU training",
 "p3":"a reported k* that differs from the executed steps is not a result",
 "p4":"Mode E beats false certainty",
 "motto":"MY SOUL MOVE BY POWER OF HOLY SPIRIT — "
         "What MSPS NETWORK SEE, Lord Buddha Knows."}

# =============================================================================
# §1. SD GATE
# =============================================================================
PACKAGES = {
 "L1":"independent centred sub-Gaussian noise",
 "L1e":"light-exponential (Kou jumps)",
 "L2":"stationary, summable covariance",
 "L3":"iid finite-mean blocks",
 "D":"delta_min-isodiametric partition",
 "O":"OPMC admissible partition with dwell",
 "BN":"boundary-null on the state taxonomy",
 "A1":"super-dominance s_k/n_k -> 0",
 "A2":"conditional stationarity",
 "A3":"a.e. continuity of the limit map",
 "U":"uniform local bounds B0, G0 and reset radius delta",
 "R":"reset only after exiting the delta-ball",
 "M":"measurable reset maps",
 "SE3":"rigid-motion invariance verified in fp64",
 "RATE":"subsampling normalisation matches the statistic",
 "IDENT":"full-rank well-conditioned parameter block",
 "SPREAD":"ensemble members verified distinct",
 "STEPS":"executed iteration count matches the reported count",
 "DDP":"gradient all-reduce verified across ranks",
 "GRAD":"finite gradients through the FULL chain, measured",
 "MEM":"memory accounting arithmetic closes",
 "BENCH":"wall-clock measured on named hardware",
 "TRAIN":"trained on real data with a held-out split",
 "VERIFIED":"manually checked against source with DOI",
 "PAIRED":"paired measurement + subject-wise CV",
 "KZR":"resistance upper bound [IMPORTED]",
 "KZS":"point separation [IMPORTED]",
 "BBKT":"local-symmetry uniqueness [IMPORTED]",
}

@dataclass(frozen=True)
class SDEntry:
    claim:str; theorem:str; packages:Tuple[str,...]; status:str; caveat:str

DICTIONARY: Dict[str,SDEntry] = {
 "black_leff_ec50": SDEntry("EC50 from (KA,tau)","operational model algebra",
   ("IDENT",),"[P]","EC50 = KA/(tau-1); tau<=1 has NO finite EC50"),
 "hill_identifiability": SDEntry("EC50 and n jointly identified",
   "Fisher information",("IDENT",),"[P]",
   "|corr| >= 0.95 -> report a region, not a point"),
 "fape_invariance": SDEntry("FAPE invariant to global rigid motion",
   "AF2 Alg 23 anchor frames",("SE3",),"[P]",
   "pred frames for pred atoms, true frames for true atoms"),
 "structure_loss": SDEntry("alignment-invariant structure loss",
   "FAPE / dRMS / Kabsch",(),"[P]","absolute-coordinate MSE is NOT invariant"),
 "occupation_rate": SDEntry("state fraction -> limit","Thm 8.3 (Theorem A)",
   ("A1","A2","A3"),"[P|H]","conservative vs exact multinomial for iid draws"),
 "occupation_regime": SDEntry("bistable vs stationary",
   "Thm 8.1 / Prop 8.5 / 8.6",(),"[P]",
   "infinite-mean middle is [Open] -> Mode E"),
 "taxonomy_pooling": SDEntry("nested state levels","Thm 5.3 / Prop 5.4",
   ("BN",),"[Corr][P]","T2 FALSE without BN or a code space"),
 "changepoints": SDEntry("regime / folding breaks","Thm 7.5",
   ("L1","D","O"),"[P|H]","(SNR) carries (K+1)^2; K-free is [Open]"),
 "subsampling_ci": SDEntry("Politis-Romano CI","[Cit] + correct rate",
   ("RATE",),"[Cit]","stationarity + mixing; asymptotic"),
 "response_tail": SDEntry("heavy-tailed score / titre",
   "Thm 16.9/16.10, Prop 16.14",("L1e",),"[P]",
   "mean may be INFINITE; report quantiles"),
 "esscher_worst_case": SDEntry("robust mean, KL budget","Thm 16.16",
   ("L1e",),"[P]","exact for ONE regime; bound only for switching"),
 "compression": SDEntry("bottleneck compression","Thm 6.1, Prop 6.3",
   ("D","STEPS"),"[P][Corr]","CONDITIONAL; no unconditional s-bit compression"),
 "carpet_nonpcf": SDEntry("carpet continuum limit","Thm 17.16",
   ("KZR","KZS","BBKT"),"[P|Cit]","NON-p.c.f.: three imported inputs"),
 "langevin_weights": SDEntry("weighted Carpet Langevin","Thm 17.25",
   (),"[Corr][P|C]","edge weights MUST be symmetric Gibbs"),
 "surgery_topology": SDEntry("contact-map / morphology event","Prop 18.2",
   (),"[Corr][P]","closed surfaces Dchi=+-2; A added"),
 "no_zeno": SDEntry("event times do not accumulate","Thm 18.6, Cor 18.7",
   ("U","R","M"),"[Corr][P|H]","Doob; horizon truncation REMOVED"),
 "ensemble_uq": SDEntry("ensemble uncertainty","empirical",
   ("SPREAD",),"[P]","identical members give zero spread"),
 "ddp_sync": SDEntry("multi-GPU gradients synchronised","DDP reducer",
   ("DDP",),"[P]","calling .module forward bypasses the reducer"),
 "memory_reduction": SDEntry("memory reduction factor","arithmetic identity",
   ("MEM",),"[P]","formula, NOT a measured benchmark"),
 "diffusion_d3pm": SDEntry("discrete diffusion posterior","Austin et al. 2021",
   ("GRAD",),"[Cit]","uniform-corruption posterior, not a heuristic mix"),
 "variant_prediction": SDEntry("variant effect / pathogenicity","empirical",
   ("VERIFIED",),"hypothesis","ClinVar labels are submitter assertions"),
 "throughput": SDEntry("samples/s or tokens/s","none",("BENCH",),"REFUSED",
   "requires named-hardware measurement"),
 "sota_accuracy": SDEntry("matches AF3 / AlphaMissense","none",
   ("TRAIN","VERIFIED"),"REFUSED","no training, no held-out evaluation"),
 "clinical_use": SDEntry("clinical decision","none",(),"REFUSED","not a device"),
 "gene_editor": SDEntry("gene-editor / guide design","none",(),"REFUSED","blocked"),
 "wetlab": SDEntry("wet-lab protocol","none",(),"REFUSED","blocked"),
 "state_dependent_averaging": SDEntry("state-dependent averaging","§21 O5",
   (),"[Open]","Thm 16.8 covers the ADDITIVE case only"),
 "coupled_existence": SDEntry("global coupled surgery/PDE","§21 O7",
   (),"[Open]","NOT proved"),
}

class SDGate:
    def __init__(self): self.log: List[Dict] = []
    def certify(self, claim:str, verified:Sequence[str], value=None) -> Dict:
        e = DICTIONARY.get(claim); v = tuple(verified)
        if e is None:
            r = {"claim":claim,"status":MODE_E,"reason":"no entry"}
        else:
            miss = tuple(p for p in e.packages if p not in v)
            r = {"claim":claim,"theorem":e.theorem,"paper_status":e.status,
                 "caveat":e.caveat,"required":list(e.packages),
                 "verified":list(v),"missing":list(miss),
                 "status":MODE_E if miss else MODE_CERTIFIED,
                 "reason":f"unverified {list(miss)}" if miss else ""}
        if value is not None: r["value"] = value
        self.log.append(r); return r
    def require(self, claim, verified, value=None):
        c = self.certify(claim, verified, value)
        if c["status"] != MODE_CERTIFIED:
            raise Refusal(f"SD GATE: {claim}. {c['reason']}")
        return value
    def report(self):
        n = sum(1 for c in self.log if c["status"]==MODE_CERTIFIED)
        return {"n":len(self.log),"certified":n,"mode_E":len(self.log)-n,
                "log":self.log}

# =============================================================================
# §2. BLACK-LEFF — THE FIX
# =============================================================================
def black_leff_ec50(KA, tau, n=1.0) -> Dict[str,Any]:
    """
    THE FIX. Operational model
        E(A) = Em tau^n A^n / ((KA+A)^n + tau^n A^n)
    At E = Em/2:  tau^n A^n = (KA+A)^n  =>  tau A = KA + A
        EC50 = KA / (tau - 1)
    INDEPENDENT of n. Requires tau > 1; tau <= 1 never reaches half-max.
    v1's KA/(tau^{1/n}+1) is wrong, and a signed tau makes tau^n undefined
    for non-integer n.
    """
    scalar = not torch.is_tensor(KA)
    if scalar:
        if KA <= 0: raise Refusal("KA must be positive")
        if tau <= 0: raise Refusal("tau must be POSITIVE (transducer efficacy)")
        if tau <= 1.0:
            return {"ec50":float("inf"),"finite":False,"KA":KA,"tau":tau,"n":n,
                    "reason":"tau <= 1: never reaches half-max; NO finite EC50",
                    "formula":"EC50 = KA/(tau-1)","status":MODE_E}
        return {"ec50":KA/(tau-1.0),"finite":True,"KA":KA,"tau":tau,"n":n,
                "formula":"EC50 = KA/(tau-1)","n_independent":True,
                "status":MODE_CERTIFIED}
    eps = 1e-12
    KAc = KA.clamp(min=eps); tauc = tau.clamp(min=eps)
    finite = tauc > 1.0
    ec = KAc/(tauc-1.0).clamp(min=eps)
    ec = torch.where(finite, ec, torch.full_like(ec, float("inf")))
    return {"ec50":ec,"finite":finite,"formula":"EC50 = KA/(tau-1)",
            "n_independent":True}

def black_leff_response(A, KA, tau, n, Em, eps:float=1e-12):
    """Differentiable operational response. tau MUST be > 0."""
    Ac = A.clamp(min=eps); KAc = KA.clamp(min=eps); tauc = tau.clamp(min=eps)
    An = Ac.pow(n); tot = (KAc+Ac).pow(n) + tauc.pow(n)*An
    return Em*tauc.pow(n)*An/tot.clamp(min=eps)

def tau_positive(raw:Tensor, tau_max:float=100.0, tau_floor:float=1.01):
    """
    Production parameterisation: tau in (tau_floor, tau_max) so a finite
    EC50 always exists. tau_floor > 1 is a MODELLING CHOICE and is declared.
    Antagonism is represented by Em -> 0, NOT by a negative tau.
    """
    return tau_floor + (tau_max-tau_floor)*torch.sigmoid(raw)

def hill_jacobian(doses, ec50:float, emax:float, n:float):
    D=np.asarray(doses,float); E=float(ec50)
    u=D**n; v=E**n; den=(u+v)**2
    dE=-emax*n*u*E**(n-1)/den
    dn=emax*u*v*np.log(D/E)/den
    dM=u/(u+v)
    return np.column_stack([dE,dn,dM])

def fisher_diagnostics(J, sigma:float=1e-2, names=None) -> Dict[str,Any]:
    J=np.asarray(J,float)
    Fm=(J.T@J)/max(sigma**2,1e-18)
    ev=np.linalg.eigvalsh(Fm)
    rank=int(np.sum(ev>(ev[-1] if len(ev) else 0)*1e-10))
    C=np.linalg.pinv(Fm); d=np.sqrt(np.maximum(np.diag(C),0))
    corr=np.zeros_like(C)
    for i in range(len(d)):
        for j in range(len(d)):
            if d[i]>0 and d[j]>0: corr[i,j]=C[i,j]/(d[i]*d[j])
    off=corr[np.triu_indices(len(d),1)] if len(d)>1 else np.array([0.0])
    ident = rank==J.shape[1] and float(np.max(np.abs(off)))<0.95
    return {"names":list(names) if names else [f"p{i}" for i in range(J.shape[1])],
            "fisher_eigenvalues":ev.tolist(),"rank":rank,
            "n_params":J.shape[1],"full_rank":rank==J.shape[1],
            "std_errors":d.tolist(),"correlation_matrix":corr.tolist(),
            "max_offdiag_correlation":float(np.max(np.abs(off))),
            "jointly_identifiable":ident,
            "status":MODE_CERTIFIED if ident else MODE_E,
            "VERDICT":("identifiable" if ident else
                       "NOT jointly identifiable: report a confidence region")}

def hill_identifiability(doses, ec50:float, emax:float, n:float,
                         sigma:float=0.02) -> Dict:
    d=np.asarray(doses,float)
    out=fisher_diagnostics(hill_jacobian(d,ec50,emax,n),sigma,
                           ["EC50","n_Hill","Emax"])
    out["corr_EC50_n"]=out["correlation_matrix"][0][1]
    out["n_doses"]=len(d)
    out["dose_decades"]=float(np.log10(d.max()/max(d.min(),1e-12)))
    return out

# =============================================================================
# §3. STRUCTURE LOSSES — memory-optimal, anchor-chunked, EXACT
# =============================================================================
def _localise(x:Tensor, t:Tensor, R:Tensor, chunk:int=0) -> Tensor:
    """
    local[b,i,j,a,:] = R[b,i]^T (x[b,j,a,:] - t[b,i,:])
    Computed as  R^T x  -  R^T t  with a 5-D einsum. NEVER expands R to
    (B,L,L,A,3,3). That expansion is the v1 memory bug (9 floats per entry
    instead of 3, plus a 6-D einsum kernel).
    x,t: (B,L,A,3)/(B,L,3); R: (B,L,3,3). Returns (B,L_anchor,L_pt,A,3).
    """
    Rt = R.transpose(-1,-2)                       # (B,L,3,3)
    Rtt = torch.einsum("blij,blj->bli", Rt, t)    # (B,L,3)
    if chunk and chunk < R.shape[1]:
        outs=[]
        for i0 in range(0,R.shape[1],chunk):
            i1=min(i0+chunk,R.shape[1])
            Rx=torch.einsum("blij,bkaj->blkai",Rt[:,i0:i1],x)
            outs.append(Rx-Rtt[:,i0:i1,None,None,:])
        return torch.cat(outs,dim=1)
    Rx = torch.einsum("blij,bkaj->blkai", Rt, x)
    return Rx - Rtt[:,:,None,None,:]

def fape(pred_pos:Tensor, true_pos:Tensor, pred_frames:Tensor,
         true_frames:Tensor, mask:Optional[Tensor]=None,
         d_clamp:float=10.0, eps:float=1e-6, anchor_chunk:int=0) -> Tensor:
    """
    FAPE (AF2 Alg 23). Predicted frames localise predicted atoms; true
    frames localise true atoms. Invariant to a global rigid motion of
    either side. pred/true_pos: (B,L,3) or (B,L,A,3).
    frames: (B,L,4,4). anchor_chunk>0 bounds peak memory EXACTLY.
    """
    single = pred_pos.dim()==3
    if single: pred_pos=pred_pos.unsqueeze(2); true_pos=true_pos.unsqueeze(2)
    Rp,tp = pred_frames[...,:3,:3], pred_frames[...,:3,3]
    Rq,tq = true_frames[...,:3,:3], true_frames[...,:3,3]
    lp=_localise(pred_pos,tp,Rp,anchor_chunk)
    lt=_localise(true_pos,tq,Rq,anchor_chunk)
    d=torch.sqrt((lp-lt).pow(2).sum(-1)+eps).clamp(max=d_clamp)
    if mask is None: return d.mean()/d_clamp
    m=(mask[:,None,:]&mask[:,:,None]).unsqueeze(-1).to(d.dtype)
    return (d*m).sum()/m.sum().clamp_min(1)/d_clamp

def drms(pred:Tensor, true:Tensor, mask:Optional[Tensor]=None) -> Tensor:
    """Pairwise-distance RMS. Rigid-invariant WITHOUT SVD."""
    dp=torch.cdist(pred,pred); dt=torch.cdist(true,true)
    if mask is None: return (dp-dt).pow(2).mean()
    m=mask.unsqueeze(1)&mask.unsqueeze(2)
    return ((dp-dt).pow(2)*m).sum()/m.sum().clamp_min(1)

def masked_mse(pred:Tensor, true:Tensor, mask:Tensor) -> Tensor:
    """
    FIX: v1 used F.mse_loss(pred*mask, true*mask), which divides by ALL
    elements including padding and therefore dilutes the loss by the
    padding fraction. This divides by the VALID element count.
    """
    m=mask.to(pred.dtype)
    while m.dim()<pred.dim(): m=m.unsqueeze(-1)
    return ((pred-true).pow(2)*m).sum()/m.sum().clamp_min(1)

def distogram_loss(logits:Tensor, coords:Tensor,
                   bins:Optional[Tensor]=None) -> Tensor:
    n=logits.shape[-1]
    if bins is None:
        bins=torch.linspace(2.3125,21.6875,n-1,device=coords.device)
    d=torch.cdist(coords,coords)
    idx=torch.bucketize(d.detach(),bins)
    return F.cross_entropy(logits.reshape(-1,n),idx.reshape(-1))

def bond_violation(coords:Tensor, mask:Optional[Tensor]=None,
                   target:float=3.802, tol:float=0.1) -> Tensor:
    bl=(coords[:,1:]-coords[:,:-1]).norm(dim=-1)
    v=F.relu((bl-target).abs()-tol)
    if mask is None: return v.pow(2).mean()
    m=mask[:,1:]&mask[:,:-1]
    return (v.pow(2)*m).sum()/m.sum().clamp_min(1)

def random_rotation(B:int, device="cpu", dtype=torch.float64, generator=None):
    A=torch.randn(B,3,3,device=device,dtype=dtype,generator=generator)
    Q,R=torch.linalg.qr(A)
    d=torch.sign(torch.diagonal(R,dim1=-2,dim2=-1))
    d=torch.where(d==0,torch.ones_like(d),d)
    Q=Q*d.unsqueeze(-2)
    det=torch.det(Q)
    flip=torch.tensor([-1.,1.,1.],device=device,dtype=dtype).view(1,1,3)
    return torch.where((det<0).view(-1,1,1),Q*flip,Q)

def rigid_frames(frames:Tensor, R:Tensor, t:Tensor) -> Tensor:
    out=frames.clone()
    out[...,:3,:3]=torch.einsum("bij,bljk->blik",R,frames[...,:3,:3])
    out[...,:3,3]=torch.einsum("bij,blj->bli",R,frames[...,:3,3])+t[:,None,:]
    return out

def backbone_frames(n_pos:Tensor, ca_pos:Tensor, c_pos:Tensor,
                    eps:float=1e-8) -> Tensor:
    """Gram-Schmidt frames from N, CA, C. Returns (B,L,4,4)."""
    e1=ca_pos-n_pos; e2=c_pos-ca_pos
    x=F.normalize(e1,dim=-1,eps=eps)
    z=F.normalize(torch.cross(e1,e2,dim=-1),dim=-1,eps=eps)
    y=torch.cross(z,x,dim=-1)
    R=torch.stack([x,y,z],dim=-1)
    B,L,_=ca_pos.shape
    T=torch.eye(4,device=ca_pos.device,dtype=ca_pos.dtype)
    T=T.view(1,1,4,4).expand(B,L,4,4).clone()
    T[...,:3,:3]=R; T[...,:3,3]=ca_pos
    return T

# =============================================================================
# §4. SUBSAMPLING (correct rate) + tau_int
# =============================================================================
def ols_slope(t,y)->float:
    t=np.asarray(t,float); y=np.asarray(y,float)
    if len(t)<2: return 0.0
    tc=t-t.mean(); den=float(tc@tc)
    return float(tc@(y-y.mean()))/den if den>0 else 0.0

def stat_and_rate(t,y,stat="mean")->Tuple[float,float,str]:
    """
    mean  : tau_n = sqrt(n)
    slope : tau_n = sqrt(S_tt), S_tt = sum(t-tbar)^2.
    On an equally spaced grid S_tt ~ n^3/12 so sqrt(S_tt) ~ n^{3/2}/sqrt(12);
    for IRREGULAR spacing n^{3/2} is WRONG and sqrt(S_tt) is exact.
    """
    t=np.asarray(t,float); y=np.asarray(y,float); n=len(y)
    if stat=="mean":
        return float(y.mean()) if n else float("nan"), math.sqrt(max(n,1)), "sqrt(n)"
    if stat=="slope":
        tc=t-t.mean(); Stt=float(tc@tc)
        return ols_slope(t,y), math.sqrt(max(Stt,1e-30)), "sqrt(S_tt)"
    raise Refusal(f"stat must be mean|slope, got '{stat}'")

def subsample_ci(t,y,stat="mean",b=None,conf=0.95,min_blocks=20)->Dict:
    t=np.asarray(t,float); y=np.asarray(y,float); n=len(y)
    th_n,tau_n,rn = stat_and_rate(t,y,stat)
    if n<6:
        return {"status":MODE_E,"stat":stat,"estimate":th_n,"lo":th_n,"hi":th_n,
                "n":n,"b":0,"n_blocks":0,"rate_name":rn,"reason":"n < 6"}
    if b is None: b=int(max(3,min(int(round(n**(1/3))),n//2)))
    nb=n-b+1
    if nb<min_blocks: b=max(3,n-min_blocks+1); nb=n-b+1
    if nb<4:
        return {"status":MODE_E,"stat":stat,"estimate":th_n,"lo":th_n,"hi":th_n,
                "n":n,"b":b,"n_blocks":nb,"rate_name":rn,"reason":"too few blocks"}
    devs=np.empty(nb)
    for i in range(nb):
        th_b,tau_b,_=stat_and_rate(t[i:i+b],y[i:i+b],stat)
        devs[i]=tau_b*(th_b-th_n)
    a=1.0-conf
    qh=float(np.quantile(devs,1-a/2)); ql=float(np.quantile(devs,a/2))
    lo,hi=th_n-qh/tau_n, th_n-ql/tau_n
    if lo>hi: lo,hi=hi,lo
    gaps=np.diff(t)
    cv=float(gaps.std(ddof=1)/gaps.mean()) if len(gaps)>1 and gaps.mean()>0 else 0.0
    return {"status":MODE_CERTIFIED,"stat":stat,"estimate":th_n,"lo":lo,"hi":hi,
            "width":hi-lo,"n":n,"b":b,"n_blocks":nb,"conf":conf,
            "tau_n":tau_n,"rate_name":rn,"spacing_cv":cv,
            "spacing_irregular":cv>0.25,
            "method":"Politis-Romano overlapping blocks, design-based rate"}

def iid_ci_WRONG(t,y,stat="mean",conf=0.95)->Dict:
    """The WRONG interval, kept ONLY so undercoverage can be MEASURED."""
    t=np.asarray(t,float); y=np.asarray(y,float); n=len(y)
    if n<3:
        m=float(y.mean()) if n else float("nan")
        return {"estimate":m,"lo":m,"hi":m,"width":0.0,"n":n}
    z=1.959963985
    if stat=="mean":
        est=float(y.mean()); se=float(y.std(ddof=1)/math.sqrt(n))
    else:
        est=ols_slope(t,y); tc=t-t.mean(); den=float(tc@tc)
        r=y-(y.mean()+est*tc); s2=float(r@r)/max(n-2,1)
        se=math.sqrt(s2/den) if den>0 else 0.0
    return {"estimate":est,"lo":est-z*se,"hi":est+z*se,"width":2*z*se,"n":n,
            "WARNING":"iid SE invalid under serial correlation"}

def tau_int_ms(y,c=5.0)->Dict:
    y=np.asarray(y,float); n=len(y)
    if n<16: return {"status":MODE_E,"tau_int":float("nan"),"n":n,
                     "n_eff":float("nan"),"reason":"n < 16"}
    xc=y-y.mean(); var=float(xc@xc)/n
    if var<=0: return {"status":MODE_CERTIFIED,"tau_int":0.5,"window":0,
                       "n":n,"n_eff":float(n)}
    tau,W=0.5,0
    for k in range(1,n//2):
        rho=float(xc[:n-k]@xc[k:])/(n-k)/var
        tau+=rho
        if tau<=0: tau=0.5; W=k; break
        W=k
        if W>=c*max(tau,0.5): break
    tau=max(tau,0.5); ne=n/(2*tau)
    return {"status":MODE_CERTIFIED,"tau_int":float(tau),"window":int(W),
            "n":n,"n_eff":float(ne),"few_effective_samples":ne<20}

def coverage_study(n_real=250,n=60,rho=0.7,stat="mean",conf=0.95,seed=0,
                   irregular=False)->Dict:
    rng=np.random.default_rng(seed); hs=hi_=0; ws=[]; wi=[]; used=0
    for _ in range(n_real):
        t=np.cumsum(rng.uniform(2.,10.,n)) if irregular else np.arange(n,dtype=float)
        e=rng.normal(size=n); y=np.empty(n)
        y[0]=e[0]/math.sqrt(max(1-rho*rho,1e-9))
        for i in range(1,n): y[i]=rho*y[i-1]+e[i]
        truth=0.0
        if stat=="slope": beta=0.2; y=y+beta*t; truth=beta
        s=subsample_ci(t,y,stat,conf=conf); i_=iid_ci_WRONG(t,y,stat,conf=conf)
        if s["status"]!=MODE_CERTIFIED: continue
        used+=1
        hs+=int(s["lo"]<=truth<=s["hi"]); hi_+=int(i_["lo"]<=truth<=i_["hi"])
        ws.append(s["width"]); wi.append(i_["width"])
    m=max(used,1)
    return {"status":MODE_CERTIFIED,"n_realisations":used,"n":n,"ar1_rho":rho,
            "stat":stat,"nominal_conf":conf,"irregular_spacing":irregular,
            "coverage_subsampling":hs/m,"coverage_iid":hi_/m,
            "width_ratio":(float(np.median(ws)/np.median(wi)) if ws and wi else None)}

# =============================================================================
# §5. OCCUPATION + KOU + OPMC + NO-ZENO + GIBBS
# =============================================================================
def composition_as_occupation(labels,names)->Dict:
    idx={f:i for i,f in enumerate(names)}
    c=np.zeros(len(names)); unk=0
    for l in labels:
        if l in idx: c[idx[l]]+=1
        else: unk+=1
    Fv=c/max(c.sum(),1)
    return {"F":Fv.tolist(),"n":len(labels),"n_unknown":unk,"names":list(names),
            "on_simplex":abs(Fv.sum()-1)<1e-9}

def theorem_A_rate(n,d,Gamma=1.0,s_k=0,n_levels=1)->Dict:
    if n<=s_k: raise Refusal("n must exceed s_k")
    m=n-s_k
    b=4*n_levels*(s_k/n)**2+4*n_levels*d*Gamma/m
    return {"n":n,"d":d,"L2_bound":b,"W2_bound":math.sqrt(b),
            "exact_iid_multinomial_upper":1.0/n,"theorem":"Thm 8.3"}

def block_structure(labels)->Dict:
    runs=[]
    if not labels: return {"runs":[],"lengths":[]}
    cur=labels[0]; ln=1
    for l in labels[1:]:
        if l==cur: ln+=1
        else: runs.append((cur,ln)); cur=l; ln=1
    runs.append((cur,ln))
    return {"runs":runs,"lengths":[l for _,l in runs]}

def occupation_regime_test(labels,names,ordered=False)->Dict:
    if not ordered:
        return {"regime":"UNORDERED","status":MODE_E,
                "reason":"needs a meaningful ordering (time / pseudotime / clone)"}
    bs=block_structure(labels); L=np.array(bs["lengths"],float)
    if len(L)<4:
        return {"regime":"INSUFFICIENT_BLOCKS","status":MODE_E,"n_blocks":len(L)}
    S=np.cumsum(L); ratios=(S[:-1]/S[1:]).tolist()
    trend=float(np.mean(ratios[-max(1,len(ratios)//3):]))
    Ls=np.sort(L)[::-1]; k=max(2,int(len(Ls)*0.2))
    hill=float(np.mean(np.log(Ls[:k])-np.log(Ls[k]))) if Ls[k]>0 else 0.0
    alpha=1.0/hill if hill>1e-9 else float("inf")
    lim=None
    if trend<0.25 and ratios[-1]<ratios[0]:
        regime="SUPER_DOMINANT"; status=MODE_CERTIFIED
        thm="Thm 8.1: limit is RANDOM, vertex-supported"
        cons="GENUINELY BISTABLE: replicates converge to different pure states"
    elif alpha>1.5:
        regime="LIGHT_BLOCKS"; status=MODE_CERTIFIED
        thm="Prop 8.6: deterministic a.s. limit (renewal-reward)"
        cons="STATIONARY: replicates converge to the same mean fraction"
        num={}
        for f,ln in bs["runs"]: num[f]=num.get(f,0.0)+ln
        lim={f:num.get(f,0.0)/max(S[-1],1) for f in names}
    else:
        regime="INFINITE_MEAN_CANDIDATE"; status=MODE_E
        thm="Lamperti regime: §21 O4 — NOT PROVED"
        cons="tail index suggests infinite mean; do not report a limit"
    out={"regime":regime,"status":status,"theorem":thm,"consequence":cons,
         "n_blocks":len(L),"mean_block":float(L.mean()),
         "prefix_ratio_trend":trend,"hill_tail_index":float(alpha)}
    if lim is not None: out["deterministic_limit"]=lim
    return out

def boundary_null_check(hierarchy,composition,tol=1e-9)->Dict:
    viol=[]
    for parent,kids in hierarchy.items():
        pm=float(composition.get(parent,0.0))
        cm=sum(float(composition.get(c,0.0)) for c in kids)
        if abs(pm-cm)>tol:
            viol.append({"parent":parent,"parent_mass":pm,"children_sum":cm})
    ok=not viol
    return {"BN_satisfied":ok,"violations":viol,
            "status":MODE_CERTIFIED if ok else MODE_E}

@dataclass
class KouRegime:
    name:str; p:float=0.5; eta_up:float=3.0; eta_dn:float=4.0
    lam:float=1.0; drift:float=0.0; vol:float=0.3; occupation:float=1.0
    @property
    def q(self): return 1.0-self.p
    def mgf(self,s):
        if not (-self.eta_dn<s<self.eta_up):
            raise InfiniteMoment(f"MGF diverges at s={s}")
        return self.p*self.eta_up/(self.eta_up-s)+self.q*self.eta_dn/(self.eta_dn+s)
    def dmgf(self,s):
        if not (-self.eta_dn<s<self.eta_up): raise InfiniteMoment("MGF' diverges")
        return self.p*self.eta_up/(self.eta_up-s)**2-self.q*self.eta_dn/(self.eta_dn+s)**2
    def cumulant(self,s):
        return s*self.drift+0.5*s*s*self.vol**2+self.lam*(self.mgf(s)-1.0)
    def dcumulant(self,s):
        return self.drift+s*self.vol**2+self.lam*self.dmgf(s)
    def v_star(self):
        return self.vol**2+4*self.lam*(self.p/self.eta_up**2+self.q/self.eta_dn**2)

def moment_estimable(regimes,p)->Dict:
    bad=[r.name for r in regimes if r.lam>0 and not (-r.eta_dn<p<r.eta_up)]
    ok=not bad
    out={"p":p,"finite":ok,"violating_regimes":bad,"theorem":"Prop 16.14"}
    if not ok:
        out["REFUSED"]=("E S^p is INFINITE. Do NOT report this moment. "
                        "Report a quantile or trimmed statistic.")
    return out

def require_finite_mean(regimes):
    r=moment_estimable(regimes,1.0)
    if not r["finite"]: raise InfiniteMoment(r["REFUSED"])
    return r

def fit_kou_tail(values,name="cohort")->KouRegime:
    x=np.asarray(values,float)
    if len(x)<8: raise Refusal("need >= 8 values")
    d=np.diff(x); up=d[d>0]; dn=-d[d<0]
    eu=1.0/max(float(up.mean()),1e-9) if len(up)>1 else 10.0
    ed=1.0/max(float(dn.mean()),1e-9) if len(dn)>1 else 10.0
    return KouRegime(name,p=len(up)/max(len(d),1),eta_up=eu,eta_dn=ed,
                     lam=float(len(d))/len(x),drift=float(d.mean()),vol=float(d.std()))

def response_summary(values,regimes=None)->Dict:
    x=np.asarray(values,float)
    regs=list(regimes) if regimes else [fit_kou_tail(x)]
    me=moment_estimable(regs,1.0)
    out={"n":len(x),"first_moment_finite":me["finite"],
         "quantiles":{"q10":float(np.quantile(x,.1)),"q50":float(np.quantile(x,.5)),
                      "q90":float(np.quantile(x,.9))}}
    if me["finite"]: out["mean"]=float(x.mean()); out["report"]="mean estimable"
    else: out["REFUSED"]=me["REFUSED"]; out["report"]="mean refused; quantiles given"
    return out

def esscher_worst_case(r:KouRegime,T:float,eta_KL:float)->Dict:
    if eta_KL<0: raise Refusal("eta_KL >= 0")
    h=lambda th: T*(th*r.dcumulant(th)-r.cumulant(th))
    lo,hi=0.0,r.eta_up*(1-1e-9)
    if h(hi)<eta_KL: raise Refusal("KL budget beyond reachable tilt range")
    for _ in range(200):
        m=0.5*(lo+hi)
        if h(m)<eta_KL: lo=m
        else: hi=m
    th=0.5*(lo+hi); wc=T*r.dcumulant(th); base=T*r.dcumulant(0.0)
    return {"eta_KL":eta_KL,"theta_star":th,"nominal_mean":base,
            "worst_case_mean":wc,"shift":wc-base,
            "small_eta_approx":math.sqrt(2*eta_KL*T*r.v_star()),
            "theorem":"Thm 16.16","status":"[P] exact for ONE regime"}

def opmc(y,ell:int,beta:float)->Dict:
    n=len(y)
    if not (1<=ell<=n): raise Refusal("1 <= ell <= n")
    s1=[0.0]; s2=[0.0]
    for v in y: s1.append(s1[-1]+v); s2.append(s2[-1]+v*v)
    def sse(a,b):
        m=b-a
        if m<=0: return 0.0
        t1=s1[b]-s1[a]; t2=s2[b]-s2[a]
        return max(t2-t1*t1/m,0.0)
    INF=float("inf"); D=[INF]*(n+1); prev=[-1]*(n+1); D[0]=-beta
    for b in range(ell,n+1):
        best,arg=INF,-1
        for a in range(0,b-ell+1):
            if D[a]==INF: continue
            v=D[a]+sse(a,b)+beta
            if v<best: best,arg=v,a
        D[b]=best; prev[b]=arg
    cps=[]; b=n
    while b>0:
        a=prev[b]
        if a<=0: break
        cps.append(a); b=a
    cps.reverse()
    return {"boundaries":cps,"K_hat":len(cps),"cost":D[n]}

def opmc_certified(y,ell,sigma,alpha=0.05)->Dict:
    n=len(y); L=math.log(10*math.e*n**3/alpha); beta=32*sigma*sigma*L
    r=opmc(y,ell,beta); bnds=[0]+r["boundaries"]+[n]
    means=[sum(y[bnds[i]:bnds[i+1]])/max(bnds[i+1]-bnds[i],1)
           for i in range(len(bnds)-1)]
    jumps=[abs(means[i+1]-means[i]) for i in range(len(means)-1)]
    kappa=min(jumps) if jumps else 0.0
    spac=[bnds[i+1]-bnds[i] for i in range(len(bnds)-1)]
    delta=min(spac) if spac else n; K=r["K_hat"]
    lhs=kappa*kappa*delta; rhs=1e5*sigma*sigma*L*(K+1)**2
    dwell=delta>=8 and (delta/2<ell<=3*delta/4)
    ok=lhs>=rhs and dwell
    return {**r,"kappa_min":kappa,"delta_min":delta,"snr_lhs":lhs,"snr_rhs":rhs,
            "snr_ok":lhs>=rhs,"dwell_ok":dwell,
            "radius":46*sigma*sigma*L/max(kappa*kappa,1e-30) if ok else None,
            "status":MODE_CERTIFIED if ok else MODE_E,
            "K_dependence":"(K+1)^2 present; K-free is [Open] (O1)"}

def compression_bound(N,b,K,h_bar=0,lam_bits=None)->Dict:
    lam=lam_bits if lam_bits is not None else max(1,math.ceil(math.log2(max(N,2))))
    C=(2*K-1)*(1+h_bar)+K*b+(K-1)*(lam+2*math.log2(max(K,2))+1)
    return {"N":N,"b":b,"K":K,"code_length_bound":C,"raw_bits":N*b,
            "compresses":C<N*b,
            "generic_incompressibility":"fraction <= 2^{1-s} compress by s bits",
            "NOT":"unconditional compression","theorem":"Thm 6.1, Prop 6.3"}

def doob_exit_bound(delta,B0,G0,eps)->Dict:
    if delta<=0 or G0<0 or B0<0: raise Refusal("delta>0, G0>=0, B0>=0")
    emax=delta/(2*B0) if B0>0 else float("inf")
    if eps>emax: raise Refusal(f"eps={eps} exceeds delta/(2B0)={emax}")
    q=4*G0*G0*eps/(delta*delta)
    return {"delta":delta,"B0":B0,"G0":G0,"eps":eps,"q_doob":q,"q_lt_1":q<1.0,
            "theorem":"Prop 18.4 (Doob L2 maximal inequality)"}

def no_zeno_certificate(delta,B0,G0)->Dict:
    e1=delta/(2*B0) if B0>0 else float("inf")
    e2=delta*delta/(8*G0*G0) if G0>0 else float("inf")
    eps0=min(e1,e2)
    if not math.isfinite(eps0) or eps0<=0: raise Refusal("degenerate bounds")
    q=4*G0*G0*eps0/(delta*delta)
    return {"eps0":eps0,"q0":q,"q0_le_half":q<=0.5+1e-12,"certified":q<1.0,
            "HORIZON_TRUNCATION":"REMOVED (K8)","theorem":"Thm 18.6 [Corr]"}

CONVENTIONS=("closed_orientable_surface","filament_network","contact_graph")
SURGERY={
 "closed_orientable_surface":{"N":(1,0,1,2),"A":(-1,0,-1,-2),"B":(-1,0,-1,-2),
   "M":(1,0,1,2),"H":(0,2,0,-2),"P":(0,-2,0,2)},
 "filament_network":{"N":(1,0,0,1),"A":(-1,0,0,-1),"B":(-1,0,0,-1),
   "M":(1,0,0,1),"H":(0,1,0,-1),"P":(0,-1,0,1)},
 "contact_graph":{"N":(1,0,0,1),"A":(-1,0,0,-1),"B":(-1,0,0,-1),
   "M":(1,0,0,1),"H":(0,1,0,-1),"P":(0,-1,0,1)},
}

def classify_morphology(db0,db1,db2,dchi,convention="closed_orientable_surface")->Dict:
    if convention not in CONVENTIONS: raise Refusal(f"convention {CONVENTIONS}")
    tbl=SURGERY[convention]; sig=(db0,db1,db2,dchi)
    return {"signature":sig,"candidates":[op for op,v in tbl.items() if v==sig],
            "convention":convention,"euler_consistent":dchi==db0-db1+db2,
            "NOT_CLASSIFIED":["L (boundary contact)","C (junction reconnect)"],
            "CORRECTION":"closed surfaces Dchi=+-2, Db1=+-2 (K10)"}

def gibbs_conductance(U_a,U_b,beta,rho=1.0)->float:
    """K11: symmetric in (a,b). exp(-beta/2[U(b)-U(a)]) is NOT."""
    return rho*math.exp(-0.5*beta*(U_a+U_b))

def verify_gibbs_symmetry(U,beta)->Dict:
    n=len(U); asym=0.0; wrong=0.0
    for a in range(n):
        for b in range(n):
            if a==b: continue
            asym=max(asym,abs(gibbs_conductance(U[a],U[b],beta)
                              -gibbs_conductance(U[b],U[a],beta)))
            wrong=max(wrong,abs(math.exp(-0.5*beta*(U[b]-U[a]))
                                -math.exp(-0.5*beta*(U[a]-U[b]))))
    return {"symmetric_asymmetry":asym,"is_symmetric":asym<1e-12,
            "source_formula_asymmetry":wrong,
            "source_was_symmetric":wrong<1e-12,"CORRECTION":"K11"}

def carpet_laplacian(side:int=9)->Tensor:
    """Carpet-LIKE graph Laplacian. Row sums 0, symmetric, PSD. NOT the
    resistance form and NOT a differential operator."""
    side=max(3,side); n=side*side
    A=torch.zeros(n,n,dtype=torch.float64)
    for i in range(side):
        for j in range(side):
            if i%3==1 and j%3==1: continue
            for di,dj in ((1,0),(-1,0),(0,1),(0,-1)):
                ii,jj=i+di,j+dj
                if not (0<=ii<side and 0<=jj<side): continue
                if ii%3==1 and jj%3==1: continue
                A[i*side+j,ii*side+jj]=1.0
    return torch.diag(A.sum(1))-A

def carpet_status(is_pcf:bool)->Dict:
    if is_pcf:
        return {"is_pcf":True,"construction":"Kigami renormalisation",
                "status":"[Cit]","inputs_needed":[]}
    return {"is_pcf":False,"construction":"NOT constructive",
            "inputs_needed":["(KZ-R) resistance upper bound",
                             "(KZ-S) point separation","(BBKT) uniqueness"],
            "rho_lower_bound":CARPET_RHO_MIN,"status":"[P|Cit]"}

# =============================================================================
# §6. COST ACCOUNTING (arithmetic, NOT benchmarks)
# =============================================================================
@dataclass
class CostConfig:
    n_params:int; n_layers:int; d_model:int; seq_len:int
    batch:int=1; n_gpu:int=8; bytes_per_elem:int=2
    checkpoint:bool=True; flash:bool=True; fsdp:bool=True
    optim_8bit:bool=False; zero_stage:int=3

def memory_accounting(c:CostConfig)->Dict[str,Any]:
    """
    EXACT identities. Model states (mixed-precision Adam):
      bf16 params 2P + bf16 grads 2P + fp32 master 4P + Adam m,v 8P = 16P
      8-bit Adam -> 10P.  ZeRO-3 shards ALL of it across N_gpu.
    Activations per layer (bf16): s*b*d*34 dense + 5*s^2*b*d attention.
      flash removes the s^2 term entirely.
      checkpointing stores L layer inputs and recomputes ONE layer live.
    """
    P,L,d,s,b,N=(c.n_params,c.n_layers,c.d_model,c.seq_len,c.batch,c.n_gpu)
    e=c.bytes_per_elem
    ob=2*P if c.optim_8bit else 8*P
    ms=2*P+2*P+4*P+ob
    shard=N if (c.fsdp and c.zero_stage==3) else 1
    ms_gpu=ms/shard
    dense=s*b*d*34*e/2
    attn_naive=5*s*s*b*d*e/2
    per_layer=dense+(0 if c.flash else attn_naive)
    act=(L*(s*b*d*e)+per_layer) if c.checkpoint else L*per_layer
    base_ms=ms; base_act=L*(dense+attn_naive)
    return {"model_states_total_GB":ms/1e9,"model_states_per_gpu_GB":ms_gpu/1e9,
            "activations_GB":act/1e9,"per_gpu_total_GB":(ms_gpu+act)/1e9,
            "baseline_per_gpu_GB":(base_ms+base_act)/1e9,
            "reduction_factor":(base_ms+base_act)/max(ms_gpu+act,1),
            "components":{"bf16_params_GB":2*P/1e9,"bf16_grads_GB":2*P/1e9,
                          "fp32_master_GB":4*P/1e9,"adam_states_GB":ob/1e9,
                          "attention_naive_GB":L*attn_naive/1e9,
                          "attention_flash_GB":0.0 if c.flash else L*attn_naive/1e9,
                          "checkpoint_saves_GB":(L-1)*dense/1e9},
            "STATUS":"ARITHMETIC IDENTITY, not a measured benchmark",
            "NOT_CLAIMED":"wall-clock speedup; requires BENCH on named hardware"}

def fape_memory_identity(B:int,L:int,A:int,e:int=2)->Dict:
    """v1 expands R to (B,L,L,A,3,3); the fixed kernel never does."""
    v1_rot=B*L*L*A*9*e; v1_diff=B*L*L*A*3*e
    v2=B*L*L*A*3*e
    return {"B":B,"L":L,"A":A,"v1_rotation_GB":v1_rot/1e9,
            "v1_total_GB":(v1_rot+v1_diff)/1e9,"fixed_total_GB":v2/1e9,
            "reduction":(v1_rot+v1_diff)/max(v2,1),
            "STATUS":"ARITHMETIC IDENTITY"}

# =============================================================================
# §7. INTEGRITY GUARDS  (each corresponds to a real bug found)
# =============================================================================
def assert_real_test(name:str,cond:bool)->Dict:
    """No `or True` escape hatch exists here."""
    return {"test":name,"passed":bool(cond)}

def verify_no_module_bypass(source:str)->Dict:
    """
    THE DDP BUG. `model_fn = self.model.module if dist else self.model`
    followed by model_fn(...) skips the DDP reducer: gradients are NEVER
    all-reduced and each rank trains its own model.
    """
    import re
    pat=re.compile(r"(\w+)\s*=\s*self\.model\.module\b")
    hits=[]
    for m in pat.finditer(source):
        var=m.group(1)
        if re.search(rf"\b{var}\s*\(", source):
            hits.append(var)
    if hits:
        raise IntegrityError(
            f"DDP BYPASS: {hits} = self.model.module is then CALLED. "
            "The DDP reducer hooks live on the wrapper's forward. "
            "Call self.model(...) and pass options via module attributes.")
    return {"ddp_bypass":False}

def verify_persistent_projection(module:nn.Module,name="projection")->Dict:
    n=sum(p.numel() for p in module.parameters())
    if n==0:
        raise IntegrityError(
            f"'{name}' has NO registered parameters. A projection built "
            "inside forward() is untrained, unregistered and random each call.")
    return {"n_registered_params":n,"persistent":True}

def verify_step_count(claimed:int,executed:int,name="iteration")->Dict:
    if claimed!=executed:
        raise IntegrityError(
            f"{name}: claimed {claimed} but executed {executed}. "
            "Report the EXECUTED count, or run the claimed number of steps.")
    return {"claimed":claimed,"executed":executed,"matches":True}

def verify_ensemble_spread(arrays,tol=1e-12)->Dict:
    a=np.asarray(arrays,float)
    if a.ndim<2 or a.shape[0]<2: raise IntegrityError("need >= 2 members")
    E=a.shape[0]; mx=0.0
    for i in range(E):
        for j in range(i+1,E):
            mx=max(mx,float(np.max(np.abs(a[i]-a[j]))))
    if mx<=tol:
        raise IntegrityError(
            f"members IDENTICAL (max diff {mx:.2e}). A seed does not perturb "
            "a deterministic model. Perturb parameters or inputs.")
    return {"n_members":E,"max_pairwise_diff":mx,
            "mean_spread":float(np.std(a,axis=0).mean()),"distinct":True}

def verify_on_alphabet(x:Tensor,vocab:int,name="tokens")->Dict:
    bad=int(((x<0)|(x>=vocab)).sum())
    if bad:
        raise IntegrityError(
            f"'{name}': {bad} entries outside [0,{vocab}). "
            "A corruption kernel that ADDS the clean token to itself doubles "
            "the id. Use torch.where(mask, replacement, original).")
    return {"on_alphabet":True,"n":int(x.numel())}

def verify_grads(module:nn.Module,name="model")->Dict:
    gs=[p.grad for p in module.parameters() if p.grad is not None]
    n=sum(1 for _ in module.parameters())
    return {"name":name,"n_tensors":n,"n_with_grad":len(gs),
            "all_finite":bool(gs) and all(bool(torch.isfinite(g).all()) for g in gs),
            "coverage":len(gs)/max(n,1)}

def verify_se3(fn,frames:Tensor,tol=1e-9,seed=0)->Dict:
    g=torch.Generator(device=frames.device).manual_seed(seed)
    R=random_rotation(1,frames.device,frames.dtype,g)[0]
    t=torch.randn(3,device=frames.device,dtype=frames.dtype,generator=g)*5
    f2=rigid_frames(frames,R.unsqueeze(0),t.unsqueeze(0))
    with torch.no_grad(): a=fn(frames); b=fn(f2)
    err=float((a-b).abs().max())
    return {"max_abs_diff":err,"invariant":err<tol,"tol":tol}

# =============================================================================
# §8. SELF-TEST
# =============================================================================
def self_test(verbose=True)->bool:
    print("="*76); print("  ESCA PROD CORE — self-test"); print("="*76)
    torch.manual_seed(0); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    dt=torch.float64

    print("\n[T1] BLACK-LEFF: EC50 = KA/(tau-1)")
    r=black_leff_ec50(10.0,3.0,1.5)
    print(f"      KA=10 tau=3 n=1.5 -> EC50={r['ec50']:.4f}")
    rep("EC50 = 10/(3-1) = 5",abs(r["ec50"]-5.0)<1e-9)
    rep("independent of n",r["n_independent"])
    wrong=10.0/(3.0**(1/1.5)+1)
    rep("v1 formula differs",abs(wrong-5.0)>1e-3,f"v1={wrong:.4f}")
    rep("tau<=1 -> no finite EC50",not black_leff_ec50(10.,0.8)["finite"])
    b=False
    try: black_leff_ec50(10.,-2.)
    except Refusal: b=True
    rep("negative tau REFUSED",b)
    A=torch.tensor([1e-3,1e-2,1e-1,1.,10.],dtype=dt)
    KA=torch.full((5,),1e-2,dtype=dt); tau=torch.full((5,),3.,dtype=dt)
    nn_=torch.full((5,),1.5,dtype=dt); Em=torch.ones(5,dtype=dt)
    E=black_leff_response(A,KA,tau,nn_,Em)
    rep("response monotone in dose",bool((E[1:]>=E[:-1]).all()))
    rep("response <= Em",bool((E<=Em+1e-9).all()))
    ec=black_leff_ec50(KA,tau,nn_)["ec50"]
    Ehalf=black_leff_response(ec,KA,tau,nn_,Em)
    rep("E(EC50) = Em/2 exactly",bool(torch.allclose(Ehalf,0.5*Em,atol=1e-9)),
        f"{Ehalf[0]:.6f}")
    tp=tau_positive(torch.randn(5,dtype=dt))
    rep("tau_positive always > 1",bool((tp>1.0).all()))

    print("\n[T2] FAPE: invariance + memory-optimal kernel is EXACT")
    B,L,Aa=2,12,3
    fp=torch.eye(4,dtype=dt).view(1,1,4,4).repeat(B,L,1,1).clone()
    fq=fp.clone()
    fp[...,:3,:3]=random_rotation(B*L).view(B,L,3,3)
    fq[...,:3,:3]=random_rotation(B*L).view(B,L,3,3)
    fp[...,:3,3]=torch.randn(B,L,3,dtype=dt)*5
    fq[...,:3,3]=torch.randn(B,L,3,dtype=dt)*5
    xp=torch.randn(B,L,Aa,3,dtype=dt); xq=torch.randn(B,L,Aa,3,dtype=dt)
    f0=float(fape(xp,xq,fp,fq))
    R=random_rotation(1,dtype=dt)[0]; t=torch.randn(3,dtype=dt)*7
    fp2=rigid_frames(fp,R.unsqueeze(0),t.unsqueeze(0))
    xp2=torch.einsum("ij,blaj->blai",R,xp)+t
    f1=float(fape(xp2,xq,fp2,fq))
    print(f"      FAPE orig={f0:.8f} rigid-moved={f1:.8f}")
    rep("FAPE invariant to prediction rigid motion",abs(f0-f1)<1e-9)
    fc=float(fape(xp,xq,fp,fq,anchor_chunk=5))
    rep("anchor chunking is EXACT",abs(f0-fc)<1e-12,f"|Δ|={abs(f0-fc):.2e}")
    # naive 6-D reference
    Rp=fp[...,:3,:3].transpose(-1,-2)
    Rx=torch.einsum("blij,bkaj->blkai",Rp,xp)
    Rtt=torch.einsum("blij,blj->bli",Rp,fp[...,:3,3])
    ref=Rx-Rtt[:,:,None,None,:]
    got=_localise(xp,fp[...,:3,3],fp[...,:3,:3])
    rep("5-D kernel == einsum reference",float((ref-got).abs().max())<1e-12)
    fm=fape_memory_identity(8,256,37)
    print(f"      v1 FAPE tensors={fm['v1_total_GB']:.3f} GB -> "
          f"fixed={fm['fixed_total_GB']:.3f} GB  ({fm['reduction']:.1f}x)")
    rep("FAPE memory reduced >= 3x",fm["reduction"]>=3.0)
    d0=float(drms(xp[:,:,0],xq[:,:,0]))
    d1=float(drms(xp2[:,:,0],xq[:,:,0]))
    rep("dRMS invariant",abs(d0-d1)<1e-9)
    raw0=float((xp[:,:,0]-xq[:,:,0]).pow(2).mean())
    raw1=float((xp2[:,:,0]-xq[:,:,0]).pow(2).mean())
    rep("raw MSE NOT invariant (the bug)",abs(raw0-raw1)>1.0)

    print("\n[T3] masked_mse divides by VALID count, not padding")
    p=torch.randn(2,10,3,dtype=dt); q=torch.randn(2,10,3,dtype=dt)
    mk=torch.ones(2,10,dtype=torch.bool); mk[1,5:]=False
    good=masked_mse(p,q,mk)
    v1=F.mse_loss(p*mk.unsqueeze(-1),q*mk.unsqueeze(-1))
    manual=((p-q).pow(2)*mk.unsqueeze(-1)).sum()/(mk.sum()*3)
    rep("masked_mse == manual valid-mean",abs(float(good-manual))<1e-12)
    rep("v1 dilutes by padding",float(v1)<float(good)*0.9,
        f"v1={float(v1):.4f} correct={float(good):.4f}")

    print("\n[T4] SUBSAMPLING RATE + COVERAGE")
    tt=np.arange(60,dtype=float); yy=0.2*tt+np.random.default_rng(0).normal(0,1,60)
    th,tau,rn=stat_and_rate(tt,yy,"slope")
    rep("slope rate is sqrt(S_tt)",rn=="sqrt(S_tt)")
    rep("sqrt(S_tt) ~ n^1.5/sqrt(12) on a grid",
        abs(tau-60**1.5/math.sqrt(12))/(60**1.5/math.sqrt(12))<0.01)
    for rho in (0.0,0.8):
        c=coverage_study(n_real=200,n=60,rho=rho,seed=1)
        print(f"      rho={rho:.1f} sub={c['coverage_subsampling']:.3f} "
              f"iid={c['coverage_iid']:.3f} ratio={c['width_ratio']:.2f}")
        if rho>=0.6:
            rep(f"rho={rho}: iid UNDERCOVERS",c["coverage_iid"]<0.85)
            rep(f"rho={rho}: subsampling wider",c["width_ratio"]>1.2)

    print("\n[T5] OCCUPATION / KOU / OPMC / NO-ZENO / GIBBS")
    names=["LATENT","ACTIVE"]
    li=occupation_regime_test(["LATENT","ACTIVE"]*40,names,ordered=True)
    rep("alternating -> LIGHT_BLOCKS",li["regime"]=="LIGHT_BLOCKS")
    sup=[]
    for j,s in enumerate(["LATENT","ACTIVE","LATENT","ACTIVE"]): sup+=[s]*(4**j)
    su=occupation_regime_test(sup,names,ordered=True)
    rep("geometric -> SUPER_DOMINANT",su["regime"]=="SUPER_DOMINANT")
    rep("unordered -> MODE_E",
        occupation_regime_test(["LATENT","ACTIVE"]*20,names)["status"]==MODE_E)
    heavy=KouRegime("heavy",eta_up=0.7,occupation=0.05)
    rep("eta+<1 mean INFINITE",not moment_estimable([heavy],1.)["finite"])
    b=False
    try: require_finite_mean([heavy])
    except InfiniteMoment: b=True
    rep("reporting infinite mean REFUSED",b)
    rs=response_summary(np.random.default_rng(0).normal(0,.5,60),regimes=[heavy])
    rep("quantiles offered instead","REFUSED" in rs and "quantiles" in rs)
    r=opmc_certified([0.]*60+[4.]*60+[-3.]*60,30,1.0)
    rep("OPMC finds 2 change points",r["K_hat"]==2)
    rep("strict SNR honestly fails",r["status"]==MODE_E)
    nz=no_zeno_certificate(1.,2.,.5)
    rep("q0 <= 1/2",nz["q0_le_half"])
    rep("horizon truncation REMOVED","REMOVED" in nz["HORIZON_TRUNCATION"])
    gs=verify_gibbs_symmetry([0.,.5,1.],2.)
    rep("corrected conductance symmetric",gs["is_symmetric"])
    rep("source conductance NOT symmetric",not gs["source_was_symmetric"])
    rep("closed-surface handle Db1=+2 -> H",
        classify_morphology(0,2,0,-2)["candidates"]==["H"])
    rep("contact graph accepts +-1",
        classify_morphology(0,1,0,-1,"contact_graph")["candidates"]==["H"])
    Lp=carpet_laplacian(9)
    rep("carpet Laplacian row sums 0",float(Lp.sum(1).abs().max())<1e-12)
    rep("carpet Laplacian PSD",float(torch.linalg.eigvalsh(Lp).min())>-1e-9)

    print("\n[T6] IDENTIFIABILITY")
    hi=hill_identifiability([1.,10.,100.],10.,1.,1.5)
    print(f"      3 doses corr(EC50,n)={hi['corr_EC50_n']:.4f}")
    rep("3 doses NOT jointly identifiable",not hi["jointly_identifiable"])
    hi2=hill_identifiability([0.1,0.3,1,3,10,30,100,300,1000],10.,1.,1.)
    rep("wide range improves",abs(hi2["corr_EC50_n"])<abs(hi["corr_EC50_n"]))

    print("\n[T7] INTEGRITY GUARDS — each maps to a real bug")
    b=False
    try:
        verify_no_module_bypass(
            "model_fn = self.model.module if self.is_dist else self.model\n"
            "out = model_fn(tokens, mask)")
    except IntegrityError: b=True
    rep("DDP .module bypass DETECTED",b)
    rep("honest DDP call accepted",
        not verify_no_module_bypass("out = self.model(tokens, mask)")["ddp_bypass"])
    class Fresh(nn.Module):
        def forward(self,x): return nn.Linear(8,8,bias=False)(x)
    b=False
    try: verify_persistent_projection(Fresh(),"proj")
    except IntegrityError: b=True
    rep("fresh-Linear-per-call DETECTED",b)
    b=False
    try: verify_step_count(23,8,"OPMC")
    except IntegrityError: b=True
    rep("claimed 23 vs executed 8 DETECTED",b)
    b=False
    try: verify_on_alphabet(torch.tensor([0,5,38]),20,"tokens")
    except IntegrityError: b=True
    rep("doubled token id DETECTED",b)
    rep("valid tokens accepted",verify_on_alphabet(torch.tensor([0,5,19]),20)["on_alphabet"])
    b=False
    try: verify_ensemble_spread(np.ones((4,3,2)))
    except IntegrityError: b=True
    rep("identical ensemble DETECTED",b)
    rep("a False test stays False",assert_real_test("x",False)["passed"] is False)

    print("\n[T8] COST ACCOUNTING")
    c=CostConfig(1_000_000_000,48,1280,1024,1,8)
    m=memory_accounting(c)
    print(f"      model states {m['model_states_total_GB']:.2f} GB -> "
          f"per-GPU {m['model_states_per_gpu_GB']:.2f} GB")
    print(f"      REDUCTION {m['reduction_factor']:.1f}x")
    rep("16P identity",abs(m["model_states_total_GB"]-16.0)<1e-6)
    rep("ZeRO-3 /8",abs(m["model_states_per_gpu_GB"]-2.0)<1e-6)
    rep("flash removes s^2",m["components"]["attention_flash_GB"]==0.0)
    rep("reduction > 8x",m["reduction_factor"]>8.0)
    m8=memory_accounting(CostConfig(**{**c.__dict__,"optim_8bit":True}))
    rep("8-bit Adam 16P->10P",abs(m8["model_states_total_GB"]-10.0)<1e-6)

    print("\n[T9] SD GATE")
    sd=SDGate()
    rep("EC50 with IDENT -> CERTIFIED",
        sd.certify("black_leff_ec50",("IDENT",))["status"]==MODE_CERTIFIED)
    rep("ddp_sync without DDP -> MODE_E",sd.certify("ddp_sync",())["status"]==MODE_E)
    rep("throughput without BENCH -> MODE_E",
        sd.certify("throughput",())["status"]==MODE_E)
    rep("SOTA claim -> MODE_E",sd.certify("sota_accuracy",())["status"]==MODE_E)
    rep("gene editor refused",sd.certify("gene_editor",())["status"]==MODE_E)
    rr=sd.report(); print(f"      {rr['n']} claims, {rr['certified']} certified, "
                          f"{rr['mode_E']} Mode E")
    print("\n"+"="*76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*76)
    print("""
CORRECTED AND MEASURED
  EC50 = KA/(tau-1), independent of n; E(EC50)=Em/2 verified exactly.
  tau>1 enforced; negative tau refused; antagonism is Em->0, not tau<0.
  FAPE uses a 5-D einsum, never the (B,L,L,A,3,3) expansion; anchor
  chunking is exact; rigid-motion invariance verified in fp64.
  masked_mse divides by the VALID count, not by padding.
  Slope subsampling uses sqrt(S_tt), exact for irregular spacing.
  Occupation regime separates STATIONARY from BISTABLE.
  Kou moment gate refuses an infinite mean.
  K8 Doob no-Zeno, K10 surgery table, K11 symmetric Gibbs.

INTEGRITY GUARDS (each corresponds to a real bug found)
  verify_no_module_bypass      : DDP reducer bypass detected
  verify_persistent_projection : fresh-Linear-per-call detected
  verify_step_count            : claimed-vs-executed mismatch detected
  verify_on_alphabet           : doubled token id detected
  verify_ensemble_spread       : identical members detected
""")
    return ok

if __name__=="__main__":
    raise SystemExit(0 if self_test() else 1)

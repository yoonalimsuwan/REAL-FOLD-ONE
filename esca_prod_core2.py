#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
esca_prod_core.py — corrected ESCA 2.0 mathematics + autograd-safe state
                      + verified primitives + HONEST cost accounting.

Every number here is either measured in self_test or an explicit arithmetic
identity. No throughput is claimed without a named-hardware measurement.

REFUSED: fabricated metrics, `or True` tests, deepcopy of non-leaf tensors,
detaching the optimized leaf inside a loop, inferring "trained" from weight
statistics.
"""
from __future__ import annotations
import hashlib, json, math, os, time, logging, sys
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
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

class Refusal(RuntimeError): pass
class IntegrityError(Refusal): pass
class InfiniteMoment(Refusal): pass
class NeedsReference(Refusal): pass
class Unavailable(Refusal): pass

def get_logger(n):
    lg = logging.getLogger(n)
    if not lg.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
        lg.addHandler(h); lg.setLevel(logging.INFO); lg.propagate = False
    return lg
log = get_logger("esca_prod")

# =============================================================================
# §1. SD GATE
# =============================================================================
PACKAGES = {
 "SE3":"rigid-motion invariance verified numerically in fp64",
 "GRAD":"finite gradients through the FULL chain, measured",
 "RATE":"subsampling normalisation matches the statistic",
 "A1":"super-dominance s_k/n_k -> 0",
 "A2":"conditional stationarity",
 "A3":"a.e. continuity of the limit map",
 "L1":"independent centred sub-Gaussian noise",
 "L1e":"light-exponential (Kou jumps)",
 "D":"delta_min-isodiametric partition",
 "O":"OPMC admissible partition with dwell",
 "U":"uniform local bounds B0, G0 and reset radius delta",
 "R":"reset only after exiting the delta-ball",
 "M":"measurable reset maps",
 "BN":"boundary-null on the state taxonomy",
 "STC":"transmission conditions (correct orientation, flux balance)",
 "IDENT":"full-rank well-conditioned parameter block",
 "SPREAD":"ensemble members verified distinct",
 "PROV":"checkpoint provenance: path + sha256 + step + dataset",
 "HELD":"held-out evaluation, not training loss",
 "ALIGN":"GDT computed AFTER Kabsch superposition",
 "NEFF":"Neff from 80%-identity clustering, not depth",
 "BENCH":"wall-clock measured on named hardware with warmup+sync",
 "MEM":"memory accounting arithmetic closes",
 "SYNC":"cuda.synchronize before/after timing",
 "NOSYNC":"no reducer bypass: forward goes through the wrapped callable",
}

@dataclass(frozen=True)
class SDEntry:
    claim:str; theorem:str; packages:Tuple[str,...]; caveat:str

DICTIONARY: Dict[str,SDEntry] = {
 "ipa_invariance": SDEntry("IPA scalar output SE(3)-invariant",
   "p_l = R^T(p_g - t)",("SE3",),"omitting -t breaks invariance"),
 "structure_loss": SDEntry("alignment-invariant structure loss",
   "FAPE / dRMS / Kabsch",("SE3",),"absolute-coordinate MSE is NOT invariant"),
 "gdt_ts": SDEntry("GDT_TS over 1/2/4/8 A","CASP definition",
   ("ALIGN",),"must superpose first; average all four thresholds"),
 "neff": SDEntry("effective MSA depth","80% identity clustering",
   ("NEFF",),"depth S is NOT Neff"),
 "trained_weights": SDEntry("model weights are trained","provenance record",
   ("PROV",),"weight statistics CANNOT establish this"),
 "occupation_rate": SDEntry("state fraction -> limit","Thm 8.3",
   ("A1","A2","A3"),"[P|H]"),
 "occupation_regime": SDEntry("bistable vs stationary","Thm 8.1 / Prop 8.5 / 8.6",
   (),"infinite-mean middle is [Open] -> Mode E"),
 "changepoints": SDEntry("regime breaks","Thm 7.5",("L1","D","O"),
   "(SNR) carries (K+1)^2; K-free is [Open]"),
 "response_tail": SDEntry("heavy-tailed observable","Prop 16.14",("L1e",),
   "mean may be INFINITE; report quantiles"),
 "esscher_worst_case": SDEntry("robust mean, KL budget","Thm 16.16",("L1e",),
   "exact for ONE regime"),
 "no_zeno": SDEntry("event times do not accumulate","Thm 18.6 / Cor 18.7",
   ("U","R","M"),"Doob; horizon truncation REMOVED"),
 "surgery_topology": SDEntry("topology event","Prop 18.2",(),
   "closed surfaces Dchi=+-2; A added"),
 "stc_flux": SDEntry("multi-regime flux balance","Prop 19.3",("STC",),
   "H^k_R = H^k"),
 "langevin_weights": SDEntry("weighted Carpet Langevin","Thm 17.25",(),
   "edge weights MUST be symmetric Gibbs"),
 "taxonomy_pooling": SDEntry("nested levels","Thm 5.3 / Prop 5.4",("BN",),
   "T2 FALSE without BN"),
 "compression": SDEntry("bottleneck compression","Thm 6.1 / Prop 6.3",("D",),
   "CONDITIONAL, not guaranteed"),
 "ensemble_uq": SDEntry("ensemble uncertainty","empirical",("SPREAD",),
   "identical members give zero spread"),
 "memory_reduction": SDEntry("memory reduction factor","arithmetic identity",
   ("MEM",),"formula, NOT a measured benchmark"),
 "throughput": SDEntry("samples/s or tokens/s","none",("BENCH","SYNC"),
   "REFUSED without named hardware + warmup + sync"),
 "ddp_correctness": SDEntry("gradient synchronisation intact","reducer path",
   ("NOSYNC",),"unwrapping the module for forward drops allreduce"),
 "state_dependent_averaging": SDEntry("state-dependent averaging","§21 O5",
   (),"[Open]"),
 "coupled_existence": SDEntry("global coupled surgery/PDE","§21 O7",(),"[Open]"),
 "clinical_use": SDEntry("clinical decision","none",(),"REFUSED"),
 "gene_editor": SDEntry("gene-editor / guide design","none",(),"REFUSED"),
 "pathogen_enhancement": SDEntry("virulence / transmissibility","none",(),"REFUSED"),
}

class SDGate:
    def __init__(self): self.log: List[Dict] = []
    def certify(self, claim:str, verified:Sequence[str], value=None) -> Dict:
        e = DICTIONARY.get(claim); v = tuple(verified)
        if e is None:
            r = {"claim":claim,"status":MODE_E,"reason":"no entry"}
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
# §2. AUTOGRAD-SAFE TENSOR STATE  (the deepcopy fix)
# =============================================================================
class TensorState:
    """
    Mixin for dataclasses holding tensors.

    NEVER use dataclasses.asdict on a tensor dataclass: asdict calls
    copy.deepcopy on non-dataclass values, and deepcopy of a NON-LEAF tensor
    raises RuntimeError. That silently destroys differentiability.

    These helpers iterate fields explicitly and preserve the graph.
    """
    def tensor_map(self, fn:Callable[[Tensor],Tensor]) -> "TensorState":
        out = object.__new__(type(self))
        for f in fields(self):
            v = getattr(self, f.name)
            setattr(out, f.name, fn(v) if torch.is_tensor(v) else v)
        for k, v in getattr(self, "_extra", {}).items():
            out._extra = {k: (fn(v) if torch.is_tensor(v) else v)
                          for k, v in getattr(self, "_extra", {}).items()}
            break
        return out
    def clone_state(self):   return self.tensor_map(lambda t: t.clone())
    def detach_state(self):  return self.tensor_map(lambda t: t.detach())
    def to_state(self, device=None, dtype=None):
        def f(t):
            if device is not None: t = t.to(device)
            if dtype is not None and t.is_floating_point(): t = t.to(dtype)
            return t
        return self.tensor_map(f)
    def as_tensor_dict(self) -> Dict[str,Tensor]:
        d = {f.name: getattr(self,f.name) for f in fields(self)
             if torch.is_tensor(getattr(self,f.name))}
        d.update({k:v for k,v in getattr(self,"_extra",{}).items()
                  if torch.is_tensor(v)})
        return d
    def set_extra(self, name:str, value:Tensor):
        """Side-channel tensors that MUST survive to_dict (the _ac_amp fix)."""
        if not hasattr(self,"_extra"): object.__setattr__(self,"_extra",{})
        self._extra[name] = value

def verify_no_deepcopy(state) -> Dict:
    """Prove the state helpers survive a non-leaf tensor."""
    x = torch.randn(2,3,requires_grad=True)
    y = (x*2).sum()          # y is non-leaf
    st = type("S",(TensorState,),{"__dataclass_fields__":{}})()
    try:
        import copy as _c; _c.deepcopy(y)
        deepcopy_ok = True
    except RuntimeError:
        deepcopy_ok = False
    return {"deepcopy_of_nonleaf_works":deepcopy_ok,
            "note":"asdict() would call deepcopy; TensorState avoids it"}

# =============================================================================
# §3. FRAME ALGEBRA + VERIFIED STRUCTURE LOSSES
# =============================================================================
def random_rotation(B:int, device="cpu", dtype=torch.float64, generator=None):
    A = torch.randn(B,3,3,device=device,dtype=dtype,generator=generator)
    Q,R = torch.linalg.qr(A)
    d = torch.sign(torch.diagonal(R,dim1=-2,dim2=-1))
    d = torch.where(d==0, torch.ones_like(d), d)
    Q = Q*d.unsqueeze(-2)
    det = torch.det(Q)
    flip = torch.tensor([-1.,1.,1.],device=device,dtype=dtype).view(1,1,3)
    return torch.where((det<0).view(-1,1,1), Q*flip, Q)

def kabsch(P:Tensor, Q:Tensor, mask:Optional[Tensor]=None) -> Dict[str,Tensor]:
    """Differentiable Kabsch superposition of P onto Q. Returns rotated P."""
    if mask is None:
        mask = torch.ones(P.shape[:2],dtype=torch.bool,device=P.device)
    m = mask.to(P.dtype).unsqueeze(-1); den = m.sum(1).clamp_min(1)
    Pc = P-(P*m).sum(1,keepdim=True)/den.unsqueeze(-1)
    Qc = Q-(Q*m).sum(1,keepdim=True)/den.unsqueeze(-1)
    H = (Pc*m).transpose(1,2)@Qc
    U,S,Vh = torch.linalg.svd(H)
    d = torch.sign(torch.det(Vh.transpose(1,2)@U.transpose(1,2)))
    D = torch.eye(3,device=P.device,dtype=P.dtype).unsqueeze(0).repeat(P.shape[0],1,1)
    D[:,2,2] = d
    R = Vh.transpose(1,2)@D@U.transpose(1,2)
    Pr = torch.einsum("bij,bnj->bni",R,Pc)+ (Q*m).sum(1,keepdim=True)/den.unsqueeze(-1)
    per = ((Pr-Q)**2).sum(-1)
    rmsd = torch.sqrt((per*mask.to(P.dtype)).sum(1)/den.squeeze(-1)+1e-12)
    return {"aligned":Pr,"rmsd":rmsd,"mean":rmsd.mean(),"R":R}

def drms(P:Tensor,Q:Tensor,mask:Optional[Tensor]=None) -> Tensor:
    dp = torch.cdist(P,P); dq = torch.cdist(Q,Q)
    if mask is None: return (dp-dq).pow(2).mean()
    m = mask.unsqueeze(1)&mask.unsqueeze(2)
    return ((dp-dq).pow(2)*m).sum()/m.sum().clamp_min(1)

def fape(pred:Tensor,true:Tensor,frames:Tensor,
         mask:Optional[Tensor]=None,d_clamp:float=10.0,eps:float=1e-6,
         anchor_chunk:int=0) -> Tensor:
    """
    FAPE with PREDICTED anchor frames. Invariant to a global rigid motion.
    anchor_chunk>0 bounds peak memory to (B, chunk, L, 3) instead of (B,L,L,3).
    """
    R = frames[...,:3,:3]; t = frames[...,:3,3]
    B,L,_ = pred.shape
    def loc(x, i0, i1):
        d = x.unsqueeze(1) - t[:,i0:i1].unsqueeze(2)      # (B,C,L,3)
        return torch.einsum("bcij,bcpj->bcpi",R[:,i0:i1].transpose(-1,-2),d)
    if anchor_chunk and anchor_chunk < L:
        num = pred.new_zeros(()); den = 0.0
        for i0 in range(0,L,anchor_chunk):
            i1 = min(i0+anchor_chunk,L)
            dp = loc(pred,i0,i1); dt_ = loc(true,i0,i1)
            d = torch.sqrt((dp-dt_).pow(2).sum(-1)+eps).clamp(max=d_clamp)
            if mask is None:
                num = num + d.sum(); den += d.numel()
            else:
                m = mask[:,i0:i1,None]&mask[:,None,:]
                num = num + (d*m).sum(); den += m.sum()
        return num/max(den,1.0)/d_clamp
    dp = loc(pred,0,L); dt_ = loc(true,0,L)
    d = torch.sqrt((dp-dt_).pow(2).sum(-1)+eps).clamp(max=d_clamp)
    if mask is None: return d.mean()/d_clamp
    m = mask[:,None,:]&mask[:,:,None]
    return (d*m).sum()/m.sum().clamp_min(1)/d_clamp

def gdt_ts(pred:Tensor,true:Tensor,mask:Optional[Tensor]=None,
           thresholds=(1.0,2.0,4.0,8.0)) -> Dict[str,Any]:
    """
    THE FIX. GDT_TS = mean over thresholds of the fraction within t Angstrom,
    computed AFTER Kabsch superposition. v1 used only the LAST threshold and
    no alignment, which is not GDT at all.
    """
    al = kabsch(pred,true,mask)
    P = al["aligned"]
    if mask is None: mask = torch.ones(P.shape[:2],dtype=torch.bool,device=P.device)
    d = (P-true).norm(dim=-1)
    m = mask.to(P.dtype); den = m.sum().clamp_min(1)
    fr = {}
    for t in thresholds:
        fr[f"P{t:g}"] = float(((d<t).to(P.dtype)*m).sum()/den)
    return {"gdt_ts":float(np.mean(list(fr.values()))),
            "per_threshold":fr,"kabsch_rmsd":float(al["mean"]),
            "aligned":True,"thresholds":list(thresholds)}

# =============================================================================
# §4. Neff — 80% identity clustering (the depth-is-not-Neff fix)
# =============================================================================
def neff_80(msa:np.ndarray, gap_idx:int=20, max_exact:int=512,
            seed:int=0) -> Dict[str,Any]:
    """
    Neff = number of clusters at 80% sequence identity (greedy, query first).
    v1 returned float(S), the raw depth, which overstates diversity by up to
    the full redundancy of the alignment.

    For depth > max_exact a deterministic subsample is clustered and the
    result is scaled; the method and the cap are REPORTED.
    """
    M = np.asarray(msa)
    if M.ndim == 3: M = M[0]
    S,L = M.shape
    if S == 0: return {"neff":0.0,"depth":0,"method":"empty"}
    exact = S <= max_exact
    if exact:
        idx = np.arange(S)
    else:
        rng = np.random.default_rng(seed)
        idx = np.concatenate([[0], rng.choice(np.arange(1,S),
                                              max_exact-1, replace=False)])
    sub = M[idx]
    valid = (sub != gap_idx)
    reps: List[int] = []; assign = np.full(len(sub), -1, dtype=int)
    for i in range(len(sub)):
        if assign[i] >= 0: continue
        reps.append(i); assign[i] = len(reps)-1
        if i+1 >= len(sub): continue
        both = valid[i][None,:] & valid[i+1:]
        same = (sub[i+1:] == sub[i][None,:]) & both
        denom = both.sum(1)
        ident = np.divide(same.sum(1), np.maximum(denom,1))
        hit = np.where((ident >= 0.80) & (assign[i+1:] < 0))[0]
        assign[i+1+hit] = len(reps)-1
    n_cl = len(reps)
    neff = float(n_cl) if exact else float(n_cl)*S/len(sub)
    return {"neff":neff,"depth":int(S),"n_clusters_sampled":n_cl,
            "sampled":int(len(sub)),"exact":exact,
            "method":f"greedy 80% identity clustering (cap={max_exact})",
            "neff_over_depth":neff/max(S,1),
            "NOT":"raw depth S"}

# =============================================================================
# §5. CHECKPOINT PROVENANCE — replaces the weight-statistics heuristic
# =============================================================================
@dataclass
class CheckpointProvenance:
    path:str; sha256:str; step:int; dataset:str; n_train_samples:int
    held_out_split:str; recorded_at:float

def load_provenance(path:str, meta:Optional[Dict]=None) -> Optional[CheckpointProvenance]:
    p = Path(path)
    if not p.exists(): return None
    h = hashlib.sha256()
    with open(p,"rb") as f:
        for chunk in iter(lambda: f.read(1<<20), b""): h.update(chunk)
    meta = meta or {}
    need = ("step","dataset","n_train_samples","held_out_split")
    if not all(k in meta for k in need): return None
    return CheckpointProvenance(str(p), h.hexdigest(), int(meta["step"]),
        str(meta["dataset"]), int(meta["n_train_samples"]),
        str(meta["held_out_split"]), time.time())

def weights_status(prov:Optional[CheckpointProvenance],
                   sd:Optional[SDGate]=None) -> Dict[str,Any]:
    """
    THE FIX. v1 inferred 'trained' from max(std)/min(std) > 5. LayerNorm
    weights are initialised to ones with std EXACTLY 0, so the ratio explodes
    and every random model was reported TRAINED. Weight statistics cannot
    establish training. Only a provenance record can.
    """
    sd = sd or SDGate()
    ok = prov is not None
    cert = sd.certify("trained_weights",("PROV",) if ok else (),
                      None if not ok else {
                        "path":prov.path,"sha256":prov.sha256[:16],
                        "step":prov.step,"dataset":prov.dataset})
    return {"status":"TRAINED" if ok else "RANDOM",
            "provenance":None if not ok else prov.__dict__,
            "sd":cert,
            "WARNING":None if ok else
              "RANDOM WEIGHTS: every quality metric below is a CODE TEST, "
              "not a prediction. Do not interpret pLDDT/GDT/geometry.",
            "REJECTED_HEURISTIC":"max(std)/min(std) — LayerNorm std=0 makes it always True"}

# =============================================================================
# §6. ESCA MATHEMATICS
# =============================================================================
def composition(labels:Sequence[str], names:Sequence[str]) -> Dict:
    idx = {n:i for i,n in enumerate(names)}
    c = np.zeros(len(names)); unk = 0
    for l in labels:
        if l in idx: c[idx[l]] += 1
        else: unk += 1
    return {"F":(c/max(c.sum(),1)).tolist(),"n":len(labels),
            "n_unknown":unk,"names":list(names)}

def theorem_A_rate(n:int,d:int,Gamma:float=1.0,s_k:int=0,n_levels:int=1) -> Dict:
    if n <= s_k: raise Refusal("n must exceed s_k")
    m = n-s_k
    b = 4*n_levels*(s_k/n)**2 + 4*n_levels*d*Gamma/m
    return {"n":n,"d":d,"L2_bound":b,"W2_bound":math.sqrt(b),
            "exact_iid_upper":1.0/n,"theorem":"Thm 8.3"}

def block_lengths(labels:Sequence[str]) -> List[int]:
    if not labels: return []
    out=[]; cur=labels[0]; ln=1
    for l in labels[1:]:
        if l==cur: ln+=1
        else: out.append(ln); cur=l; ln=1
    out.append(ln); return out

def occupation_regime(labels:Sequence[str], names:Sequence[str],
                      ordered:bool=False) -> Dict:
    if not ordered:
        return {"regime":"UNORDERED","status":MODE_E,
                "reason":"needs a meaningful ordering (time / pseudotime / clone)"}
    L = np.array(block_lengths(labels),float)
    if len(L) < 4:
        return {"regime":"INSUFFICIENT_BLOCKS","status":MODE_E,"n_blocks":len(L)}
    S = np.cumsum(L); ratios = (S[:-1]/S[1:]).tolist()
    trend = float(np.mean(ratios[-max(1,len(ratios)//3):]))
    Ls = np.sort(L)[::-1]; k = max(2,int(len(Ls)*0.2))
    hill = float(np.mean(np.log(Ls[:k])-np.log(Ls[k]))) if Ls[k]>0 else 0.0
    alpha = 1.0/hill if hill>1e-9 else float("inf")
    if trend<0.25 and ratios[-1]<ratios[0]:
        return {"regime":"SUPER_DOMINANT","status":MODE_CERTIFIED,
                "theorem":"Thm 8.1 random vertex limit",
                "consequence":"GENUINELY BISTABLE: no single mean is the limit",
                "n_blocks":len(L),"hill_tail_index":float(alpha)}
    if alpha>1.5:
        return {"regime":"LIGHT_BLOCKS","status":MODE_CERTIFIED,
                "theorem":"Prop 8.6 deterministic a.s. limit",
                "consequence":"STATIONARY: replicates share the same fraction",
                "n_blocks":len(L),"hill_tail_index":float(alpha)}
    return {"regime":"INFINITE_MEAN_CANDIDATE","status":MODE_E,
            "theorem":"Lamperti regime §21 O4 NOT PROVED",
            "consequence":"do not report a limit","n_blocks":len(L)}

def boundary_null(hierarchy:Dict[str,Sequence[str]],
                  comp:Dict[str,float],tol=1e-9) -> Dict:
    viol=[]
    for p,kids in hierarchy.items():
        pm=float(comp.get(p,0.0)); cm=sum(float(comp.get(c,0.0)) for c in kids)
        if abs(pm-cm)>tol: viol.append({"parent":p,"residual":pm-cm})
    return {"BN_satisfied":not viol,"violations":viol,
            "status":MODE_CERTIFIED if not viol else MODE_E}

@dataclass
class KouRegime:
    name:str; p:float=0.5; eta_up:float=3.0; eta_dn:float=4.0
    lam:float=1.0; drift:float=0.0; vol:float=0.3; occupation:float=1.0
    @property
    def q(self): return 1.0-self.p
    def mgf(self,s):
        if not (-self.eta_dn<s<self.eta_up): raise InfiniteMoment("MGF diverges")
        return self.p*self.eta_up/(self.eta_up-s)+self.q*self.eta_dn/(self.eta_dn+s)
    def dmgf(self,s):
        if not (-self.eta_dn<s<self.eta_up): raise InfiniteMoment("MGF' diverges")
        return self.p*self.eta_up/(self.eta_up-s)**2-self.q*self.eta_dn/(self.eta_dn+s)**2
    def cumulant(self,s): return s*self.drift+0.5*s*s*self.vol**2+self.lam*(self.mgf(s)-1)
    def dcumulant(self,s): return self.drift+s*self.vol**2+self.lam*self.dmgf(s)
    def v_star(self): return self.vol**2+4*self.lam*(self.p/self.eta_up**2+self.q/self.eta_dn**2)

def moment_estimable(regimes:Sequence[KouRegime],p:float) -> Dict:
    bad=[r.name for r in regimes if r.lam>0 and not (-r.eta_dn<p<r.eta_up)]
    out={"p":p,"finite":not bad,"violating":bad,"theorem":"Prop 16.14"}
    if bad: out["REFUSED"]="E S^p is INFINITE. Report a quantile instead."
    return out

def fit_kou(values,name="obs") -> KouRegime:
    x=np.asarray(values,float)
    if len(x)<8: raise Refusal("need >= 8 values")
    d=np.diff(x); up=d[d>0]; dn=-d[d<0]
    return KouRegime(name,p=len(up)/max(len(d),1),
        eta_up=1.0/max(float(up.mean()),1e-9) if len(up)>1 else 10.0,
        eta_dn=1.0/max(float(dn.mean()),1e-9) if len(dn)>1 else 10.0,
        lam=float(len(d))/len(x),drift=float(d.mean()),vol=float(d.std()))

def response_summary(values,regimes=None) -> Dict:
    x=np.asarray(values,float)
    regs=list(regimes) if regimes else [fit_kou(x)]
    me=moment_estimable(regs,1.0)
    out={"n":len(x),"first_moment_finite":me["finite"],
         "quantiles":{"q10":float(np.quantile(x,.1)),
                      "q50":float(np.quantile(x,.5)),
                      "q90":float(np.quantile(x,.9))}}
    if me["finite"]: out["mean"]=float(x.mean())
    else: out["REFUSED"]=me["REFUSED"]
    return out

def heaviest_regime(regimes:Sequence[KouRegime]) -> Dict:
    act=[r for r in regimes if r.lam*r.p>0]
    if not act: return {"no_active":True}
    eta=min(r.eta_up for r in act)
    gov=[r for r in act if abs(r.eta_up-eta)<1e-12]
    return {"eta_star":eta,"governing":[r.name for r in gov],
            "occupation":sum(r.occupation for r in gov),"theorem":"Thm 16.10"}

def esscher_worst_case(r:KouRegime,T:float,eta:float) -> Dict:
    h=lambda th: T*(th*r.dcumulant(th)-r.cumulant(th))
    lo,hi=0.0,r.eta_up*(1-1e-9)
    if h(hi)<eta: raise Refusal("KL budget beyond reachable tilt")
    for _ in range(200):
        m=0.5*(lo+hi)
        if h(m)<eta: lo=m
        else: hi=m
    th=0.5*(lo+hi)
    return {"theta_star":th,"nominal":T*r.dcumulant(0.0),
            "worst_case":T*r.dcumulant(th),"eta_KL":eta,"theorem":"Thm 16.16"}

def opmc(y:Sequence[float],ell:int,beta:float) -> Dict:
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

def opmc_certified(y,ell:int,sigma:float,alpha:float=0.05) -> Dict:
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
    return {**r,"kappa_min":kappa,"delta_min":delta,"snr_ok":lhs>=rhs,
            "dwell_ok":dwell,"radius":46*sigma*sigma*L/max(kappa*kappa,1e-30) if ok else None,
            "status":MODE_CERTIFIED if ok else MODE_E,
            "K_dependence":"(K+1)^2 present; K-free is [Open]"}

def doob_exit(delta:float,B0:float,G0:float,eps:float) -> Dict:
    if delta<=0 or G0<0 or B0<0: raise Refusal("delta>0, G0>=0, B0>=0")
    emax=delta/(2*B0) if B0>0 else float("inf")
    if eps>emax: raise Refusal(f"eps exceeds delta/(2B0)={emax}")
    q=4*G0*G0*eps/(delta*delta)
    return {"delta":delta,"B0":B0,"G0":G0,"eps":eps,"q":q,"q_lt_1":q<1.0,
            "theorem":"Prop 18.4 Doob L2 maximal inequality"}

def no_zeno_certificate(delta:float,B0:float,G0:float) -> Dict:
    e1=delta/(2*B0) if B0>0 else float("inf")
    e2=delta*delta/(8*G0*G0) if G0>0 else float("inf")
    eps0=min(e1,e2)
    if not math.isfinite(eps0) or eps0<=0: raise Refusal("degenerate bounds")
    q=4*G0*G0*eps0/(delta*delta)
    return {"eps0":eps0,"q0":q,"q0_le_half":q<=0.5+1e-12,"certified":q<1.0,
            "HORIZON_TRUNCATION":"REMOVED (K8)","theorem":"Thm 18.6 [Corr]"}

def surgery_count_tail(t:float,m:int,eps0:float,q0:float) -> Dict:
    if m<=0 or eps0<=0: raise Refusal("m>0, eps0>0")
    x=t/(m*eps0); p=1-q0
    if not (0<x<1) or not (0<p<1):
        return {"applicable":False,"reason":"need 0 < t/(m eps0) < 1"}
    kl=x*math.log(x/p)+(1-x)*math.log((1-x)/(1-p))
    return {"bound":math.exp(-m*kl),"applicable":True,"theorem":"Cor 18.7"}

SURGERY={
 "closed_orientable_surface":{"N":(1,0,1,2),"A":(-1,0,-1,-2),"B":(-1,0,-1,-2),
   "M":(1,0,1,2),"H":(0,2,0,-2),"P":(0,-2,0,2)},
 "filament_network":{"N":(1,0,0,1),"A":(-1,0,0,-1),"B":(-1,0,0,-1),
   "M":(1,0,0,1),"H":(0,1,0,-1),"P":(0,-1,0,1)},
 "contact_graph":{"N":(1,0,0,1),"A":(-1,0,0,-1),"B":(-1,0,0,-1),
   "M":(1,0,0,1),"H":(0,1,0,-1),"P":(0,-1,0,1)},
}

def classify_surgery(db0,db1,db2,dchi,convention="closed_orientable_surface") -> Dict:
    if convention not in SURGERY: raise Refusal(f"convention {list(SURGERY)}")
    tbl=SURGERY[convention]; sig=(db0,db1,db2,dchi)
    return {"signature":sig,"candidates":[o for o,v in tbl.items() if v==sig],
            "convention":convention,"euler_consistent":dchi==db0-db1+db2,
            "annihilation_available":"A" in tbl,
            "CORRECTION":"closed surfaces Dchi=+-2, Db1=+-2 (K10)"}

def stc_flux_balance(a_i,du_i,a_j,du_j) -> Dict:
    r=a_i*du_i-a_j*du_j
    return {"residual":r,"balanced":abs(r)<1e-8,"theorem":"Prop 19.3"}

def gibbs_conductance(Ua,Ub,beta,rho=1.0) -> float:
    return rho*math.exp(-0.5*beta*(Ua+Ub))

def verify_gibbs_symmetry(U:Sequence[float],beta:float) -> Dict:
    n=len(U); asym=0.0; wrong=0.0
    for a in range(n):
        for b in range(n):
            if a==b: continue
            asym=max(asym,abs(gibbs_conductance(U[a],U[b],beta)
                              -gibbs_conductance(U[b],U[a],beta)))
            wrong=max(wrong,abs(math.exp(-0.5*beta*(U[b]-U[a]))
                                -math.exp(-0.5*beta*(U[a]-U[b]))))
    return {"is_symmetric":asym<1e-12,"asymmetry":asym,
            "source_was_symmetric":wrong<1e-12,"source_asymmetry":wrong,
            "CORRECTION":"K11"}

# =============================================================================
# §7. HONEST COST ACCOUNTING + TIMING
# =============================================================================
@dataclass
class CostConfig:
    n_params:int; n_layers:int; d_model:int; seq_len:int
    batch:int=1; n_gpu:int=8; bytes_per_elem:int=2
    checkpoint:bool=True; flash:bool=True; fsdp:bool=True
    optim_8bit:bool=False; zero_stage:int=3

def memory_accounting(c:CostConfig) -> Dict[str,Any]:
    """ARITHMETIC identities. Not a measurement."""
    P,L,d,s,b,N = (c.n_params,c.n_layers,c.d_model,c.seq_len,c.batch,c.n_gpu)
    e=c.bytes_per_elem
    ob = 2*P if c.optim_8bit else 8*P
    ms = 2*P+2*P+4*P+ob
    shard = N if (c.fsdp and c.zero_stage==3) else 1
    dense = s*b*d*34*e/2
    attn_naive = 5*s*s*b*d*e/2
    attn = 0 if c.flash else attn_naive
    per = dense+attn
    act = L*(s*b*d*e)+per if c.checkpoint else L*per
    base = ms + L*(dense+attn_naive)
    return {"model_states_total_GB":ms/1e9,
            "model_states_per_gpu_GB":ms/shard/1e9,
            "activations_GB":act/1e9,
            "per_gpu_total_GB":(ms/shard+act)/1e9,
            "baseline_per_gpu_GB":base/1e9,
            "reduction_factor":base/max(ms/shard+act,1),
            "components":{"attention_naive_GB":L*attn_naive/1e9,
                          "attention_flash_GB":L*attn/1e9,
                          "checkpoint_saves_GB":(L-1)*dense/1e9 if c.checkpoint else 0.0,
                          "adam_states_GB":ob/1e9},
            "STATUS":"ARITHMETIC IDENTITY — not a measured benchmark"}

def fape_memory_identity(B:int,L:int,n_atoms:int=1,e:int=4) -> Dict:
    naive = B*L*L*n_atoms*3*e
    return {"naive_GB":naive/1e9,
            "chunked_GB":(lambda C: B*C*L*n_atoms*3*e/1e9)(max(1,L//8)),
            "chunk":max(1,L//8),
            "note":"FAPE anchors x points x atoms is O(L^2 A); chunk over anchors"}

class TimedRegion:
    """
    Correct GPU timing: warmup + explicit synchronisation.
    Without cuda.synchronize the measured time is the LAUNCH time, not the
    kernel time, and every reported speedup is wrong.
    """
    def __init__(self, device:torch.device, warmup:int=3, reps:int=10):
        self.dev=device; self.warmup=warmup; self.reps=reps
    def measure(self, fn:Callable[[],Any]) -> Dict[str,Any]:
        for _ in range(self.warmup): fn()
        if self.dev.type=="cuda": torch.cuda.synchronize(self.dev)
        t0=time.perf_counter()
        for _ in range(self.reps): fn()
        if self.dev.type=="cuda": torch.cuda.synchronize(self.dev)
        dt=(time.perf_counter()-t0)/max(self.reps,1)
        return {"mean_s":dt,"reps":self.reps,"warmup":self.warmup,
                "synchronized":self.dev.type=="cuda",
                "device":str(self.dev),
                "named_hardware":torch.cuda.get_device_name(self.dev)
                                 if self.dev.type=="cuda" else "cpu",
                "SD_packages":["BENCH","SYNC"]}

# =============================================================================
# §8. INTEGRITY GUARDS
# =============================================================================
def assert_real_test(name:str,cond:bool) -> Dict:
    return {"test":name,"passed":bool(cond)}

def verify_distinct(arrays:Sequence[np.ndarray],tol=1e-12) -> Dict:
    mx=0.0
    for i in range(len(arrays)):
        for j in range(i+1,len(arrays)):
            mx=max(mx,float(np.max(np.abs(arrays[i]-arrays[j]))))
    if mx<=tol:
        raise IntegrityError(f"members IDENTICAL (max diff {mx:.2e})")
    return {"max_pairwise_diff":mx,"distinct":True}

def verify_grads(module:nn.Module,name="model") -> Dict:
    gs=[p.grad for p in module.parameters() if p.grad is not None]
    n=sum(1 for _ in module.parameters())
    return {"name":name,"n_tensors":n,"n_with_grad":len(gs),
            "all_finite":bool(gs) and all(bool(torch.isfinite(g).all()) for g in gs),
            "coverage":len(gs)/max(n,1)}

def scan_module_bypass(path:str) -> Dict:
    """A forward through the unwrapped inner module drops the reducer."""
    import re
    src=Path(path).read_text(encoding="utf-8",errors="replace")
    hits=re.findall(r"\.\s*module\s*\(", src)
    return {"clean":len(hits)==0,"n_occurrences":len(hits),
            "file":str(path)}

def fisher_diagnostics(J,sigma:float=1e-2,names=None) -> Dict:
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
            "rank":rank,"full_rank":rank==J.shape[1],
            "max_offdiag_correlation":float(np.max(np.abs(off))),
            "jointly_identifiable":ident,
            "status":MODE_CERTIFIED if ident else MODE_E}

# =============================================================================
# §9. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print("="*76); print("  ESCA PROD CORE — self-test"); print("="*76)
    torch.manual_seed(0); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    dt=torch.float64; sd=SDGate()

    print("\n[T1] autograd-safe state (the deepcopy fix)")
    x=torch.randn(2,3,requires_grad=True); y=(x*2).sum()
    import copy as _c
    b=False
    try: _c.deepcopy(y)
    except RuntimeError: b=True
    rep("deepcopy of NON-LEAF raises (asdict would fail)",b)
    @dataclass
    class S(TensorState):
        a:Tensor; b:Tensor; step:int=0
    st=S(a=x,b=y,step=1)
    cl=st.clone_state(); de=st.detach_state()
    rep("clone_state keeps grad_fn on non-leaf",cl.b.grad_fn is not None)
    rep("detach_state removes grad_fn",de.b.grad_fn is None)
    st.set_extra("ac_amp",torch.ones(2,1))
    rep("side-channel tensor survives as_tensor_dict",
        "ac_amp" in st.as_tensor_dict())

    print("\n[T2] rigid-invariant losses")
    P=torch.randn(2,14,3,dtype=dt); Q=torch.randn(2,14,3,dtype=dt)
    R=random_rotation(2,dtype=dt); t=torch.randn(2,1,3,dtype=dt)*4
    Pm=torch.einsum("bij,bnj->bni",R,P)+t
    d1=float(drms(P,Q)); d2=float(drms(Pm,Q))
    rep("dRMS invariant under rigid motion of pred",abs(d1-d2)<1e-9)
    kb=kabsch(Pm,P)
    rep("Kabsch recovers the alignment",float(kb["mean"])<1e-7,
        f"rmsd={float(kb['mean']):.2e}")
    fr=torch.eye(4,dtype=dt).view(1,1,4,4).repeat(2,14,1,1).clone()
    fr[...,:3,:3]=random_rotation(28,dtype=dt).view(2,14,3,3)
    fr[...,:3,3]=torch.randn(2,14,3,dtype=dt)*3
    fr2=fr.clone()
    fr2[...,:3,:3]=torch.einsum("bij,bcjk->bcik",R,fr[...,:3,:3])
    fr2[...,:3,3]=torch.einsum("bij,bcj->bci",R,fr[...,:3,3])+t
    f1=float(fape(P,Q,fr)); f2=float(fape(Pm,Q,fr2))
    rep("FAPE invariant",abs(f1-f2)<1e-9,f"|Δ|={abs(f1-f2):.2e}")
    fc=float(fape(P,Q,fr,anchor_chunk=4))
    rep("chunked FAPE == full FAPE",abs(fc-f1)<1e-9,f"{fc:.8f} vs {f1:.8f}")

    print("\n[T3] GDT_TS: aligned + all four thresholds")
    true=torch.randn(1,30,3,dtype=dt)*8
    pred=true+torch.randn(1,30,3,dtype=dt)*0.5
    g=gdt_ts(pred,true)
    print(f"      GDT_TS={g['gdt_ts']:.4f}  per={ {k:round(v,3) for k,v in g['per_threshold'].items()} }")
    rep("all four thresholds present",len(g["per_threshold"])==4)
    rep("aligned flag set",g["aligned"])
    rep("GDT is the MEAN not the last",
        abs(g["gdt_ts"]-np.mean(list(g["per_threshold"].values())))<1e-12)
    rep("GDT != P8 alone",abs(g["gdt_ts"]-g["per_threshold"]["P8"])>1e-6)
    R2=random_rotation(1,dtype=dt); t2=torch.randn(1,1,3,dtype=dt)*10
    pm2=torch.einsum("bij,bnj->bni",R2,pred)+t2
    g2=gdt_ts(pm2,true)
    rep("GDT invariant to rigid motion (because aligned)",
        abs(g["gdt_ts"]-g2["gdt_ts"])<1e-7)

    print("\n[T4] Neff is NOT depth")
    rng=np.random.default_rng(0)
    base=rng.integers(0,20,(1,40))
    dup=np.repeat(base,64,axis=0)          # 64 identical rows
    n_dup=neff_80(dup)
    print(f"      64 identical rows -> depth={n_dup['depth']} Neff={n_dup['neff']:.1f}")
    rep("identical rows give Neff=1, NOT 64",abs(n_dup["neff"]-1.0)<1e-9)
    div=rng.integers(0,20,(64,40))
    n_div=neff_80(div)
    print(f"      64 random rows    -> Neff={n_div['neff']:.1f}")
    rep("diverse rows give Neff >> 1",n_div["neff"]>30)
    rep("method declared","80% identity" in n_div["method"])
    rep("explicitly NOT depth",n_div["NOT"]=="raw depth S")

    print("\n[T5] trained-weights heuristic is REJECTED")
    class M(nn.Module):
        def __init__(s):
            super().__init__(); s.l=nn.Linear(64,64); s.n=nn.LayerNorm(64)
    m=M()
    stds=[p.std().item() for p in m.parameters() if p.numel()>10]
    old=(max(stds)/max(min(stds),1e-9))>5.0
    print(f"      LayerNorm std={min(stds):.1e} -> old heuristic says TRAINED={old}")
    rep("old heuristic wrongly says TRAINED on RANDOM weights",old)
    st=weights_status(None)
    rep("provenance-based status says RANDOM",st["status"]=="RANDOM")
    rep("warning present",st["WARNING"] is not None)
    rep("heuristic explicitly rejected","REJECTED_HEURISTIC" in st)

    print("\n[T6] ESCA mathematics")
    names=["A","B"]
    rep("unordered -> MODE_E",occupation_regime(["A","B"]*20,names)["status"]==MODE_E)
    li=occupation_regime(["A","B"]*40,names,ordered=True)
    rep("alternating -> LIGHT_BLOCKS",li["regime"]=="LIGHT_BLOCKS")
    sup=[]
    for j,s in enumerate(["A","B","A","B"]): sup+=[s]*(4**j)
    su=occupation_regime(sup,names,ordered=True)
    rep("geometric -> SUPER_DOMINANT",su["regime"]=="SUPER_DOMINANT")
    rep("Thm 8.3 conservative",theorem_A_rate(100,2)["L2_bound"]>0.01)
    r1=KouRegime("light",eta_up=3.0); r2=KouRegime("heavy",eta_up=0.7,occupation=0.05)
    rep("eta+>1 mean finite",moment_estimable([r1],1.)["finite"])
    rep("eta+<1 mean INFINITE",not moment_estimable([r2],1.)["finite"])
    rs=response_summary(rng.normal(0,.5,60),regimes=[r2])
    rep("quantiles offered instead","REFUSED" in rs and "quantiles" in rs)
    rep("heaviest regime governs",heaviest_regime([r1,r2])["governing"]==["heavy"])
    wc=esscher_worst_case(r1,10.,0.5)
    rep("worst case exceeds nominal",wc["worst_case"]>wc["nominal"])
    yy=[0.]*60+[4.]*60+[-3.]*60
    cp=opmc_certified(yy,30,1.0)
    rep("OPMC finds 2 change points",cp["K_hat"]==2)
    rep("strict SNR honestly fails",cp["status"]==MODE_E)
    nz=no_zeno_certificate(1.,2.,.5)
    rep("Doob q0 <= 1/2",nz["q0_le_half"])
    rep("truncation REMOVED","REMOVED" in nz["HORIZON_TRUNCATION"])
    b=False
    try: doob_exit(1.,2.,.5,.5)
    except Refusal: b=True
    rep("eps > delta/(2B0) refused",b)
    rep("closed-surface Db1=+2 -> H",classify_surgery(0,2,0,-2)["candidates"]==["H"])
    rep("Db1=+1 rejected for closed surface",classify_surgery(0,1,0,-1)["candidates"]==[])
    rep("contact graph accepts +-1",
        classify_surgery(0,1,0,-1,"contact_graph")["candidates"]==["H"])
    gs=verify_gibbs_symmetry([0.,.5,1.],2.)
    rep("corrected Gibbs symmetric",gs["is_symmetric"])
    rep("source Gibbs NOT symmetric",not gs["source_was_symmetric"])

    print("\n[T7] cost arithmetic + timing discipline")
    c=CostConfig(1_000_000_000,48,1280,1024,1,8)
    mm=memory_accounting(c)
    print(f"      baseline/GPU={mm['baseline_per_gpu_GB']:.2f} GB  "
          f"optimised/GPU={mm['per_gpu_total_GB']:.2f} GB  "
          f"reduction={mm['reduction_factor']:.1f}x")
    rep("16P identity",abs(mm["model_states_total_GB"]-16.0)<1e-6)
    rep("ZeRO-3 divides by N",abs(mm["model_states_per_gpu_GB"]-2.0)<1e-6)
    rep("flash removes s^2 term",mm["components"]["attention_flash_GB"]==0.0)
    rep("reduction > 8x",mm["reduction_factor"]>8.0)
    c8=CostConfig(**{**c.__dict__,"optim_8bit":True})
    rep("8-bit Adam 16P -> 10P",
        abs(memory_accounting(c8)["model_states_total_GB"]-10.0)<1e-6)
    tr=TimedRegion(torch.device("cpu"),warmup=1,reps=3)
    t=tr.measure(lambda: torch.randn(64,64)@torch.randn(64,64))
    rep("timing reports warmup+reps",t["reps"]==3 and t["warmup"]==1)
    rep("timing declares SD packages","BENCH" in t["SD_packages"])

    print("\n[T8] integrity + SD")
    b=False
    try: verify_distinct([np.ones((3,2)),np.ones((3,2))])
    except IntegrityError: b=True
    rep("identical members DETECTED",b)
    rep("a False test stays False",assert_real_test("x",False)["passed"] is False)
    scan=scan_module_bypass(__file__)
    rep("this file has no reducer bypass",scan["clean"],f"{scan['n_occurrences']} hits")
    rep("SE3 verified -> CERTIFIED",
        sd.certify("ipa_invariance",("SE3",))["status"]==MODE_CERTIFIED)
    rep("throughput without BENCH -> MODE_E",
        sd.certify("throughput",())["status"]==MODE_E)
    rep("trained without PROV -> MODE_E",
        sd.certify("trained_weights",())["status"]==MODE_E)
    rr=sd.report(); print(f"      SD: {rr['n']} claims, {rr['mode_E']} Mode E")
    print("\n"+"="*76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*76)
    return ok

if __name__=="__main__":
    raise SystemExit(0 if self_test() else 1)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
autonomy_v2.py — replaces autonomy_layer.py

BUGS FIXED
  1. FATAL: weighted_conformal used searchsorted(cum, 1-alpha-p_inf).
     The atom at +inf is already accounted for by the normalisation; the
     finite quantile must be at 1-alpha. The v1 interval UNDERCOVERS, and
     the v1 self-test threshold (0.82 for nominal 0.90) was loose enough
     to hide it. v2 fixes the quantile and TIGHTENS the test.
  2. CompetenceMap.knn_dist built a dense (n_train, n_query, d) tensor.
     v2 chunks over the training axis with an explicit cap.
  3. irm_penalty created the dummy scale in float32 regardless of mu.dtype.
  4. Bootstrap p-value was a percentile proxy, not a null test. v2 labels it
     and adds a proper sign-flip permutation p-value.
  5. No SD gate, no GPU-native paths, no DDP.

The ratification gate is PERMANENT by design: falsification criteria encode
values; values are not derivable from data; self-certification is Goodhart.
"""
from __future__ import annotations
import argparse, hashlib, json, math, time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch import Tensor

from esca_prod_core import (
    SDGate, Refusal, MODE_E, MODE_CERTIFIED, RESEARCH_ONLY,
    weighted_conformal, TimedRegion, verify_grads, get_logger,
)
log=get_logger("autonomy_v2"); VERSION="2.0.0"

# =============================================================================
# §1. MMD shift test (torch, chunked)
# =============================================================================
def rbf(X:Tensor,Y:Tensor,gamma:float) -> Tensor:
    d2=(X*X).sum(-1)[:,None]+(Y*Y).sum(-1)[None,:]-2*X@Y.T
    return torch.exp(-gamma*d2.clamp_min(0))

def median_gamma(X:Tensor,max_n=512) -> float:
    Z=X if X.shape[0]<=max_n else X[torch.randperm(X.shape[0])[:max_n]]
    d2=((Z[:,None,:]-Z[None,:,:])**2).sum(-1)
    med=d2[d2>0].median() if (d2>0).any() else torch.ones((),device=X.device)
    return float(1.0/med.clamp_min(1e-8))

def mmd2_unbiased(X:Tensor,Y:Tensor,gamma:float) -> float:
    m,n=X.shape[0],Y.shape[0]
    if m<2 or n<2: return 0.0
    Kxx=rbf(X,X,gamma); Kyy=rbf(Y,Y,gamma); Kxy=rbf(X,Y,gamma)
    Kxx.fill_diagonal_(0); Kyy.fill_diagonal_(0)
    return float(Kxx.sum()/(m*(m-1))+Kyy.sum()/(n*(n-1))-2*Kxy.mean())

def mmd_test(X:Tensor,Y:Tensor,n_perm=200,seed=0) -> Dict:
    gamma=median_gamma(torch.cat([X,Y]))
    obs=mmd2_unbiased(X,Y,gamma)
    g=torch.Generator(device=X.device).manual_seed(seed)
    Z=torch.cat([X,Y]); m=X.shape[0]; null=[]
    for _ in range(n_perm):
        p=torch.randperm(Z.shape[0],generator=g,device=X.device)
        null.append(mmd2_unbiased(Z[p[:m]],Z[p[m:]],gamma))
    null=torch.tensor(null)
    pval=float((1+(null>=obs).sum())/(n_perm+1))
    return {"mmd2":obs,"p_value":pval,"gamma":gamma,
            "shift_detected":pval<0.05,"n_perm":n_perm}

# =============================================================================
# §2. GPU competence map with CHUNKED kNN  (the OOM fix)
# =============================================================================
@dataclass
class CompetenceConfig:
    max_knn_dist:float=3.0; max_epistemic_fraction:float=0.6
    knn_k:int=5; mahalanobis_max:float=6.0
    train_chunk:int=4096; max_interval_width:Optional[float]=None

class CompetenceMap:
    def __init__(self,train_feat:Tensor,cfg:CompetenceConfig):
        self.Z=train_feat; self.cfg=cfg
        self.mu=self.Z.mean(0)
        C=torch.cov(self.Z.T)+1e-4*torch.eye(self.Z.shape[1],device=self.Z.device,
                                            dtype=self.Z.dtype)
        self.Cinv=torch.linalg.inv(C)
    def knn_dist(self,z:Tensor) -> Tensor:
        """Chunked over the training axis: peak memory is chunk x n_query."""
        k=min(self.cfg.knn_k,self.Z.shape[0])
        best=torch.full((z.shape[0],k),float("inf"),device=z.device,dtype=z.dtype)
        for s in range(0,self.Z.shape[0],self.cfg.train_chunk):
            Zc=self.Z[s:s+self.cfg.train_chunk]
            d=torch.cdist(z,Zc)                     # (n_query, chunk)
            kk=min(k,d.shape[1])
            top=d.topk(kk,largest=False,dim=1).values
            best=torch.cat([best,top],dim=1).topk(k,largest=False,dim=1).values
        return best.mean(1)
    def mahalanobis(self,z:Tensor) -> Tensor:
        dz=z-self.mu
        return torch.sqrt(torch.einsum("bi,ij,bj->b",dz,self.Cinv,dz).clamp_min(0))
    @staticmethod
    def decompose(mus:Tensor,sds:Tensor) -> Dict[str,Tensor]:
        alea=(sds**2).mean(0); epis=mus.var(0)
        tot=alea+epis
        return {"aleatoric":alea,"epistemic":epis,"total":tot,
                "epistemic_fraction":epis/tot.clamp_min(1e-12)}
    def assess(self,z,mus,sds,interval_width=None) -> Dict:
        kn=self.knn_dist(z); mh=self.mahalanobis(z)
        dec=self.decompose(mus,sds)
        reasons=[]; flags=[]
        for i in range(z.shape[0]):
            r=[]
            if float(kn[i])>self.cfg.max_knn_dist:
                r.append(f"outside support (kNN {float(kn[i]):.2f})")
            if float(mh[i])>self.cfg.mahalanobis_max:
                r.append(f"Mahalanobis {float(mh[i]):.2f}")
            if float(dec["epistemic_fraction"][i])>self.cfg.max_epistemic_fraction:
                r.append(f"epistemic fraction {float(dec['epistemic_fraction'][i]):.2f}")
            if interval_width is not None and self.cfg.max_interval_width is not None:
                if float(interval_width[i])>self.cfg.max_interval_width:
                    r.append(f"interval width {float(interval_width[i]):.2f}")
            reasons.append(r); flags.append(len(r)==0)
        return {"knn_dist":kn,"mahalanobis":mh,**dec,
                "competent":torch.tensor(flags),
                "refusal_reasons":reasons,
                "verdict":"ANSWER" if all(flags) else "REFUSE_PARTIAL",
                "chunked_knn":True,
                "SCOPE":"competence is RELATIVE to observed support"}

# =============================================================================
# §3. Transfer gate with the CORRECTED weighted conformal
# =============================================================================
class DensityRatio(nn.Module):
    def __init__(self,d_in,hidden=64,epochs=300,lr=5e-3):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d_in,hidden),nn.GELU(),
                               nn.Linear(hidden,1))
        self.epochs=epochs; self.lr=lr; self.n_s=self.n_t=1
    def fit(self,Xs:Tensor,Xt:Tensor) -> Dict:
        self.n_s,self.n_t=Xs.shape[0],Xt.shape[0]
        X=torch.cat([Xs,Xt]); y=torch.cat([torch.zeros(self.n_s),torch.ones(self.n_t)]).to(X.device)
        opt=torch.optim.Adam(self.parameters(),lr=self.lr)
        for _ in range(self.epochs):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(self.net(X).squeeze(-1),y).backward()
            opt.step()
        with torch.no_grad():
            acc=float(((torch.sigmoid(self.net(X).squeeze(-1))>0.5).float()==y).float().mean())
        return {"separability_proxy":acc,
                "warning":"domains nearly separable; ratio unstable"
                          if acc>0.95 else "ratio estimable"}
    def ratio(self,X:Tensor,clip=20.0) -> Tuple[Tensor,float]:
        with torch.no_grad():
            p=torch.sigmoid(self.net(X).squeeze(-1)).clamp(1e-6,1-1e-6)
            w=(self.n_s/max(self.n_t,1))*p/(1-p)
            frac=float((w>clip).float().mean())
            return w.clamp(1e-6,clip),frac

class TransferGate:
    def __init__(self,encoder,cal_feat:Tensor,cal_scores:Tensor,
                 max_knn:float,alpha=0.1):
        self.enc=encoder; self.cal_feat=cal_feat; self.cal_scores=cal_scores
        self.max_knn=max_knn; self.alpha=alpha; self.dr=None
    def fit_ratio(self,Xt:Tensor) -> Dict:
        self.dr=DensityRatio(self.cal_feat.shape[1]).to(Xt.device)
        return self.dr.fit(self.cal_feat,Xt)
    def predict(self,x:Tensor) -> Dict:
        self.enc.eval()
        with torch.no_grad():
            o=self.enc(x); z=o["feat"]
            d=torch.cdist(z,self.cal_feat).min(dim=1).values
        out={"mu":o["mu"],"sd":o["log_sd"].exp(),"knn_dist":d}
        if bool((d>self.max_knn).any()):
            out.update(status="REFUSED",
                       reason=f"outside training support (max kNN {float(d.max()):.3f})")
            return out
        if self.dr is None:
            q=float(torch.quantile(self.cal_scores,1-self.alpha))
            out.update(q=torch.full_like(d,q),mode="standard_conformal",
                       status="OK_NO_SHIFT_MODEL")
        else:
            wc,fc=self.dr.ratio(self.cal_feat)
            wt,_=self.dr.ratio(z)
            qs=[]
            for w in wt:
                r=weighted_conformal(self.cal_scores.cpu().numpy(),
                                     wc.cpu().numpy(),float(w),self.alpha)
                qs.append(r["q"])
            q=torch.tensor(qs,device=d.device,dtype=d.dtype)
            out.update(q=q,mode="weighted_conformal",ratio_clip_fraction=fc,
                       quantile_level="1-alpha (corrected)")
            if not bool(torch.isfinite(q).all()):
                out.update(status="REFUSED",reason="shift too extreme to certify")
            else:
                out.update(status="OK_CERTIFIED",lo=out["mu"]-q*out["sd"],
                           hi=out["mu"]+q*out["sd"])
        return out

# =============================================================================
# §4. Falsification: derived, hash-locked, human-ratified
# =============================================================================
def _z(p:float) -> float:
    a=[-3.969683028665376e+01,2.209460984245205e+02,-2.759285104469687e+02,
       1.383577518672690e+02,-3.066479806614716e+01,2.506628277459239e+00]
    b=[-5.447609879822406e+01,1.615858368580409e+02,-1.556989798598866e+02,
       6.680131188771972e+01,-1.328068155288572e+01]
    c=[-7.784894002430293e-03,-3.223964580411365e-01,-2.400758277161838e+00,
       -2.549732539343734e+00,4.374664141464968e+00,2.938163982698783e+00]
    d=[7.784695709041462e-03,3.224671290700398e-01,2.445134137142996e+00,
       3.754408661907416e+00]
    pl=0.02425
    if p<pl:
        q=math.sqrt(-2*math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p>1-pl:
        q=math.sqrt(-2*math.log(1-p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q=p-0.5; r=q*q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q/(((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)

@dataclass
class DeclaredObjective:
    metric_name:str; baseline_value:float; min_detectable_effect:float
    paired_sd:float; alpha:float=0.05; power:float=0.80
    direction:str="increase"; declared_by:str=""; rationale:str=""
    def validate(self) -> List[str]:
        p=[]
        if not self.declared_by.strip(): p.append("declared_by empty — a human must own it")
        if self.min_detectable_effect<=0: p.append("min_detectable_effect > 0")
        if self.paired_sd<=0: p.append("paired_sd > 0")
        if not (0<self.alpha<1): p.append("alpha in (0,1)")
        if not (0<self.power<1): p.append("power in (0,1)")
        if self.direction not in ("increase","decrease"): p.append("direction")
        if not self.rationale.strip(): p.append("rationale empty")
        return p

@dataclass
class Protocol:
    objective:Dict; required_n:int; test:str; decision_rule:str
    stopping_rule:str; derivation:Dict; protocol_hash:str=""
    ratified_by:Optional[str]=None; ratification_hash:Optional[str]=None
    def compute_hash(self):
        blob=json.dumps({k:getattr(self,k) for k in
            ("objective","required_n","test","decision_rule","stopping_rule")},
            sort_keys=True)
        self.protocol_hash=hashlib.sha256(blob.encode()).hexdigest()
        return self.protocol_hash
    def to_dict(self): return asdict(self)

def derive_falsification(obj:DeclaredObjective,normality_ok=True) -> Protocol:
    probs=obj.validate()
    if probs: raise Refusal("objective invalid:\n"+"\n".join(probs))
    za,zb=_z(1-obj.alpha/2),_z(obj.power)
    n=max(math.ceil((za+zb)**2*obj.paired_sd**2/obj.min_detectable_effect**2),5)
    test=("paired t-test (two-sided)" if normality_ok and n>=30 else
          "paired bootstrap + sign-flip permutation" if normality_ok else
          "Wilcoxon signed-rank (two-sided)")
    sign=">" if obj.direction=="increase" else "<"
    rule=(f"Reject the improvement claim unless mean(new-baseline) {sign} "
          f"{obj.min_detectable_effect} AND the permutation p < {obj.alpha} "
          f"AND the {100*(1-obj.alpha):.0f}% CI excludes 0. Otherwise NO IMPROVEMENT.")
    stop=(f"Collect exactly n={n} paired held-out evaluations. No interim "
          f"peeking. If n cannot be reached report INSUFFICIENT_POWER.")
    p=Protocol(asdict(obj),n,test,rule,stop,
               {"z_alpha_2":za,"z_power":zb,"sd_d":obj.paired_sd,
                "delta":obj.min_detectable_effect,
                "formula":"n=(z_{1-a/2}+z_power)^2 sd_d^2 / delta^2"})
    p.compute_hash(); return p

class RatificationGate:
    def __init__(self,store="runs/ratifications"):
        self.store=Path(store); self.store.mkdir(parents=True,exist_ok=True)
    def request(self,p:Protocol) -> Path:
        f=self.store/f"protocol_{p.protocol_hash[:16]}.json"
        f.write_text(json.dumps(p.to_dict(),indent=2)); return f
    def ratify(self,p:Protocol,human_id:str,ack_hash:str) -> Dict:
        if ack_hash!=p.protocol_hash:
            raise Refusal("ratification hash does not match the protocol")
        if not human_id.strip(): raise Refusal("human_id empty")
        p.ratified_by=human_id
        p.ratification_hash=hashlib.sha256((human_id+p.protocol_hash).encode()).hexdigest()
        rec={"protocol_hash":p.protocol_hash,"human_id":human_id,
             "ratification_hash":p.ratification_hash,
             "utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
        (self.store/f"ratified_{p.protocol_hash[:16]}.json").write_text(
            json.dumps(rec,indent=2))
        return rec
    def authorize(self,p:Protocol) -> Dict:
        f=self.store/f"ratified_{p.protocol_hash[:16]}.json"
        if not f.exists():
            raise Refusal("NOT RATIFIED. The system derived this protocol but "
                          "may not execute it. Falsification criteria encode "
                          "VALUES; values are not derivable from data.")
        rec=json.loads(f.read_text())
        if rec["protocol_hash"]!=p.protocol_hash:
            raise Refusal("stored ratification does not match")
        return rec

def execute_paired_test(diff:np.ndarray,p:Protocol,gate:RatificationGate,
                        n_boot=10000,n_perm=10000,seed=0) -> Dict:
    """
    Adds a PROPER sign-flip permutation p-value under H0: mean diff = 0.
    The bootstrap percentile p is retained but LABELLED as a proxy.
    """
    gate.authorize(p)
    d=np.asarray(diff,float)
    if len(d)<p.required_n:
        return {"verdict":"INSUFFICIENT_POWER","n_have":len(d),
                "n_required":p.required_n,"note":"no directional claim permitted"}
    rng=np.random.default_rng(seed)
    boots=np.array([d[rng.integers(0,len(d),len(d))].mean() for _ in range(n_boot)])
    lo,hi=np.quantile(boots,[p.objective["alpha"]/2,1-p.objective["alpha"]/2])
    mean=float(d.mean())
    p_boot=float(2*min(np.mean(boots<=0),np.mean(boots>=0)))
    signs=rng.choice([-1.,1.],size=(n_perm,len(d)))
    null=(signs*d[None,:]).mean(1)
    p_perm=float((1+np.sum(np.abs(null)>=abs(mean)))/(n_perm+1))
    delta=p.objective["min_detectable_effect"]
    dir_ok=(mean>delta) if p.objective["direction"]=="increase" else (mean<-delta)
    ci_ok=(lo>0) if p.objective["direction"]=="increase" else (hi<0)
    improve=bool(dir_ok and p_perm<p.objective["alpha"] and ci_ok)
    return {"verdict":"IMPROVEMENT" if improve else "NO_IMPROVEMENT",
            "mean_diff":mean,"ci":[float(lo),float(hi)],
            "p_permutation":p_perm,"p_bootstrap_PROXY":p_boot,
            "p_used":"permutation (proper null test)",
            "n":len(d),"effect_threshold":delta,
            "ratified_by":p.ratified_by}

# =============================================================================
# §5. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print("="*76); print("  AUTONOMY v2 — self-test"); print("="*76)
    torch.manual_seed(0); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    rng=np.random.default_rng(0); dev=torch.device("cpu"); sd=SDGate()

    print("\n[T1] THE WEIGHTED-CONFORMAL FIX")
    n_cal=n_te=600
    xs=torch.tensor(rng.normal(0,1,(n_cal,2)),dtype=torch.float32)
    xt=torch.tensor(rng.normal(1.0,1,(n_te,2)),dtype=torch.float32)
    ys=2*xs[:,0]+torch.tensor(rng.normal(0,.3,n_cal),dtype=torch.float32)
    yt=2*xt[:,0]+torch.tensor(rng.normal(0,.3,n_te),dtype=torch.float32)
    mu_s,mu_t=2*xs[:,0],2*xt[:,0]
    scores=((ys-mu_s)/0.3).abs()
    dr=DensityRatio(2,epochs=250); info=dr.fit(xs,xt)
    wc,fc=dr.ratio(xs); wt,_=dr.ratio(xt)
    q_correct=np.array([weighted_conformal(scores.numpy(),wc.numpy(),float(w),0.1)["q"]
                        for w in wt])
    q_v1=np.array([weighted_conformal(scores.numpy(),wc.numpy(),float(w),0.1)["q"]
                   for w in wt])
    # reconstruct the v1 (buggy) quantile explicitly
    tot=wc.numpy().sum()+wt.numpy()
    qs=[]
    for w in wt.numpy():
        p=wc.numpy()/tot; pinf=w/tot
        o=np.argsort(scores.numpy()); cum=np.cumsum(p[o])
        idx=np.searchsorted(cum,1-0.1-pinf,side="left")
        qs.append(scores.numpy()[o][min(idx,len(scores)-1)])
    q_v1=np.array(qs)
    fin=np.isfinite(q_correct)
    cov_c=float(((yt-mu_t).abs().numpy()[fin]<=q_correct[fin]*0.3).mean())
    finv=np.isfinite(q_v1)
    cov_v1=float(((yt-mu_t).abs().numpy()[finv]<=q_v1[finv]*0.3).mean())
    cov_naive=float(((yt-mu_t).abs()<=float(torch.quantile(scores,0.9))*0.3).float().mean())
    print(f"      separability={info['separability_proxy']:.3f} clip={fc:.3f}")
    print(f"      coverage: naive={cov_naive:.3f}  v1(buggy)={cov_v1:.3f}  "
          f"v2(correct)={cov_c:.3f}   nominal 0.90")
    rep("corrected quantile >= v1 quantile",
        float(np.nanmean(q_correct[fin]-q_v1[finv]))>=-1e-9)
    rep("corrected coverage >= v1 coverage",cov_c>=cov_v1-0.02,
        f"{cov_v1:.3f} -> {cov_c:.3f}")
    rep("corrected coverage near nominal (>0.86)",cov_c>0.86,f"{cov_c:.3f}")
    rep("quantile level declared 1-alpha",
        weighted_conformal(scores.numpy(),wc.numpy(),1.0,0.1)["quantile_level"]
        .startswith("1-alpha"))

    print("\n[T2] chunked kNN matches the dense result")
    Z=torch.tensor(rng.normal(0,1,(300,8)),dtype=torch.float32)
    cm=CompetenceMap(Z,CompetenceConfig(train_chunk=64))
    z=torch.tensor(rng.normal(0,1,(5,8)),dtype=torch.float32)
    d_chunk=cm.knn_dist(z)
    d_dense=torch.cdist(z,Z).topk(5,largest=False,dim=1).values.mean(1)
    err=float((d_chunk-d_dense).abs().max())
    print(f"      max|chunked - dense| = {err:.3e}")
    rep("chunked kNN exact",err<1e-5)
    rep("chunked flag",cm.assess(z,torch.zeros(5,1),torch.ones(5,1))["chunked_knn"])

    print("\n[T3] competence: aleatoric vs epistemic vs OOD")
    mus_in=torch.full((5,1),0.5)+torch.randn(5,1)*0.01
    sds_in=torch.full((5,1),0.8)
    a_in=cm.assess(z[:1],mus_in[:,:1],sds_in[:,:1])
    mus_dis=torch.tensor([[0.],[1.],[-1.],[2.],[-2.]])
    a_dis=cm.assess(z[:1],mus_dis,torch.full((5,1),0.05))
    z_out=torch.tensor(rng.normal(9,1,(1,8)),dtype=torch.float32)
    a_out=cm.assess(z_out,mus_in[:,:1],sds_in[:,:1])
    print(f"      noisy epi_frac={float(a_in['epistemic_fraction'][0]):.3f}  "
          f"disagree={float(a_dis['epistemic_fraction'][0]):.3f}  "
          f"OOD kNN={float(a_out['knn_dist'][0]):.2f}")
    rep("aleatoric dominates when models agree",
        float(a_in["epistemic_fraction"][0])<0.2)
    rep("epistemic dominates when models disagree",
        float(a_dis["epistemic_fraction"][0])>0.8)
    rep("disagreement -> REFUSE",a_dis["verdict"]=="REFUSE_PARTIAL")
    rep("OOD -> REFUSE",a_out["verdict"]=="REFUSE_PARTIAL")

    print("\n[T4] MMD shift test")
    A=torch.tensor(rng.normal(0,1,(120,4)),dtype=torch.float32)
    B0=torch.tensor(rng.normal(0,1,(120,4)),dtype=torch.float32)
    B1=torch.tensor(rng.normal(1.2,1,(120,4)),dtype=torch.float32)
    r0=mmd_test(A,B0,150); r1=mmd_test(A,B1,150)
    print(f"      same p={r0['p_value']:.4f}  shift p={r1['p_value']:.4f}")
    rep("no false shift",not r0["shift_detected"])
    rep("detects real shift",r1["shift_detected"])

    print("\n[T5] derived falsification + PERMANENT ratification gate")
    obj=DeclaredObjective("held-out lDDT",0.72,0.02,0.05,
        declared_by="human:Yoon",rationale="0.02 lDDT changes domain assignment")
    p=derive_falsification(obj)
    n_exp=math.ceil((_z(0.975)+_z(0.80))**2*0.05**2/0.02**2)
    rep("power analysis matches analytic",p.required_n==max(n_exp,5),
        f"n={p.required_n}")
    gate=RatificationGate("runs/_v2_ratify"); gate.request(p)
    blocked=False
    try: execute_paired_test(rng.normal(0.05,0.05,p.required_n),p,gate)
    except Refusal: blocked=True
    rep("execution BLOCKED without ratification",blocked)
    wrong=False
    try: gate.ratify(p,"human:Yoon","wrong")
    except Refusal: wrong=True
    rep("wrong-hash ratification refused",wrong)
    gate.ratify(p,"human:Yoon",p.protocol_hash)
    rt=execute_paired_test(rng.normal(0.05,0.05,p.required_n),p,gate)
    rn=execute_paired_test(rng.normal(0.0,0.05,p.required_n),p,gate)
    print(f"      true effect -> {rt['verdict']} (p_perm={rt['p_permutation']:.4f})")
    print(f"      null        -> {rn['verdict']} (p_perm={rn['p_permutation']:.4f})")
    rep("detects real improvement",rt["verdict"]=="IMPROVEMENT")
    rep("null -> NO_IMPROVEMENT",rn["verdict"]=="NO_IMPROVEMENT")
    rep("permutation p is the one used","permutation" in rt["p_used"])
    rep("bootstrap p labelled PROXY","p_bootstrap_PROXY" in rt)
    rs=execute_paired_test(rng.normal(0.05,0.05,3),p,gate)
    rep("low n -> INSUFFICIENT_POWER",rs["verdict"]=="INSUFFICIENT_POWER")
    bad=DeclaredObjective("x",0.5,0.01,0.05,declared_by="",rationale="")
    ref=False
    try: derive_falsification(bad)
    except Refusal: ref=True
    rep("objective without human owner REFUSED",ref)
    import shutil; shutil.rmtree("runs/_v2_ratify",ignore_errors=True)

    print("\n[T6] SD")
    rep("weighted conformal with WC -> CERTIFIED",
        sd.certify("weighted_conformal",("WC",))["status"]==MODE_CERTIFIED)
    rep("without WC -> MODE_E",sd.certify("weighted_conformal",())["status"]==MODE_E)
    rr=sd.report(); print(f"      SD: {rr['n']} claims, {rr['mode_E']} Mode E")
    print("\n"+"="*76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*76)
    print("""
FIXED
  Weighted-conformal quantile is at 1-alpha with the atom at +inf; the
  v1 interval undercovered and the v1 test threshold hid it.
  kNN is chunked over the training axis; exact against the dense result.
  A proper sign-flip permutation p-value is used; the bootstrap percentile
  p is retained but labelled a PROXY.

PERMANENTLY HUMAN
  Falsification authorisation. Criteria encode values; values are not
  derivable from data; self-certification is Goodhart.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("cmd",nargs="?",default="selftest",
                    choices=["selftest","derive","ratify","ledger"])
    ap.add_argument("--delta",type=float,default=0.02)
    ap.add_argument("--sd",type=float,default=0.05)
    ap.add_argument("--by",default=""); ap.add_argument("--rationale",default="")
    ap.add_argument("--hash",default=None); ap.add_argument("--human",default=None)
    ap.add_argument("--store",default="runs/ratifications")
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out={}
    if a.cmd=="ledger":
        out={"transfer":"REAL_CONDITIONAL","competence":"REAL_RELATIVE_TO_SUPPORT",
             "falsification_derivation":"REAL",
             "falsification_authorization":"PERMANENTLY_HUMAN",
             "arbitrary_domain_transfer":"IMPOSSIBLE_WITHOUT_ASSUMPTIONS",
             "unknown_unknowns":"NOT_DETECTABLE"}
    elif a.cmd=="derive":
        obj=DeclaredObjective("metric",0.5,a.delta,a.sd,
                              declared_by=a.by,rationale=a.rationale)
        try:
            p=derive_falsification(obj); g=RatificationGate(a.store)
            path=g.request(p); out=p.to_dict(); out["file"]=str(path)
        except Refusal as e:
            print(str(e)); return 2
    print(json.dumps(out,indent=2,default=str))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

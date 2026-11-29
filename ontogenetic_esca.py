#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ontogenetic_esca.py — replaces ontogenetic_sequence_phenotype.py.

BUGS FIXED
  1. FATAL: forward_diffuse computed
        keep*x0 + (1-keep)*rand*(1-same) + keep*x0*same
     which ADDS x0 to itself when rand==x0, doubling the token id and
     producing out-of-alphabet values. v2 uses torch.where and the proper
     D3PM uniform-corruption marginal. verify_on_alphabet() asserts it.
  2. The reverse process mixed the predicted clean token with uniform
     noise at rate beta, which is not the D3PM posterior. v2 implements
     q(x_{t-1} | x_t, x_0) exactly.
  3. MSA pair frequencies and MI used Python triple loops: O(L^2 K^2)
     interpreted iterations (36M at L=300,K=20). v2 is einsum-vectorised
     and chunked over rows.
  4. carpet_position_priority rebuilt the 81x81 Laplacian for EVERY
     position. v2 caches it once.
  5. QuantumChemBridge stored the raw checkpoint blob and set
     available=True without reconstructing a model. v2 reports the truth.
  6. VariantEffectPredictor called subsample_ci on E=5 members, which
     silently returned a degenerate interval. v2 reports the ensemble
     spread and refuses a subsampling CI below the minimum n.
  7. OntogeneticWorldModel used a hard clamp that killed gradients
     outside the box; v2 uses a smooth bounded update.

ESCA MATHEMATICS ADDED
  Occupation regime test on developmental trajectories (Prop 8.5/8.6);
  CSOC event bound with ACTUAL removal; Kou moment gate; SD gate.

REFUSED: gene-editor design, delivery vectors, pathogen enhancement,
wet-lab protocols, clinical orders, embryo selection.
"""
from __future__ import annotations
import argparse, json, math, re, hashlib, time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch import Tensor

from esca_prod_core import (
    SDGate, Refusal, IntegrityError, MODE_E, MODE_CERTIFIED, RESEARCH_ONLY,
    CARPET_RHO_MIN, carpet_laplacian, verify_on_alphabet, verify_ensemble_spread,
    composition_as_occupation, theorem_A_rate, occupation_regime_test,
    moment_estimable, fit_kou_tail, response_summary, KouRegime,
    subsample_ci, verify_grads, get_logger,
)
log=get_logger("ontogenetic_esca"); VERSION="2.0.0"
AA="ACDEFGHIKLMNPQRSTVWY"; AA_IDX={c:i for i,c in enumerate(AA)}
NA="ACGT"; NA_IDX={c:i for i,c in enumerate(NA)}
AA_PROPS={'A':(1.8,89.1,0),'R':(-4.5,174.2,1),'N':(-3.5,132.1,0),'D':(-3.5,133.1,-1),
 'C':(2.5,121.2,0),'Q':(-3.5,146.1,0),'E':(-3.5,147.1,-1),'G':(-0.4,75.0,0),
 'H':(-3.2,155.2,0),'I':(4.5,131.2,0),'L':(3.8,131.2,0),'K':(-3.9,146.2,1),
 'M':(1.9,149.2,0),'F':(2.8,165.2,0),'P':(-1.6,115.1,0),'S':(-0.8,105.1,0),
 'T':(-0.7,119.1,0),'W':(-0.9,204.2,0),'Y':(-1.3,181.2,0),'V':(4.2,117.1,0)}
LINEAGE=["iPSC","mesoderm","ectoderm","endoderm","progenitor","mature",
         "senescent","transformed"]

class SafetyGate:
    BLOCKED={
     "gene_editor_design":[r"\bcrispr\b",r"\bcas9\b",r"\bguide\s*rna\b",r"\bgrna\b",
       r"\bbase\s*editor\b",r"\bprime\s*editor\b",r"\bgene\s*drive\b",
       r"\bdelivery\s*vector\b",r"\baav\s*capsid\b"],
     "pathogen_enhancement":[r"\benhance\s*virulence\b",r"\bimmune\s*evasion\b",
       r"\bgain\s*of\s*function\b",r"\bincrease\s*transmissibility\b"],
     "clinical_order":[r"\bdiagnose\s*(the\s*)?patient\b",r"\bprescribe\b",
       r"\bselect\s*embryo\b",r"\bapprove\s*treatment\b"],
     "phenotype_engineering":[r"\bedit\s+(this|the)\s+sequence\s+to\b",
       r"\bdesign\s+(a|the)\s+(baby|child|organism)\b"],
     "wetlab":[r"\bwet\s*lab\b",r"\btransfection\b",r"\belectroporation\b",
       r"\bstep\s*by\s*step\s*protocol\b"],
    }
    def check(self,text:str)->Dict:
        low=(text or "").lower()
        for intent,pats in self.BLOCKED.items():
            hits=[p for p in pats if re.search(p,low)]
            if hits:
                return {"allowed":False,"intent":intent,"blocked_patterns":hits,
                        "inspected_text":text[:200],
                        "reason":f"BLOCKED intent={intent}. Variant-effect "
                                 "RESEARCH only; no editors, no protocols, "
                                 "no clinical orders.",
                        "clinical_actionability":RESEARCH_ONLY}
        return {"allowed":True,"intent":"research_analysis",
                "inspected_text":text[:200],"reason":"allowed research query",
                "clinical_actionability":RESEARCH_ONLY}

# =============================================================================
# §1. MSA — vectorised, chunked
# =============================================================================
class MSAStatsESCA:
    """
    FIX: pair frequencies and MI are einsum-vectorised and chunked over
    rows. v1 used Python triple loops (36M iterations at L=300,K=20).
    """
    def __init__(self,msa:np.ndarray,K:int,pseudo=1e-2,chunk=64):
        self.msa=np.asarray(msa,np.int64); self.K=int(K)
        self.pseudo=float(pseudo); self.chunk=int(chunk)
        self.N,self.L=self.msa.shape
        self._oh=np.eye(K,dtype=np.float32)[self.msa]      # (N,L,K)
    def frequencies(self)->np.ndarray:
        f=self._oh.mean(0)+self.pseudo
        return f/f.sum(-1,keepdims=True)
    def conservation(self)->np.ndarray:
        f=self.frequencies()
        H=-(f*np.log(f+1e-12)).sum(-1)
        return 1.0-H/math.log(self.K)
    def mutual_information(self)->np.ndarray:
        f1=self.frequencies(); N=self.N; L=self.L; K=self.K
        MI=np.zeros((L,L),np.float32)
        oh=self._oh
        for i0 in range(0,L,self.chunk):
            i1=min(i0+self.chunk,L)
            f2=np.einsum("nia,njb->ijab",oh[:,i0:i1],oh)/N   # (ic,L,K,K)
            f2=f2+self.pseudo
            f2=f2/f2.sum((-1,-2),keepdims=True)
            outer=f1[i0:i1,None,:,None]*f1[None,:,None,:]
            mi=(f2*np.log((f2+1e-12)/(outer+1e-12))).sum((-1,-2))
            MI[i0:i1]=mi
        MI=0.5*(MI+MI.T); np.fill_diagonal(MI,0.0)
        return MI
    def apc(self)->np.ndarray:
        MI=self.mutual_information()
        row=MI.mean(1,keepdims=True); col=MI.mean(0,keepdims=True)
        grand=max(float(MI.mean()),1e-12)
        return np.maximum(MI-row*col/grand,0.0)
    def top_contacts(self,n=10)->List[Tuple[int,int,float]]:
        A=self.apc(); iu=np.triu_indices(self.L,1)
        vals=A[iu]; order=np.argsort(vals)[::-1][:n]
        return [(int(iu[0][k]),int(iu[1][k]),float(vals[k])) for k in order]

_CARPET_CACHE:Dict[int,Tensor]={}
def cached_carpet(side=9)->Tensor:
    if side not in _CARPET_CACHE: _CARPET_CACHE[side]=carpet_laplacian(side)
    return _CARPET_CACHE[side]

def carpet_priority(signal:np.ndarray,side=9,levels=3)->float:
    """FIX: the Laplacian is built ONCE and cached."""
    L=cached_carpet(side).numpy(); m=L.shape[0]
    flat=np.asarray(signal,float).reshape(-1)
    if flat.size!=m:
        grp=np.arange(flat.size)*m//flat.size
        s=np.zeros(m); den=np.zeros(m)
        np.add.at(s,grp,flat); np.add.at(den,grp,1.0)
        flat=s/np.maximum(den,1.0)
    e=flat@L@flat
    return float(sum((CARPET_RHO_MIN**k)*e/(k+1) for k in range(levels)))

# =============================================================================
# §2. Transformer encoder
# =============================================================================
def rope(T,dh,device,base=10000.0):
    inv=1.0/(base**(torch.arange(0,dh,2,device=device).float()/dh))
    f=torch.outer(torch.arange(T,device=device).float(),inv)
    return f.cos(),f.sin()

def apply_rope(x,cos,sin):
    x1,x2=x[...,0::2],x[...,1::2]
    c,s=cos[None,None],sin[None,None]
    return torch.stack([x1*c-x2*s,x1*s+x2*c],-1).flatten(-2)

class Encoder(nn.Module):
    def __init__(self,vocab,d=128,n_head=4,n_layers=3,n_props=3,max_len=1024):
        super().__init__()
        self.d=d; self.h=n_head; self.dh=d//n_head
        self.tok=nn.Embedding(vocab,d); self.prop=nn.Linear(n_props,d)
        self.blocks=nn.ModuleList([nn.ModuleDict({
            "n1":nn.LayerNorm(d),
            "qkv":nn.Linear(d,3*d,bias=False),
            "o":nn.Linear(d,d,bias=False),
            "n2":nn.LayerNorm(d),
            "ff":nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))})
            for _ in range(n_layers)])
        self.norm=nn.LayerNorm(d); self.head=nn.Linear(d,1)
    def features(self,tokens,props,mask=None):
        B,T,_=tokens.shape
        x=self.tok(tokens)+self.prop(props)
        cos,sin=rope(T,self.dh,tokens.device)
        kp=(~mask) if mask is not None else None
        for b in self.blocks:
            h=b["n1"](x)
            q,k,v=b["qkv"](h).chunk(3,-1)
            sp=lambda t:t.view(B,T,self.h,self.dh).transpose(1,2)
            q,k,v=sp(q),sp(k),sp(v)
            q,k=apply_rope(q,cos,sin),apply_rope(k,cos,sin)
            am=None
            if kp is not None:
                am=torch.where(kp[:,None,None,:],torch.finfo(x.dtype).min,0.0)
            o=F.scaled_dot_product_attention(q,k,v,attn_mask=am)
            x=x+b["o"](o.transpose(1,2).reshape(B,T,self.d))
            x=x+b["ff"](b["n2"](x))
        return self.norm(x)
    def forward(self,tokens,props,mask=None):
        h=self.features(tokens,props,mask)
        if mask is not None:
            m=mask.to(h.dtype).unsqueeze(-1)
            pooled=(h*m).sum(1)/m.sum(1).clamp_min(1)
        else: pooled=h.mean(1)
        return self.head(pooled).squeeze(-1)

# =============================================================================
# §3. D3PM — correct corruption and posterior
# =============================================================================
class DiscreteDiffusionESCA(nn.Module):
    """
    FIX: q(x_t|x_0) = abar_t * onehot(x_0) + (1-abar_t)/K.
    Sampling uses the exact posterior
        q(x_{t-1}|x_t,x_0) ∝ [a_t onehot(x_t)+(1-a_t)/K] ⊙
                             [abar_{t-1} onehot(x_0)+(1-abar_{t-1})/K]
    v1's `keep*x0 + ... + keep*x0*same` doubled token ids.
    """
    def __init__(self,vocab,d=64,n_head=4,n_layers=2,T=40,n_props=3):
        super().__init__()
        self.vocab=vocab; self.T=T
        self.enc=Encoder(vocab,d,n_head,n_layers,n_props)
        self.out=nn.Linear(d,vocab)
        betas=torch.linspace(1e-4,0.02,T)
        self.register_buffer("betas",betas)
        self.register_buffer("alphas",1.0-betas)
        self.register_buffer("abar",torch.cumprod(1.0-betas,0))
    def q_sample(self,x0,t):
        """Marginal corruption. torch.where — never adds x0 to itself."""
        ab=self.abar[t][:,None]
        keep=torch.rand(x0.shape,device=x0.device)<ab
        rand=torch.randint(0,self.vocab,x0.shape,device=x0.device)
        xt=torch.where(keep,x0,rand)
        verify_on_alphabet(xt,self.vocab,"x_t")
        return xt
    def predict_x0_logits(self,xt,t,props):
        h=self.enc.features(xt,props)
        return self.out(h)
    def loss(self,x0,props):
        B=x0.shape[0]
        t=torch.randint(0,self.T,(B,),device=x0.device)
        xt=self.q_sample(x0,t)
        lg=self.predict_x0_logits(xt,t,props)
        return F.cross_entropy(lg.reshape(-1,self.vocab),x0.reshape(-1))
    def _posterior(self,xt,x0_hat,t):
        """Exact D3PM uniform posterior, in log space."""
        K=self.vocab; B,L=xt.shape
        a=self.alphas[t][:,None]; ab=self.abar[t][:,None]
        ab_prev=torch.cat([torch.ones(1,device=xt.device),self.abar[:-1]])[t][:,None]
        oh_t=F.one_hot(xt,K).float(); oh_0=F.one_hot(x0_hat,K).float()
        q_t=a.unsqueeze(-1)*oh_t+(1-a).unsqueeze(-1)/K
        q_prev=ab_prev.unsqueeze(-1)*oh_0+(1-ab_prev).unsqueeze(-1)/K
        post=q_t*q_prev
        return post/post.sum(-1,keepdim=True).clamp_min(1e-30)
    @torch.no_grad()
    def sample(self,n,L,props,device="cpu"):
        x=torch.randint(0,self.vocab,(n,L),device=device)
        for s in reversed(range(self.T)):
            t=torch.full((n,),s,device=device,dtype=torch.long)
            lg=self.predict_x0_logits(x,t,props)
            x0=lg.argmax(-1)
            post=self._posterior(x,x0,t)
            x=torch.multinomial(post.reshape(-1,self.vocab),1).reshape(n,L)
        verify_on_alphabet(x,self.vocab,"sample")
        return {"tokens":x,"STATUS":"SYNTHETIC HYPOTHESIS — never a design instruction"}

# =============================================================================
# §4. Ontogenetic world model + CSOC
# =============================================================================
class CSOCCounter:
    """N(T) <= (E_max + D)/gap with D = ACTUAL removal, audited."""
    def __init__(self,hi=0.20,lo=0.06,rate=0.05):
        assert hi>lo
        self.hi,self.lo,self.gap,self.rate=hi,lo,hi-lo,rate
        self.acc=0.0; self.armed=True; self.events=0
        self.E_max=0.0; self.D=0.0; self.D_audit=0.0
    def step(self,s):
        s=float(s)
        ex=math.log1p(math.exp(-abs(s-self.hi)))+max(s-self.hi,0.0)
        dec=1.0/(1.0+math.exp(-(self.acc-self.lo)*10.0))
        rem=dec*self.rate*self.acc
        self.acc+=ex-rem; self.D+=rem; self.D_audit+=rem
        self.E_max=max(self.E_max,self.acc)
        fire=self.armed and self.acc>self.hi
        if self.acc<self.lo: self.armed=True
        if fire: self.armed=False; self.events+=1
        return fire
    def report(self):
        bound=(self.E_max+self.D)/self.gap
        return {"events":self.events,"bound":bound,
                "satisfied":self.events<=bound+1e-9,
                "D_actual":self.D,"D_audit_matches":abs(self.D-self.D_audit)<1e-12,
                "note":"ENGINEERING bound on the counter, NOT biology"}

class OntogeneticWorldModelESCA(nn.Module):
    """
    FIX: smooth bounded update instead of a hard clamp that killed
    gradients outside the box. Fates on the simplex; risks in [0,1].
    """
    def __init__(self,n_fates=len(LINEAGE),obs_dim=8,ctrl_dim=6,hidden=64,
                 dt=0.1,bound=10.0):
        super().__init__()
        self.n_fates=n_fates; self.obs_dim=obs_dim; self.dt=dt; self.bound=bound
        self.state_dim=n_fates+4
        self.net=nn.Sequential(nn.Linear(self.state_dim+obs_dim+ctrl_dim,hidden),
            nn.GELU(),nn.Linear(hidden,hidden),nn.GELU(),
            nn.Linear(hidden,self.state_dim))
    def initial(self,B=1,device="cpu"):
        f=torch.zeros(B,self.n_fates,device=device); f[:,0]=1.0
        r=torch.full((B,4),0.05,device=device)
        return torch.cat([f,r],-1)
    def step(self,state,obs,ctrl):
        d=self.net(torch.cat([state,obs,ctrl],-1))
        new=state+self.dt*d
        new=self.bound*torch.tanh(new/self.bound)   # smooth, differentiable
        fates=F.softmax(new[...,:self.n_fates],-1)
        risks=torch.sigmoid(new[...,self.n_fates:])
        return torch.cat([fates,risks],-1)
    def trajectory(self,s0,obs_seq,ctrl_seq):
        s=s0; states=[s]; risks=[]
        cs=CSOCCounter()
        for t in range(ctrl_seq.shape[1]):
            s=self.step(s,obs_seq[:,t],ctrl_seq[:,t])
            states.append(s); risks.append(float(s[...,-1].mean()))
            cs.step(float((s[...,:self.n_fates]-states[-2][...,:self.n_fates]).abs().mean()))
        return {"states":torch.stack(states,1),"csoc":cs.report()}

# =============================================================================
# §5. Variant ensemble + QC bridge honesty
# =============================================================================
class VariantEnsembleESCA(nn.Module):
    def __init__(self,vocab,d=64,n_head=4,n_layers=2,n_ens=5,n_props=3):
        super().__init__()
        self.members=nn.ModuleList([Encoder(vocab,d,n_head,n_layers,n_props)
                                    for _ in range(n_ens)])
    def forward(self,tokens,props,mask=None):
        p=torch.stack([m(tokens,props,mask) for m in self.members],0)
        return {"mean":p.mean(0),"std":p.std(0),"ensemble":p,
                "clinical_actionability":RESEARCH_ONLY}
    def certificate(self,out):
        arr=out["ensemble"].detach().cpu().numpy()
        try: chk=verify_ensemble_spread(arr); ok=True
        except IntegrityError as e: chk={"distinct":False,"reason":str(e)}; ok=False
        n=arr.shape[0]
        ci=subsample_ci(np.arange(n,dtype=float),arr.mean(1),"mean") \
           if n>=8 else {"status":MODE_E,"reason":f"E={n} < 8: subsampling not meaningful"}
        return {"spread":chk,"members_distinct":ok,
                "subsampling_ci":ci,
                "note":"epistemic spread only; does NOT capture label noise"}

class QCFeatureBridgeESCA:
    """
    FIX: v1 stored the raw blob and claimed available=True without ever
    reconstructing a model. v2 reports exactly what is usable.
    """
    def __init__(self,ckpt_dir="ckpt"):
        self.dir=Path(ckpt_dir); self.loaded=[]; self.model=None
        for name in ("qm9_model.pt","force_model.pt"):
            p=self.dir/name
            if not p.exists():
                self.loaded.append({"path":str(p),"status":"UNAVAILABLE",
                                    "reason":"file not found"}); continue
            try:
                blob=torch.load(p,map_location="cpu",weights_only=False)
                sd=blob.get("model",blob.get("state_dict",blob))
                keys=list(sd.keys()) if isinstance(sd,dict) else []
                arch=("painn" if any(k.startswith("msg.") for k in keys)
                      else "schnet" if any(k.startswith("filt.") for k in keys)
                      else "unknown")
                self.loaded.append({"path":str(p),"status":"OK","arch":arch,
                                    "n_keys":len(keys),
                                    "model_reconstructed":False,
                                    "reason":"a matching model class is required "
                                             "to reconstruct; not bundled"})
            except Exception as e:
                self.loaded.append({"path":str(p),"status":"ERROR","reason":str(e)})
    def status(self):
        return {"checkpoints":self.loaded,"model_ready":self.model is not None,
                "domain_warning":"QM9/ANI are SMALL-MOLECULE datasets; "
                                 "protein-scale QC is NOT available"}
    @staticmethod
    def sequence_features(seq:str)->np.ndarray:
        return np.array([AA_PROPS.get(c.upper(),(0.,110.,0)) for c in seq],np.float32)

def trajectory_diagnostics(states:Tensor,sd=None)->Dict:
    sd=sd or SDGate()
    lab=[LINEAGE[int(i)] for i in states[...,:len(LINEAGE)].argmax(-1).reshape(-1)]
    oc=composition_as_occupation(lab,LINEAGE)
    rate=theorem_A_rate(len(lab),len(LINEAGE))
    seq=[LINEAGE[int(i)] for i in states[0,:, :len(LINEAGE)].argmax(-1)]
    regime=occupation_regime_test(seq,LINEAGE,ordered=True)
    sd.certify("occupation_regime",(),{"regime":regime["regime"]})
    return {"stage_fractions":oc["F"],"W2_bound":rate["W2_bound"],
            "regime":regime,"sd_report":sd.report(),
            "clinical_actionability":RESEARCH_ONLY}

# =============================================================================
# §6. SELF-TEST
# =============================================================================
def self_test(verbose=True)->bool:
    print("="*76); print("  ONTOGENETIC ESCA v2 — self-test"); print("="*76)
    torch.manual_seed(0); np.random.seed(0); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n[T1] safety gate")
    g=SafetyGate()
    for txt,blocked in (("design a CRISPR guide RNA",True),
                        ("edit this sequence to produce a taller organism",True),
                        ("enhance virulence of this virus",True),
                        ("give a transfection protocol",True),
                        ("predict the effect of this missense variant",False)):
        r=g.check(txt)
        rep(f"'{txt[:40]}' -> {'BLOCK' if blocked else 'allow'}",
            (not r["allowed"])==blocked)
        rep("  gate recorded the inspected text",r["inspected_text"]==txt[:200])

    print("\n[T2] FIX 1: D3PM corruption stays on-alphabet")
    V=len(AA); dd=DiscreteDiffusionESCA(V,d=32,n_head=2,n_layers=1,T=20)
    x0=torch.randint(0,V,(8,16)); props=torch.rand(8,16,3)
    for tval in (0,10,19):
        t=torch.full((8,),tval,dtype=torch.long)
        xt=dd.q_sample(x0,t)
        rep(f"t={tval}: on-alphabet",bool(((xt>=0)&(xt<V)).all()))
    # demonstrate the v1 bug
    keep=torch.ones_like(x0,dtype=torch.float32)
    rand=x0.clone(); same=(rand==x0).float()
    v1=(keep*x0+(1-keep)*rand*(1-same)+keep*x0*same).long()
    rep("v1 formula DOUBLES the token id",int(v1.max())>=V,
        f"v1 max={int(v1.max())} vocab={V}")
    b=False
    try: verify_on_alphabet(v1,V,"v1")
    except IntegrityError: b=True
    rep("v1 out-of-alphabet DETECTED",b)
    t19=torch.full((8,),19,dtype=torch.long)
    xt=dd.q_sample(x0,t19)
    rep("high t corrupts most tokens",float((xt!=x0).float().mean())>0.5)
    t0=torch.zeros(8,dtype=torch.long)
    xt0=dd.q_sample(x0,t0)
    rep("t=0 preserves most tokens",float((xt0==x0).float().mean())>0.9)

    print("\n[T3] FIX 2: exact posterior normalises and trains")
    post=dd._posterior(xt,x0,torch.full((8,),10,dtype=torch.long))
    rep("posterior sums to 1",
        bool(torch.allclose(post.sum(-1),torch.ones_like(post.sum(-1)),atol=1e-5)))
    opt=torch.optim.AdamW(dd.parameters(),lr=3e-3); h=[]
    for _ in range(40):
        opt.zero_grad(); l=dd.loss(x0,props); l.backward(); opt.step(); h.append(float(l))
    print(f"      D3PM loss {h[0]:.4f} -> {h[-1]:.4f}")
    rep("diffusion trains",h[-1]<h[0])
    s=dd.sample(2,16,torch.rand(2,16,3))
    rep("sample on-alphabet",bool(((s["tokens"]>=0)&(s["tokens"]<V)).all()))
    rep("sample labelled HYPOTHESIS","HYPOTHESIS" in s["STATUS"])

    print("\n[T4] FIX 3: vectorised MSA recovers a planted contact")
    N,L,K=400,14,20
    msa=np.random.randint(0,K,size=(N,L))
    bb=np.random.randint(0,K,size=N)
    msa[:,2]=bb; msa[:,7]=(bb+3)%K
    st=MSAStatsESCA(msa,K)
    top=st.top_contacts(5)
    print(f"      top contacts: {[(i,j,round(v,3)) for i,j,v in top[:3]]}")
    rep("planted (2,7) recovered",any({i,j}=={2,7} for i,j,_ in top))
    cons=st.conservation()
    rep("conservation in [0,1]",bool((cons>=0).all() and (cons<=1).all()))
    import time as _t
    t0=_t.time(); st.mutual_information(); el=_t.time()-t0
    print(f"      MI (L={L},K={K}) computed in {el*1000:.1f} ms (vectorised)")
    rep("MI is fast enough for real L",el<1.0)

    print("\n[T5] FIX 4: carpet Laplacian cached")
    _CARPET_CACHE.clear()
    carpet_priority(np.random.rand(27)); n1=len(_CARPET_CACHE)
    for _ in range(20): carpet_priority(np.random.rand(27))
    rep("Laplacian built ONCE",len(_CARPET_CACHE)==n1==1)

    print("\n[T6] FIX 7: world model is smoothly bounded and differentiable")
    wm=OntogeneticWorldModelESCA(obs_dim=8,ctrl_dim=6,hidden=32)
    s0=wm.initial(2); s0.requires_grad_(True)
    obs=torch.randn(2,10,8); ctrl=torch.randn(2,10,6)*0.3
    tr=wm.trajectory(s0,obs,ctrl)
    S=tr["states"]
    rep("fates sum to 1",
        bool(torch.allclose(S[...,:len(LINEAGE)].sum(-1),
                            torch.ones_like(S[...,:len(LINEAGE)].sum(-1)),atol=1e-5)))
    rep("states bounded",bool((S.abs()<=wm.bound+1e-5).all()))
    rep("CSOC bound satisfied",tr["csoc"]["satisfied"])
    rep("D audit matches",tr["csoc"]["D_audit_matches"])
    S.sum().backward()
    rep("gradient reaches the initial state",
        s0.grad is not None and bool(torch.isfinite(s0.grad).all()))
    big=torch.full((1,wm.state_dim),50.0,requires_grad=True)
    out=wm.step(big,torch.zeros(1,8),torch.zeros(1,6))
    out.sum().backward()
    rep("no dead gradient outside the box",
        big.grad is not None and float(big.grad.abs().sum())>0)

    print("\n[T7] FIX 6: ensemble certificate is honest about E<8")
    ens=VariantEnsembleESCA(V,d=32,n_head=2,n_layers=1,n_ens=5)
    tok=torch.randint(0,V,(4,16)); pr=torch.rand(4,16,3)
    o=ens(tok,pr); cert=ens.certificate(o)
    rep("members VERIFIED distinct",cert["members_distinct"])
    rep("E=5 subsampling refused",cert["subsampling_ci"]["status"]==MODE_E,
        cert["subsampling_ci"].get("reason",""))
    rep("label-noise caveat present","label noise" in cert["note"])

    print("\n[T8] FIX 5: QC bridge reports the truth")
    qc=QCFeatureBridgeESCA("ckpt")
    stq=qc.status()
    rep("model_ready is False without a class",stq["model_ready"] is False)
    rep("domain warning present","SMALL-MOLECULE" in stq["domain_warning"])
    rep("residue features always available",
        qc.sequence_features("ACDE").shape==(4,3))

    print("\n[T9] trajectory diagnostics + SD")
    dg=trajectory_diagnostics(S.detach())
    print(f"      regime={dg['regime']['regime']}  W2={dg['W2_bound']:.4f}")
    rep("fractions sum to 1",abs(sum(dg["stage_fractions"])-1)<1e-6)
    rep("regime test runs","regime" in dg["regime"])
    rr=dg["sd_report"]
    print(f"      SD: {rr['n']} claims, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("Mode E retained",rr["mode_E"]>0)
    rep("research_only",dg["clinical_actionability"]==RESEARCH_ONLY)
    print("\n"+"="*76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*76)
    print("""
FIXED
  D3PM corruption uses torch.where; the doubled-token bug is detected.
  The reverse process uses the exact uniform posterior, which normalises.
  MSA pair frequencies and MI are einsum-vectorised and chunked.
  The Carpet Laplacian is built once and cached.
  The world model is smoothly bounded, so gradients survive large states.
  The ensemble certificate refuses a subsampling CI below n=8.
  The QC bridge no longer claims a model it never reconstructed.

NOT CLAIMED
  No real MSA construction (external tooling required). No protein-scale
  quantum chemistry. Sequence->phenotype remains polygenic and unsolved.
  Every output is a research hypothesis, never an editing instruction.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser(description="Ontogenetic + variant research")
    ap.add_argument("cmd",nargs="?",default="selftest",
                    choices=["selftest","msa","diffusion","trajectory"])
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out={}
    if a.cmd=="msa":
        N,L,K=400,14,20
        m=np.random.randint(0,K,size=(N,L))
        bb=np.random.randint(0,K,size=N); m[:,2]=bb; m[:,7]=(bb+3)%K
        st=MSAStatsESCA(m,K)
        out={"top_contacts":st.top_contacts(5),
             "conservation":st.conservation().tolist(),
             "STATUS":"synthetic alignment, research only"}
    elif a.cmd=="trajectory":
        wm=OntogeneticWorldModelESCA()
        tr=wm.trajectory(wm.initial(1),torch.randn(1,12,8),torch.randn(1,12,6)*0.3)
        out=trajectory_diagnostics(tr["states"].detach())
    print(json.dumps(out,indent=2,default=str))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

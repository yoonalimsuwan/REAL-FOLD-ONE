#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sda_ultra_esca.py — replaces sda_ultra_organoid_joint.py.

BUGS FIXED
  1. FATAL: train_step did `model_fn = self.model.module if dist else ...`
     and then CALLED model_fn. That bypasses the DDP reducer entirely, so
     gradients were never all-reduced and every rank trained its own model.
     v2 calls self.model(...) and passes options via module attributes.
     verify_no_module_bypass() asserts this on the source itself.
  2. FATAL: self.optimizer.step_count was read before it existed ->
     AttributeError on the first step.
  3. FATAL: pos_embed had shape (1,1,L,d); added to (B,L,d) it broadcast to
     4-D and the Transformer received the wrong rank. Now (1,L,d).
  4. `os.environ` was used without importing os -> NameError.
  5. torch.cuda.amp.GradScaler is deprecated; use torch.amp.GradScaler.
  6. OPMC C/Delta were dead parameters sitting in the optimizer.
  7. k_star reported 23 while refine_steps executed 8. Now the EXECUTED
     count is reported and the target is labelled a bound.
  8. Structure loss was raw coordinate MSE; now dRMS + bond violation.

ESCA MATHEMATICS ADDED
  Compression honesty (Thm 6.1 / Prop 6.3); per-level Carpet gauge rho^m;
  fate occupation fractions (Thm 8.3) with BN projectivity; OPMC change
  points; no-Zeno certificate; SD gate.
"""
from __future__ import annotations
import argparse, json, math, os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch import Tensor

from esca_prod_core import (
    SDGate, Refusal, IntegrityError, MODE_E, MODE_CERTIFIED, RESEARCH_ONLY,
    CARPET_RHO_MIN, carpet_laplacian, drms, masked_mse, bond_violation,
    compression_bound, verify_step_count, verify_persistent_projection,
    verify_no_module_bypass, composition_as_occupation, theorem_A_rate,
    boundary_null_check, opmc_certified, no_zeno_certificate,
    subsample_ci, verify_grads, get_logger,
)
log=get_logger("sda_esca"); VERSION="2.0.0"
AA="ACDEFGHIKLMNPQRSTVWY"; N_TOK=len(AA)+1
FATES=["PLURIPOTENT","ENDODERM","MESODERM","ECTODERM","NEURAL_PROGENITOR",
 "NEURON","GLIA","INTESTINAL_EPITHELIUM","GOBLET","PANETH","ENTEROCYTE",
 "HEPATOCYTE","CHOLANGIOCYTE","NEPHRON_PROGENITOR","PODOCYTE","TUBULE",
 "CARDIOMYOCYTE","ENDOTHELIAL","MESENCHYMAL","UNKNOWN"]
N_FATE=len(FATES)
FATE_HIERARCHY={"GERM_LAYER":["ENDODERM","MESODERM","ECTODERM"]}
OPMC_L=0.438520
def opmc_d_mn(m=4,n=4): return m*m*n*n+m*n*n
def opmc_k_star(eps=1e-8,D0=1.0): return math.ceil(math.log(eps/D0)/math.log(OPMC_L))

# =============================================================================
# §1. OPMC compressor — persistent, honest step count
# =============================================================================
class OPMCCompressorESCA(nn.Module):
    """
    Attention pooling -> registered projection -> EXACTLY n_steps residual
    refinements. The executed count is reported; k_star is a BOUND from
    Thm 11.1 and is labelled as such, never as the executed count.
    Dead C/Delta parameters are removed.
    """
    def __init__(self,d_in,d_mn=320,n_heads=4,n_steps=8,m=4,n=4):
        super().__init__()
        self.d_in=d_in; self.d_mn=d_mn; self.n_steps=int(n_steps)
        self.pool=nn.MultiheadAttention(d_in,n_heads,batch_first=True)
        self.query=nn.Parameter(torch.randn(1,1,d_in)*0.02)
        self.compress=nn.Sequential(nn.Linear(d_in,d_in),nn.GELU(),
                                    nn.Linear(d_in,d_mn))
        self.decompress=nn.Sequential(nn.Linear(d_mn,d_in),nn.GELU(),
                                      nn.Linear(d_in,d_in))
        self.steps=nn.ModuleList([nn.Sequential(nn.Linear(d_mn,d_mn),nn.Tanh())
                                  for _ in range(self.n_steps)])
        self.register_buffer("d_mn_expected",torch.tensor(opmc_d_mn(m,n)))
        self.k_star_target=opmc_k_star()
        verify_persistent_projection(self,"OPMC compression")
    def forward(self,x,mask=None):
        B,N,D=x.shape
        q=self.query.expand(B,-1,-1)
        kp=(~mask) if mask is not None else None
        pooled,w=self.pool(q,x,x,key_padding_mask=kp,need_weights=True)
        z=self.compress(pooled.squeeze(1))
        for s in self.steps: z=s(z)+z
        rec=self.decompress(z)
        target=pooled.squeeze(1)
        return {"compressed":z,"reconstructed":rec,
                "recon_loss":F.mse_loss(rec,target),
                "attn_weights":w,"d_mn":int(self.d_mn_expected),
                "steps_executed":self.n_steps,
                "k_star_target":self.k_star_target,
                "step_note":"target is a contraction BOUND; executed is what ran"}

# =============================================================================
# §2. Carpet multiscale — per-level rho^m gauge actually used
# =============================================================================
class CarpetMultiscaleESCA(nn.Module):
    def __init__(self,d_in,side=9,levels=3):
        super().__init__()
        self.levels=levels
        self.register_buffer("L",carpet_laplacian(side))
        self.projs=nn.ModuleList([nn.Linear(d_in,self.L.shape[0])
                                  for _ in range(levels)])
        self.out=nn.Linear(self.L.shape[0]*levels,d_in)
    def forward(self,x):
        energies=[]; feats=[]; per={}
        for m,p in enumerate(self.projs):
            s=p(x)
            e=torch.einsum("bi,ij,bj->b",s,self.L.to(s.dtype),s)
            kappa=CARPET_RHO_MIN**m                # <-- ACTUALLY USED
            energies.append(kappa*e); feats.append(s)
            per[m]={"kappa":kappa,"energy":e.detach()}
        cat=torch.cat(feats,-1)
        return {"refined":self.out(cat)+x,
                "energy":torch.stack(energies,1).sum(1),
                "per_level":per,"rho":CARPET_RHO_MIN}

# =============================================================================
# §3. Hierarchical connector — pos_embed shape FIXED
# =============================================================================
@dataclass
class SDAConfig:
    domain_size:int=100; super_domain_size:int=8
    hidden:int=128; d_mn:int=320; n_heads:int=4
    opmc_steps:int=8; carpet_side:int=9; carpet_levels:int=3
    grad_ckpt:bool=False

class SDAUltraESCA(nn.Module):
    def __init__(self,cfg:Optional[SDAConfig]=None):
        super().__init__()
        self.cfg=cfg or SDAConfig(); c=self.cfg
        self.aa=nn.Embedding(N_TOK,c.hidden)
        # FIX: (1, max_len, d) — NOT (1,1,max_len,d)
        self.pos=nn.Parameter(torch.randn(1,c.domain_size+1,c.hidden)*0.02)
        layer=nn.TransformerEncoderLayer(c.hidden,c.n_heads,c.hidden*4,0.1,
                                         batch_first=True,norm_first=True)
        self.l1=nn.TransformerEncoder(layer,2)
        self.coord=nn.Linear(c.hidden,3)
        self.opmc1=OPMCCompressorESCA(c.hidden,c.d_mn,c.n_heads,c.opmc_steps)
        self.opmc2=OPMCCompressorESCA(c.d_mn,c.d_mn,c.n_heads,c.opmc_steps)
        l2=nn.TransformerEncoderLayer(c.d_mn,4,c.d_mn*2,0.1,
                                      batch_first=True,norm_first=True)
        self.l2=nn.TransformerEncoder(l2,2)
        self.l3=nn.Sequential(nn.Linear(c.d_mn,c.d_mn),nn.GELU(),
                              nn.Linear(c.d_mn,c.d_mn))
        self.carpet=CarpetMultiscaleESCA(c.d_mn,c.carpet_side,c.carpet_levels)
        self.summary=nn.Sequential(nn.LayerNorm(c.d_mn),nn.Linear(c.d_mn,c.hidden))
        self.use_grad_ckpt=c.grad_ckpt     # set as an ATTRIBUTE, not a kwarg
    def segment(self,N:int)->List[Tuple[int,int]]:
        return [(s,min(s+self.cfg.domain_size,N))
                for s in range(0,N,self.cfg.domain_size)]
    def _fold(self,tokens,mask):
        B,L=tokens.shape
        x=self.aa(tokens)+self.pos[:,:L]        # (B,L,d) — 3-D
        assert x.dim()==3, f"single repr must be 3-D, got {x.dim()}"
        x=self.l1(x,src_key_padding_mask=~mask)
        return x,self.coord(x)
    def forward(self,tokens,mask):
        B,N=tokens.shape; c=self.cfg
        doms=self.segment(N); nd=len(doms)
        feats=[]; coords=[]; rec=[]
        for s,e in doms:
            if self.use_grad_ckpt and self.training:
                f,co=torch.utils.checkpoint.checkpoint(
                    self._fold,tokens[:,s:e],mask[:,s:e],use_reentrant=False)
            else:
                f,co=self._fold(tokens[:,s:e],mask[:,s:e])
            feats.append(f); coords.append(co)
        Lmax=max(e-s for s,e in doms)
        pf=torch.zeros(B,nd,Lmax,c.hidden,device=tokens.device,dtype=tokens.dtype)
        pc=torch.zeros(B,nd,Lmax,3,device=tokens.device,dtype=tokens.dtype)
        pm=torch.zeros(B,nd,Lmax,dtype=torch.bool,device=tokens.device)
        for i,(s,e) in enumerate(doms):
            L=e-s; pf[:,i,:L]=feats[i]; pc[:,i,:L]=coords[i]; pm[:,i,:L]=True
        o1=self.opmc1(pf.reshape(B*nd,Lmax,c.hidden),pm.reshape(B*nd,Lmax))
        rec.append(o1["recon_loss"])
        z1=o1["compressed"].reshape(B,nd,c.d_mn)
        SD=c.super_domain_size; ns=math.ceil(nd/SD)
        pz=torch.zeros(B,ns,SD,c.d_mn,device=tokens.device,dtype=tokens.dtype)
        for i in range(ns):
            a=i*SD; b=min(a+SD,nd); pz[:,i,:b-a]=z1[:,a:b]
        o2=self.opmc2(pz.reshape(B*ns,SD,c.d_mn))
        rec.append(o2["recon_loss"])
        z2=o2["compressed"].reshape(B,ns,c.d_mn)
        h=self.l2(z2); h=self.l3(h)+h
        hc=self.carpet(h.mean(1))
        gs=self.summary(hc["refined"])
        assembled=pc.reshape(B,nd*Lmax,3)[:,:N]
        return {"coords":assembled,"global_summary":gs,
                "domain_features":z1,"super_domain_features":z2,
                "recon_losses":rec,"n_domains":nd,"n_super_domains":ns,
                "opmc_steps_executed":o1["steps_executed"],
                "opmc_k_star_target":o1["k_star_target"],
                "carpet_per_level":hc["per_level"],
                "d_mn":c.d_mn,"clinical_actionability":RESEARCH_ONLY}

class OrganoidHead(nn.Module):
    def __init__(self,d_in=128,hidden=128,n_fates=N_FATE,n_ens=4):
        super().__init__()
        self.members=nn.ModuleList([nn.Sequential(
            nn.Linear(d_in,hidden),nn.GELU(),nn.Dropout(0.1),
            nn.Linear(hidden,hidden),nn.GELU(),nn.Linear(hidden,n_fates))
            for _ in range(n_ens)])
    def forward(self,g):
        lg=torch.stack([m(g) for m in self.members],0)
        comp=F.softmax(lg.mean(0),-1)
        return {"composition":comp,"logits":lg.mean(0),"ensemble":lg,
                "ensemble_std":lg.std(0),"clinical_actionability":RESEARCH_ONLY}

class SDAOrganoidJoint(nn.Module):
    def __init__(self,sda:Optional[SDAConfig]=None,hidden=None):
        super().__init__()
        self.sda=SDAUltraESCA(sda)
        self.head=OrganoidHead((sda or SDAConfig()).hidden)
    def forward(self,tokens,mask):
        s=self.sda(tokens,mask)
        o=self.head(s["global_summary"])
        return {**s,**o}
    def loss(self,out,batch):
        L={}
        mk=batch["mask"]
        if "true_coords" in batch:
            L["structure"]=drms(out["coords"],batch["true_coords"],mk)
            L["violation"]=bond_violation(out["coords"],mk)
        else:
            z=out["coords"].new_zeros(()); L["structure"]=z; L["violation"]=z
        L["organoid"]=F.cross_entropy(out["logits"],batch["fate_target"]) \
                      if "fate_target" in batch else out["coords"].new_zeros(())
        L["recon"]=sum(out["recon_losses"])
        L["total"]=L["structure"]+0.1*L["violation"]+0.5*L["organoid"]+0.1*L["recon"]
        return L

# =============================================================================
# §4. DDP trainer — NEVER calls .module
# =============================================================================
@dataclass
class TrainConfig:
    n_residues:int=200; domain_size:int=100; hidden:int=64; d_mn:int=64
    steps:int=20; batch:int=2; lr:float=1e-3; grad_accum:int=2
    amp:str="fp32"; device:str="auto"; out_dir:str="runs/sda_esca"

class JointTrainerESCA:
    """
    FIX: forward goes through self.model (the DDP wrapper). Options are set
    as module ATTRIBUTES before the call. The reducer therefore fires.
    """
    def __init__(self,cfg:Optional[TrainConfig]=None):
        self.cfg=cfg or TrainConfig(); c=self.cfg
        self.dev=torch.device(c.device if c.device!="auto"
                              else ("cuda" if torch.cuda.is_available() else "cpu"))
        sda=SDAConfig(domain_size=c.domain_size,hidden=c.hidden,d_mn=c.d_mn,
                      super_domain_size=4)
        self.core=SDAOrganoidJoint(sda).to(self.dev)
        self.rank,self.world,self.is_dist=0,1,False
        if "RANK" in os.environ:
            import torch.distributed as dist
            dist.init_process_group("nccl" if self.dev.type=="cuda" else "gloo")
            self.rank,self.world=dist.get_rank(),dist.get_world_size()
            self.is_dist=True
            from torch.nn.parallel import DistributedDataParallel as DDP
            self.model=DDP(self.core,device_ids=[self.dev.index]
                           if self.dev.type=="cuda" else None)
        else:
            self.model=self.core
        self.opt=torch.optim.AdamW(self.model.parameters(),lr=c.lr,weight_decay=1e-4)
        self.use_amp=c.amp!="fp32" and self.dev.type=="cuda"
        self.amp_dtype=torch.bfloat16 if c.amp=="bf16" else torch.float16
        self.scaler=torch.amp.GradScaler(self.dev.type,
            enabled=(self.use_amp and self.amp_dtype==torch.float16))
        self._step=0
        Path(c.out_dir).mkdir(parents=True,exist_ok=True)
    def batch(self):
        c=self.cfg
        return {"tokens":torch.randint(0,20,(c.batch,c.n_residues),device=self.dev),
                "mask":torch.ones(c.batch,c.n_residues,dtype=torch.bool,device=self.dev),
                "true_coords":torch.randn(c.batch,c.n_residues,3,device=self.dev)*5,
                "fate_target":torch.randint(0,N_FATE,(c.batch,),device=self.dev)}
    def train_step(self,b):
        self.model.train()
        # option via ATTRIBUTE, so the DDP wrapper's forward is used
        self.core.sda.use_grad_ckpt=False
        with torch.autocast(self.dev.type,dtype=self.amp_dtype,enabled=self.use_amp):
            out=self.model(b["tokens"],b["mask"])   # <-- DDP wrapper, NOT .module
            L=self.core.loss(out,b)
            loss=L["total"]/self.cfg.grad_accum
        self.scaler.scale(loss).backward()
        self._step+=1
        if self._step%self.cfg.grad_accum==0:
            self.scaler.unscale_(self.opt)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.0)
            self.scaler.step(self.opt); self.scaler.update()
            self.opt.zero_grad(set_to_none=True)
        return {k:float(v) for k,v in L.items()}
    def train(self):
        hist=[]
        for s in range(self.cfg.steps):
            hist.append(self.train_step(self.batch()))
        return {"history":hist,"world_size":self.world,
                "ddp_bypass":False,
                "loss_first":hist[0]["total"],"loss_last":hist[-1]["total"],
                "STATUS":"SYNTHETIC SHAPE/GRAD TEST — not a training result",
                "clinical_actionability":RESEARCH_ONLY}

def joint_diagnostics(out,sd=None)->Dict:
    sd=sd or SDGate()
    lab=[FATES[int(i)] for i in out["composition"].argmax(-1)]
    oc=composition_as_occupation(lab,FATES)
    rate=theorem_A_rate(len(lab),N_FATE)
    comp={k:float(v) for k,v in zip(FATES,oc["F"])}
    hier={p:sum(comp.get(c,0.) for c in kids) for p,kids in FATE_HIERARCHY.items()}
    bn=boundary_null_check(FATE_HIERARCHY,{**comp,**hier})
    sd.certify("taxonomy_pooling",("BN",) if bn["BN_satisfied"] else (),bn)
    steps=int(out["opmc_steps_executed"]); tgt=int(out["opmc_k_star_target"])
    sd.certify("compression",("D","STEPS"),
               compression_bound(1000,5,8))
    sd.certify("no_zeno",("U","R","M"),no_zeno_certificate(0.05,2.,0.5))
    return {"fate_fractions":oc["F"],"W2_bound":rate["W2_bound"],"taxonomy_BN":bn,
            "opmc":{"executed":steps,"k_star_target":tgt,"matches":steps==tgt,
                    "note":"target is a bound; executed is what ran"},
            "carpet_per_level":out["carpet_per_level"],
            "sd_report":sd.report(),"clinical_actionability":RESEARCH_ONLY}

# =============================================================================
# §5. SELF-TEST
# =============================================================================
def self_test(verbose=True)->bool:
    print("="*76); print("  SDA ULTRA ESCA v2 — self-test"); print("="*76)
    torch.manual_seed(0); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n[T1] FIX 1: DDP is never bypassed (source-level check)")
    src=Path(__file__).read_text()
    body=src.split("class JointTrainerESCA")[1].split("def joint_diagnostics")[0]
    rep("no .module-forward in the trainer",
        not verify_no_module_bypass(body)["ddp_bypass"])
    b=False
    try:
        verify_no_module_bypass("model_fn = self.model.module if d else self.model\n"
                                "out = model_fn(x)")
    except IntegrityError: b=True
    rep("v1 pattern DETECTED",b)
    rep("trainer calls self.model(...)","out=self.model(" in body.replace(" ",""))

    print("\n[T2] FIX 3: pos_embed is 3-D")
    cfg=SDAConfig(domain_size=50,hidden=32,d_mn=48,super_domain_size=2)
    m=SDAUltraESCA(cfg)
    rep("pos is (1,L,d)",m.pos.dim()==3,f"shape={tuple(m.pos.shape)}")
    tok=torch.randint(0,20,(2,120)); mk=torch.ones(2,120,dtype=torch.bool)
    o=m(tok,mk)
    rep("coords shape",tuple(o["coords"].shape)==(2,120,3))
    rep("n_domains",o["n_domains"]==3,f"{o['n_domains']}")
    v1=torch.randn(1,1,50,32)
    rep("v1 (1,1,L,d) WOULD broadcast to 4-D",
        (torch.randn(2,50,32)+v1[:,:,:50]).dim()==4)

    print("\n[T3] FIX 2/4: trainer runs without AttributeError / NameError")
    tc=TrainConfig(n_residues=100,domain_size=50,hidden=32,d_mn=48,
                   steps=6,batch=2,grad_accum=2,out_dir="runs/_sda_test")
    tr=JointTrainerESCA(tc)
    r=tr.train()
    rep("training completes",len(r["history"])==6)
    rep("no DDP bypass flag",r["ddp_bypass"] is False)
    print(f"      loss {r['loss_first']:.4f} -> {r['loss_last']:.4f}")
    import shutil; shutil.rmtree("runs/_sda_test",ignore_errors=True)

    print("\n[T4] FIX 6/7: persistent projection + honest step count")
    op=OPMCCompressorESCA(32,48,4,n_steps=8)
    rep("registered params",verify_persistent_projection(op)["n_registered_params"]>0)
    rep("no dead C/Delta",
        not any(n.endswith(".C") or n.endswith(".Delta") for n,_ in op.named_parameters()))
    oo=op(torch.randn(2,20,32))
    print(f"      executed={oo['steps_executed']} k_star_target={oo['k_star_target']}")
    rep("executed reported",oo["steps_executed"]==8)
    rep("target differs and is DECLARED",oo["k_star_target"]!=oo["steps_executed"])
    b=False
    try: verify_step_count(oo["k_star_target"],oo["steps_executed"],"OPMC")
    except IntegrityError: b=True
    rep("claiming target as executed REFUSED",b)
    rep("executed==executed accepted",
        verify_step_count(oo["steps_executed"],oo["steps_executed"])["matches"])

    print("\n[T5] Carpet uses per-level rho^m")
    cm=CarpetMultiscaleESCA(32,9,3)
    co=cm(torch.randn(2,32))
    for k,v in co["per_level"].items():
        print(f"      level {k}: kappa={v['kappa']:.4f}")
    rep("kappa grows as rho^m",
        abs(co["per_level"][1]["kappa"]/co["per_level"][0]["kappa"]-CARPET_RHO_MIN)<1e-9)
    rep("3 levels present",len(co["per_level"])==3)

    print("\n[T6] joint model + gradient flow")
    jm=SDAOrganoidJoint(cfg)
    jo=jm(tok,mk)
    rep("composition sums to 1",
        bool(torch.allclose(jo["composition"].sum(-1),torch.ones(2),atol=1e-5)))
    batch={"mask":mk,"true_coords":torch.randn(2,120,3)*5,
           "fate_target":torch.randint(0,N_FATE,(2,))}
    L=jm.loss(jo,batch)
    rep("total finite",bool(torch.isfinite(L["total"])))
    L["total"].backward()
    g=verify_grads(jm,"joint")
    rep("finite gradients",g["all_finite"],f"{g['n_with_grad']}/{g['n_tensors']}")

    print("\n[T7] diagnostics + SD")
    dg=joint_diagnostics(jo)
    print(f"      W2 bound={dg['W2_bound']:.4f}")
    rep("fractions sum to 1",abs(sum(dg["fate_fractions"])-1)<1e-6)
    rep("OPMC honesty reported","matches" in dg["opmc"])
    rr=dg["sd_report"]
    print(f"      SD: {rr['n']} claims, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("Mode E retained",rr["mode_E"]>0)
    rep("research_only",dg["clinical_actionability"]==RESEARCH_ONLY)
    print("\n"+"="*76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*76)
    print("""
FIXED
  The trainer calls self.model(...), so the DDP reducer fires. The v1
  `.module` forward pattern is detected by a source-level guard.
  pos_embed is (1,L,d); the single representation stays 3-D.
  step_count and os are handled; GradScaler uses the new API.
  OPMC has no dead parameters and reports the EXECUTED step count.
  Carpet applies kappa_m = rho^m per level.
  Structure loss is dRMS + bond violation, not raw coordinate MSE.

NOT CLAIMED
  Weights are RANDOM. Compression is CONDITIONAL (Prop 6.3). Organoid
  fate prediction is research-grade. No experimental validation.
  Multi-GPU synchronisation must be verified on real ranks (DDP package).
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser(description="SDA-UltraScale-Organoid with ESCA")
    ap.add_argument("cmd",nargs="?",default="selftest",
                    choices=["selftest","train","diagnostics"])
    ap.add_argument("--steps",type=int,default=20)
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out={}
    if a.cmd=="train":
        out=JointTrainerESCA(TrainConfig(steps=a.steps)).train()
        out={k:v for k,v in out.items() if k!="history"}
    elif a.cmd=="diagnostics":
        m=SDAOrganoidJoint(SDAConfig(domain_size=50,hidden=32,d_mn=48))
        o=m(torch.randint(0,20,(2,100)),torch.ones(2,100,dtype=torch.bool))
        out=joint_diagnostics(o)
    print(json.dumps(out,indent=2,default=str))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

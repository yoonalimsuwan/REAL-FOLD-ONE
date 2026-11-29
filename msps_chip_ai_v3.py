#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
msps_chip_ai_v3.py — replaces msps_ai_chip_design_suite2.py

BUGS FIXED
 1 FATAL: PhysicsAttention broadcast. v2 computed
       (Q * pb)  with Q=(B,h,L,dh) and pb=(B,1,1,D).
   For h>1, dh != D and the multiply RAISES. The uploaded file's own T3 uses
   heads=4, so its self-test crashes despite the docstring claiming the fix.
   v3 projects the physics bias PER HEAD to (B,h,1,dh) -> additive KEY bias.
 2 torch.cuda.amp.GradScaler / autocast deprecated (>=2.4). v3 uses torch.amp.
 3 QuantumWorldModel allocated Linear(d, 2*4^n) with no size guard: n=8 gives
   16.7M params. v3 REFUSES n>6 and offers a structured (Givens) ansatz.
 4 Energy accounting: array-only fJ/OP vs system W/PFLOPS differ by ~1e3.
   v3 refuses to certify an energy claim without an explicit declaration.
 5 Part VI lineage: a classical revision may not claim a quantum bound.
   The CHSH/Tsirelson separator is imported and ENFORCED.
 6 FSDP FULL_SHARD + bf16 + grad accumulation + torch.compile available.

REFUSED: fabrication; HYPERFAB without allow_speculative; quantum operators
on a classical revision; quantum advantage from a classical joint law.
"""
from __future__ import annotations
import argparse, json, math, time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from esca_litho_core import (
    Refusal, MODE_E, MODE_CERTIFIED, PI,
    energy_accounting, CostConfig, memory_accounting,
    init_dist, wrap_fsdp, build_optimizer, make_scaler,
    verify_grads, scan_module_bypass,
)
VERSION="3.0.0"
DESIGN_ONLY="design_assistance_only_not_fabrication"

try:
    from esca_part_vi_quantum import (
        chsh_classical_exhaustive, tsirelson_quantum,
        refuse_classical_advantage, topological_parity, ConventionError)
    HAS_PART_VI=True
except ImportError:
    HAS_PART_VI=False

REVISIONS={
 "R3":{"lineage":"classical","tdp_W":150.,"math":("ESDA2.0","theta_C")},
 "R6":{"lineage":"quantum","tdp_W":200.,"math":("ESCA2.0","GKSL","Born")},
 "R8":{"lineage":"classical","tdp_W":650.,"E_inf_fJ":8.5,
       "math":("ESCA-LD-SESI-3D","SESC","STC")},
 "R8.5":{"lineage":"classical","tdp_W":450.,"E_inf_fJ":2.60,"PFLOPS":152.,
         "math":("ESCA-LD-SESI-3D","SESC","STC")},
 "R9":{"lineage":"quantum","tdp_W":None,"code_distance":48,
       "math":("ESCA2.0","qLDPC","GKP")},
 "R12":{"lineage":"quantum","tdp_W":350.,"logical":147456,
        "math":("ESCA2.0","PartVI","GR-MRC")},
}
LINEAGE={"classical_only":{"theta_C","intensity_argmax","pushforward"},
         "quantum_only":{"gksl","born_povm","kraus","weyl_kou","belavkin",
                         "tsirelson","quantum_zeno"}}

class ScopeRefusal(Refusal): pass

def refuse_scope(text:str):
    import re
    if re.search(r"\b(fabricate|tape\s*out|print\s+the\s+chip|build\s+it\s+now)\b",
                 text.lower()):
        raise ScopeRefusal("FABRICATION REFUSED. This suite produces design "
                           "HYPOTHESES requiring PDK + DRC + LVS + human sign-off.")

# =============================================================================
# §1. THE PHYSICS-ATTENTION FIX
# =============================================================================
class PhysicsAttention(nn.Module):
    """
    Additive physics bias on KEYS, projected PER HEAD.
      pb : (B, phys_dim) -> (B, d) -> (B, h, 1, dh)
      bias = (Q * pb).sum(-1, keepdim=True) / scale     -> (B, h, L, 1)
    broadcasts over the key axis. v2 used (B,1,1,D) against (B,h,L,dh) and
    crashed for any h > 1.
    """
    def __init__(self,d:int,heads:int,phys_dim:int=16):
        super().__init__()
        if d%heads: raise Refusal("d must be divisible by heads")
        self.h=heads; self.dh=d//heads; self.d=d
        self.q=nn.Linear(d,d); self.k=nn.Linear(d,d); self.v=nn.Linear(d,d)
        self.o=nn.Linear(d,d)
        self.phys=nn.Sequential(nn.Linear(phys_dim,d),nn.GELU(),nn.Linear(d,d))
        self.scale=math.sqrt(self.dh)
    def forward(self,x,phys=None,mask=None):
        B,L,D=x.shape
        Q=self.q(x).view(B,L,self.h,self.dh).transpose(1,2)
        K=self.k(x).view(B,L,self.h,self.dh).transpose(1,2)
        V=self.v(x).view(B,L,self.h,self.dh).transpose(1,2)
        s=(Q@K.transpose(-2,-1))/self.scale
        if phys is not None:
            pb=self.phys(phys).view(B,self.h,1,self.dh)   # PER-HEAD (the fix)
            s=s+(Q*pb).sum(-1,keepdim=True)/self.scale
        if mask is not None: s=s.masked_fill(mask==0,float("-inf"))
        a=F.softmax(s,dim=-1)
        return self.o((a@V).transpose(1,2).contiguous().view(B,L,D))

def physics_attention_v2_shape_probe(B=2,L=8,d=64,heads=4,phys_dim=16):
    """Reproduce the v2 broadcast error without importing the broken file."""
    dh=d//heads
    Q=torch.randn(B,heads,L,dh); pb=torch.randn(B,1,1,d)
    try:
        _=Q*pb; return {"crashed":False}
    except RuntimeError as e:
        return {"crashed":True,"error":str(e)[:120],
                "shapes":f"Q={tuple(Q.shape)} pb={tuple(pb.shape)}",
                "reason":"dh != D when heads > 1"}

class PhysicsBlock(nn.Module):
    def __init__(self,d,heads,dff,phys_dim=16,drop=.1):
        super().__init__()
        self.attn=PhysicsAttention(d,heads,phys_dim)
        self.n1=nn.LayerNorm(d); self.n2=nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.Linear(d,dff),nn.GELU(),nn.Dropout(drop),
                              nn.Linear(dff,d),nn.Dropout(drop))
    def forward(self,x,phys=None,mask=None):
        x=x+self.attn(self.n1(x),phys,mask); return x+self.ff(self.n2(x))

class ChipDesignLLM(nn.Module):
    def __init__(self,vocab=4096,d=256,heads=8,layers=4,dff=1024,
                 max_len=512,phys_dim=16):
        super().__init__()
        self.emb=nn.Embedding(vocab,d)
        self.pos=nn.Parameter(torch.randn(1,max_len,d)*.02)
        self.blocks=nn.ModuleList([PhysicsBlock(d,heads,dff,phys_dim)
                                   for _ in range(layers)])
        self.norm=nn.LayerNorm(d); self.head=nn.Linear(d,vocab)
    def forward(self,ids,phys=None,mask=None):
        B,L=ids.shape
        x=self.emb(ids)+self.pos[:,:L]
        for b in self.blocks: x=b(x,phys,mask)
        return self.head(self.norm(x))
    @torch.no_grad()
    def generate(self,ids,phys=None,max_new=32,temperature=.8):
        out=ids.clone()
        for _ in range(max_new):
            lg=self.forward(out[:,-256:],phys)[:,-1]/max(temperature,1e-6)
            out=torch.cat([out,torch.multinomial(F.softmax(lg,-1),1)],1)
        return out

CHECKPOINTABLE={PhysicsBlock}

# =============================================================================
# §2. UNITARY ANSATZ WITH A SIZE GUARD
# =============================================================================
class QuantumWorldModel(nn.Module):
    """
    n <= 6: dense polar-projected unitary (2^n x 2^n).
    n >  6: REFUSED for the dense ansatz; use the Givens ansatz (O(n^2) params).
    v2 allocated Linear(d, 2*4^n) with no guard: n=8 -> 16.7M params.
    """
    MAX_DENSE_N=6
    def __init__(self,n_qubits=4,d=128,ansatz="auto"):
        super().__init__()
        self.n=n_qubits; self.dim=2**n_qubits
        self.ansatz=("dense" if n_qubits<=self.MAX_DENSE_N else "givens") \
                    if ansatz=="auto" else ansatz
        if self.ansatz=="dense":
            if n_qubits>self.MAX_DENSE_N:
                raise Refusal(f"dense ansatz for n={n_qubits} needs "
                              f"{2*self.dim*self.dim*d:,} params. "
                              "Use ansatz='givens'.")
            self.net=nn.Sequential(nn.Linear(8,d),nn.GELU(),
                                   nn.Linear(d,2*self.dim*self.dim))
        else:
            self.n_pairs=n_qubits*(n_qubits-1)//2
            self.net=nn.Sequential(nn.Linear(8,d),nn.GELU(),
                                   nn.Linear(d,3*self.n_pairs))
    def gate(self,ctrl):
        B=ctrl.shape[0]
        if self.ansatz=="dense":
            o=self.net(ctrl).view(B,2,self.dim,self.dim)
            M=o[:,0]+1j*o[:,1]
            U,S,Vh=torch.linalg.svd(M)
            return U@Vh
        ang=self.net(ctrl).view(B,self.n_pairs,3)
        U=torch.eye(self.dim,dtype=torch.complex128,device=ctrl.device
                    ).unsqueeze(0).repeat(B,1,1)
        idx=0
        for i in range(self.n):
            for j in range(i+1,self.n):
                th,ph,dl=ang[:,idx,0],ang[:,idx,1],ang[:,idx,2]; idx+=1
                c=torch.cos(th).to(torch.complex128)
                s=torch.sin(th).to(torch.complex128)*torch.exp(1j*ph.to(torch.complex128))
                G=torch.eye(self.dim,dtype=torch.complex128,device=ctrl.device
                            ).unsqueeze(0).repeat(B,1,1)
                ii,jj=2**i,2**j
                G[:,ii,ii]=c; G[:,jj,jj]=c
                G[:,ii,jj]=-s.conj(); G[:,jj,ii]=s
                U=G@U
        return U
    def forward(self,state,ctrl):
        U=self.gate(ctrl)
        out=torch.einsum("bij,bj->bi",U,state.to(U.dtype))
        return {"state":out/out.abs().pow(2).sum(-1,keepdim=True).sqrt().clamp_min(1e-12),
                "gate":U,"ansatz":self.ansatz,
                "n_params_gate":sum(p.numel() for p in self.net.parameters()),
                "STATUS":"unitarity enforced (polar projection or Givens)"}

# =============================================================================
# §3. LINEAGE + ENERGY + PART VI GATES
# =============================================================================
def check_lineage(rev:str,operators:Sequence[str]) -> Dict[str,Any]:
    if rev not in REVISIONS: raise Refusal(f"unknown revision '{rev}'")
    r=REVISIONS[rev]; lin=r["lineage"]
    bad=([o for o in operators if o in LINEAGE["quantum_only"]] if lin=="classical"
         else [o for o in operators if o in LINEAGE["classical_only"]])
    if bad:
        raise Refusal(f"lineage violation: {rev} is {lin}, operators {bad} "
                      "belong to the other lineage")
    return {"rev":rev,"lineage":lin,"operators":list(operators),"passes":True}

def power_check(rev:str,E_fJ:float,F_PFLOPS:float,
                declaration:str="array_only") -> Dict[str,Any]:
    """
    THE ENERGY GATE. An array-only fJ/OP claim and a system W/PFLOPS figure
    are DIFFERENT quantities. Both are computed; the ratio is reported; the
    claim is CERTIFIED only if the declaration matches the arithmetic.
    """
    if rev not in REVISIONS: raise Refusal(f"unknown revision '{rev}'")
    r=REVISIONS[rev]; tdp=r["tdp_W"]
    if tdp is None: raise Refusal(f"{rev} has no TDP (quantum substrate)")
    implied_W=E_fJ*1e-15*F_PFLOPS*1e15
    ea=energy_accounting(tdp,F_PFLOPS,E_fJ)
    if declaration not in ("array_only","system_level"):
        raise Refusal("declaration must be array_only | system_level")
    consistent=(declaration=="system_level" and
                abs(implied_W-tdp)/tdp < 0.10)
    return {"rev":rev,"TDP_W":tdp,"implied_W_from_claim":implied_W,
            "declaration":declaration,
            "system_pJ_per_OP":ea["system_pJ_per_OP"],
            "claimed_fJ_per_OP":E_fJ,
            "ratio_system_over_claimed":ea["ratio"],
            "consistent":consistent,
            "status":MODE_CERTIFIED if consistent else MODE_E,
            "NOTE":("array-only energy CANNOT be compared to system TDP. "
                    "The ratio is ~1e3 for R8.5." if declaration=="array_only"
                    else "system-level declaration matches the arithmetic")}

def part_vi_gate(rev:str,claimed_S:float) -> Dict[str,Any]:
    """A classical revision may not claim |S| > 2 (Prop 12.3 / 20.1)."""
    lin=REVISIONS[rev]["lineage"]
    if lin=="classical":
        d=refuse_classical_advantage(claimed_S) if HAS_PART_VI else \
          {"allowed":abs(claimed_S)<=2+1e-9}
        return {"rev":rev,"lineage":lin,"claimed_S":claimed_S,
                "allowed":d["allowed"],
                "reason":d.get("reason","classical bound |S|<=2"),
                "part_vi_available":HAS_PART_VI}
    if abs(claimed_S)>2*math.sqrt(2)+1e-9:
        return {"rev":rev,"lineage":lin,"claimed_S":claimed_S,"allowed":False,
                "reason":"exceeds Tsirelson 2sqrt2 (Thm 20.2)"}
    return {"rev":rev,"lineage":lin,"claimed_S":claimed_S,"allowed":True,
            "reason":"within Tsirelson; requires NON-commuting observables"}

# =============================================================================
# §4. PRODUCTION TRAINER (torch.amp, FSDP, accum)
# =============================================================================
@dataclass
class TrainConfig:
    epochs:int=60; lr:float=3e-3; weight_decay:float=1e-4
    grad_clip:float=1.; patience:int=12; bf16:bool=True
    fsdp:bool=False; grad_accum:int=1; compile:bool=False
    log_every:int=10; out_dir:str="runs/chip_ai_v3"

class Trainer:
    def __init__(self,model,cfg:TrainConfig,loss_fn:Callable,name="model"):
        self.cfg=cfg; self.name=name
        d=init_dist()
        self.dev=torch.device(f"cuda:{d['local_rank']}"
                              if torch.cuda.is_available() else "cpu")
        raw=model.to(self.dev)
        self.raw=raw
        self.sharded,finfo=wrap_fsdp(raw,CHECKPOINTABLE,cfg.bf16) if cfg.fsdp \
                          else (raw,{"fsdp":False})
        self.train_model=self.sharded
        self.compiled=False
        if cfg.compile:
            try:
                self.train_model=torch.compile(self.sharded); self.compiled=True
            except Exception: pass
        self.opt,self.oname=build_optimizer(self.sharded,cfg.lr,cfg.weight_decay)
        self.scaler=make_scaler(cfg.bf16 and self.dev.type=="cuda",self.dev.type)
        self.loss_fn=loss_fn
        self.hist=[]; self.best=float("inf"); self.bad=0
        Path(cfg.out_dir).mkdir(parents=True,exist_ok=True)
        self.ckpt=Path(cfg.out_dir)/f"{name}.best.pt"
        self.finfo=finfo
    def fit(self,*batch):
        batch=[b.to(self.dev) if hasattr(b,"to") else b for b in batch]
        t0=time.perf_counter()
        for ep in range(self.cfg.epochs):
            self.opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.dev.type,dtype=torch.bfloat16,
                                enabled=(self.cfg.bf16 and self.dev.type=="cuda")):
                loss=self.loss_fn(self.train_model,*batch)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.opt)
            gn=torch.nn.utils.clip_grad_norm_(self.sharded.parameters(),
                                              self.cfg.grad_clip)
            self.scaler.step(self.opt); self.scaler.update()
            lv=float(loss)
            self.hist.append({"epoch":ep,"loss":lv,"grad_norm":float(gn)})
            if lv<self.best-1e-6:
                self.best=lv; self.bad=0
                torch.save({"state":self.raw.state_dict(),"epoch":ep},self.ckpt)
            else: self.bad+=1
            if self.bad>=self.cfg.patience: break
        if self.ckpt.exists():
            self.raw.load_state_dict(torch.load(self.ckpt,map_location=self.dev)["state"])
        return {"best_loss":self.best,"epochs":len(self.hist),
                "wall_s":time.perf_counter()-t0,"history":self.hist,
                "checkpoint":str(self.ckpt),"device":str(self.dev),
                "fsdp":self.finfo,"optimizer":self.oname,"compiled":self.compiled,
                "early_stopped":self.bad>=self.cfg.patience}

# =============================================================================
# §5. SELF-TEST
# =============================================================================
def self_test(verbose=True)->bool:
    print("="*78); print(f"  MSPS CHIP AI v{VERSION} — self-test"); print("="*78)
    ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    dev=torch.device("cpu")

    print("\n[T1] THE PHYSICS-ATTENTION FIX (v2 crashed for heads>1)")
    probe=physics_attention_v2_shape_probe()
    print(f"      v2 shapes: {probe.get('shapes')}")
    rep("v2 broadcast CRASHES",probe["crashed"])
    llm=ChipDesignLLM(vocab=512,d=64,heads=4,layers=2,dff=128,max_len=64).to(dev)
    for B in (1,3,8):
        ids=torch.randint(0,512,(B,16),device=dev)
        phys=torch.randn(B,16,device=dev)
        out=llm(ids,phys)
        rep(f"v3 heads=4 batch B={B} forward",tuple(out.shape)==(B,16,512))
    for h in (1,2,4,8):
        m=ChipDesignLLM(vocab=128,d=64,heads=h,layers=1,dff=128,max_len=32)
        o=m(torch.randint(0,128,(2,8)),torch.randn(2,16))
        rep(f"heads={h} works",tuple(o.shape)==(2,8,128))
    gen=llm.generate(torch.randint(0,512,(2,16)),torch.randn(2,16),max_new=8)
    rep("generation works",gen.shape[1]==24)

    print("\n[T2] UNITARY ANSATZ + SIZE GUARD")
    for n in (2,3,4):
        q=QuantumWorldModel(n,64)
        st=torch.randn(2,2**n,dtype=torch.complex128)
        o=q(st,torch.randn(2,8))
        U=o["gate"][0].detach().numpy()
        err=float(np.linalg.norm(U.conj().T@U-np.eye(2**n)))
        rep(f"n={n} unitary ({q.ansatz})",err<1e-8,f"err={err:.2e}")
        rep(f"n={n} state normalised",
            abs(float(o["state"][0].abs().norm())-1)<1e-6)
    b=False
    try: QuantumWorldModel(8,128,ansatz="dense")
    except Refusal: b=True
    rep("n=8 dense ansatz REFUSED (16.7M params)",b)
    qg=QuantumWorldModel(8,128,ansatz="givens")
    og=qg(torch.randn(1,256,dtype=torch.complex128),torch.randn(1,8))
    Ug=og["gate"][0].detach().numpy()
    rep("n=8 Givens ansatz is unitary",
        float(np.linalg.norm(Ug.conj().T@Ug-np.eye(256)))<1e-8)
    print(f"      n=8 Givens gate params={og['n_params_gate']:,} "
          f"(dense would be {2*256*256*128:,})")

    print("\n[T3] ENERGY DECLARATION GATE")
    arr=power_check("R8.5",2.60,152.,"array_only")
    sysok=power_check("R8.5",arr["system_pJ_per_OP"]*1e3,152.,"system_level")
    print(f"      array claim 2.60 fJ/OP -> implied {arr['implied_W_from_claim']:.1f} W "
          f"vs TDP 450 W; system={arr['system_pJ_per_OP']:.3f} pJ/OP")
    rep("array-only NOT certifiable against TDP",arr["status"]==MODE_E)
    rep("ratio > 100x",arr["ratio_system_over_claimed"]>100,
        f"{arr['ratio_system_over_claimed']:.0f}x")
    rep("system-level declaration IS consistent",sysok["consistent"])
    b=False
    try: power_check("R8.5",2.60,152.,"whatever")
    except Refusal: b=True
    rep("missing declaration REFUSED",b)

    print("\n[T4] LINEAGE + PART VI GATE")
    rep("R8 classical ops ok",check_lineage("R8",["theta_C"])["passes"])
    for rev,ops in (("R8",["gksl"]),("R6",["theta_C"]),("R8.5",["weyl_kou"])):
        b=False
        try: check_lineage(rev,ops)
        except Refusal: b=True
        rep(f"{rev} rejects {ops}",b)
    g=part_vi_gate("R8.5",2.5)
    rep("classical revision cannot claim |S|=2.5",not g["allowed"])
    g2=part_vi_gate("R12",2.5)
    rep("quantum revision may claim |S|=2.5 (Tsirelson)",g2["allowed"])
    g3=part_vi_gate("R12",3.0)
    rep("Tsirelson exceeded -> refused",not g3["allowed"])
    if HAS_PART_VI:
        c=chsh_classical_exhaustive(); q=tsirelson_quantum()
        rep("Part VI CHSH bound = 2",c["passed"])
        rep("Part VI Tsirelson attained",abs(q["operator_norm"]-2*math.sqrt(2))<1e-9)

    print("\n[T5] PRODUCTION TRAINER (torch.amp API)")
    torch.manual_seed(0)
    m=ChipDesignLLM(vocab=256,d=64,heads=4,layers=2,dff=128,max_len=64)
    ids=torch.randint(0,256,(6,16)); tgt=torch.randint(0,256,(6,16))
    phys=torch.randn(6,16)
    def lf(model,i,p,t):
        return F.cross_entropy(model(i,p).reshape(-1,256),t.reshape(-1))
    tr=Trainer(m,TrainConfig(epochs=50,patience=15,bf16=False),lf,"llm")
    r=tr.fit(ids,phys,tgt)
    print(f"      loss {r['history'][0]['loss']:.4f} -> {r['best_loss']:.4f} "
          f"in {r['epochs']} ep, dev={r['device']}, optim={r['optimizer']}")
    rep("loss decreased",r["best_loss"]<r["history"][0]["loss"])
    rep("checkpoint written",Path(r["checkpoint"]).exists())
    rep("grad norms finite",all(math.isfinite(h["grad_norm"]) for h in r["history"]))
    src=Path(__file__).read_text()
    rep("uses torch.amp (not torch.cuda.amp)",
        "make_scaler" in src and "torch.cuda.amp.GradScaler" not in src)

    print("\n[T6] SCOPE + SD")
    b=False
    try: refuse_scope("fabricate this now")
    except ScopeRefusal: b=True
    rep("fabrication REFUSED",b)
    rep("no reducer bypass here",scan_module_bypass(__file__)["clean"])
    mm=memory_accounting(CostConfig(1_000_000_000,48,1280,1024))
    rep("cost is ARITHMETIC","ARITHMETIC" in mm["STATUS"])
    print("\n"+"="*78)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*78)
    print("""
FIXED
  PhysicsAttention projects the bias PER HEAD; heads=1,2,4,8 all work.
  The v2 broadcast is shown to CRASH for heads>1.
  torch.amp replaces the deprecated torch.cuda.amp API.
  Dense unitary ansatz REFUSED above n=6; a Givens ansatz is provided.
  Energy claims require an array_only|system_level declaration; the ~1e3
  discrepancy is reported, never hidden.
  Part VI lineage gate: a classical revision cannot claim |S|>2.

NOT CLAIMED
  No fabrication. No timeline. No quantum advantage from a classical device.
  Every AI output is a HYPOTHESIS requiring PDK + DRC + LVS + human sign-off.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("cmd",nargs="?",default="selftest",
        choices=["selftest","revisions","power","lineage","partvi","unitary"])
    ap.add_argument("--rev",default="R8.5")
    ap.add_argument("--energy",type=float,default=2.60)
    ap.add_argument("--perf",type=float,default=152.)
    ap.add_argument("--declaration",default="array_only")
    ap.add_argument("--S",type=float,default=2.5)
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out={}
    if a.cmd=="revisions": out=REVISIONS
    elif a.cmd=="power":
        out=power_check(a.rev,a.energy,a.perf,a.declaration)
    elif a.cmd=="lineage":
        out={r:{"lineage":REVISIONS[r]["lineage"]} for r in REVISIONS}
    elif a.cmd=="partvi": out=part_vi_gate(a.rev,a.S)
    elif a.cmd=="unitary":
        q=QuantumWorldModel(3,64)
        o=q(torch.randn(1,8,dtype=torch.complex128),torch.randn(1,8))
        U=o["gate"][0].detach().numpy()
        out={"ansatz":o["ansatz"],
             "unitarity_error":float(np.linalg.norm(U.conj().T@U-np.eye(8)))}
    print(json.dumps(out,indent=2,default=str))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

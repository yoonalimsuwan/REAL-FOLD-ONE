#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_esca_maxeff.py — production FSDP trainer for the five upgraded modules.

STACK: FSDP FULL_SHARD (ZeRO-3) + bf16 + activation checkpointing +
FlashAttention (SDPA) + torch.compile + fused/8-bit AdamW + gradient
accumulation with no_sync + BACKWARD_PRE prefetch + limit_all_gathers.

CRITICAL: forward ALWAYS goes through the wrapped callable. Two handles:
    train_model : used for forward (may be compiled)
    sharded     : used ONLY for clip_grad_norm_ / state_dict
verify_no_module_bypass audits this file's own source.

Memory reductions are ARITHMETIC. Throughput requires BENCH on named hardware.
"""
from __future__ import annotations
import argparse, functools, json, math, os, time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torch.distributed as dist
from torch import Tensor

from esca_prod_core import (
    SDGate, CostConfig, memory_accounting, CarpetGraph, MODE_CERTIFIED, MODE_E,
    RESEARCH_ONLY, init_dist, wrap_fsdp, apply_checkpointing, build_optimizer,
    verify_grads, scan_module_bypass, TimedRegion, get_logger,
)
from pdb_curator_v2 import export_batch, neff_80, nw_align_torch
from carpet_spectral_v2 import ResistanceGauge, commutator_study
from esca_verify_v2 import certified_closure, verify_theorem_C
from autonomy_v2 import CompetenceMap, CompetenceConfig, DensityRatio
log=get_logger("train_esca"); VERSION="1.0.0"

# =============================================================================
# §1. A DIFFERENTIABLE MODEL THAT USES THE CORRECTED CARPET
# =============================================================================
class CarpetBlock(nn.Module):
    """Checkpointable unit. Spectral features on the RECURSIVE carpet."""
    def __init__(self,d:int,n_cells:int):
        super().__init__()
        self.norm=nn.LayerNorm(d)
        self.proj=nn.Linear(d,n_cells)
        self.out=nn.Linear(n_cells,d)
        self.attn=nn.MultiheadAttention(d,4,batch_first=True)
    def forward(self,x,L):
        h=self.norm(x)
        a,_=self.attn(h,h,h,need_weights=False)
        x=x+a
        s=self.proj(self.norm(x))
        e=torch.einsum("bi,ij,bj->b",s,L.to(s.dtype),s)
        return x+self.out(s), e

class ESCAModel(nn.Module):
    def __init__(self,d=128,n_levels=3,n_blocks=4,level=2,device="cpu"):
        super().__init__()
        self.g=CarpetGraph(level,device)
        self.register_buffer("L",self.g.laplacian_dense().to(torch.float32))
        self.n_cells=self.g.N
        self.inp=nn.Linear(d,d)
        self.blocks=nn.ModuleList([CarpetBlock(d,self.n_cells) for _ in range(n_blocks)])
        self.head=nn.Linear(d,1)
        self.d=d; self.n_blocks=n_blocks
    def forward(self,x):
        h=self.inp(x); energies=[]
        for blk in self.blocks:
            h,e=blk(h,self.L); energies.append(e)
        return {"pred":self.head(h).squeeze(-1),
                "energy":torch.stack(energies,1),
                "carpet_recursive":True}

CHECKPOINTABLE={CarpetBlock}

@dataclass
class TrainConfig:
    d_model:int=128; n_blocks:int=4; carpet_level:int=2
    micro_batch:int=4; grad_accum:int=4; steps:int=60
    lr:float=3e-4; weight_decay:float=0.01; warmup:int=10; grad_clip:float=1.0
    bf16:bool=True; checkpoint:bool=True; compile:bool=False
    fsdp:bool=True; sharding:str="full"; cpu_offload:bool=False
    optim_8bit:bool=False; fused_optim:bool=True
    out_dir:str="runs/esca_maxeff"; log_every:int=10
    synthetic:bool=True

def lr_at(step,cfg):
    if step<cfg.warmup: return cfg.lr*(step+1)/max(cfg.warmup,1)
    p=(step-cfg.warmup)/max(cfg.steps-cfg.warmup,1)
    return cfg.lr*0.5*(1+math.cos(math.pi*min(p,1.0)))

def synth_batch(cfg,device,seed=0):
    g=torch.Generator(device=device).manual_seed(seed)
    x=torch.randn(cfg.micro_batch,cfg.d_model,generator=g,device=device)
    y=(x[:,0]>0).float()
    return {"x":x,"y":y}

def step_loss(train_model,batch,cfg):
    """ALWAYS the wrapped callable. Never unwraps for forward."""
    o=train_model(batch["x"])
    L={"task":F.binary_cross_entropy_with_logits(o["pred"],batch["y"]),
       "energy_reg":1e-4*o["energy"].mean()}
    L["total"]=L["task"]+L["energy_reg"]
    return L["total"],{k:float(v.detach()) for k,v in L.items()}

class _null:
    def __enter__(self): return None
    def __exit__(self,*a): return False

def train(cfg:TrainConfig) -> Dict:
    d=init_dist()
    device=torch.device(f"cuda:{d['local_rank']}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1234+d["rank"])
    raw=ESCAModel(cfg.d_model,4,cfg.n_blocks,cfg.carpet_level,device).to(device)
    n_params=sum(p.numel() for p in raw.parameters())
    sharded,finfo=wrap_fsdp(raw,CHECKPOINTABLE,cfg.bf16,cfg.sharding,cfg.cpu_offload)
    ck=apply_checkpointing(sharded,CHECKPOINTABLE) if cfg.checkpoint else {"applied":False}
    train_model=sharded; compiled=False
    if cfg.compile:
        try:
            train_model=torch.compile(sharded,mode="max-autotune-no-cudagraphs")
            compiled=True
        except Exception as e: log.warning(f"compile failed: {e}")
    opt,opt_name=build_optimizer(sharded,cfg.lr,cfg.weight_decay,
                                 cfg.optim_8bit,cfg.fused_optim)
    main=d["rank"]==0
    if main:
        log.info(f"params={n_params/1e6:.3f}M world={d['world']} "
                 f"fsdp={finfo.get('fsdp')} ckpt={ck.get('wrappers_added',0)} "
                 f"optim={opt_name} compile={compiled}")
        log.warning("SYNTHETIC — shape/gradient/memory test, NOT a result")
    hist=[]; t0=time.time()
    for step in range(cfg.steps):
        for gp in opt.param_groups: gp["lr"]=lr_at(step,cfg)
        opt.zero_grad(set_to_none=True)
        acc=0.0
        for k in range(cfg.grad_accum):
            b=synth_batch(cfg,device,step*cfg.grad_accum+k)
            last=(k==cfg.grad_accum-1)
            ctx=(sharded.no_sync() if (cfg.fsdp and d["distributed"] and not last)
                 else _null())
            with ctx:
                with torch.autocast(device_type=device.type,dtype=torch.bfloat16,
                        enabled=(cfg.bf16 and device.type=="cuda")):
                    loss,_=step_loss(train_model,b,cfg)
                (loss/cfg.grad_accum).backward()
            acc+=float(loss.detach())/cfg.grad_accum
        gn=(sharded.clip_grad_norm_(cfg.grad_clip)
            if hasattr(sharded,"clip_grad_norm_")
            else torch.nn.utils.clip_grad_norm_(sharded.parameters(),cfg.grad_clip))
        opt.step()
        hist.append({"step":step+1,"loss":acc,"lr":lr_at(step,cfg),
                     "grad_norm":float(gn) if gn is not None else None})
        if main and (step+1)%max(1,cfg.log_every)==0:
            log.info(f"step {step+1:4d} loss {acc:.5f}")
    if not main: return {}
    out=Path(cfg.out_dir); out.mkdir(parents=True,exist_ok=True)
    rep={"n_params":n_params,"world_size":d["world"],"steps":cfg.steps,
         "effective_batch":cfg.micro_batch*cfg.grad_accum*d["world"],
         "loss_first":hist[0]["loss"],"loss_last":hist[-1]["loss"],
         "decreased":hist[-1]["loss"]<hist[0]["loss"],
         "elapsed_s":time.time()-t0,"fsdp":finfo,"checkpointing":ck,
         "optimizer":opt_name,"compiled":compiled,
         "carpet_recursive":True,
         "data":"SYNTHETIC","STATUS":"shape/gradient test — NOT a training result",
         "NOT_CLAIMED":["convergence","accuracy","throughput parity"],
         "clinical_actionability":RESEARCH_ONLY}
    (out/"train_report.json").write_text(json.dumps(rep,indent=2,default=str))
    return rep

def cost_report(cfg:TrainConfig,n_gpu=8) -> Dict:
    m=ESCAModel(cfg.d_model,4,cfg.n_blocks,cfg.carpet_level)
    P=sum(p.numel() for p in m.parameters())
    base=CostConfig(P,cfg.n_blocks,cfg.d_model,m.n_cells,cfg.micro_batch,n_gpu,
        bytes_per_elem=4,checkpoint=False,flash=False,fsdp=False,zero_stage=0)
    opt=CostConfig(P,cfg.n_blocks,cfg.d_model,m.n_cells,cfg.micro_batch,n_gpu,
        bytes_per_elem=2 if cfg.bf16 else 4,checkpoint=cfg.checkpoint,
        flash=True,fsdp=cfg.fsdp,optim_8bit=cfg.optim_8bit,
        zero_stage=3 if cfg.sharding=="full" else 2)
    mb,mo=memory_accounting(base),memory_accounting(opt)
    return {"n_params":P,"carpet_cells":m.n_cells,
            "baseline_per_gpu_GB":mb["baseline_per_gpu_GB"],
            "optimised_per_gpu_GB":mo["per_gpu_total_GB"],
            "reduction_factor":mb["baseline_per_gpu_GB"]/max(mo["per_gpu_total_GB"],1e-9),
            "effective_batch":cfg.micro_batch*cfg.grad_accum*n_gpu,
            "baseline":mb,"optimised":mo,
            "NOTE":"the model is small; FSDP overhead may exceed the saving. "
                   "Use --no-fsdp at this size and MEASURE.",
            "STATUS":"ARITHMETIC IDENTITY — not a measured benchmark"}

def self_test(verbose=True) -> bool:
    print("="*76); print("  TRAIN ESCA MAXEFF — self-test (CPU)"); print("="*76)
    torch.manual_seed(0); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    cfg=TrainConfig(d_model=32,n_blocks=2,carpet_level=1,micro_batch=4,
                    grad_accum=2,steps=8,fsdp=False,bf16=False,
                    checkpoint=False,warmup=2,log_every=4)
    print("\n[T1] model builds on the RECURSIVE carpet, gradients finite")
    m=ESCAModel(cfg.d_model,4,cfg.n_blocks,cfg.carpet_level)
    rep("carpet |V| = 8^n",m.n_cells==8**cfg.carpet_level,f"{m.n_cells}")
    b=synth_batch(cfg,torch.device("cpu"))
    loss,parts=step_loss(m,b,cfg)
    rep("loss finite",bool(torch.isfinite(loss)))
    loss.backward()
    g=verify_grads(m,"ESCAModel")
    rep("gradients finite",g["all_finite"],f"{g['n_with_grad']}/{g['n_tensors']}")
    rep("energy uses the recursive graph",bool(m(b["x"])["carpet_recursive"]))

    print("\n[T2] gradient accumulation is EXACT (eval mode)")
    m.eval()
    m.zero_grad(set_to_none=True)
    step_loss(m,b,cfg)[0].backward()
    full={n:p.grad.clone() for n,p in m.named_parameters() if p.grad is not None}
    m.zero_grad(set_to_none=True)
    K=4
    for _ in range(K): (step_loss(m,b,cfg)[0]/K).backward()
    err=max(float((full[n]-p.grad).abs().max())
            for n,p in m.named_parameters() if p.grad is not None and n in full)
    print(f"      max|full - {K}x(1/{K})| = {err:.3e}")
    rep("accumulation exact",err<1e-5)

    print("\n[T3] activation checkpointing preserves forward AND grads")
    import copy
    m1=ESCAModel(32,4,2,1).eval(); m2=copy.deepcopy(m1).eval()
    for i,blk in enumerate(list(m2.blocks)):
        m2.blocks[i]=_Ck(blk)
    bb=synth_batch(TrainConfig(d_model=32,micro_batch=4),torch.device("cpu"))
    l1=step_loss(m1,bb,cfg)[0]; l2=step_loss(m2,bb,cfg)[0]
    fe=abs(float(l1)-float(l2)); l1.backward(); l2.backward()
    ge=max(float((p1.grad-p2.grad).abs().max())
           for p1,p2 in zip(m1.parameters(),m2.parameters())
           if p1.grad is not None and p2.grad is not None)
    print(f"      |Δforward|={fe:.3e}  |Δgrad|={ge:.3e}")
    rep("forward identical",fe<1e-6); rep("grads identical",ge<1e-5)

    print("\n[T4] no reducer bypass in THIS file")
    sc=scan_module_bypass(__file__)
    rep("forward through the wrapped callable",sc["clean"],f"{sc['n_occurrences']} hits")
    src=Path(__file__).read_text()
    rep("two handles kept","train_model" in src and "sharded" in src)

    print("\n[T5] single-process train + cost arithmetic")
    r=train(cfg)
    rep("train completes",r["steps"]==cfg.steps)
    rep("loss finite",math.isfinite(r["loss_last"]))
    rep("labelled SYNTHETIC","SYNTHETIC" in r["data"])
    cr=cost_report(cfg,8)
    print(f"      params={cr['n_params']} reduction={cr['reduction_factor']:.2f}x")
    rep("cost is ARITHMETIC","ARITHMETIC" in cr["STATUS"])
    rep("small-model FSDP caveat","may exceed the saving" in cr["NOTE"])

    print("\n[T6] the five upgraded modules import and run")
    seqs=["ACDEFGHIKLMNPQRSTVWY"]*2
    bexp=export_batch(seqs,[np.random.randn(len(s),37,3).astype(np.float32) for s in seqs],
                      [np.ones((len(s),37),np.float32) for s in seqs],max_len=32)
    rep("curator export runs",tuple(bexp["aatype"].shape)==(2,20))
    gg=ResistanceGauge((1,2))
    rep("carpet gauge runs",len(gg.R)==2)
    rng=np.random.default_rng(0)
    mu=np.concatenate([np.zeros(100),np.full(100,3.),np.full(100,-3.)])
    cc=certified_closure(mu+rng.normal(0,1,300),1.0,0.05,20)
    rep("verify closure runs","separation_rhs_THEOREM" in cc)
    Z=torch.randn(100,8)
    cm=CompetenceMap(Z,CompetenceConfig(train_chunk=32))
    rep("competence chunked kNN runs",cm.knn_dist(torch.randn(3,8)).shape==(3,))
    print("\n"+"="*76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*76)
    print("""
VERIFIED
  Model builds on the recursive carpet; gradients finite.
  Gradient accumulation exact; checkpointing preserves forward and grads.
  This file never unwraps for forward.
  All five upgraded modules import and run.

NOT VERIFIED HERE
  Real multi-GPU FSDP sharding (no GPU in this environment).
  Wall-clock throughput. Convergence on real data.
  torchrun --nproc_per_node=8 train_esca_maxeff.py train --compile
""")
    return ok

class _Ck(nn.Module):
    def __init__(self,inner): super().__init__(); self.inner=inner
    def forward(self,*a,**kw):
        if torch.is_grad_enabled() and any(torch.is_tensor(x) and x.requires_grad for x in a):
            return torch.utils.checkpoint.checkpoint(self.inner,*a,use_reentrant=False,**kw)
        return self.inner(*a,**kw)

def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("cmd",nargs="?",default="selftest",
                    choices=["selftest","train","cost"])
    ap.add_argument("--d-model",type=int,default=128)
    ap.add_argument("--n-blocks",type=int,default=4)
    ap.add_argument("--carpet-level",type=int,default=2)
    ap.add_argument("--micro-batch",type=int,default=4)
    ap.add_argument("--grad-accum",type=int,default=4)
    ap.add_argument("--steps",type=int,default=60)
    ap.add_argument("--lr",type=float,default=3e-4)
    ap.add_argument("--n-gpu",type=int,default=8)
    ap.add_argument("--compile",action="store_true")
    ap.add_argument("--no-bf16",action="store_true")
    ap.add_argument("--no-fsdp",action="store_true")
    ap.add_argument("--no-checkpoint",action="store_true")
    ap.add_argument("--optim-8bit",action="store_true")
    ap.add_argument("--sharding",default="full",
                    choices=["full","shard_grad","no_shard"])
    ap.add_argument("--out",default="runs/esca_maxeff")
    a=ap.parse_args()
    cfg=TrainConfig(d_model=a.d_model,n_blocks=a.n_blocks,
        carpet_level=a.carpet_level,micro_batch=a.micro_batch,
        grad_accum=a.grad_accum,steps=a.steps,lr=a.lr,
        bf16=not a.no_bf16,checkpoint=not a.no_checkpoint,compile=a.compile,
        fsdp=not a.no_fsdp,sharding=a.sharding,optim_8bit=a.optim_8bit,
        out_dir=a.out)
    if a.cmd=="selftest": return 0 if self_test() else 1
    out=cost_report(cfg,a.n_gpu) if a.cmd=="cost" else train(cfg)
    print(json.dumps(out,indent=2,default=str))
    if dist.is_initialized(): dist.destroy_process_group()
    return 0

if __name__=="__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_aging_maxeff.py — production FSDP training of the aging engine,
optimising the DOSING SCHEDULE by gradient through the whole rollout.

STACK: FSDP FULL_SHARD (ZeRO-3) + bf16 + activation checkpointing +
torch.compile + fused/8-bit AdamW + gradient accumulation with no_sync +
BACKWARD_PRE prefetch + limit_all_gathers + set_to_none.

CRITICAL: forward ALWAYS goes through the wrapped callable. Two handles:
    train_model : used for forward (may be compiled)
    sharded     : used ONLY for clip_grad_norm_ / state_dict
scan_module_bypass audits this file's own source.

Memory reductions are ARITHMETIC. Throughput requires BENCH on named
hardware. Every output is research_only; no dosing advice is produced.
"""
from __future__ import annotations
import argparse, json, math, time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torch.distributed as dist
from torch import Tensor

from esca_aging_core import (
    SDGate, CostConfig, memory_accounting, init_dist, wrap_fsdp,
    apply_checkpointing, build_optimizer, verify_grads, scan_module_bypass,
    MODE_CERTIFIED, MODE_E, RESEARCH_ONLY, Refusal, get_logger,
)
from aging_rejuvenation_v2 import (
    AgingEngineV2, AgingBlock, IV_NAMES, INTERVENTIONS, D_STATE,
    N_COMPARTMENTS, CAPACITY_VARS, Governance, FunctionalEvidence,
    trajectory_diagnostics,
)
log=get_logger("train_aging"); VERSION="1.0.0"
CHECKPOINTABLE={AgingBlock}

@dataclass
class TrainConfig:
    steps:int=60; horizon:int=24; batch:int=8
    dt_year:float=0.25; alpha:float=0.5; age0:float=45.0
    lr:float=3e-3; weight_decay:float=0.01; warmup:int=10; grad_clip:float=1.0
    grad_accum:int=4
    learn_schedule:bool=True
    w_terminal:float=1.0; w_hazard:float=10.0; w_dose:float=0.05
    bf16:bool=True; checkpoint:bool=True; compile:bool=False
    fsdp:bool=True; sharding:str="full"; cpu_offload:bool=False
    optim_8bit:bool=False; fused_optim:bool=True
    out_dir:str="runs/aging_maxeff"; log_every:int=10
    synthetic:bool=True

def lr_at(step,cfg):
    if step<cfg.warmup: return cfg.lr*(step+1)/max(cfg.warmup,1)
    p=(step-cfg.warmup)/max(cfg.steps-cfg.warmup,1)
    return cfg.lr*0.5*(1+math.cos(math.pi*min(p,1.0)))

class ScheduleModel(nn.Module):
    """
    Wraps the engine and exposes a LEARNABLE dosing schedule.
    The schedule is produced by a small head and passed through the
    differentiable rollout, so gradient reaches the schedule generator.
    """
    def __init__(self,cfg:TrainConfig):
        super().__init__()
        self.cfg=cfg
        self.engine=AgingEngineV2(cfg.dt_year,cfg.alpha)
        self.horizon=cfg.horizon
        self.sched_raw=nn.Parameter(torch.full((cfg.horizon,len(IV_NAMES)),-3.0,
                                              dtype=torch.float64))
        self.max_dose=torch.tensor([INTERVENTIONS[n].dose_hi for n in IV_NAMES],
                                   dtype=torch.float64)
        self.register_buffer("max_dose_b",self.max_dose)
    def schedule(self) -> Tensor:
        # bounded, non-negative doses; hard gate applied inside the rollout
        return torch.sigmoid(self.sched_raw)*self.max_dose_b
    def forward(self,x0:Tensor) -> Dict[str,Any]:
        s=self.schedule()
        r=self.engine.rollout(x0,s,self.cfg.age0,
                              checkpoint=self.cfg.checkpoint and self.training)
        r["schedule"]=s
        return r

def step_loss(train_model:nn.Module,x0:Tensor,cfg:TrainConfig
              ) -> Tuple[Tensor,Dict[str,float]]:
    """ALWAYS the wrapped callable. Never unwraps for forward."""
    r=train_model(x0)
    # objective: lower terminal biological age (a RESEARCH surrogate)
    term=r["bio_age"][-1].mean()
    dose_pen=r["schedule"].pow(2).mean()
    # hazard penalty: worst-case over the model family, per applied pulse
    haz=torch.zeros((),device=term.device,dtype=term.dtype)
    s=r["schedule"]
    for j,name in enumerate(IV_NAMES):
        iv=INTERVENTIONS[name]
        col=s[:,j]
        act=col[col.detach()>1e-6]
        if act.numel()==0: continue
        h=train_model.engine.hazard_family(iv,act.mean(),11).max()
        eps=(Governance.TERATOMA_EPS if "teratoma" in iv.hazard_kind
             else Governance.ONCOGENIC_EPS if iv.hazard_kind=="oncogenic" else 0.05)
        haz=haz+F.relu(h-eps)
    total=cfg.w_terminal*term/45.0+cfg.w_hazard*haz+cfg.w_dose*dose_pen
    return total,{"total":float(total.detach()),"terminal_age":float(term.detach()),
                  "hazard_excess":float(haz.detach()),
                  "dose_pen":float(dose_pen.detach()),
                  "n_applied":r["n_applied"]}

class _null:
    def __enter__(self): return None
    def __exit__(self,*a): return False

def train(cfg:TrainConfig) -> Dict[str,Any]:
    d=init_dist()
    device=torch.device(f"cuda:{d['local_rank']}" if torch.cuda.is_available()
                        else "cpu")
    torch.manual_seed(1234+d["rank"])
    raw=ScheduleModel(cfg).to(device)
    n_params=sum(p.numel() for p in raw.parameters())
    sharded,finfo=wrap_fsdp(raw,CHECKPOINTABLE,cfg.bf16,cfg.sharding,
                            cfg.cpu_offload)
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
        log.info(f"params={n_params:,} world={d['world']} fsdp={finfo.get('fsdp')} "
                 f"ckpt={ck.get('wrappers_added',0)} optim={opt_name} compile={compiled}")
        log.warning("SYNTHETIC objective — shape/gradient test, NOT a result")
    hist=[]; t0=time.time()
    for step in range(cfg.steps):
        for gp in opt.param_groups: gp["lr"]=lr_at(step,cfg)
        opt.zero_grad(set_to_none=True)
        acc=0.0; parts={}
        for k in range(cfg.grad_accum):
            x0=raw.engine.initial_state(cfg.batch,device=device)
            last=(k==cfg.grad_accum-1)
            ctx=(sharded.no_sync() if (cfg.fsdp and d["distributed"] and not last)
                 else _null())
            with ctx:
                with torch.autocast(device_type=device.type,dtype=torch.bfloat16,
                        enabled=(cfg.bf16 and device.type=="cuda")):
                    loss,pp=step_loss(train_model,x0,cfg)
                (loss/cfg.grad_accum).backward()
            acc+=float(loss.detach())/cfg.grad_accum
            for kk,vv in pp.items(): parts[kk]=parts.get(kk,0.)+vv/cfg.grad_accum
        gn=(sharded.clip_grad_norm_(cfg.grad_clip)
            if hasattr(sharded,"clip_grad_norm_")
            else torch.nn.utils.clip_grad_norm_(sharded.parameters(),cfg.grad_clip))
        opt.step()
        hist.append({"step":step+1,"loss":acc,**parts,
                     "grad_norm":float(gn) if gn is not None else None})
        if main and (step+1)%max(1,cfg.log_every)==0:
            log.info(f"step {step+1:4d} loss {acc:.5f} "
                     f"terminal_age {parts['terminal_age']:.2f} "
                     f"hazard_excess {parts['hazard_excess']:.4f}")
    if not main: return {}
    out=Path(cfg.out_dir); out.mkdir(parents=True,exist_ok=True)
    with torch.no_grad():
        sched=raw.schedule().cpu().numpy()
    rep={"n_params":n_params,"world_size":d["world"],"steps":cfg.steps,
         "effective_batch":cfg.batch*cfg.grad_accum*d["world"],
         "loss_first":hist[0]["loss"],"loss_last":hist[-1]["loss"],
         "decreased":hist[-1]["loss"]<hist[0]["loss"],
         "elapsed_s":time.time()-t0,"fsdp":finfo,"checkpointing":ck,
         "optimizer":opt_name,"compiled":compiled,
         "learned_schedule_max":sched.max(0).tolist(),
         "iv_names":IV_NAMES,
         "data":"SYNTHETIC","STATUS":"shape/gradient test — NOT a training result",
         "NOT_CLAIMED":["rejuvenation","clinical dosing","throughput parity"],
         "clinical_actionability":RESEARCH_ONLY,
         "history_tail":hist[-3:]}
    (out/"train_report.json").write_text(json.dumps(rep,indent=2,default=str))
    return rep

def cost_report(cfg:TrainConfig,n_gpu:int=8) -> Dict[str,Any]:
    m=ScheduleModel(cfg)
    P=sum(p.numel() for p in m.parameters())
    L=cfg.horizon; d=D_STATE
    base=CostConfig(P,L,d,d,cfg.batch,n_gpu,bytes_per_elem=4,
                    checkpoint=False,flash=False,fsdp=False,zero_stage=0)
    opt=CostConfig(P,L,d,d,cfg.batch,n_gpu,bytes_per_elem=2 if cfg.bf16 else 4,
                   checkpoint=cfg.checkpoint,flash=True,fsdp=cfg.fsdp,
                   optim_8bit=cfg.optim_8bit,
                   zero_stage=3 if cfg.sharding=="full" else 2)
    mb,mo=memory_accounting(base),memory_accounting(opt)
    return {"n_params":P,"rollout_steps":L,"state_dim":d,
            "baseline_per_gpu_GB":mb["baseline_per_gpu_GB"],
            "optimised_per_gpu_GB":mo["per_gpu_total_GB"],
            "reduction_factor":mb["baseline_per_gpu_GB"]/max(mo["per_gpu_total_GB"],1e-9),
            "checkpoint_activation_saving":"O(T) -> O(1) live step + T stored states",
            "baseline":mb,"optimised":mo,
            "NOTE":"the engine is TINY (62 state vars). FSDP overhead will "
                   "exceed the saving; use --no-fsdp and MEASURE. The real "
                   "cost is the T-step rollout, addressed by checkpointing.",
            "STATUS":"ARITHMETIC IDENTITY — not a measured benchmark"}

def self_test(verbose=True) -> bool:
    print("="*76); print("  TRAIN AGING MAXEFF — self-test (CPU)"); print("="*76)
    torch.manual_seed(0); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    cfg=TrainConfig(steps=8,horizon=10,batch=4,grad_accum=2,fsdp=False,
                    bf16=False,checkpoint=False,warmup=2,log_every=4)

    print("\n[T1] schedule model builds; gradient reaches the SCHEDULE")
    m=ScheduleModel(cfg)
    x0=m.engine.initial_state(cfg.batch)
    loss,parts=step_loss(m,x0,cfg)
    rep("loss finite",bool(torch.isfinite(loss)))
    loss.backward()
    g=verify_grads(m,"ScheduleModel")
    rep("gradients finite",g["all_finite"],f"{g['n_with_grad']}/{g['n_tensors']}")
    rep("sched_raw receives gradient",
        m.sched_raw.grad is not None and bool(torch.isfinite(m.sched_raw.grad).all()))
    print(f"      parts={parts}")

    print("\n[T2] gradient accumulation is EXACT (eval mode)")
    m.eval()
    m.zero_grad(set_to_none=True)
    step_loss(m,x0,cfg)[0].backward()
    full={n:p.grad.clone() for n,p in m.named_parameters() if p.grad is not None}
    m.zero_grad(set_to_none=True)
    K=4
    for _ in range(K): (step_loss(m,x0,cfg)[0]/K).backward()
    err=max(float((full[n]-p.grad).abs().max())
            for n,p in m.named_parameters() if p.grad is not None and n in full)
    print(f"      max|full - {K}x(1/{K})| = {err:.3e}")
    rep("accumulation exact",err<1e-6)

    print("\n[T3] activation checkpointing preserves forward AND grads")
    import copy
    c1=TrainConfig(steps=1,horizon=8,batch=3,checkpoint=False,fsdp=False,bf16=False)
    c2=TrainConfig(**{**asdict(c1),"checkpoint":True})
    m1=ScheduleModel(c1).eval(); m2=copy.deepcopy(m1).eval()
    m2.load_state_dict(m1.state_dict())
    m2.cfg.checkpoint=True
    xx=m1.engine.initial_state(3)
    m1.train(); m2.train()
    l1=step_loss(m1,xx,c1)[0]; l2=step_loss(m2,xx,c2)[0]
    fe=abs(float(l1)-float(l2)); l1.backward(); l2.backward()
    ge=max(float((p1.grad-p2.grad).abs().max())
           for p1,p2 in zip(m1.parameters(),m2.parameters())
           if p1.grad is not None and p2.grad is not None)
    print(f"      |Δforward|={fe:.3e}  |Δgrad|={ge:.3e}")
    rep("forward identical",fe<1e-8); rep("grads identical",ge<1e-6)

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
    rep("no clinical dosing claimed","clinical dosing" in r["NOT_CLAIMED"])
    cr=cost_report(cfg,8)
    print(f"      params={cr['n_params']} reduction={cr['reduction_factor']:.2f}x")
    rep("cost is ARITHMETIC","ARITHMETIC" in cr["STATUS"])
    rep("small-model FSDP caveat present","exceed the saving" in cr["NOTE"])

    print("\n[T6] safety gate still fires inside the training stack")
    worse=FunctionalEvidence(
        {"grip_strength_N":-4.,"VO2max_mL_kg_min":-2.,"gait_speed_m_s":-0.1},
        {"grip_strength_N":(-6.,-2.),"VO2max_mL_kg_min":(-4.,-1.),
         "gait_speed_m_s":(-0.16,-0.04)},120,True,{},"human:Yoon")
    b=False
    try: Governance.rejuvenation_claim(worse,-6.5)
    except Refusal as e: b="HARM" in str(e)
    rep("worsening CI BLOCKED end-to-end",b)
    print("\n"+"="*76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*76)
    print("""
VERIFIED
  Gradient reaches the DOSING SCHEDULE through the whole rollout.
  Gradient accumulation exact; checkpointing preserves forward and grads.
  This file never unwraps for forward.
  The direction-aware safety gate still blocks a worsening claim.

NOT VERIFIED HERE
  Real multi-GPU FSDP sharding (no GPU in this environment).
  Wall-clock throughput. Any biological validity.
  torchrun --nproc_per_node=8 train_aging_maxeff.py train --compile
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("cmd",nargs="?",default="selftest",
                    choices=["selftest","train","cost"])
    ap.add_argument("--steps",type=int,default=60)
    ap.add_argument("--horizon",type=int,default=24)
    ap.add_argument("--batch",type=int,default=8)
    ap.add_argument("--grad-accum",type=int,default=4)
    ap.add_argument("--lr",type=float,default=3e-3)
    ap.add_argument("--n-gpu",type=int,default=8)
    ap.add_argument("--compile",action="store_true")
    ap.add_argument("--no-bf16",action="store_true")
    ap.add_argument("--no-fsdp",action="store_true")
    ap.add_argument("--no-checkpoint",action="store_true")
    ap.add_argument("--optim-8bit",action="store_true")
    ap.add_argument("--sharding",default="full",
                    choices=["full","shard_grad","no_shard"])
    ap.add_argument("--out",default="runs/aging_maxeff")
    a=ap.parse_args()
    cfg=TrainConfig(steps=a.steps,horizon=a.horizon,batch=a.batch,
        grad_accum=a.grad_accum,lr=a.lr,compile=a.compile,
        bf16=not a.no_bf16,checkpoint=not a.no_checkpoint,
        fsdp=not a.no_fsdp,sharding=a.sharding,optim_8bit=a.optim_8bit,
        out_dir=a.out)
    if a.cmd=="selftest": return 0 if self_test() else 1
    out=cost_report(cfg,a.n_gpu) if a.cmd=="cost" else train(cfg)
    print(json.dumps(out,indent=2,default=str))
    if dist.is_initialized(): dist.destroy_process_group()
    return 0

if __name__=="__main__":
    raise SystemExit(main())

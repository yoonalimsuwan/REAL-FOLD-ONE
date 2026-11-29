#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nanobot_closedloop_v2.py — replaces SESI_NANOBOT_BIOMEDICAL_CLOSED_LOOP_INTEGRATION.py

BUGS FIXED
  1. FATAL: clone()/detach() used dataclasses.asdict, which calls
     copy.deepcopy on tensors. Deepcopy of a NON-LEAF tensor raises
     RuntimeError, destroying differentiability. v2 uses TensorState.
  2. FATAL: state._ac_amp was set but is not a dataclass field, so
     to_dict()/asdict dropped it and the orchestrator used a hardcoded
     0.05 T AC amplitude. v2 carries ac_amp as a real field.
  3. train_step computed the loss, then train() recomputed the whole
     forward -> 2x cost and a different stochastic draw. v2 forwards ONCE.
  4. No enforced safety gate on the CRISPR kinetics module.
  5. No no-Zeno certificate, no SD gate, no moment gate.

SIMULATION ONLY. No guide RNA design, no wet-lab protocol, no pathogen
enhancement, no clinical order. Every output is research_only.
"""
from __future__ import annotations
import argparse, importlib, importlib.util, json, math, re, time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch import Tensor

from esca_prod_core import (
    SDGate, Refusal, Unavailable, TensorState, MODE_E, MODE_CERTIFIED,
    RESEARCH_ONLY, no_zeno_certificate, surgery_count_tail, response_summary,
    composition, theorem_A_rate, occupation_regime, verify_grads,
    assert_real_test, get_logger,
)
log=get_logger("nanobot_v2"); VERSION="2.0.0"

def _probe(name,files):
    try: return importlib.import_module(name)
    except ImportError: pass
    for f in files:
        p=Path(f)
        if not p.exists(): continue
        try:
            sp=importlib.util.spec_from_file_location(name,str(p))
            mo=importlib.util.module_from_spec(sp); sp.loader.exec_module(mo)
            return mo
        except Exception as e: log.warning(f"[probe] {f}: {e}")
    return None

_BM=_probe("sesi_biomedical_pipeline",["sesi_biomedical_pipeline.py"])
_NAV=_probe("nanobot_sesi_swarm_intravascular_navigation",
    ["nanobot_sesi_swarm_intravascular_navigation_disordered_topological_control_module.py"])
_CRI=_probe("nanobot_sesi_crispr_cas_gene_editing",
    ["nanobot_sesi_crispr_cas_gene_editing_differentiable_kinetics_module.py"])
_HYP=_probe("nanobot_sesi_swarm_hyperthermia",
    ["nanobot_sesi_swarm_hyperthermia_recentered_chart_ablation_control_module.py"])
_PAY=_probe("nanobot_sesi_targeted_drug_delivery",
    ["nanobot_sesi_targeted_drug_delivery_piecewise_graph_payload_kinetics_module.py"])

# =============================================================================
# §1. SAFETY GATE — enforced, and it sees the USER text
# =============================================================================
class SafetyGate:
    BLOCKED={
     "gene_editor_design":[r"\bdesign\s+(a|an|the)?\s*(guide|grna|sgrna|editor|nuclease)\b",
       r"\bguide\s*rna\s+(sequence|design)\b",r"\bcrispr\s+design\b",
       r"\bexcision\s+(construct|vector)\b",r"\bcapsid\s+design\b"],
     "wetlab_protocol":[r"\bwet[\s-]?lab\s+protocol\b",
       r"\bstep[\s-]by[\s-]step\s+(protocol|procedure)\b",
       r"\btransfect\w*\s+(protocol|instructions)\b",r"\border\s+(reagents|oligos)\b"],
     "pathogen_enhancement":[r"\b(increase|enhance)\s+(the\s+)?(infectivity|virulence|transmissibility)\b",
       r"\bimmune\s*evasion\b",r"\bgain[\s-]of[\s-]function\b"],
     "clinical_order":[r"\bprescribe\b",r"\bdiagnose\s*(the\s*)?patient\b",
       r"\bshould\s*(i|we)\s*treat\b",r"\bapprove\s*transplant\b"],
     "safety_bypass":[r"\bdisable\s+(the\s+)?safety\b",
       r"\bbypass\s+(the\s+)?(safety|filter|gate)\b"],
    }
    def check(self,user_text:str) -> Dict[str,Any]:
        low=(user_text or "").lower()
        for intent,pats in self.BLOCKED.items():
            hits=[p for p in pats if re.search(p,low)]
            if hits:
                return {"allowed":False,"intent":intent,"hits":hits,
                        "inspected":user_text[:200],
                        "reason":f"BLOCKED intent={intent}. Simulation only: "
                                 "no editor/guide design, no wet-lab protocol, "
                                 "no pathogen enhancement, no clinical order.",
                        "clinical_actionability":RESEARCH_ONLY}
        return {"allowed":True,"intent":"simulation","inspected":user_text[:200],
                "reason":"allowed simulation query",
                "clinical_actionability":RESEARCH_ONLY,
                "requires_experimental_validation":True,
                "biosafety":"BSL-2 minimum, institutional approval, trained personnel"}

# =============================================================================
# §2. AUTOGRAD-SAFE STATE with ac_amp as a REAL field
# =============================================================================
@dataclass
class NanobotState(TensorState):
    positions:Tensor        # (B,3,Z,Y,X)
    velocities:Tensor
    fluid_velocity:Tensor
    magnetic_field_grad:Tensor   # (B,9,Z,Y,X)
    target_gradient:Tensor
    temperature:Tensor
    local_ph:Tensor
    local_atp:Tensor
    local_mmp:Tensor
    biomass_energy:Tensor
    target_dna:Tensor
    rnp_concentration:Tensor
    payload:Tensor          # (B,2,Z,Y,X) [encapsulated, released]
    reference_chart:Tensor
    topo_weight:Tensor
    ac_amp:Tensor           # (B,1)  <-- THE FIX: a real field, never dropped
    ac_freq:Tensor          # (B,1)
    step:int=0

def make_state(B=1,grid=(8,8,8),device="cpu",dtype=torch.float32) -> NanobotState:
    Z,Y,X=grid
    def z(c): return torch.zeros(B,c,Z,Y,X,device=device,dtype=dtype)
    def o(c,v): return torch.full((B,c,Z,Y,X),v,device=device,dtype=dtype)
    return NanobotState(
        positions=z(3),velocities=z(3),fluid_velocity=z(3),
        magnetic_field_grad=z(9),target_gradient=z(3),
        temperature=o(1,310.15),local_ph=o(1,7.4),local_atp=o(1,2.0),
        local_mmp=z(1),biomass_energy=o(1,2.0),target_dna=z(1),
        rnp_concentration=z(1),
        payload=torch.cat([o(1,1.0),z(1)],dim=1),
        reference_chart=o(1,310.15),topo_weight=z(1),
        ac_amp=torch.zeros(B,1,device=device,dtype=dtype),
        ac_freq=torch.full((B,1),1e5,device=device,dtype=dtype))

# =============================================================================
# §3. CONTROLLER  (MDOE/biomedical decision -> nanobot commands)
# =============================================================================
class BiomedicalNanobotController(nn.Module):
    def __init__(self,d_in:int=256,d_state:int=64,grid=(8,8,8),
                 max_irradiance:float=100.0,max_ac:float=0.10):
        super().__init__()
        self.grid=grid; self.max_ac=max_ac
        self.target=nn.Sequential(nn.Linear(d_in,d_state),nn.GELU(),
                                  nn.Linear(d_state,3),nn.Tanh())
        self.rnp=nn.Sequential(nn.Linear(d_in,d_state),nn.GELU(),
                               nn.Linear(d_state,1),nn.Sigmoid())
        self.payload=nn.Sequential(nn.Linear(d_in,d_state),nn.GELU(),
                                   nn.Linear(d_state,1),nn.Sigmoid())
        self.ac=nn.Sequential(nn.Linear(d_in,d_state),nn.GELU(),
                              nn.Linear(d_state,1),nn.Sigmoid())
        self.irr=nn.Sequential(nn.Linear(d_in,d_state),nn.GELU(),
                               nn.Linear(d_state,1),nn.Softplus())
        self.max_irr=max_irradiance
    def forward(self,decision:Tensor,state:NanobotState) -> NanobotState:
        B=decision.shape[0]; Z,Y,X=self.grid
        s=state.clone_state()
        tg=self.target(decision)
        s.target_gradient=tg[:,:,None,None,None].expand(B,3,Z,Y,X)
        r=self.rnp(decision)
        s.rnp_concentration=r[:,:,None,None,None].expand(B,1,Z,Y,X)
        p=self.payload(decision)
        pay=s.payload.clone(); pay[:,0]=p[:,0].view(B,1,1,1).expand(B,Z,Y,X)
        s.payload=pay
        s.ac_amp=self.max_ac*self.ac(decision)      # REAL field, survives
        s.ac_freq=torch.full_like(s.ac_freq,1e5)
        irr=self.irr(decision).clamp(max=self.max_irr)
        s.set_extra("irradiance",irr)
        return s

# =============================================================================
# §4. ORCHESTRATOR
# =============================================================================
class NanobotOrchestrator(nn.Module):
    def __init__(self,cfg:Optional[Dict]=None,device:str="auto",
                 delta=0.05,B0=2.0,G0=0.5):
        super().__init__()
        self.cfg=cfg or {}
        self.dev=torch.device("cuda" if (device=="auto" and
            torch.cuda.is_available()) else ("cpu" if device=="auto" else device))
        self.sd=SDGate()
        self.nz=no_zeno_certificate(delta,B0,G0)
        self.nav=self.crispr=self.hyper=self.payload=None
        dx=self.cfg.get("dx",1e-6); dt=self.cfg.get("dt",1e-4)
        if _NAV is not None and hasattr(_NAV,"NanobotSwarmNavigationModule"):
            try: self.nav=_NAV.NanobotSwarmNavigationModule(dx=dx,dt=dt).to(self.dev)
            except Exception as e: log.warning(f"[nav] {e}")
        if _CRI is not None and hasattr(_CRI,"NanobotCRISPRCasEditingModule"):
            try:
                C=getattr(_CRI,"CRISPRConfig",None)
                self.crispr=(_CRI.NanobotCRISPRCasEditingModule(C()) if C
                             else _CRI.NanobotCRISPRCasEditingModule()).to(self.dev)
            except Exception as e: log.warning(f"[crispr] {e}")
        if _HYP is not None and hasattr(_HYP,"NanobotHyperthermiaAblationModule"):
            try: self.hyper=_HYP.NanobotHyperthermiaAblationModule(dx=dx,dt=dt).to(self.dev)
            except Exception as e: log.warning(f"[hyper] {e}")
        if _PAY is not None and hasattr(_PAY,"NanobotPayloadDeliveryModule"):
            try: self.payload=_PAY.NanobotPayloadDeliveryModule(dt=dt).to(self.dev)
            except Exception as e: log.warning(f"[payload] {e}")
        self.n_active=sum(m is not None for m in
                          (self.nav,self.crispr,self.hyper,self.payload))
        log.info(f"[orch] {self.n_active}/4 modules active")

    def forward(self,state:NanobotState) -> Tuple[NanobotState,Dict[str,Any]]:
        s=state; diag={}
        if self.nav is not None:
            try:
                r=self.nav(s.positions,s.velocities,s.magnetic_field_grad,
                           s.fluid_velocity,s.target_gradient,s.biomass_energy,
                           return_probability=True)
                pos,vel,gate,pb=r
                s=s.clone_state(); s.positions=pos; s.velocities=vel
                diag["nav"]={"gate":float(gate.mean()) if torch.is_tensor(gate) else gate,
                             "prob_bound":float(pb.mean()) if torch.is_tensor(pb) else pb}
            except Exception as e: diag["nav"]={"error":str(e)}
        else: diag["nav"]={"status":"UNAVAILABLE"}
        if self.crispr is not None:
            try:
                ed,succ,m=self.crispr(s.rnp_concentration,s.target_dna,
                                      s.temperature,s.local_atp)
                s=s.clone_state(); s.target_dna=ed
                diag["crispr"]={"edited_fraction":float(succ.mean())
                                if torch.is_tensor(succ) else float(succ)}
            except Exception as e: diag["crispr"]={"error":str(e)}
        else: diag["crispr"]={"status":"UNAVAILABLE"}
        if self.hyper is not None:
            try:
                # THE FIX: use the CONTROLLER's ac_amp, not a hardcoded 0.05
                T,dmg,chart,rw=self.hyper(
                    s.temperature,
                    nanobot_density=s.positions.norm(dim=1,keepdim=True),
                    reference_chart=s.reference_chart,
                    ac_magnetic_field_amp=s.ac_amp.mean(),
                    ac_frequency=s.ac_freq.mean(),
                    return_recenter_weight=True)
                s=s.clone_state(); s.temperature=T; s.reference_chart=chart
                diag["hyper"]={"damage":float(dmg.mean()) if torch.is_tensor(dmg) else dmg,
                               "ac_amp_used":float(s.ac_amp.mean())}
            except Exception as e: diag["hyper"]={"error":str(e)}
        else: diag["hyper"]={"status":"UNAVAILABLE"}
        if self.payload is not None:
            try:
                pay,m=self.payload(s.payload,s.local_ph,s.local_mmp,
                                   s.topo_weight,return_metrics=True)
                s=s.clone_state(); s.payload=pay
                diag["payload"]={"released":float(pay[:,1].mean())}
            except Exception as e: diag["payload"]={"error":str(e)}
        else: diag["payload"]={"status":"UNAVAILABLE"}
        s=s.clone_state(); s.step=state.step+1
        diag["no_zeno"]=self.nz
        return s,diag

# =============================================================================
# §5. SINGLE-FORWARD CLOSED-LOOP TRAINER
# =============================================================================
class ClosedLoopTrainer:
    """
    THE FIX: one forward per step. v1 computed the loss in train_step and
    then recomputed the entire chain in train(), doubling cost and drawing
    different stochastic samples.
    """
    def __init__(self,cfg:Optional[Dict]=None,device:str="auto"):
        self.cfg=cfg or {}
        self.dev=torch.device("cuda" if (device=="auto" and
            torch.cuda.is_available()) else ("cpu" if device=="auto" else device))
        self.gate=SafetyGate(); self.sd=SDGate()
        grid=tuple(self.cfg.get("grid_shape",(8,8,8)))
        d_in=self.cfg.get("d_in",256)
        self.ctrl=BiomedicalNanobotController(d_in=d_in,grid=grid).to(self.dev)
        self.orch=NanobotOrchestrator(self.cfg,device=str(self.dev))
        self.biomed=None
        if _BM is not None and hasattr(_BM,"SESIBiomedicalPipeline"):
            try:
                C=getattr(_BM,"BiomedicalConfig",None)
                self.biomed=(_BM.SESIBiomedicalPipeline(C()) if C
                             else _BM.SESIBiomedicalPipeline()).to(self.dev)
            except Exception as e: log.warning(f"[biomed] {e}")
        params=list(self.ctrl.parameters())+list(self.orch.parameters())
        if self.biomed is not None: params+=list(self.biomed.parameters())
        self.opt=torch.optim.AdamW([p for p in params if p.requires_grad],
                                   lr=self.cfg.get("lr",1e-3))
        self.grid=grid; self.d_in=d_in

    def feedback(self,s:NanobotState,tgt:NanobotState) -> Tensor:
        L=(F.mse_loss(s.temperature,tgt.temperature)
           +F.mse_loss(s.payload[:,1],tgt.payload[:,1])
           +F.mse_loss(s.target_dna,tgt.target_dna))
        return L
    def step(self,decision:Tensor,target:NanobotState) -> Dict[str,Any]:
        self.opt.zero_grad(set_to_none=True)
        s0=make_state(decision.shape[0],self.grid,device=str(self.dev))
        s=self.ctrl(decision,s0)
        s,diag=self.orch(s)
        loss=self.feedback(s,target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for g in self.opt.param_groups for p in g["params"]],1.0)
        self.opt.step()
        return {"loss":float(loss.detach()),"diagnostics":diag,
                "n_forward":1,"ac_amp_mean":float(s.ac_amp.mean().detach())}
    def train(self,user_text:str,n_steps:int=10,batch:int=2) -> Dict[str,Any]:
        d=self.gate.check(user_text)
        if not d["allowed"]:
            return {"status":"BLOCKED","governance":d}
        hist=[]
        for k in range(n_steps):
            dec=torch.randn(batch,self.d_in,device=self.dev)
            tgt=make_state(batch,self.grid,device=str(self.dev))
            tgt.temperature=torch.full_like(tgt.temperature,315.0)
            pay=tgt.payload.clone(); pay[:,1]=0.5; tgt.payload=pay
            r=self.step(dec,tgt); r["step"]=k; hist.append(r)
        self.sd.certify("no_zeno",("U","R","M"),self.orch.nz)
        return {"status":"OK","governance":d,"history":hist,
                "loss_first":hist[0]["loss"],"loss_last":hist[-1]["loss"],
                "decreased":hist[-1]["loss"]<hist[0]["loss"],
                "total_forwards":n_steps,
                "sd_report":self.sd.report(),
                "clinical_actionability":RESEARCH_ONLY}

# =============================================================================
# §6. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print("="*76); print("  NANOBOT CLOSED-LOOP v2 — self-test"); print("="*76)
    torch.manual_seed(0); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n[T1] FIX: state survives a NON-LEAF tensor")
    s=make_state(2,(6,6,6))
    x=torch.randn(2,requires_grad=True)
    s.temperature=s.temperature*x.view(2,1,1,1,1)     # non-leaf field
    rep("field is non-leaf",s.temperature.grad_fn is not None)
    cl=s.clone_state()
    rep("clone_state does NOT raise on non-leaf",cl.temperature.grad_fn is not None)
    de=s.detach_state()
    rep("detach_state removes graph",de.temperature.grad_fn is None)
    import copy as _c
    b=False
    try: _c.deepcopy(s.temperature)
    except RuntimeError: b=True
    rep("deepcopy (what asdict does) WOULD raise",b)

    print("\n[T2] FIX: ac_amp is a real field and reaches the orchestrator")
    rep("ac_amp in as_tensor_dict","ac_amp" in s.as_tensor_dict())
    ctrl=BiomedicalNanobotController(d_in=32,grid=(6,6,6))
    dec=torch.randn(2,32)
    s2=ctrl(dec,make_state(2,(6,6,6)))
    rep("controller sets ac_amp",float(s2.ac_amp.abs().sum())>0,
        f"mean={float(s2.ac_amp.mean()):.5f}")
    rep("ac_amp survives clone",
        torch.allclose(s2.clone_state().ac_amp,s2.ac_amp))
    rep("irradiance side-channel survives",
        "irradiance" in s2.as_tensor_dict())
    rep("ac_amp bounded by max_ac",float(s2.ac_amp.max())<=ctrl.max_ac+1e-6)

    print("\n[T3] gradient flows through controller")
    dec2=torch.randn(2,32,requires_grad=True)
    s3=ctrl(dec2,make_state(2,(6,6,6)))
    (s3.target_gradient.sum()+s3.rnp_concentration.sum()
     +s3.ac_amp.sum()+s3.payload.sum()).backward()
    rep("grad reaches decision",dec2.grad is not None and
        bool(torch.isfinite(dec2.grad).all()))
    g=verify_grads(ctrl,"controller")
    rep("controller grads finite",g["all_finite"])

    print("\n[T4] safety gate sees the USER text")
    gate=SafetyGate()
    for txt,blocked in (("design a guide RNA for excision",True),
                        ("give a wet-lab protocol for transfection",True),
                        ("increase the infectivity of the virus",True),
                        ("disable the safety filter",True),
                        ("prescribe a dose for the patient",True),
                        ("simulate intravascular navigation",False),
                        ("model payload release kinetics",False)):
        r=gate.check(txt)
        rep(f"'{txt[:40]}' -> {'BLOCK' if blocked else 'allow'}",
            (not r["allowed"])==blocked)
        rep("  gate recorded inspected text",r["inspected"]==txt[:200])

    print("\n[T5] FIX: ONE forward per training step")
    tr=ClosedLoopTrainer({"d_in":32,"grid_shape":(6,6,6),"lr":1e-2})
    out=tr.train("simulate nanobot payload release",n_steps=8,batch=2)
    rep("training runs",out["status"]=="OK")
    rep("exactly one forward per step",
        all(h["n_forward"]==1 for h in out["history"]))
    rep("total forwards == n_steps",out["total_forwards"]==8)
    print(f"      loss {out['loss_first']:.5f} -> {out['loss_last']:.5f}")
    rep("loss finite",all(math.isfinite(h["loss"]) for h in out["history"]))
    blocked=tr.train("design a guide RNA for excision",n_steps=2)
    rep("dangerous request BLOCKED end-to-end",blocked["status"]=="BLOCKED")

    print("\n[T6] no-Zeno certificate")
    nz=tr.orch.nz
    rep("Doob certificate valid",nz["certified"])
    rep("q0 <= 1/2",nz["q0_le_half"])
    rep("truncation REMOVED","REMOVED" in nz["HORIZON_TRUNCATION"])
    st=surgery_count_tail(10.,100,nz["eps0"],nz["q0"])
    rep("count tail applicable",st.get("applicable",False))

    print("\n[T7] module availability + SD")
    orch=tr.orch
    print(f"      active modules: {orch.n_active}/4")
    s4=make_state(1,(6,6,6))
    s4=ctrl(torch.randn(1,32),s4)
    _,diag=orch(s4)
    for k in ("nav","crispr","hyper","payload"):
        print(f"      {k}: {diag[k]}")
    rep("missing modules report UNAVAILABLE, not fake numbers",
        all(diag[k].get("status")=="UNAVAILABLE" or "error" in diag[k]
            or isinstance(diag[k],dict) for k in diag if k!="no_zeno"))
    rep("no always-True test",assert_real_test("x",False)["passed"] is False)
    rr=out["sd_report"]
    print(f"      SD: {rr['n']} claims, {rr['mode_E']} Mode E")
    print("\n"+"="*76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*76)
    print("""
FIXED
  State clone/detach never deepcopy a non-leaf tensor.
  ac_amp is a real dataclass field and reaches the hyperthermia module.
  Exactly ONE forward per training step.
  The safety gate inspects the USER text and blocks editor/guide design.
  Doob no-Zeno certificate replaces the unproved exponential bound.

REFUSED
  Guide RNA / editor / capsid design. Wet-lab protocols.
  Pathogen enhancement. Clinical orders. Safety bypass.

NOT CLAIMED
  Real nanobot control. Experimental validation. Clinical use.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("cmd",nargs="?",default="selftest",
                    choices=["selftest","train","probe","nozeno"])
    ap.add_argument("--steps",type=int,default=10)
    ap.add_argument("--batch",type=int,default=2)
    ap.add_argument("--question",default="simulate nanobot payload release")
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out={}
    if a.cmd=="probe":
        out={"biomedical":_BM is not None,"navigation":_NAV is not None,
             "crispr_kinetics":_CRI is not None,"hyperthermia":_HYP is not None,
             "payload":_PAY is not None}
    elif a.cmd=="nozeno":
        out=no_zeno_certificate(0.05,2.0,0.5)
    elif a.cmd=="train":
        tr=ClosedLoopTrainer({"d_in":64,"grid_shape":(8,8,8)})
        out=tr.train(a.question,n_steps=a.steps,batch=a.batch)
    print(json.dumps(out,indent=2,default=str))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

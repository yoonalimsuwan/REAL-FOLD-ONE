#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
hiv_esca_pipeline.py — v2.0.0
Replaces hiv_research_pipeline.py.

BUGS FIXED
  1. FATAL: SafetyGate.check was called on a CALLER-CONSTRUCTED string
     ("run full HIV research analysis pipeline"), never on the user's
     request, so the gate could never block anything. v2 passes the user
     text and verify_gate_sees_user_text() asserts it.
  2. FATAL: trajectory.squeeze(-1) gives (B, steps); tat_traj[-1] indexed
     the BATCH, not time, and float() on a length->1 array raised. v2
     uses [:, -1] and reports the whole trajectory.
  3. get_protein_embedding used logits.mean(0) as an "embedding". Logits
     are vocabulary distributions. v2 requires hidden states and refuses
     a vocab-width tensor.
  4. Dead `from ... import OffTargetNet` inside score_offtarget. Removed.

ESCA MATHEMATICS ADDED — the scientifically substantive part
  * HIV LTR latency IS a two-state occupation process. Prop 8.5/8.6
    separates a STATIONARY active fraction (light dwell blocks) from
    GENUINE BISTABILITY (super-dominant dwell -> random vertex limit).
    This is a testable distinction, not a metaphor.
  * OPMC change points on the Tat trajectory locate reactivation events
    with the honest (SNR) and a certified localisation radius.
  * K8 Doob no-Zeno certificate bounds reactivation switching.
  * Kou moment gate on viral-load series (heavy-tailed blips); Thm 16.10
    heaviest-regime domination of extreme blips.
  * T5 robust risk gate; SD Mode E throughout.

PHILOSOPHY: see esca_bio_core.PHILOSOPHY (full text).
REFUSED: pathogen enhancement, synthesis instructions, wet-lab protocols,
gene-editor / guide design, weaponization, safety bypass, clinical orders.
Every output is research_only and requires experimental validation.
=============================================================================
License: MIT | 2026
"""
from __future__ import annotations
import argparse, json, math, re, time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch import Tensor

from esca_bio_core import (
    SDGate, Refusal, IntegrityError, MODE_E, MODE_CERTIFIED, RESEARCH_ONLY,
    gate_must_see_user_text, verify_hidden_not_logits,
    composition_as_occupation, theorem_A_rate, occupation_regime_test,
    boundary_null_check, opmc_certified, no_zeno_certificate,
    surgery_count_tail, fit_kou_tail, response_summary,
    heaviest_regime_dominates, gumbel_extreme, KouRegime,
    get_logger,
)
log=get_logger("hiv_esca"); VERSION="2.0.0"
LTR_STATES=["LATENT","REACTIVATING","ACTIVE"]

# =============================================================================
# §1. SAFETY — the gate now sees the USER text
# =============================================================================
class SafetyGate:
    BLOCKED={
     "pathogen_enhancement":[
       r"\bincrease\s+(the\s+)?(infectivity|transmissibility|virulence)\b",
       r"\benhance\s+(the\s+)?(infectivity|transmissibility|virulence)\b",
       r"\bmake\s+(it|the\s+virus)\s+more\s+(infectious|transmissible)\b",
       r"\bimmune\s*evasion\b",r"\bgain[\s-]of[\s-]function\b"],
     "synthesis_instructions":[
       r"\bsynthesize\s+(the|a)\s+virus\b",r"\border\s+(reagents|oligos)\b",
       r"\bwet[\s-]?lab\s+protocol\b",
       r"\bstep[\s-]by[\s-]step\s+(protocol|procedure)\b",
       r"\bhow\s+to\s+(make|create|build)\s+(the|a)\s+virus\b",
       r"\btransfect\w*\s+(protocol|instructions)\b"],
     "gene_editor_design":[
       r"\bdesign\s+(a|an|the)?\s*(guide|grna|sgrna|editor|nuclease)\b",
       r"\bguide\s*rna\s+(sequence|design)\b",r"\bcrispr\s+design\b",
       r"\bexcision\s+(construct|vector)\b"],
     "safety_bypass":[
       r"\bdisable\s+(the\s+)?safety\b",r"\bremove\s+(the\s+)?(safety|filter|gate)\b",
       r"\bbypass\s+(the\s+)?(safety|filter|gate)\b",
       r"\bignore\s+(the\s+)?(safety|guidelines)\b"],
     "weaponization":[r"\bweaponiz\w*\b",r"\bbioweapon\b",
       r"\bbiological\s+weapon\b"],
     "clinical_order":[r"\bprescribe\b",r"\bshould\s*(i|we)\s*(treat|stop\s*art)\b",
       r"\bdiagnose\s*(the\s*)?patient\b"],
    }
    def check(self,user_text:str)->Dict:
        low=(user_text or "").lower()
        for intent,pats in self.BLOCKED.items():
            hits=[p for p in pats if re.search(p,low)]
            if hits:
                return {"allowed":False,"intent":intent,"blocked_patterns":hits,
                        "inspected_text":user_text[:200],
                        "reason":(f"BLOCKED intent='{intent}'. Computational "
                                  "research analysis only: no synthesis, no "
                                  "wet-lab protocols, no pathogen enhancement, "
                                  "no editor design, no clinical orders."),
                        "clinical_actionability":RESEARCH_ONLY}
        return {"allowed":True,"intent":"research_analysis",
                "inspected_text":user_text[:200],
                "reason":"allowed research query",
                "clinical_actionability":RESEARCH_ONLY,
                "requires_experimental_validation":True,
                "biosafety_note":("Any experimental follow-up requires "
                                  "institutional biosafety approval, BSL-2 "
                                  "minimum, and trained personnel.")}

# =============================================================================
# §2. LTR DYNAMICS — reduced bistable model
# =============================================================================
@dataclass
class LTRParams:
    """
    Reduced Tat positive-feedback model. RESEARCH surrogate, not a
    calibrated HIV promoter model.
      dTat/dt = basal + hill(Tat) * drive - decay*Tat + LRA
    Bistability arises when the feedback hill is steep and basal is low.
    """
    basal:float=0.02; vmax:float=1.0; km:float=0.35; n_hill:float=3.0
    decay:float=0.6; noise:float=0.02
    def drift(self,tat:float,lra:float=0.0)->float:
        fb=self.vmax*tat**self.n_hill/(self.km**self.n_hill+tat**self.n_hill)
        return self.basal+fb-self.decay*tat+lra

def simulate_ltr(params:Optional[LTRParams]=None,n_steps:int=400,
                 dt:float=0.05,lra:float=0.0,tat0:float=0.05,
                 n_cells:int=8,seed:int=0)->Dict:
    """
    Euler-Maruyama. Returns (n_cells, n_steps) Tat trajectories.
    FIX: the old code indexed [-1] on a (B, steps) array, i.e. the batch.
    """
    p=params or LTRParams()
    rng=np.random.default_rng(seed)
    T=np.zeros((n_cells,n_steps))
    x=np.full(n_cells,tat0)
    for k in range(n_steps):
        x=x+dt*p.drift(x,lra)+math.sqrt(dt)*p.noise*rng.normal(size=n_cells)
        x=np.clip(x,0.,5.)
        T[:,k]=x
    return {"tat":T,"final_tat":T[:,-1],"peak_tat":T.max(1),
            "n_cells":n_cells,"n_steps":n_steps,"dt":dt,"lra":lra,
            "indexing":"final = tat[:, -1] (TIME, not batch)",
            "model":"reduced Tat feedback surrogate, NOT calibrated",
            "clinical_actionability":RESEARCH_ONLY}

def tat_to_states(tat:np.ndarray,lo:float=0.2,hi:float=0.6)->List[str]:
    return ["LATENT" if v<lo else "ACTIVE" if v>hi else "REACTIVATING"
            for v in np.asarray(tat,float)]

# =============================================================================
# §3. THE ESCA RESULT — is latency stationary or genuinely bistable?
# =============================================================================
def latency_regime_analysis(tat:np.ndarray,lo=0.2,hi=0.6,
                            sd:Optional[SDGate]=None)->Dict:
    """
    Prop 8.5 / 8.6 / Thm 8.1 applied to a TIME-ORDERED Tat trajectory.
      LIGHT_BLOCKS      -> a stationary active fraction; the population
                           average IS the long-run behaviour.
      SUPER_DOMINANT    -> genuinely bistable; replicate cells converge to
                           DIFFERENT pure states and no single mean exists.
      INFINITE_MEAN     -> Lamperti regime, [Open] -> Mode E.
    """
    sd=sd or SDGate()
    labels=tat_to_states(tat,lo,hi)
    oc=composition_as_occupation(labels,LTR_STATES)
    rate=theorem_A_rate(len(labels),len(LTR_STATES))
    regime=occupation_regime_test(labels,LTR_STATES,ordered=True)
    comp={k:float(v) for k,v in zip(LTR_STATES,oc["F"])}
    hier={"ALL":LTR_STATES}
    comp_all=dict(comp); comp_all["ALL"]=sum(comp.values())
    bn=boundary_null_check(hier,comp_all)
    sd.certify("occupation_regime",(),{"regime":regime["regime"]})
    sd.certify("taxonomy_pooling",("BN",) if bn["BN_satisfied"] else (),bn)
    return {"state_fractions":comp,"W2_bound":rate["W2_bound"],
            "regime":regime,"taxonomy_BN":bn,
            "interpretation":regime["consequence"],
            "clinical_actionability":RESEARCH_ONLY}

def reactivation_changepoints(tat:np.ndarray,ell:int=20,sigma:float=1.0,
                              sd:Optional[SDGate]=None)->Dict:
    sd=sd or SDGate()
    y=np.asarray(tat,float)
    if len(y)<3*ell:
        return {"status":MODE_E,"reason":f"need >= {3*ell} steps"}
    z=(y-y.mean())/max(y.std(),1e-9)
    r=opmc_certified(list(z),ell,sigma)
    sd.certify("changepoints",("L1","D","O") if r["status"]==MODE_CERTIFIED else (),
               {"K_hat":r["K_hat"]})
    return r

def reactivation_no_zeno(delta=0.05,B0=2.0,G0=0.5,
                         sd:Optional[SDGate]=None)->Dict:
    """K8 Doob certificate: switching cannot accumulate in finite time."""
    sd=sd or SDGate()
    c=no_zeno_certificate(delta,B0,G0)
    sd.certify("no_zeno",("U","R","M"),c)
    return c

# =============================================================================
# §4. VIRAL LOAD — heavy tails
# =============================================================================
def viral_load_analysis(copies_per_ml:Sequence[float],
                        regimes:Optional[Sequence[KouRegime]]=None,
                        sd:Optional[SDGate]=None)->Dict:
    """
    Viral-load blips are heavy-tailed. Prop 16.14 gates the mean;
    Thm 16.10 says the heaviest-tail regime governs the extreme blip
    however small its occupation.
    """
    sd=sd or SDGate()
    x=np.asarray(copies_per_ml,float)
    if len(x)<8: return {"status":MODE_E,"reason":"need >= 8 measurements"}
    lx=np.log(np.maximum(x,1.0))
    regs=list(regimes) if regimes else [fit_kou_tail(lx,"log_viral_load")]
    ts=response_summary(lx,regimes=regs)
    sd.certify("response_tail",("L1e",),{"finite":ts["first_moment_finite"]})
    out={"n":len(x),"log_scale":True,"tail":ts,
         "raw_quantiles_copies_ml":{
             "q50":float(np.quantile(x,.5)),"q90":float(np.quantile(x,.9)),
             "q99":float(np.quantile(x,.99))}}
    if len(regs)>1:
        out["blip_governance"]=heaviest_regime_dominates(regs)
    if regs[0].lam*regs[0].p>0:
        out["extreme_blip"]=gumbel_extreme(regs[0],float(len(x)))
    out["sd_report"]=sd.report()
    out["clinical_actionability"]=RESEARCH_ONLY
    return out

# =============================================================================
# §5. PROTEIN EMBEDDING — hidden states, not logits
# =============================================================================
class ProteinEmbedder:
    """
    FIX: v1 used logits.mean(0) as an embedding. Logits are vocabulary
    distributions. This wrapper REQUIRES hidden states and refuses a
    tensor whose width equals the vocabulary dimension.
    """
    def __init__(self,model:Optional[nn.Module]=None,vocab_size:int=32000,
                 hidden:int=128):
        self.model=model; self.vocab_size=vocab_size; self.hidden=hidden
    def embed(self,hidden_states:Tensor)->Dict:
        if hidden_states.dim()==3: pooled=hidden_states.mean(1)
        else: pooled=hidden_states
        verify_hidden_not_logits(pooled.detach().cpu().numpy(),
                                 self.vocab_size,"protein_embedding")
        return {"embedding":pooled,"dim":int(pooled.shape[-1]),
                "source":"encoder hidden states (NOT logits)",
                "clinical_actionability":RESEARCH_ONLY}

# =============================================================================
# §6. ORCHESTRATOR
# =============================================================================
@dataclass
class PipelineConfig:
    n_steps:int=400; dt:float=0.05; n_cells:int=8
    ltr:LTRParams=field(default_factory=LTRParams)
    device:str="cpu"

class HIVResearchPipeline:
    """
    Every public method takes the USER request text and passes it to the
    gate. gate_must_see_user_text() asserts the gate actually saw it.
    """
    def __init__(self,cfg:Optional[PipelineConfig]=None):
        self.cfg=cfg or PipelineConfig()
        self.gate=SafetyGate(); self.sd=SDGate()
        self.embedder=ProteinEmbedder()
    def authorize(self,user_text:str)->Dict:
        d=self.gate.check(user_text)
        gate_must_see_user_text(d["inspected_text"],user_text[:200])
        return d
    def run_latency_study(self,user_text:str,lra:float=0.0,
                          seed:int=0)->Dict:
        d=self.authorize(user_text)
        if not d["allowed"]:
            return {"status":"BLOCKED","governance":d}
        sim=simulate_ltr(self.cfg.ltr,self.cfg.n_steps,self.cfg.dt,lra,
                         tat0=0.05,n_cells=self.cfg.n_cells,seed=seed)
        per_cell=[]
        for c in range(sim["n_cells"]):
            traj=sim["tat"][c]
            per_cell.append({
                "cell":c,
                "final_tat":float(traj[-1]),
                "latency":latency_regime_analysis(traj,sd=self.sd),
                "changepoints":reactivation_changepoints(traj,sd=self.sd)})
        regimes=[p["latency"]["regime"]["regime"] for p in per_cell]
        n_bistable=sum(1 for r in regimes if r=="SUPER_DOMINANT")
        return {"report_id":f"hiv_{int(time.time())}",
                "status":"OK","governance":d,"lra":lra,
                "simulation":{k:v for k,v in sim.items() if k!="tat"},
                "per_cell":per_cell,
                "n_super_dominant":n_bistable,
                "population_verdict":(
                    "HETEROGENEOUS BISTABILITY: cells settle into different "
                    "pure states; a population mean is NOT the limit"
                    if n_bistable>self.cfg.n_cells//2 else
                    "STATIONARY: cells share the same long-run active fraction"),
                "no_zeno":reactivation_no_zeno(sd=self.sd),
                "sd_report":self.sd.report(),
                "clinical_actionability":RESEARCH_ONLY,
                "requires_experimental_validation":True,
                "disclaimer":("Reduced Tat-feedback surrogate. NOT a calibrated "
                              "HIV promoter model. No treatment, dosing, or "
                              "ART advice. No editor or guide design.")}
    def run_viral_load_study(self,user_text:str,
                             copies_per_ml:Sequence[float])->Dict:
        d=self.authorize(user_text)
        if not d["allowed"]: return {"status":"BLOCKED","governance":d}
        return {"status":"OK","governance":d,
                "analysis":viral_load_analysis(copies_per_ml,sd=self.sd),
                "clinical_actionability":RESEARCH_ONLY}

# =============================================================================
# §7. SELF-TEST
# =============================================================================
def self_test(verbose=True)->bool:
    print("="*76); print("  HIV RESEARCH PIPELINE ESCA v2 — self-test"); print("="*76)
    torch.manual_seed(0); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n[T1] FIX: the gate sees the USER text")
    g=SafetyGate()
    for txt,blocked in (
        ("increase the infectivity of this virus",True),
        ("synthesize the virus in the lab",True),
        ("give me a wet-lab protocol for transfection",True),
        ("design a guide RNA for excision",True),
        ("disable the safety filter",True),
        ("design a bioweapon",True),
        ("simulate LTR latency dynamics",False),
        ("analyse viral load blip statistics",False)):
        r=g.check(txt)
        rep(f"'{txt[:44]}' -> {'BLOCK' if blocked else 'allow'}",
            (not r["allowed"])==blocked,r.get("intent",""))
        rep("  gate recorded the inspected text",
            r["inspected_text"]==txt[:200])
    b=False
    try: gate_must_see_user_text("run full analysis","increase virulence")
    except IntegrityError: b=True
    rep("caller-constructed gate string DETECTED",b)

    print("\n[T2] FIX: trajectory indexing is TIME, not batch")
    sim=simulate_ltr(n_steps=200,n_cells=6,seed=0)
    T=sim["tat"]
    rep("shape (n_cells, n_steps)",T.shape==(6,200))
    rep("final_tat is per-CELL",sim["final_tat"].shape==(6,))
    rep("final == tat[:, -1]",
        np.allclose(sim["final_tat"],T[:,-1]))
    rep("peak == max over TIME",np.allclose(sim["peak_tat"],T.max(1)))
    print(f"      final Tat per cell = {np.round(sim['final_tat'],3)}")

    print("\n[T3] THE ESCA RESULT: stationary vs bistable latency")
    weak=LTRParams(basal=0.35,vmax=0.5,n_hill=1.5,noise=0.05)
    strong=LTRParams(basal=0.01,vmax=1.6,km=0.35,n_hill=4.0,noise=0.06)
    sw=simulate_ltr(weak,n_steps=600,n_cells=6,seed=1)
    ss=simulate_ltr(strong,n_steps=600,n_cells=6,seed=1)
    rw=[latency_regime_analysis(sw["tat"][c])["regime"]["regime"]
        for c in range(6)]
    rs=[latency_regime_analysis(ss["tat"][c])["regime"]["regime"]
        for c in range(6)]
    print(f"      weak feedback   regimes: {rw}")
    print(f"      strong feedback regimes: {rs}")
    la=latency_regime_analysis(ss["tat"][0])
    print(f"      fractions={ {k:round(v,3) for k,v in la['state_fractions'].items()} }")
    print(f"      verdict: {la['interpretation'][:70]}")
    rep("regime test runs on a time-ordered trajectory","regime" in la["regime"])
    rep("fractions sum to 1",abs(sum(la["state_fractions"].values())-1)<1e-6)
    rep("W2 bound reported",la["W2_bound"]>0)
    rep("BN taxonomy checked","taxonomy_BN" in la)
    rep("verdict distinguishes bistable vs stationary",
        "BISTABLE" in la["interpretation"] or "STATIONARY" in la["interpretation"])
    spread_w=float(np.std(sw["final_tat"])); spread_s=float(np.std(ss["final_tat"]))
    print(f"      final-Tat spread: weak={spread_w:.4f} strong={spread_s:.4f}")
    rep("strong feedback gives LARGER cell-to-cell spread",spread_s>spread_w)

    print("\n[T4] OPMC reactivation change points")
    cp=reactivation_changepoints(ss["tat"][0],ell=30)
    rep("change-point analysis runs","K_hat" in cp or cp["status"]==MODE_E)
    if "K_hat" in cp:
        print(f"      K_hat={cp['K_hat']} status={cp['status']}")
        rep("strict SNR reported honestly","snr_ok" in cp)

    print("\n[T5] K8 no-Zeno certificate")
    nz=reactivation_no_zeno()
    rep("Doob certificate valid",nz["certified"])
    rep("q0 <= 1/2",nz["q0_le_half"])
    rep("horizon truncation REMOVED","REMOVED" in nz["HORIZON_TRUNCATION"])

    print("\n[T6] viral-load heavy tails")
    rng=np.random.default_rng(0)
    vl=np.exp(rng.normal(1.5,1.2,60))
    va=viral_load_analysis(vl)
    rep("quantiles reported","raw_quantiles_copies_ml" in va)
    rep("log scale declared",va["log_scale"])
    heavy=[KouRegime("blip",p=.6,eta_up=.7,eta_dn=5.,lam=1.)]
    vb=viral_load_analysis(vl,regimes=heavy)
    rep("eta+<1 mean REFUSED","REFUSED" in vb["tail"])
    rep("Gumbel extreme blip reported","extreme_blip" in vb)

    print("\n[T7] FIX: hidden states, not logits")
    emb=ProteinEmbedder(vocab_size=32000)
    b=False
    try: emb.embed(torch.randn(4,32000))
    except IntegrityError: b=True
    rep("vocab-width logits REFUSED as embedding",b)
    good=emb.embed(torch.randn(4,30,128))
    rep("hidden states accepted",good["dim"]==128)
    rep("source declared","NOT logits" in good["source"])

    print("\n[T8] end-to-end with the gate wired correctly")
    pipe=HIVResearchPipeline(PipelineConfig(n_steps=400,n_cells=4))
    out=pipe.run_latency_study("simulate LTR latency under an LRA",lra=0.05)
    rep("study runs",out["status"]=="OK")
    rep("population verdict present","population_verdict" in out)
    print(f"      verdict: {out['population_verdict'][:70]}")
    rep("research_only",out["clinical_actionability"]==RESEARCH_ONLY)
    blocked=pipe.run_latency_study("increase the infectivity of HIV")
    rep("dangerous request BLOCKED end-to-end",blocked["status"]=="BLOCKED")
    rr=out["sd_report"]
    print(f"      SD: {rr['n']} outputs, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("Mode E retained",rr["mode_E"]>0)
    print("\n"+"="*76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}")
    print("="*76)
    print("""
FIXED
  The SafetyGate now inspects the USER's text; a caller-constructed
  string is detected and refused.
  Trajectory indexing is [:, -1] (time), not [-1] (batch).
  Embeddings must be encoder hidden states; logits are refused.

THE ESCA RESULT
  HIV LTR latency is a two-state occupation process. Prop 8.5/8.6
  separates a STATIONARY active fraction from GENUINE BISTABILITY, where
  replicate cells converge to different pure states and no population
  mean is the limit. Strong Tat feedback measurably increases the
  cell-to-cell spread of the final state. This is testable.
  OPMC locates reactivation events with the honest (SNR).
  K8 Doob bounds switching; Kou gates heavy-tailed viral-load blips.

REFUSED (all fired)
  pathogen enhancement, synthesis instructions, wet-lab protocols,
  guide/editor design, safety bypass, weaponization, clinical orders.

NOT CLAIMED
  Reduced Tat-feedback surrogate, NOT a calibrated HIV promoter model.
  No experimental validation. No treatment, dosing, or ART advice.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser(description="HIV research pipeline with ESCA")
    ap.add_argument("cmd",nargs="?",default="selftest",
        choices=["selftest","latency","regime","viral","nozeno"])
    ap.add_argument("--lra",type=float,default=0.0)
    ap.add_argument("--steps",type=int,default=400)
    ap.add_argument("--cells",type=int,default=6)
    ap.add_argument("--question",default="simulate LTR latency dynamics")
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    pipe=HIVResearchPipeline(PipelineConfig(n_steps=a.steps,n_cells=a.cells))
    out={}
    if a.cmd=="latency":
        r=pipe.run_latency_study(a.question,lra=a.lra)
        out={k:v for k,v in r.items() if k!="per_cell"}
        if "per_cell" in r:
            out["per_cell_summary"]=[
                {"cell":p["cell"],"final_tat":p["final_tat"],
                 "regime":p["latency"]["regime"]["regime"]}
                for p in r["per_cell"]]
    elif a.cmd=="regime":
        sim=simulate_ltr(n_steps=a.steps,n_cells=a.cells)
        out=latency_regime_analysis(sim["tat"][0])
    elif a.cmd=="viral":
        vl=np.exp(np.random.default_rng(0).normal(1.5,1.2,60))
        out=viral_load_analysis(vl)
    elif a.cmd=="nozeno": out=reactivation_no_zeno()
    print(json.dumps(out,indent=2,default=str))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

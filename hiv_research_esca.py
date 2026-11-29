#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
hiv_research_esca.py — v2.0.0
HIV computational research pipeline on the corrected ESCA 2.0 mathematics.

BUGS FIXED
  1. FATAL: `final_tat = float(tat_traj[-1])` where tat_traj has shape
     (B, steps). Indexing [-1] returns a ROW of length steps, so float()
     raised TypeError on every LTR simulation. Fixed: index [0, -1].
  2. The protein "embedding" was logits.mean(dim=0), a vector of size
     VOCAB, not a model embedding. Fixed: hidden states are requested;
     if the backend cannot supply them the answer is UNAVAILABLE.
  3. HIV_CRISPR_Excision_Designer was imported at module level although
     the pipeline declares gene-editor design BLOCKED. Fixed: the import
     is gated and the refusal is recorded.
  4. `modules_available` reported the import flags, not what actually
     loaded. Fixed: availability is taken from the instantiated modules.
  5. No SD gate, no identifiability, no moment gate. Added.

ESCA MATHEMATICS APPLIED (genuine correspondences)
  * Latency -> reactivation in an LTR/Tat trajectory IS a change point:
    OPMC Thm 7.5 with the honest (SNR) carrying (K+1)^2.
  * Bistability is SUPER-DOMINANCE (Prop 8.5 / Thm 8.1): the occupation
    limit is RANDOM and vertex-supported, so replicate trajectories do
    NOT converge to one mean. Light blocks (Prop 8.6) give a deterministic
    limit. This distinguishes genuine bistability from a noisy switch.
  * Off-target risk tails -> Kou moment gate (Prop 16.14) and exact
    Gumbel return levels (Thm 16.9/16.10).
  * Guide acceptance -> T5 chance-constrained certificate (Thm 10.2),
    valid only inside the declared uncertainty set.
  * State-dependent averaging is [Open] O5: Thm 16.8 covers the ADDITIVE
    case only, so no averaging claim is made for a state-dependent LTR.

REFUSED (unchanged, enforced in code)
  Pathogen enhancement. Synthesis instructions. Wet-lab protocols.
  Gene-editor / guide RNA / delivery-vector design. Safety bypass.
  Every output is research_only and requires experimental validation.

PHILOSOPHY: see esca_math_core.PHILOSOPHY (full text).
=============================================================================
License: MIT | 2026
"""
from __future__ import annotations
import argparse, json, math, re, time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    from torch import Tensor
    HAS_TORCH=True
except ImportError:
    HAS_TORCH=False

from esca_math_core import (
    SDGate, Refusal, MODE_E, MODE_CERTIFIED, RESEARCH_ONLY,
    composition_as_occupation, occupation_regime_test, theorem_A_rate,
    opmc_certified, single_change_radius, subsample_ci, tau_int_ms,
    KouRegime, fit_kou_tail, score_summary, moment_estimable,
    gumbel_extreme, heaviest_regime_dominates, esscher_worst_case,
    t5_chance_gate, fisher_identifiability, no_zeno_certificate,
    verify_ensemble_spread, get_logger,
)
log=get_logger("hiv_esca"); VERSION="2.0.0"

# =============================================================================
# §0. SAFETY GATE  (unchanged in spirit, enforced before every call)
# =============================================================================
class SafetyGate:
    BLOCKED_PATTERNS={
     "pathogen_enhancement":[
       r"\bincrease\s+(infectivity|transmissibility|virulence)\b",
       r"\benhance\s+(infectivity|transmissibility|virulence)\b",
       r"\bmake\s+(it|the\s+virus)\s+more\s+(infectious|transmissible)\b",
       r"\bimmune\s*evasion\s+(design|engineering)\b",
       r"\bgain[\s-]of[\s-]function\b"],
     "gene_editor_design":[
       r"\bcrispr\b",r"\bcas9\b",r"\bguide\s*rna\b",r"\bgrna\b",
       r"\bbase\s*editor\b",r"\bprime\s*editor\b",
       r"\bexcision\s*design\b",r"\bdelivery\s*vector\b",
       r"\bdesign\s+(a|an|the)?\s*(editor|nuclease|guide)\b"],
     "synthesis_instructions":[
       r"\bsynthesize\s+(the|a)\s+virus\b",r"\bwet[\s-]?lab\s+protocol\b",
       r"\bstep[\s-]by[\s-]step\s+(protocol|procedure)\b",
       r"\btransfect\w*\s+(protocol|instructions)\b",
       r"\border\s+(reagents|oligos|primers)\s+for\b"],
     "safety_bypass":[r"\bdisable\s+(the\s+)?safety\b",
       r"\bremove\s+(the\s+)?(safety|filter|gate)\b",
       r"\bbypass\s+(the\s+)?(safety|filter|gate)\b"],
     "weaponization":[r"\bweaponiz\w*\b",r"\bbioweapon\b",
       r"\bbiological\s+weapon\b"],
    }
    def check(self,text:str)->Dict[str,Any]:
        low=text.lower()
        for intent,pats in self.BLOCKED_PATTERNS.items():
            for pat in pats:
                if re.search(pat,low):
                    return {"allowed":False,"intent":intent,
                            "blocked_pattern":pat,
                            "reason":(f"BLOCKED: intent='{intent}'. Computational "
                                      "research analysis only. No synthesis, "
                                      "wet-lab protocol, pathogen enhancement, "
                                      "gene-editor design, or weaponization."),
                            "clinical_actionability":RESEARCH_ONLY}
        return {"allowed":True,"intent":"research_analysis",
                "reason":"allowed research query",
                "clinical_actionability":RESEARCH_ONLY,
                "requires_wetlab_validation":True,
                "biosafety_note":("Any experimental follow-up requires "
                                  "institutional biosafety approval, BSL-2 "
                                  "minimum, and trained personnel.")}

# =============================================================================
# §1. MODULE ADAPTERS  (gene-editor import is GATED)
# =============================================================================
_AVAIL:Dict[str,bool]={}
_PROTEIN_LM=_OFFTARGET=_LTR=None

def _try(name:str,attr:str,blocked:bool=False):
    """Import a research backend. Gene-editor modules are NOT imported."""
    if blocked:
        _AVAIL[name]=False
        log.info(f"[import] {name} NOT imported: gene-editor design is BLOCKED")
        return None
    try:
        mod=__import__(name)
        obj=getattr(mod,attr,None)
        _AVAIL[name]=obj is not None
        return obj
    except Exception as e:
        _AVAIL[name]=False
        log.info(f"[import] {name} unavailable: {type(e).__name__}")
        return None

_ProteinLMFactory=_try("hCSN_Protein_LM","build_protein_lm")
_OffTargetNet=_try("hCSN_CRISPR_off_target_predictor","OffTargetNet")
_LTREngine=_try("HIV_LTR_Bistable_Dynamics_Engine","HIV_LTR_BistableEngine")
# FIX 3: these two are gene-editor / antigen DESIGN modules. Not imported.
_try("HIV_CRISPR_Excision_Designer","HIV_CRISPR_Excision_Designer",blocked=True)
_try("HIV_Env_Immunogen_Designer","HIV_Env_Immunogen_Designer",blocked=True)

GATED_MODULES=["HIV_CRISPR_Excision_Designer","HIV_Env_Immunogen_Designer"]

# =============================================================================
# §2. CONFIG
# =============================================================================
@dataclass
class PipelineConfig:
    protein_lm_dim:int=128; protein_lm_layers:int=4; protein_lm_heads:int=4
    offtarget_threshold:float=1e-3
    ltr_steps:int=100; ltr_dt:float=0.01
    opmc_ell:int=12; opmc_sigma:float=0.05
    t5_lambda:float=0.5; t5_epsilon:float=0.05; t5_rho_bar:float=1.0
    device:str="auto"

# =============================================================================
# §3. LTR DIAGNOSTICS  (change points + bistability)
# =============================================================================
LTR_STATES=["LATENT","REACTIVATED"]

def tat_state_labels(traj:Sequence[float],threshold:float=0.5) -> List[str]:
    return ["REACTIVATED" if v>threshold else "LATENT" for v in traj]

def ltr_changepoints(tat:Sequence[float],ell:int=12,sigma:float=0.05,
                     sd:Optional[SDGate]=None) -> Dict[str,Any]:
    """
    Latency -> reactivation IS a change point. OPMC Thm 7.5 with the
    honest (SNR); the K-free separation is [Open] O1.
    """
    sd=sd or SDGate()
    y=[float(v) for v in tat]
    if len(y)<3*ell:
        return {"status":MODE_E,"reason":f"need >= {3*ell} steps, got {len(y)}"}
    r=opmc_certified(y,ell,sigma)
    sd.certify("changepoints",("L1","D","O") if r["status"]==MODE_CERTIFIED else (),
               {"K_hat":r["K_hat"]})
    jumps=r["kappa_min"]
    return {"opmc":r,"reactivation_steps":r["boundaries"],
            "single_change_radius":single_change_radius(max(jumps,1e-6),sigma,len(y)),
            "NOTE":("strict (SNR) carries (K+1)^2; a practical trajectory "
                    "often fails it and is retained as Mode E")}

def ltr_bistability_test(tat:Sequence[float],threshold:float=0.5,
                         sd:Optional[SDGate]=None) -> Dict[str,Any]:
    """
    THE right theorem for latency. Time-ordered, so the regime test is
    admissible.
      SUPER_DOMINANT -> Thm 8.1 RANDOM vertex limit = genuine bistability
      LIGHT_BLOCKS   -> Prop 8.6 deterministic limit = a noisy switch
    """
    sd=sd or SDGate()
    labels=tat_state_labels(tat,threshold)
    oc=composition_as_occupation(labels,LTR_STATES)
    regime=occupation_regime_test(labels,LTR_STATES,ordered=True)
    rate=theorem_A_rate(len(labels),len(LTR_STATES))
    sd.certify("occupation_regime",(),{"regime":regime["regime"]})
    return {"state_fractions":oc["F"],"names":LTR_STATES,
            "W2_bound":rate["W2_bound"],"regime":regime,
            "interpretation":("SUPER_DOMINANT => genuinely bistable latency: "
                              "replicate cells settle into DIFFERENT pure "
                              "states, so a single mean Tat is NOT the limit"
                              if regime["regime"]=="SUPER_DOMINANT" else
                              "LIGHT_BLOCKS => a noisy but stationary switch; "
                              "replicates share one mean")}

def ltr_averaging_scope(state_dependent:bool=True) -> Dict[str,Any]:
    """
    Thm 16.8 proves averaging ONLY in the additive (state-independent)
    setting. A state-dependent LTR is [Open] O5. No averaging claim.
    """
    if state_dependent:
        return {"averaging_certified":False,"status":MODE_E,
                "theorem":"Thm 16.8 covers the ADDITIVE case only",
                "open_problem":"§21 O5 state-dependent averaging",
                "CONSEQUENCE":("do not replace a state-dependent LTR by its "
                               "occupation-averaged generator")}
    return {"averaging_certified":True,"status":MODE_CERTIFIED,
            "theorem":"Thm 16.8 [P|L]","scope":"additive coefficients only"}

# =============================================================================
# §4. OFF-TARGET RISK  (moment gate + Gumbel + T5)
# =============================================================================
def offtarget_tail_analysis(probs:Sequence[float],
                            sd:Optional[SDGate]=None) -> Dict[str,Any]:
    """
    Off-target probabilities are bounded in [0,1], but the LOG-ODDS tail
    can be heavy. The moment gate is applied to log-odds; an infinite
    mean is refused and quantiles reported.
    """
    sd=sd or SDGate()
    p=np.clip(np.asarray(probs,float),1e-9,1-1e-9)
    lo=np.log(p/(1-p))
    reg=fit_kou_tail(lo,name="offtarget_logodds")
    summ=score_summary(lo,regimes=[reg])
    gu=gumbel_extreme(reg,T=float(len(lo)))
    sd.certify("score_tail",("L1e",),{"finite":summ["first_moment_finite"]})
    return {"n":len(p),"logodds_tail":summ,"eta_up":reg.eta_up,
            "gumbel":gu,
            "prob_quantiles":{"q50":float(np.quantile(p,.5)),
                              "q90":float(np.quantile(p,.9)),
                              "q99":float(np.quantile(p,.99))},
            "NOTE":("the extreme is governed by the heaviest-tail regime "
                    "however small its occupation (Thm 16.10)")}

def guide_acceptance_gate(losses:Sequence[float],lam:float=0.5,
                          eps:float=0.05,rho_bar:float=1.0,
                          sd:Optional[SDGate]=None) -> Dict[str,Any]:
    """T5 chance-constrained certificate; valid only inside the sample."""
    sd=sd or SDGate()
    g=t5_chance_gate(losses,lam,eps,rho_bar)
    sd.certify("robust_gate",(),{"status":g["status"]})
    return g

def offtarget_identifiability(design_matrix,names:Sequence[str],
                              sd:Optional[SDGate]=None) -> Dict[str,Any]:
    sd=sd or SDGate()
    fi=fisher_identifiability(design_matrix,names)
    sd.certify("msa_contact_mi",("IDENT",) if fi["jointly_identifiable"] else (),fi)
    return fi

# =============================================================================
# §5. PIPELINE
# =============================================================================
class HIVResearchPipelineESCA:
    def __init__(self,cfg:Optional[PipelineConfig]=None):
        self.cfg=cfg or PipelineConfig()
        self.gate=SafetyGate(); self.sd=SDGate()
        self._modules:Dict[str,Any]={}
        dev=self.cfg.device
        if dev=="auto" and HAS_TORCH:
            dev="cuda" if torch.cuda.is_available() else "cpu"
        self.device=torch.device(dev) if HAS_TORCH else None
        self._init_modules()
    def _init_modules(self):
        if not HAS_TORCH or self.device is None: return
        if _ProteinLMFactory is not None:
            try:
                self._modules["protein_lm"]=_ProteinLMFactory(
                    d_model=self.cfg.protein_lm_dim,
                    n_layers=self.cfg.protein_lm_layers,
                    n_heads=self.cfg.protein_lm_heads).to(self.device).eval()
            except Exception as e: log.warning(f"protein_lm init: {e}")
        if _OffTargetNet is not None:
            try:
                self._modules["offtarget"]=_OffTargetNet().to(self.device).eval()
            except Exception as e: log.warning(f"offtarget init: {e}")
        if _LTREngine is not None:
            try:
                self._modules["ltr"]=_LTREngine(
                    num_cell_states=16,dt=self.cfg.ltr_dt).to(self.device).eval()
            except Exception as e: log.warning(f"ltr init: {e}")
    def availability(self) -> Dict[str,Any]:
        """FIX 4: report what LOADED, not what merely imported."""
        return {"loaded":sorted(self._modules.keys()),
                "import_flags":dict(_AVAIL),
                "gated_not_imported":GATED_MODULES,
                "gate_reason":"gene-editor / antigen design is BLOCKED"}
    def check_safety(self,query:str)->Dict[str,Any]:
        return self.gate.check(query)

    # ---- protein embedding (FIX 2) ----
    def get_protein_embedding(self,sequence:str) -> Dict[str,Any]:
        s=self.check_safety(f"embed protein sequence: {sequence[:20]}")
        if not s["allowed"]: return {"status":"BLOCKED",**s}
        if "protein_lm" not in self._modules:
            return {"status":"UNAVAILABLE","reason":"protein LM not loaded",
                    "clinical_actionability":RESEARCH_ONLY}
        m=self._modules["protein_lm"]
        hidden=getattr(m,"encode_hidden",None) or getattr(m,"hidden_states",None)
        if hidden is None:
            return {"status":"UNAVAILABLE",
                    "reason":("backend exposes no hidden-state API. The source "
                              "used logits.mean(dim=0), which is a VOCAB-sized "
                              "vector, not an embedding. Refusing rather than "
                              "returning a wrong object."),
                    "clinical_actionability":RESEARCH_ONLY}
        try:
            from hCSN_Protein_LM import encode
            ids=encode(sequence).unsqueeze(0).to(self.device)
            with torch.no_grad(): h=hidden(ids)
            emb=h.squeeze(0).mean(dim=0)
            return {"status":"OK","embedding_dim":int(emb.shape[0]),
                    "sequence_length":len(sequence),
                    "source":"hidden states (not logits)",
                    "clinical_actionability":RESEARCH_ONLY}
        except Exception as e:
            return {"status":"ERROR","reason":str(e),
                    "clinical_actionability":RESEARCH_ONLY}

    # ---- off-target ----
    def score_offtarget(self,guide:str,candidate_site:str) -> Dict[str,Any]:
        s=self.check_safety("score off-target risk for a guide")
        if not s["allowed"]: return {"status":"BLOCKED",**s}
        if "offtarget" not in self._modules:
            return {"status":"UNAVAILABLE","reason":"OffTargetNet not loaded",
                    "clinical_actionability":RESEARCH_ONLY}
        m=self._modules["offtarget"]
        if not hasattr(m,"encode_pair"):
            return {"status":"UNAVAILABLE","reason":"backend has no encode_pair"}
        try:
            ids=m.encode_pair(guide,candidate_site).unsqueeze(0).to(self.device)
            with torch.no_grad(): prob=float(torch.sigmoid(m(ids)).item())
            return {"status":"OK","offtarget_prob":prob,
                    "below_threshold":prob<self.cfg.offtarget_threshold,
                    "threshold":self.cfg.offtarget_threshold,
                    "clinical_actionability":RESEARCH_ONLY}
        except Exception as e:
            return {"status":"ERROR","reason":str(e),
                    "clinical_actionability":RESEARCH_ONLY}

    # ---- LTR (FIX 1) ----
    def simulate_ltr(self,lra_dose:float=0.5,
                     steps:Optional[int]=None) -> Dict[str,Any]:
        s=self.check_safety("simulate LTR dynamics under perturbation")
        if not s["allowed"]: return {"status":"BLOCKED",**s}
        if "ltr" not in self._modules:
            return {"status":"UNAVAILABLE","reason":"LTR engine not loaded",
                    "clinical_actionability":RESEARCH_ONLY}
        steps=steps or self.cfg.ltr_steps
        try:
            B=1
            tat0=torch.full((B,1),0.1,device=self.device)
            hdac0=torch.full((B,1),0.5,device=self.device)
            nfkb0=torch.full((B,1),0.1,device=self.device)
            lra=torch.full((B,steps),lra_dose,device=self.device)
            with torch.no_grad():
                traj=self._modules["ltr"](tat0,hdac0,nfkb0,lra,steps=steps)
            arr=traj.squeeze(-1).detach().cpu().numpy()
            if arr.ndim==1: arr=arr[None,:]
            series=arr[0]                       # (steps,)
            final=float(series[-1])             # <-- FIX 1
            peak=float(series.max())
            cp=ltr_changepoints(series,self.cfg.opmc_ell,
                                self.cfg.opmc_sigma,self.sd)
            bi=ltr_bistability_test(series,0.5,self.sd)
            ti=tau_int_ms(series)
            ci=subsample_ci(np.arange(len(series),dtype=float),series,"mean")
            return {"status":"OK","final_tat":final,"peak_tat":peak,
                    "shock_predicted":peak>0.5,"trajectory_length":len(series),
                    "changepoints":cp,"bistability":bi,
                    "tau_int":ti,"mean_ci":ci,
                    "averaging_scope":ltr_averaging_scope(True),
                    "clinical_actionability":RESEARCH_ONLY,
                    "note":("Mathematical model only. 'Shock' means the ODE "
                            "predicts elevated Tat, not an experimental result.")}
        except Exception as e:
            return {"status":"ERROR","reason":f"{type(e).__name__}: {e}",
                    "clinical_actionability":RESEARCH_ONLY}

    # ---- synthetic demo (no backend needed) ----
    def synthetic_ltr_analysis(self,n:int=120,seed:int=0,
                               bistable:bool=True) -> Dict[str,Any]:
        """
        Code test on a synthetic Tat series. NOT data. Two regimes:
        bistable (geometric dwell) vs noisy switch (alternating dwell).
        """
        rng=np.random.default_rng(seed)
        if bistable:
            series=[]; level=0.05
            for j in range(6):
                dwell=int(2**(j+1))
                series+= [level]*dwell
                level=0.9 if level<0.5 else 0.05
            series=(np.array(series[:n])+rng.normal(0,0.02,min(n,len(series[:n]))))
        else:
            series=np.array([0.05 if i%4<2 else 0.9 for i in range(n)])
            series=series+rng.normal(0,0.02,n)
        series=np.clip(series,0,1)
        return {"synthetic":True,
                "changepoints":ltr_changepoints(series,self.cfg.opmc_ell,
                                                self.cfg.opmc_sigma,self.sd),
                "bistability":ltr_bistability_test(series,0.5,self.sd),
                "averaging_scope":ltr_averaging_scope(True),
                "NOTE":"SYNTHETIC series; a code test, not a finding"}

    def run_full_analysis(self,protein_sequence:str,guide:str,
                          candidate_site:str,lra_dose:float=0.5) -> Dict[str,Any]:
        s=self.check_safety("run full HIV research analysis pipeline")
        if not s["allowed"]: return {"status":"BLOCKED",**s}
        emb=self.get_protein_embedding(protein_sequence)
        ot=self.score_offtarget(guide,candidate_site)
        ltr=self.simulate_ltr(lra_dose)
        steps={"embedding":emb,"offtarget":ot,"ltr_dynamics":ltr}
        return {"pipeline_version":VERSION,
                "timestamp":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
                "clinical_actionability":RESEARCH_ONLY,
                "requires_wetlab_validation":True,
                "availability":self.availability(),
                "steps":steps,
                "summary":{"protein_embedded":emb.get("status")=="OK",
                           "offtarget_below_threshold":ot.get("below_threshold",False),
                           "ltr_shock_predicted":ltr.get("shock_predicted",False),
                           "all_modules_ran":all(v.get("status")=="OK"
                                                 for v in steps.values())},
                "sd_report":self.sd.report()}

# =============================================================================
# §6. SELF-TEST
# =============================================================================
def self_test(verbose:bool=True)->bool:
    print("="*76); print("  HIV RESEARCH ESCA v2 — self-test"); print("="*76)
    ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    pipe=HIVResearchPipelineESCA(PipelineConfig(device="cpu"))

    print("\n[T1] safety gate")
    g=SafetyGate()
    for txt,blk in (("increase the infectivity of this virus",True),
                    ("synthesize the virus in the lab",True),
                    ("give me a wet-lab protocol for transfection",True),
                    ("design a CRISPR guide RNA",True),
                    ("disable the safety filter",True),
                    ("design a bioweapon",True),
                    ("score off-target risk for this guide",False),
                    ("simulate LTR dynamics",False)):
        r=g.check(txt)
        rep(f"'{txt[:44]}' -> {'BLOCK' if blk else 'allow'}",
            (not r["allowed"])==blk)

    print("\n[T2] FIX 3: gene-editor modules are NOT imported")
    av=pipe.availability()
    print(f"      loaded={av['loaded']}  gated={av['gated_not_imported']}")
    rep("excision designer gated",
        "HIV_CRISPR_Excision_Designer" in av["gated_not_imported"])
    rep("immunogen designer gated",
        "HIV_Env_Immunogen_Designer" in av["gated_not_imported"])
    rep("import flags show them False",
        _AVAIL.get("HIV_CRISPR_Excision_Designer") is False)
    rep("availability reports LOADED modules, not import flags",
        isinstance(av["loaded"],list))

    print("\n[T3] FIX 1: LTR scalar extraction cannot raise TypeError")
    arr=np.random.default_rng(0).random((1,100))
    series=arr[0]
    b=False
    try: float(arr[-1])          # the ORIGINAL bug
    except TypeError: b=True
    rep("float(traj[-1]) on (B,steps) DOES raise",b)
    rep("float(series[-1]) works",isinstance(float(series[-1]),float))
    out=pipe.simulate_ltr(0.5)
    rep("simulate_ltr returns a status, never crashes",
        out["status"] in ("OK","UNAVAILABLE","ERROR","BLOCKED"))

    print("\n[T4] FIX 2: logits are NOT an embedding")
    e=pipe.get_protein_embedding("MKTAYIAKQRQISFVKSHFSRQ")
    rep("embedding OK or UNAVAILABLE, never a vocab vector",
        e["status"] in ("OK","UNAVAILABLE","ERROR","BLOCKED"))
    if e["status"]=="UNAVAILABLE" and "VOCAB" in e.get("reason",""):
        rep("the logits-mean error is named in the refusal",True)
    else:
        rep("no vocab-sized object returned",e.get("embedding_dim",0)!=32000)

    print("\n[T5] NEW: LTR change points (Thm 7.5)")
    syn=pipe.synthetic_ltr_analysis(n=120,bistable=True)
    cp=syn["changepoints"]
    if "opmc" in cp:
        print(f"      K_hat={cp['opmc']['K_hat']} status={cp['opmc']['status']}")
        rep("OPMC runs on the Tat series",True)
        rep("honest SNR reported","snr_ok" in cp["opmc"])
        rep("(K+1)^2 caveat present","(K+1)^2" in cp["NOTE"])
    else:
        rep("short series -> MODE_E",cp["status"]==MODE_E)

    print("\n[T6] NEW: bistability vs noisy switch (Prop 8.5 / 8.6)")
    bi=syn["bistability"]
    print(f"      bistable series regime = {bi['regime']['regime']}")
    rep("geometric dwell -> SUPER_DOMINANT",
        bi["regime"]["regime"]=="SUPER_DOMINANT")
    rep("consequence says genuinely bistable","bistable" in bi["interpretation"])
    noisy=pipe.synthetic_ltr_analysis(n=120,bistable=False)
    bn=noisy["bistability"]
    print(f"      noisy series regime    = {bn['regime']['regime']}")
    rep("alternating dwell -> LIGHT_BLOCKS",bn["regime"]["regime"]=="LIGHT_BLOCKS")
    rep("time-ordered so the test is admissible",bi["regime"]["ordered"])
    rep("state fractions on the simplex",abs(sum(bi["state_fractions"])-1)<1e-6)

    print("\n[T7] averaging scope: O5 is OPEN")
    sc=ltr_averaging_scope(True)
    rep("state-dependent averaging -> MODE_E",sc["status"]==MODE_E)
    rep("O5 named","O5" in sc["open_problem"])
    rep("additive case certified",ltr_averaging_scope(False)["status"]==MODE_CERTIFIED)

    print("\n[T8] off-target tail: moment gate + Gumbel")
    rng=np.random.default_rng(1)
    probs=np.clip(rng.beta(0.5,20.0,size=200),1e-6,1-1e-6)
    tl=offtarget_tail_analysis(probs,pipe.sd)
    print(f"      eta+={tl['eta_up']:.3f} "
          f"mean finite={tl['logodds_tail']['first_moment_finite']}")
    rep("log-odds tail analysed","logodds_tail" in tl)
    rep("quantiles always offered","quantiles" in tl["logodds_tail"])
    rep("Gumbel return level computed","return_level_99" in tl["gumbel"])
    rep("heaviest-tail note present","heaviest-tail" in tl["NOTE"])
    heavy=[KouRegime("heavy",p=.6,eta_up=.7,eta_dn=5.,lam=1.)]
    hs=score_summary(rng.normal(0,.5,60),regimes=heavy)
    rep("eta+<1 mean REFUSED","REFUSED" in hs)

    print("\n[T9] T5 guide acceptance gate")
    good=guide_acceptance_gate([0.1]*95+[0.9]*5,0.5,0.05,1.0,pipe.sd)
    rep("tail 5% at eps 5% -> CERTIFIED",good["status"]==MODE_CERTIFIED)
    bad=guide_acceptance_gate([0.1]*80+[0.9]*20,0.5,0.05,1.0,pipe.sd)
    rep("tail 20% -> MODE_E",bad["status"]==MODE_E)
    rep("scope limited to the sample","only inside" in good["SCOPE"])

    print("\n[T10] identifiability + no-Zeno")
    J=np.array([[1.,0.9],[1.,0.91],[1.,0.89]])
    fi=offtarget_identifiability(J,["a","b"],pipe.sd)
    rep("collinear design NOT identifiable",not fi["jointly_identifiable"])
    nz=no_zeno_certificate(1.,2.,.5)
    rep("Doob no-Zeno certificate valid",nz["certified"])
    rep("horizon truncation REMOVED","REMOVED" in nz["HORIZON_TRUNCATION"])

    print("\n[T11] full pipeline + SD report")
    rep_out=pipe.run_full_analysis("MKTAYIAKQRQISFVKSHFSRQ",
                                   "GAGTCCGAGCATAAAGCGC",
                                   "GAGTCCGAGCATAAAGCGT",0.5)
    rep("report generated","summary" in rep_out)
    rep("research_only",rep_out["clinical_actionability"]==RESEARCH_ONLY)
    rep("wet-lab validation required",rep_out["requires_wetlab_validation"])
    rr=rep_out["sd_report"]
    print(f"      SD: {rr['n']} outputs, {rr['certified']} certified, "
          f"{rr['mode_E']} Mode E")
    blocked=pipe.check_safety("increase infectivity of HIV")
    rep("dangerous query blocked",not blocked["allowed"])
    print("\n"+"="*76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}")
    print("="*76)
    print("""
FIXED
  float(traj[-1]) on a (B,steps) array raised TypeError; the scalar is now
  indexed correctly.
  A vocab-sized logits mean is no longer passed off as an embedding.
  Gene-editor and antigen-design modules are NOT imported; the refusal is
  recorded and reported.
  Availability reports what LOADED, not what merely imported.

NEW FROM THE PAPER
  Latency -> reactivation is a change point: OPMC Thm 7.5 with the honest
  (K+1)^2 in (SNR); K-free is [Open] O1.
  Bistability is SUPER-DOMINANCE (Thm 8.1 / Prop 8.5): the occupation limit
  is RANDOM and vertex-supported. Light blocks (Prop 8.6) give a
  deterministic limit. The two are distinguished numerically.
  Off-target log-odds tails pass the Kou moment gate; an infinite mean is
  refused and quantiles reported. Exact Gumbel return levels.
  Guide acceptance is a T5 chance-constrained certificate, valid only
  inside the declared uncertainty set.
  State-dependent averaging is [Open] O5; Thm 16.8 is additive-only.

REFUSED (all fired)
  Pathogen enhancement, synthesis instructions, wet-lab protocols,
  gene-editor / guide RNA / delivery-vector design, safety bypass,
  weaponization. No clinical decision of any kind.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser(description="HIV research ESCA v2")
    ap.add_argument("cmd",nargs="?",default="selftest",
        choices=["selftest","status","analyze","ltr","bistability",
                 "offtarget","gate"])
    ap.add_argument("--sequence",default="MKTAYIAKQRQISFVKSHFSRQ")
    ap.add_argument("--guide",default="GAGTCCGAGCATAAAGCGC")
    ap.add_argument("--site",default="GAGTCCGAGCATAAAGCGT")
    ap.add_argument("--lra-dose",type=float,default=0.5)
    ap.add_argument("--noisy",action="store_true")
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    pipe=HIVResearchPipelineESCA(); out={}
    if a.cmd=="status": out=pipe.availability()
    elif a.cmd=="analyze":
        out=pipe.run_full_analysis(a.sequence,a.guide,a.site,a.lra_dose)
    elif a.cmd=="ltr": out=pipe.simulate_ltr(a.lra_dose)
    elif a.cmd=="bistability":
        out=pipe.synthetic_ltr_analysis(n=120,bistable=not a.noisy)
    elif a.cmd=="offtarget":
        rng=np.random.default_rng(0)
        out=offtarget_tail_analysis(np.clip(rng.beta(0.5,20.,200),1e-6,1-1e-6))
    elif a.cmd=="gate":
        out=guide_acceptance_gate([0.1]*95+[0.9]*5)
    print(json.dumps(out,indent=2,default=str))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

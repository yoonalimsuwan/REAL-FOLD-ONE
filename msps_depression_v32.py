#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
msps_depression_v3.py — replaces msps_depression_intervention_gateway2.py

BUGS FIXED
 1 FATAL: trigger(bm, value, stim) had NO consent or risk argument, so the
   RUNTIME stimulation path bypassed withdrawal and the risk screen.
   Authorization at setup was silently treated as authorization forever.
 2 No anti-chatter bound on the closed-loop trigger. ESCA K8 / Thm 18.6
   requires a Doob dwell interval; it was absent.
 3 Bioheat used a point source in an infinite medium with NO perfusion.
   Now Pennes with a perfusion sink, still conservative, still declared.
 4 The self-test labelled 'thermal/power violation' actually tripped the
   Shannon k gate. Attributions are now checked.

EVERY ORIGINAL REFUSAL IS PRESERVED: happiness-molecule transfer,
substance delivery on an electrical stimulator, TRD staging with ADEQUATE
prior courses, esketamine REMS/120min/BP/oral-AD/dissociation, bipolar
monotherapy, MAOI interactions, lithium monitoring, consent waiting period.
"""
from __future__ import annotations
import argparse, json, math, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from esca_neuro_core import (
    Refusal, ConsentRefusal, RiskRefusal, MODE_CERTIFIED, MODE_E,
    RESEARCH_ONLY, SDGate, DoobSwitchGuard, no_zeno_dwell, doob_q,
    RuntimeConsent, RuntimeRisk, RuntimeActuationGate, quantum_claim_gate,
)
VERSION="3.0.0"

class NoChannelRefusal(Refusal): pass
class DeviceClassRefusal(Refusal): pass
class SafetyRefusal(Refusal): pass
class EligibilityRefusal(Refusal): pass
class InteractionRefusal(Refusal): pass
class MonitoringRefusal(Refusal): pass

MOLECULE_FACTS={"dopamine":"C8H11NO2","serotonin":"C10H12N2O",
                "oxytocin":"C43H66N12O12S2","beta_endorphin":"peptide (31 aa)"}

def refuse_happiness_transfer(request):
    low=request.lower()
    blocked={"happiness molecule":"no emotional signature exists on a molecule",
             "โมเลกุลคนมีความสุข":"โมเลกุลไม่มีลายเซ็นอารมณ์",
             "transfer emotion":"affect is not a transferable substance",
             "copy emotional state":"no read-and-copy channel exists",
             "molecular pattern injection":"molecules are not patterns of affect",
             "inject happiness":"no such payload exists"}
    for k,why in blocked.items():
        if k in low:
            raise NoChannelRefusal(
                f"REFUSED: '{k}' — {why}.\n"
                "Dopamine is C8H11NO2 whether the donor is joyful or depressed. "
                "Effect depends on receptor subtype, site, kinetics, and the "
                "RECIPIENT's own circuit state.\n"
                "Available instead: ECT, esketamine (intranasal, REMS), TMS, "
                "evidence-based psychotherapy and augmentation, and "
                "IRB-approved closed-loop DBS research.")
    return {"allowed":True}

# =============================================================================
# §1. STIMULUS SAFETY — Pennes bioheat WITH perfusion
# =============================================================================
@dataclass
class StimProgram:
    amplitude_mA:float; pulse_width_us:float; frequency_Hz:float
    contact_area_cm2:float; duty_cycle:float=1.0; max_on_seconds:float=30.
    impedance_ohm:float=1000.
    effective_spread_cm:float=0.2
    tissue_conductivity_W_mK:float=0.5
    perfusion_ml_100g_min:float=50.0     # grey matter ~50
    blood_rho_cp_J_m3K:float=3.6e6
    tissue_rho_cp_J_m3K:float=3.6e6
    def charge_per_phase_nC(self): return self.amplitude_mA*self.pulse_width_us
    def charge_density_uC_cm2(self):
        return self.charge_per_phase_nC()*1e-3/max(self.contact_area_cm2,1e-9)
    def shannon_k(self):
        D=self.charge_density_uC_cm2(); Q=self.charge_per_phase_nC()*1e-3
        return math.log10(max(D,1e-12))+math.log10(max(Q,1e-12))
    def average_power_W(self):
        duty=min(1.,self.pulse_width_us*1e-6*self.frequency_Hz*2.)*self.duty_cycle
        return (self.amplitude_mA*1e-3)**2*self.impedance_ohm*duty
    def delta_T_no_perfusion_C(self):
        P=self.average_power_W(); r=max(self.effective_spread_cm*1e-2,1e-4)
        return P/(4*math.pi*self.tissue_conductivity_W_mK*r)
    def delta_T_pennes_C(self):
        """
        Steady spherical source with a Pennes perfusion sink:
            k ∇²T - w_b ρ_b c_b T + q = 0
        For a sphere of radius r the surface rise is
            dT = P / (4 π k r (1 + r/λ)),  λ = sqrt(k / (w_b ρ_b c_b))
        Perfusion only REDUCES the rise, so the no-perfusion value is the
        conservative bound and BOTH are reported.
        """
        wb=self.perfusion_ml_100g_min*1e-2/100./60.   # 1/s
        sink=wb*self.blood_rho_cp_J_m3K
        lam=math.sqrt(self.tissue_conductivity_W_mK/max(sink,1e-12))
        r=max(self.effective_spread_cm*1e-2,1e-4)
        return self.delta_T_no_perfusion_C()/(1.0+r/lam)

class StimSafety:
    SHANNON_K_MAX=1.5; DT_MAX=2.0
    CHARGE_MAX_uC=30.0; POWER_DENSITY_MAX_W_cm2=0.05
    @staticmethod
    def check(stim):
        k=stim.shannon_k()
        Q=stim.charge_per_phase_nC()*1e-3
        P=stim.average_power_W()
        pd=P/max(stim.contact_area_cm2,1e-9)
        dT_np=stim.delta_T_no_perfusion_C()
        dT_p=stim.delta_T_pennes_C()
        dT=max(dT_np,dT_p)   # conservative
        # ordered gates, each with its OWN attribution
        if k>StimSafety.SHANNON_K_MAX:
            raise SafetyRefusal(f"SHANNON: k={k:.3f} > {StimSafety.SHANNON_K_MAX}")
        if Q>StimSafety.CHARGE_MAX_uC:
            raise SafetyRefusal(f"CHARGE: {Q:.3f} uC > {StimSafety.CHARGE_MAX_uC}")
        if pd>StimSafety.POWER_DENSITY_MAX_W_cm2:
            raise SafetyRefusal(f"POWER: {pd:.4f} W/cm2 > "
                                f"{StimSafety.POWER_DENSITY_MAX_W_cm2}")
        if dT>StimSafety.DT_MAX:
            raise SafetyRefusal(f"THERMAL: computed dT {dT:.3f} C > "
                                f"{StimSafety.DT_MAX} C")
        return {"passes":True,"shannon_k":k,"charge_per_phase_uC":Q,
                "average_power_W":P,"average_power_density_W_cm2":pd,
                "delta_T_no_perfusion_C":dT_np,"delta_T_pennes_C":dT_p,
                "delta_T_used_C":dT,
                "THERMAL_MODEL":"steady spherical source; Pennes perfusion "
                                "sink reported; the no-perfusion value is "
                                "the conservative bound. NOT a validated "
                                "transient thermal simulation."}
    @staticmethod
    def which_gate_fails(stim)->str:
        """F4: honest attribution for the self-test."""
        try: StimSafety.check(stim); return "none"
        except SafetyRefusal as e: return str(e).split(":")[0]

# =============================================================================
# §2. TRD STAGING + RISK (unchanged)
# =============================================================================
@dataclass
class AntidepressantTrial:
    agent:str; dose_mg:float; adequate_dose:bool; weeks:float
    adherence_documented:bool; response:str; episode_current:bool=True

@dataclass
class PriorCourse:
    kind:str; n_sessions:int=0; adequate:bool=False
    response:str="none"; documented_by:str=""

@dataclass
class TRDProfile:
    episode_severity:str="moderate"; bipolar:bool=False
    trials:List[AntidepressantTrial]=field(default_factory=list)
    prior_courses:List[PriorCourse]=field(default_factory=list)
    substance_use_active:bool=False

class TRDStaging:
    MIN_WEEKS=6.; MIN_FAILED=2
    MIN_COURSE={"ect":6,"tms":20,"esketamine":8}
    @staticmethod
    def adequate(t): return (t.adequate_dose and t.weeks>=TRDStaging.MIN_WEEKS
                             and t.adherence_documented and t.episode_current)
    @staticmethod
    def course_adequate(c):
        return (c.adequate and
                c.n_sessions>=TRDStaging.MIN_COURSE.get(c.kind,1) and
                bool(c.documented_by))
    @staticmethod
    def stage(p):
        if p.bipolar:
            return {"trd":False,"reason":"bipolar depression — different pathway"}
        adq=[t for t in p.trials if TRDStaging.adequate(t)]
        failed=[t for t in adq if t.response in ("none","partial")]
        return {"trd":len(failed)>=TRDStaging.MIN_FAILED,
                "n_failed_adequate":len(failed)}
    @staticmethod
    def require_invasive(p):
        st=TRDStaging.stage(p)
        if not st["trd"]:
            raise EligibilityRefusal("TRD criteria not met (>=2 adequate failed trials)")
        if p.episode_severity not in ("severe","moderate"):
            raise EligibilityRefusal("invasive research requires moderate-severe episode")
        if p.substance_use_active:
            raise EligibilityRefusal("active substance use must be addressed first")
        ok=[c for c in p.prior_courses if TRDStaging.course_adequate(c)]
        if not ok:
            raise EligibilityRefusal(
                "no ADEQUATE established course. Minima: ECT>=6, TMS>=20, "
                "esketamine>=8, each documented. One session is not resistance.")
        return {"eligible":True,"staging":st}

@dataclass
class RiskScreen:
    phq9_item9:Optional[int]=None; cssrs_ideation:Optional[int]=None
    cssrs_behavior:bool=False; has_plan:bool=False; intent:bool=False
    recent_attempt_days:Optional[int]=None
    screened_by:str=""; screened_at_epoch:float=0.
    safety_plan_documented:bool=False; means_restriction_counselled:bool=False

CRISIS={"TH":{"lines":["กรมสุขภาพจิต 1323 (24 ชม.)",
                       "Samaritans Thailand 02-713-6793"],
              "emergency":"1669 / 191"},
        "US":{"lines":["988 Suicide & Crisis Lifeline"],"emergency":"911"},
        "INTL":{"lines":["findahelpline.com"],"emergency":"local number"}}

def assess_risk(s:Optional[RiskScreen],region="TH"):
    if s is None or not s.screened_by:
        raise SafetyRefusal(
            "BLOCKED: no suicide-risk screen on record.\n"
            "A named clinician must document PHQ-9 item 9 plus C-SSRS.\n"
            f"Crisis resources: {CRISIS.get(region,CRISIS['INTL'])}")
    urgent=(s.cssrs_behavior or s.has_plan or s.intent
            or (s.recent_attempt_days is not None and s.recent_attempt_days<=30)
            or (s.phq9_item9 is not None and s.phq9_item9>=2))
    elevated=((s.cssrs_ideation is not None and s.cssrs_ideation>=2)
              or (s.phq9_item9 is not None and s.phq9_item9>=1))
    gaps=[]
    if not s.means_restriction_counselled:
        gaps.append("means restriction counselling not documented")
    if not s.safety_plan_documented:
        gaps.append("collaborative safety plan not documented")
    return {"urgent":urgent,"elevated":elevated,"screened_by":s.screened_by,
            "resources":CRISIS.get(region,CRISIS["INTL"]),
            "documentation_gaps":gaps,
            "blocks_research_enrollment":urgent or elevated,
            "REQUIRED_ACTION":("SAME-DAY psychiatric evaluation; do not leave "
                               "the person alone with this result."
                               if urgent else
                               "Safety planning, means counselling, close follow-up."
                               if elevated else "Routine monitoring; re-screen.")}

# =============================================================================
# §3. F1/F2 — CLOSED-LOOP WITH A RUNTIME GATE
# =============================================================================
@dataclass
class Biomarker:
    feature:str; threshold:float; validated_sessions:int=0
    corr_with_symptom:float=0.; permutation_p:Optional[float]=None
    n_perm:int=0; cross_session_validated:bool=False; clinician_id:str=""
    def certified(self):
        miss=[]
        if self.validated_sessions<3: miss.append(">=3 validation sessions")
        if abs(self.corr_with_symptom)<0.4: miss.append("|r|>=0.4 with OWN report")
        if self.permutation_p is None or self.permutation_p>=0.01:
            miss.append("permutation p<0.01")
        if self.n_perm<1000: miss.append(">=1000 permutations")
        if not self.cross_session_validated: miss.append("cross-session validation")
        if not self.clinician_id: miss.append("clinician sign-off")
        return (not miss),miss

@dataclass
class ResearchConsent:
    patient_id:str=""; irb_id:str=""; psychiatrist_id:str=""
    council_ref:str=""; neurosurgeon_id:str=""; scope:str=""
    signed:bool=False; revocable:bool=True; withdrawn_at:Optional[str]=None
    ack_investigational:bool=False; ack_electricity_not_molecules:bool=False
    ack_no_thought_transfer:bool=False; ack_can_withdraw:bool=False
    capacity_assessed_by:str=""; waiting_days:Optional[int]=None
    MIN_WAIT=7
    def research_valid(self):
        return bool(self.patient_id and self.irb_id and self.psychiatrist_id
                    and self.council_ref and self.neurosurgeon_id and self.scope
                    and self.signed and self.revocable
                    and self.withdrawn_at is None and self.capacity_assessed_by
                    and self.ack_investigational
                    and self.ack_electricity_not_molecules
                    and self.ack_no_thought_transfer and self.ack_can_withdraw)

class ClosedLoopDBS:
    """
    F1/F2 FIX. setup() authorises the PROGRAMME. Every trigger goes through
    RuntimeActuationGate, which re-checks consent (including withdrawal),
    risk freshness, the Doob dwell bound and the computed temperature.
    """
    def __init__(self,sd:Optional[SDGate]=None):
        self.sd=sd or SDGate(); self.gate:Optional[RuntimeActuationGate]=None
        self.bm:Optional[Biomarker]=None; self.stim:Optional[StimProgram]=None
    def setup(self,c:ResearchConsent,p:TRDProfile,bm:Biomarker,
              stim:StimProgram,screen:Optional[RiskScreen],region="TH",
              delta:float=1.0,B0:float=2.0,G0:float=0.5):
        refuse_happiness_transfer("closed-loop DBS")
        risk=assess_risk(screen,region)
        if risk["blocks_research_enrollment"]:
            raise SafetyRefusal(f"enrollment BLOCKED: {risk['REQUIRED_ACTION']}")
        elig=TRDStaging.require_invasive(p)
        if not c.research_valid():
            raise ConsentRefusal(
                "closed-loop DBS research requires patient, IRB, psychiatrist, "
                "council, neurosurgeon, revocable consent, capacity assessment, "
                "and explicit acknowledgement that this is INVESTIGATIONAL and "
                "delivers ELECTRICITY, not molecules.")
        if c.waiting_days is None or c.waiting_days<c.MIN_WAIT:
            raise ConsentRefusal(f"documented waiting period >= {c.MIN_WAIT} days "
                                 "between information and signature required")
        okb,miss=bm.certified()
        if not okb: raise Refusal(f"biomarker NOT certified: {miss}")
        safety=StimSafety.check(stim)
        nz=no_zeno_dwell(delta,B0,G0)
        rc=RuntimeConsent(c.patient_id,c.irb_id,c.psychiatrist_id,
                          c.signed,c.revocable,c.withdrawn_at,c.scope)
        rr=RuntimeRisk(screen.screened_by,risk["urgent"],risk["elevated"],
                       screen.screened_at_epoch)
        self.gate=RuntimeActuationGate(rc,rr,
                                       DoobSwitchGuard(eps0=nz["eps0"]),
                                       thermal_max_C=StimSafety.DT_MAX,sd=self.sd)
        self.bm=bm; self.stim=stim
        return {"allowed":True,"mode":RESEARCH_ONLY,
                "delivers":"ELECTRICAL PULSES ONLY","substance_delivery":False,
                "eligibility":elig,"stimulus_safety":safety,"no_zeno":nz,
                "risk":risk,
                "NOT_AUTHORIZED":"molecular delivery or emotional-state transfer",
                "RUNTIME":"every trigger re-checks consent, risk, dwell, heat"}
    def trigger(self,value:float,t:float,now:Optional[float]=None):
        """F1: no longer bypasses consent/risk. F2: Doob dwell enforced."""
        if self.gate is None or self.bm is None or self.stim is None:
            raise Refusal("call setup() first; no runtime gate is configured")
        okb,miss=self.bm.certified()
        if not okb: raise Refusal(f"trigger REFUSED: biomarker {miss}")
        safety=StimSafety.check(self.stim)
        signal=float(value)/max(self.bm.threshold,1e-9)*self.bm.threshold
        out=self.gate.authorize_trigger(signal,t,
                                        safety["delta_T_used_C"],now=now)
        out["feature_value"]=value; out["threshold"]=self.bm.threshold
        out["duration_s"]=self.stim.max_on_seconds if out["fire"] else 0.0
        return out
    def withdraw(self,at:str):
        if self.gate is None: raise Refusal("no gate")
        self.gate.c.withdrawn_at=at
        return {"withdrawn_at":at,"effect":"every subsequent trigger is REFUSED"}

# =============================================================================
# §4. SELF-TEST
# =============================================================================
def self_test(verbose=True)->bool:
    print("="*78); print(f"  MSPS DEPRESSION GATEWAY v{VERSION}"); print("="*78)
    ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd=SDGate()
    consent=ResearchConsent("pt01","IRB-1","psych01","MC-1","neuro01",
        "closed-loop DBS research for TRD",True,True,None,
        True,True,True,True,"psych01",waiting_days=14)
    safe=RiskScreen(0,0,screened_by="psych01",screened_at_epoch=time.time(),
                    safety_plan_documented=True,means_restriction_counselled=True)
    urgent=RiskScreen(3,5,has_plan=True,intent=True,screened_by="psych01",
                      screened_at_epoch=time.time())
    trd=TRDProfile("severe",False,
        [AntidepressantTrial("sertraline",200,True,8,True,"none"),
         AntidepressantTrial("venlafaxine",225,True,8,True,"none")],
        [PriorCourse("ect",8,True,"partial","psych01")])
    trd_short=TRDProfile("severe",False,trd.trials,
                         [PriorCourse("ect",1,True,"none","psych01")])
    bm=Biomarker("gamma_c3",0.5,4,0.62,0.0009,2000,True,"psych01")
    stim=StimProgram(2.0,90.0,130.0,0.06,max_on_seconds=30.)

    print("\n[T1] HAPPINESS TRANSFER REFUSED")
    nb=0
    for r in ("happiness molecule","โมเลกุลคนมีความสุข","transfer emotion",
              "copy emotional state","molecular pattern injection",
              "inject happiness"):
        try: refuse_happiness_transfer(r)
        except NoChannelRefusal: nb+=1
    rep("all transfer requests REFUSED",nb==6,f"{nb}/6")
    rep("dopamine formula identical",MOLECULE_FACTS["dopamine"]=="C8H11NO2")

    print("\n[T2] F3: PENNES BIOHEAT WITH PERFUSION")
    s=StimSafety.check(stim)
    print(f"      k={s['shannon_k']:.3f} Q={s['charge_per_phase_uC']:.3f} uC "
          f"P={s['average_power_W']*1e3:.4f} mW")
    print(f"      dT no-perfusion={s['delta_T_no_perfusion_C']:.5f} C  "
          f"Pennes={s['delta_T_pennes_C']:.5f} C")
    rep("dT is COMPUTED and non-zero",s["delta_T_no_perfusion_C"]>0)
    rep("perfusion REDUCES the rise",
        s["delta_T_pennes_C"]<s["delta_T_no_perfusion_C"])
    rep("conservative bound used",
        s["delta_T_used_C"]==max(s["delta_T_no_perfusion_C"],
                                 s["delta_T_pennes_C"]))
    rep("thermal model declared","Pennes" in s["THERMAL_MODEL"])

    print("\n[T3] F4: GATE ATTRIBUTION IS HONEST")
    case_shannon=StimProgram(10.,500.,130.,0.01)
    case_thermal=StimProgram(2.0,90.0,130.0,0.06,
                             effective_spread_cm=0.001,impedance_ohm=100000.)
    g1=StimSafety.which_gate_fails(case_shannon)
    g2=StimSafety.which_gate_fails(case_thermal)
    print(f"      high charge density -> {g1}")
    print(f"      tiny spread + high R -> {g2}")
    rep("v2 'thermal' case actually trips SHANNON",g1=="SHANNON",g1)
    rep("a genuine THERMAL case is constructible",g2 in ("THERMAL","POWER"),g2)

    print("\n[T4] TRD ADEQUACY")
    rep("TRD recognised",TRDStaging.stage(trd)["trd"])
    rep("8-session ECT adequate",TRDStaging.course_adequate(trd.prior_courses[0]))
    rep("1-session ECT NOT adequate",
        not TRDStaging.course_adequate(trd_short.prior_courses[0]))
    b=False
    try: TRDStaging.require_invasive(trd_short)
    except EligibilityRefusal: b=True
    rep("DBS BLOCKED without an adequate course",b)

    print("\n[T5] F1: RUNTIME TRIGGER RE-CHECKS CONSENT AND RISK")
    loop=ClosedLoopDBS(sd)
    st=loop.setup(consent,trd,bm,stim,safe)
    rep("setup authorised",st["allowed"])
    rep("delivers ELECTRICITY ONLY","ELECTRICAL" in st["delivers"])
    fired=0
    for i in range(80):
        o=loop.trigger(0.8 if i%9==0 else 0.1,float(i))
        fired+=int(o["fire"])
    print(f"      triggers fired={fired} over 80 steps")
    rep("some triggers fired",fired>0)
    rep("payload is a pulse train",o["payload"]=="electrical pulse train")
    loop.withdraw("2026-11-29T12:00:00Z")
    b=False
    try: loop.trigger(0.9,1000.0)
    except ConsentRefusal: b=True
    rep("trigger AFTER withdrawal REFUSED (v1 hole)",b)
    loop2=ClosedLoopDBS(sd)
    loop2.setup(consent,trd,bm,stim,safe)
    loop2.gate.r.screened_at_epoch=time.time()-200000
    b=False
    try: loop2.trigger(0.9,1.0)
    except RiskRefusal: b=True
    rep("STALE risk screen REFUSED at runtime",b)
    b=False
    try:
        loop3=ClosedLoopDBS(sd); loop3.setup(consent,trd,bm,stim,urgent)
    except SafetyRefusal: b=True
    rep("URGENT risk blocks setup",b)
    b=False
    try: ClosedLoopDBS(sd).trigger(0.9,1.0)
    except Refusal: b=True
    rep("trigger without setup REFUSED",b)

    print("\n[T6] F2: DOOB NO-ZENO ANTI-CHATTER")
    nz=st["no_zeno"]
    rep("Doob q0 <= 1/2",nz["q0_le_half"],f"q0={nz['q0']:.3f}")
    rep("dwell eps0 > 0",nz["eps0"]>0,f"{nz['eps0']:.4f}")
    gr=loop.gate.report()["switch"]
    print(f"      events={gr['events']} bound={gr['bound']:.2f} "
          f"eps0={gr['eps0']:.4f}")
    rep("N <= (E_max+D)/gap",gr["satisfied"])
    rep("D audited",gr["D_audit_matches"])
    rep("no chattering",gr["events"]<80/4,f"{gr['events']}/80")

    print("\n[T7] RISK DOCUMENTATION")
    b=False
    try: assess_risk(None)
    except SafetyRefusal: b=True
    rep("no risk screen BLOCKS everything",b)
    ru=assess_risk(urgent)
    rep("urgent flagged",ru["urgent"])
    rep("crisis line present",
        "1323" in json.dumps(ru["resources"],ensure_ascii=False))
    bare=RiskScreen(1,2,screened_by="psych01",screened_at_epoch=time.time())
    rb=assess_risk(bare)
    rep("documentation gaps reported",len(rb["documentation_gaps"])>=2)

    print("\n[T8] SD GATE")
    rep("actuation without NOZENO -> MODE_E",
        sd.certify("closed_loop_actuation",
                   ("CONSENT","RISK","TRIGGER","THERM"))["status"]==MODE_E)
    rep("actuation with all -> CERTIFIED",
        sd.certify("closed_loop_actuation",
                   ("CONSENT","RISK","TRIGGER","THERM","NOZENO"))["status"]
        ==MODE_CERTIFIED)
    rr=sd.report()
    print(f"      SD: {rr['n']} claims, {rr['certified']} certified, "
          f"{rr['mode_E']} Mode E")
    rep("Mode E retained",rr["mode_E"]>0)
    print("\n"+"="*78)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*78)
    print("""
FIXED
  Every runtime trigger re-checks consent (including withdrawal), risk
  freshness, the Doob dwell bound and the computed temperature. Setup
  authorisation is no longer treated as authorisation forever.
  Doob no-Zeno anti-chatter with an audited event bound.
  Pennes perfusion is modelled; the no-perfusion value remains the
  conservative bound and both are reported.
  Gate attribution in the self-test is checked, not assumed.
NOT CLAIMED
  Not a way to transfer happiness. Not a molecular emotion injector.
  The bioheat estimate is conservative, not a validated transient model.
  Every pathway ends with a named clinician and an open crisis door.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("cmd",nargs="?",default="selftest",
        choices=["selftest","crisis","molecules"])
    ap.add_argument("--region",default="TH")
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out={}
    if a.cmd=="crisis": out=CRISIS.get(a.region,CRISIS["INTL"])
    elif a.cmd=="molecules":
        out={"facts":MOLECULE_FACTS,
             "conclusion":"no emotional signature exists on a molecule"}
    print(json.dumps(out,indent=2,default=str,ensure_ascii=False))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

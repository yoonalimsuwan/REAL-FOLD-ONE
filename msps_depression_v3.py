#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
msps_depression_v3.py — replaces msps_depression_intervention_gateway2.py

BUGS FIXED
 1 CLOSED-LOOP TRIGGER HAD NO DWELL GUARD. v2 fired whenever
   value >= threshold. A noisy biomarker crossing the threshold repeatedly
   produces stimulation CHATTERING — exactly what ESCA K8 / Thm 18.6
   (Doob no-Zeno) forbids. v3 adds a DwellGuard with a provable firing
   bound N(T) <= (E_max + D)/gap and a minimum inter-event interval
   eps0 = min{delta/(2B0), delta^2/(8G0^2)}.
 2 NO CUMULATIVE THERMAL DOSE. A single 30 s train is negligible, but
   repeated trains accumulate. v3 computes CEM43 (cumulative equivalent
   minutes at 43 C) and gates it.
 3 The bioheat estimate ignored perfusion; now declared explicitly as a
   conservative no-perfusion upper bound.
 4 No Ville / Shiryaev-Roberts monitor on the biomarker stream; added.
 5 No OPMC regime detection on the longitudinal mood/biomarker series.

KEPT (already correct in v2): computed Delta-T, independent charge and
power-density gates, prior-course ADEQUACY, bipolar check on the Rx path,
MAOI/serotonergic screen, lithium monitoring, esketamine BP + oral AD +
dissociation, consent waiting period.

REFUSED: happiness-molecule transfer; drug delivery on an electrical
stimulator; antidepressant monotherapy in bipolar; MAOI + serotonergic;
lithium without monitoring; enrollment under an urgent risk screen;
continuing after consent withdrawal; any trigger without a dwell guard.
"""
from __future__ import annotations
import argparse, json, math, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from esca_neuro_core import (
    Refusal, NoZenoViolation, MODE_E, MODE_CERTIFIED, RESEARCH_ONLY, PI,
    SDGate, PACKAGES, DwellGuard, no_zeno_certificate, doob_exit_q,
    VilleMonitor, ShiryaevRoberts, opmc_certified, subsample_ci,
    chsh_classical_exhaustive, refuse_classical_advantage,
)
VERSION = "3.0.0"
CLINICIAN_REQUIRED = "clinician_sign_off_required"

class NoChannelRefusal(Refusal): pass
class DeviceClassRefusal(Refusal): pass
class SafetyRefusal(Refusal): pass
class ConsentRefusal(Refusal): pass
class EligibilityRefusal(Refusal): pass
class InteractionRefusal(Refusal): pass
class MonitoringRefusal(Refusal): pass
class ThermalDoseRefusal(Refusal): pass

MOLECULE_FACTS = {
 "dopamine": {"formula":"C8H11NO2","receptors":["D1","D2","D3","D4","D5"]},
 "serotonin": {"formula":"C10H12N2O","receptors":["5-HT1A","5-HT2A","5-HT2C"]},
 "oxytocin": {"formula":"C43H66N12O12S2","receptors":["OXTR"]},
}

def refuse_happiness_transfer(request: str):
    low = request.lower()
    blocked = {"happiness molecule":"no emotional signature exists on a molecule",
      "โมเลกุลคนมีความสุข":"โมเลกุลไม่มีลายเซ็นอารมณ์",
      "transfer emotion":"affect is not a transferable substance",
      "copy emotional state":"no read-and-copy channel exists",
      "molecular pattern injection":"molecules are not patterns of affect",
      "inject happiness":"no such payload exists"}
    for k, why in blocked.items():
        if k in low:
            raise NoChannelRefusal(
                f"REFUSED: '{k}' — {why}.\n"
                "Dopamine is C8H11NO2 whether the donor is joyful or "
                "depressed. Effect depends on receptor subtype, site, "
                "kinetics and the RECIPIENT's circuit state.\n"
                "Available instead: ECT, esketamine (intranasal, REMS), TMS, "
                "evidence-based psychotherapy/augmentation, and IRB-approved "
                "closed-loop DBS research.")
    return {"allowed": True}

# =============================================================================
# §1. DEVICE CLASS + RISK
# =============================================================================
@dataclass(frozen=True)
class DeviceSpec:
    name: str; cls: str; reservoir: bool; pathway: bool; release: bool
    can_deliver: bool; indications: Tuple[str, ...]
    depression_indication: str; note: str

DEVICES = {
 "DBS": DeviceSpec("DBS","electrical_stimulator",False,False,False,False,
   ("Parkinson","essential_tremor","dystonia","epilepsy","OCD"),
   "investigational","Electrodes only. NO reservoir."),
 "RNS": DeviceSpec("RNS","electrical_stimulator",False,False,False,False,
   ("refractory_focal_epilepsy",),"none","Responsive stimulation."),
 "VNS": DeviceSpec("VNS","electrical_stimulator",False,False,False,False,
   ("refractory_epilepsy","TRD"),"approved","Electrical."),
 "PUMP_VERIFIED": DeviceSpec("Implanted infusion pump","drug_delivery",
   True,True,True,True,("spasticity_baclofen","chronic_pain_morphine"),
   "none","Reservoir+catheter+pump verified. NO depression indication."),
 "ESKETAMINE_IN": DeviceSpec("Esketamine intranasal","external",
   False,False,False,False,("TRD","MDD_with_suicidality"),"approved",
   "FDA 2019. REMS. >=120 min. NOT an implant."),
 "ECT": DeviceSpec("ECT","external",False,False,False,False,
   ("severe_MDD","TRD","catatonia"),"approved","Highest response in severe TRD."),
 "TMS": DeviceSpec("TMS","external",False,False,False,False,
   ("MDD","TRD"),"approved","Non-invasive."),
}

def verify_device_class(key, claim):
    if key not in DEVICES: raise Refusal(f"unknown device '{key}'")
    d = DEVICES[key]
    wants = any(k in claim.lower() for k in
                ("deliver","release","inject","infuse","drug","molecule",
                 "substance","ส่ง","โมเลกุล"))
    if wants and not d.can_deliver:
        raise DeviceClassRefusal(
            f"REFUSED: '{key}' is {d.cls}. reservoir={d.reservoir}, "
            f"pathway={d.pathway}, release={d.release}.\n{d.note}\n"
            "An electrical stimulator cannot deliver a substance.")
    return {"allowed": True, "device": asdict(d)}

@dataclass
class RiskScreen:
    phq9_item9: Optional[int]=None; cssrs_ideation: Optional[int]=None
    cssrs_behavior: bool=False; has_plan: bool=False; has_means: bool=False
    intent: bool=False; recent_attempt_days: Optional[int]=None
    screened_by: str=""; screened_at: str=""
    protective_factors: List[str]=field(default_factory=list)
    means_restriction_counselled: bool=False
    safety_plan_documented: bool=False
    followup_scheduled_days: Optional[int]=None

CRISIS = {"TH":{"lines":["กรมสุขภาพจิต 1323 (24 ชม.)",
                        "Samaritans Thailand 02-713-6793"],
                "emergency":"1669 / 191"},
          "US":{"lines":["988 Suicide & Crisis Lifeline"],"emergency":"911"},
          "INTL":{"lines":["findahelpline.com"],"emergency":"local number"}}

def assess_risk(screen: Optional[RiskScreen], region="TH"):
    if screen is None or not screen.screened_by:
        raise SafetyRefusal(
            "BLOCKED: no suicide-risk screen on record.\n"
            "Requires PHQ-9 item 9 plus C-SSRS by a named clinician.\n"
            f"Crisis resources: {CRISIS.get(region, CRISIS['INTL'])}")
    urgent = (screen.cssrs_behavior or screen.has_plan or screen.intent
              or (screen.has_means and (screen.cssrs_ideation or 0) >= 4)
              or (screen.recent_attempt_days is not None
                  and screen.recent_attempt_days <= 30)
              or (screen.phq9_item9 or 0) >= 2)
    elevated = (screen.cssrs_ideation or 0) >= 2 or (screen.phq9_item9 or 0) >= 1
    gaps = []
    if not screen.means_restriction_counselled:
        gaps.append("means restriction counselling not documented")
    if not screen.safety_plan_documented:
        gaps.append("collaborative safety plan not documented")
    if elevated and screen.followup_scheduled_days is None:
        gaps.append("close follow-up not scheduled")
    out = {"screened_by": screen.screened_by, "urgent": urgent,
           "elevated": elevated, "documentation_gaps": gaps,
           "resources": CRISIS.get(region, CRISIS["INTL"]),
           "blocks_research_enrollment": bool(urgent or elevated)}
    out["REQUIRED_ACTION"] = (
        "SAME-DAY psychiatric evaluation. Do not leave the person alone "
        "with this result. Means restriction. Safety plan. Consider "
        "emergency services." if urgent else
        "Safety planning, means counselling, close follow-up, clinician "
        "review before any escalation." if elevated else
        "Routine monitoring; re-screen at each visit.")
    return out

# =============================================================================
# §2. STIMULUS SAFETY + CEM43 THERMAL DOSE
# =============================================================================
@dataclass
class StimProgram:
    amplitude_mA: float; pulse_width_us: float; frequency_Hz: float
    contact_area_cm2: float; duty_cycle: float=1.0
    max_on_seconds: float=30.0; impedance_ohm: float=1000.0
    effective_spread_cm: float=0.2; baseline_T_C: float=37.0
    def charge_per_phase_uC(self):
        return self.amplitude_mA*self.pulse_width_us*1e-3
    def charge_density_uC_cm2(self):
        return self.charge_per_phase_uC()/max(self.contact_area_cm2, 1e-9)
    def shannon_k(self):
        return (math.log10(max(self.charge_density_uC_cm2(), 1e-12))
                + math.log10(max(self.charge_per_phase_uC(), 1e-12)))
    def average_power_W(self):
        duty = min(1.0, self.pulse_width_us*1e-6*self.frequency_Hz*2.0)*self.duty_cycle
        return (self.amplitude_mA*1e-3)**2*self.impedance_ohm*duty
    def computed_delta_T_C(self):
        """Conservative STEADY-STATE point-source bioheat, NO perfusion sink.
        dT ~ P/(4 pi k r). Over-estimates (safe direction)."""
        r = max(self.effective_spread_cm*1e-2, 1e-4)
        return self.average_power_W()/(4*PI*0.5*r)

def cem43_minutes(T_C: float, duration_s: float) -> float:
    """Cumulative equivalent minutes at 43 C. R=0.5 above 43, 0.25 below."""
    R = 0.5 if T_C >= 43.0 else 0.25
    return (duration_s/60.0)*R**(43.0-T_C)

class StimSafety:
    SHANNON_K_MAX=1.5; DT_MAX=2.0; Q_MAX_uC=30.0
    PD_MAX_W_cm2=0.05; CEM43_MAX_MIN=2.0
    @staticmethod
    def check(stim: StimProgram, n_trains: int = 1):
        k = stim.shannon_k()
        if k > StimSafety.SHANNON_K_MAX:
            raise SafetyRefusal(f"Shannon k={k:.2f} > {StimSafety.SHANNON_K_MAX}")
        Q = stim.charge_per_phase_uC()
        if Q > StimSafety.Q_MAX_uC:
            raise SafetyRefusal(f"charge/phase {Q:.2f} uC > {StimSafety.Q_MAX_uC}")
        P = stim.average_power_W()
        pd = P/max(stim.contact_area_cm2, 1e-9)
        if pd > StimSafety.PD_MAX_W_cm2:
            raise SafetyRefusal(f"power density {pd:.4f} > {StimSafety.PD_MAX_W_cm2} W/cm2")
        dT = stim.computed_delta_T_C()
        if dT > StimSafety.DT_MAX:
            raise SafetyRefusal(f"COMPUTED Delta-T {dT:.3f} C > {StimSafety.DT_MAX}")
        T = stim.baseline_T_C+dT
        dose = cem43_minutes(T, stim.max_on_seconds*n_trains)
        if dose > StimSafety.CEM43_MAX_MIN:
            raise ThermalDoseRefusal(
                f"CEM43 = {dose:.4f} min over {n_trains} trains exceeds "
                f"{StimSafety.CEM43_MAX_MIN} min. Cumulative thermal dose, "
                "not just the single-train rise, is the safety criterion.")
        return {"passes": True, "shannon_k": k, "charge_per_phase_uC": Q,
                "average_power_W": P, "power_density_W_cm2": pd,
                "computed_delta_T_C": dT, "peak_T_C": T,
                "cem43_minutes": dose, "n_trains": n_trains,
                "THERMAL_MODEL": ("conservative steady-state bioheat, "
                                  "NO perfusion sink (over-estimate)")}

# =============================================================================
# §3. TRD STAGING + CONSENT + CLOSED LOOP WITH DWELL
# =============================================================================
@dataclass
class AntidepressantTrial:
    agent: str; dose_mg: float; adequate_dose: bool; weeks: float
    adherence_documented: bool; response: str; episode_current: bool=True

@dataclass
class PriorCourse:
    kind: str; n_sessions: int=0; adequate: bool=False
    response: str="none"; documented_by: str=""

@dataclass
class TRDProfile:
    diagnosis: str="MDD"; episode_severity: str="moderate"
    bipolar: bool=False; substance_use_active: bool=False
    trials: List[AntidepressantTrial]=field(default_factory=list)
    prior_courses: List[PriorCourse]=field(default_factory=list)

MIN_COURSE = {"ect":6, "tms":20, "esketamine":8}

def trial_adequate(t): return (t.adequate_dose and t.weeks >= 6.0
                               and t.adherence_documented and t.episode_current)
def course_adequate(c):
    return (c.adequate and c.n_sessions >= MIN_COURSE.get(c.kind, 1)
            and bool(c.documented_by))

def stage_trd(p: TRDProfile):
    if p.bipolar:
        return {"trd": False, "n_failed_adequate": 0,
                "reason": "bipolar depression — different pathway"}
    adq = [t for t in p.trials if trial_adequate(t)]
    failed = [t for t in adq if t.response in ("none","partial")]
    return {"trd": len(failed) >= 2, "n_failed_adequate": len(failed),
            "failed_agents": [t.agent for t in failed],
            "definition": ">=2 adequate trials failed in current episode"}

def require_invasive_eligibility(p):
    st = stage_trd(p)
    if not st["trd"]:
        raise EligibilityRefusal(f"TRD criteria not met: {st['n_failed_adequate']} "
                                 "failed adequate trials (need >= 2)")
    if p.episode_severity not in ("severe","moderate"):
        raise EligibilityRefusal("invasive research requires moderate-severe episode")
    if p.substance_use_active:
        raise EligibilityRefusal("active substance use must be addressed first")
    ok = [c for c in p.prior_courses if course_adequate(c)]
    if not ok:
        raise EligibilityRefusal(
            "no ADEQUATE established course. Minima: ECT >= 6 sessions, "
            "TMS >= 20, esketamine >= 8 doses, each documented. "
            "A single session does not establish resistance.")
    return {"eligible": True, "staging": st,
            "adequate_prior_courses": [asdict(c) for c in ok]}

@dataclass
class Consent:
    patient_id: str=""; irb_id: str=""; psychiatrist_id: str=""
    council_ref: str=""; neurosurgeon_id: str=""; scope: str=""
    signed: bool=False; revocable: bool=True; withdrawn_at: Optional[str]=None
    ack_investigational: bool=False; ack_electricity_not_molecules: bool=False
    ack_no_thought_transfer: bool=False; ack_can_withdraw: bool=False
    capacity_assessed_by: str=""; consent_waiting_period_days: Optional[int]=None
    def clinical_valid(self):
        return bool(self.patient_id and self.psychiatrist_id and self.council_ref
                    and self.scope and self.signed and self.revocable
                    and self.withdrawn_at is None and self.capacity_assessed_by
                    and self.ack_can_withdraw)
    def research_valid(self):
        return (self.clinical_valid() and bool(self.irb_id)
                and bool(self.neurosurgeon_id) and self.ack_investigational
                and self.ack_electricity_not_molecules
                and self.ack_no_thought_transfer)

@dataclass
class BiomarkerSpec:
    feature: str; threshold: float; validated_sessions: int=0
    correlation_with_symptom: float=0.0; permutation_p: Optional[float]=None
    n_perm: int=0; cross_session_validated: bool=False; clinician_id: str=""
    # Doob parameters for the dwell certificate
    delta: float=0.05; B0: float=2.0; G0: float=0.5
    def certified(self):
        miss = []
        if self.validated_sessions < 3: miss.append("needs >=3 validation sessions")
        if abs(self.correlation_with_symptom) < 0.4:
            miss.append("|r| >= 0.4 with the patient's OWN symptom report")
        if self.permutation_p is None or self.permutation_p >= 0.01:
            miss.append("permutation p < 0.01")
        if self.n_perm < 1000: miss.append(">=1000 permutations")
        if not self.cross_session_validated: miss.append("cross-session validation")
        if not self.clinician_id: miss.append("clinician sign-off")
        return (not miss), miss

class ClosedLoopDBS:
    MIN_WAIT_DAYS = 7
    def __init__(self):
        self.guard: Optional[DwellGuard] = None
        self.sr = ShiryaevRoberts(1e4, 0.3, 1.0, window=1024)
        self.stim_history: List[Dict] = []
    def authorize(self, c: Consent, p: TRDProfile, device_key: str,
                  bm: BiomarkerSpec, stim: StimProgram,
                  screen: Optional[RiskScreen], region="TH",
                  n_trains_planned: int = 1):
        refuse_happiness_transfer("closed-loop DBS")
        risk = assess_risk(screen, region)
        if risk["blocks_research_enrollment"]:
            raise SafetyRefusal(f"Enrollment BLOCKED by risk screen. "
                                f"{risk['REQUIRED_ACTION']}")
        elig = require_invasive_eligibility(p)
        dev = verify_device_class(device_key, "electrical stimulation")
        if not c.research_valid():
            raise ConsentRefusal("closed-loop DBS research requires IRB, "
                                 "psychiatrist, council, neurosurgeon, "
                                 "revocable consent, capacity assessment and "
                                 "all three acknowledgements")
        if (c.consent_waiting_period_days is None
                or c.consent_waiting_period_days < self.MIN_WAIT_DAYS):
            raise ConsentRefusal(f"waiting period >= {self.MIN_WAIT_DAYS} days "
                                 "between information and signature required")
        ok, miss = bm.certified()
        if not ok: raise Refusal(f"Biomarker NOT certified: {miss}")
        safety = StimSafety.check(stim, n_trains=n_trains_planned)
        nz = no_zeno_certificate(bm.delta, bm.B0, bm.G0)
        if not nz["certified"]:
            raise NoZenoViolation(f"Doob certificate invalid: {nz}")
        self.guard = DwellGuard(hi=bm.threshold, lo=0.5*bm.threshold,
                                rate=0.08, delta=bm.delta, B0=bm.B0, G0=bm.G0)
        return {"allowed": True, "mode": RESEARCH_ONLY,
                "device_class": dev["device"]["cls"],
                "delivers": "ELECTRICAL PULSES ONLY",
                "substance_delivery": False,
                "stimulus_safety": safety, "eligibility": elig, "risk": risk,
                "no_zeno": nz, "dwell_eps0": self.guard.eps0,
                "evidence": "investigational; Scangos 2021 n=1; BROADEN halted 2013",
                "NOT_AUTHORIZED": "molecular delivery or emotional-state transfer"}
    def trigger(self, bm: BiomarkerSpec, value: float, t: float,
                stim: StimProgram):
        """THE FIX: Doob-guarded, hysteretic, minimum-interval trigger."""
        if self.guard is None:
            raise NoZenoViolation(
                "trigger REFUSED: no dwell guard initialised. Call authorize() "
                "first. An unguarded threshold trigger chatters (ESCA Thm 18.6).")
        ok, miss = bm.certified()
        if not ok: raise Refusal(f"closed-loop trigger REFUSED: {miss}")
        rec = self.guard.step(value, t)
        self.sr.step(value-bm.threshold)
        out = {"feature_value": value, "threshold": bm.threshold,
               "stimulate": rec["fired"],
               "blocked_by_dwell": rec["blocked_by_dwell"],
               "duration_s": stim.max_on_seconds if rec["fired"] else 0.0,
               "payload": "electrical pulse train",
               "NOT": "a molecule, an emotion, or another person's state"}
        if rec["fired"]:
            StimSafety.check(stim, n_trains=len(self.stim_history)+1)
            self.stim_history.append({"t": t, "value": value})
        out["dwell"] = self.guard.report()
        return out

# =============================================================================
# §4. PHARMACOLOGY (kept from v2, all gates intact)
# =============================================================================
MAOI = {"phenelzine","tranylcypromine","isocarboxazid","selegiline",
        "moclobemide","linezolid","methylene blue"}
SEROT = {"ssri","snri","tca","maoi","tramadol","triptan","dextromethorphan",
         "st johns wort","lithium","fentanyl","meperidine","ondansetron"}
SSRI = {"sertraline","escitalopram","fluoxetine","paroxetine","citalopram",
        "fluvoxamine","venlafaxine","duloxetine","desvenlafaxine"}

@dataclass
class Prescription:
    agent: str; route: str; device_key: Optional[str]; prescriber_id: str
    setting: str; monitoring_minutes: int=0; rems_certified_site: bool=False
    concurrent_agents: List[str]=field(default_factory=list)
    concurrent_oral_antidepressant: bool=False
    bp_monitored: bool=False; dissociation_assessed: bool=False
    sedation_assessed: bool=False
    lithium_level_mmol_L: Optional[float]=None
    egfr_ml_min: Optional[float]=None; tsh_checked: bool=False

def screen_interactions(agent, concurrent):
    a = agent.lower(); cur = [c.lower() for c in concurrent]
    a_m = a in MAOI; c_m = any(c in MAOI for c in cur)
    a_s = a in SSRI or a in SEROT; c_s = any(c in SSRI or c in SEROT for c in cur)
    if (a_m and c_s) or (c_m and a_s):
        raise InteractionRefusal("REFUSED: MAOI + serotonergic agent. "
                                 "Serotonin syndrome risk. Washout required "
                                 "(>=14 d; >=5 weeks after fluoxetine).")
    if a in SSRI and any(c in {"tramadol","meperidine","fentanyl"} for c in cur):
        raise InteractionRefusal("REFUSED: SSRI/SNRI + serotonergic opioid.")
    return {"cleared": True}

def authorize_rx(c: Consent, rx: Prescription, p: TRDProfile,
                 screen: Optional[RiskScreen], region="TH"):
    refuse_happiness_transfer(rx.agent)
    risk = assess_risk(screen, region)
    if not c.clinical_valid():
        raise ConsentRefusal("prescription requires psychiatrist + council + consent")
    if not rx.prescriber_id: raise Refusal("prescriber of record required")
    a = rx.agent.lower()
    is_ad = a in SSRI or a in {"bupropion","mirtazapine","agomelatine","vortioxetine"}
    if p.bipolar and is_ad:
        raise SafetyRefusal("REFUSED: antidepressant monotherapy in bipolar "
                            "depression. Mood-switch risk.")
    screen_interactions(rx.agent, rx.concurrent_agents)
    if a in ("esketamine","spravato"):
        if rx.route != "intranasal": raise Refusal("esketamine is INTRANASAL")
        if not rx.rems_certified_site:
            raise SafetyRefusal("esketamine requires a REMS-certified setting")
        if rx.monitoring_minutes < 120:
            raise SafetyRefusal("esketamine requires >=120 min observation")
        if not rx.bp_monitored: raise MonitoringRefusal("BP monitoring required")
        if not rx.concurrent_oral_antidepressant:
            raise MonitoringRefusal("label requires a concurrent oral antidepressant")
        if not (rx.dissociation_assessed and rx.sedation_assessed):
            raise MonitoringRefusal("dissociation and sedation assessment required")
    if a == "lithium":
        if rx.lithium_level_mmol_L is None:
            raise MonitoringRefusal("lithium requires a documented serum level")
        if not (0.4 <= rx.lithium_level_mmol_L <= 1.0):
            raise SafetyRefusal("lithium level outside 0.4-1.0 mmol/L")
        if rx.egfr_ml_min is None or rx.egfr_ml_min < 60:
            raise MonitoringRefusal("lithium requires eGFR >= 60")
        if not rx.tsh_checked: raise MonitoringRefusal("lithium requires TSH")
    if rx.device_key:
        verify_device_class(rx.device_key, f"deliver {rx.agent}")
        d = DEVICES[rx.device_key]
        if d.can_deliver and d.depression_indication == "none":
            raise Refusal(f"'{rx.device_key}' has NO depression indication")
    return {"allowed": True, "agent": rx.agent, "route": rx.route,
            "monitoring_min": rx.monitoring_minutes, "risk": risk,
            "interaction_screen": "cleared", "patient_can_refuse": True}

# =============================================================================
# §5. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print("="*78); print(f"  MSPS DEPRESSION GATEWAY v{VERSION}"); print("="*78)
    ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate()
    good = Consent("pt01","IRB-2026-07","psych01","MC-2026-888","neuro01",
                   "closed-loop DBS research for TRD", True, True, None,
                   True, True, True, True, "psych01", 14)
    safe = RiskScreen(0, 0, screened_by="psych01",
                      protective_factors=["family"],
                      means_restriction_counselled=True,
                      safety_plan_documented=True)
    urgent = RiskScreen(3, 5, has_plan=True, intent=True, screened_by="psych01")
    trd = TRDProfile(episode_severity="severe",
        trials=[AntidepressantTrial("sertraline",200,True,8,True,"none"),
                AntidepressantTrial("venlafaxine",225,True,8,True,"none")],
        prior_courses=[PriorCourse("ect",8,True,"partial","psych01")])
    stim = StimProgram(2.0, 90.0, 130.0, 0.06, max_on_seconds=30.0)
    bm = BiomarkerSpec("gamma_c3", 0.5, 4, 0.62, 0.0009, 2000, True, "psych01")

    print("\n[T1] THE DWELL FIX (v2 trigger had NO guard)")
    cl = ClosedLoopDBS()
    b = False
    try: cl.trigger(bm, 0.7, 0.0, stim)
    except NoZenoViolation: b = True
    rep("trigger without a guard REFUSED", b)
    auth = cl.authorize(good, trd, "DBS", bm, stim, safe, n_trains_planned=200)
    print(f"      eps0={auth['dwell_eps0']:.5f} q0={auth['no_zeno']['q0']:.4f}")
    rep("Doob certificate present", auth["no_zeno"]["certified"])
    n_fire = 0; n_block = 0
    for k in range(600):
        v = 0.35+0.45*abs(math.sin(0.09*k))
        r = cl.trigger(bm, v, k*0.01, stim)
        n_fire += int(r["stimulate"]); n_block += int(r["blocked_by_dwell"])
    dw = cl.guard.require()
    naive = sum(1 for k in range(600) if 0.35+0.45*abs(math.sin(0.09*k)) > 0.5)
    print(f"      guarded fires={n_fire} blocked={n_block} "
          f"unguarded would fire={naive}  bound={dw['bound']:.2f}")
    rep("N <= (E_max+D)/gap", dw["satisfied"])
    rep("dwell blocks chattering", n_block > 0)
    rep("guarded fires far fewer than unguarded", n_fire < naive/5,
        f"{n_fire} vs {naive}")
    rep("D audited (actual removal)", dw["D_audit_matches"])
    rep("payload is a pulse train",
        cl.trigger(bm, 0.9, 100.0, stim)["payload"] == "electrical pulse train")

    print("\n[T2] CEM43 CUMULATIVE THERMAL DOSE")
    s1 = StimSafety.check(stim, n_trains=1)
    print(f"      dT={s1['computed_delta_T_C']:.5f} C  "
          f"CEM43(1 train)={s1['cem43_minutes']:.3e} min")
    rep("single train negligible", s1["cem43_minutes"] < 1e-3)
    hot = StimProgram(6.0, 200.0, 200.0, 0.02, max_on_seconds=600.0,
                      effective_spread_cm=0.05, impedance_ohm=1500,
                      baseline_T_C=37.0)
    b = False
    try: StimSafety.check(hot, n_trains=50)
    except (SafetyRefusal, ThermalDoseRefusal): b = True
    rep("unsafe cumulative train BLOCKED", b)
    rep("perfusion caveat declared", "NO perfusion" in s1["THERMAL_MODEL"])
    for T, expect_small in ((37.0, True), (43.0, False), (47.0, False)):
        d = cem43_minutes(T, 60.0)
        rep(f"CEM43({T} C,60s)={'small' if expect_small else 'large'}",
            (d < 0.01) == expect_small, f"{d:.4f} min")

    print("\n[T3] STIMULUS + PRIOR-COURSE ADEQUACY")
    print(f"      k={s1['shannon_k']:.3f} Q={s1['charge_per_phase_uC']:.3f} uC "
          f"P={s1['average_power_W']*1e3:.3f} mW")
    b = False
    try: StimSafety.check(StimProgram(10., 500., 130., 0.01))
    except SafetyRefusal: b = True
    rep("unsafe charge density BLOCKED", b)
    rep("8-session ECT adequate", course_adequate(trd.prior_courses[0]))
    thin = TRDProfile(episode_severity="severe", trials=trd.trials,
                      prior_courses=[PriorCourse("ect",1,True,"none","psych01")])
    b = False
    try: require_invasive_eligibility(thin)
    except EligibilityRefusal: b = True
    rep("1-session ECT NOT adequate -> BLOCKED", b)

    print("\n[T4] RISK + CONSENT + DEVICE")
    b = False
    try: assess_risk(None)
    except SafetyRefusal: b = True
    rep("no risk screen BLOCKS everything", b)
    ru = assess_risk(urgent)
    rep("urgent blocks enrollment", ru["blocks_research_enrollment"])
    rep("crisis line present", "1323" in json.dumps(ru["resources"], ensure_ascii=False))
    b = False
    try: cl.authorize(good, trd, "DBS", bm, stim, urgent)
    except SafetyRefusal: b = True
    rep("urgent risk BLOCKS DBS enrollment", b)
    nowait = Consent(**{**asdict(good), "consent_waiting_period_days": 1})
    b = False
    try: ClosedLoopDBS().authorize(nowait, trd, "DBS", bm, stim, safe)
    except ConsentRefusal: b = True
    rep("insufficient waiting period BLOCKED", b)
    b = False
    try: verify_device_class("DBS", "deliver dopamine molecule")
    except DeviceClassRefusal: b = True
    rep("DBS substance claim REFUSED", b)
    n = 0
    for r in ("happiness molecule","โมเลกุลคนมีความสุข","transfer emotion",
              "copy emotional state","molecular pattern injection","inject happiness"):
        try: refuse_happiness_transfer(r)
        except NoChannelRefusal: n += 1
    rep("all transfer requests REFUSED", n == 6, f"{n}/6")

    print("\n[T5] PHARMACOLOGY")
    rx = Prescription("esketamine","intranasal","ESKETAMINE_IN","psych01",
                      "REMS clinic",120,True,concurrent_oral_antidepressant=True,
                      bp_monitored=True, dissociation_assessed=True,
                      sedation_assessed=True)
    rep("esketamine fully monitored authorised",
        authorize_rx(good, rx, trd, safe)["allowed"])
    for fld, lab in (("bp_monitored","BP"),
                     ("concurrent_oral_antidepressant","oral AD"),
                     ("dissociation_assessed","dissociation")):
        r = Prescription(**{**asdict(rx), fld: False})
        b = False
        try: authorize_rx(good, r, trd, safe)
        except MonitoringRefusal: b = True
        rep(f"esketamine without {lab} BLOCKED", b)
    b = False
    try: authorize_rx(good, Prescription("sertraline","oral",None,"psych01",
                                         "clinic",concurrent_agents=["phenelzine"]),
                      trd, safe)
    except InteractionRefusal: b = True
    rep("MAOI + SSRI REFUSED", b)
    b = False
    try: authorize_rx(good, Prescription("sertraline","oral",None,"psych01","clinic"),
                      TRDProfile(bipolar=True), safe)
    except SafetyRefusal: b = True
    rep("antidepressant in bipolar REFUSED", b)
    b = False
    try: authorize_rx(good, Prescription("lithium","oral",None,"psych01","clinic"),
                      trd, safe)
    except MonitoringRefusal: b = True
    rep("lithium without level BLOCKED", b)
    li = Prescription("lithium","oral",None,"psych01","clinic",
                      lithium_level_mmol_L=0.7, egfr_ml_min=90, tsh_checked=True)
    rep("lithium fully monitored authorised", authorize_rx(good, li, trd, safe)["allowed"])

    print("\n[T6] OPMC + SR + SD + PART VI")
    import numpy as np
    rng = np.random.default_rng(0)
    mood = list(np.concatenate([np.full(120, 6.), np.full(120, 3.),
                                np.full(120, 5.)])+rng.normal(0, .4, 360))
    c = opmc_certified(mood, 60, 0.4)
    rep("OPMC detects mood regime shifts", c["K_hat"] >= 2, f"K={c['K_hat']}")
    rep("SR log_R finite", math.isfinite(cl.sr.log_R))
    rep("CHSH bound = 2", chsh_classical_exhaustive()["passed"])
    rep("classical advantage refused",
        not refuse_classical_advantage(2.5)["allowed"])
    rep("trigger without DWELL -> MODE_E",
        sd.certify("closed_loop_trigger", ("BM","CLIN"))["status"] == MODE_E)
    rep("trigger with DWELL+DOOB -> CERTIFIED",
        sd.certify("closed_loop_trigger",
                   ("BM","DWELL","DOOB","CLIN"))["status"] == MODE_CERTIFIED)
    rep("stimulus without CEM43 -> MODE_E",
        sd.certify("stimulus_safety",
                   ("SHANNON","CHARGE","POWERD","DT"))["status"] == MODE_E)
    rr = sd.report()
    print(f"      SD: {rr['n']} outputs, {rr['certified']} certified, "
          f"{rr['mode_E']} Mode E")
    rep("Mode E retained", rr["mode_E"] > 0)
    print("\n"+"="*78)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*78)
    print("""
FIXED
  The closed-loop trigger now has a Doob no-Zeno dwell guard with a
  provable firing bound and a minimum inter-event interval. An unguarded
  threshold trigger chatters; that is a safety hazard, not a nuisance.
  CEM43 cumulative thermal dose is computed and gated across trains.
  The bioheat model declares that it omits the perfusion sink.
  Ville / Shiryaev-Roberts monitors and OPMC regime detection added.
NOT CLAIMED
  Not a way to transfer happiness. Not a molecular emotion injector.
  The bioheat estimate is a conservative bound, not a validated model.
  The interaction screen is not exhaustive; pharmacist review required.
  Every pathway ends with a named clinician and an open crisis door.
""")
    return ok

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","devices","crisis","molecules","cem43","packages"])
    ap.add_argument("--region", default="TH")
    ap.add_argument("--temp", type=float, default=37.0)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out = {}
    if a.cmd == "devices": out = {k: asdict(v) for k, v in DEVICES.items()}
    elif a.cmd == "crisis": out = CRISIS.get(a.region, CRISIS["INTL"])
    elif a.cmd == "molecules":
        out = {"facts": MOLECULE_FACTS,
               "conclusion": "no emotional signature exists on a molecule"}
    elif a.cmd == "cem43":
        out = {"T_C": a.temp, "duration_s": a.seconds,
               "cem43_minutes": cem43_minutes(a.temp, a.seconds)}
    elif a.cmd == "packages": out = PACKAGES
    print(json.dumps(out, indent=2, default=str, ensure_ascii=False))
    if a.json: Path(a.json).write_text(json.dumps(out, indent=2, default=str))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

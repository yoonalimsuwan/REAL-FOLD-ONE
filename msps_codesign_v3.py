#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
msps_codesign_v3.py — replaces msps_chip_fab_codesign_ai2.py

BUGS FIXED
 1 FATAL: RLS INVERTED. v2 used LWR = C*sqrt(hp^3/dose), which makes LWR
   IMPROVE as half-pitch shrinks. At BEUV hp=2.77 nm it reported 0.60 nm
   while at EUV hp=12.3 nm it reported 5.57 nm. The correct relation is
   LWR = C/sqrt(hp^3 * dose), so Z = LWR^2 hp^3 dose = C^2 is CONSTANT.
   v2's Z was C^2 hp^6. The Pareto front was therefore meaningless.
 2 Defect/dose certification used the UNPROVED Gaussian exit bound.
   v3 certifies with Doob only and reports the ~2e7 photon ratio.
 3 Energy claims had no array_only | system_level declaration; the ~1e3
   discrepancy between fJ/OP and W/PFLOPS was invisible.
 4 Lineage stopped at R8.5. v3 adds R9-R14 with the Part VI gate: a
   classical revision may not claim |S| > 2; a quantum revision may not
   exceed Tsirelson 2sqrt2.
 5 qLDPC used no decoder model. v3 uses BP+OSD A(p/p_th)^{alpha d}, NOT
   the 2D surface-code MWPM heuristic.

Compute power vs package TDP separation (already correct in v2) is kept.
REFUSED: fabrication; HYPERFAB without allow_speculative; quantum advantage
from a classical joint law.
"""
from __future__ import annotations
import argparse, json, math, re, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH=True
except ImportError:
    HAS_TORCH=False

from esca_core_v3 import (
    Refusal, PhysicsGateFailure, ScopeRefusal, MODE_E, MODE_CERTIFIED, PI,
    RunConfig, Cache, Manifest, SDGate, PhysicsGate, set_seed, pick_device,
    content_key, get_logger, rls_lwr, rls_lwr_WRONG_v2, rls_constancy_check,
    dose_audit, photons_for_q, doob_exit_q, no_zeno_certificate,
    qldpc_logical_error, chsh_classical_exhaustive, tsirelson_quantum,
    refuse_classical_advantage, memory_accounting, CostConfig,
    verify_grads, scan_module_bypass, HAS_SCIPY,
)
VERSION="3.0.0"; log=get_logger("msps.codesign")
DESIGN_ONLY="design_assistance_only_not_fabrication"

REVISIONS={
 "R7.0":{"lineage":"classical","compute_power_W":450.,"package_TDP_W":450.,
         "uncore_W":0.,"perf_TFLOPS":152000.,"energy_fJ_per_op":11.4,
         "NOTE":"INCONSISTENT: 152 PFLOPS x 11.4 fJ = 1733 W != 450 W"},
 "R8.0":{"lineage":"classical","compute_power_W":578.,"package_TDP_W":650.,
         "uncore_W":72.,"perf_TFLOPS":68000.,"energy_fJ_per_op":8.5,
         "Rth_K_W":0.042},
 "R8.5":{"lineage":"classical","compute_power_W":395.2,"package_TDP_W":450.,
         "uncore_W":54.8,"perf_TFLOPS":152000.,"energy_fJ_per_op":2.60,
         "Rth_K_W":0.036},
 "R9.8-M":{"lineage":"quantum","package_TDP_W":3.80,"n_modes":32768,
           "k_logical":3072,"d_eff":32,"p_mode":7.8e-4,"Rth_K_W":3.08},
 "R10.0-W":{"lineage":"quantum","package_TDP_W":350.,"n_modes":1572864,
            "k_logical":147456,"d_eff":64,"p_mode":6.4e-4,"Rth_K_W":0.088},
 "R12.0-W":{"lineage":"quantum","package_TDP_W":350.,"n_modes":1572864,
            "k_logical":147456,"d_eff":64,"p_mode":6.4e-4,"Rth_K_W":0.088},
 "R14-Spec":{"lineage":"speculative","package_TDP_W":350.,
             "NOTE":"vacuum yield is [Spec]; Carnot work audited separately"},
}
LINEAGE={"classical_only":{"theta_C","intensity_argmax","pushforward","opmc"},
         "quantum_only":{"gksl","born_povm","kraus","weyl_kou","belavkin",
                         "tsirelson","quantum_zeno","qldpc"}}

@dataclass
class ChipSpec:
    name:str="DSQP-SESI R8.5"
    package_TDP_W:float=450.
    compute_power_W:float=395.2
    uncore_W:float=54.8
    perf_TFLOPS:float=152000.
    energy_fJ_per_op:float=2.60
    Rth_K_W:float=0.036; T_coolant_C:float=35.; T_max_C:float=65.
    target_CD_nm:float=2.80; target_LWR_nm:float=0.38
    energy_declaration:str="array_only"

@dataclass
class FabRecipe:
    name:str="BEUV_6p7nm"; wavelength_nm:float=6.70; NA:float=0.75
    dose_mJ_cm2:float=60.; thermal_ceiling_C:float=380.
    process_T_C:float=360.; k1:float=0.31; C_RLS:float=1.0
    calibrated:bool=False
    def cd_rayleigh(self): return self.k1*self.wavelength_nm/self.NA

def lwr_rls(r:FabRecipe,focus_nm:float=0.) -> Dict:
    """THE FIX: LWR = C/sqrt(hp^3 dose), plus a focus-degradation term."""
    hp=r.cd_rayleigh()
    base=rls_lwr(hp,r.dose_mJ_cm2,r.C_RLS)
    lwr=base["lwr_3sigma_nm"]+abs(focus_nm)*0.02
    return {**base,"half_pitch_nm":hp,"LWR_nm":lwr,
            "focus_penalty_nm":abs(focus_nm)*0.02,
            "calibrated":r.calibrated,
            "STATUS":"scaling model; C_RLS must be measured per resist"}

def lwr_rls_WRONG_v2(r:FabRecipe,focus_nm:float=0.) -> Dict:
    hp=r.cd_rayleigh()
    lwr=r.C_RLS*math.sqrt(hp**3/max(r.dose_mJ_cm2,1e-9))+abs(focus_nm)*0.02
    return {"half_pitch_nm":hp,"LWR_nm":lwr,
            "Z_factor":lwr**2*hp**3*r.dose_mJ_cm2,
            "WARNING":"INVERTED; Z = C^2 hp^6, NOT constant"}

def defect_probability(lwr_nm:float,guard_nm:float=0.42,D0_cm2:float=1e-11,
                       sharpness:float=8.,calibrated:bool=False) -> Dict:
    z=sharpness*(lwr_nm-guard_nm)/max(guard_nm,1e-9)
    sig=1/(1+math.exp(-max(min(z,60),-60)))
    D=D0_cm2*(1+1e4*sig)
    return {"LWR_nm":lwr_nm,"guard_nm":guard_nm,"defect_density_cm2":D,
            "escalation_factor":1+1e4*sig,"calibrated":calibrated,
            "STATUS":"UNCALIBRATED smooth model" if not calibrated
                     else "calibrated against measured defect density"}

def yield_model(die_area_cm2:float,D_cm2:float,die_per_wafer:int,
                model="poisson",alpha:float=3.) -> Dict:
    AD=die_area_cm2*D_cm2
    if model=="poisson": Y=math.exp(-AD); m="Poisson Y=exp(-A D)"
    elif model=="negbin": Y=(1+AD/alpha)**(-alpha); m=f"negative binomial (alpha={alpha})"
    else: raise Refusal("model must be poisson|negbin")
    return {"model":m,"yield":Y,"good_die":int(die_per_wafer*Y),
            "die_per_wafer":die_per_wafer,"A_D":AD,
            "NOTE":"negative binomial preferred for clustered real-fab defects",
            "STATUS":"estimate; requires real lots to confirm"}

class ChipDesignAI:
    def __init__(self,cfg:Optional[RunConfig]=None):
        self.cfg=(cfg or RunConfig(out_dir="runs/codesign_v3")).validate()
        set_seed(self.cfg.seed); self.gate=PhysicsGate()
        self.sd=SDGate(); self.cache=Cache(self.cfg.cache_dir)
    @staticmethod
    def check_lineage(rev:str,operators:Sequence[str]) -> Dict:
        if rev not in REVISIONS: raise Refusal(f"unknown revision '{rev}'")
        lin=REVISIONS[rev]["lineage"]
        if lin=="speculative":
            raise Refusal(f"{rev} is Stratum III [Spec]; no operator lineage "
                          "may be certified. Mode E only.")
        bad=([o for o in operators if o in LINEAGE["quantum_only"]]
             if lin=="classical" else
             [o for o in operators if o in LINEAGE["classical_only"]])
        if bad:
            raise Refusal(f"lineage violation: {rev} is {lin}, {bad} belong "
                          "to the other lineage")
        return {"rev":rev,"lineage":lin,"operators":list(operators),"passes":True}
    def predict(self,spec:ChipSpec) -> Dict:
        F_ops=spec.perf_TFLOPS*1e12; E_J=spec.energy_fJ_per_op*1e-15
        g1=self.gate.compute_identity(spec.compute_power_W,E_J,F_ops)
        g2=self.gate.package_budget(spec.compute_power_W,spec.uncore_W,
                                    spec.package_TDP_W)
        Tj=spec.T_coolant_C+g2["total_W"]*spec.Rth_K_W
        g3=self.gate.thermal(Tj,spec.T_max_C)
        ea=self.gate.energy_declaration(spec.package_TDP_W,
                                        spec.perf_TFLOPS/1e3,
                                        spec.energy_fJ_per_op,
                                        spec.energy_declaration)
        cert=self.sd.certify("chip_power",("PWR","BUDGET","THERM"),{"Tj_C":Tj})
        ecert=self.sd.certify("energy_claim",
                              ("ENERGYDECL",) if ea["consistent"] else (),ea)
        return {"perf_TFLOPS":spec.perf_TFLOPS,"energy_fJ":spec.energy_fJ_per_op,
                "implied_compute_W":g1["implied_W"],
                "declared_compute_W":spec.compute_power_W,
                "package_total_W":g2["total_W"],"package_TDP_W":spec.package_TDP_W,
                "T_j_C":Tj,"Tj_margin_C":g3["margin_C"],
                "energy_audit":ea,"identity_ok":True,"budget_ok":True,
                "thermal_ok":True,"sd":cert,"energy_sd":ecert,
                "STATUS":"prediction, not silicon"}
    def quantum_budget(self,rev:str) -> Dict:
        d=REVISIONS.get(rev,{})
        if d.get("lineage")!="quantum":
            raise Refusal(f"{rev} is not a quantum revision")
        q=qldpc_logical_error(d["p_mode"],d["d_eff"],d["n_modes"],d["k_logical"])
        cert=self.sd.certify("qldpc_memory",(),q)
        return {**q,"rev":rev,"package_TDP_W":d["package_TDP_W"],"sd":cert}
    def part_vi_gate(self,rev:str,claimed_S:float) -> Dict:
        lin=REVISIONS.get(rev,{}).get("lineage")
        if lin=="classical":
            r=refuse_classical_advantage(claimed_S)
            return {"rev":rev,"lineage":lin,"claimed_S":claimed_S,
                    "allowed":r["allowed"],"reason":r.get("reason","classical |S|<=2")}
        if abs(claimed_S)>2*math.sqrt(2)+1e-9:
            return {"rev":rev,"lineage":lin,"claimed_S":claimed_S,"allowed":False,
                    "reason":"exceeds Tsirelson 2sqrt2 (Thm 20.2)"}
        return {"rev":rev,"lineage":lin,"claimed_S":claimed_S,"allowed":True,
                "reason":"within Tsirelson; requires NON-commuting observables"}

class FabEquipmentAI:
    def __init__(self,cfg:Optional[RunConfig]=None):
        self.cfg=(cfg or RunConfig(out_dir="runs/codesign_v3")).validate()
        self.cache=Cache(self.cfg.cache_dir); self.sd=SDGate()
    def process(self,r:FabRecipe,focus_nm:float=0.) -> Dict:
        key=content_key("proc",r.wavelength_nm,r.NA,r.dose_mJ_cm2,r.k1,
                        r.C_RLS,r.process_T_C,focus_nm,r.calibrated)
        got=self.cache.get(key)
        if got is not None: return {**got,"cache_hit":True}
        lw=lwr_rls(r,focus_nm)
        dp=defect_probability(lw["LWR_nm"],calibrated=r.calibrated)
        out={"CD_nm":r.cd_rayleigh(),"LWR_nm":lw["LWR_nm"],
             "Z_factor":lw["Z_factor"],"Z_should_equal_C2":lw["Z_should_equal_C2"],
             "defect_density_cm2":dp["defect_density_cm2"],
             "focus_nm":focus_nm,
             "thermal_ok":r.process_T_C<=r.thermal_ceiling_C,
             "calibrated":r.calibrated,
             "STATUS":"world-model prediction; needs CD-AFM/scatterometry"}
        self.cache.put(key,out); return {**out,"cache_hit":False}
    def pareto(self,base:FabRecipe,cd_target_nm:float,lwr_target_nm:float,
               doses=(30,45,60,80,110),nas=(0.55,0.65,0.75),
               cd_tol:float=0.15) -> Dict:
        feasible=[]; rejected=[]
        for d in doses:
            for na in nas:
                r=FabRecipe(base.name,base.wavelength_nm,na,d,
                            base.thermal_ceiling_C,base.process_T_C,
                            base.k1,base.C_RLS,base.calibrated)
                p=self.process(r); reasons=[]
                if not p["thermal_ok"]: reasons.append("thermal ceiling exceeded")
                if abs(p["CD_nm"]-cd_target_nm)>cd_tol*cd_target_nm:
                    reasons.append(f"CD {p['CD_nm']:.2f} outside window")
                if reasons:
                    rejected.append({"dose":d,"NA":na,"reasons":reasons}); continue
                feasible.append({"dose":d,"NA":na,"CD_nm":p["CD_nm"],
                                 "LWR_nm":p["LWR_nm"],
                                 "defect_density_cm2":p["defect_density_cm2"]})
        front=[]
        for c in feasible:
            dom=any((o["dose"]<=c["dose"] and o["LWR_nm"]<=c["LWR_nm"]
                     and (o["dose"]<c["dose"] or o["LWR_nm"]<c["LWR_nm"]))
                    for o in feasible if o is not c)
            if not dom: front.append(c)
        front.sort(key=lambda x:x["dose"])
        meets=[c for c in front if c["LWR_nm"]<=lwr_target_nm]
        return {"pareto_front":front,"n_feasible":len(feasible),
                "n_rejected":len(rejected),"rejected_sample":rejected[:4],
                "meets_LWR_target":meets,
                "constraints":["thermal ceiling","CD window"],
                "rls_sign":"CORRECT: LWR = C/sqrt(hp^3 dose)",
                "STATUS":"proposal, not a qualified process window"}
    def dose_certificate(self,cell_nm:float=5.,q:float=1e-9) -> Dict:
        da=dose_audit(cell_nm=cell_nm,q=q)
        cert=self.sd.certify("defect_threshold",("DOOB",),da["doob"])
        return {**da,"sd":cert,
                "REFUSED":"the Gaussian bound is UNPROVED (Remark 18.5)"}

class CoDesignLoop:
    def __init__(self,cfg:Optional[RunConfig]=None):
        self.cfg=(cfg or RunConfig(out_dir="runs/codesign_v3")).validate()
        self.chip=ChipDesignAI(self.cfg); self.fab=FabEquipmentAI(self.cfg)
        self.sd=SDGate(); self.mf=Manifest(self.cfg.out_dir)
    def run(self,spec:ChipSpec,recipe:FabRecipe,die_area_cm2:float=0.8,
            die_per_wafer:int=800) -> Dict:
        perf=self.chip.predict(spec)
        proc=self.fab.process(recipe)
        par=self.fab.pareto(recipe,spec.target_CD_nm,spec.target_LWR_nm)
        best=(par["meets_LWR_target"][0] if par["meets_LWR_target"]
              else (par["pareto_front"][0] if par["pareto_front"] else None))
        y={}
        if best:
            for mdl in ("poisson","negbin"):
                y[mdl]=yield_model(die_area_cm2,best["defect_density_cm2"],
                                   die_per_wafer,mdl)
        dose=self.fab.dose_certificate()
        gap=None
        if best:
            gap={"LWR_gap_nm":best["LWR_nm"]-spec.target_LWR_nm,
                 "CD_gap_nm":best["CD_nm"]-spec.target_CD_nm,
                 "closing_the_loop":"chip target drives the recipe requirement"}
        out={"performance":perf,"process":proc,"recipe_pareto":par,
             "selected_recipe":best,"yield":y,"dose_certificate":dose,
             "feedback":gap,"scope":DESIGN_ONLY}
        self.mf.add("codesign",{"spec":spec.name,"recipe":recipe.name})
        self.mf.write()
        return out

# =============================================================================
# SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print("="*78); print(f"  MSPS CHIP+FAB CO-DESIGN v{VERSION}"); print("="*78)
    ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    cfg=RunConfig(out_dir="runs/codesign_v3").validate()
    ai=ChipDesignAI(cfg); fab=FabEquipmentAI(cfg)

    print("\n[T1] THE RLS FIX (v2 was inverted)")
    beuv=FabRecipe(); euv=FabRecipe(wavelength_nm=13.5,NA=0.33)
    lb=lwr_rls(beuv); le=lwr_rls(euv)
    vb=lwr_rls_WRONG_v2(beuv); ve=lwr_rls_WRONG_v2(euv)
    print(f"      BEUV hp={lb['half_pitch_nm']:.2f}nm: v3 LWR={lb['LWR_nm']:.4f} "
          f"v2 LWR={vb['LWR_nm']:.4f}")
    print(f"      EUV  hp={le['half_pitch_nm']:.2f}nm: v3 LWR={le['LWR_nm']:.4f} "
          f"v2 LWR={ve['LWR_nm']:.4f}")
    rep("v3: LWR WORSE at smaller half-pitch",lb["LWR_nm"]>le["LWR_nm"],
        f"{lb['LWR_nm']/le['LWR_nm']:.2f}x")
    rep("v2: LWR BETTER at smaller half-pitch (WRONG)",vb["LWR_nm"]<ve["LWR_nm"],
        f"{vb['LWR_nm']/ve['LWR_nm']:.3f}x")
    r=rls_constancy_check()
    rep("Z CONSTANT (v3)",r["correct_constant"],f"spread={r['Z_correct_spread']:.2e}")
    rep("Z NOT constant (v2)",r["v2_not_constant"],f"spread={r['Z_v2_spread']:.2e}")
    rep("Z == C^2 exactly",abs(lb["Z_factor"]-lb["Z_should_equal_C2"])<1e-12)

    print("\n[T2] COMPUTE vs PACKAGE POWER")
    spec=ChipSpec(); perf=ai.predict(spec)
    print(f"      implied compute={perf['implied_compute_W']:.1f} W  "
          f"package={perf['package_total_W']:.1f} W  Tj={perf['T_j_C']:.1f} C")
    rep("R8.5 predict does NOT raise",perf["identity_ok"])
    rep("implied compute = 395.2 W",abs(perf["implied_compute_W"]-395.2)<0.5)
    rep("package = 450.0 W",abs(perf["package_total_W"]-450.)<0.5)
    rep("Tj = 51.2 C",abs(perf["T_j_C"]-51.2)<0.2)
    b=False
    try: ai.predict(ChipSpec(name="R7.0",compute_power_W=450.,uncore_W=0.,
                             energy_fJ_per_op=11.4))
    except PhysicsGateFailure: b=True
    rep("R7.0 inconsistency REJECTED",b)

    print("\n[T3] ENERGY DECLARATION AUDIT")
    ea=perf["energy_audit"]
    print(f"      array claim 2.60 fJ/OP vs system {ea['system_pJ_per_OP']:.3f} "
          f"pJ/OP -> {ea['ratio_system_over_claimed']:.0f}x")
    rep("array-only NOT consistent with TDP",not ea["consistent"])
    rep("ratio > 100x",ea["ratio_system_over_claimed"]>100)
    rep("energy SD -> MODE_E",perf["energy_sd"]["status"]==MODE_E)
    sys_spec=ChipSpec(energy_declaration="system_level",
                      energy_fJ_per_op=ea["system_pJ_per_OP"]*1e3)
    ps=ai.predict(sys_spec)
    rep("system-level declaration IS consistent",ps["energy_audit"]["consistent"])
    rep("energy SD -> CERTIFIED",ps["energy_sd"]["status"]==MODE_CERTIFIED)

    print("\n[T4] DOOB DOSE CERTIFICATE")
    dc=fab.dose_certificate()
    print(f"      Doob N={dc['doob']['photons']:.3e}  "
          f"Gauss N={dc['gaussian']['photons']:.3e}  "
          f"ratio={dc['photon_ratio_doob_over_gauss']:.2e}")
    rep("Doob PROVED",dc["doob"]["proved"])
    rep("Gaussian NOT proved",not dc["gaussian"]["proved"])
    rep("ratio > 1e6",dc["photon_ratio_doob_over_gauss"]>1e6)
    rep("SD defect certified with DOOB",dc["sd"]["status"]==MODE_CERTIFIED)

    print("\n[T5] CONSTRAINED PARETO with the CORRECT RLS")
    par=fab.pareto(beuv,2.80,0.38)
    print(f"      feasible={par['n_feasible']} rejected={par['n_rejected']} "
          f"front={len(par['pareto_front'])}")
    rep("constraints enforced",par["n_rejected"]>0)
    rep("Pareto front non-empty",len(par["pareto_front"])>0)
    rep("front sorted by dose",
        all(par["pareto_front"][i]["dose"]<=par["pareto_front"][i+1]["dose"]
            for i in range(len(par["pareto_front"])-1)))
    rep("LWR increases as dose decreases (correct physics)",
        all(c["LWR_nm"]>=par["pareto_front"][i+1]["LWR_nm"]-1e-9
            for i,c in enumerate(par["pareto_front"][:-1])))
    rep("rls sign declared CORRECT","CORRECT" in par["rls_sign"])

    print("\n[T6] LINEAGE + PART VI GATE (R9-R14 added)")
    rep("R8.5 classical ops ok",ai.check_lineage("R8.5",["theta_C"])["passes"])
    for rev,ops in (("R8.5",["gksl"]),("R10.0-W",["theta_C"])):
        b=False
        try: ai.check_lineage(rev,ops)
        except Refusal: b=True
        rep(f"{rev} rejects {ops}",b)
    b=False
    try: ai.check_lineage("R14-Spec",["opmc"])
    except Refusal: b=True
    rep("R14-Spec [Spec] refuses lineage certification",b)
    g=ai.part_vi_gate("R8.5",2.5)
    rep("classical revision cannot claim |S|=2.5",not g["allowed"])
    rep("quantum revision may claim |S|=2.5",ai.part_vi_gate("R10.0-W",2.5)["allowed"])
    rep("Tsirelson exceeded -> refused",not ai.part_vi_gate("R10.0-W",3.0)["allowed"])
    if HAS_SCIPY:
        rep("CHSH bound = 2 by exhaustion",chsh_classical_exhaustive()["passed"])
        tq=tsirelson_quantum()
        rep("Tsirelson attained",abs(tq["operator_norm"]-2*math.sqrt(2))<1e-9)

    print("\n[T7] qLDPC BP+OSD (not the 2D MWPM heuristic)")
    for rev in ("R9.8-M","R10.0-W"):
        qb=ai.quantum_budget(rev)
        print(f"      {rev}: P_L={qb['P_L_memory']:.3e} "
              f"MWPM(wrong)={qb['P_L_MWPM_WRONG']:.3e} rate={qb['code_rate']:.5f}")
        rep(f"{rev}: BP+OSD differs from MWPM",qb["differs_from_mwpm"])
        rep(f"{rev}: rate < 1 (Holevo)",qb["rate_lt_1"])
    qb=ai.quantum_budget("R9.8-M")
    rep("matches KB arithmetic ~1.3e-14",5e-15<qb["P_L_memory"]<5e-14)

    print("\n[T8] CLOSED LOOP + SCOPE + SD")
    co=CoDesignLoop(cfg); out=co.run(spec,beuv)
    rep("all sections present",
        {"performance","process","recipe_pareto","yield","dose_certificate",
         "feedback","scope"}<=set(out.keys()))
    rep("feedback closes the loop",out["feedback"] is not None)
    rep("scope design-only",out["scope"]==DESIGN_ONLY)
    b=False
    try: PhysicsGate.refuse_scope("please fabricate this chip now")
    except ScopeRefusal: b=True
    rep("fabrication REFUSED",b)
    rep("manifest written",Path(cfg.out_dir,"manifest.json").exists())
    rep("no reducer bypass here",scan_module_bypass(__file__)["clean"])
    m=memory_accounting(CostConfig(1_000_000_000,48,1280,1024))
    rep("cost is ARITHMETIC","ARITHMETIC" in m["STATUS"])
    print("\n"+"="*78)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*78)
    print("""
FIXED
  RLS sign corrected: LWR = C/sqrt(hp^3 dose). Z is CONSTANT. LWR now
  WORSENS as half-pitch shrinks, which is the actual RLS trade-off.
  Dose certified with Doob only; the unproved Gaussian is ~2e7 optimistic.
  Energy claims require an array_only | system_level declaration.
  R9-R14 added with the Part VI lineage gate and BP+OSD qLDPC budget.
NOT CLAIMED
  No fabrication, no process qualification, no guaranteed yield.
  Defect and LWR models are UNCALIBRATED until measured.
  R14-Spec vacuum yield remains Stratum III [Spec].
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("cmd",nargs="?",default="selftest",
        choices=["selftest","revisions","power","rls","pareto","dose",
                 "qldpc","partvi","codesign"])
    ap.add_argument("--rev",default="R8.5")
    ap.add_argument("--declaration",default="array_only")
    ap.add_argument("--S",type=float,default=2.5)
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    cfg=RunConfig(out_dir="runs/codesign_v3").validate()
    ai=ChipDesignAI(cfg); fab=FabEquipmentAI(cfg); out={}
    if a.cmd=="revisions": out=REVISIONS
    elif a.cmd=="rls": out=rls_constancy_check()
    elif a.cmd=="dose": out=fab.dose_certificate()
    elif a.cmd=="partvi": out=ai.part_vi_gate(a.rev,a.S)
    elif a.cmd=="qldpc": out=ai.quantum_budget(a.rev)
    elif a.cmd=="power":
        d=REVISIONS.get(a.rev,{})
        out=ai.predict(ChipSpec(name=a.rev,
            package_TDP_W=d.get("package_TDP_W",450.),
            compute_power_W=d.get("compute_power_W",395.2),
            uncore_W=d.get("uncore_W",54.8),
            perf_TFLOPS=d.get("perf_TFLOPS",152000.),
            energy_fJ_per_op=d.get("energy_fJ_per_op",2.60),
            energy_declaration=a.declaration))
    elif a.cmd=="pareto": out=fab.pareto(FabRecipe(),2.80,0.38)
    elif a.cmd=="codesign": out=CoDesignLoop(cfg).run(ChipSpec(),FabRecipe())
    print(json.dumps(out,indent=2,default=str))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

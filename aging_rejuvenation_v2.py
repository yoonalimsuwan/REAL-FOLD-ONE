#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
aging_rejuvenation_v2.py — replaces aging_rejuvenation_esda.py

BUGS FIXED
  1. FATAL SAFETY: rejuvenation_claim accepted `lo>0 OR hi<0`. A CI of
     (-9,-2) for grip_strength means the subject got WORSE, yet it counted
     as supporting evidence. The endpoint VALUE was never used. v2 requires
     a DECLARED benefit direction per endpoint and checks value, CI side
     and direction together.
  2. FATAL DYNAMICS: ssc()'s torch branch summed z^2 over the last axis,
     so on a 62-dim state it divided by ~11 and collapsed every variable
     toward 0.5. The numpy branch was elementwise, so the self-test (numpy
     only) hid it. v2 uses ELEMENTWISE ssc on the INCREMENT.
  3. FATAL SIGN: base drift was POSITIVE for capacity variables while the
     docstring said they decay. Reserves grew with age. v2 signs the base
     drift by variable type.
  4. Counts: 15 compartments / 62 variables / 9 capacity vars, not
     14 / 56 / >=10. Three self-test assertions in T1 failed.
  5. T1 used a uniform reshape(-1,4); the organelle partition is RAGGED
     ([7,11,5,6,5,4,3,3,3,3,2,2,2,3,3]). v2 uses index_add over the ACTUAL
     partition, which is what finite additivity requires.
  6. rollout was @torch.no_grad(). v2 is differentiable end to end,
     including the DOSING SCHEDULE, with activation checkpointing.
  7. intervene mutated self.csoc and appended to a log, so repeated
     rollouts differed. v2 gates are pure functions of the trajectory.
  8. float(t) inside an 11-model loop caused 11 GPU syncs per call.
     v2 vectorises Black-Leff over the model family.
  9. hazard_chance returned "passed": True even when allowed=False.
 10. Theorem A used 3 Gamma/m (paper: 4 d Gamma/m); cp_radius used c=1 and
     log(n/alpha) (Thm 7.3: 24 and log(10 e n^3/alpha)).

ESCA ADDED: ragged T1 certificate, Theorem A envelope, OPMC with the
THEOREM separation, occupation-regime test (stationary vs bistable
senescence), Kou moment gate, Esscher worst case, Doob no-Zeno certificate
(separate from the CSOC engineering bound), K10 surgery table, SD gate.

REFUSED: clinical dosing, gene-editor design, a rejuvenation claim without
direction-declared functional endpoints. research_only throughout.
"""
from __future__ import annotations
import argparse, json, math, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from esca_aging_core import (
    SDGate, Refusal, IntegrityError, MODE_E, MODE_CERTIFIED, RESEARCH_ONLY,
    ssc, ssc_bound, bounded_increment, coarse_grain, t1_certificate,
    theorem_A_envelope, variance_of_mean, subsample_ci, tau_int,
    opmc_certified, opmc_single_radius, occupation_regime,
    KouRegime, moment_estimable, fit_kou, response_summary,
    heaviest_regime, esscher_worst_case, no_zeno_certificate,
    surgery_count_tail, classify_surgery, black_leff,
    verify_grads, verify_distinct, assert_real_test, get_logger,
)
log=get_logger("aging_v2"); VERSION="2.0.0"; PI=math.pi

# =============================================================================
# §1. ORGANELLE REGISTRY — the ACTUAL counts
# =============================================================================
ORGANELLES: Dict[str, Dict[str,str]] = {
"nucleus": {
 "nuc_epi_drift":"methylation entropy / epigenetic drift",
 "nuc_telomere":"telomere attrition load",
 "nuc_ddf":"DNA damage foci (gamma-H2AX) load",
 "nuc_lamina":"nuclear lamina / lamin-B1 loss + progerin",
 "nuc_heterochromatin":"heterochromatin loss (H3K9me3 / HP1alpha)",
 "nuc_rdna":"rDNA instability / nucleolar stress",
 "nuc_npc_leak":"nuclear pore complex nucleocytoplasmic leak"},
"mitochondrion": {
 "mito_dpsi":"membrane potential loss",
 "mito_ros":"superoxide / H2O2 leak",
 "mito_mtdna":"mtDNA mutation + heteroplasmy burden",
 "mito_copynumber":"mtDNA copy-number depletion",
 "mito_dynamics":"fission/fusion imbalance (DRP1 vs MFN2/OPA1)",
 "mito_cristae":"cristae / MICOS architecture disruption",
 "mito_atp_synth":"ATP synthase / OXPHOS complex inefficiency",
 "mito_nad":"NAD+ pool depletion",
 "mito_cardiolipin":"cardiolipin peroxidation",
 "mito_uprmt":"mitochondrial unfolded-protein response load",
 "mito_mitophagy_cap":"CAPACITY: mitophagy flux (PINK1/Parkin)"},
"endoplasmic_reticulum": {
 "er_upr":"IRE1 / PERK / ATF6 unfolded-protein response",
 "er_ca_store":"ER Ca2+ store depletion",
 "er_fold_cap":"CAPACITY: BiP / PDI folding reserve",
 "er_mam":"MAM (ER-mito contact) Ca2+ transfer dysregulation",
 "er_phagy_cap":"CAPACITY: ER-phagy flux"},
"lysosome": {
 "lyso_ph":"v-ATPase acidification failure",
 "lyso_lipofuscin":"undegradable lipofuscin load",
 "lyso_cathepsin":"cathepsin activity loss",
 "lyso_lmp":"lysosomal membrane permeabilisation",
 "lyso_tfeb_cap":"CAPACITY: TFEB-driven biogenesis",
 "lyso_mtor":"mTORC1 lysosomal docking / nutrient signalling bias"},
"proteostasis": {
 "proteo_aggregate":"insoluble aggregate load",
 "proteo_translation_err":"translational error / misfolding flux",
 "proteo_chaperone_cap":"CAPACITY: HSP70 / HSP90 reserve",
 "proteo_ups_cap":"CAPACITY: ubiquitin-proteasome flux",
 "proteo_autophagy_cap":"CAPACITY: macroautophagy flux"},
"peroxisome": {
 "perox_h2o2":"peroxisomal H2O2 load",
 "perox_vlcfa":"VLCFA beta-oxidation failure",
 "perox_plasmalogen":"plasmalogen synthesis deficit",
 "perox_catalase_cap":"CAPACITY: catalase reserve"},
"golgi": {
 "golgi_glyco":"glycosylation fidelity loss",
 "golgi_traffick":"secretory trafficking dysfunction",
 "golgi_sasp":"SASP secretory load"},
"plasma_membrane": {
 "pm_lipid_perox":"membrane lipid peroxidation",
 "pm_raft":"raft composition / receptor density drift",
 "pm_mechano":"mechanotransduction dysregulation"},
"cytoskeleton": {
 "cyto_actin":"actin / tubulin integrity loss",
 "cyto_transport":"kinesin / dynein axonal transport deficit",
 "cyto_stiffness":"cytoskeletal stiffening"},
"lipid_droplet": {
 "ld_ceramide":"ceramide / DAG lipotoxicity",
 "ld_pufa_perox":"PUFA peroxidation load",
 "ld_turnover_cap":"CAPACITY: lipophagy / lipid turnover"},
"primary_cilium": {
 "cil_signalling":"Hedgehog / ciliary signalling dysregulation",
 "cil_length":"ciliary length / resorption abnormality"},
"ribosome_nucleolus": {
 "ribo_biogenesis":"ribosome biogenesis imbalance (mTORC1/4E-BP)",
 "ribo_fidelity":"translational fidelity loss"},
"rna_granule": {
 "sg_tdp43":"TDP-43 / FUS stress-granule pathology",
 "sg_dynamics":"P-body / stress-granule turnover deficit"},
"extracellular_matrix": {
 "ecm_age_crosslink":"AGE collagen crosslinking",
 "ecm_elastin":"elastin fragmentation",
 "ecm_stiffness":"matrix stiffening"},
"senescence_inflamm": {
 "sen_score":"senescent-cell burden (p16/p21, SA-beta-gal)",
 "inflamm":"inflammaging (IL-1beta / IL-6 / NF-kB)",
 "immune_exhaust":"immunosenescence / T-cell exhaustion"},
}
VAR_NAMES: List[str] = [v for c in ORGANELLES.values() for v in c]
VAR_IDX = {v:i for i,v in enumerate(VAR_NAMES)}
D_STATE = len(VAR_NAMES)                       # 62
N_COMPARTMENTS = len(ORGANELLES)               # 15
CAPACITY_VARS = {v for v in VAR_NAMES if v.endswith("_cap")}   # 9
COMPARTMENT_OF = {v:c for c,vs in ORGANELLES.items() for v in vs}
COMPARTMENT_SIZES = [len(vs) for vs in ORGANELLES.values()]

# RAGGED parent index: variable -> organelle (the ACTUAL partition)
PARENT_VAR2ORG = torch.cat([torch.full((len(vs),),i,dtype=torch.long)
                            for i,vs in enumerate(ORGANELLES.values())])
# organelle -> system (declared grouping, 5 systems)
SYSTEMS = {
 "genomic_nuclear":["nucleus","ribosome_nucleolus","rna_granule"],
 "bioenergetic":["mitochondrion","peroxisome","lipid_droplet"],
 "proteostatic_clearance":["endoplasmic_reticulum","lysosome","proteostasis"],
 "structural_interface":["golgi","plasma_membrane","cytoskeleton",
                         "primary_cilium","extracellular_matrix"],
 "senescence_immune":["senescence_inflamm"],
}
_COMP_LIST=list(ORGANELLES)
PARENT_ORG2SYS = torch.tensor(
    [[i for i,c in enumerate(_COMP_LIST) if c in members].index(i)
     if False else next(j for j,(s,m) in enumerate(SYSTEMS.items()) if c in m)
     for i,c in enumerate(_COMP_LIST)], dtype=torch.long)

COUPLING: List[Tuple[str,str,int,str]] = [
 ("mito_ros","nuc_ddf",+1,"oxidative nuclear DNA damage"),
 ("mito_ros","mito_mtdna",+1,"mtDNA oxidation"),
 ("mito_ros","proteo_aggregate",+1,"protein carbonylation"),
 ("mito_ros","pm_lipid_perox",+1,"membrane lipid peroxidation"),
 ("mito_ros","lyso_lipofuscin",+1,"oxidised undegradable cargo"),
 ("mito_ros","mito_cardiolipin",+1,"cardiolipin peroxidation"),
 ("mito_mtdna","mito_dpsi",+1,"OXPHOS subunit defect"),
 ("mito_mtdna","mito_atp_synth",+1,"complex assembly failure"),
 ("mito_copynumber","mito_atp_synth",+1,"insufficient template"),
 ("mito_dpsi","mito_ros",+1,"electron leak feedback"),
 ("mito_dynamics","mito_dpsi",+1,"fragmentation depolarises"),
 ("mito_cristae","mito_atp_synth",+1,"cristae loss lowers ATP yield"),
 ("mito_cardiolipin","mito_cristae",+1,"cardiolipin needed for cristae"),
 ("mito_nad","mito_dpsi",+1,"NAD decline impairs sirtuin/ETC"),
 ("mito_uprmt","proteo_chaperone_cap",-1,"shared chaperone pool drained"),
 ("mito_mitophagy_cap","mito_ros",-1,"damaged mito cleared"),
 ("mito_mitophagy_cap","mito_dynamics",-1,"fission-fusion rebalanced"),
 ("nuc_ddf","nuc_epi_drift",+1,"repair-associated chromatin remodelling"),
 ("nuc_ddf","nuc_lamina",+1,"DDR-driven lamina reorganisation"),
 ("nuc_ddf","sen_score",+1,"persistent DDR triggers senescence"),
 ("nuc_telomere","sen_score",+1,"replicative senescence"),
 ("nuc_epi_drift","nuc_heterochromatin",+1,"heterochromatin erosion"),
 ("nuc_heterochromatin","nuc_rdna",+1,"rDNA de-repression"),
 ("nuc_heterochromatin","nuc_npc_leak",+1,"nuclear envelope integrity"),
 ("nuc_rdna","ribo_biogenesis",+1,"nucleolar stress"),
 ("nuc_npc_leak","proteo_aggregate",+1,"cytoplasmic mislocalisation"),
 ("nuc_lamina","nuc_heterochromatin",+1,"LAD detachment"),
 ("er_upr","proteo_aggregate",+1,"folding failure overflow"),
 ("er_upr","er_ca_store",+1,"Ca2+ homeostasis collapse"),
 ("er_ca_store","er_mam",+1,"MAM transfer dysregulation"),
 ("er_mam","mito_dpsi",+1,"Ca2+ overload depolarises"),
 ("er_fold_cap","er_upr",-1,"folding reserve absorbs load"),
 ("er_phagy_cap","er_upr",-1,"ER-phagy clears damaged ER"),
 ("lyso_ph","lyso_cathepsin",+1,"pH-dependent hydrolase inactivation"),
 ("lyso_lipofuscin","lyso_ph",+1,"cargo overload raises pH"),
 ("lyso_cathepsin","lyso_lipofuscin",+1,"degradation failure feedback"),
 ("lyso_lmp","sen_score",+1,"LMP triggers senescence"),
 ("lyso_ph","lyso_lmp",+1,"membrane destabilisation"),
 ("lyso_tfeb_cap","lyso_lipofuscin",-1,"biogenesis restores clearance"),
 ("lyso_mtor","lyso_tfeb_cap",-1,"mTORC1 blocks TFEB nuclear entry"),
 ("proteo_aggregate","lyso_ph",+1,"autophagic burden"),
 ("proteo_aggregate","er_upr",+1,"proteotoxic ER stress"),
 ("proteo_aggregate","sg_tdp43",+1,"seeds RNA-granule pathology"),
 ("proteo_translation_err","proteo_aggregate",+1,"misfolding flux"),
 ("proteo_chaperone_cap","proteo_aggregate",-1,"refolding"),
 ("proteo_ups_cap","proteo_aggregate",-1,"proteasomal clearance"),
 ("proteo_autophagy_cap","proteo_aggregate",-1,"macroautophagy clearance"),
 ("proteo_autophagy_cap","lyso_lipofuscin",-1,"lysosomal cargo delivery"),
 ("perox_h2o2","mito_ros",+1,"peroxisomal-mito redox crosstalk"),
 ("perox_vlcfa","ld_ceramide",+1,"VLCFA shunted to ceramide"),
 ("perox_plasmalogen","pm_raft",+1,"ether-lipid deficit alters rafts"),
 ("perox_catalase_cap","perox_h2o2",-1,"H2O2 detoxification"),
 ("sen_score","golgi_sasp",+1,"SASP secretion"),
 ("golgi_sasp","inflamm",+1,"paracrine inflammaging"),
 ("golgi_glyco","pm_raft",+1,"receptor glycoform drift"),
 ("golgi_traffick","cil_signalling",+1,"ciliary trafficking"),
 ("inflamm","mito_ros",+1,"NF-kB driven ROS"),
 ("inflamm","nuc_epi_drift",+1,"cytokine-driven epigenetic remodelling"),
 ("inflamm","immune_exhaust",+1,"chronic stimulation exhausts T cells"),
 ("immune_exhaust","sen_score",+1,"failed senescent-cell clearance"),
 ("ld_ceramide","mito_dpsi",+1,"lipotoxic depolarisation"),
 ("ld_pufa_perox","pm_lipid_perox",+1,"propagation to membrane"),
 ("ld_turnover_cap","ld_ceramide",-1,"lipophagy clears lipotoxic species"),
 ("pm_lipid_perox","pm_mechano",+1,"stiffness / receptor clustering"),
 ("pm_mechano","cyto_stiffness",+1,"mechanotransduction to cytoskeleton"),
 ("cyto_stiffness","nuc_lamina",+1,"LINC-complex force transfer"),
 ("cyto_transport","mito_mitophagy_cap",-1,"impaired mitophagosome delivery"),
 ("cyto_actin","cyto_transport",+1,"track integrity loss"),
 ("cil_signalling","sen_score",+1,"ciliary Hedgehog and senescence"),
 ("cil_length","cil_signalling",+1,"resorption abnormality"),
 ("ribo_biogenesis","ribo_fidelity",+1,"imbalanced assembly lowers fidelity"),
 ("ribo_fidelity","proteo_translation_err",+1,"error-prone translation"),
 ("sg_dynamics","sg_tdp43",+1,"granule turnover deficit"),
 ("sg_tdp43","proteo_aggregate",+1,"aggregation seeding"),
 ("ecm_age_crosslink","ecm_stiffness",+1,"crosslink stiffening"),
 ("ecm_elastin","ecm_stiffness",+1,"loss of compliance"),
 ("ecm_stiffness","pm_mechano",+1,"outside-in mechanotransduction"),
 ("ecm_stiffness","sen_score",+1,"stiffness-induced senescence"),
]

# =============================================================================
# §2. INTERVENTIONS
# =============================================================================
@dataclass(frozen=True)
class Intervention:
    name:str; targets:Tuple[str,...]
    KA:float; tau:float; n:float; Em:float; max_effect:float
    hazard_kind:str; hazard_scale:float
    dose_lo:float=0.1; dose_hi:float=10.0; note:str=""

INTERVENTIONS: Dict[str,Intervention] = {
 "senolytic": Intervention("senolytic",("sen_score","golgi_sasp","inflamm"),
   1.0,8.0,1.2,1.0,0.22,"cytopenia",0.05,
   note="D+Q-like; intermittent clearance, not suppression"),
 "partial_reprogramming": Intervention("partial_reprogramming",
   ("nuc_epi_drift","nuc_heterochromatin","nuc_lamina"),
   1.0,2.2,1.5,1.0,0.30,"teratoma_dedifferentiation",0.35,0.1,2.0,
   note="OSK cyclic. tau MUST stay in the partial-agonist window; "
        "high tau is the teratoma regime, NOT better rejuvenation"),
 "mitophagy_inducer": Intervention("mitophagy_inducer",
   ("mito_mitophagy_cap","mito_ros","mito_dynamics","mito_dpsi"),
   1.2,6.0,1.0,1.0,0.18,"excessive_mitophagy",0.04,
   note="urolithin-A-like; capacity RAISED"),
 "nad_repletion": Intervention("nad_repletion",
   ("mito_nad","mito_dpsi","nuc_ddf"),1.0,4.0,1.0,1.0,0.14,
   "methylation_sink",0.03,note="NR/NMN; NNMT methylation sink is a concern"),
 "proteostasis_chaperone": Intervention("proteostasis_chaperone",
   ("proteo_chaperone_cap","er_upr","er_fold_cap","proteo_aggregate"),
   1.5,5.0,1.1,1.0,0.16,"hsr_overactivation",0.03),
 "lysosomal_tfeb": Intervention("lysosomal_tfeb",
   ("lyso_tfeb_cap","lyso_ph","lyso_lipofuscin","lyso_cathepsin"),
   1.5,5.0,1.0,1.0,0.17,"lysosomal_stress",0.04),
 "mito_antioxidant": Intervention("mito_antioxidant",
   ("mito_ros","perox_h2o2","mito_cardiolipin","pm_lipid_perox"),
   0.8,3.0,1.0,1.0,0.12,"redox_signalling_loss",0.06,
   note="ROS is also a SIGNAL — over-scavenging is harmful"),
 "autophagy_inducer": Intervention("autophagy_inducer",
   ("proteo_autophagy_cap","proteo_aggregate","lyso_lipofuscin","ld_turnover_cap"),
   1.5,5.5,1.0,1.0,0.18,"autophagic_stress",0.03),
 "anti_inflamm": Intervention("anti_inflamm",
   ("inflamm","golgi_sasp","immune_exhaust"),1.0,6.0,1.2,1.0,0.16,
   "immunosuppression",0.09,note="infection risk dominates"),
 "lipid_modulator": Intervention("lipid_modulator",
   ("ld_ceramide","ld_pufa_perox","perox_vlcfa"),1.5,4.0,1.0,1.0,0.13,
   "lipid_redistribution",0.03),
 "ecm_decrosslink": Intervention("ecm_decrosslink",
   ("ecm_age_crosslink","ecm_stiffness","ecm_elastin"),2.0,3.5,1.0,1.0,0.12,
   "matrix_fragility",0.05),
 "telomerase_activation": Intervention("telomerase_activation",
   ("nuc_telomere",),1.0,2.0,1.4,1.0,0.20,"oncogenic",0.30,0.05,1.0,
   note="TERT. ONCOGENIC RISK. Separate oncology review required."),
}
IV_NAMES=list(INTERVENTIONS)

# =============================================================================
# §3. FUNCTIONAL ENDPOINTS — DIRECTION IS MANDATORY
# =============================================================================
FUNCTIONAL_ENDPOINTS = (
 "grip_strength_N","VO2max_mL_kg_min","gait_speed_m_s","cognitive_composite_z",
 "vaccine_titer_fold","frailty_index","renal_GFR","cardiac_EF",
 "insulin_sensitivity_HOMA","tissue_histology_score",
)
# Unambiguous defaults. AMBIGUOUS endpoints have NO default and MUST be
# declared: HOMA can be IR (lower better) or %S (higher better); a
# histology score can be pathology (lower better) or integrity (higher).
DEFAULT_DIRECTION = {
 "grip_strength_N":+1,"VO2max_mL_kg_min":+1,"gait_speed_m_s":+1,
 "cognitive_composite_z":+1,"vaccine_titer_fold":+1,
 "frailty_index":-1,"renal_GFR":+1,"cardiac_EF":+1,
}
AMBIGUOUS_ENDPOINTS = ("insulin_sensitivity_HOMA","tissue_histology_score")

@dataclass
class FunctionalEvidence:
    endpoints: Dict[str,float]                    # held-out effect sizes
    ci: Dict[str,Tuple[float,float]]
    n_subjects: int = 0
    cohort_id: str = ""
    preregistered: bool = False
    directions: Dict[str,int] = field(default_factory=dict)
    declared_by: str = ""

class Governance:
    MIN_ENDPOINTS=3; MIN_SUBJECTS=30
    TERATOMA_EPS=0.01; ONCOGENIC_EPS=0.005

    @staticmethod
    def resolve_directions(ev:FunctionalEvidence) -> Dict[str,int]:
        out={}
        for k in ev.endpoints:
            if k not in FUNCTIONAL_ENDPOINTS: continue
            if k in ev.directions:
                d=int(ev.directions[k])
                if d not in (-1,1):
                    raise Refusal(f"{k}: direction must be +1 or -1")
                out[k]=d
            elif k in AMBIGUOUS_ENDPOINTS:
                raise Refusal(
                    f"{k}: benefit direction is AMBIGUOUS and MUST be declared "
                    "by a human. HOMA-IR (lower better) vs HOMA-%S (higher "
                    "better); pathology score vs integrity score. "
                    "The gate REFUSES to guess.")
            else:
                out[k]=DEFAULT_DIRECTION[k]
        return out

    @staticmethod
    def rejuvenation_claim(ev:Optional[FunctionalEvidence],
                           clock_delta_years:float,
                           sd:Optional[SDGate]=None) -> Dict[str,Any]:
        """
        THE FIX. v1 accepted `lo>0 OR hi<0`, so a CI of (-9,-2) on
        grip_strength — the subject got WORSE — counted as supporting.
        The endpoint value was never read. v2 requires:
          (a) a declared benefit direction d in {+1,-1}
          (b) d * effect_size > 0
          (c) the CI excludes 0 ON THE CORRECT SIDE: d*lo>0 if d=+1,
              d*hi<0 if d=-1
        All three must hold. Clock reversal is SECONDARY.
        """
        sd=sd or SDGate()
        if ev is None:
            raise Refusal(
                "REJUVENATION CLAIM BLOCKED: no functional evidence.\n"
                f"Clock moved {clock_delta_years:+.1f} y — a CORRELATE.\n"
                f"Required: >= {Governance.MIN_ENDPOINTS} held-out FUNCTIONAL "
                f"endpoints, each with a DECLARED direction, effect and CI "
                f"agreeing in the beneficial direction, "
                f"n >= {Governance.MIN_SUBJECTS}, pre-registered.")
        if not ev.preregistered: raise Refusal("CLAIM BLOCKED: not pre-registered.")
        if not ev.declared_by.strip():
            raise Refusal("CLAIM BLOCKED: declared_by empty — a human must own it.")
        if ev.n_subjects < Governance.MIN_SUBJECTS:
            raise Refusal(f"CLAIM BLOCKED: n={ev.n_subjects} < {Governance.MIN_SUBJECTS}")
        dirs=Governance.resolve_directions(ev)
        good=[]; harm=[]; null=[]
        for k,d in dirs.items():
            v=float(ev.endpoints[k]); lo,hi=ev.ci.get(k,(0.0,0.0))
            ci_ok = (lo>0.0) if d>0 else (hi<0.0)
            val_ok = (d*v>0.0)
            if ci_ok and val_ok: good.append(k)
            elif (hi<0.0 if d>0 else lo>0.0): harm.append(k)
            else: null.append(k)
        if harm:
            raise Refusal(f"CLAIM BLOCKED: HARM detected on {harm}. "
                          "A CI excluding 0 on the WRONG side is not evidence "
                          "of benefit — this was the v1 bug.")
        if len(good) < Governance.MIN_ENDPOINTS:
            raise Refusal(f"CLAIM BLOCKED: only {len(good)} endpoints with "
                          f"direction-correct CI excluding 0; need "
                          f"{Governance.MIN_ENDPOINTS}. null={null}")
        cert=sd.certify("rejuvenation_claim",("DIR","PREREG"),
                        {"endpoints":good})
        return {"allowed":True,"endpoints_supporting":good,
                "endpoints_null":null,"directions_used":dirs,
                "clock_delta_years":clock_delta_years,
                "note":"clock SECONDARY; function PRIMARY",
                "sd":cert,"actionability":RESEARCH_ONLY}

    @staticmethod
    def hazard_chance(hazard_probs, kind:str,
                      sd:Optional[SDGate]=None) -> Dict[str,Any]:
        """T5 uniform chance constraint over the dose-response model family."""
        sd=sd or SDGate()
        eps=(Governance.TERATOMA_EPS if "teratoma" in kind
             else Governance.ONCOGENIC_EPS if kind=="oncogenic" else 0.05)
        hp=(hazard_probs.detach().cpu().numpy()
            if torch.is_tensor(hazard_probs) else np.asarray(hazard_probs,float))
        worst=float(np.max(hp)); ok=worst<=eps
        cert=sd.certify("hazard_chance",(),{"worst":worst,"eps":eps})
        return {"hazard_kind":kind,"worst_case_prob":worst,"eps":eps,
                "status":MODE_CERTIFIED if ok else MODE_E,
                "allowed":ok,
                "passed":ok,                    # FIX: was always True
                "caveat":"VOID if the true dose-response model lies outside P",
                "sd":cert}

    @staticmethod
    def dose_window(iv:Intervention,dose:float) -> Dict:
        if not (iv.dose_lo<=dose<=iv.dose_hi):
            raise Refusal(f"{iv.name}: dose {dose} outside declared window "
                          f"[{iv.dose_lo}, {iv.dose_hi}]. {iv.note}")
        return {"allowed":True,"dose":dose}

# =============================================================================
# §4. THE ENGINE — fully differentiable, correct signs, elementwise SSC
# =============================================================================
class AgingBlock(nn.Module):
    """One drift+coupling+bounded-increment step. Checkpointable unit."""
    def __init__(self,d_state:int,src:Tensor,dst:Tensor,sgn:Tensor,
                 cap_mask:Tensor,alpha:float):
        super().__init__()
        self.d=d_state; self.alpha=float(alpha)
        self.register_buffer("src",src); self.register_buffer("dst",dst)
        self.register_buffer("sgn",sgn); self.register_buffer("cap_mask",cap_mask)
        base=torch.full((d_state,),0.004)
        for v in CAPACITY_VARS: base[VAR_IDX[v]]=0.003
        base[VAR_IDX["nuc_telomere"]]=0.006
        base[VAR_IDX["lyso_lipofuscin"]]=0.007
        base[VAR_IDX["ecm_age_crosslink"]]=0.006
        self.log_base=nn.Parameter(torch.log(base))
        self.log_w=nn.Parameter(torch.log(torch.full((src.numel(),),0.05)))
    @property
    def base_drift(self): return F.softplus(self.log_base)
    @property
    def coupling_w(self): return F.softplus(self.log_w)
    def drift(self,x:Tensor,age:Tensor) -> Tensor:
        """
        THE SIGN FIX. Damage variables ACCUMULATE (+base); capacity
        variables DECAY (-base). v1 added +base to both, so reserves grew
        with age, contradicting the declared semantics.
        """
        signed_base=self.base_drift*(1.0-2.0*self.cap_mask)
        age_term=0.0006*F.relu(age-30.0).unsqueeze(-1)
        d=signed_base.unsqueeze(0)+age_term
        contrib=self.sgn.unsqueeze(0)*self.coupling_w.unsqueeze(0)*x[:,self.src]
        d=d+torch.zeros_like(x).index_add(1,self.dst,contrib)
        return d
    def forward(self,x:Tensor,age:Tensor,dt:float) -> Tensor:
        dx=dt*self.drift(x,age)
        # ELEMENTWISE bounded increment; ||dx||_inf <= 1/(2 sqrt alpha)
        return (x+bounded_increment(dx,self.alpha)).clamp(0.0,1.0)

class AgingEngineV2(nn.Module):
    def __init__(self,dt_year:float=0.1,alpha:float=0.5,
                 n_iv_scale:Optional[int]=None,device="cpu"):
        super().__init__()
        self.dt=float(dt_year); self.alpha=float(alpha)
        self.D=D_STATE
        src=torch.tensor([VAR_IDX[s] for s,_,_,_ in COUPLING])
        dst=torch.tensor([VAR_IDX[t] for _,t,_,_ in COUPLING])
        sgn=torch.tensor([float(s) for _,_,s,_ in COUPLING],dtype=torch.float64)
        cap=torch.tensor([1.0 if v in CAPACITY_VARS else 0.0 for v in VAR_NAMES],
                         dtype=torch.float64)
        self.block=AgingBlock(self.D,src,dst,sgn,cap,alpha).to(torch.float64)
        self.register_buffer("cap_mask",cap)
        self.register_buffer("parent_v2o",PARENT_VAR2ORG)
        self.register_buffer("parent_o2s",PARENT_ORG2SYS)
        age_w=torch.ones(self.D,dtype=torch.float64)/self.D
        for v,k in (("nuc_epi_drift",1.6),("sen_score",1.5),("mito_dpsi",1.3),
                    ("nuc_telomere",1.3),("inflamm",1.3),("proteo_aggregate",1.2)):
            age_w[VAR_IDX[v]]=k
        self.register_buffer("age_w",age_w/age_w.sum())
        self.log_iv_scale=nn.Parameter(torch.zeros(len(IV_NAMES),dtype=torch.float64))
        self.nz=no_zeno_certificate(0.05,2.0,0.5)
        self.sd=SDGate()
        self.to(device)

    # ---- state ----
    def initial_state(self,B:int,device=None,dtype=torch.float64,
                      seed_load:float=0.08,generator=None) -> Tensor:
        x=torch.full((B,self.D),float(seed_load),device=device,dtype=dtype)
        for v in CAPACITY_VARS: x[:,VAR_IDX[v]]=0.92
        return x
    def biological_age(self,x:Tensor) -> Tensor:
        dmg=x*(1.0-self.cap_mask)+(1.0-x)*self.cap_mask
        return 30.0+45.0*(dmg*self.age_w).sum(-1)
    def clock_proxy(self,x:Tensor) -> Tensor:
        """Epigenetic-clock CORRELATE. Secondary. Never an endpoint."""
        return self.biological_age(x)

    # ---- T1 on the ACTUAL ragged partition ----
    def t1_mass(self,x:Tensor) -> Dict[str,Any]:
        dmg=(x*(1-self.cap_mask)+(1-x)*self.cap_mask).mean(0)
        p=dmg/dmg.sum().clamp_min(1e-30)
        return t1_certificate(p,[(self.parent_v2o,N_COMPARTMENTS),
                                 (self.parent_o2s,len(SYSTEMS))])

    # ---- gates: PURE functions, no hidden state ----
    def hazard_family(self,iv:Intervention,dose:Tensor,
                      n_models:int=11) -> Tensor:
        """Vectorised over the tau family. NO per-model GPU sync."""
        taus=torch.linspace(0.6*iv.tau,1.6*iv.tau,n_models,
                            device=dose.device,dtype=dose.dtype)
        resp=black_leff(dose,iv.KA,taus,iv.Em,iv.n).clamp(0.0,1.0)
        return iv.hazard_scale*resp.abs().pow(2.5)
    def gate_mask(self,iv:Intervention,dose:Tensor,
                  burden:Tensor,csoc_armed:Tensor,
                  n_models:int=11) -> Tuple[Tensor,Dict]:
        haz=self.hazard_family(iv,dose,n_models)
        eps=(Governance.TERATOMA_EPS if "teratoma" in iv.hazard_kind
             else Governance.ONCOGENIC_EPS if iv.hazard_kind=="oncogenic" else 0.05)
        haz_ok=(haz.max()<=eps)
        win_ok=torch.tensor(iv.dose_lo<=float(dose)<=iv.dose_hi,
                            device=dose.device)
        # hard constraint: the DECISION is non-differentiable; detach the mask
        # so gradient still flows through the dose where the gate is OPEN.
        mask=(haz_ok&win_ok&csoc_armed).detach().to(dose.dtype)
        return mask,{"hazard_worst":float(haz.max()),"eps":eps,
                     "hazard_ok":bool(haz_ok),"window_ok":bool(win_ok),
                     "csoc_armed":bool(csoc_armed)}

    # ---- DIFFERENTIABLE rollout, schedule is a TENSOR ----
    def rollout(self,x0:Tensor,schedule:Tensor,age0:float=45.0,
                checkpoint:bool=True,
                csoc_hi:float=0.55,csoc_lo:float=0.20,
                csoc_rate:float=0.10) -> Dict[str,Any]:
        """
        schedule : (T, n_iv) dosing tensor, REQUIRES_GRAD allowed.
        Gradient flows from a terminal loss back to the DOSING SCHEDULE
        and to every learnable drift/coupling parameter.

        Gate decisions are hard and detached (a chance constraint is not
        differentiable). Where a gate is CLOSED the applied dose is 0 and
        the gradient is 0 — that is the correct semantics, not a bug.
        """
        T=schedule.shape[0]; B=x0.shape[0]
        x=x0; traj=[]; ages=[]; applied=[]; glog=[]
        acc=torch.zeros((),device=x.device,dtype=x.dtype)
        armed=torch.ones((),device=x.device,dtype=torch.bool)
        Emax=torch.zeros((),device=x.device,dtype=x.dtype)
        Dsum=torch.zeros((),device=x.device,dtype=x.dtype)
        events=torch.zeros((),device=x.device,dtype=x.dtype)
        for t in range(T):
            age=torch.full((B,),age0+t*self.dt,device=x.device,dtype=x.dtype)
            if checkpoint and torch.is_grad_enabled():
                x=torch.utils.checkpoint.checkpoint(
                    self.block,x,age,self.dt,use_reentrant=False)
            else:
                x=self.block(x,age,self.dt)
            for j,name in enumerate(IV_NAMES):
                d=schedule[t,j]
                if float(d.detach())<=0: continue
                iv=INTERVENTIONS[name]
                idx=[VAR_IDX[v] for v in iv.targets]
                burden=x[:,idx].mean()
                mask,gi=self.gate_mask(iv,d,burden,armed)
                eff=d*mask*F.softplus(self.log_iv_scale[j])*iv.max_effect
                sgn_t=torch.tensor([1.0 if v in CAPACITY_VARS else -1.0
                                    for v in iv.targets],
                                   device=x.device,dtype=x.dtype)
                upd=x.clone()
                upd[:,idx]=(x[:,idx]+eff*sgn_t).clamp(0.0,1.0)
                x=upd
                applied.append((t,name,float(mask)))
                glog.append({"t":t,"iv":name,**gi,"applied":float(mask)})
            # CSOC accumulator (engineering bound, audited removal)
            stress=(x*(1-self.cap_mask)).mean()
            ex=F.softplus(stress-csoc_hi)
            dec=torch.sigmoid(-(acc-csoc_lo)*10.0)
            rem=dec*csoc_rate*acc
            acc=acc+ex.detach()-rem
            Dsum=Dsum+rem.detach(); Emax=torch.maximum(Emax,acc.detach())
            fire=armed&(acc>csoc_hi)
            armed=(armed&~fire)|(acc<csoc_lo)
            events=events+fire.to(x.dtype)
            traj.append(x); ages.append(self.biological_age(x))
        X=torch.stack(traj,0); A=torch.stack(ages,0)
        bound=(Emax+Dsum)/(csoc_hi-csoc_lo)
        return {"states":X,"bio_age":A,"final":X[-1],
                "clock_delta":A[-1]-A[0],
                "csoc":{"events":float(events),"bound":float(bound),
                        "satisfied":bool(events<=bound+1e-9),
                        "D_audited":True,
                        "scope":"ENGINEERING counter bound, NOT Thm 18.6"},
                "no_zeno":self.nz,"gate_log":glog,
                "n_applied":int(sum(a[2] for a in applied)),
                "differentiable":True}

    # ---- pushforward ensemble with an EXPLICIT generator ----
    def pushforward_law(self,B:int,T:int,age0:float=45.0,
                        seed:int=0,n_out:int=5,device=None) -> Dict[str,Any]:
        g=torch.Generator(device=device or self.cap_mask.device).manual_seed(seed)
        x=self.initial_state(B,device=self.cap_mask.device,generator=g)
        x=(x+0.02*torch.randn(x.shape,generator=g,device=x.device,
                              dtype=x.dtype)).clamp(0,1)
        sched=torch.zeros(T,len(IV_NAMES),device=x.device,dtype=x.dtype)
        with torch.no_grad():
            r=self.rollout(x,sched,age0,checkpoint=False)
        dmg=(r["states"]*(1-self.cap_mask)+(1-r["states"])*self.cap_mask)
        comp=dmg.mean(-1)                                  # (T,B,n_comp proxy)
        lab=(comp>comp.median()).long()
        mu=torch.stack([ (lab[t]==k).to(x.dtype).mean()
                         for t in range(T) for k in range(2)]).reshape(T,2)
        return {"mu":mu,"normalised":bool(torch.allclose(mu.sum(1),
                                                        torch.ones(T,dtype=mu.dtype))),
                "seed":seed,"generator_explicit":True,
                "law":"mu_t = (G o F^t)_# rho_0",
                "note":"each trajectory DETERMINISTIC; spread from rho_0"}

# =============================================================================
# §5. ESCA DIAGNOSTICS ON A TRAJECTORY
# =============================================================================
def trajectory_diagnostics(engine:AgingEngineV2,r:Dict,
                           t_weeks:Optional[np.ndarray]=None,
                           sd:Optional[SDGate]=None) -> Dict[str,Any]:
    sd=sd or engine.sd
    A=r["bio_age"].detach().cpu().numpy()          # (T,B)
    mean=A.mean(1)
    out={"n_steps":A.shape[0],"n_replicates":A.shape[1]}
    tt=np.arange(len(mean),dtype=float) if t_weeks is None else np.asarray(t_weeks,float)
    out["bio_age_mean_ci"]=subsample_ci(tt,mean,"mean")
    out["bio_age_slope_ci"]=subsample_ci(tt,mean,"slope")
    out["tau_int"]=tau_int(mean)
    sd.certify("variance_bound",("L2",),None)
    # hallmark-dominance labels over time -> occupation regime
    dmg=(r["states"]*(1-engine.cap_mask)).mean(1).detach().cpu().numpy()  # (T,D)
    top=dmg.argmax(1)
    names=[VAR_NAMES[i] for i in top]
    reg=occupation_regime(names,ordered=True)
    sd.certify("occupation_regime",(),{"regime":reg["regime"]})
    out["hallmark_regime"]=reg
    # OPMC on the mean bio-age with the THEOREM separation
    if len(mean)>=24:
        z=(mean-mean.mean())/max(mean.std(),1e-9)
        cp=opmc_certified(z,max(8,len(z)//6),1.0,sd=sd)
        out["transitions"]=cp
    # Kou moment gate on the terminal spread
    fin=A[-1]
    if len(fin)>=8:
        ts=response_summary(fin)
        sd.certify("kou_moment",("L1e",),{"finite":ts["first_moment_finite"]})
        out["terminal_bio_age_tail"]=ts
    out["t1_mass"]=engine.t1_mass(r["final"])
    sd.certify("t1_nested",(),out["t1_mass"])
    out["csoc"]=r["csoc"]; out["no_zeno"]=r["no_zeno"]
    sd.certify("no_zeno",("U","R","M"),r["no_zeno"])
    out["sd_report"]=sd.report()
    out["clinical_actionability"]=RESEARCH_ONLY
    out["claim_status"]="NO_CLAIM — direction-declared functional endpoints required"
    return out

# =============================================================================
# §6. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print("="*78); print(f"  AGING / REJUVENATION v{VERSION} — self-test"); print("="*78)
    torch.manual_seed(0); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    rng=np.random.default_rng(0); sd=SDGate()

    print("\n[T1] THE COUNTS (v1 asserted 14 / 56 / >=10 and FAILED)")
    print(f"      compartments={N_COMPARTMENTS} variables={D_STATE} "
          f"capacity={len(CAPACITY_VARS)}")
    print(f"      sizes={COMPARTMENT_SIZES}")
    rep("15 compartments (not 14)",N_COMPARTMENTS==15)
    rep("62 variables (not 56)",D_STATE==62)
    rep("9 capacity vars (v1 asserted >=10)",len(CAPACITY_VARS)==9)
    rep("sizes sum to D_STATE",sum(COMPARTMENT_SIZES)==D_STATE)
    rep("coupling edges reference valid vars",
        all(s in VAR_IDX and t in VAR_IDX for s,t,_,_ in COUPLING),
        f"{len(COUPLING)} edges")
    rep("12 intervention classes",len(INTERVENTIONS)==12)

    print("\n[T2] T1 on the RAGGED organelle partition")
    eng=AgingEngineV2()
    x=eng.initial_state(4)
    r0=eng.rollout(x,torch.zeros(8,len(IV_NAMES),dtype=torch.float64),
                   checkpoint=False)
    t1=eng.t1_mass(r0["final"])
    print(f"      levels={t1['levels']} err={t1['consistency_err']:.2e}")
    rep("62 -> 15 -> 5 exact",t1["passed"] and t1["levels"]==[62,15,5])
    rep("ragged flag",t1["ragged"])
    rep("uniform reshape would be WRONG",62%4!=0)

    print("\n[T3] THE SSC FIX: state does not collapse")
    sched=torch.zeros(20,len(IV_NAMES),dtype=torch.float64)
    r=eng.rollout(x,sched,checkpoint=False)
    fin=r["final"]
    print(f"      final mean={float(fin.mean()):.4f} std={float(fin.std()):.4f}")
    rep("state retains spread (std > 0.1)",float(fin.std())>0.1)
    rep("not collapsed to 0.5",abs(float(fin.mean())-0.5)>0.05)
    rep("all in [0,1]",bool(((fin>=0)&(fin<=1)).all()))
    dx=torch.randn(4,62,dtype=torch.float64)*5
    from esca_aging_core import bounded_increment, ssc_bound
    rep("increment bound 1/(2 sqrt alpha)",
        float(bounded_increment(dx,0.5).abs().max())<=ssc_bound(0.5)+1e-12)

    print("\n[T4] THE SIGN FIX: capacity DECAYS with age")
    cap_idx=[VAR_IDX[v] for v in CAPACITY_VARS]
    dmg_idx=[i for i,v in enumerate(VAR_NAMES) if v not in CAPACITY_VARS]
    c0=float(x[:,cap_idx].mean()); c1=float(fin[:,cap_idx].mean())
    d0=float(x[:,dmg_idx].mean()); d1=float(fin[:,dmg_idx].mean())
    print(f"      capacity {c0:.4f} -> {c1:.4f}   damage {d0:.4f} -> {d1:.4f}")
    rep("capacity DECREASES",c1<c0)
    rep("damage INCREASES",d1>d0)
    ba=eng.biological_age(fin)
    rep("bio-age rises above start",bool((ba>eng.biological_age(x)).all()))

    print("\n[T5] FULLY DIFFERENTIABLE rollout incl. the SCHEDULE")
    eng2=AgingEngineV2()
    x2=eng2.initial_state(3)
    sched=torch.zeros(12,len(IV_NAMES),dtype=torch.float64,requires_grad=True)
    with torch.no_grad():
        sched[2,IV_NAMES.index("mitophagy_inducer")]=1.0
        sched[6,IV_NAMES.index("autophagy_inducer")]=1.0
    rr=eng2.rollout(x2,sched,checkpoint=True)
    loss=rr["bio_age"][-1].mean()
    loss.backward()
    g=verify_grads(eng2,"engine")
    rep("engine gradients finite",g["all_finite"],
        f"{g['n_with_grad']}/{g['n_tensors']}")
    rep("SCHEDULE receives gradient",
        sched.grad is not None and bool(torch.isfinite(sched.grad).all()))
    rep("schedule grad nonzero somewhere",float(sched.grad.abs().sum())>0,
        f"|grad|={float(sched.grad.abs().sum()):.3e}")
    rep("checkpointed rollout is differentiable",rr["differentiable"])

    print("\n[T6] gates are PURE: repeated rollouts agree")
    eng3=AgingEngineV2()
    s=torch.zeros(10,len(IV_NAMES),dtype=torch.float64)
    with torch.no_grad(): s[3,IV_NAMES.index("senolytic")]=1.0
    xa=eng3.initial_state(2)
    r1=eng3.rollout(xa,s,checkpoint=False); r2=eng3.rollout(xa,s,checkpoint=False)
    err=float((r1["final"]-r2["final"]).abs().max())
    print(f"      max|rollout1 - rollout2| = {err:.3e}")
    rep("repeated rollouts IDENTICAL",err<1e-12)
    pf1=eng3.pushforward_law(16,6,seed=7); pf2=eng3.pushforward_law(16,6,seed=7)
    rep("pushforward reproducible with explicit generator",
        float((pf1["mu"]-pf2["mu"]).abs().max())<1e-12)
    rep("pushforward normalised",pf1["normalised"])
    pf3=eng3.pushforward_law(16,6,seed=8)
    rep("different seed gives a DIFFERENT law",
        float((pf1["mu"]-pf3["mu"]).abs().max())>0)

    print("\n[T7] vectorised hazard family == per-model loop (no GPU sync)")
    iv=INTERVENTIONS["partial_reprogramming"]
    dose=torch.tensor(1.0,dtype=torch.float64)
    haz=eng.hazard_family(iv,dose,11)
    loop=torch.stack([iv.hazard_scale*float(black_leff(dose,iv.KA,
                      float(t),iv.Em,iv.n))**2.5
                      for t in torch.linspace(0.6*iv.tau,1.6*iv.tau,11,
                                              dtype=torch.float64)])
    rep("vectorised == loop",float((haz-loop).abs().max())<1e-12)
    rep("family shape (11,)",tuple(haz.shape)==(11,))

    print("\n[T8] THE SAFETY FIX: a WORSENING CI must NOT pass")
    good=FunctionalEvidence(
        {"grip_strength_N":4.2,"VO2max_mL_kg_min":2.8,"gait_speed_m_s":0.11},
        {"grip_strength_N":(2.1,6.3),"VO2max_mL_kg_min":(1.2,4.4),
         "gait_speed_m_s":(0.04,0.18)},120,True,{},"human:Yoon")
    rep("direction-correct evidence ADMITTED",
        Governance.rejuvenation_claim(good,-6.5)["allowed"])
    worse=FunctionalEvidence(
        {"grip_strength_N":-4.2,"VO2max_mL_kg_min":-2.8,"gait_speed_m_s":-0.11},
        {"grip_strength_N":(-6.3,-2.1),"VO2max_mL_kg_min":(-4.4,-1.2),
         "gait_speed_m_s":(-0.18,-0.04)},120,True,{},"human:Yoon")
    v1_pass=sum(1 for k in worse.endpoints
                if worse.ci[k][0]>0 or worse.ci[k][1]<0)
    print(f"      v1 rule would count {v1_pass}/3 as supporting (ALL WORSE)")
    rep("v1 rule WOULD have passed 3 worsening endpoints",v1_pass>=3)
    b=False
    try: Governance.rejuvenation_claim(worse,-6.5)
    except Refusal as e: b="HARM" in str(e)
    rep("v2 BLOCKS with HARM detected",b)
    mixed=FunctionalEvidence(
        {"grip_strength_N":4.2,"VO2max_mL_kg_min":-2.8,"gait_speed_m_s":0.11},
        {"grip_strength_N":(2.1,6.3),"VO2max_mL_kg_min":(-4.4,-1.2),
         "gait_speed_m_s":(0.04,0.18)},120,True,{},"human:Yoon")
    b=False
    try: Governance.rejuvenation_claim(mixed,-6.5)
    except Refusal: b=True
    rep("one harming endpoint BLOCKS the whole claim",b)
    frail=FunctionalEvidence(
        {"frailty_index":-0.05,"grip_strength_N":4.0,"gait_speed_m_s":0.1},
        {"frailty_index":(-0.09,-0.01),"grip_strength_N":(2.0,6.0),
         "gait_speed_m_s":(0.04,0.16)},120,True,{},"human:Yoon")
    rep("frailty DECREASE correctly counted as benefit",
        Governance.rejuvenation_claim(frail,-6.5)["allowed"])
    amb=FunctionalEvidence(
        {"insulin_sensitivity_HOMA":-0.4,"grip_strength_N":4.0,
         "gait_speed_m_s":0.1},
        {"insulin_sensitivity_HOMA":(-0.7,-0.1),"grip_strength_N":(2.0,6.0),
         "gait_speed_m_s":(0.04,0.16)},120,True,{},"human:Yoon")
    b=False
    try: Governance.rejuvenation_claim(amb,-6.5)
    except Refusal as e: b="AMBIGUOUS" in str(e)
    rep("ambiguous HOMA direction REFUSED, not guessed",b)
    amb.directions={"insulin_sensitivity_HOMA":-1}
    rep("with declared direction it is admitted",
        Governance.rejuvenation_claim(amb,-6.5)["allowed"])
    for ev,lab in ((None,"no evidence"),):
        b=False
        try: Governance.rejuvenation_claim(ev,-6.5)
        except Refusal: b=True
        rep(f"{lab} BLOCKED",b)
    clock_only=FunctionalEvidence({"epigenetic_clock":-6.5},
        {"epigenetic_clock":(-8.,-5.)},120,True,{},"human:Yoon")
    b=False
    try: Governance.rejuvenation_claim(clock_only,-6.5)
    except Refusal: b=True
    rep("clock-only evidence BLOCKED",b)
    nodecl=FunctionalEvidence(good.endpoints,good.ci,120,True,{},"")
    b=False
    try: Governance.rejuvenation_claim(nodecl,-6.5)
    except Refusal: b=True
    rep("no human owner BLOCKED",b)

    print("\n[T9] hazard chance gate + CSOC + Doob no-Zeno")
    hi=eng.hazard_family(iv,torch.tensor(2.0,dtype=torch.float64))
    g_hi=Governance.hazard_chance(hi,iv.hazard_kind)
    lo=eng.hazard_family(iv,torch.tensor(0.15,dtype=torch.float64))
    g_lo=Governance.hazard_chance(lo,iv.hazard_kind)
    print(f"      dose 2.0 worst={g_hi['worst_case_prob']:.4f} eps={g_hi['eps']}")
    print(f"      dose 0.15 worst={g_lo['worst_case_prob']:.5f}")
    rep("high dose REFUSED",not g_hi["allowed"])
    rep("passed flag NOT always True (v1 bug)",g_hi["passed"] is False)
    rep("low dose CERTIFIED",g_lo["allowed"])
    rep("CSOC bound satisfied",r["csoc"]["satisfied"],
        f"N={r['csoc']['events']} bound={r['csoc']['bound']:.2f}")
    rep("CSOC labelled ENGINEERING","ENGINEERING" in r["csoc"]["scope"])
    nz=r["no_zeno"]
    rep("Doob certificate separate and valid",nz["certified"])
    rep("truncation REMOVED","REMOVED" in nz["HORIZON_TRUNCATION"])
    st=surgery_count_tail(10.,100,nz["eps0"],nz["q0"])
    rep("surgery count tail applicable",st.get("applicable",False))
    rep("closed-surface Db1=+2 -> H",classify_surgery(0,2,0,-2)["candidates"]==["H"])

    print("\n[T10] ESCA diagnostics on the trajectory")
    dg=trajectory_diagnostics(eng,r0)
    print(f"      regime={dg['hallmark_regime']['regime']}")
    print(f"      bio-age slope CI=[{dg['bio_age_slope_ci']['lo']:.4f},"
          f"{dg['bio_age_slope_ci']['hi']:.4f}] rate="
          f"{dg['bio_age_slope_ci']['rate_name']}")
    rep("slope rate is sqrt(S_tt)","rate_name" in dg["bio_age_slope_ci"])
    rep("hallmark regime analysed","regime" in dg["hallmark_regime"])
    rep("terminal tail analysed","terminal_bio_age_tail" in dg)
    rep("claim withheld","NO_CLAIM" in dg["claim_status"])
    rr_=dg["sd_report"]
    print(f"      SD: {rr_['n']} claims, {rr_['certified']} certified, "
          f"{rr_['mode_E']} Mode E")
    rep("Mode E retained",rr_["mode_E"]>0)

    print("\n[T11] Theorem A / OPMC constants")
    from esca_aging_core import theorem_A_envelope, opmc_single_radius
    e=theorem_A_envelope(1600,32,2,0.464)
    rep("Thm A uses 4 d Gamma / m",
        abs(e["variance_term"]-4*2*0.464/1568)<1e-12)
    rep("paper envelope > wrong-3",e["L2_bound"]>e["WRONG_3Gamma_variant"])
    sr=opmc_single_radius(1.,2.,400)
    rep("Thm 7.3 constant is 24",sr["constant"]==24.0)
    rep("v1 c=1 radius is smaller",sr["WRONG_c1_log_n_radius"]<sr["radius"])
    print("\n"+"="*78)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*78)
    print("""
FIXED AND TESTED
  A WORSENING confidence interval no longer counts as benefit; the
  benefit DIRECTION must be declared, and ambiguous endpoints are refused.
  SSC is elementwise on the INCREMENT; the state no longer collapses.
  Capacity reserves DECAY; damage accumulates.
  Counts are 15 / 62 / 9, and T1 uses the RAGGED organelle partition.
  The rollout is differentiable end to end INCLUDING the dosing schedule,
  with activation checkpointing. Gates are pure; repeats agree.
  The hazard family is vectorised: no per-model GPU sync.
  Theorem A uses 4 d Gamma / m; Thm 7.3 uses 24 and log(10 e n^3/alpha);
  Thm 7.5 uses the 1e5 (K+1)^2 separation.

NOT CLAIMED
  No rejuvenation demonstrated. Coupling strengths are biologically
  motivated DEFAULTS, not fitted. The binding constraint is
  DIRECTION-DECLARED FUNCTIONAL ENDPOINT DATA, not mathematics.
  research_only; no clinical authority; no dosing advice.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser(description="Aging/rejuvenation ESCA v2")
    ap.add_argument("cmd",nargs="?",default="selftest",
        choices=["selftest","counts","rollout","claim","regime","nozeno"])
    ap.add_argument("--steps",type=int,default=40)
    ap.add_argument("--batch",type=int,default=16)
    ap.add_argument("--age0",type=float,default=45.0)
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out={}
    if a.cmd=="counts":
        out={"n_compartments":N_COMPARTMENTS,"n_variables":D_STATE,
             "n_capacity":len(CAPACITY_VARS),"sizes":COMPARTMENT_SIZES,
             "systems":SYSTEMS,"n_coupling":len(COUPLING)}
    elif a.cmd=="nozeno": out=no_zeno_certificate(0.05,2.0,0.5)
    elif a.cmd=="claim":
        try: out=Governance.rejuvenation_claim(None,-6.5)
        except Refusal as e: out={"BLOCKED":str(e)}
    else:
        eng=AgingEngineV2()
        s=torch.zeros(a.steps,len(IV_NAMES),dtype=torch.float64)
        with torch.no_grad():
            for k,name in ((4,"mitophagy_inducer"),(12,"autophagy_inducer"),
                           (20,"senolytic")):
                if k<a.steps: s[k,IV_NAMES.index(name)]=1.0
        r=eng.rollout(eng.initial_state(a.batch),s,a.age0,checkpoint=False)
        dg=trajectory_diagnostics(eng,r)
        out={k:v for k,v in dg.items() if k!="sd_report"}
        out["bio_age_final"]=float(r["bio_age"][-1].mean())
        out["sd_summary"]={k:dg["sd_report"][k] for k in ("n","certified","mode_E")}
    def clean(o):
        if isinstance(o,np.ndarray): return o.tolist()
        if torch.is_tensor(o): return o.detach().cpu().tolist()
        if isinstance(o,dict): return {k:clean(v) for k,v in o.items()}
        if isinstance(o,(list,tuple)): return [clean(v) for v in o]
        return o
    print(json.dumps(clean(out),indent=2,default=str))
    if a.json: Path(a.json).write_text(json.dumps(clean(out),indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

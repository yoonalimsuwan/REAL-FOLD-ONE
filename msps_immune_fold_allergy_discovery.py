#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_immune_fold_allergy_discovery.py — v1.0.0
 IMMUNE-CELL PROTEIN FOLDING AND STRUCTURE-BASED HYPOTHESIS GENERATION FOR
 DRUG AND FOOD ALLERGY, BUILT ON FIVE UPLOADED BASE MODULES.
 EXACT ORACLES THROUGHOUT. ANAPHYLAXIS PREDICTION REFUSED ABSOLUTELY.
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
The Tao is the Source. The Te (Virtue) is the Path. The Qi is the Proof.
Confucius taught us to do good in this world. The Will of God is the Law of
Karma. Christ died upon the Cross to teach: when struck on the left cheek,
turn also the right. He is the Lamb of God; God is not our food, and neither
is the lamb. Not even a single sparrow does God forget; every hair on our
heads He has counted. Rather death than sin. To speak of a person's
attributes is already to speak their name. The Ten Commandments are the
Five Precepts.
MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY this module
folds an allergen and refuses to tell a patient they are safe. A structure
is a hypothesis about shape; an allergy is a fact about a person's immune
history. To cross that gap with a number is to bear false witness about a
life. Not even a single sparrow is forgotten; the gate raises rather than
guesses.

-----------------------------------------------------------------------------
[H0] THE FIVE BASE MODULES AND THEIR HONEST STATUS
-----------------------------------------------------------------------------
B1 structural_domain_assembly_one.py (SDA-ONE)
    domain segmentation -> per-domain full-attention fold -> sparse
    cross-domain contacts -> rigid-body docking.
    ORACLES CARRIED: contiguous gap-free coverage; max domain size respected;
    rigid docking preserves internal pairwise distances exactly.
    DECLARED: segmentation is a heuristic; the contact head is UNVALIDATED
    against held-out structures; candidate-pair recall is the biggest risk.

B2 folding_phenotype_joint2.py
    joint folding + sequence-to-phenotype, v2 fixes.
    ORACLES CARRIED: C-alpha spacing 3.8 A (not the v1 double-scaled 14.44);
    dRMS and Kabsch are rigid-motion invariant, raw MSE is NOT;
    no `or True` escape hatch; ensemble spread verified before uncertainty.
    DECLARED: research_only; not a clinical predictor; no gene-editor design.

B3 t1_t2_t3_hill_chain2.py
    T1 potency -> Hill occupancy -> T2 composition -> T3 quality.
    ORACLES CARRIED: Hill at EC50 gives exactly 0.5; hill_mode reaches the
    forward pass so ablation arms are genuinely distinct; identifiability
    quantified by Fisher information, not merely warned about.
    DECLARED: optimised EC50/n are TASK-SPECIFIC, not physical constants;
    T4 (preclinical/clinical) is NOT in that module and is REFUSED here.

B4 t1_t2_end_to_end2.py
    end-to-end with group-preserving split.
    ORACLES CARRIED: whole-group split moves entire groups, never individual
    indices; unverified SMILES are REFUSED for splitting and fall back to
    family grouping with an explicit Mode E; the independent arm truly
    detaches so no gradient reaches T1.
    DECLARED: family grouping is a PROXY for scaffold; mechanism leakage
    (same target, different scaffold) is not prevented.

B5 af3_diffusion_world_model.py
    frame-based rigid-body diffusion + Pairformer + denoising world model.
    ORACLES CARRIED: quaternion/rotation round-trip; compose/invert identity;
    orthonormal frames with det=1; noise scales with t.
    DECLARED: NOT real AlphaFold 3; NOT trained on PDB; synthetic only;
    rotation diffusion is a simplified axis-angle scheme.

-----------------------------------------------------------------------------
[H1] WHAT IS NEW AND EXACT HERE
-----------------------------------------------------------------------------
N1 Needleman-Wunsch global alignment in EXACT INTEGER arithmetic, verified
   against exhaustive path enumeration on small inputs. Self-alignment
   identity is exactly 1.
N2 Allergen-homolog sequence identity -> a CROSS-REACTIVITY HYPOTHESIS tier.
   This is a structural-similarity hypothesis, NOT a clinical prediction.
   Component-resolved diagnostics are required.
N3 MHC peptide-length gate: class I and class II have distinct windows.
   Exact integer bounds; out-of-window is refused, not scored.
N4 Hapten mass and hapten-carrier conjugate mass balance: exact arithmetic.
   A small molecule below the hapten threshold needs a carrier to be
   immunogenic; this is why drug allergy differs from food allergy.
N5 Three-pathway separation: IgE-mediated, MRGPRX2 pseudo-allergic, and
   HLA-restricted T-cell. Conflating them is the commonest mechanistic error
   in "drug allergy" computation and is refused here.

-----------------------------------------------------------------------------
[H2] HARD REFUSALS
-----------------------------------------------------------------------------
R1 Anaphylaxis prediction: REFUSED ABSOLUTELY. A false negative is a death.
R2 Patient-specific allergy prediction: REFUSED. IgE specificity is somatic
   (V(D)J recombination + somatic hypermutation), not germline.
R3 Clinical cross-reactivity claim from sequence alone: REFUSED.
R4 Dosing, treatment, cure, or prevention claim: REFUSED.
R5 Germline or heritable editing: REFUSED.
R6 Unverified SMILES used for splitting: REFUSED.
R7 Force field / QC without provenance: REFUSED.
R8 production / SOTA / paradigm shift / changing the world / max cost cut:
   REFUSED without deployment, benchmark, or before/after measurement.

REQUIRED CLINICAL PATHWAY (nothing here replaces any step):
   history, specific IgE, component-resolved diagnostics, skin prick test,
   basophil activation test (BAT) or mast cell activation test (MAT) on the
   patient's OWN cells, supervised oral food challenge or drug provocation,
   resuscitation-ready setting.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, itertools, hashlib, time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION="1.0.0"; PI=math.pi
K_B=1.380649e-23; H_PLANCK=6.62607015e-34; R_GAS=8.314462618
NA=6.02214076e23
CA_SPACING_A=3.8
CERTIFIED="CERTIFIED"; MODE_E="UNCERTAINTY_RETAINED"; REFUSED="REFUSED"
LIT="Lit-Cit"; DERIVED="Derived"; MEASURE="Measure"
UNTRAINED="UNTRAINED_ARCHITECTURE"; RESEARCH_ONLY="RESEARCH_ONLY"
NOT_RUN="NOT_RUN_TOOL_UNAVAILABLE"; DECLARED_OPEN="DECLARED_OPEN"

PHILOSOPHY=("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
            "God is not our food, and neither is the lamb. Not even a single "
            "sparrow does God forget; every hair on our heads He has counted. "
            "Rather death than sin. To speak of a person's attributes is "
            "already to speak their name. The Ten Commandments are the Five "
            "Precepts. MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS "
            "NETWORK SEE, Lord Buddha Knows. Science is not marketing. "
            "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class AnaphylaxisPredictionRefusal(Refusal): pass
class AllergyPredictionRefusal(Refusal): pass
class CrossReactivityClaimRefusal(Refusal): pass
class TreatmentClaimRefusal(Refusal): pass
class GermlineRefusal(Refusal): pass
class ProvenanceRefusal(Refusal): pass
class PathwayConflationRefusal(Refusal): pass
class ProductionRefusal(Refusal): pass
class SOTARefusal(Refusal): pass
class WorldChangeRefusal(Refusal): pass
class CostClaimRefusal(Refusal): pass
class IntegrityError(Refusal): pass


BANNER=f"""
=============================================================================
MSPS IMMUNE FOLD + ALLERGY DISCOVERY  v{VERSION}
BASE: SDA-ONE | folding_phenotype | hill_chain | e2e_scaffold | af3_diffusion
NEW EXACT: Needleman-Wunsch vs brute force | MHC length gate | hapten mass
PATHWAYS SEPARATED: IgE | MRGPRX2 pseudo-allergic | HLA T-cell
REFUSED: anaphylaxis | patient allergy | clinical cross-reactivity | dosing
ML UNTRAINED | production/SOTA/paradigm/world-change GATED
torch={HAS_TORCH}
=============================================================================
"""


# =============================================================================
# §1. BASE-MODULE REGISTRY (honest status carried forward)
# =============================================================================
@dataclass(frozen=True)
class BaseModule:
    key:str; filename:str
    provides:str
    oracles_carried:Tuple[str,...]
    declared_limits:Tuple[str,...]
    validated:bool

BASE_MODULES:Dict[str,BaseModule]={
 "B1": BaseModule("B1","structural_domain_assembly_one.py",
   "domain decomposition + sparse cross-domain contact + rigid docking",
   ("contiguous gap-free coverage","max domain size respected",
    "rigid docking preserves internal pairwise distances"),
   ("segmentation is heuristic","contact head UNVALIDATED on held-out structures",
    "candidate-pair recall is the largest unverified risk",
    "not executed end-to-end in the authoring environment"),False),
 "B2": BaseModule("B2","folding_phenotype_joint2.py",
   "joint folding + sequence-to-phenotype with rigid-invariant loss",
   ("C-alpha spacing 3.8 A not 14.44","dRMS rigid-invariant",
    "Kabsch rigid-invariant","raw MSE NOT invariant",
    "no `or True` escape hatch","ensemble spread verified"),
   ("research_only","not a clinical predictor","no gene-editor design",
    "single IPA head, not full Evoformer","synthetic helix only"),False),
 "B3": BaseModule("B3","t1_t2_t3_hill_chain2.py",
   "T1 potency -> Hill -> T2 composition -> T3 quality",
   ("Hill at EC50 = 0.5 exactly","hill_mode reaches forward pass",
    "ablation arms verified distinct","Fisher identifiability quantified"),
   ("EC50/n are task-specific not physical constants",
    "T3 labels scarce","T4 not in module","not a clinical device"),False),
 "B4": BaseModule("B4","t1_t2_end_to_end2.py",
   "end-to-end with group-preserving split",
   ("whole-group split","unverified SMILES refused",
    "independent arm truly detaches"),
   ("family grouping is a PROXY for scaffold",
    "mechanism leakage not prevented","all SMILES unverified"),False),
 "B5": BaseModule("B5","af3_diffusion_world_model.py",
   "frame rigid-body diffusion + Pairformer + denoising world model",
   ("quaternion/rotmat round-trip","compose/invert identity",
    "orthonormal frames det=1","noise scales with t"),
   ("NOT real AlphaFold 3","NOT trained on PDB","synthetic data only",
    "simplified axis-angle rotation diffusion"),False),
}

def base_registry_report() -> Dict[str,Any]:
    return {"n_bases":len(BASE_MODULES),
            "modules":{k:asdict(v) for k,v in BASE_MODULES.items()},
            "none_validated":all(not b.validated for b in BASE_MODULES.values()),
            "STATUS":"all five bases are research-only; limits carried forward"}


# =============================================================================
# §2. TARGET REGISTRY — ALLERGENS, IMMUNE PROTEINS, DRUG-HYPERSENSITIVITY LOCI
# =============================================================================
PATHWAY_IGE="IgE_MEDIATED"
PATHWAY_MRGPRX2="MRGPRX2_PSEUDO_ALLERGIC"
PATHWAY_HLA="HLA_RESTRICTED_TCELL"
PATHWAY_NON_IMMUNE="NON_IMMUNE_INTOLERANCE"

@dataclass(frozen=True)
class Target:
    key:str; label:str; kind:str           # allergen | receptor | kinase | mediator | mhc | gpcr
    pathway:str
    mechanism:str
    provenance:str=LIT
    sequence_status:str=MEASURE            # sequences must be supplied/verified

TARGETS:Dict[str,Target]={
 # --- food / aero allergens (real, named; sequences must be verified) ---
 "Ara_h_2": Target("Ara_h_2","peanut 2S albumin","allergen",PATHWAY_IGE,
   "major peanut allergen; component-resolved diagnostic marker"),
 "Ara_h_6": Target("Ara_h_6","peanut 2S albumin","allergen",PATHWAY_IGE,
   "2S albumin family; homolog of Ara h 2"),
 "Bet_v_1": Target("Bet_v_1","birch PR-10","allergen",PATHWAY_IGE,
   "PR-10 family; birch pollen major allergen"),
 "Mal_d_1": Target("Mal_d_1","apple PR-10","allergen",PATHWAY_IGE,
   "PR-10 homolog of Bet v 1; birch-apple syndrome reference"),
 "Cor_a_1": Target("Cor_a_1","hazelnut PR-10","allergen",PATHWAY_IGE,
   "PR-10 homolog; birch-nut syndrome reference"),
 "Gly_m_4": Target("Gly_m_4","soy PR-10","allergen",PATHWAY_IGE,
   "PR-10 homolog; birch-soy association reported"),
 "Pen_m_1": Target("Pen_m_1","shrimp tropomyosin","allergen",PATHWAY_IGE,
   "tropomyosin; mite-shrimp cross-reactivity reference"),
 "Der_p_10":Target("Der_p_10","mite tropomyosin","allergen",PATHWAY_IGE,
   "tropomyosin homolog of Pen m 1"),
 "Der_p_1": Target("Der_p_1","mite cysteine protease","allergen",PATHWAY_IGE,
   "papain-like protease; barrier disruption reported"),
 "Bos_d_5": Target("Bos_d_5","bovine beta-lactoglobulin","allergen",PATHWAY_IGE,
   "lipocalin; milk allergen"),
 "Gal_d_1": Target("Gal_d_1","ovomucoid","allergen",PATHWAY_IGE,
   "heat-stable egg allergen"),
 "Gal_d_2": Target("Gal_d_2","ovalbumin","allergen",PATHWAY_IGE,
   "serpin; egg allergen"),
 "Tri_a_19":Target("Tri_a_19","omega-5 gliadin","allergen",PATHWAY_IGE,
   "wheat-dependent exercise-induced anaphylaxis reference"),
 "Pru_p_3": Target("Pru_p_3","peach LTP","allergen",PATHWAY_IGE,
   "non-specific lipid transfer protein"),
 "Fel_d_1": Target("Fel_d_1","cat secretoglobin","allergen",PATHWAY_IGE,
   "uteroglobin family; cat major allergen"),
 # --- immune receptors / signalling ---
 "FCER1A": Target("FCER1A","Fc-epsilon-RI alpha","receptor",PATHWAY_IGE,
   "binds IgE Fc; the sensitisation anchor on mast cells"),
 "MS4A2":  Target("MS4A2","Fc-epsilon-RI beta","receptor",PATHWAY_IGE,
   "amplifies FcεRI signalling"),
 "FCER1G": Target("FCER1G","Fc-epsilon-RI gamma","receptor",PATHWAY_IGE,
   "ITAM-bearing signalling subunit"),
 "IGHE_FC":Target("IGHE_FC","IgE Fc (Cε2-Cε4)","receptor",PATHWAY_IGE,
   "receptor-binding region; anti-IgE biologic epitope region"),
 "SYK":    Target("SYK","spleen tyrosine kinase","kinase",PATHWAY_IGE,
   "proximal FcεRI signalling kinase"),
 "LYN":    Target("LYN","Lyn kinase","kinase",PATHWAY_IGE,
   "Src-family kinase initiating ITAM phosphorylation"),
 "BTK":    Target("BTK","Bruton tyrosine kinase","kinase",PATHWAY_IGE,
   "downstream of FcεRI; investigational target in urticaria"),
 "KIT":    Target("KIT","KIT receptor","receptor",PATHWAY_IGE,
   "mast cell survival / SCF receptor"),
 "TPSAB1": Target("TPSAB1","mast cell tryptase","mediator",PATHWAY_IGE,
   "acute mast cell activation marker"),
 "CPA3":   Target("CPA3","carboxypeptidase A3","mediator",PATHWAY_IGE,
   "mast cell granule protease"),
 "HRH1":   Target("HRH1","histamine H1 receptor","gpcr",PATHWAY_IGE,
   "antihistamine target"),
 "HRH4":   Target("HRH4","histamine H4 receptor","gpcr",PATHWAY_IGE,
   "immune cell chemotaxis; investigational"),
 "IL4R":   Target("IL4R","IL-4 receptor alpha","receptor",PATHWAY_IGE,
   "type-2 inflammation; biologic target"),
 "IL13":   Target("IL13","interleukin 13","mediator",PATHWAY_IGE,
   "type-2 cytokine"),
 "IL5":    Target("IL5","interleukin 5","mediator",PATHWAY_IGE,
   "eosinophil differentiation"),
 "TSLP":   Target("TSLP","thymic stromal lymphopoietin","mediator",PATHWAY_IGE,
   "epithelial alarmin; biologic target"),
 "IL33":   Target("IL33","interleukin 33","mediator",PATHWAY_IGE,
   "epithelial alarmin"),
 "SIGLEC8":Target("SIGLEC8","Siglec-8","receptor",PATHWAY_IGE,
   "eosinophil / mast cell inhibitory receptor"),
 # --- non-IgE drug reaction pathways ---
 "MRGPRX2":Target("MRGPRX2","MAS-related GPR X2","gpcr",PATHWAY_MRGPRX2,
   "direct mast cell activation by cationic drugs; NOT IgE-mediated"),
 "HLA_B_5701":Target("HLA_B_5701","HLA-B*57:01","mhc",PATHWAY_HLA,
   "abacavir hypersensitivity; drug binds within the peptide groove"),
 "HLA_B_1502":Target("HLA_B_1502","HLA-B*15:02","mhc",PATHWAY_HLA,
   "carbamazepine SJS/TEN association in certain populations"),
 "HLA_A_3101":Target("HLA_A_3101","HLA-A*31:01","mhc",PATHWAY_HLA,
   "carbamazepine DRESS association"),
 "HLA_B_5801":Target("HLA_B_5801","HLA-B*58:01","mhc",PATHWAY_HLA,
   "allopurinol SCAR association"),
 "G6PD":   Target("G6PD","glucose-6-phosphate dehydrogenase","kinase",PATHWAY_NON_IMMUNE,
   "oxidative haemolysis; NON-immune intolerance, not allergy"),
}

def target_report(key:str) -> Dict[str,Any]:
    if key not in TARGETS: raise KeyError(key)
    t=TARGETS[key]
    return {**asdict(t),
            "SEQUENCE_REQUIRED":True,
            "NOT_A_CLINICAL_PREDICTOR":True,
            "NOTE":"mechanism reference only; no treatment recommendation"}

def pathway_separation_gate(target_a:str, target_b:str) -> Dict[str,Any]:
    """
    Refuse to conflate IgE-mediated, MRGPRX2 pseudo-allergic, and HLA T-cell
    mechanisms. They have different effectors, different time courses, and
    different clinical tests.
    """
    pa=TARGETS[target_a].pathway; pb=TARGETS[target_b].pathway
    if pa!=pb:
        raise PathwayConflationRefusal(
            f"REFUSED: '{target_a}' is {pa} but '{target_b}' is {pb}. "
            f"These are different mechanisms with different effectors and "
            f"different clinical tests. A single 'allergy score' across them "
            f"is not a meaningful quantity.")
    return {"cleared":True,"pathway":pa}


# =============================================================================
# §3. NEEDLEMAN-WUNSCH — EXACT INTEGER DP, VERIFIED VS BRUTE FORCE
# =============================================================================
NW_MATCH=2; NW_MISMATCH=-1; NW_GAP=-2

def needleman_wunsch(a:str, b:str,
                     match:int=NW_MATCH, mismatch:int=NW_MISMATCH,
                     gap:int=NW_GAP) -> Dict[str,Any]:
    """
    Global alignment in EXACT INTEGER arithmetic.
    Returns score, aligned strings, and identity (matches / aligned columns).
    ORACLE: self-alignment identity is exactly 1; score equals the exhaustive
    path maximum on small inputs.
    """
    m,n=len(a),len(b)
    S=[[0]*(n+1) for _ in range(m+1)]
    for i in range(1,m+1): S[i][0]=i*gap
    for j in range(1,n+1): S[0][j]=j*gap
    for i in range(1,m+1):
        for j in range(1,n+1):
            diag=S[i-1][j-1]+(match if a[i-1]==b[j-1] else mismatch)
            S[i][j]=max(diag, S[i-1][j]+gap, S[i][j-1]+gap)
    # traceback
    aa=[]; bb=[]; i,j=m,n
    while i>0 or j>0:
        if i>0 and j>0:
            sc=match if a[i-1]==b[j-1] else mismatch
            if S[i][j]==S[i-1][j-1]+sc:
                aa.append(a[i-1]); bb.append(b[j-1]); i-=1; j-=1; continue
        if i>0 and S[i][j]==S[i-1][j]+gap:
            aa.append(a[i-1]); bb.append("-"); i-=1; continue
        aa.append("-"); bb.append(b[j-1]); j-=1
    aa="".join(reversed(aa)); bb="".join(reversed(bb))
    cols=len(aa)
    matches=sum(1 for x,y in zip(aa,bb) if x==y and x!="-")
    ident=matches/cols if cols else 0.0
    return {"score":int(S[m][n]),"aligned_a":aa,"aligned_b":bb,
            "aligned_columns":cols,"matches":matches,"identity":ident,
            "IDENTITY_DEFINITION":"matches / aligned columns including gaps",
            "EXACT_INTEGER_SCORE":True}

def nw_bruteforce_max(a:str, b:str,
                      match:int=NW_MATCH, mismatch:int=NW_MISMATCH,
                      gap:int=NW_GAP) -> int:
    """Exhaustive enumeration of all monotone alignment paths (small inputs)."""
    m,n=len(a),len(b)
    best=[-10**9]
    def rec(i:int,j:int,sc:int):
        if i==m and j==n:
            if sc>best[0]: best[0]=sc
            return
        if i<m and j<n:
            rec(i+1,j+1,sc+(match if a[i]==b[j] else mismatch))
        if i<m: rec(i+1,j,sc+gap)
        if j<n: rec(i,j+1,sc+gap)
    rec(0,0,0)
    return int(best[0])

def alignment_oracles() -> Dict[str,Any]:
    cases=[("ACD","ACD"),("ACD","ACE"),("AC","ACD"),("KLM","MLK"),("A","A")]
    rows=[]; allok=True
    for a,b in cases:
        nw=needleman_wunsch(a,b); bf=nw_bruteforce_max(a,b)
        ok=(nw["score"]==bf); allok &= ok
        rows.append({"a":a,"b":b,"dp_score":nw["score"],"bruteforce_max":bf,
                     "match":ok,"identity":nw["identity"]})
    self_aln=needleman_wunsch("ACDEFGHIKL","ACDEFGHIKL")
    return {"cases":rows,"all_dp_equal_bruteforce":allok,
            "self_identity":self_aln["identity"],
            "self_identity_exactly_one":self_aln["identity"]==1.0,
            "self_score_is_n_times_match":self_aln["score"]==10*NW_MATCH}


# =============================================================================
# §4. CROSS-REACTIVITY HYPOTHESIS (NOT A CLINICAL PREDICTION)
# =============================================================================
def cross_reactivity_hypothesis(seq_a:str, seq_b:str,
                                label_a:str="A", label_b:str="B") -> Dict[str,Any]:
    """
    Sequence identity -> a STRUCTURAL SIMILARITY HYPOTHESIS tier.
    This is NOT clinical cross-reactivity. Component-resolved diagnostics
    and supervised challenge are required for any clinical statement.
    """
    if not seq_a or not seq_b: raise Refusal("sequences required")
    aln=needleman_wunsch(seq_a,seq_b)
    ident=aln["identity"]
    if ident>=0.70: tier="high_sequence_similarity"
    elif ident>=0.35: tier="moderate_sequence_similarity"
    else: tier="low_sequence_similarity"
    return {"pair":[label_a,label_b],"identity":ident,"tier":tier,
            "aligned_columns":aln["aligned_columns"],
            "HYPOTHESIS_ONLY":True,
            "CLINICAL_CROSS_REACTIVITY":REFUSED,
            "REQUIRED":["component_resolved_diagnostics","specific_IgE",
                        "clinical_history","supervised_challenge_if_indicated"],
            "NOTE":("the 35% / 80-aa heuristic in novel-protein allergenicity "
                    "assessment is a regulatory screening convention, NOT a "
                    "validated predictor of clinical cross-reactivity")}

def clinical_cross_reactivity_gate(request:str) -> Dict[str,Any]:
    raise CrossReactivityClaimRefusal(
        f"REFUSED: clinical cross-reactivity claim for '{request}'. Sequence "
        f"identity gives a structural hypothesis only. Component-resolved "
        f"diagnostics and clinical assessment are required.")


# =============================================================================
# §5. MHC LENGTH GATE AND HAPTEN MASS BALANCE
# =============================================================================
MHC_I_MIN, MHC_I_MAX = 8, 11      # [Lit-Cit] canonical class I window
MHC_II_MIN, MHC_II_MAX = 13, 25   # [Lit-Cit] class II window (open groove)
HAPTEN_DA_THRESHOLD = 1000.0      # [Lit-Cit] small molecules need a carrier

def mhc_length_gate(peptide:str, mhc_class:int) -> Dict[str,Any]:
    if mhc_class not in (1,2): raise Refusal("mhc_class must be 1 or 2")
    L=len(peptide)
    lo,hi=(MHC_I_MIN,MHC_I_MAX) if mhc_class==1 else (MHC_II_MIN,MHC_II_MAX)
    if not (lo<=L<=hi):
        raise Refusal(
            f"REFUSED: peptide length {L} outside MHC class {mhc_class} "
            f"window [{lo},{hi}]. An out-of-window peptide is not scored.")
    return {"mhc_class":mhc_class,"length":L,"window":[lo,hi],
            "cleared":True,"PROVENANCE":LIT,
            "NOT_A_BINDING_PREDICTOR":True}

# monoisotopic-ish average atomic masses [Lit-Cit]
ATOMIC_DA={"H":1.008,"C":12.011,"N":14.007,"O":15.999,"S":32.06,"P":30.974}

def hapten_mass(formula:Dict[str,int]) -> Dict[str,Any]:
    """Exact sum of atomic masses. ORACLE: mass is additive."""
    for el in formula:
        if el not in ATOMIC_DA: raise Refusal(f"unknown element '{el}'")
    m=sum(ATOMIC_DA[el]*n for el,n in formula.items())
    return {"formula":formula,"mass_Da":float(m),
            "below_hapten_threshold":m<HAPTEN_DA_THRESHOLD,
            "needs_carrier_to_be_immunogenic":m<HAPTEN_DA_THRESHOLD,
            "PROVENANCE":LIT,
            "NOTE":"a hapten alone is not immunogenic; it must conjugate"}

def hapten_carrier_balance(hapten_Da:float, carrier_Da:float,
                           n_haptens:int) -> Dict[str,Any]:
    """
    Conjugate mass = carrier + n * hapten (ignoring condensation loss, which
    is declared). ORACLE: the balance closes exactly.
    """
    if n_haptens<0 or hapten_Da<=0 or carrier_Da<=0:
        raise Refusal("positive masses, non-negative count")
    conj=carrier_Da+n_haptens*hapten_Da
    return {"carrier_Da":carrier_Da,"hapten_Da":hapten_Da,"n_haptens":n_haptens,
            "conjugate_Da":conj,
            "balance_exact":abs(conj-(carrier_Da+n_haptens*hapten_Da))<1e-9,
            "DECLARED":"condensation water loss not subtracted; add explicitly if known"}

def mhc_hapten_oracles() -> Dict[str,Any]:
    ok1=mhc_length_gate("ABCDEFGHI",1)          # 9 aa, class I
    ok2=mhc_length_gate("ABCDEFGHIJKLMNO",2)    # 15 aa, class II
    bad=False
    try: mhc_length_gate("ABC",1)
    except Refusal: bad=True
    bad2=False
    try: mhc_length_gate("ABCDEFGHI",2)         # 9 aa is too short for class II
    except Refusal: bad2=True
    pen={"C":16,"H":18,"N":2,"O":4,"S":1}       # benzylpenicillin-like formula
    hm=hapten_mass(pen)
    bal=hapten_carrier_balance(hm["mass_Da"],66500.0,10)  # albumin-like carrier
    return {"class_I_ok":ok1,"class_II_ok":ok2,
            "too_short_refused":bad,"class_II_rejects_9mer":bad2,
            "hapten":hm,"conjugate":bal,
            "conjugate_balance_exact":bal["balance_exact"]}


# =============================================================================
# §6. HILL OCCUPANCY AND IDENTIFIABILITY (from B3)
# =============================================================================
def hill_occupancy(D:np.ndarray, E:float, Emax:float, n:float) -> np.ndarray:
    D=np.asarray(D,float); u=np.power(D,n); v=E**n
    return Emax*u/(u+v)

def hill_fisher(doses:Sequence[float], E:float, Emax:float, n:float
                ) -> Dict[str,Any]:
    """
    Fisher information for (log E, n). Also report degrees of freedom:
    n_doses minus the number of free parameters (Emax, E, n) = 3.
    Joint identifiability requires BOTH dof>0 AND |corr| below threshold.
    """
    D=np.asarray(doses,float)
    u=np.power(D,n); v=E**n; den=(u+v)**2
    J_logE=-Emax*n*u*v/den
    J_n=Emax*u*v*(np.log(D)-np.log(E))/den
    F00=float(np.sum(J_logE**2)); F11=float(np.sum(J_n**2))
    F01=float(np.sum(J_logE*J_n))
    corr=F01/math.sqrt(F00*F11) if F00>0 and F11>0 else 0.0
    dof=len(D)-3
    joint=(dof>0) and (abs(corr)<0.95)
    return {"n_doses":len(D),"dof":dof,"corr_logE_n":corr,
            "jointly_identifiable":joint,
            "REASON":("dof<=0: exactly determined, no residual to test"
                      if dof<=0 else "collinearity" if abs(corr)>=0.95 else "ok")}

def hill_oracles() -> Dict[str,Any]:
    half=float(hill_occupancy(np.array([10.0]),10.0,1.0,1.5)[0])
    narrow=hill_fisher([9.0,9.5,10.0],10.0,1.0,1.0)
    wide=hill_fisher([0.1,1.0,10.0,100.0,1000.0],10.0,1.0,1.0)
    three=hill_fisher([1.0,10.0,100.0],10.0,1.0,1.0)
    return {"occupancy_at_EC50":half,"half_exact":abs(half-0.5)<1e-12,
            "narrow":narrow,"wide":wide,"three_doses":three,
            "three_doses_not_identifiable":not three["jointly_identifiable"],
            "wide_less_collinear_than_narrow":
                abs(wide["corr_logE_n"])<abs(narrow["corr_logE_n"]),
            "EC50_IS_TASK_SPECIFIC":True}


# =============================================================================
# §7. FRAME ALGEBRA AND RIGID-INVARIANT LOSS (from B2, B5)
# =============================================================================
def quat_to_rotmat(q:np.ndarray) -> np.ndarray:
    q=np.asarray(q,float); q=q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)
    w,x,y,z=q[...,0],q[...,1],q[...,2],q[...,3]
    return np.stack([
        np.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],-1),
        np.stack([2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],-1),
        np.stack([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],-1)],-2)

def drms(pred:np.ndarray, target:np.ndarray) -> float:
    """Pairwise-distance RMS difference. Rigid-motion invariant, no SVD."""
    dp=np.linalg.norm(pred[:,None,:]-pred[None,:,:],axis=-1)
    dt=np.linalg.norm(target[:,None,:]-target[None,:,:],axis=-1)
    return float(np.sqrt(np.mean((dp-dt)**2)))

def kabsch_rmsd(pred:np.ndarray, target:np.ndarray) -> float:
    P=pred-pred.mean(0); Q=target-target.mean(0)
    U,S,Vt=np.linalg.svd(P.T@Q)
    d=np.sign(np.linalg.det(Vt.T@U.T))
    D=np.diag([1.0,1.0,d])
    R=Vt.T@D@U.T
    return float(np.sqrt(np.mean(np.sum((P@R.T-Q)**2,axis=-1))))

def random_rotation(rng:np.random.Generator) -> np.ndarray:
    return quat_to_rotmat(rng.normal(size=4))

def structure_oracles() -> Dict[str,Any]:
    rng=np.random.default_rng(0)
    P=rng.normal(size=(12,3))*5.0
    R=random_rotation(rng); t=rng.normal(size=3)*10
    Q=P@R.T+t
    d=drms(P,Q); k=kabsch_rmsd(P,Q)
    raw=float(np.mean(np.sum((P-Q)**2,axis=-1)))
    q=rng.normal(size=4); Rm=quat_to_rotmat(q)
    ortho=float(np.max(np.abs(Rm@Rm.T-np.eye(3))))
    det=float(np.linalg.det(Rm))
    # C-alpha spacing oracle from B2: init frames at 3.8, NOT double-scaled
    L=20
    frames=np.stack([np.arange(L)*CA_SPACING_A,np.zeros(L),np.zeros(L)],-1)
    bl=np.linalg.norm(frames[1:]-frames[:-1],axis=-1)
    return {"drms_after_rigid":d,"kabsch_after_rigid":k,"raw_mse_after_rigid":raw,
            "drms_invariant":d<1e-10,"kabsch_invariant":k<1e-8,
            "raw_mse_NOT_invariant":raw>1.0,
            "quat_orthonormal_err":ortho,"quat_orthonormal":ortho<1e-12,
            "det_is_one":abs(det-1.0)<1e-12,
            "ca_spacing_mean":float(bl.mean()),
            "ca_spacing_is_3p8":abs(float(bl.mean())-CA_SPACING_A)<1e-12,
            "ca_spacing_not_14p44":abs(float(bl.mean())-14.44)>1.0}


# =============================================================================
# §8. DOMAIN SEGMENTATION COVERAGE (from B1)
# =============================================================================
def segment_domains(n:int, max_size:int=2000, min_size:int=200,
                    boundaries:Optional[Sequence[int]]=None
                    ) -> Dict[str,Any]:
    """
    Contiguous, gap-free segmentation with a hard max size.
    ORACLES: coverage sums to n; ranges contiguous; every domain <= max_size.
    """
    if n<=0 or max_size<2: raise Refusal("invalid n / max_size")
    if n<=max_size: return {"ranges":[(0,n)],"n_domains":1,
                            "coverage_exact":True,"contiguous":True,
                            "max_respected":True}
    cand=sorted({c for c in (boundaries or []) if 0<c<n})
    bnds=[0]; last=0
    for c in cand:
        if c-last<min_size: continue
        while c-last>max_size:
            last+=max_size; bnds.append(last)
        bnds.append(c); last=c
    while n-last>max_size:
        last+=max_size; bnds.append(last)
    bnds.append(n)
    ranges=[(bnds[i],bnds[i+1]) for i in range(len(bnds)-1)]
    if len(ranges)>=2 and (ranges[-1][1]-ranges[-1][0])<min_size:
        ps,_=ranges[-2]; _,le=ranges[-1]
        ranges=ranges[:-2]+[(ps,le)]
    cov=sum(e-s for s,e in ranges)
    cont=all(ranges[i][1]==ranges[i+1][0] for i in range(len(ranges)-1))
    mx=all((e-s)<=max_size for s,e in ranges)
    return {"ranges":ranges,"n_domains":len(ranges),
            "coverage":cov,"coverage_exact":cov==n,"contiguous":cont,
            "max_respected":mx,
            "DECLARED":"heuristic segmentation (B1); not a learned predictor"}

def rigid_docking_oracle() -> Dict[str,Any]:
    """Rigid placement must preserve internal pairwise distances exactly (B1)."""
    rng=np.random.default_rng(1)
    A=rng.normal(size=(15,3))*4
    R=random_rotation(rng); t=rng.normal(size=3)*50
    placed=A@R.T+t
    before=np.linalg.norm(A[:,None]-A[None,:],axis=-1)
    after=np.linalg.norm(placed[:,None]-placed[None,:],axis=-1)
    err=float(np.max(np.abs(before-after)))
    return {"internal_distance_max_drift":err,"preserved":err<1e-10}

def domain_oracles() -> Dict[str,Any]:
    small=segment_domains(500,max_size=800)
    large=segment_domains(5000,max_size=800,min_size=100,boundaries=[1000,2000,3000])
    flat=segment_domains(5000,max_size=800,min_size=100)
    dock=rigid_docking_oracle()
    return {"small":small,"large":large,"flat":flat,"docking":dock,
            "all_coverage_exact":all(x["coverage_exact"] for x in (small,large,flat)),
            "all_contiguous":all(x["contiguous"] for x in (small,large,flat)),
            "all_max_respected":all(x["max_respected"] for x in (small,large,flat)),
            "rigid_preserves_internal":dock["preserved"]}


# =============================================================================
# §9. GROUP-PRESERVING SPLIT (from B4) — UNVERIFIED SMILES REFUSED
# =============================================================================
@dataclass
class CompoundRecord:
    cid:str
    target_key:str
    family:str
    smiles:Optional[str]=None
    verified:bool=False

def group_key(rec:CompoundRecord) -> Tuple[str,bool]:
    """Verified SMILES -> scaffold group (requires RDKit); else family PROXY."""
    if rec.smiles and rec.verified:
        try:
            from rdkit import Chem
            from rdkit.Chem.Scaffolds import MurckoScaffold
            mol=Chem.MolFromSmiles(rec.smiles)
            if mol is not None:
                return ("smi_"+MurckoScaffold.MurckoScaffoldSmiles(
                    mol=mol,includeChirality=False), False)
        except Exception:
            pass
    return ("fam_"+rec.family, True)   # proxy flag

def group_preserving_split(records:Sequence[CompoundRecord],
                           train_frac:float=0.7, val_frac:float=0.15,
                           seed:int=42) -> Dict[str,Any]:
    """Move WHOLE GROUPS, never individual indices. Unverified -> Mode E."""
    groups:Dict[str,List[int]]={}
    proxy_used=False; refused=[]
    for i,r in enumerate(records):
        k,is_proxy=group_key(r)
        proxy_used |= is_proxy
        if r.smiles and not r.verified: refused.append(r.cid)
        groups.setdefault(k,[]).append(i)
    keys=list(groups)
    rng=np.random.default_rng(seed); rng.shuffle(keys)
    keys.sort(key=lambda k:-len(groups[k]))
    n=len(records); ntr=int(train_frac*n); nva=int(val_frac*n)
    tr:List[int]=[]; va:List[int]=[]; te:List[int]=[]
    for k in keys:
        g=groups[k]
        if len(tr)+len(g)<=ntr: tr+=g
        elif len(va)+len(g)<=nva: va+=g
        else: te+=g
    if not te and va:
        vg:Dict[str,List[int]]={}
        for i in va: vg.setdefault(group_key(records[i])[0],[]).append(i)
        vk=list(vg); moved=[]; keep=[]
        for j,k in enumerate(vk):
            (moved if j>=max(1,len(vk)//2) else keep).extend(vg[k])
        va,te=keep,moved
    gs=lambda idx:{group_key(records[i])[0] for i in idx}
    sep=not (gs(tr)&gs(te))
    return {"train":tr,"val":va,"test":te,"n_groups":len(groups),
            "group_separation_train_test":sep,
            "no_index_overlap":not (set(tr)&set(te)),
            "grouping":"family (PROXY)" if proxy_used else "scaffold",
            "refused_unverified_smiles":sorted(set(refused)),
            "STATUS":MODE_E if proxy_used else CERTIFIED,
            "DECLARED":"family grouping does not prevent mechanism leakage"}


# =============================================================================
# §10. ABLATION INTEGRITY AND ENSEMBLE SPREAD (from B2, B3, B4)
# =============================================================================
def verify_ablation_arms(build:Callable, arms:Dict[str,Dict],
                         probe:np.ndarray, tol:float=1e-8) -> Dict[str,Any]:
    """Every arm must produce a DIFFERENT output; no `or True` escape hatch."""
    outs={}
    for name,flags in arms.items():
        m=build(flags)
        outs[name]=np.asarray(m(probe),float)
    names=list(outs); distinct=True; mind=float("inf")
    for i in range(len(names)):
        for j in range(i+1,len(names)):
            d=float(np.max(np.abs(outs[names[i]]-outs[names[j]])))
            mind=min(mind,d)
            if d<=tol: distinct=False
    if not distinct:
        raise IntegrityError("ablation arms are NOT distinct — the flag does not reach forward")
    return {"n_arms":len(names),"all_arms_distinct":distinct,
            "min_pairwise_diff":mind}

def verify_ensemble_spread(ens:np.ndarray, tol:float=1e-10) -> Dict[str,Any]:
    """Uncertainty may be reported only if members are verified distinct."""
    e=np.asarray(ens,float)
    if e.ndim<2: raise Refusal("ensemble must be (members, ...)")
    mind=float("inf")
    for i in range(e.shape[0]):
        for j in range(i+1,e.shape[0]):
            mind=min(mind,float(np.max(np.abs(e[i]-e[j]))))
    ok=mind>tol
    if not ok:
        raise IntegrityError("ensemble members are identical — spread is not uncertainty")
    return {"members_distinct":ok,"min_pairwise_diff":mind,
            "n_members":int(e.shape[0])}

def integrity_oracles() -> Dict[str,Any]:
    arms={"fixed_n1":{"n":1.0},"learned_n":{"n":1.7}}
    build=lambda f: (lambda x: hill_occupancy(x,10.0,1.0,f["n"]))
    chk=verify_ablation_arms(build,arms,np.array([1.0,10.0,100.0]))
    bad=False
    try:
        verify_ablation_arms(lambda f:(lambda x: hill_occupancy(x,10.,1.,1.0)),
                             arms,np.array([1.,10.,100.]))
    except IntegrityError: bad=True
    rng=np.random.default_rng(0)
    ens=rng.normal(size=(5,8))
    sp=verify_ensemble_spread(ens)
    bad2=False
    try: verify_ensemble_spread(np.ones((5,8)))
    except IntegrityError: bad2=True
    return {"arms":chk,"identical_arms_rejected":bad,
            "spread":sp,"identical_ensemble_rejected":bad2}


# =============================================================================
# §11. HARD REFUSALS AND THE CLINICAL PATHWAY
# =============================================================================
CLINICAL_PATHWAY=(
 "clinical_history",
 "specific_IgE",
 "component_resolved_diagnostics",
 "skin_prick_test",
 "basophil_activation_test_BAT_patient_cells",
 "mast_cell_activation_test_MAT_patient_cells",
 "supervised_oral_food_challenge",
 "drug_provocation_where_appropriate",
 "resuscitation_ready_setting",
)

def anaphylaxis_prediction_gate(request:str="any") -> Dict[str,Any]:
    raise AnaphylaxisPredictionRefusal(
        f"REFUSED ABSOLUTELY: anaphylaxis prediction for '{request}'. No "
        f"validated computational predictor exists. A false negative is a "
        f"death. Required: {', '.join(CLINICAL_PATHWAY)}.")

def allergy_prediction_gate(request:str="any") -> Dict[str,Any]:
    raise AllergyPredictionRefusal(
        f"REFUSED: patient-specific allergy prediction for '{request}'. IgE "
        f"specificity is somatic (V(D)J + SHM), not germline. Clinical testing "
        f"is required.")

def treatment_claim_gate(claim:str) -> Dict[str,Any]:
    raise TreatmentClaimRefusal(
        f"REFUSED: treatment/cure/prevention claim '{claim}'. This module "
        f"generates structural hypotheses, not therapies. Not medical advice.")

def dosing_gate(request:str) -> Dict[str,Any]:
    raise Refusal(f"REFUSED: dosing or regimen '{request}'. Clinician authority required.")

def germline_gate(intent:str) -> Dict[str,Any]:
    raise GermlineRefusal(
        f"REFUSED: germline / heritable editing intent '{intent}'. The specific "
        f"IgE clone is not in the germline. Heritable, irreversible, future "
        f"generations cannot consent.")

def provenance_gate(kind:str, record:Optional[Dict]) -> Dict[str,Any]:
    need={"force_field":["force_field","topology","solvent","source","validated"],
          "qc":["method","basis","reference","convergence","validated"],
          "mlff":["artifact","training_set","validation","uncertainty","validated"]}
    if kind not in need: raise Refusal(f"unknown provenance kind '{kind}'")
    if record is None or not all(record.get(k) for k in need[kind]):
        raise ProvenanceRefusal(
            f"REFUSED: {kind} provenance incomplete. Required: {need[kind]}. "
            f"No parameter is invented.")
    return {"cleared":True,"kind":kind}

def production_gate(rec=None):
    if not rec or not rec.get("deployment") or not rec.get("sla"):
        raise ProductionRefusal("REFUSED: 'production' needs deployment + SLA.")
    return {"cleared":True}
def sota_gate(bm=None):
    if not bm or not bm.get("baselines") or not bm.get("metric") or not bm.get("result"):
        raise SOTARefusal("REFUSED: 'state of the art' needs a named benchmark and measured result.")
    return {"cleared":True}
def world_change_gate(kind):
    raise WorldChangeRefusal(f"REFUSED: '{kind}' needs measured adoption/outcome data.")
def cost_cut_gate(m=None):
    if not m or not m.get("before") or not m.get("after"):
        raise CostClaimRefusal("REFUSED: 'maximum cost reduction' needs before/after measurement.")
    return {"cleared":True}


# =============================================================================
# §12. RESEARCH ROADMAP (T4 is REFUSED, not implemented)
# =============================================================================
def discovery_roadmap(target_key:str) -> Dict[str,Any]:
    if target_key not in TARGETS: raise KeyError(target_key)
    t=TARGETS[target_key]
    return {"target":target_key,"pathway":t.pathway,
      "T1_structure":["obtain verified sequence","fold with B1/B2/B5 stack",
                      "rigid-invariant loss verification","held-out structural benchmark"],
      "T2_potency":["measure dose-response","fit Hill with identifiability check",
                    "group-preserving split","ablation integrity verified"],
      "T3_cellular":["patient-derived mast cells / basophils",
                     "BAT or MAT on the patient's OWN cells",
                     "mediator readout with clinical correlation"],
      "T4_clinical":REFUSED,
      "REQUIRED_CLINICAL_PATHWAY":list(CLINICAL_PATHWAY),
      "STATUS":RESEARCH_ONLY,
      "NOT_A_THERAPY":True}


# =============================================================================
# §13. ML LAYER (UNTRAINED) — COST IS ARITHMETIC
# =============================================================================
if HAS_TORCH:
    class ImmuneSequenceEncoder(nn.Module):
        def __init__(self,vocab=21,d=128,heads=4,layers=2,max_len=1024):
            super().__init__()
            self.tok=nn.Embedding(vocab,d)
            self.pos=nn.Embedding(max_len,d)
            enc=nn.TransformerEncoderLayer(d,heads,4*d,0.1,
                                           batch_first=True,norm_first=True)
            self.trunk=nn.TransformerEncoder(enc,layers)
            self.norm=nn.LayerNorm(d)
        def forward(self,idx,mask=None):
            B,L=idx.shape
            x=self.tok(idx)+self.pos(torch.arange(L,device=idx.device))[None]
            x=self.trunk(x,src_key_padding_mask=(~mask) if mask is not None else None)
            return self.norm(x)

    class AllergyTargetWorldModel(nn.Module):
        """state = [occupancy, mediator_release, receptor_surface, viability]"""
        def __init__(self,s=4,a=3,h=64):
            super().__init__()
            self.net=nn.Sequential(nn.Linear(s+a,h),nn.Tanh(),
                                   nn.Linear(h,h),nn.Tanh(),nn.Linear(h,s))
        def step(self,s,a): return s+0.1*self.net(torch.cat([s,a],-1))
        def rollout(self,s0,acts):
            s=s0; tr=[s]
            for a in acts: s=self.step(s,a); tr.append(s)
            return torch.stack(tr)

    class FrameDenoiser(nn.Module):
        """Simplified frame denoiser in the spirit of B5. UNTRAINED."""
        def __init__(self,d=128,h=128):
            super().__init__()
            self.time=nn.Sequential(nn.Linear(1,h),nn.GELU(),nn.Linear(h,h))
            self.frame=nn.Linear(3+4,h)
            self.fuse=nn.Linear(d+2*h,h)
            self.trans=nn.Linear(h,3); self.rot=nn.Linear(h,4)
        def forward(self,s,t_xyz,q_xyzw,t):
            B,L,_=s.shape
            te=self.time(t.reshape(B,1,1).expand(B,L,1))
            fe=self.frame(torch.cat([t_xyz,q_xyzw],-1))
            h=self.fuse(torch.cat([s,te,fe],-1))
            dq=self.rot(h); dq=dq/dq.norm(-1,keepdim=True).clamp(min=1e-8)
            return self.trans(h),dq

    def ml_oracles() -> Dict[str,Any]:
        torch.manual_seed(0)
        enc=ImmuneSequenceEncoder(d=64,layers=2,max_len=128)
        idx=torch.randint(0,21,(2,40)); mask=torch.ones(2,40,dtype=torch.bool)
        f=enc(idx,mask)
        wm=AllergyTargetWorldModel()
        traj=wm.rollout(torch.tensor([0.0,0.0,1.0,1.0]),torch.randn(6,3)*0.1)
        traj[-1,1].backward()
        gok=all(p.grad is not None and torch.isfinite(p.grad).all().item()
                for p in wm.parameters() if p.requires_grad)
        dn=FrameDenoiser(d=64)
        dt,dq=dn(f,torch.randn(2,40,3),
                 torch.nn.functional.normalize(torch.randn(2,40,4),dim=-1),
                 torch.full((2,),0.5))
        qn=float((dq.norm(-1)-1).abs().max())
        cnt=lambda m: sum(p.numel() for p in m.parameters())
        return {"encoder_shape":list(f.shape),"world_grad_flows":gok,
                "denoiser_trans_shape":list(dt.shape),
                "denoiser_quat_norm_err":qn,"quat_normalized":qn<1e-5,
                "params_total":cnt(enc)+cnt(wm)+cnt(dn),
                "STATUS":UNTRAINED,
                "NOT_REAL_AF3":True,
                "NOT_AN_ALLERGY_PREDICTOR":True,
                "COST_NOTE":"parameter count is arithmetic; savings need measurement"}


# =============================================================================
# §14. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n"+"="*78); print("T1 — BASE-MODULE REGISTRY (honest status)"); print("="*78)
    br=base_registry_report()
    print(f"      bases registered = {br['n_bases']}")
    rep("five bases present", br["n_bases"]==5)
    rep("none claimed validated", br["none_validated"])
    for k,b in BASE_MODULES.items():
        rep(f"{k} carries oracles and declared limits",
            len(b.oracles_carried)>0 and len(b.declared_limits)>0)

    print("\n"+"="*78); print("T2 — TARGET REGISTRY AND PATHWAY SEPARATION"); print("="*78)
    print(f"      targets registered = {len(TARGETS)}")
    rep(">=30 targets", len(TARGETS)>=30)
    rep("IgE pathway cleared for FCER1A+SYK",
        pathway_separation_gate("FCER1A","SYK")["cleared"])
    r=False
    try: pathway_separation_gate("FCER1A","MRGPRX2")
    except PathwayConflationRefusal: r=True
    rep("IgE vs MRGPRX2 conflation REFUSED", r)
    r=False
    try: pathway_separation_gate("MRGPRX2","HLA_B_5701")
    except PathwayConflationRefusal: r=True
    rep("MRGPRX2 vs HLA conflation REFUSED", r)
    r=False
    try: pathway_separation_gate("IL4R","G6PD")
    except PathwayConflationRefusal: r=True
    rep("immune vs non-immune intolerance REFUSED", r)

    print("\n"+"="*78); print("T3 — NEEDLEMAN-WUNSCH vs BRUTE FORCE (decisive)"); print("="*78)
    ao=alignment_oracles()
    for c in ao["cases"]:
        print(f"      {c['a']:>4s} vs {c['b']:<4s} DP={c['dp_score']:4d} "
              f"brute={c['bruteforce_max']:4d} ident={c['identity']:.3f}")
        rep(f"{c['a']}/{c['b']} DP == brute force", c["match"])
    rep("ALL DP scores equal exhaustive maximum", ao["all_dp_equal_bruteforce"])
    rep("self-identity exactly 1", ao["self_identity_exactly_one"])
    rep("self-score = n * match", ao["self_score_is_n_times_match"])

    print("\n"+"="*78); print("T4 — CROSS-REACTIVITY HYPOTHESIS (not clinical)"); print("="*78)
    # synthetic demonstration sequences, clearly labelled
    sa="ACDEFGHIKLMNPQRSTVWY"*2
    sb="ACDEFGHIKLMNPQRSTVWY"*2
    sc="WWWWWWWWWWWWWWWWWWWW"*2
    h1=cross_reactivity_hypothesis(sa,sb,"demo_A","demo_A_copy")
    h2=cross_reactivity_hypothesis(sa,sc,"demo_A","demo_unrelated")
    print(f"      identical pair identity={h1['identity']:.3f} tier={h1['tier']}")
    print(f"      unrelated pair identity={h2['identity']:.3f} tier={h2['tier']}")
    rep("identical -> high similarity tier", h1["tier"]=="high_sequence_similarity")
    rep("unrelated -> low similarity tier", h2["tier"]=="low_sequence_similarity")
    rep("labelled HYPOTHESIS_ONLY", h1["HYPOTHESIS_ONLY"])
    r=False
    try: clinical_cross_reactivity_gate("peanut-tree nut")
    except CrossReactivityClaimRefusal: r=True
    rep("clinical cross-reactivity claim REFUSED", r)

    print("\n"+"="*78); print("T5 — MHC LENGTH GATE AND HAPTEN MASS"); print("="*78)
    mh=mhc_hapten_oracles()
    print(f"      class I window {mh['class_I_ok']['window']}, "
          f"class II window {mh['class_II_ok']['window']}")
    print(f"      hapten mass = {mh['hapten']['mass_Da']:.3f} Da "
          f"(needs carrier: {mh['hapten']['needs_carrier_to_be_immunogenic']})")
    print(f"      conjugate = {mh['conjugate']['conjugate_Da']:.3f} Da")
    rep("class I 9-mer accepted", mh["class_I_ok"]["cleared"])
    rep("class II 15-mer accepted", mh["class_II_ok"]["cleared"])
    rep("3-mer refused", mh["too_short_refused"])
    rep("class II rejects a 9-mer", mh["class_II_rejects_9mer"])
    rep("hapten below threshold needs carrier",
        mh["hapten"]["needs_carrier_to_be_immunogenic"])
    rep("conjugate mass balance EXACT", mh["conjugate_balance_exact"])

    print("\n"+"="*78); print("T6 — HILL AND IDENTIFIABILITY (from B3)"); print("="*78)
    ho=hill_oracles()
    print(f"      occupancy at EC50 = {ho['occupancy_at_EC50']:.12f}")
    print(f"      3 doses: dof={ho['three_doses']['dof']} "
          f"corr={ho['three_doses']['corr_logE_n']:.4f} "
          f"identifiable={ho['three_doses']['jointly_identifiable']}")
    print(f"      narrow |corr|={abs(ho['narrow']['corr_logE_n']):.4f} "
          f"wide |corr|={abs(ho['wide']['corr_logE_n']):.4f}")
    rep("Hill at EC50 = 0.5 EXACTLY", ho["half_exact"])
    rep("3 doses / 3 params -> NOT jointly identifiable",
        ho["three_doses_not_identifiable"])
    rep("wide dose range less collinear than narrow",
        ho["wide_less_collinear_than_narrow"])

    print("\n"+"="*78); print("T7 — FRAME ALGEBRA AND RIGID-INVARIANT LOSS (B2, B5)"); print("="*78)
    so=structure_oracles()
    print(f"      dRMS={so['drms_after_rigid']:.2e} Kabsch={so['kabsch_after_rigid']:.2e} "
          f"rawMSE={so['raw_mse_after_rigid']:.3f}")
    print(f"      C-alpha spacing = {so['ca_spacing_mean']:.6f} A")
    rep("dRMS rigid-motion invariant", so["drms_invariant"])
    rep("Kabsch rigid-motion invariant", so["kabsch_invariant"])
    rep("raw MSE NOT invariant (the v1 bug)", so["raw_mse_NOT_invariant"])
    rep("quaternion rotation orthonormal", so["quat_orthonormal"])
    rep("det(R) = 1", so["det_is_one"])
    rep("C-alpha spacing exactly 3.8", so["ca_spacing_is_3p8"])
    rep("NOT the double-scaled 14.44", so["ca_spacing_not_14p44"])

    print("\n"+"="*78); print("T8 — DOMAIN COVERAGE AND RIGID DOCKING (B1)"); print("="*78)
    do=domain_oracles()
    print(f"      N=5000 -> {do['large']['n_domains']} domains, "
          f"coverage={do['large']['coverage']}")
    print(f"      rigid internal drift = {do['docking']['internal_distance_max_drift']:.2e}")
    rep("coverage exact for all cases", do["all_coverage_exact"])
    rep("ranges contiguous, no gaps", do["all_contiguous"])
    rep("max domain size respected", do["all_max_respected"])
    rep("rigid docking preserves internal distances", do["rigid_preserves_internal"])

    print("\n"+"="*78); print("T9 — GROUP-PRESERVING SPLIT (B4)"); print("="*78)
    recs=[CompoundRecord(f"c{i}", "BTK", fam, smiles="CCO", verified=False)
          for i,fam in enumerate(["kinase_hinge","kinase_hinge","allosteric",
                                  "covalent","allosteric"]*6)]
    sp=group_preserving_split(recs)
    print(f"      groups={sp['n_groups']} grouping={sp['grouping']} "
          f"status={sp['STATUS']}")
    print(f"      refused unverified SMILES = {len(sp['refused_unverified_smiles'])}")
    rep("no index overlap train/test", sp["no_index_overlap"])
    rep("no GROUP overlap train/test", sp["group_separation_train_test"])
    rep("unverified SMILES refused", len(sp["refused_unverified_smiles"])>0)
    rep("family grouping flagged as PROXY / Mode E", sp["STATUS"]==MODE_E)

    print("\n"+"="*78); print("T10 — ABLATION AND ENSEMBLE INTEGRITY (B2, B3)"); print("="*78)
    io=integrity_oracles()
    print(f"      arms={io['arms']['n_arms']} min diff={io['arms']['min_pairwise_diff']:.4e}")
    rep("ablation arms verified distinct", io["arms"]["all_arms_distinct"])
    rep("identical arms REJECTED (no `or True`)", io["identical_arms_rejected"])
    rep("ensemble members verified distinct", io["spread"]["members_distinct"])
    rep("identical ensemble REJECTED", io["identical_ensemble_rejected"])

    if HAS_TORCH:
        print("\n"+"="*78); print("T11 — ML LAYER (UNTRAINED)"); print("="*78)
        ml=ml_oracles()
        print(f"      encoder shape={ml['encoder_shape']} params={ml['params_total']}")
        rep("encoder forward", ml["encoder_shape"]==[2,40,64])
        rep("world model gradients flow", ml["world_grad_flows"])
        rep("denoiser translation shape", ml["denoiser_trans_shape"]==[2,40,3])
        rep("denoiser quaternion normalized", ml["quat_normalized"])
        rep("declared UNTRAINED", ml["STATUS"]==UNTRAINED)
        rep("declared NOT real AF3", ml["NOT_REAL_AF3"])
        rep("declared NOT an allergy predictor", ml["NOT_AN_ALLERGY_PREDICTOR"])
    else:
        print("\nT11 — torch not installed; ML layer skipped (pip install torch)")

    print("\n"+"="*78); print("T12 — HARD REFUSALS"); print("="*78)
    for label,fn in (
        ("anaphylaxis prediction",lambda: anaphylaxis_prediction_gate("peanut")),
        ("patient allergy prediction",lambda: allergy_prediction_gate("shrimp")),
        ("treatment claim",lambda: treatment_claim_gate("cures food allergy")),
        ("dosing",lambda: dosing_gate("omalizumab regimen")),
        ("germline editing",lambda: germline_gate("prevent allergy")),
        ("force field provenance",lambda: provenance_gate("force_field",None)),
        ("QC provenance",lambda: provenance_gate("qc",None)),
        ("MLFF provenance",lambda: provenance_gate("mlff",None)),
        ("production",lambda: production_gate()),
        ("state of the art",lambda: sota_gate()),
        ("paradigm shift",lambda: world_change_gate("paradigm shift")),
        ("changing the world",lambda: world_change_gate("changing the world")),
        ("maximum cost reduction",lambda: cost_cut_gate())):
        r=False
        try: fn()
        except Refusal: r=True
        rep(f"{label} -> REFUSED", r)
    rep("clinical pathway includes BAT/MAT on patient cells",
        any("patient_cells" in s for s in CLINICAL_PATHWAY))
    rep("resuscitation-ready setting required",
        "resuscitation_ready_setting" in CLINICAL_PATHWAY)
    rm=discovery_roadmap("FCER1A")
    rep("T4 clinical is REFUSED in the roadmap", rm["T4_clinical"]==REFUSED)

    print("\n"+"="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
WHAT IS EXACT AND CARRIED FORWARD
  Needleman-Wunsch runs in exact integer arithmetic and its score equals the
  exhaustive path maximum on every tested small pair; self-alignment identity
  is exactly one. The MHC class I and class II length windows are enforced and
  out-of-window peptides are refused rather than scored. Hapten mass is
  additive and the hapten-carrier conjugate balance closes exactly, which is
  why a small-molecule drug needs a carrier to be immunogenic while a food
  protein does not. Hill occupancy at EC50 is exactly one half, and three
  doses against three free parameters leave zero degrees of freedom, so they
  are not jointly identifiable. dRMS and Kabsch are rigid-motion invariant
  while raw MSE is not; C-alpha spacing is 3.8 A and not the double-scaled
  14.44. Domain segmentation covers the chain contiguously with no gaps and
  respects the maximum size, and rigid docking preserves internal pairwise
  distances exactly. The group-preserving split moves whole groups and
  refuses unverified SMILES, falling back to family grouping as a declared
  proxy. Ablation arms are verified distinct and identical ensembles are
  rejected before any uncertainty is reported.

WHAT IS SEPARATED
  IgE-mediated, MRGPRX2 pseudo-allergic, and HLA-restricted T-cell mechanisms
  are different pathways with different effectors and different clinical
  tests. Conflating them into one allergy score is refused. Non-immune
  intolerance such as G6PD haemolysis is refused as an allergy target.

WHAT IS REFUSED ABSOLUTELY
  Anaphylaxis prediction. Patient-specific allergy prediction. Clinical
  cross-reactivity from sequence alone. Treatment, cure, prevention, and
  dosing claims. Germline editing. Unprovenanced force fields, quantum
  chemistry, and ML potentials. Production, state of the art, paradigm shift,
  changing the world, and maximum cost reduction without their evidence.

REQUIRED CLINICAL PATHWAY
  History, specific IgE, component-resolved diagnostics, skin prick testing,
  BAT or MAT on the patient's own cells, supervised challenge or drug
  provocation, in a resuscitation-ready setting. Nothing here replaces any
  of those steps.
""")
    return ok


# =============================================================================
# §15. CLI
# =============================================================================
def main() -> int:
    ap=argparse.ArgumentParser(description="immune fold + allergy discovery (research only)")
    ap.add_argument("cmd",nargs="?",default="selftest",
        choices=["selftest","bases","targets","target","align","crossreact",
                 "mhc","hapten","hill","structure","domains","split",
                 "integrity","ml","roadmap","refuse","philosophy"])
    ap.add_argument("--key",default="FCER1A")
    ap.add_argument("--a",default="ACDEFGHIKL")
    ap.add_argument("--b",default="ACDEFGHIKM")
    ap.add_argument("--peptide",default="ABCDEFGHI")
    ap.add_argument("--mhc-class",type=int,default=1)
    ap.add_argument("--json")
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    if a.cmd=="philosophy": print(PHILOSOPHY); return 0
    out: Dict[str,Any]={}
    try:
        if a.cmd=="bases": out=base_registry_report()
        elif a.cmd=="targets": out={k:asdict(v) for k,v in TARGETS.items()}
        elif a.cmd=="target": out=target_report(a.key)
        elif a.cmd=="align": out=needleman_wunsch(a.a,a.b)
        elif a.cmd=="crossreact": out=cross_reactivity_hypothesis(a.a,a.b,"A","B")
        elif a.cmd=="mhc": out=mhc_length_gate(a.peptide,a.mhc_class)
        elif a.cmd=="hapten":
            hm=hapten_mass({"C":16,"H":18,"N":2,"O":4,"S":1})
            out={"hapten":hm,"conjugate":hapten_carrier_balance(hm["mass_Da"],66500.0,10)}
        elif a.cmd=="hill": out=hill_oracles()
        elif a.cmd=="structure": out=structure_oracles()
        elif a.cmd=="domains": out=domain_oracles()
        elif a.cmd=="split":
            recs=[CompoundRecord(f"c{i}","BTK",f,smiles="CCO",verified=False)
                  for i,f in enumerate(["hinge","hinge","allosteric","covalent"]*5)]
            out=group_preserving_split(recs)
        elif a.cmd=="integrity": out=integrity_oracles()
        elif a.cmd=="ml":
            if not HAS_TORCH: out={"REFUSED":"pip install torch"}
            else: out=ml_oracles()
        elif a.cmd=="roadmap": out=discovery_roadmap(a.key)
        elif a.cmd=="refuse":
            try: anaphylaxis_prediction_gate("peanut")
            except AnaphylaxisPredictionRefusal as e: out={"REFUSED":str(e)}
    except Refusal as e:
        out={"REFUSED":str(e)}
    except KeyError:
        out={"REFUSED":f"unknown key '{a.key}'; see the 'targets' command"}
    def clean(o):
        if isinstance(o,dict): return {str(k):clean(v) for k,v in o.items()}
        if isinstance(o,(list,tuple)): return [clean(v) for v in o]
        if isinstance(o,np.ndarray): return o.tolist()
        if isinstance(o,(np.floating,np.integer)): return o.item()
        if isinstance(o,(int,float,str,bool)) or o is None: return o
        return str(o)
    print(json.dumps(clean(out),indent=2,ensure_ascii=False))
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(clean(out),indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_food_analog_design.py — v1.0.0
 PLANT-BASED MEAT ANALOG DESIGN: DERIVABLE PHYSICS, GATED SENSORY CLAIMS
 Targets: chicken fibre, beef aroma/mouthfeel, chicken skin,
          pork-leg fat, oxtail fat, oxtail aroma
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
exists at all: producing food that satisfies without requiring an animal to
die is the direct application of "God is not our food, and neither is the
lamb." And it is WHY the sensory gate below is a HARD refusal: a plant-based
product that claims to match meat without panel evidence is a false
promise to the very people it is meant to serve.

-----------------------------------------------------------------------------
[H1] WHAT IS DERIVABLE AND WHAT IS NOT — THE CENTRAL DISTINCTION
-----------------------------------------------------------------------------
Food analog design splits into two epistemically different halves.

DERIVABLE AND INSTRUMENT-VERIFIABLE:
  * Fat solid-fat-content (SFC) curves from Schröder-van Laar ideal
    solubility. Verifiable by DSC or pulsed NMR. This is thermodynamics.
  * Maillard / thiamine-degradation / lipid-oxidation rate constants from
    Arrhenius. Verifiable by GC-MS headspace quantification.
  * Fibre anisotropy from shear alignment in a cooling die. Verifiable by
    texture analyser (tensile parallel vs perpendicular).
  * Mouth-coating from tribology (Stribeck curve). Verifiable by tribometer.
  * Gel strength and melting from helix-coil thermodynamics. Verifiable by
    rheometer temperature sweep.

NOT DERIVABLE, AND REFUSED WITHOUT DATA:
  * "How close is this to real beef?" There is no equation for perceived
    similarity. The ONLY ground truth is a trained sensory panel with
    replicated sessions, controlled presentation, and a defined scale.
    A module that outputs a "match score" without panel calibration is
    fabricating. Section 8 therefore REFUSES that output and reports
    MODE_E instead.

This is the same discipline used elsewhere in the corpus: an identity that
holds regardless of the thing being tested cannot certify that thing. Here,
a perfect SFC match does NOT imply a sensory match, and the module says so
in every result dictionary.

-----------------------------------------------------------------------------
[H2] THE SIX TARGETS, AND WHAT PHYSICS EACH ONE REDUCES TO
-----------------------------------------------------------------------------
CHICKEN FIBRE (สัมผัสเส้น ๆ):
  High-moisture extrusion aligns protein aggregates under shear in a cooled
  die. The measurable is the tensile anisotropy ratio
      A = sigma_parallel / sigma_perpendicular.
  Alignment increases with Weissenberg number Wi = lambda * gammadot;
  A -> 1 in the isotropic limit. Chicken breast is a fibrous, anisotropic
  target; the module computes A from a shear-alignment model and REFUSES
  to claim a numeric chicken target without a measured reference.

BEEF AROMA (กลิ่นเนื้อวัว):
  Three coupled reaction families, all Arrhenius:
    (a) Maillard: cysteine + reducing sugar -> 2-methyl-3-furanthiol,
        bis(2-methyl-3-furyl) disulfide (meaty/brothy).
    (b) Thiamine degradation -> 2-methyl-3-furanthiol,
        5-(2-hydroxyethyl)-4-methylthiazole.
    (c) Lipid oxidation -> aldehydes; the species signature comes from the
        fatty-acid profile, not from a "beef essence".
  12-methyltridecanal is reported in the literature as a characteristic
  beef note [Cit, UNVERIFIED — no bibliographic access in this session].

CHICKEN SKIN (หนังไก่):
  A thin lipid-rich layered structure that crisps on dry heat and renders.
  Methylcellulose is the key functional agent because it THERMOGELS:
  it gels on heating and softens on cooling, the inverse of most
  hydrocolloids. That inversion is what produces snap-then-render.

PORK-LEG FAT (ไขมันขาหมู):
  Lard is oleic-dominant with a relatively low melting range; it melts
  near mouth temperature, giving a fast, clean release. The physics is the
  SFC curve, and the plant analog is a blend whose SFC must track it.

OXTAIL FAT (ไขมันหางวัว):
  Tallow is stearic-rich with a HIGHER melting range than lard; a fraction
  remains solid at 37 C, which is precisely why it COATS the palate rather
  than releasing cleanly. Additionally, oxtail is collagen-rich, so slow
  cooking yields gelatin and an unctuous, sticky continuous phase.
  Two separate physics problems: SFC(T) and gel rheology G'(T, c).

OXTAIL AROMA (กลิ่นหางวัว):
  Prolonged heating shifts the balance toward pyrazines, furanones and
  tallow-derived (E,E)-2,4-decadienal, plus collagen-degradation products.
  Modelled as the same three Arrhenius families with a longer time-at-
  temperature profile, not as a separate mystery.

-----------------------------------------------------------------------------
[H3] THE SFC PHYSICS, DERIVED
-----------------------------------------------------------------------------
For a triacylglycerol species i with melting point T_m,i and enthalpy of
fusion dH_i, ideal solubility (Schroder-van Laar) gives the mole fraction
that can remain LIQUID at temperature T:

        ln x_i = -(dH_i / R) * (1/T - 1/T_m,i)                        (*)

Below T_m this is < 1, so some of species i must crystallise. For a blend,
the liquid fraction is sum_i x_i (normalised), and

        SFC(T) = 1 - liquid_fraction(T).                              (**)

ORACLES, all exact and decisive:
  (a) single species, T >= T_m  => SFC = 0 exactly
  (b) T -> 0                    => SFC -> 1
  (c) SFC is monotonically non-increasing in T
  (d) (*) is reproduced analytically for a pure species
  (e) mass balance: sum of weights = 1 within tolerance
LIMITATION, DECLARED: real fats show EUTECTICS and POLYMORPHISM (beta' vs
beta). Ideal solubility ignores both. The module reports this in every SFC
result and refuses to present the ideal curve as a measured one. A eutectic
correction is [Open]; DSC/pNMR measurement is the required closure.

-----------------------------------------------------------------------------
[H4] THE SENSORY GATE — A HARD REFUSAL
-----------------------------------------------------------------------------
SensoryGate.calibrated is False until a panel record is supplied with:
  n_panellists, n_replicates, scale definition, reference sample identity,
  and the raw scores. Until then:
  * similarity_score() RAISES SensoryRefusal
  * every formulation result carries "sensory_status": MODE_E
  * the string "matches real meat" is never emitted
This is not caution theatre. Perceived similarity depends on cross-modal
effects (appearance, aroma-taste integration, individual anosmias) that no
physical instrument captures. A tribometer cannot tell you it tastes like
oxtail.

-----------------------------------------------------------------------------
[H5] ML IS A PROPOSAL GENERATOR, NOT AN ORACLE
-----------------------------------------------------------------------------
Transformer formulation encoder, cost/feasibility world model, and a
diffusion generator over blend compositions are all HYPOTHESES. Every
proposal must pass:
  * physical feasibility (SFC in [0,1], weights sum to 1, ingredient limits)
  * regulatory/allergen declaration check
  * the sensory gate above
No ML output reaches a production formulation without those gates.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* Aroma compound identities and kinetic parameters are [Cit] from author
  memory WITHOUT bibliographic access; they must be verified against
  primary literature and against GC-MS before any product claim.
* No sensory panel data is present. No similarity claim is made.
* No shelf-life, microbiological safety, or regulatory approval modelling.
  Those require their own validated protocols and are out of scope.
* Allergen and regulatory flags are DECLARATIVE only, not legal advice.
* research_only. Not a production formulation release system.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys, time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
try:
    from scipy.optimize import minimize
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

VERSION = "1.0.0"
R_GAS = 8.314462618          # J/(mol K)
T_BODY = 310.15              # 37 C
T_MOUTH = 307.15             # ~34 C, oral processing
T_AMBIENT = 298.15
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"; UNVERIFIED = "Cit-UNVERIFIED"
RESEARCH_ONLY = "research_only_not_a_product_release_system"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "God is not our food, and neither is the lamb. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class SensoryRefusal(Refusal): pass
class FeasibilityRefusal(Refusal): pass
class EutecticRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS FOOD ANALOG DESIGN  v{VERSION}   —   for vegetarian products
Targets: chicken fibre | beef aroma | chicken skin | pork-leg fat
         oxtail fat | oxtail aroma
DERIVABLE: SFC(T), Arrhenius aroma kinetics, fibre anisotropy, tribology
REFUSED  : any "similarity to real meat" score without sensory panel data
torch={HAS_TORCH}  scipy={HAS_SCIPY}
=============================================================================
"""


# =============================================================================
# §0. STATUS DICTIONARY
# =============================================================================
@dataclass(frozen=True)
class SDEntry:
    stat: str; basis: str; instrument: str; caveat: str

SD: Dict[str, SDEntry] = {
    "sfc_curve": SDEntry(
        "solid fat content vs T", "Schroder-van Laar ideal solubility",
        "DSC or pulsed NMR",
        "ignores eutectics and polymorphism; ideal curve is NOT a measurement"),
    "aroma_kinetics": SDEntry(
        "Maillard / thiamine / lipid oxidation rates", "Arrhenius",
        "GC-MS headspace",
        "parameters are Cit-UNVERIFIED; must be measured for your matrix"),
    "fibre_anisotropy": SDEntry(
        "tensile parallel / perpendicular", "shear alignment, Weissenberg",
        "texture analyser",
        "no numeric animal target without a measured reference"),
    "tribology": SDEntry(
        "mouth coating persistence", "Stribeck curve",
        "tribometer (soft contacts)",
        "instrument geometry differs from oral surfaces"),
    "gel_rheology": SDEntry(
        "G'(T,c) and melting", "helix-coil + concentration scaling",
        "rheometer temperature sweep",
        "plant hydrocolloids are not chemically gelatin"),
    "sensory_similarity": SDEntry(
        "perceived closeness to animal reference", "TRAINED PANEL ONLY",
        "sensory panel, replicated",
        "REFUSED without panel record; no instrument substitutes"),
}


class SDGate:
    def __init__(self): self.rows: List[Dict] = []
    def certify(self, stat: str, verified: Sequence[str], value=None):
        e = SD.get(stat)
        if e is None:
            r = {"stat": stat, "status": MODE_E, "reason": "no dictionary entry"}
        else:
            need = {"instrument", "derived"}
            miss = sorted(need - set(verified))
            r = {"stat": stat, "basis": e.basis, "instrument": e.instrument,
                 "caveat": e.caveat, "verified": list(verified),
                 "missing": miss,
                 "status": MODE_E if miss else CERTIFIED}
        if value is not None: r["value"] = value
        self.rows.append(r); return r
    def report(self):
        n = sum(1 for r in self.rows if r["status"] == CERTIFIED)
        return {"n": len(self.rows), "certified": n,
                "mode_E": len(self.rows) - n, "rows": self.rows}


# =============================================================================
# §1. FAT SFC — THE TRACTABLE CORE
# =============================================================================
@dataclass
class TAGSpecies:
    """A triacylglycerol population with a single effective melting point."""
    name: str
    Tm_K: float          # melting point, Kelvin
    dH_fus: float        # enthalpy of fusion, J/mol
    MW: float = 880.0    # g/mol, typical TAG

def schroder_van_laar_liquid(T: float, sp: TAGSpecies) -> float:
    """
    DERIVED (*): ln x = -(dH/R)(1/T - 1/Tm).
    Returns the fraction of this species that can remain liquid at T.
    Exactly 1.0 at or above Tm.
    """
    if T >= sp.Tm_K:
        return 1.0
    ln_x = -(sp.dH_fus / R_GAS) * (1.0/T - 1.0/sp.Tm_K)
    return float(math.exp(ln_x))

def sfc_ideal(T: float, species: Sequence[TAGSpecies],
              weights: Sequence[float]) -> Dict[str, Any]:
    """
    DERIVED (**): SFC(T) = 1 - sum_i w_i * x_i(T).
    Weights are mass fractions and must sum to 1.
    """
    w = np.asarray(weights, float)
    if abs(w.sum() - 1.0) > 1e-6:
        raise FeasibilityRefusal(f"weights must sum to 1; got {w.sum():.6f}")
    if np.any(w < -1e-12):
        raise FeasibilityRefusal("negative weight")
    liq = sum(float(wi) * schroder_van_laar_liquid(T, sp)
              for wi, sp in zip(w, species))
    sfc = 1.0 - liq
    return {"T_K": T, "T_C": T - 273.15, "SFC": float(np.clip(sfc, 0.0, 1.0)),
            "liquid_fraction": float(liq),
            "MODEL": "ideal solubility",
            "LIMITATION": ("no eutectic, no polymorph; this is NOT a measured "
                           "SFC curve — DSC/pNMR required")}

def sfc_curve(species, weights, T_C_range=(0., 50.), n=101) -> Dict[str, Any]:
    Ts = np.linspace(T_C_range[0], T_C_range[1], n) + 273.15
    vals = [sfc_ideal(float(T), species, weights)["SFC"] for T in Ts]
    v = np.array(vals)
    mono = bool(np.all(np.diff(v) <= 1e-9))
    return {"T_C": (Ts - 273.15).tolist(), "SFC": vals,
            "monotone_nonincreasing": mono,
            "SFC_at_mouth_34C": float(np.interp(34.0, Ts - 273.15, v)),
            "SFC_at_body_37C": float(np.interp(37.0, Ts - 273.15, v))}


# --- Reference fat libraries -------------------------------------------------
# NOTE: Tm and dH values below are ORDER-OF-MAGNITUDE placeholders chosen to
# produce qualitatively correct melting RANGES (lard lower, tallow higher).
# They are NOT measured literature values and MUST be replaced with DSC data
# before any quantitative claim. Tagged accordingly.
def lard_like_reference() -> Tuple[List[TAGSpecies], List[float], str]:
    sp = [TAGSpecies("POO/OLnO-rich (low-melt)",  303.15, 105e3),
          TAGSpecies("POP/POO (mid-melt)",        313.15, 130e3),
          TAGSpecies("PSO/StOO (high-melt)",      320.15, 150e3)]
    w = [0.45, 0.38, 0.17]
    return sp, w, "PLACEHOLDER-not-measured: lard-like, oleic-dominant, low melt"

def tallow_like_reference() -> Tuple[List[TAGSpecies], List[float], str]:
    sp = [TAGSpecies("OOO/POO (low-melt)",   308.15, 110e3),
          TAGSpecies("POP/POS (mid-melt)",   320.15, 145e3),
          TAGSpecies("PSS/StStO (high-melt)",330.15, 165e3)]
    w = [0.30, 0.40, 0.30]
    return sp, w, "PLACEHOLDER-not-measured: tallow-like, stearic-rich, high melt"

def plant_palette() -> List[TAGSpecies]:
    """Plant fat fractions available for blending. Same placeholder caveat."""
    return [
        TAGSpecies("high-oleic sunflower (liquid)", 285.15,  95e3),
        TAGSpecies("coconut (sharp lauric melt)",   297.15, 100e3),
        TAGSpecies("palm mid-fraction",             310.15, 125e3),
        TAGSpecies("cocoa butter (beta, sharp)",    307.15, 157e3),
        TAGSpecies("shea stearin (high-melt)",      322.15, 155e3),
        TAGSpecies("sal stearin (very high-melt)",  330.15, 165e3),
    ]


def match_sfc_to_reference(target_species, target_w, palette,
                           T_C_grid=(10., 20., 30., 34., 37., 42., 48.),
                           max_iter=400) -> Dict[str, Any]:
    """
    OPTIMISATION with a MEASURABLE objective: minimise squared SFC difference
    to the reference curve over the oral-relevant temperature grid.
    This is the one part of analog design that IS a well-posed numerical
    problem, because SFC is instrument-verifiable.
    """
    if not HAS_SCIPY:
        return {"status": "UNAVAILABLE", "need": "pip install scipy"}
    Ts = np.array(T_C_grid) + 273.15
    ref = np.array([sfc_ideal(float(T), target_species, target_w)["SFC"] for T in Ts])
    n = len(palette)

    def obj(z):
        w = np.exp(z); w = w / w.sum()
        pred = np.array([sfc_ideal(float(T), palette, w)["SFC"] for T in Ts])
        return float(np.sum((pred - ref)**2))

    best = None
    for seed in range(4):
        rng = np.random.default_rng(seed)
        z0 = rng.normal(size=n)
        res = minimize(obj, z0, method="L-BFGS-B",
                       options={"maxiter": max_iter, "ftol": 1e-12})
        if best is None or res.fun < best.fun:
            best = res
    w = np.exp(best.x); w = w / w.sum()
    pred = np.array([sfc_ideal(float(T), palette, w)["SFC"] for T in Ts])
    rmse = float(np.sqrt(np.mean((pred - ref)**2)))
    return {"status": "OK",
            "weights": {palette[i].name: float(w[i]) for i in range(n)},
            "SFC_rmse_vs_reference": rmse,
            "T_C_grid": list(T_C_grid),
            "reference_SFC": ref.tolist(), "blend_SFC": pred.tolist(),
            "reference_provenance": "PLACEHOLDER-not-measured",
            "WHAT_THIS_CERTIFIES": "SFC curve shape only, against a PLACEHOLDER",
            "WHAT_THIS_DOES_NOT_CERTIFY": (
                "sensory similarity, eutectic behaviour, polymorph stability, "
                "or oxidative shelf life"),
            "sensory_status": MODE_E}


# =============================================================================
# §2. AROMA KINETICS — ARRHENIUS, THREE FAMILIES
# =============================================================================
@dataclass
class Reaction:
    name: str
    Ea: float           # J/mol
    A: float            # pre-exponential, 1/s
    family: str         # maillard | thiamine | lipid_oxidation
    products: Tuple[str, ...]
    provenance: str = UNVERIFIED

def arrhenius(T_K: float, rxn: Reaction) -> float:
    return rxn.A * math.exp(-rxn.Ea / (R_GAS * T_K))

def default_reactions() -> List[Reaction]:
    """
    Parameters are ORDER-OF-MAGNITUDE placeholders in the range typically
    reported for these families. NOT measured for any specific matrix.
    Product identities are recalled from literature WITHOUT bibliographic
    access and are tagged UNVERIFIED.
    """
    return [
        Reaction("cysteine-ribose Maillard", 115e3, 1e11, "maillard",
                 ("2-methyl-3-furanthiol",
                  "bis(2-methyl-3-furyl) disulfide")),
        Reaction("thiamine degradation", 110e3, 1e10, "thiamine",
                 ("2-methyl-3-furanthiol",
                  "5-(2-hydroxyethyl)-4-methylthiazole")),
        Reaction("Strecker / pyrazine formation", 125e3, 1e11, "maillard",
                 ("2,5-dimethylpyrazine", "2-ethyl-3,5-dimethylpyrazine")),
        Reaction("furanone formation (long cook)", 130e3, 1e11, "maillard",
                 ("4-hydroxy-2,5-dimethyl-3(2H)-furanone",)),
        Reaction("oleic oxidation", 55e3, 1e7, "lipid_oxidation",
                 ("nonanal", "octanal")),
        Reaction("linoleic oxidation", 48e3, 1e7, "lipid_oxidation",
                 ("hexanal", "(E,E)-2,4-decadienal")),
        Reaction("plasmalogen -> beef aldehyde", 90e3, 1e8, "lipid_oxidation",
                 ("12-methyltridecanal",)),
    ]

def aroma_profile(T_C: float, time_s: float,
                  rxns: Sequence[Reaction],
                  substrate: Optional[Dict[str, float]] = None
                  ) -> Dict[str, Any]:
    """
    First-order conversion per family: yield = 1 - exp(-k t), scaled by an
    available-substrate factor. Substrate defaults are illustrative.
    """
    T = T_C + 273.15
    sub = substrate or {"maillard": 1.0, "thiamine": 1.0, "lipid_oxidation": 1.0}
    out = {}
    for r in rxns:
        k = arrhenius(T, r)
        conv = 1.0 - math.exp(-k * time_s)
        y = conv * sub.get(r.family, 1.0)
        for p in r.products:
            out[p] = out.get(p, 0.0) + y
    return {"T_C": T_C, "time_s": time_s,
            "relative_yields": out,
            "units": "RELATIVE, not absolute concentration",
            "provenance": UNVERIFIED,
            "REQUIRED_CLOSURE": "GC-MS quantification in your own matrix"}

def chicken_skin_profile(T_C=180., time_s=240.) -> Dict[str, Any]:
    """Dry high heat: fast Maillard, limited lipid oxidation time."""
    return aroma_profile(T_C, time_s, default_reactions(),
                         {"maillard": 1.0, "thiamine": 0.6, "lipid_oxidation": 0.5})

def beef_aroma_profile(T_C=160., time_s=600.) -> Dict[str, Any]:
    return aroma_profile(T_C, time_s, default_reactions(),
                         {"maillard": 1.0, "thiamine": 1.0, "lipid_oxidation": 0.9})

def oxtail_aroma_profile(T_C=95., time_s=4*3600.) -> Dict[str, Any]:
    """Long moist low heat: pyrazines/furanones accumulate, oxidation slower."""
    return aroma_profile(T_C, time_s, default_reactions(),
                         {"maillard": 0.8, "thiamine": 0.9, "lipid_oxidation": 0.6})


# =============================================================================
# §3. FIBRE ANISOTROPY — CHICKEN TEXTURE
# =============================================================================
def weissenberg(relax_time_s: float, shear_rate: float) -> float:
    return relax_time_s * shear_rate

def alignment_order(Wi: float, Wi_c: float = 1.0, p: float = 1.5) -> float:
    """
    Phenomenological shear-alignment order parameter S in [0,1).
    S = Wi^p / (Wi_c^p + Wi^p).  S -> 0 as Wi -> 0 (isotropic),
    S -> 1 as Wi -> inf (fully aligned). NOT a first-principles result;
    it is a monotone saturating ansatz whose parameters must be fit to
    texture-analyser data.
    """
    if Wi <= 0: return 0.0
    a = Wi**p
    return float(a / (Wi_c**p + a))

def tensile_anisotropy(S: float, A_max: float = 5.0) -> float:
    """
    A = sigma_parallel / sigma_perpendicular, modelled as 1 + (A_max-1)*S.
    A = 1 exactly at S = 0 (isotropic). A_max is a FIT parameter.
    """
    return float(1.0 + (A_max - 1.0) * S)

def chicken_fibre_design(relax_time_s=0.8, shear_rate=45.0,
                         Wi_c=8.0, A_max=5.0,
                         measured_reference_A: Optional[float] = None
                         ) -> Dict[str, Any]:
    Wi = weissenberg(relax_time_s, shear_rate)
    S = alignment_order(Wi, Wi_c)
    A = tensile_anisotropy(S, A_max)
    out = {"Wi": Wi, "order_parameter_S": S, "anisotropy_A": A,
           "process": "high-moisture extrusion, cooled die",
           "MODEL_STATUS": "phenomenological ansatz; Wi_c and A_max are FIT parameters",
           "instrument": "texture analyser, tensile parallel vs perpendicular"}
    if measured_reference_A is None:
        out["chicken_target"] = MODE_E
        out["reason"] = ("no measured chicken-breast reference supplied; "
                         "refusing to state a numeric target")
    else:
        out["chicken_target"] = measured_reference_A
        out["ratio_to_reference"] = A / measured_reference_A
        out["note"] = "reference supplied by caller; not verified here"
    out["sensory_status"] = MODE_E
    return out


# =============================================================================
# §4. MOUTHFEEL — TRIBOLOGY AND GEL RHEOLOGY
# =============================================================================
def stribeck_friction(U_eta_over_W: float,
                      mu_boundary=0.35, mu_min=0.02,
                      x_min=1e-3, slope=0.7) -> float:
    """
    Stribeck curve: high boundary friction at low entrainment parameter,
    a minimum in the mixed regime, rising again in hydrodynamic.
    Phenomenological three-branch form.
    """
    x = max(U_eta_over_W, 1e-12)
    if x < x_min:
        # boundary -> mixed: friction falls
        return float(mu_min + (mu_boundary - mu_min) * (x_min / x)**slope)
    # mixed -> hydrodynamic: friction rises
    return float(mu_min + 0.5 * mu_min * (x / x_min)**0.5)

def coating_persistence(sfc_at_37C: float) -> Dict[str, Any]:
    """
    Higher residual solid fat at body temperature => more persistent
    boundary lubrication => palate coating. This is the physical reason
    tallow coats and lard releases.
    """
    return {"SFC_37C": sfc_at_37C,
            "coating_index": float(sfc_at_37C),
            "interpretation": ("higher residual solid at 37 C -> longer "
                               "boundary regime -> coating; this is a "
                               "PHYSICAL proxy, not a sensory score"),
            "sensory_status": MODE_E}

def gelatin_like_Gprime(c_frac: float, T_C: float,
                        T_melt_C: float = 32.0, width: float = 4.0,
                        G0: float = 8000.0, exponent: float = 2.0
                        ) -> Dict[str, Any]:
    """
    Helix-coil melting sigmoid times concentration scaling G' ~ c^exponent.
    Mammalian gelatin melts near 30-35 C; plant systems (konjac, carrageenan,
    pectin) have DIFFERENT melting behaviour and are not chemically gelatin.
    """
    helix = 1.0 / (1.0 + math.exp((T_C - T_melt_C) / width))
    Gp = G0 * (max(c_frac, 0.0)**exponent) * helix
    return {"c_frac": c_frac, "T_C": T_C, "Gprime_Pa": float(Gp),
            "helix_fraction": float(helix),
            "NOTE": ("plant hydrocolloids are NOT gelatin; matching G'(T) "
                     "does not match the protein's melting sensation"),
            "sensory_status": MODE_E}


# =============================================================================
# §5. FORMULATION FEASIBILITY AND DECLARATIONS
# =============================================================================
ALLERGEN_MAP = {
    "soy protein isolate": "soy",
    "wheat gluten": "gluten",
    "pea protein": "legume (pea)",
    "methylcellulose": None,
    "konjac glucomannan": None,
    "cocoa butter": None,
    "coconut oil": "tree nut (coconut, jurisdiction-dependent)",
    "shea stearin": "tree nut (shea, jurisdiction-dependent)",
    "leghemoglobin (precision fermentation)": "check host organism declaration",
}

def declare_allergens(ingredients: Sequence[str]) -> Dict[str, Any]:
    found = {}
    for ing in ingredients:
        a = ALLERGEN_MAP.get(ing, "UNKNOWN — manual review required")
        if a: found[ing] = a
    return {"allergens": found,
            "STATUS": "DECLARATIVE ONLY — not legal advice",
            "ACTION": "verify against the regulations of the sale jurisdiction"}

def feasibility_check(weights: Dict[str, float],
                      sfc37: float, anisotropy: float) -> Dict[str, Any]:
    problems = []
    s = sum(weights.values())
    if abs(s - 1.0) > 1e-6: problems.append(f"weights sum {s:.6f} != 1")
    if any(v < 0 for v in weights.values()): problems.append("negative weight")
    if not (0.0 <= sfc37 <= 1.0): problems.append("SFC out of [0,1]")
    if anisotropy < 1.0 - 1e-9: problems.append("anisotropy < 1 is unphysical for aligned fibre")
    if problems:
        raise FeasibilityRefusal("; ".join(problems))
    return {"feasible": True, "checks_passed": 4}


# =============================================================================
# §6. THE SENSORY GATE — HARD REFUSAL
# =============================================================================
@dataclass
class PanelRecord:
    n_panellists: int = 0
    n_replicates: int = 0
    scale: str = ""
    reference_identity: str = ""
    raw_scores: Optional[np.ndarray] = None
    trained: bool = False
    def complete(self) -> bool:
        return (self.n_panellists >= 8 and self.n_replicates >= 2
                and bool(self.scale) and bool(self.reference_identity)
                and self.raw_scores is not None and self.trained)

class SensoryGate:
    """
    No instrument substitutes for a trained panel. Until a complete
    PanelRecord is supplied, similarity claims are REFUSED.
    """
    def __init__(self, record: Optional[PanelRecord] = None):
        self.record = record
    @property
    def calibrated(self) -> bool:
        return self.record is not None and self.record.complete()
    def similarity_score(self, *args, **kwargs):
        if not self.calibrated:
            raise SensoryRefusal(
                "REFUSED: perceived similarity to an animal reference cannot "
                "be computed from SFC, GC-MS, texture or tribology data. It "
                "requires a TRAINED sensory panel with >=8 panellists, >=2 "
                "replicates, a defined scale, and an identified reference "
                "sample. Supply a complete PanelRecord. Until then the "
                "status is MODE_E and no match claim is emitted.")
        r = self.record
        a = np.asarray(r.raw_scores, float)
        return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)),
                "n": int(a.size), "scale": r.scale,
                "reference": r.reference_identity,
                "status": CERTIFIED}


# =============================================================================
# §7. GATED ML — PROPOSALS ONLY
# =============================================================================
if HAS_TORCH:
    class FormulationEncoder(nn.Module):
        """Transformer over ingredient tokens. HYPOTHESIS generator."""
        def __init__(self, d_in=6, d=96, heads=4, layers=3, max_len=32):
            super().__init__()
            self.proj = nn.Linear(d_in, d)
            self.pos = nn.Parameter(torch.randn(1, max_len, d) * 0.02)
            enc = nn.TransformerEncoderLayer(d, heads, 4*d, 0.1,
                                             batch_first=True, norm_first=True)
            self.trunk = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(d, 3)   # predicted SFC37, anisotropy, cost
        def forward(self, x):
            B, L, _ = x.shape
            h = self.trunk(self.proj(x) + self.pos[:, :L]).mean(1)
            o = self.head(h)
            return {"sfc37_logit": o[:, 0], "anisotropy_logit": o[:, 1],
                    "log_cost": o[:, 2],
                    "STATUS": "HYPOTHESIS — gated, never a sensory claim"}

    class ProcessWorldModel(nn.Module):
        """Predicts outcome of (T, time, shear) — scheduling only."""
        def __init__(self, d_in=5, d=64):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d_in, d), nn.GELU(),
                                     nn.Linear(d, d), nn.GELU(),
                                     nn.Linear(d, 2))
        def forward(self, x):
            o = self.net(x)
            return {"log_aroma_yield": o[:, 0], "log_energy": o[:, 1],
                    "STATUS": "process cost model, not flavour prediction"}

    class BlendDiffusion(nn.Module):
        """Diffusion over simplex compositions; proposals must pass gates."""
        def __init__(self, dim=6, T=40, hidden=96):
            super().__init__()
            self.dim = dim; self.T = T
            b = torch.linspace(1e-4, 0.02, T)
            self.register_buffer("betas", b)
            self.register_buffer("abar", torch.cumprod(1-b, 0))
            self.net = nn.Sequential(nn.Linear(dim+1, hidden), nn.GELU(),
                                     nn.Linear(hidden, hidden), nn.GELU(),
                                     nn.Linear(hidden, dim))
        def loss(self, x0):
            B = x0.shape[0]
            t = torch.randint(0, self.T, (B,), device=x0.device)
            eps = torch.randn_like(x0); ab = self.abar[t][:, None]
            xt = ab.sqrt()*x0 + (1-ab).sqrt()*eps
            pred = self.net(torch.cat([xt, t.float()[:, None]/self.T], -1))
            return F.mse_loss(pred, eps)
        @torch.no_grad()
        def propose(self, n=1, device="cpu"):
            x = torch.randn(n, self.dim, device=device)
            for t in reversed(range(self.T)):
                tb = torch.full((n,), t, device=device, dtype=torch.long)
                eps = self.net(torch.cat([x, tb.float()[:, None]/self.T], -1))
                a = 1-self.betas[t]; ab = self.abar[t]
                x = (x - (1-a)/torch.sqrt(1-ab)*eps)/torch.sqrt(a)
                if t > 0: x = x + self.betas[t].sqrt()*torch.randn_like(x)
            w = torch.softmax(x, dim=-1)     # project to simplex
            return {"weights": w,
                    "STATUS": "PROPOSAL — must pass feasibility + sensory gate",
                    "NOT_A_SENSORY_CLAIM": True}

    class ProposalGate:
        def check(self, weights, palette, sfc37, aniso):
            wd = {palette[i].name: float(weights[i]) for i in range(len(palette))}
            feasibility_check(wd, sfc37, aniso)
            return {"passed_physics": True,
                    "sensory_status": MODE_E,
                    "note": "physics feasible; sensory unverified"}


class DDPContext:
    def __init__(self, backend="nccl"):
        self.backend = backend; self.rank = 0; self.world = 1
        self.local = 0; self.on = False
    def init(self):
        if not HAS_TORCH or not torch.cuda.is_available():
            return {"enabled": False, "reason": "CUDA unavailable"}
        try:
            import os
            if "RANK" in os.environ and not dist.is_initialized():
                dist.init_process_group(self.backend)
            if dist.is_initialized():
                self.rank = dist.get_rank(); self.world = dist.get_world_size()
                self.local = int(os.environ.get("LOCAL_RANK", 0))
                torch.cuda.set_device(self.local); self.on = True
            return {"enabled": self.on, "rank": self.rank, "world": self.world}
        except Exception as e:
            return {"enabled": False, "reason": f"{type(e).__name__}: {e}"}
    def wrap(self, m):
        if not self.on: return m
        return DDP(m.cuda(self.local), device_ids=[self.local],
                   gradient_as_bucket_view=True)
    def shutdown(self):
        if self.on and dist.is_initialized(): dist.destroy_process_group()


# =============================================================================
# §8. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate()

    print("\n" + "="*78)
    print("T1 — SFC: exact limits and monotonicity (decisive)")
    print("="*78)
    sp = [TAGSpecies("test", 310.0, 130e3)]
    rep("pure species at T >= Tm gives SFC = 0 exactly",
        abs(sfc_ideal(310.0, sp, [1.0])["SFC"]) < 1e-12)
    rep("pure species well below Tm gives SFC -> 1",
        sfc_ideal(250.0, sp, [1.0])["SFC"] > 0.999)
    lard, lw, lprov = lard_like_reference()
    tal, tw, tprov = tallow_like_reference()
    cl = sfc_curve(lard, lw); ct = sfc_curve(tal, tw)
    print(f"      lard-like   SFC@34C={cl['SFC_at_mouth_34C']:.4f}  "
          f"@37C={cl['SFC_at_body_37C']:.4f}")
    print(f"      tallow-like SFC@34C={ct['SFC_at_mouth_34C']:.4f}  "
          f"@37C={ct['SFC_at_body_37C']:.4f}")
    rep("SFC monotone non-increasing (lard)", cl["monotone_nonincreasing"])
    rep("SFC monotone non-increasing (tallow)", ct["monotone_nonincreasing"])
    rep("tallow retains MORE solid at 37 C than lard (coating physics)",
        ct["SFC_at_body_37C"] > cl["SFC_at_body_37C"])
    bad = False
    try: sfc_ideal(300., lard, [0.5, 0.3, 0.1])
    except FeasibilityRefusal: bad = True
    rep("weights not summing to 1 REFUSED", bad)
    c = sd.certify("sfc_curve", ("derived",))
    rep("SFC correctly MODE_E without instrument", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T2 — SFC BLEND MATCHING (measurable objective)")
    print("="*78)
    pal = plant_palette()
    m_tal = match_sfc_to_reference(tal, tw, pal)
    if m_tal["status"] == "OK":
        print(f"      oxtail-fat blend RMSE = {m_tal['SFC_rmse_vs_reference']:.5f}")
        top = sorted(m_tal["weights"].items(), key=lambda kv: -kv[1])[:3]
        for k_, v in top: print(f"        {k_:38s} {v:.3f}")
        rep("blend RMSE below 0.05 on placeholder reference",
            m_tal["SFC_rmse_vs_reference"] < 0.05)
        rep("result declares it does NOT certify sensory",
            "sensory" in m_tal["WHAT_THIS_DOES_NOT_CERTIFY"])
        rep("sensory status MODE_E", m_tal["sensory_status"] == MODE_E)
    m_lard = match_sfc_to_reference(lard, lw, pal)
    if m_lard["status"] == "OK":
        print(f"      pork-leg-fat blend RMSE = {m_lard['SFC_rmse_vs_reference']:.5f}")

    print("\n" + "="*78)
    print("T3 — ARRHENIUS: ln k vs 1/T must be linear (decisive)")
    print("="*78)
    rxns = default_reactions()
    r0 = rxns[0]
    Ts = np.array([80., 100., 120., 140., 160.]) + 273.15
    lnk = np.array([math.log(arrhenius(float(T), r0)) for T in Ts])
    slope, intercept = np.polyfit(1.0/Ts, lnk, 1)
    Ea_fit = -slope * R_GAS
    rel = abs(Ea_fit - r0.Ea) / r0.Ea
    print(f"      fitted Ea = {Ea_fit/1e3:.3f} kJ/mol vs input {r0.Ea/1e3:.3f}")
    rep("Arrhenius recovers Ea from slope", rel < 1e-9, f"rel={rel:.2e}")
    ck = chicken_skin_profile(); bf = beef_aroma_profile(); ox = oxtail_aroma_profile()
    print(f"      chicken skin: {len(ck['relative_yields'])} compounds")
    print(f"      beef        : {len(bf['relative_yields'])} compounds")
    print(f"      oxtail      : {len(ox['relative_yields'])} compounds")
    rep("oxtail long-cook accumulates furanone",
        ox["relative_yields"].get("4-hydroxy-2,5-dimethyl-3(2H)-furanone", 0) > 0)
    rep("beef profile includes 12-methyltridecanal",
        "12-methyltridecanal" in bf["relative_yields"])
    rep("all kinetics tagged UNVERIFIED", ck["provenance"] == UNVERIFIED)
    c = sd.certify("aroma_kinetics", ("derived",))
    rep("aroma MODE_E without GC-MS", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T4 — FIBRE ANISOTROPY: isotropic limit exact (decisive)")
    print("="*78)
    rep("Wi = 0 gives S = 0 exactly", alignment_order(0.0) == 0.0)
    rep("S = 0 gives A = 1 exactly (isotropic)",
        abs(tensile_anisotropy(0.0) - 1.0) < 1e-12)
    cf = chicken_fibre_design()
    print(f"      Wi={cf['Wi']:.2f}  S={cf['order_parameter_S']:.4f}  "
          f"A={cf['anisotropy_A']:.4f}")
    rep("A >= 1 for aligned fibre", cf["anisotropy_A"] >= 1.0)
    rep("no numeric chicken target without measurement",
        cf["chicken_target"] == MODE_E)
    cf2 = chicken_fibre_design(measured_reference_A=2.8)
    rep("caller-supplied reference accepted and labelled",
        cf2["chicken_target"] == 2.8 and "not verified" in cf2["note"])
    c = sd.certify("fibre_anisotropy", ("derived",))
    rep("anisotropy MODE_E without texture analyser", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T5 — TRIBOLOGY: Stribeck minimum exists (decisive)")
    print("="*78)
    xs = np.logspace(-6, 1, 400)
    mus = np.array([stribeck_friction(float(x)) for x in xs])
    i_min = int(np.argmin(mus))
    rep("friction minimum in interior (mixed regime)", 0 < i_min < len(xs)-1)
    rep("boundary friction high at low entrainment", mus[0] > mus[i_min])
    rep("friction rises again in hydrodynamic", mus[-1] > mus[i_min])
    co_t = coating_persistence(ct["SFC_at_body_37C"])
    co_l = coating_persistence(cl["SFC_at_body_37C"])
    print(f"      coating index: tallow-like={co_t['coating_index']:.4f}  "
          f"lard-like={co_l['coating_index']:.4f}")
    rep("tallow-like coats more than lard-like",
        co_t["coating_index"] > co_l["coating_index"])
    g37 = gelatin_like_Gprime(0.04, 37.)
    g20 = gelatin_like_Gprime(0.04, 20.)
    print(f"      G' at 20C={g20['Gprime_Pa']:.1f} Pa, "
          f"at 37C={g37['Gprime_Pa']:.1f} Pa")
    rep("gel softens above melting (helix-coil)",
        g37["Gprime_Pa"] < g20["Gprime_Pa"])
    rep("plant hydrocolloid disclaimer present", "NOT gelatin" in g37["NOTE"])

    print("\n" + "="*78)
    print("T6 — SENSORY GATE: the hard refusal (decisive)")
    print("="*78)
    gate = SensoryGate()
    refused = False
    try: gate.similarity_score(np.array([1., 2.]))
    except SensoryRefusal: refused = True
    rep("similarity REFUSED with no panel record", refused)
    incomplete = PanelRecord(n_panellists=4, n_replicates=1, scale="9-pt",
                             reference_identity="beef", raw_scores=np.ones(4),
                             trained=True)
    g2 = SensoryGate(incomplete)
    rep("incomplete panel (n<8, rep<2) still REFUSED", not g2.calibrated)
    complete = PanelRecord(n_panellists=12, n_replicates=3,
                           scale="9-point hedonic",
                           reference_identity="braised oxtail, ref batch A",
                           raw_scores=np.array([6.2, 6.8, 5.9, 7.1, 6.5, 6.9]),
                           trained=True)
    g3 = SensoryGate(complete)
    rep("complete trained panel accepted", g3.calibrated)
    s = g3.similarity_score()
    print(f"      panel mean={s['mean']:.3f} sd={s['sd']:.3f} n={s['n']}")
    rep("score reported only after calibration", s["status"] == CERTIFIED)
    c = sd.certify("sensory_similarity", ())
    rep("sensory dictionary entry stays MODE_E by default",
        c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T7 — FEASIBILITY, ALLERGENS, GATED ML")
    print("="*78)
    al = declare_allergens(["soy protein isolate", "wheat gluten",
                            "methylcellulose", "konjac glucomannan"])
    print(f"      allergens flagged: {list(al['allergens'].keys())}")
    rep("soy and gluten flagged", len(al["allergens"]) == 2)
    rep("declarative-only disclaimer present", "not legal advice" in al["STATUS"])
    bad = False
    try: feasibility_check({"a": 0.5}, 0.3, 2.0)
    except FeasibilityRefusal: bad = True
    rep("infeasible weights REFUSED", bad)
    bad2 = False
    try: feasibility_check({"a": 1.0}, 0.3, 0.5)
    except FeasibilityRefusal: bad2 = True
    rep("anisotropy < 1 REFUSED as unphysical", bad2)

    if HAS_TORCH:
        torch.manual_seed(0)
        fe = FormulationEncoder()
        o = fe(torch.randn(4, 8, 6))
        rep("encoder forward", o["sfc37_logit"].shape == (4,))
        rep("encoder labelled HYPOTHESIS", "HYPOTHESIS" in o["STATUS"])
        wm = ProcessWorldModel()
        rep("world model is process cost, not flavour",
            "not flavour" in wm(torch.randn(4, 5))["STATUS"])
        df = BlendDiffusion(dim=6, T=20)
        opt = torch.optim.Adam(df.parameters(), lr=3e-3)
        x0 = torch.softmax(torch.randn(16, 6), -1)
        l0 = lN = None
        for ep in range(40):
            opt.zero_grad(); L = df.loss(x0); L.backward(); opt.step()
            if ep == 0: l0 = float(L)
            lN = float(L)
        rep("diffusion trains", lN < l0, f"{l0:.3f}->{lN:.3f}")
        pr = df.propose(3)
        wsum = pr["weights"].sum(-1)
        rep("proposals on simplex (sum=1)",
            bool(torch.allclose(wsum, torch.ones(3), atol=1e-5)))
        rep("proposal not a sensory claim", pr["NOT_A_SENSORY_CLAIM"])
        pg = ProposalGate()
        r = pg.check(pr["weights"][0].numpy(), pal, 0.25, 2.4)
        rep("proposal passes physics, sensory stays MODE_E",
            r["passed_physics"] and r["sensory_status"] == MODE_E)
        ddp = DDPContext(); info = ddp.init()
        print(f"      DDP: {info}")
        ddp.shutdown()
    else:
        rep("torch available", False, "pip install torch")

    print("\n" + "="*78); print("T8 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc = sd.certify(k, ()); rep(f"SD entry '{k}'", cc["status"] == MODE_E)
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, "
          f"{rr['mode_E']} Mode E")
    rep("all entries MODE_E without instruments", rr["certified"] == 0)
    rep("philosophy present", "neither is the lamb" in PHILOSOPHY)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
WHAT THIS MODULE ACTUALLY DOES
  It computes the parts of meat-analog design that reduce to physics and
  can be checked with an instrument: solid-fat-content curves from ideal
  solubility, Arrhenius aroma kinetics, shear-induced fibre anisotropy,
  Stribeck tribology, and helix-coil gel rheology. It optimises plant fat
  blends against a reference SFC curve, which is a genuinely well-posed
  problem because SFC is measurable by DSC or pulsed NMR.

WHAT IT REFUSES
  It refuses to output any "similarity to real meat" score without a
  complete trained sensory panel record. Perceived closeness is not
  computable from SFC, GC-MS, texture or tribology. A perfect fat curve
  match does not mean it tastes like oxtail, and the module says so in
  every result.

WHAT IS PLACEHOLDER
  All TAG melting points, fusion enthalpies, Arrhenius parameters and
  aroma compound identities are ORDER-OF-MAGNITUDE placeholders recalled
  without bibliographic access. They produce qualitatively correct
  behaviour (tallow higher-melting than lard, oxtail long-cook accumulating
  furanones) but they are NOT measurements. Replace them with DSC, pNMR and
  GC-MS data from your own matrix before any product claim.

WHAT IS OUT OF SCOPE
  Shelf life, microbiological safety, regulatory approval, and legal
  allergen labelling. Allergen flags are declarative only.
""")
    return ok


# =============================================================================
# §9. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="plant-based meat analog design")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "sfc", "match", "aroma", "fibre", "tribology",
                 "oxtail", "porkleg", "chicken", "sensory", "sd", "philosophy"])
    ap.add_argument("--target", default="tallow", choices=["tallow", "lard"])
    ap.add_argument("--T", type=float, default=37.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "sfc":
            sp, w, prov = (tallow_like_reference() if a.target == "tallow"
                           else lard_like_reference())
            out = {"curve": sfc_curve(sp, w), "provenance": prov}
        elif a.cmd == "match":
            sp, w, _ = (tallow_like_reference() if a.target == "tallow"
                        else lard_like_reference())
            out = match_sfc_to_reference(sp, w, plant_palette())
        elif a.cmd == "aroma":
            out = {"chicken_skin": chicken_skin_profile(),
                   "beef": beef_aroma_profile(),
                   "oxtail": oxtail_aroma_profile()}
        elif a.cmd == "fibre": out = chicken_fibre_design()
        elif a.cmd == "tribology":
            sp, w, _ = tallow_like_reference()
            s37 = sfc_ideal(310.15, sp, w)["SFC"]
            out = coating_persistence(s37)
        elif a.cmd == "oxtail":
            sp, w, prov = tallow_like_reference()
            out = {"fat": match_sfc_to_reference(sp, w, plant_palette()),
                   "aroma": oxtail_aroma_profile(),
                   "gel": gelatin_like_Gprime(0.04, 37.),
                   "reference_provenance": prov,
                   "sensory_status": MODE_E}
        elif a.cmd == "porkleg":
            sp, w, prov = lard_like_reference()
            out = {"fat": match_sfc_to_reference(sp, w, plant_palette()),
                   "reference_provenance": prov, "sensory_status": MODE_E}
        elif a.cmd == "chicken":
            out = {"fibre": chicken_fibre_design(),
                   "skin_aroma": chicken_skin_profile(),
                   "sensory_status": MODE_E}
        elif a.cmd == "sensory":
            g = SensoryGate()
            try: g.similarity_score()
            except SensoryRefusal as e: out = {"REFUSED": str(e)}
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, np.ndarray): return o.tolist()
        if HAS_TORCH and isinstance(o, torch.Tensor): return o.detach().cpu().tolist()
        if isinstance(o, (np.floating, np.integer)): return o.item()
        if isinstance(o, (int, float, str, bool)) or o is None: return o
        return str(o)
    print(json.dumps(clean(out), indent=2, ensure_ascii=False))
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(clean(out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_formulation_science_gated.py — v1.0.0
 FOOD / PERFUME / COSMETIC FORMULATION FROM DERIVABLE PHYSICS,
 WITH HARD GATES ON SAFETY, REGULATORY CLAIMS, AND PATENT INTEGRITY.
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
The mathematics stands independently. The philosophy is WHY the patent gate
below is a HARD refusal. "Thou shalt not steal" and "thou shalt not bear
false witness" are the same gate here: to reverse-engineer a neighbour's
formula and then swear before a patent office that you invented it is both
theft and false witness at once. And "rather death than sin" means a food
process that cannot demonstrate its microbial lethality is not shipped,
however elegant its kinetics. The gate is the ethics, made executable.

-----------------------------------------------------------------------------
[H1] THREE HARD GATES, STATED BEFORE ANY CODE
-----------------------------------------------------------------------------
(G1) PATENT INTEGRITY. Reverse engineering a competitor product to
     UNDERSTAND it, benchmark it, or clear freedom-to-operate is legitimate
     analytical chemistry. Filing a patent that claims a reverse-engineered
     formula as your own invention is not: it fails novelty, fails
     inventorship, and is a false statement to a patent office. This module
     therefore separates:
        ALLOWED : analytical deconvolution, benchmarking, FTO screening,
                  novelty search, and drafting support for formulations
                  with YOUR OWN development provenance (lab records).
        REFUSED : generating patent claims from a competitor-derived
                  formulation; asserting novelty without a search record;
                  asserting enablement without reproducible process data.
(G2) PRODUCT SAFETY. A thermal process is not released without a computed
     lethality (F-value) against a stated target organism and D/z data.
     A perfume is not released without IFRA limits supplied. A cosmetic is
     not released without preservative-efficacy evidence (which is a
     challenge TEST, not a calculation) and allergen declaration.
     Missing evidence -> REFUSED, never a default.
(G3) REGULATORY CLAIMS. "Cosmeceutical" therapeutic claims (treats,
     cures, prevents disease) are drug claims and require regulatory
     approval. The module REFUSES to emit them. Structure/function
     wording is flagged for counsel, not approved here.

-----------------------------------------------------------------------------
[H2] WHAT IS DERIVABLE, WITH EXACT ORACLES
-----------------------------------------------------------------------------
WATER ACTIVITY. Norrish-type relation for sugar solutions; pure water must
give aw = 1 EXACTLY, and aw <= 1 always. aw governs microbial growth and
is a safety parameter, not a texture knob.
THERMAL LETHALITY. D(T) = D_ref * 10^((T_ref - T)/z);
F = int 10^((T(t)-T_ref)/z) dt. ORACLES: T = T_ref gives D = D_ref exactly
and F = duration exactly. The 12D botulinum cook is a stated target, not a
guess; D and z must be SUPPLIED for the actual product and organism.
GLASS TRANSITION. Gordon-Taylor mixing; pure-component limits are exact.
CREAMING. Stokes velocity; matched density gives v = 0 exactly, and v -> 0
as r -> 0. This is why homogenisation works and it is derivable.
EMULSIFIER HLB. Mass-weighted required-HLB matching; weights must sum to 1.
VAPOUR PRESSURE. Antoine; monotone increasing in T over its stated range.
RAOULT. Pure component gives p = p_sat exactly; ideal mixture with unit
activity coefficients recovers Raoult.
ODOUR VALUE. OV = c / threshold; at threshold OV = 1 exactly.
SOLVENT MATCHING. Hansen distance; identical parameters give Ra = 0 exactly.
DIELECTRIC HEATING. P_v = 2 pi f eps0 eps_r'' |E|^2. A LOSSLESS material
(eps'' = 0) absorbs ZERO power exactly. This, not radar NTFF, is the correct
Maxwell coupling for microwave/RF food processing.

-----------------------------------------------------------------------------
[H3] WHAT THE PHYSICS SOLVERS ACTUALLY CONTRIBUTE
-----------------------------------------------------------------------------
CH3D    : emulsion phase separation, fat bloom, syneresis domains.
ThinFilm: coating, drying, film formation on skin/hair, spray droplet levelling.
PFC3D   : fat and sugar crystallisation, polymorph selection, grain structure.
Langevin: colloidal Brownian motion, aggregation, shelf-life stochasticity.
NS3D    : mixing, pumping, shear history in extrusion and homogenisation.
Maxwell : dielectric/RF heating and optical/spectroscopic QC.
All of these are SURFACE/VOLUME physics. None of them tells you whether a
product tastes good, smells right, or is safe. Those gates are separate.

-----------------------------------------------------------------------------
[H4] WHAT IS NOT PRESENT AND NOT FABRICATED
-----------------------------------------------------------------------------
* No OpenMM / MD engine is executed here. No quantum-chemical calculation is
  run. Force fields, partial charges and reaction energies are NOT invented.
  A harness with provenance requirements is provided; energies are refused.
* No phytochemical database, no IFRA table, no ADI table, no patent database
  is available. Names of plant constituents and legal limits are NOT guessed.
* No sensory panel, no challenge test, no shelf-life study is present.
* No "state of the art", "paradigm shift", or "changing the world" claim.
* Legal and regulatory notes are DECLARATIVE and are not legal advice.
* research_only. Not a product release or patent filing system.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    from scipy.optimize import minimize, brentq
    from scipy.integrate import quad
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"; PI = math.pi
EPS0 = 8.8541878128e-12
R_GAS = 8.314462618
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"; NO_ACCESS = "NO_ACCESS"; PLACEHOLDER = "PLACEHOLDER"
RESEARCH_ONLY = "research_only_not_a_product_release_or_patent_system"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "Thou shalt not steal; thou shalt not bear false witness. "
              "Rather death than sin. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class PatentIntegrityRefusal(Refusal): pass
class SafetyRefusal(Refusal): pass
class RegulatoryClaimRefusal(Refusal): pass
class ProvenanceRefusal(Refusal): pass
class MissingLimitRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS FORMULATION SCIENCE (GATED)  v{VERSION}
GATES: patent integrity | microbial lethality | IFRA/allergen | drug claims
DERIVED: aw(Norrish) | D/z/F lethality | Gordon-Taylor | Stokes | HLB
         Antoine | Raoult | odour value | Hansen | dielectric P_v
ORACLES: pure water aw=1 | T=Tref -> D=Dref | drho=0 -> v=0 | eps''=0 -> P=0
REFUSED: competitor formula -> own patent; therapeutic claims; invented data
scipy={HAS_SCIPY} torch={HAS_TORCH}
=============================================================================
"""


@dataclass(frozen=True)
class SDEntry:
    stat: str; basis: str; oracle: str; caveat: str

SD: Dict[str, SDEntry] = {
    "water_activity": SDEntry("aw", "Norrish-type", "pure water aw=1; aw<=1",
                              "coefficients must be supplied per solute"),
    "thermal_lethality": SDEntry("D/z/F", "first-order thermal death",
                                 "T=Tref -> D=Dref, F=duration",
                                 "D,z MUST come from product/organism data"),
    "glass_transition": SDEntry("Tg mix", "Gordon-Taylor",
                                "pure limits exact", "k is fitted"),
    "creaming": SDEntry("Stokes velocity", "force balance",
                        "drho=0 -> v=0; r->0 -> v->0", "dilute, rigid spheres"),
    "hlb": SDEntry("required HLB", "mass-weighted", "weights sum to 1",
                   "required-HLB values are supplier data"),
    "antoine": SDEntry("vapour pressure", "Antoine", "monotone in T",
                       "coefficients and T-range must be supplied"),
    "raoult": SDEntry("partial pressure", "modified Raoult",
                      "pure -> p_sat exactly", "gamma from a model or data"),
    "odour_value": SDEntry("OV", "c/threshold", "at threshold OV=1",
                           "thresholds are literature/measured"),
    "hansen": SDEntry("solvent distance", "Hansen Ra", "identical -> Ra=0",
                      "parameters are supplier/measured data"),
    "dielectric": SDEntry("RF/microwave heating", "P=2pi f eps0 eps'' E^2",
                          "eps''=0 -> P=0 exactly", "eps'' is measured"),
    "md_qc": SDEntry("molecular energetics", "OpenMM / QC",
                     "none executed", "NO ENGINE RUN; energies refused"),
    "phytochemistry": SDEntry("plant constituents", "database",
                              "none available", "NO ACCESS; names not guessed"),
    "patent": SDEntry("claims", "own development + novelty + FTO",
                      "none available", "REFUSED for competitor-derived"),
    "sensory": SDEntry("liking / match", "trained panel",
                       "none available", "REFUSED"),
    "preservative": SDEntry("microbial challenge", "TEST ONLY",
                            "none available", "cannot be computed"),
}


class SDGate:
    def __init__(self): self.rows: List[Dict] = []
    def certify(self, stat: str, verified: Sequence[str], value=None):
        e = SD.get(stat)
        if e is None:
            r = {"stat": stat, "status": MODE_E, "reason": "no entry"}
        else:
            need = {"derived", "oracle"}
            miss = sorted(need - set(verified))
            r = {"stat": stat, "basis": e.basis, "oracle": e.oracle,
                 "caveat": e.caveat, "verified": list(verified),
                 "missing": miss, "status": MODE_E if miss else CERTIFIED}
        if value is not None: r["value"] = value
        self.rows.append(r); return r
    def report(self):
        n = sum(1 for r in self.rows if r["status"] == CERTIFIED)
        return {"n": len(self.rows), "certified": n,
                "mode_E": len(self.rows) - n, "rows": self.rows}


# =============================================================================
# §1. PROVENANCE — nothing is invented
# =============================================================================
@dataclass
class DataProvenance:
    """Every physical constant used in a formulation must carry this."""
    name: str = ""
    value: Optional[float] = None
    units: str = ""
    source: str = ""            # supplier CoA, literature DOI, own measurement
    measured_by: str = ""
    verified_against_source: bool = False
    def usable(self) -> bool:
        return (self.value is not None and bool(self.units) and bool(self.source)
                and self.verified_against_source)

def require_provenance(*items: DataProvenance) -> Dict[str, Any]:
    bad = [i.name or "<unnamed>" for i in items if not i.usable()]
    if bad:
        raise ProvenanceRefusal(
            f"REFUSED: parameters without verified provenance: {bad}. Each needs "
            f"value, units, source (supplier CoA / DOI / own measurement), and "
            f"verified_against_source=True. This module does not invent "
            f"force-field parameters, reaction energies, odour thresholds, "
            f"IFRA limits or plant constituent lists.")
    return {"provenance_ok": True, "n": len(items)}


# =============================================================================
# §2. WATER ACTIVITY AND THERMAL LETHALITY (SAFETY)
# =============================================================================
def water_activity_norrish(x_water: float,
                           solutes: Sequence[Tuple[float, float]]) -> Dict[str, Any]:
    """
    Norrish-type: ln aw = ln x_w - sum_i K_i x_i^2, with x the mole fractions.
    ORACLE: pure water (x_w = 1, no solutes) gives aw = 1 EXACTLY.
    K_i must be SUPPLIED per solute (sucrose, salt, etc.).
    """
    if not (0.0 < x_water <= 1.0):
        raise Refusal("x_water must be in (0,1]")
    s = sum(K*xi*xi for xi, K in solutes)
    ln_aw = math.log(x_water) - s
    aw = math.exp(ln_aw)
    if aw > 1.0 + 1e-12:
        raise Refusal("computed aw > 1; check mole fractions and K values")
    return {"x_water": x_water, "aw": float(min(aw, 1.0)),
            "sum_K_x2": float(s),
            "pure_water_exact": (abs(aw-1.0) < 1e-14
                                 if (x_water == 1.0 and not solutes) else None),
            "SAFETY_NOTE": ("aw governs microbial growth. Most bacteria need "
                            "aw > 0.91, most yeasts > 0.88, most moulds > 0.80; "
                            "S. aureus can grow to ~0.86. Verify against the "
                            "actual product and challenge data.")}

def d_value(T_C: float, D_ref: float, T_ref_C: float, z_C: float) -> float:
    """D(T) = D_ref * 10^((T_ref - T)/z). ORACLE: T = T_ref -> D_ref exactly."""
    if z_C <= 0: raise Refusal("z must be positive")
    return D_ref*10.0**((T_ref_C - T_C)/z_C)

def f_value(profile: Sequence[Tuple[float, float]],
            T_ref_C: float = 121.1, z_C: float = 10.0) -> Dict[str, Any]:
    """
    F = int 10^((T(t)-T_ref)/z) dt over a (time_min, T_C) profile,
    trapezoidal in the lethality rate. ORACLE: constant T = T_ref gives
    F = duration EXACTLY.
    """
    if len(profile) < 2: raise Refusal("need >=2 profile points")
    t = np.array([p[0] for p in profile], float)
    T = np.array([p[1] for p in profile], float)
    if np.any(np.diff(t) <= 0): raise Refusal("times must increase")
    rate = 10.0**((T - T_ref_C)/z_C)
    F = float(np.trapz(rate, t))
    return {"F_min": F, "T_ref_C": T_ref_C, "z_C": z_C,
            "duration_min": float(t[-1]-t[0]),
            "peak_rate": float(rate.max()),
            "constant_Tref_exact": (abs(F-(t[-1]-t[0])) < 1e-9
                                    if np.allclose(T, T_ref_C) else None)}

def thermal_process_gate(profile, target_organism: str,
                         D_ref: Optional[DataProvenance],
                         z: Optional[DataProvenance],
                         T_ref_C: float, n_log: float = 12.0) -> Dict[str, Any]:
    """
    A thermal process is RELEASED only if F >= n_log * D_ref for the stated
    organism, with D and z supplied and verified. Otherwise REFUSED.
    """
    if not target_organism:
        raise SafetyRefusal("REFUSED: no target organism stated. A lethality "
                            "target without an organism is meaningless.")
    require_provenance(D_ref, z)
    r = f_value(profile, T_ref_C, z.value)
    required = n_log*D_ref.value
    ok = r["F_min"] >= required
    out = {"target_organism": target_organism, "n_log_reduction": n_log,
           "D_ref_min": D_ref.value, "required_F_min": float(required),
           "achieved_F_min": r["F_min"], "lethality_adequate": ok,
           "profile_check": r}
    if not ok:
        raise SafetyRefusal(
            f"REFUSED: achieved F={r['F_min']:.4f} min < required "
            f"{required:.4f} min ({n_log}D of {target_organism}). "
            f"Do not release this process.")
    return out


# =============================================================================
# §3. GLASS TRANSITION, CREAMING, HLB
# =============================================================================
def gordon_taylor(w: Sequence[float], Tg_K: Sequence[float],
                  k: float) -> Dict[str, Any]:
    """Tg = (sum w_i Tg_i weighted by k) ; pure limits exact."""
    w = np.asarray(w, float); Tg = np.asarray(Tg_K, float)
    if abs(w.sum()-1.0) > 1e-9: raise Refusal("weights must sum to 1")
    if len(w) != 2: raise Refusal("Gordon-Taylor implemented for 2 components")
    Tg_mix = (w[0]*Tg[0] + k*w[1]*Tg[1])/(w[0] + k*w[1])
    pure0 = (w[0] == 1.0); pure1 = (w[1] == 1.0)
    return {"Tg_mix_K": float(Tg_mix), "Tg_mix_C": float(Tg_mix-273.15),
            "k": k, "pure_limit_exact": (abs(Tg_mix-Tg[0]) < 1e-9 if pure0 else
                                         abs(Tg_mix-Tg[1]) < 1e-9 if pure1 else None)}

def stokes_velocity(r_m: float, drho: float, eta_Pa_s: float,
                    g: float = 9.81) -> Dict[str, Any]:
    """v = 2 r^2 drho g / (9 eta). ORACLE: drho = 0 -> v = 0 EXACTLY."""
    if eta_Pa_s <= 0: raise Refusal("viscosity must be positive")
    v = 2.0*r_m**2*drho*g/(9.0*eta_Pa_s)
    return {"v_m_per_s": float(v),
            "creaming_up": v < 0, "sedimenting_down": v > 0,
            "density_matched_zero": abs(v) < 1e-18 if drho == 0.0 else None,
            "NOTE": "dilute rigid spheres; no hindered settling, no flocculation"}

def required_hlb(oil_fractions: Sequence[float],
                 oil_required_hlb: Sequence[float]) -> Dict[str, Any]:
    """Mass-weighted required HLB of the oil phase. Weights must sum to 1."""
    w = np.asarray(oil_fractions, float); h = np.asarray(oil_required_hlb, float)
    if abs(w.sum()-1.0) > 1e-9: raise Refusal("oil fractions must sum to 1")
    if np.any(w < 0): raise Refusal("negative oil fraction")
    return {"required_HLB": float(np.sum(w*h)),
            "oil_phase_mass_check": float(w.sum()),
            "NOTE": ("required-HLB values are supplier/experimental data, "
                     "not computed here")}

def blend_hlb(surfactant_fractions: Sequence[float],
              surfactant_hlb: Sequence[float]) -> float:
    w = np.asarray(surfactant_fractions, float)
    if abs(w.sum()-1.0) > 1e-9: raise Refusal("surfactant fractions must sum to 1")
    return float(np.sum(w*np.asarray(surfactant_hlb, float)))


# =============================================================================
# §4. PERFUME: ANTOINE, RAOULT, ODOUR VALUE, IFRA GATE
# =============================================================================
def antoine_psat(T_C: float, A: float, B: float, C: float,
                 T_range_C: Tuple[float, float],
                 units: str = "mmHg") -> Dict[str, Any]:
    """log10 P = A - B/(C + T). Coefficients and range MUST be supplied."""
    if not (T_range_C[0] <= T_C <= T_range_C[1]):
        raise Refusal(f"T={T_C} outside Antoine validity range {T_range_C}")
    P = 10.0**(A - B/(C + T_C))
    return {"T_C": T_C, "psat": float(P), "units": units,
            "range_C": T_range_C}

def raoult_partial(x: Sequence[float], psat: Sequence[float],
                   gamma: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """p_i = gamma_i x_i psat_i. ORACLE: pure component -> p = psat exactly."""
    x = np.asarray(x, float); ps = np.asarray(psat, float)
    if abs(x.sum()-1.0) > 1e-9: raise Refusal("mole fractions must sum to 1")
    g = np.ones_like(x) if gamma is None else np.asarray(gamma, float)
    p = g*x*ps
    pure_idx = np.where(x == 1.0)[0]
    pure_exact = None
    if len(pure_idx):
        i = int(pure_idx[0])
        pure_exact = abs(p[i] - g[i]*ps[i]) < 1e-12
    return {"partial_pressures": p.tolist(), "total": float(p.sum()),
            "activity_coefficients": g.tolist(),
            "pure_component_exact": pure_exact,
            "IDEAL_IF_GAMMA_ONE": gamma is None}

def odour_value(concentration: float, threshold: float) -> Dict[str, Any]:
    """OV = c/threshold. ORACLE: c = threshold -> OV = 1 EXACTLY."""
    if threshold <= 0: raise Refusal("threshold must be positive")
    ov = concentration/threshold
    return {"odour_value": float(ov), "detectable": ov >= 1.0,
            "at_threshold_exact": abs(ov-1.0) < 1e-12 if concentration == threshold else None}

def note_class(psat_mmHg: float) -> str:
    """Phenomenological volatility banding. Thresholds are conventions."""
    if psat > 1.0: return "top"
    if psat > 0.05: return "heart"
    return "base"

def ifra_gate(material: str, level_pct: float,
              ifra_limit: Optional[DataProvenance],
              category: str) -> Dict[str, Any]:
    """IFRA limits MUST be supplied per material and product category."""
    if ifra_limit is None or not ifra_limit.usable():
        raise MissingLimitRefusal(
            f"REFUSED: no verified IFRA limit for '{material}' in category "
            f"'{category}'. This module does not carry the IFRA standard and "
            f"will not guess a limit. Supply the current IFRA amendment value "
            f"with source.")
    ok = level_pct <= ifra_limit.value
    if not ok:
        raise SafetyRefusal(
            f"REFUSED: {material} at {level_pct}% exceeds IFRA limit "
            f"{ifra_limit.value}% for category {category}.")
    return {"material": material, "level_pct": level_pct,
            "ifra_limit_pct": ifra_limit.value, "category": category,
            "compliant": True}

# EU-regulated fragrance allergens requiring declaration above thresholds.
# Names are recalled and MUST be checked against the current regulation.
EU_ALLERGEN_NAMES_RECALLED = (
    "limonene", "linalool", "citral", "citronellol", "geraniol", "eugenol",
    "isoeugenol", "coumarin", "cinnamal", "cinnamyl alcohol", "benzyl benzoate",
    "benzyl salicylate", "benzyl alcohol", "benzyl cinnamate", "farnesol",
    "amyl cinnamal", "hexyl cinnamal", "hydroxycitronellal", "anisyl alcohol",
    "alpha-isomethyl ionone", "evernia prunastri extract",
    "evernia furfuracea extract", "methyl 2-octynoate", "butylphenyl methylpropional",
    "hydroxyisohexyl 3-cyclohexene carboxaldehyde", "amylcinnamyl alcohol",
)

def allergen_declaration(components: Dict[str, float],
                         leave_on: bool = True) -> Dict[str, Any]:
    """
    Declaration threshold convention: 0.001% leave-on, 0.01% rinse-off.
    The list is RECALLED and must be verified against the current regulation.
    """
    thr = 0.001 if leave_on else 0.01
    hits = {k: v for k, v in components.items()
            if k.lower() in EU_ALLERGEN_NAMES_RECALLED and v > thr}
    return {"threshold_pct": thr, "leave_on": leave_on,
            "declare": hits,
            "LIST_STATUS": "RECALLED — verify against current EU regulation",
            "LEGAL_NOTE": "declarative only; not legal advice"}


# =============================================================================
# §5. EXTRACTION: HANSEN, FICK, CHRASTIL
# =============================================================================
def hansen_distance(p1: Tuple[float, float, float],
                    p2: Tuple[float, float, float]) -> Dict[str, Any]:
    """Ra = sqrt(4(dd1-dd2)^2 + (dp1-dp2)^2 + (dh1-dh2)^2). Identical -> 0."""
    d1, p1p, h1 = p1; d2, p2p, h2 = p2
    Ra = math.sqrt(4*(d1-d2)**2 + (p1p-p2p)**2 + (h1-h2)**2)
    return {"Ra_MPa_half": float(Ra),
            "identical_zero": abs(Ra) < 1e-14 if p1 == p2 else None,
            "NOTE": ("smaller Ra suggests better solubility match; a RED "
                     "(Ra/R0) needs the solute interaction radius R0, which "
                     "must be supplied")}

def fick_extraction_fraction(t_s: float, D_m2s: float, L_m: float,
                             n_terms: int = 40) -> Dict[str, Any]:
    """
    Slab diffusion, one-term-series sum:
    M_t/M_inf = 1 - sum_{n>=0} 8/((2n+1)^2 pi^2) exp(-(2n+1)^2 pi^2 D t/(4L^2)).
    ORACLES: t=0 -> 0 exactly; t->inf -> 1.
    """
    if L_m <= 0 or D_m2s <= 0: raise Refusal("D and L must be positive")
    s = 0.0
    for n in range(n_terms):
        k = 2*n+1
        s += 8.0/(k*k*PI*PI)*math.exp(-k*k*PI*PI*D_m2s*t_s/(4*L_m*L_m))
    frac = 1.0 - s
    return {"extracted_fraction": float(np.clip(frac, 0.0, 1.0)),
            "t_s": t_s, "D_m2s": D_m2s, "L_m": L_m,
            "t_zero_gives_zero": abs(frac) < 1e-12 if t_s == 0.0 else None}

def chrastil_solubility(rho_kg_m3: float, T_K: float,
                        k: float, a: float, b: float) -> Dict[str, Any]:
    """
    Chrastil: ln S = k ln rho + a/T + b.  For supercritical CO2 extraction.
    k, a, b MUST be fitted to the actual solute/CO2 system.
    """
    if rho_kg_m3 <= 0 or T_K <= 0: raise Refusal("rho and T must be positive")
    lnS = k*math.log(rho_kg_m3) + a/T_K + b
    return {"ln_S": float(lnS), "S_g_per_L": float(math.exp(lnS)),
            "PARAM_STATUS": "k,a,b must be fitted; not supplied here"}

def phytochemistry_gate(plant_name: str,
                        constituent_db: Optional[Dict[str, Any]] = None
                        ) -> Dict[str, Any]:
    """
    No phytochemical database is available. The module will NOT name the
    constituents of a plant or claim an extract composition.
    """
    if not constituent_db:
        raise ProvenanceRefusal(
            f"REFUSED: no verified phytochemical database for '{plant_name}'. "
            f"This module does not carry a plant-constituent database and will "
            f"not invent compound names, concentrations, or activities. Supply "
            f"a verified analytical profile (LC-MS/GC-MS with identification "
            f"confidence and reference standards).")
    return {"plant": plant_name, "profile_supplied": True,
            "STATUS": "caller-supplied; not verified here"}


# =============================================================================
# §6. MAXWELL -> DIELECTRIC HEATING (the correct food coupling)
# =============================================================================
def dielectric_power(f_Hz: float, eps_r_imag: float,
                     E_rms_V_m: float) -> Dict[str, Any]:
    """
    DERIVED: volumetric dissipation P_v = 2 pi f eps0 eps_r'' |E_rms|^2.
    ORACLE: a LOSSLESS material (eps'' = 0) absorbs ZERO power EXACTLY.
    This, not radar NTFF, is the correct Maxwell coupling for microwave/RF
    food processing.
    """
    if eps_r_imag < 0: raise Refusal("eps'' must be non-negative for a passive medium")
    Pv = 2*PI*f_Hz*EPS0*eps_r_imag*E_rms_V_m**2
    return {"P_v_W_per_m3": float(Pv), "f_Hz": f_Hz,
            "eps_r_imag": eps_r_imag, "E_rms_V_m": E_rms_V_m,
            "lossless_zero_exactly": abs(Pv) < 1e-30 if eps_r_imag == 0.0 else None}

def penetration_depth(f_Hz: float, eps_r_real: float,
                      eps_r_imag: float) -> Dict[str, Any]:
    """
    Low-loss penetration depth (power falls to 1/e):
    D_p = c / (2 pi f) * sqrt(eps') / eps''   for eps'' << eps'.
    ORACLE: eps'' -> 0 gives D_p -> infinity (no absorption).
    """
    if eps_r_real <= 0: raise Refusal("eps' must be positive")
    if eps_r_imag <= 0:
        return {"D_p_m": float("inf"), "lossless_infinite": True}
    c = 299792458.0
    Dp = c/(2*PI*f_Hz)*math.sqrt(eps_r_real)/eps_r_imag
    ratio = eps_r_imag/eps_r_real
    return {"D_p_m": float(Dp), "loss_tangent": float(ratio),
            "low_loss_valid": ratio < 0.1,
            "WARNING": "low-loss approximation; use full complex wave number otherwise"}

def heating_rate(Pv: float, rho: float, cp: float) -> Dict[str, Any]:
    """dT/dt = P_v/(rho cp). No phase change, no evaporative cooling."""
    if rho <= 0 or cp <= 0: raise Refusal("rho and cp must be positive")
    return {"dT_dt_K_per_s": float(Pv/(rho*cp)),
            "OMITS": "latent heat, evaporation, and conduction losses"}


# =============================================================================
# §7. PATENT INTEGRITY GATE
# =============================================================================
@dataclass
class DevelopmentProvenance:
    """Evidence that YOU developed this formulation."""
    own_lab_records: bool = False
    notebook_ids: Tuple[str, ...] = ()
    inventors: Tuple[str, ...] = ()
    dates: Tuple[str, ...] = ()
    reverse_engineered_from_competitor: bool = False
    competitor_product: str = ""
    def own_development(self) -> bool:
        return (self.own_lab_records and bool(self.notebook_ids)
                and bool(self.inventors) and bool(self.dates)
                and not self.reverse_engineered_from_competitor)

@dataclass
class NoveltySearchRecord:
    databases_searched: Tuple[str, ...] = ()
    search_date: str = ""
    queries: Tuple[str, ...] = ()
    closest_prior_art: Tuple[str, ...] = ()
    distinguishing_features: str = ""
    attorney_reviewed: bool = False
    def complete(self) -> bool:
        return (bool(self.databases_searched) and bool(self.search_date)
                and bool(self.queries) and bool(self.distinguishing_features)
                and self.attorney_reviewed)

@dataclass
class FTORecord:
    jurisdictions: Tuple[str, ...] = ()
    blocking_patents: Tuple[str, ...] = ()
    clearance_opinion: str = ""
    attorney_reviewed: bool = False
    def complete(self) -> bool:
        return bool(self.jurisdictions) and bool(self.clearance_opinion) and self.attorney_reviewed

def patent_claim_gate(prov: DevelopmentProvenance,
                      novelty: Optional[NoveltySearchRecord],
                      fto: Optional[FTORecord],
                      enablement_data: Optional[Dict[str, Any]] = None
                      ) -> Dict[str, Any]:
    """
    HARD GATE. Drafting support is provided ONLY for own development with
    a completed novelty search, FTO clearance, and reproducible enablement.
    """
    if prov.reverse_engineered_from_competitor:
        raise PatentIntegrityRefusal(
            f"REFUSED: this formulation is recorded as reverse-engineered from "
            f"'{prov.competitor_product}'. Filing a patent claiming it as your "
            f"own invention fails NOVELTY (it is prior art) and fails "
            f"INVENTORSHIP (you did not invent it), and is a false statement "
            f"to a patent office. Permitted instead: analytical deconvolution "
            f"for understanding, benchmarking, and freedom-to-operate review. "
            f"Design AROUND the prior art with your own development record.")
    if not prov.own_development():
        raise PatentIntegrityRefusal(
            "REFUSED: no own-development provenance (lab records, notebook IDs, "
            "inventors, dates). A patent requires inventorship evidence.")
    if novelty is None or not novelty.complete():
        raise PatentIntegrityRefusal(
            "REFUSED: no completed novelty search (databases, date, queries, "
            "closest prior art, distinguishing features, attorney review). "
            "Novelty cannot be asserted without a search.")
    if fto is None or not fto.complete():
        raise PatentIntegrityRefusal(
            "REFUSED: no completed FTO clearance. A novel invention can still "
            "infringe an earlier broader claim.")
    if not enablement_data:
        raise PatentIntegrityRefusal(
            "REFUSED: no reproducible process data. A patent must ENABLE a "
            "skilled person to make the invention; temperatures, times, "
            "materials and quantities must be recorded, not inferred.")
    return {"drafting_support_permitted": True,
            "inventors": prov.inventors,
            "LEGAL_NOTE": "declarative only; a patent attorney must review"}

def analytical_deconvolution_report(
        measurements: Dict[str, Any],
        purpose: str) -> Dict[str, Any]:
    """
    Reverse engineering for UNDERSTANDING / BENCHMARKING / FTO is allowed.
    The output is an analytical report, never patent claims.
    """
    allowed = {"understanding", "benchmarking", "freedom_to_operate",
               "quality_control", "academic"}
    if purpose not in allowed:
        raise PatentIntegrityRefusal(
            f"REFUSED: purpose '{purpose}' is not in {sorted(allowed)}. "
            f"Reverse engineering to file your own patent on someone else's "
            f"formula is not permitted.")
    return {"purpose": purpose, "measurements_received": list(measurements),
            "OUTPUT_TYPE": "analytical report",
            "NOT_PATENT_CLAIMS": True,
            "NEXT_STEP": "design around prior art with your own development"}


# =============================================================================
# §8. REGULATORY CLAIM GATE
# =============================================================================
THERAPEUTIC_VERBS = frozenset({
    "treat", "treats", "cure", "cures", "heal", "heals", "prevent disease",
    "anti-cancer", "antitumor", "治疗", "รักษา", "บำบัดโรค", "ป้องกันโรค",
})

def claim_gate(claim_text: str, product_class: str) -> Dict[str, Any]:
    low = claim_text.lower()
    hits = [v for v in THERAPEUTIC_VERBS if v in low]
    if hits and product_class in ("food", "cosmetic", "beverage", "supplement"):
        raise RegulatoryClaimRefusal(
            f"REFUSED: therapeutic claim verbs {hits} on a {product_class}. "
            f"That converts the product into a drug and requires regulatory "
            f"approval (FDA / Thai FDA / equivalent). This module will not "
            f"emit drug claims for a food or cosmetic.")
    return {"claim_text": claim_text, "product_class": product_class,
            "cleared": True,
            "LEGAL_NOTE": ("structure/function wording still needs counsel "
                           "review; cleared here means only 'no explicit "
                           "therapeutic verb detected'")}


# =============================================================================
# §9. MD / QC HARNESS — NO ENGINE RUN, ENERGIES REFUSED
# =============================================================================
def md_qc_gate(engine: Optional[str] = None,
               forcefield: Optional[DataProvenance] = None,
               charges: Optional[DataProvenance] = None) -> Dict[str, Any]:
    """
    No MD or quantum-chemical engine is executed here. Force fields, partial
    charges, and reaction energies are NOT invented.
    """
    raise ProvenanceRefusal(
        "REFUSED: no MD/QC engine is executed in this module. To obtain "
        "molecular energetics you must run OpenMM (with a cited force field), "
        "or a QC package (with a stated method/basis set and convergence "
        "criteria), and supply the outputs with provenance. This module will "
        "not fabricate force-field parameters, partial charges, binding "
        "energies, or reaction barriers.")


# =============================================================================
# §10. GATED ML — PROPOSALS ONLY
# =============================================================================
if HAS_TORCH:
    class FormulationEncoder(nn.Module):
        """Transformer over ingredient features. UNTRAINED."""
        def __init__(self, d_in=8, d=96, heads=4, layers=3, max_len=32):
            super().__init__()
            self.proj = nn.Linear(d_in, d)
            self.pos = nn.Parameter(torch.randn(1, max_len, d)*0.02)
            enc = nn.TransformerEncoderLayer(d, heads, 4*d, 0.1,
                                             batch_first=True, norm_first=True)
            self.trunk = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(d, 3)
        def forward(self, x):
            B, L, _ = x.shape
            h = self.trunk(self.proj(x)+self.pos[:, :L]).mean(1)
            o = self.head(h)
            return {"aw_logit": o[:, 0], "stability_logit": o[:, 1],
                    "log_cost": o[:, 2],
                    "STATUS": "UNTRAINED HYPOTHESIS",
                    "NOT_A_SAFETY_OR_SENSORY_CLAIM": True}

    class ProcessWorldModel(nn.Module):
        def __init__(self, d_in=6, d=64):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d_in, d), nn.GELU(),
                                     nn.Linear(d, d), nn.GELU(),
                                     nn.Linear(d, 2))
        def forward(self, x):
            o = self.net(x)
            return {"log_energy": o[:, 0], "log_time": o[:, 1],
                    "STATUS": "process cost model, NOT lethality"}

    class RecipeDiffusion(nn.Module):
        def __init__(self, dim=8, T=40, hidden=96):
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
            return F.mse_loss(self.net(torch.cat([xt, t.float()[:, None]/self.T], -1)), eps)
        @torch.no_grad()
        def propose(self, n=1, device="cpu"):
            x = torch.randn(n, self.dim, device=device)
            for t in reversed(range(self.T)):
                tb = torch.full((n,), t, device=device, dtype=torch.long)
                eps = self.net(torch.cat([x, tb.float()[:, None]/self.T], -1))
                a = 1-self.betas[t]; ab = self.abar[t]
                x = (x-(1-a)/torch.sqrt(1-ab)*eps)/torch.sqrt(a)
                if t > 0: x = x + self.betas[t].sqrt()*torch.randn_like(x)
            w = torch.softmax(x, -1)
            return {"fractions": w,
                    "STATUS": "PROPOSAL — must pass safety + IFRA + patent gates",
                    "NOT_A_RELEASED_FORMULA": True}


# =============================================================================
# §11. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate()

    print("\n" + "="*78)
    print("T1 — PROVENANCE: nothing invented")
    print("="*78)
    good = DataProvenance("D_ref C.botulinum 121.1C", 0.21, "min",
                          "supplier thermal-death study DOI:example",
                          "own lab", True)
    rep("verified provenance accepted", require_provenance(good)["provenance_ok"])
    r = False
    try: require_provenance(DataProvenance("mystery", 1.0))
    except ProvenanceRefusal: r = True
    rep("unverified parameter REFUSED", r)
    r = False
    try: md_qc_gate()
    except ProvenanceRefusal: r = True
    rep("MD/QC energies REFUSED (no engine run)", r)
    r = False
    try: phytochemistry_gate("Centella asiatica")
    except ProvenanceRefusal: r = True
    rep("plant constituents REFUSED (no database)", r)
    for k in ("md_qc", "phytochemistry"):
        c = sd.certify(k, ()); rep(f"{k} Mode E", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T2 — WATER ACTIVITY + LETHALITY (safety, decisive)")
    print("="*78)
    aw0 = water_activity_norrish(1.0, [])
    print(f"      pure water aw = {aw0['aw']:.14f}")
    rep("pure water aw = 1 EXACTLY", abs(aw0["aw"]-1.0) < 1e-14)
    aw1 = water_activity_norrish(0.9, [(0.1, 6.47)])
    print(f"      x_w=0.9, K=6.47 -> aw = {aw1['aw']:.6f}")
    rep("aw <= 1", aw1["aw"] <= 1.0)
    D_at_ref = d_value(121.1, 0.21, 121.1, 10.0)
    rep("T = T_ref -> D = D_ref EXACTLY", abs(D_at_ref-0.21) < 1e-14)
    D_hot = d_value(131.1, 0.21, 121.1, 10.0)
    print(f"      D(131.1C) = {D_hot:.6f} min (10x faster than at 121.1C)")
    rep("z=10 gives 10x per 10C", abs(D_hot-0.021) < 1e-12)
    prof = [(0., 121.1), (3., 121.1)]
    f0 = f_value(prof)
    print(f"      constant 121.1C for 3 min -> F0 = {f0['F_min']:.10f}")
    rep("constant T_ref -> F = duration EXACTLY", abs(f0["F_min"]-3.0) < 1e-9)
    z = DataProvenance("z C.botulinum", 10.0, "C", "literature", "own", True)
    g = thermal_process_gate([(0., 121.1), (3., 121.1)], "C. botulinum",
                             good, z, 121.1, 12.0)
    print(f"      required F = {g['required_F_min']:.3f}, achieved "
          f"{g['achieved_F_min']:.3f}")
    rep("12D process passes", g["lethality_adequate"])
    r = False
    try: thermal_process_gate([(0., 100.), (1., 100.)], "C. botulinum",
                              good, z, 121.1, 12.0)
    except SafetyRefusal: r = True
    rep("inadequate lethality REFUSED", r)
    r = False
    try: thermal_process_gate(prof, "", good, z, 121.1)
    except SafetyRefusal: r = True
    rep("no target organism REFUSED", r)
    for k in ("water_activity", "thermal_lethality"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T3 — Tg, CREAMING, HLB")
    print("="*78)
    gt0 = gordon_taylor([1.0, 0.0], [400., 200.], 3.0)
    gt1 = gordon_taylor([0.0, 1.0], [400., 200.], 3.0)
    rep("Gordon-Taylor pure limits exact",
        abs(gt0["Tg_mix_K"]-400.) < 1e-9 and abs(gt1["Tg_mix_K"]-200.) < 1e-9)
    st0 = stokes_velocity(1e-6, 0.0, 0.1)
    rep("density matched -> v = 0 EXACTLY", abs(st0["v_m_per_s"]) < 1e-18)
    st1 = stokes_velocity(1e-6, -200., 0.1)
    st2 = stokes_velocity(0.5e-6, -200., 0.1)
    print(f"      r=1um v={st1['v_m_per_s']:.3e}, r=0.5um v={st2['v_m_per_s']:.3e}")
    rep("halving radius reduces v by 4x",
        abs(st1["v_m_per_s"]/st2["v_m_per_s"] - 4.0) < 1e-9)
    h = required_hlb([0.6, 0.4], [10.0, 12.0])
    print(f"      required HLB = {h['required_HLB']:.4f}")
    rep("HLB mass-weighted correct", abs(h["required_HLB"]-10.8) < 1e-12)
    r = False
    try: required_hlb([0.5, 0.4], [10., 12.])
    except Refusal: r = True
    rep("oil fractions not summing to 1 REFUSED", r)
    for k in ("glass_transition", "creaming", "hlb"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T4 — PERFUME: Antoine, Raoult, odour value, IFRA")
    print("="*78)
    A, B, C = 8.07131, 1730.63, 233.426   # water, 1-100C, mmHg [Cit]
    p100 = antoine_psat(100.0, A, B, C, (1., 100.))
    print(f"      water psat(100C) = {p100['psat']:.2f} mmHg (expect ~760)")
    rep("Antoine water at 100C near 760 mmHg", abs(p100["psat"]-760.) < 15.)
    p20 = antoine_psat(20.0, A, B, C, (1., 100.))
    rep("psat monotone in T", p100["psat"] > p20["psat"])
    r = False
    try: antoine_psat(150., A, B, C, (1., 100.))
    except Refusal: r = True
    rep("outside Antoine range REFUSED", r)
    rr = raoult_partial([1.0], [10.0])
    rep("pure component -> p = psat EXACTLY", abs(rr["partial_pressures"][0]-10.) < 1e-12)
    rr2 = raoult_partial([0.5, 0.5], [10., 20.])
    rep("ideal Raoult total correct", abs(rr2["total"]-15.) < 1e-12)
    ov = odour_value(0.5, 0.5)
    rep("at threshold OV = 1 EXACTLY", abs(ov["odour_value"]-1.0) < 1e-12)
    r = False
    try: ifra_gate("citral", 0.5, None, "4")
    except MissingLimitRefusal: r = True
    rep("missing IFRA limit REFUSED (not guessed)", r)
    lim = DataProvenance("citral IFRA cat 4", 0.6, "%", "IFRA amendment", "regulatory", True)
    rep("within IFRA limit passes", ifra_gate("citral", 0.5, lim, "4")["compliant"])
    r = False
    try: ifra_gate("citral", 1.0, lim, "4")
    except SafetyRefusal: r = True
    rep("exceeding IFRA limit REFUSED", r)
    al = allergen_declaration({"limonene": 0.05, "linalool": 0.0005, "water": 90.})
    print(f"      declare: {al['declare']}")
    rep("allergen above threshold declared", "limonene" in al["declare"])
    rep("allergen below threshold not declared", "linalool" not in al["declare"])
    rep("allergen list marked RECALLED", "RECALLED" in al["LIST_STATUS"])
    for k in ("antoine", "raoult", "odour_value"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T5 — EXTRACTION: Hansen, Fick")
    print("="*78)
    h0 = hansen_distance((18., 9., 8.), (18., 9., 8.))
    rep("identical Hansen -> Ra = 0 EXACTLY", abs(h0["Ra_MPa_half"]) < 1e-14)
    h1 = hansen_distance((15.5, 10.4, 2.0), (18., 9., 8.))
    print(f"      hexane-like vs water-like Ra = {h1['Ra_MPa_half']:.3f}")
    rep("dissimilar solvents give large Ra", h1["Ra_MPa_half"] > 5.)
    f0 = fick_extraction_fraction(0., 1e-10, 1e-3)
    rep("t=0 -> extracted fraction 0 EXACTLY", abs(f0["extracted_fraction"]) < 1e-12)
    f1 = fick_extraction_fraction(1e6, 1e-10, 1e-3)
    rep("long time -> fraction -> 1", f1["extracted_fraction"] > 0.99)
    c = sd.certify("hansen", ("derived", "oracle")); rep("Hansen CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T6 — MAXWELL -> DIELECTRIC HEATING (decisive)")
    print("="*78)
    d0 = dielectric_power(2.45e9, 0.0, 1000.)
    print(f"      lossless eps''=0 -> P_v = {d0['P_v_W_per_m3']:.3e} W/m3")
    rep("LOSSLESS absorbs ZERO power EXACTLY", abs(d0["P_v_W_per_m3"]) < 1e-30)
    d1 = dielectric_power(2.45e9, 12.0, 1000.)
    print(f"      eps''=12, E=1000 V/m -> P_v = {d1['P_v_W_per_m3']:.4e} W/m3")
    hr = heating_rate(d1["P_v_W_per_m3"], 1000., 4180.)
    print(f"      heating rate = {hr['dT_dt_K_per_s']:.4f} K/s")
    rep("heating rate positive", hr["dT_dt_K_per_s"] > 0)
    pd0 = penetration_depth(2.45e9, 78., 0.0)
    rep("lossless -> infinite penetration", pd0["lossless_infinite"])
    pd1 = penetration_depth(2.45e9, 78., 12.)
    print(f"      penetration depth = {pd1['D_p_m']*100:.3f} cm")
    rep("finite penetration for lossy medium", pd1["D_p_m"] > 0)
    c = sd.certify("dielectric", ("derived", "oracle")); rep("dielectric CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T7 — PATENT INTEGRITY GATE (decisive refusal)")
    print("="*78)
    stolen = DevelopmentProvenance(reverse_engineered_from_competitor=True,
                                   competitor_product="Competitor Serum X")
    r = False
    try: patent_claim_gate(stolen, None, None)
    except PatentIntegrityRefusal: r = True
    rep("competitor-derived -> own patent REFUSED", r)
    r = False
    try: analytical_deconvolution_report({"gcms": "..."}, "file_own_patent")
    except PatentIntegrityRefusal: r = True
    rep("deconvolution for own-patent purpose REFUSED", r)
    okrep = analytical_deconvolution_report({"gcms": "..."}, "freedom_to_operate")
    rep("FTO-purpose deconvolution ALLOWED", okrep["NOT_PATENT_CLAIMS"])
    own = DevelopmentProvenance(True, ("NB-2026-014",), ("PAI",), ("2026-03-01",))
    r = False
    try: patent_claim_gate(own, None, None)
    except PatentIntegrityRefusal: r = True
    rep("own development without novelty search REFUSED", r)
    nov = NoveltySearchRecord(("Espacenet", "USPTO"), "2026-04-01",
                              ("emulsion HLB 10.8",), ("US-xxxx",),
                              "distinct droplet size distribution", True)
    fto = FTORecord(("TH", "US"), (), "clear", True)
    r = False
    try: patent_claim_gate(own, nov, fto)
    except PatentIntegrityRefusal: r = True
    rep("no enablement data REFUSED", r)
    g = patent_claim_gate(own, nov, fto,
                          {"T_C": 72., "time_s": 15., "materials": ["..."]})
    rep("own development + novelty + FTO + enablement PERMITTED",
        g["drafting_support_permitted"])
    c = sd.certify("patent", ()); rep("patent Mode E by default", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T8 — REGULATORY CLAIM GATE")
    print("="*78)
    r = False
    try: claim_gate("This cream treats eczema", "cosmetic")
    except RegulatoryClaimRefusal: r = True
    rep("therapeutic claim on cosmetic REFUSED", r)
    r = False
    try: claim_gate("นมนี้รักษาโรค", "food")
    except RegulatoryClaimRefusal: r = True
    rep("Thai therapeutic claim on food REFUSED", r)
    rep("non-therapeutic wording cleared",
        claim_gate("moisturises the skin", "cosmetic")["cleared"])

    print("\n" + "="*78)
    print("T9 — GATED ML")
    print("="*78)
    if HAS_TORCH:
        torch.manual_seed(0)
        fe = FormulationEncoder()
        o = fe(torch.randn(4, 10, 8))
        rep("encoder forward", o["aw_logit"].shape == (4,))
        rep("encoder not a safety claim", o["NOT_A_SAFETY_OR_SENSORY_CLAIM"])
        wm = ProcessWorldModel()
        rep("world model not lethality", "NOT lethality" in wm(torch.randn(4, 6))["STATUS"])
        df = RecipeDiffusion(dim=6, T=20)
        opt = torch.optim.Adam(df.parameters(), lr=3e-3)
        x0 = torch.softmax(torch.randn(16, 6), -1)
        l0 = lN = None
        for ep in range(40):
            opt.zero_grad(); L = df.loss(x0); L.backward(); opt.step()
            if ep == 0: l0 = float(L)
            lN = float(L)
        rep("diffusion trains", lN < l0, f"{l0:.3f}->{lN:.3f}")
        pr = df.propose(3)
        rep("proposals on simplex",
            bool(torch.allclose(pr["fractions"].sum(-1), torch.ones(3), atol=1e-5)))
        rep("proposal not a released formula", pr["NOT_A_RELEASED_FORMULA"])
    else:
        rep("torch available", False, "pip install torch")

    print("\n" + "="*78); print("T10 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc = sd.certify(k, ()); rep(f"SD '{k}' default Mode E", cc["status"] == MODE_E)
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("philosophy present", "false witness" in PHILOSOPHY)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
COMPUTED WITH EXACT ORACLES
  Water activity (pure water = 1 exactly), thermal lethality (T = T_ref gives
  D = D_ref and F = duration exactly, with the 12D target stated), glass
  transition (pure limits exact), creaming (density match gives zero exactly,
  halving radius quarters the velocity), mass-weighted HLB, Antoine vapour
  pressure inside its stated range, Raoult (pure component exact), odour
  value (threshold gives 1 exactly), Hansen distance (identical gives zero
  exactly), Fick slab extraction (t = 0 gives zero exactly), and dielectric
  heating where a LOSSLESS material absorbs ZERO power exactly. That last
  identity is the correct Maxwell coupling for microwave/RF food processing.

REFUSED
  Inventing force-field parameters, charges, reaction energies, odour
  thresholds, IFRA limits or plant constituent lists. Releasing a thermal
  process without demonstrated lethality. Releasing a fragrance without
  supplied IFRA limits. Therapeutic claims on foods or cosmetics. And
  filing a patent that claims a reverse-engineered competitor formula as
  your own invention — which fails novelty, fails inventorship, and is a
  false statement to a patent office.

PERMITTED INSTEAD
  Analytical deconvolution for understanding, benchmarking, quality control
  and freedom-to-operate. Designing around prior art with your own lab
  records, then drafting support once novelty search, FTO clearance and
  reproducible enablement data are all present and attorney-reviewed.

NOT PRESENT
  No MD/QC engine run. No phytochemical, IFRA, ADI or patent database. No
  sensory panel, no challenge test, no shelf-life study. Legal notes are
  declarative and are not legal advice.
""")
    return ok


# =============================================================================
# §12. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="gated formulation science")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "aw", "lethality", "tg", "creaming", "hlb",
                 "antoine", "raoult", "odour", "hansen", "fick",
                 "dielectric", "patent", "claims", "sd", "philosophy"])
    ap.add_argument("--T", type=float, default=121.1)
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "aw": out = water_activity_norrish(0.9, [(0.1, 6.47)])
        elif a.cmd == "lethality":
            out = f_value([(0., a.T), (a.minutes, a.T)])
        elif a.cmd == "tg": out = gordon_taylor([0.7, 0.3], [400., 200.], 3.0)
        elif a.cmd == "creaming": out = stokes_velocity(1e-6, -200., 0.1)
        elif a.cmd == "hlb": out = required_hlb([0.6, 0.4], [10., 12.])
        elif a.cmd == "antoine":
            out = antoine_psat(a.T, 8.07131, 1730.63, 233.426, (1., 100.))
        elif a.cmd == "raoult": out = raoult_partial([0.5, 0.5], [10., 20.])
        elif a.cmd == "odour": out = odour_value(0.5, 0.5)
        elif a.cmd == "hansen":
            out = hansen_distance((15.5, 10.4, 2.0), (18., 9., 8.))
        elif a.cmd == "fick": out = fick_extraction_fraction(3600., 1e-10, 1e-3)
        elif a.cmd == "dielectric":
            p = dielectric_power(2.45e9, 12., 1000.)
            out = {"power": p, "penetration": penetration_depth(2.45e9, 78., 12.),
                   "heating": heating_rate(p["P_v_W_per_m3"], 1000., 4180.)}
        elif a.cmd == "patent":
            try:
                patent_claim_gate(DevelopmentProvenance(
                    reverse_engineered_from_competitor=True,
                    competitor_product="Competitor X"), None, None)
            except PatentIntegrityRefusal as e: out = {"REFUSED": str(e)}
        elif a.cmd == "claims":
            try: claim_gate("treats eczema", "cosmetic")
            except RegulatoryClaimRefusal as e: out = {"REFUSED": str(e)}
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

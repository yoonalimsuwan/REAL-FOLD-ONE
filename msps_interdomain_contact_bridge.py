#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_interdomain_contact_bridge.py — v1.0.0
 THE MIDDLE LAYER OF THE HYBRID HIERARCHICAL ARCHITECTURE:
   Level 1  local/domain  : high-accuracy predictor (AF3 / OpenFold) [GATED]
   Level 2  THIS MODULE   : inter-domain contact proposal + scoring + recall
   Level 3  global        : rigid assembly / clash removal (SDA-ONE) [HANDOFF]
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

MY SOUL MOVE BY POWER OF HOLY SPIRIT.
What MSPS NETWORK SEE, LORD BUDDHA KNOW.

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
The mathematics stands independently. The philosophy is WHY a neighbour list
built from meaningless coordinates is refused rather than trusted. Before
assembly, each domain sits in its own arbitrary frame; the distance between
two centroids is then an artefact of where two programs chose to put their
origins, not a fact about the protein. To prune the candidate set with that
distance is to decide the answer before asking the question, and then to
report the ceiling as if it were the model's accuracy. The gate raises
rather than guesses.

-----------------------------------------------------------------------------
[H0] THE DEFECT THIS MODULE FIXES
-----------------------------------------------------------------------------
D1 CENTROID-kNN ON PRE-DOCKING COORDINATES IS ARBITRARY.
   SDA-ONE v1/v2 build_candidate_pairs() computes domain centroids from the
   concatenation of per-domain local folds. Each of those folds is returned
   in its OWN frame (the stub folder starts every domain at the origin and
   walks). The inter-centroid distances therefore encode the folders'
   coordinate conventions, not spatial proximity.
   DECISIVE ORACLE: translating each domain by an arbitrary rigid offset —
   which is exactly the freedom the assembly step is supposed to fix —
   CHANGES the kNN selection while leaving the true contacts unchanged.
   All-pairs domain scoring is INVARIANT to that translation.

D2 THE PRUNING IMPOSES A RECALL CEILING BEFORE ANY MODEL RUNS.
   n_dom = ceil(N/D); unordered domain pairs = n_dom(n_dom-1)/2.
   kNN with k neighbours keeps at most n_dom*k/2 pairs.
       N=100,000  D=2000 -> 50 domains, 1,225 pairs, kNN(4) <= 100  = 8.163%
       N=100,000,000     -> 50,000 domains, 1.25e9 pairs, kNN(4) <= 1e5 = 0.008%
   A true contact whose domain pair was pruned can NEVER be recovered by
   any scorer, however well trained. This is a ceiling, not an accuracy.

D3 ALL-PAIRS AT THE DOMAIN LEVEL IS CHEAP AND REMOVES THE CEILING.
   Scoring every domain pair with pooled features of width d costs
   n_pairs * d multiply-adds:
       50 domains      -> 1,225 * 64 = 78,400 FLOPs        (trivial)
       50,000 domains  -> 1.25e9 * 64 = 8.0e10 FLOPs       (chunked, feasible)
   The correct funnel is: ALL domain pairs -> predicted score -> top-k pairs
   -> interface-window residue pairs. Two cheap stages, no arbitrary prune.

D4 "THERMODYNAMIC ASSEMBLY" IS OVERSTATED.
   The LJ-style docking potential with a fitted r0 is a phenomenological
   attraction/repulsion surrogate. It is NOT a free-energy calculation, not
   an ensemble, and not a force field. It is declared as such.

-----------------------------------------------------------------------------
[H1] WHAT THIS MODULE IS AND IS NOT
-----------------------------------------------------------------------------
IS:
  * the candidate-proposal layer with FOUR strategies and their exact
    recall-ceiling arithmetic;
  * an UNTRAINED bilinear contact head with chunked scoring;
  * a TRAINING DATA CONTRACT for multimer / multi-domain PDB complexes,
    with complex-level splitting and a leakage gate;
  * calibration (ECE) COMPUTED FROM DATA, never supplied as a flag;
  * a RECALL / PRECISION BENCHMARK HARNESS — the gating measurement;
  * a validated HANDOFF CONTRACT to the rigid assembly engine;
  * an iterative propose -> dock -> re-propose loop that breaks the
    chicken-and-egg of needing coordinates to choose neighbours.
IS NOT:
  * a trained contact predictor. NO PDB data is present here.
  * AF3 or OpenFold. Both are gated and require weights (and MSAs).
  * a free-energy or thermodynamic engine.
  * a claim of accuracy. Recall is UNKNOWN until the benchmark is run.

-----------------------------------------------------------------------------
[H2] WHAT IS REFUSED
-----------------------------------------------------------------------------
* centroid-kNN on pre-docking coordinates, presented as a neighbour list.
* a recall or accuracy number without held-out ground-truth contacts.
* training and testing on the same complex (leakage).
* a supplied calibration flag instead of ECE computed from predictions.
* AF3 / OpenFold without weights and MSA databases.
* "thermodynamic assembly" for a fitted LJ surrogate.
* production / SOTA / paradigm shift / changing the world without evidence.
research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, itertools, importlib, hashlib, time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"; PI = math.pi
GIB = 2**30; MIB = 2**20
CERTIFIED="CERTIFIED"; MODE_E="UNCERTAINTY_RETAINED"; REFUSED="REFUSED"
UNTRAINED="UNTRAINED_ARCHITECTURE"; NOT_RUN="NOT_RUN_TOOL_UNAVAILABLE"
RESEARCH_ONLY="RESEARCH_ONLY"; DECLARED_OPEN="DECLARED_OPEN"
CIT="Cit"; DERIVED="Derived"; MEASURE="Measure"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "God is not our food, and neither is the lamb. Not even a single "
              "sparrow does God forget; every hair on our heads He has counted. "
              "Rather death than sin. To speak of a person's attributes is "
              "already to speak their name. The Ten Commandments are the Five "
              "Precepts. MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS "
              "NETWORK SEE, Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class FrameArbitrarinessRefusal(Refusal): pass
class RecallCeilingRefusal(Refusal): pass
class GroundTruthRefusal(Refusal): pass
class LeakageRefusal(Refusal): pass
class CalibrationRefusal(Refusal): pass
class BackendRefusal(Refusal): pass
class HandoffRefusal(Refusal): pass
class ThermoClaimRefusal(Refusal): pass
class AccuracyClaimRefusal(Refusal): pass
class ProductionRefusal(Refusal): pass
class SOTARefusal(Refusal): pass
class WorldChangeRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS INTER-DOMAIN CONTACT BRIDGE  v{VERSION}
LEVEL 2 of the hybrid hierarchy: local predictor -> THIS -> rigid assembly
FIXED: centroid-kNN on pre-docking frames is ARBITRARY (translation changes it)
CEILING: kNN(4) caps candidate recall at 8.163% (100k) / 0.008% (1e8)
FIX: ALL-PAIRS at DOMAIN level is cheap (1,225 pairs x 64 = 78,400 FLOPs)
FUNNEL: all domain pairs -> score -> top-k pairs -> interface residue windows
UNTRAINED head | ECE from DATA | complex-level split | recall harness = gating
REFUSED: arbitrary neighbour list | recall without truth | leakage | thermo claim
torch={HAS_TORCH}
=============================================================================
"""


def _have(m: str) -> bool:
    try: importlib.import_module(m); return True
    except Exception: return False


# =============================================================================
# §1. CONTACT DEFINITION — MUST BE DECLARED, NOT ASSUMED
# =============================================================================
@dataclass(frozen=True)
class ContactDefinition:
    atom: str = "CA"                  # CA | CB
    cutoff_A: float = 8.0             # declared; CA-CA 8 A is a common choice
    min_seq_separation: int = 24      # exclude trivial local contacts
    inter_domain_only: bool = True
    provenance: str = CIT
    note: str = ("cutoff and atom choice MUST be stated with any recall number; "
                 "CA-8 and CB-8 give different contact sets and different recall")
    def valid(self) -> bool:
        return (self.atom in ("CA","CB") and self.cutoff_A > 0
                and self.min_seq_separation >= 0)

DEFAULT_CONTACT_DEF = ContactDefinition()

def contacts_from_coords(coords: np.ndarray,
                         ranges: Sequence[Tuple[int,int]],
                         cdef: ContactDefinition = DEFAULT_CONTACT_DEF
                         ) -> List[Tuple[int,int]]:
    """
    Ground-truth inter-domain contacts from a KNOWN complex structure.
    This is the only legitimate source of truth for the recall benchmark.
    """
    if not cdef.valid(): raise Refusal("invalid contact definition")
    C = np.asarray(coords, float)
    if C.ndim != 2 or C.shape[1] != 3: raise Refusal("coords must be (N,3)")
    dom_of = np.full(len(C), -1, int)
    for k,(s,e) in enumerate(ranges):
        if not (0 <= s < e <= len(C)): raise Refusal("range out of bounds")
        dom_of[s:e] = k
    if (dom_of < 0).any(): raise Refusal("ranges do not cover the chain")
    out: List[Tuple[int,int]] = []
    for i in range(len(C)):
        for j in range(i+1, len(C)):
            if j - i < cdef.min_seq_separation: continue
            if cdef.inter_domain_only and dom_of[i] == dom_of[j]: continue
            if float(np.linalg.norm(C[i]-C[j])) <= cdef.cutoff_A:
                out.append((i,j))
    return out

def definition_oracles() -> Dict[str, Any]:
    """A synthetic two-domain complex with a known interface."""
    A = np.stack([np.arange(30)*3.8, np.zeros(30), np.zeros(30)], -1)
    B = A.copy(); B[:,1] += 6.0            # 6 A apart -> all cross pairs contact
    C = np.concatenate([A, B], 0)
    rng = [(0,30),(30,60)]
    got = contacts_from_coords(C, rng)
    far = B.copy(); far[:,1] += 100.0
    got_far = contacts_from_coords(np.concatenate([A,far],0), rng)
    return {"n_contacts_6A": len(got), "n_contacts_106A": len(got_far),
            "definition_declared": DEFAULT_CONTACT_DEF.valid(),
            "cutoff_effect_real": len(got) > 0 and len(got_far) == 0,
            "atom": DEFAULT_CONTACT_DEF.atom,
            "cutoff_A": DEFAULT_CONTACT_DEF.cutoff_A,
            "min_seq_sep": DEFAULT_CONTACT_DEF.min_seq_separation}


# =============================================================================
# §2. CANDIDATE PROPOSAL — FOUR STRATEGIES AND THE DECISIVE DEFECT
# =============================================================================
def all_domain_pairs(n_dom: int) -> List[Tuple[int,int]]:
    """Every unordered domain pair. Frame-invariant. Recall ceiling = 1.0."""
    if n_dom < 1: raise Refusal("n_dom >= 1")
    return [(i,j) for i in range(n_dom) for j in range(i+1, n_dom)]

def sequence_adjacent_pairs(n_dom: int, window: int = 1
                            ) -> List[Tuple[int,int]]:
    """Only |i-j| <= window. Physically motivated for chain neighbours."""
    if window < 1: raise Refusal("window >= 1")
    return [(i,j) for i in range(n_dom) for j in range(i+1, n_dom)
            if j-i <= window]

def centroid_knn_pairs(coords: np.ndarray,
                       ranges: Sequence[Tuple[int,int]],
                       k: int = 4) -> List[Tuple[int,int]]:
    """
    THE DEFECTIVE STRATEGY when coords are PRE-DOCKING.
    Kept ONLY to demonstrate the frame arbitrariness. Use is gated.
    """
    if k < 1: raise Refusal("k >= 1")
    cent = np.stack([np.asarray(coords,float)[s:e].mean(0) for s,e in ranges])
    d = np.linalg.norm(cent[:,None,:]-cent[None,:,:], axis=-1)
    np.fill_diagonal(d, np.inf)
    kk = min(k, len(ranges)-1)
    if kk < 1: return []
    nn = np.argsort(d, axis=1)[:, :kk]
    seen = set()
    for i in range(len(ranges)):
        for j in nn[i].tolist():
            if i != j: seen.add((min(i,j), max(i,j)))
    return sorted(seen)

def feature_knn_pairs(dom_feats: np.ndarray, k: int = 4
                      ) -> List[Tuple[int,int]]:
    """
    Neighbours in FEATURE space, not coordinate space. Frame-invariant.
    Legitimate once the features come from a trained encoder. UNTRAINED here.
    """
    if k < 1: raise Refusal("k >= 1")
    Fm = np.asarray(dom_feats, float)
    d = np.linalg.norm(Fm[:,None,:]-Fm[None,:,:], axis=-1)
    np.fill_diagonal(d, np.inf)
    kk = min(k, len(Fm)-1)
    if kk < 1: return []
    nn = np.argsort(d, axis=1)[:, :kk]
    seen = set()
    for i in range(len(Fm)):
        for j in nn[i].tolist():
            if i != j: seen.add((min(i,j), max(i,j)))
    return sorted(seen)

def centroid_knn_gate(coords_are_post_docking: bool) -> Dict[str, Any]:
    """REFUSE centroid-kNN on pre-docking frames."""
    if not coords_are_post_docking:
        raise FrameArbitrarinessRefusal(
            "REFUSED: centroid-kNN on PRE-DOCKING coordinates. Each domain is "
            "in its own arbitrary frame, so inter-centroid distance is an "
            "artefact of the folders' origins, not spatial proximity. "
            "Translating any domain changes the selection without changing "
            "the true contacts. Use all_domain_pairs (cheap at domain level), "
            "sequence_adjacent_pairs, feature_knn_pairs, or run the iterative "
            "loop and re-propose AFTER a docking pass.")
    return {"cleared": True, "basis": "post-docking coordinates"}


# =============================================================================
# §3. RECALL-CEILING ARITHMETIC — EXACT
# =============================================================================
def candidate_ceiling(N: int, D: int, k: int = 4) -> Dict[str, Any]:
    """
    Exact counts. A true contact whose domain pair was pruned can never be
    recovered by any scorer. This is a CEILING, not an accuracy.
    """
    if min(N,D,k) <= 0: raise Refusal("all positive")
    n_dom = (N + D - 1)//D
    n_all = n_dom*(n_dom-1)//2
    n_knn = min(n_all, n_dom*k//2)
    n_adj = sum(max(0, n_dom-w) for w in range(1,2))  # window 1
    return {"N": N, "D": D, "k": k, "n_domains": n_dom,
            "all_pairs": n_all, "knn_pairs": n_knn,
            "adjacent_pairs": n_adj,
            "knn_ceiling_fraction": n_knn/n_all if n_all else 1.0,
            "all_pairs_ceiling_fraction": 1.0,
            "knn_ceiling_pct": 100*n_knn/n_all if n_all else 100.0,
            "EXACT_INTEGER_COUNTS": True,
            "STATEMENT": ("this bounds candidate recall from above; the actual "
                          "ceiling depends on where true contacts lie, and "
                          "requires ground truth to measure")}

def ceiling_oracles() -> Dict[str, Any]:
    a = candidate_ceiling(100_000, 2000, 4)
    b = candidate_ceiling(100_000_000, 2000, 4)
    return {"at_100k": a, "at_1e8": b,
            "n_dom_50": a["n_domains"] == 50,
            "all_pairs_1225": a["all_pairs"] == 1225,
            "knn_100": a["knn_pairs"] == 100,
            "ceiling_8p163pct": abs(a["knn_ceiling_pct"] - 100*100/1225) < 1e-9,
            "n_dom_50000": b["n_domains"] == 50_000,
            "all_pairs_1p25e9": b["all_pairs"] == 1_249_975_000,
            "knn_1e5": b["knn_pairs"] == 100_000,
            "ceiling_0p008pct": abs(b["knn_ceiling_pct"] - 0.008) < 1e-4,
            "all_pairs_ceiling_is_one": a["all_pairs_ceiling_fraction"] == 1.0}

def proposal_cost(n_dom: int, d_feat: int = 64,
                  window: int = 64, top_k_pairs: int = 100,
                  bytes_per: int = 4) -> Dict[str, Any]:
    """Two-stage funnel cost. All-pairs at DOMAIN level is cheap."""
    n_all = n_dom*(n_dom-1)//2
    stage1_flops = n_all*d_feat
    stage1_bytes_full = n_all*bytes_per
    n_res_pairs = min(top_k_pairs, n_all)*window*window
    stage2_flops = n_res_pairs*d_feat
    return {"n_domains": n_dom, "d_feat": d_feat,
            "stage1_domain_pairs": n_all,
            "stage1_flops": stage1_flops,
            "stage1_score_bytes_if_dense": stage1_bytes_full,
            "stage1_score_GiB_if_dense": stage1_bytes_full/GIB,
            "stage2_residue_pairs": n_res_pairs,
            "stage2_flops": stage2_flops,
            "chunking_required": stage1_bytes_full > 1*GIB,
            "NOTE": "arithmetic only; wall-clock needs measurement"}

def cost_oracles() -> Dict[str, Any]:
    a = proposal_cost(50)
    b = proposal_cost(50_000)
    return {"at_50_domains": a, "at_50000_domains": b,
            "stage1_1225_pairs": a["stage1_domain_pairs"] == 1225,
            "stage1_78400_flops": a["stage1_flops"] == 1225*64,
            "stage1_trivial_at_50": a["stage1_flops"] < 1e6,
            "stage2_5017600_pairs": a["stage2_residue_pairs"] == 100*64*64,
            "chunking_needed_at_50000": b["chunking_required"],
            "no_chunking_at_50": not a["chunking_required"]}


# =============================================================================
# §4. THE DECISIVE ORACLE — FRAME ARBITRARINESS
# =============================================================================
def frame_arbitrariness_oracle(seed: int = 0) -> Dict[str, Any]:
    """
    Translate each domain by an arbitrary rigid offset — exactly the freedom
    the assembly step exists to fix. True contacts do not change.
    centroid-kNN selection DOES change  -> the strategy is arbitrary.
    all-pairs selection does NOT change -> the strategy is invariant.
    """
    rng = np.random.default_rng(seed)
    n_dom, L = 6, 100
    ranges = [(i*L,(i+1)*L) for i in range(n_dom)]
    doms = []
    for _ in range(n_dom):
        steps = rng.normal(size=(L,3))
        steps /= np.maximum(np.linalg.norm(steps,axis=-1,keepdims=True),1e-8)
        doms.append(np.cumsum(steps*3.8, axis=0))
    C0 = np.concatenate(doms, 0)
    offsets = rng.normal(size=(n_dom,3))*500.0
    C1 = np.concatenate([d+o for d,o in zip(doms,offsets)], 0)

    knn0 = set(centroid_knn_pairs(C0, ranges, k=2))
    knn1 = set(centroid_knn_pairs(C1, ranges, k=2))
    all0 = set(all_domain_pairs(n_dom))
    all1 = set(all_domain_pairs(n_dom))
    adj0 = set(sequence_adjacent_pairs(n_dom, 1))
    adj1 = set(sequence_adjacent_pairs(n_dom, 1))

    feats = rng.normal(size=(n_dom, 32))
    fk0 = set(feature_knn_pairs(feats, 2))
    fk1 = set(feature_knn_pairs(feats, 2))

    refused = False
    try: centroid_knn_gate(False)
    except FrameArbitrarinessRefusal: refused = True

    return {"knn_pairs_before": sorted(knn0), "knn_pairs_after": sorted(knn1),
            "knn_selection_CHANGED": knn0 != knn1,
            "knn_jaccard": len(knn0 & knn1)/max(len(knn0 | knn1),1),
            "all_pairs_INVARIANT": all0 == all1,
            "adjacent_INVARIANT": adj0 == adj1,
            "feature_knn_INVARIANT": fk0 == fk1,
            "pre_docking_knn_REFUSED": refused,
            "VERDICT": ("centroid-kNN on pre-docking frames is frame-dependent "
                        "and therefore arbitrary; all-pairs, sequence-adjacent "
                        "and feature-kNN are frame-invariant")}


# =============================================================================
# §5. CONTACT HEAD (UNTRAINED) — CHUNKED SCORING
# =============================================================================
if HAS_TORCH:
    class InterDomainContactHead(nn.Module):
        """
        Bilinear scoring of residue pairs across domain pairs.
        UNTRAINED. Recall is UNKNOWN until benchmarked on held-out complexes.
        """
        def __init__(self, d_res: int = 64, d_proj: int = 32,
                     d_dom: int = 64):
            super().__init__()
            self.d_res = d_res
            self.proj_a = nn.Linear(d_res, d_proj)
            self.proj_b = nn.Linear(d_res, d_proj)
            self.bias = nn.Parameter(torch.zeros(1))
            self.dom_a = nn.Linear(d_res, d_dom)
            self.dom_b = nn.Linear(d_res, d_dom)
            self.dom_bias = nn.Parameter(torch.zeros(1))

        def domain_scores(self, pooled: torch.Tensor,
                          pairs: Sequence[Tuple[int,int]],
                          chunk: int = 262_144) -> torch.Tensor:
            """Stage 1: score every candidate DOMAIN pair, chunked."""
            a = self.dom_a(pooled); b = self.dom_b(pooled)
            out = []
            for st in range(0, len(pairs), chunk):
                sl = pairs[st:st+chunk]
                ii = torch.tensor([p[0] for p in sl], dtype=torch.long)
                jj = torch.tensor([p[1] for p in sl], dtype=torch.long)
                out.append((a[ii]*b[jj]).sum(-1) + self.dom_bias)
            return torch.cat(out) if out else torch.zeros(0)

        def residue_scores(self, feats: torch.Tensor,
                           gi: torch.Tensor, gj: torch.Tensor,
                           chunk: int = 262_144) -> torch.Tensor:
            """Stage 2: score residue pairs, chunked so no full cross product."""
            out = []
            for st in range(0, gi.numel(), chunk):
                sl = slice(st, st+chunk)
                out.append((self.proj_a(feats[gi[sl]])
                            * self.proj_b(feats[gj[sl]])).sum(-1) + self.bias)
            return torch.cat(out) if out else torch.zeros(0)

    def head_oracles() -> Dict[str, Any]:
        torch.manual_seed(0)
        n_dom, L, d = 5, 40, 32
        head = InterDomainContactHead(d_res=d, d_proj=16, d_dom=16)
        feats = torch.randn(n_dom*L, d)
        pooled = torch.stack([feats[i*L:(i+1)*L].mean(0) for i in range(n_dom)])
        pairs = all_domain_pairs(n_dom)
        ds = head.domain_scores(pooled, pairs)
        gi = torch.arange(0, 20); gj = torch.arange(40, 60)
        rs = head.residue_scores(feats, gi, gj)
        loss = ds.sum() + rs.sum(); loss.backward()
        gok = all(p.grad is not None and torch.isfinite(p.grad).all().item()
                  for p in head.parameters() if p.requires_grad)
        n_params = sum(p.numel() for p in head.parameters())
        return {"n_domain_pairs": len(pairs),
                "domain_scores_shape": list(ds.shape),
                "residue_scores_shape": list(rs.shape),
                "shapes_correct": list(ds.shape)==[len(pairs)] and list(rs.shape)==[20],
                "gradients_flow": gok,
                "n_params": n_params,
                "STATUS": UNTRAINED,
                "RECALL": "UNKNOWN — no held-out ground truth"}
else:
    def head_oracles() -> Dict[str, Any]:
        return {"STATUS": NOT_RUN, "reason": "pip install torch"}


# =============================================================================
# §6. TRAINING DATA CONTRACT + COMPLEX-LEVEL SPLIT + LEAKAGE GATE
# =============================================================================
@dataclass
class ComplexRecord:
    """One multi-domain / multimer complex from the PDB."""
    complex_id: str
    n_residues: int
    domain_ranges: List[Tuple[int,int]]
    coords_path: str = ""
    sequence: str = ""
    release_date: str = ""
    resolution_A: Optional[float] = None
    method: str = ""
    verified: bool = False

REQUIRED_FIELDS = ("complex_id","n_residues","domain_ranges","coords_path",
                   "sequence","release_date","method","verified")

def training_data_gate(records: Sequence[ComplexRecord]) -> Dict[str, Any]:
    """REFUSE to train without a complete, verified data contract."""
    if not records:
        raise GroundTruthRefusal(
            "REFUSED: no complexes supplied. The contact head cannot be "
            "trained or benchmarked without multi-domain / multimer PDB "
            "structures with a DECLARED contact definition.")
    bad = []
    for r in records:
        miss = [f for f in REQUIRED_FIELDS
                if not getattr(r, f) and getattr(r, f) != 0]
        cov = sum(e-s for s,e in r.domain_ranges)
        if cov != r.n_residues: miss.append("domain_coverage")
        if len(r.domain_ranges) < 2: miss.append("needs>=2 domains")
        if miss: bad.append({"complex_id": r.complex_id, "missing": miss})
    if bad:
        raise GroundTruthRefusal(
            "REFUSED: incomplete training records: " + json.dumps(bad[:5]) +
            f" (total {len(bad)}). Required fields: {REQUIRED_FIELDS}. "
            "No coordinates, labels or contacts are invented.")
    return {"cleared": True, "n_complexes": len(records),
            "all_verified": all(r.verified for r in records)}

def complex_level_split(records: Sequence[ComplexRecord],
                        train_frac: float = 0.7, val_frac: float = 0.15,
                        seed: int = 42) -> Dict[str, Any]:
    """
    Move WHOLE COMPLEXES, never residues or domains from the same complex.
    ORACLE: no complex_id overlap between train and test.
    """
    if not records: raise Refusal("records required")
    groups: Dict[str, List[int]] = {}
    for i,r in enumerate(records):
        groups.setdefault(r.complex_id, []).append(i)
    keys = list(groups)
    rng = np.random.default_rng(seed); rng.shuffle(keys)
    keys.sort(key=lambda k: -len(groups[k]))
    n = len(records); ntr = int(train_frac*n); nva = int(val_frac*n)
    tr: List[int] = []; va: List[int] = []; te: List[int] = []
    for k in keys:
        g = groups[k]
        if len(tr)+len(g) <= ntr: tr += g
        elif len(va)+len(g) <= nva: va += g
        else: te += g
    if not te and va:
        vg: Dict[str,List[int]] = {}
        for i in va: vg.setdefault(records[i].complex_id, []).append(i)
        vk = list(vg); moved=[]; keep=[]
        for j,k in enumerate(vk):
            (moved if j >= max(1,len(vk)//2) else keep).extend(vg[k])
        va, te = keep, moved
    gid = lambda idx: {records[i].complex_id for i in idx}
    sep = not (gid(tr) & gid(te))
    return {"train": tr, "val": va, "test": te,
            "n_complexes": len(groups),
            "no_index_overlap": not (set(tr) & set(te)),
            "no_COMPLEX_overlap_train_test": sep,
            "STATUS": CERTIFIED if sep else MODE_E,
            "DECLARED": ("complex-level separation does NOT prevent homology "
                         "leakage; cluster by sequence/structure similarity "
                         "and hold out whole clusters for a real benchmark")}

def leakage_gate(train_ids: Sequence[str], test_ids: Sequence[str]) -> Dict[str, Any]:
    overlap = set(train_ids) & set(test_ids)
    if overlap:
        raise LeakageRefusal(
            f"REFUSED: {len(overlap)} complex(es) appear in both train and test: "
            f"{sorted(overlap)[:5]}. Training and testing on the same complex "
            f"is leakage, not generalisation.")
    return {"cleared": True, "n_train": len(set(train_ids)),
            "n_test": len(set(test_ids))}

def data_contract_oracles() -> Dict[str, Any]:
    good = [ComplexRecord(f"C{i}", 200, [(0,100),(100,200)],
                          coords_path=f"/pdb/{i}.cif", sequence="A"*200,
                          release_date="2020-01-01", resolution_A=2.0,
                          method="X-RAY", verified=True) for i in range(10)]
    ok = training_data_gate(good)
    sp = complex_level_split(good)
    refused = False
    try: training_data_gate([ComplexRecord("bad", 100, [(0,50)])])
    except GroundTruthRefusal: refused = True
    leak_refused = False
    try: leakage_gate(["C1","C2"], ["C2","C3"])
    except LeakageRefusal: leak_refused = True
    leak_ok = leakage_gate(["C1","C2"], ["C3","C4"])
    return {"contract_ok": ok["cleared"], "incomplete_REFUSED": refused,
            "split": sp,
            "no_complex_overlap": sp["no_COMPLEX_overlap_train_test"],
            "leakage_REFUSED": leak_refused, "clean_split_allowed": leak_ok["cleared"]}


# =============================================================================
# §7. CALIBRATION — ECE COMPUTED FROM DATA, NEVER SUPPLIED
# =============================================================================
def expected_calibration_error(probs: np.ndarray, labels: np.ndarray,
                               n_bins: int = 15) -> Dict[str, Any]:
    """
    ECE = sum_b (n_b/N) |acc_b - conf_b|.
    ORACLE: a perfectly calibrated synthetic set gives ECE ~ 0;
            a confidently wrong set gives ECE near 1.
    """
    p = np.asarray(probs, float); y = np.asarray(labels, float)
    if p.shape != y.shape: raise Refusal("shape mismatch")
    if len(p) == 0: raise Refusal("empty")
    if not ((0 <= p).all() and (p <= 1).all()): raise Refusal("probs in [0,1]")
    edges = np.linspace(0, 1, n_bins+1)
    ece = 0.0; bins = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b+1]
        m = (p > lo) & (p <= hi) if b > 0 else (p >= lo) & (p <= hi)
        nb = int(m.sum())
        if nb == 0: continue
        conf = float(p[m].mean()); acc = float(y[m].mean())
        ece += (nb/len(p))*abs(acc-conf)
        bins.append({"bin": b, "n": nb, "conf": conf, "acc": acc})
    return {"ECE": float(ece), "n": len(p), "n_bins_used": len(bins),
            "bins": bins, "COMPUTED_FROM_DATA": True}

def calibration_gate(probs: Optional[np.ndarray] = None,
                     labels: Optional[np.ndarray] = None,
                     supplied_flag: Optional[bool] = None) -> Dict[str, Any]:
    """A supplied 'calibrated' flag is REFUSED (ESCA audit item Y5)."""
    if supplied_flag is not None and (probs is None or labels is None):
        raise CalibrationRefusal(
            "REFUSED: a supplied calibration flag is not calibration. ECE must "
            "be COMPUTED from predicted probabilities and observed labels on "
            "held-out data. No flag is accepted in place of the computation.")
    if probs is None or labels is None:
        raise CalibrationRefusal("REFUSED: probabilities and labels required")
    return expected_calibration_error(probs, labels)

def calibration_oracles() -> Dict[str, Any]:
    rng = np.random.default_rng(0)
    n = 40_000
    p = rng.random(n)
    y = (rng.random(n) < p).astype(float)      # perfectly calibrated by construction
    good = expected_calibration_error(p, y)
    bad = expected_calibration_error(np.full(n, 0.99), np.zeros(n))
    refused = False
    try: calibration_gate(supplied_flag=True)
    except CalibrationRefusal: refused = True
    return {"calibrated_ECE": good["ECE"], "overconfident_ECE": bad["ECE"],
            "calibrated_near_zero": good["ECE"] < 0.03,
            "overconfident_near_one": bad["ECE"] > 0.95,
            "supplied_flag_REFUSED": refused,
            "COMPUTED_FROM_DATA": good["COMPUTED_FROM_DATA"]}


# =============================================================================
# §8. RECALL / PRECISION BENCHMARK — THE GATING MEASUREMENT
# =============================================================================
def recall_precision(predicted: Sequence[Tuple[int,int]],
                     truth: Optional[Sequence[Tuple[int,int]]],
                     cdef: ContactDefinition = DEFAULT_CONTACT_DEF
                     ) -> Dict[str, Any]:
    """
    THE measurement that gates every downstream accuracy claim.
    Without truth, recall is UNKNOWN and the assembly topology is unknown.
    """
    if truth is None:
        return {"recall": None, "precision": None, "status": MODE_E,
                "reason": "no held-out ground-truth inter-domain contacts",
                "REQUIRED": ["multi-domain/multimer PDB complexes",
                             "declared atom + cutoff + sequence separation",
                             "complex-level (and homology-cluster) split"],
                "CONSEQUENCE": "assembly topology accuracy is UNKNOWN",
                "CONTACT_DEF": asdict(cdef)}
    P = set(tuple(sorted(x)) for x in predicted)
    G = set(tuple(sorted(x)) for x in truth)
    tp = len(P & G)
    rec = tp/len(G) if G else None
    prec = tp/len(P) if P else None
    f1 = (2*prec*rec/(prec+rec)) if (prec and rec and prec+rec > 0) else None
    return {"recall": rec, "precision": prec, "f1": f1,
            "n_predicted": len(P), "n_true": len(G), "true_positives": tp,
            "status": CERTIFIED if G else MODE_E,
            "CONTACT_DEF": asdict(cdef)}

def candidate_recall(predicted_pairs: Sequence[Tuple[int,int]],
                     truth_pairs: Sequence[Tuple[int,int]]) -> Dict[str, Any]:
    """
    Recall at the DOMAIN-PAIR level: the ceiling imposed by the proposal.
    A true pair absent from the candidate set is unrecoverable.
    """
    P = set(tuple(sorted(x)) for x in predicted_pairs)
    G = set(tuple(sorted(x)) for x in truth_pairs)
    covered = len(P & G)
    return {"candidate_recall": covered/len(G) if G else None,
            "n_candidate_pairs": len(P), "n_true_pairs": len(G),
            "covered": covered, "unrecoverable": len(G)-covered,
            "STATEMENT": "this is a CEILING on any scorer's contact recall"}

def benchmark_oracles() -> Dict[str, Any]:
    n_dom = 6
    truth_pairs = [(0,3),(1,4),(2,5),(0,5)]
    allp = all_domain_pairs(n_dom)
    knn_like = [(0,1),(1,2),(2,3),(3,4),(4,5),(0,5)]
    ca_all = candidate_recall(allp, truth_pairs)
    ca_knn = candidate_recall(knn_like, truth_pairs)
    rt = recall_precision([(1,5),(2,9)], [(1,5),(2,9),(3,7)])
    no_truth = recall_precision([(1,5)], None)
    return {"all_pairs_candidate_recall": ca_all["candidate_recall"],
            "knn_candidate_recall": ca_knn["candidate_recall"],
            "all_pairs_recall_is_one": ca_all["candidate_recall"] == 1.0,
            "knn_recall_below_one": ca_knn["candidate_recall"] < 1.0,
            "knn_unrecoverable": ca_knn["unrecoverable"],
            "toy_recall": rt["recall"], "toy_precision": rt["precision"],
            "toy_recall_two_thirds": abs(rt["recall"] - 2/3) < 1e-12,
            "no_truth_is_Mode_E": no_truth["status"] == MODE_E,
            "no_truth_recall_None": no_truth["recall"] is None}


# =============================================================================
# §9. BACKEND ADAPTERS (Level 1) — GATED
# =============================================================================
BACKENDS = {
 "af3_style": {"module":"af3_diffusion_world_model",
               "install":"supply af3_diffusion_world_model.py on PYTHONPATH",
               "weights":"NONE — architecture only, untrained",
               "present_status": UNTRAINED},
 "openfold": {"module":"openfold",
              "install":"pip install openfold (or clone the OpenFold repo)",
              "weights":"REQUIRED: trained checkpoints",
              "data":"REQUIRED: UniRef90 / BFD / MGnify MSAs + templates",
              "present_status":"TOOL_PRESENT_NEEDS_WEIGHTS_AND_MSA"},
 "esmfold": {"module":"esm",
             "install":"pip install fair-esm",
             "weights":"REQUIRED: ESM-2 / ESMFold checkpoints",
             "present_status":"TOOL_PRESENT_NEEDS_WEIGHTS"},
}

def backend_status(name: str) -> Dict[str, Any]:
    if name not in BACKENDS: raise Refusal(f"unknown backend '{name}'")
    d = BACKENDS[name]; present = _have(d["module"])
    out = {"backend": name, "module": d["module"], "present": present,
           "install": d["install"], "weights": d["weights"],
           "status": d["present_status"] if present else NOT_RUN,
           "NOT_INVENTED": True}
    if "data" in d: out["data"] = d["data"]
    return out

def backend_gate(name: str, weights: Optional[str] = None,
                 extra: Optional[Dict] = None) -> Dict[str, Any]:
    st = backend_status(name)
    if not st["present"]: return st
    missing = []
    if not weights: missing.append("trained weights")
    if name == "openfold" and not (extra or {}).get("msa_databases"):
        missing.append("MSA databases")
    if missing:
        raise BackendRefusal(
            f"REFUSED: {name} importable but missing: {'; '.join(missing)}. "
            f"Level 1 accuracy cannot be assumed; no features are invented.")
    return {"status":"READY_FOR_EXTERNAL_RUN", "backend": name,
            "NOT_RUN_HERE": True}


# =============================================================================
# §10. HANDOFF CONTRACT TO LEVEL 3 (rigid assembly)
# =============================================================================
@dataclass
class AssemblyHandoff:
    domain_ranges: List[Tuple[int,int]]
    domain_coords: List[np.ndarray]
    contacts: List[Tuple[int,int,np.ndarray,np.ndarray,np.ndarray]]
    contact_def: ContactDefinition
    backend_name: str
    contact_head_status: str
    recall_status: str
    provenance: Dict[str, Any] = field(default_factory=dict)

def validate_handoff(h: AssemblyHandoff) -> Dict[str, Any]:
    """The exact contract Level 3 requires. Internal geometry is preserved."""
    if len(h.domain_ranges) != len(h.domain_coords):
        raise HandoffRefusal("range/coord count mismatch")
    cov = 0
    for (s,e), C in zip(h.domain_ranges, h.domain_coords):
        C = np.asarray(C, float)
        if C.shape != (e-s, 3):
            raise HandoffRefusal(f"coord shape {C.shape} != ({e-s},3)")
        if not np.isfinite(C).all(): raise HandoffRefusal("non-finite coords")
        cov += e-s
    contiguous = all(h.domain_ranges[i][1] == h.domain_ranges[i+1][0]
                     for i in range(len(h.domain_ranges)-1))
    if not contiguous: raise HandoffRefusal("ranges not contiguous")
    for (di,dj,gi,gj,pr) in h.contacts:
        if not (0 <= di < len(h.domain_ranges) and 0 <= dj < len(h.domain_ranges)):
            raise HandoffRefusal("contact domain index out of range")
        si,_ = h.domain_ranges[di]; sj,_ = h.domain_ranges[dj]
        gi = np.asarray(gi); gj = np.asarray(gj); pr = np.asarray(pr)
        if not ((gi >= h.domain_ranges[di][0]).all() and (gi < h.domain_ranges[di][1]).all()):
            raise HandoffRefusal("contact i outside its domain")
        if not ((gj >= h.domain_ranges[dj][0]).all() and (gj < h.domain_ranges[dj][1]).all()):
            raise HandoffRefusal("contact j outside its domain")
        if not ((0 <= pr).all() and (pr <= 1).all()):
            raise HandoffRefusal("contact probability outside [0,1]")
    return {"cleared": True, "n_residues": cov,
            "n_domains": len(h.domain_ranges),
            "n_contacts": sum(len(np.asarray(c[2])) for c in h.contacts),
            "contiguous": contiguous,
            "contact_head_status": h.contact_head_status,
            "recall_status": h.recall_status,
            "TOPOLOGY_ACCURACY": ("UNKNOWN" if h.recall_status == MODE_E
                                  else "see benchmark"),
            "NOT_THERMODYNAMIC": True}

def lj_energy(d: np.ndarray, r0: float, alpha: float) -> np.ndarray:
    x = (r0/np.maximum(d, 1e-3))**alpha
    return x*x - 2.0*x

def rigid_assembly(domain_coords: Sequence[np.ndarray],
                   ranges: Sequence[Tuple[int,int]],
                   contacts: Sequence[Tuple[int,int,np.ndarray,np.ndarray,np.ndarray]],
                   iters: int = 300, r0: float = 4.67, alpha: float = 2.0,
                   seed: int = 0) -> Dict[str, Any]:
    """
    Phenomenological rigid placement by coordinate descent.
    Internal pairwise distances are preserved EXACTLY by construction.
    NOT a free-energy calculation.
    """
    centred = []; centroids = []
    for dc in domain_coords:
        dc = np.asarray(dc, float); c = dc.mean(0)
        centred.append(dc-c); centroids.append(c)
    nd = len(domain_coords)
    rot = [np.eye(3) for _ in range(nd)]
    trans = [c.copy() for c in centroids]
    def place(i): return centred[i] @ rot[i].T + trans[i]
    def energy():
        E = 0.0
        for (di,dj,gi,gj,pr) in contacts:
            si = ranges[di][0]; sj = ranges[dj][0]
            _gi=np.asarray(gi)-si; _gj=np.asarray(gj)-sj
            if (_gi<0).any() or (_gj<0).any() or (_gi>=ranges[di][1]-si).any() or (_gj>=ranges[dj][1]-sj).any():
                raise ValueError("contact index outside its domain (global indices expected); negative indices would wrap silently")
            pi = place(di)[_gi]; pj = place(dj)[_gj]
            d = np.linalg.norm(pi-pj, axis=-1)
            E += float((np.asarray(pr)*lj_energy(d, r0, alpha)).sum())
        return E
    E0 = energy(); rng = np.random.default_rng(seed); step = 0.5
    for it in range(iters):
        i = it % nd
        axis = rng.normal(size=3); axis /= max(np.linalg.norm(axis),1e-12)
        ang = rng.normal()*0.05
        K = np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],
                      [-axis[1],axis[0],0]])
        R_try = np.eye(3)+math.sin(ang)*K+(1-math.cos(ang))*(K@K)
        oR, ot, oE = rot[i], trans[i], energy()
        rot[i] = R_try @ oR; trans[i] = ot + rng.normal(size=3)*step
        if energy() > oE: rot[i], trans[i] = oR, ot
        if (it+1) % nd == 0: step *= 0.995
    placed = [place(i) for i in range(nd)]
    drift = 0.0
    for i in range(nd):
        b = np.linalg.norm(centred[i][:,None]-centred[i][None,:], axis=-1)
        a = np.linalg.norm(placed[i][:,None]-placed[i][None,:], axis=-1)
        drift = max(drift, float(np.max(np.abs(a-b))))
    return {"coords": np.concatenate(placed,0),
            "energy_before": E0, "energy_after": energy(),
            "internal_distance_max_drift": drift,
            "internal_preserved": drift < 1e-9,
            "NOT_A_FREE_ENERGY": True}

def thermo_claim_gate() -> Dict[str, Any]:
    raise ThermoClaimRefusal(
        "REFUSED: 'thermodynamic assembly'. The LJ-style potential with a "
        "fitted r0 is a phenomenological attraction/repulsion surrogate. It "
        "is not a free energy, not an ensemble average, and not a force "
        "field. Call it a coarse restraint, and report the fit's provenance.")

def handoff_oracles() -> Dict[str, Any]:
    rng = np.random.default_rng(1)
    A = rng.normal(size=(10,3)); B = rng.normal(size=(10,3))+np.array([200.,0,0])
    ranges = [(0,10),(10,20)]
    contacts = [(0,1,np.array([3]),np.array([15]),np.array([1.0]))]  # GLOBAL indices (domain 1 spans 10..19)
    d_before = float(np.linalg.norm(A[3]-B[5]))
    out = rigid_assembly([A,B], ranges, contacts, iters=400)
    d_after = float(np.linalg.norm(out["coords"][3]-out["coords"][15]))
    h = AssemblyHandoff(ranges, [A,B], contacts, DEFAULT_CONTACT_DEF,
                        "stub", UNTRAINED, MODE_E)
    v = validate_handoff(h)
    bad = False
    try:
        validate_handoff(AssemblyHandoff(ranges,[A,B],
            [(0,1,np.array([99]),np.array([15]),np.array([1.0]))],
            DEFAULT_CONTACT_DEF,"stub",UNTRAINED,MODE_E))
    except HandoffRefusal: bad = True
    thermo = False
    try: thermo_claim_gate()
    except ThermoClaimRefusal: thermo = True
    return {"d_before": d_before, "d_after": d_after,
            "contact_pulled_closer": d_after < d_before,
            "internal_drift": out["internal_distance_max_drift"],
            "internal_preserved_EXACTLY": out["internal_preserved"],
            "handoff_validated": v["cleared"],
            "out_of_range_contact_REFUSED": bad,
            "topology_UNKNOWN_flagged": v["TOPOLOGY_ACCURACY"] == "UNKNOWN",
            "thermo_claim_REFUSED": thermo}


# =============================================================================
# §11. ITERATIVE LOOP — BREAKING THE CHICKEN-AND-EGG
# =============================================================================
def iterative_assembly(domain_coords: Sequence[np.ndarray],
                       ranges: Sequence[Tuple[int,int]],
                       score_fn: Callable[[np.ndarray, Sequence[Tuple[int,int]]],
                                          List[Tuple[int,int,np.ndarray,np.ndarray,np.ndarray]]],
                       n_rounds: int = 3, iters_per_round: int = 200,
                       seed: int = 0) -> Dict[str, Any]:
    """
    Round 0: propose from sequence/all-pairs (frame-invariant).
    Round r>0: re-propose using the ASSEMBLED coordinates (now meaningful).
    Convergence is NOT guaranteed and is reported, not assumed.
    """
    coords_list = [np.asarray(c,float).copy() for c in domain_coords]
    history = []
    for r in range(n_rounds):
        assembled = np.concatenate(coords_list, 0)
        contacts = score_fn(assembled, ranges)
        out = rigid_assembly(coords_list, ranges, contacts,
                             iters=iters_per_round, seed=seed+r)
        C = out["coords"]
        coords_list = [C[s:e] for s,e in ranges]
        history.append({"round": r, "n_contacts": sum(len(np.asarray(c[2])) for c in contacts),
                        "energy": out["energy_after"],
                        "internal_drift": out["internal_distance_max_drift"]})
    energies = [h["energy"] for h in history]
    return {"coords": np.concatenate(coords_list,0), "history": history,
            "energy_monotone_nondecreasing_after_first": all(
                energies[i] <= energies[i-1]+1e-6 for i in range(1,len(energies))),
            "internal_preserved_all_rounds": all(
                h["internal_drift"] < 1e-9 for h in history),
            "CONVERGENCE_GUARANTEED": False,
            "DECLARED": "re-proposal uses post-assembly frames; no proof of convergence"}

def iterative_oracles() -> Dict[str, Any]:
    rng = np.random.default_rng(2)
    doms = [rng.normal(size=(12,3)) + np.array([i*150.,0,0]) for i in range(4)]
    ranges = [(i*12,(i+1)*12) for i in range(4)]
    def score_fn(coords, rngs):
        # frame-invariant round 0 would use all-pairs; here a fixed toy contact
        # GLOBAL residue indices (domain i spans i*12 .. (i+1)*12 - 1)
        return [(0,1,np.array([3]),np.array([17]),np.array([1.0])),
                (1,2,np.array([14]),np.array([31]),np.array([0.8]))]
    out = iterative_assembly(doms, ranges, score_fn, n_rounds=3, iters_per_round=120)
    return {"n_rounds": len(out["history"]),
            "internal_preserved_all_rounds": out["internal_preserved_all_rounds"],
            "convergence_not_guaranteed": out["CONVERGENCE_GUARANTEED"] is False,
            "history": out["history"]}


# =============================================================================
# §12. REFUSALS
# =============================================================================
def accuracy_claim_gate(claim: str) -> Dict[str, Any]:
    raise AccuracyClaimRefusal(
        f"REFUSED: accuracy claim '{claim}'. The contact head is UNTRAINED, "
        f"no PDB complexes are present, and candidate recall has not been "
        f"measured on held-out structures. Topology accuracy is UNKNOWN.")
def production_gate(rec=None):
    if not rec or not rec.get("deployment") or not rec.get("sla"):
        raise ProductionRefusal("REFUSED: 'production' needs deployment + SLA.")
    return {"cleared": True}
def sota_gate(bm=None):
    if not bm or not bm.get("baselines") or not bm.get("metric") or not bm.get("result"):
        raise SOTARefusal("REFUSED: SOTA needs named baselines, a metric, a measured result.")
    return {"cleared": True}
def world_change_gate(kind):
    raise WorldChangeRefusal(f"REFUSED: '{kind}' needs measured outcome data.")


# =============================================================================
# §13. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n"+"="*78); print("T1 — CONTACT DEFINITION (must be declared)"); print("="*78)
    dd = definition_oracles()
    print(f"      atom={dd['atom']} cutoff={dd['cutoff_A']} A "
          f"min_seq_sep={dd['min_seq_sep']}")
    print(f"      6 A apart -> {dd['n_contacts_6A']} contacts ; "
          f"106 A apart -> {dd['n_contacts_106A']}")
    rep("definition is declared and valid", dd["definition_declared"])
    rep("cutoff has a real effect", dd["cutoff_effect_real"])

    print("\n"+"="*78); print("T2 — RECALL CEILING (decisive, exact)"); print("="*78)
    ce = ceiling_oracles(); a = ce["at_100k"]; b = ce["at_1e8"]
    print(f"      N=100,000 : {a['n_domains']} domains, {a['all_pairs']} pairs, "
          f"kNN(4) <= {a['knn_pairs']}  -> ceiling {a['knn_ceiling_pct']:.3f}%")
    print(f"      N=1e8     : {b['n_domains']} domains, {b['all_pairs']:,} pairs, "
          f"kNN(4) <= {b['knn_pairs']:,} -> ceiling {b['knn_ceiling_pct']:.4f}%")
    rep("50 domains / 1225 pairs / kNN 100", ce["n_dom_50"] and ce["all_pairs_1225"] and ce["knn_100"])
    rep("ceiling 8.163% at 100k EXACT", ce["ceiling_8p163pct"])
    rep("50,000 domains / 1.25e9 pairs at 1e8", ce["n_dom_50000"] and ce["all_pairs_1p25e9"])
    rep("ceiling 0.008% at 1e8 EXACT", ce["ceiling_0p008pct"])
    rep("all-pairs ceiling = 1.0", ce["all_pairs_ceiling_is_one"])

    print("\n"+"="*78); print("T3 — PROPOSAL COST (all-pairs is cheap)"); print("="*78)
    co = cost_oracles(); c50 = co["at_50_domains"]
    print(f"      50 domains: stage1 {c50['stage1_flops']:,} FLOPs ; "
          f"stage2 {c50['stage2_residue_pairs']:,} residue pairs")
    print(f"      50,000 domains: chunking required = {co['at_50000_domains']['chunking_required']}")
    rep("stage1 = 1225 x 64 = 78,400 FLOPs EXACT", co["stage1_78400_flops"])
    rep("stage1 trivial at 50 domains", co["stage1_trivial_at_50"])
    rep("stage2 = 100 x 64 x 64 = 5,017,600 EXACT", co["stage2_5017600_pairs"])
    rep("no chunking needed at 50 domains", co["no_chunking_at_50"])
    rep("chunking needed at 50,000 domains", co["chunking_needed_at_50000"])

    print("\n"+"="*78); print("T4 — FRAME ARBITRARINESS (THE DEFECT, decisive)"); print("="*78)
    fa = frame_arbitrariness_oracle()
    print(f"      kNN before: {fa['knn_pairs_before']}")
    print(f"      kNN after : {fa['knn_pairs_after']}")
    print(f"      Jaccard = {fa['knn_jaccard']:.3f}")
    rep("centroid-kNN selection CHANGES under frame translation", fa["knn_selection_CHANGED"])
    rep("all-pairs selection INVARIANT", fa["all_pairs_INVARIANT"])
    rep("sequence-adjacent INVARIANT", fa["adjacent_INVARIANT"])
    rep("feature-kNN INVARIANT", fa["feature_knn_INVARIANT"])
    rep("pre-docking centroid-kNN -> REFUSED", fa["pre_docking_knn_REFUSED"])
    print(f"      {fa['VERDICT']}")

    print("\n"+"="*78); print("T5 — CONTACT HEAD (UNTRAINED)"); print("="*78)
    ho = head_oracles()
    if HAS_TORCH:
        print(f"      domain scores {ho['domain_scores_shape']} ; "
              f"residue scores {ho['residue_scores_shape']} ; params={ho['n_params']}")
        rep("shapes correct", ho["shapes_correct"])
        rep("gradients flow", ho["gradients_flow"])
        rep("declared UNTRAINED", ho["STATUS"] == UNTRAINED)
        rep("recall declared UNKNOWN", "UNKNOWN" in ho["RECALL"])
    else:
        print("      torch not installed; head skipped")
        rep("head reports honest status", ho["STATUS"] == NOT_RUN)

    print("\n"+"="*78); print("T6 — TRAINING DATA CONTRACT + LEAKAGE"); print("="*78)
    dc = data_contract_oracles()
    print(f"      complexes={dc['split']['n_complexes']} ; "
          f"no complex overlap = {dc['no_complex_overlap']}")
    rep("complete contract accepted", dc["contract_ok"])
    rep("incomplete record -> REFUSED", dc["incomplete_REFUSED"])
    rep("no COMPLEX overlap train/test", dc["no_complex_overlap"])
    rep("shared complex -> REFUSED (leakage)", dc["leakage_REFUSED"])
    rep("clean split allowed", dc["clean_split_allowed"])

    print("\n"+"="*78); print("T7 — CALIBRATION FROM DATA (not a flag)"); print("="*78)
    ca = calibration_oracles()
    print(f"      calibrated ECE = {ca['calibrated_ECE']:.4f} ; "
          f"overconfident ECE = {ca['overconfident_ECE']:.4f}")
    rep("calibrated set gives ECE near 0", ca["calibrated_near_zero"])
    rep("confidently wrong gives ECE near 1", ca["overconfident_near_one"])
    rep("supplied calibration flag -> REFUSED", ca["supplied_flag_REFUSED"])
    rep("ECE COMPUTED FROM DATA", ca["COMPUTED_FROM_DATA"])

    print("\n"+"="*78); print("T8 — RECALL BENCHMARK (the gating measurement)"); print("="*78)
    bo = benchmark_oracles()
    print(f"      all-pairs candidate recall = {bo['all_pairs_candidate_recall']:.3f}")
    print(f"      kNN-like candidate recall  = {bo['knn_candidate_recall']:.3f} "
          f"(unrecoverable pairs: {bo['knn_unrecoverable']})")
    rep("all-pairs candidate recall = 1.0", bo["all_pairs_recall_is_one"])
    rep("kNN candidate recall < 1.0", bo["knn_recall_below_one"])
    rep("unrecoverable pairs counted", bo["knn_unrecoverable"] > 0)
    rep("toy recall = 2/3 EXACT", bo["toy_recall_two_thirds"])
    rep("no truth -> Mode E, recall None", bo["no_truth_is_Mode_E"] and bo["no_truth_recall_None"])

    print("\n"+"="*78); print("T9 — HANDOFF TO LEVEL 3 + internal geometry"); print("="*78)
    hd = handoff_oracles()
    print(f"      contact {hd['d_before']:.1f} A -> {hd['d_after']:.2f} A ; "
          f"internal drift {hd['internal_drift']:.2e}")
    rep("contact pair pulled closer", hd["contact_pulled_closer"])
    rep("internal distances preserved EXACTLY", hd["internal_preserved_EXACTLY"])
    rep("handoff contract validated", hd["handoff_validated"])
    rep("out-of-range contact -> REFUSED", hd["out_of_range_contact_REFUSED"])
    rep("topology accuracy flagged UNKNOWN", hd["topology_UNKNOWN_flagged"])
    rep("'thermodynamic assembly' -> REFUSED", hd["thermo_claim_REFUSED"])

    print("\n"+"="*78); print("T10 — ITERATIVE LOOP"); print("="*78)
    it = iterative_oracles()
    print(f"      rounds={it['n_rounds']} ; energies "
          f"{[round(h['energy'],3) for h in it['history']]}")
    rep("internal geometry preserved every round", it["internal_preserved_all_rounds"])
    rep("convergence NOT guaranteed (declared)", it["convergence_not_guaranteed"])

    print("\n"+"="*78); print("T11 — LEVEL 1 BACKENDS (gated)"); print("="*78)
    for name in BACKENDS:
        st = backend_status(name)
        print(f"      {name:10s} present={st['present']} status={st['status']}")
        rep(f"{name} honest status",
            st["status"] in (NOT_RUN, UNTRAINED,
                             "TOOL_PRESENT_NEEDS_WEIGHTS_AND_MSA",
                             "TOOL_PRESENT_NEEDS_WEIGHTS"))
        rep(f"{name} never invents", st["NOT_INVENTED"])

    print("\n"+"="*78); print("T12 — REFUSALS"); print("="*78)
    for label, fn in (("accuracy claim", lambda: accuracy_claim_gate("atomic accuracy at 1e8")),
                      ("production", lambda: production_gate()),
                      ("state of the art", lambda: sota_gate()),
                      ("paradigm shift", lambda: world_change_gate("paradigm shift"))):
        r=False
        try: fn()
        except Refusal: r=True
        rep(f"{label} -> REFUSED", r)

    print("\n"+"="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
THE DEFECT AND THE FIX
  SDA-ONE's neighbour list was built from centroids of PRE-DOCKING per-domain
  folds. Those folds sit in arbitrary frames, so the inter-centroid distance
  is an artefact of the folders' origins. Translating each domain by a rigid
  offset — exactly the freedom assembly exists to fix — CHANGES the kNN
  selection while leaving the true contacts untouched. The selection is
  therefore arbitrary, and it is refused.

  The pruning also imposes a hard ceiling before any model runs: with 50
  domains and k=4, at most 100 of 1,225 domain pairs survive (8.163%); at
  50,000 domains, 1e5 of 1.25e9 (0.008%). A true contact whose pair was
  pruned can never be recovered by any scorer.

  The fix is cheap. Scoring EVERY domain pair with 64-wide pooled features
  costs 78,400 multiply-adds at 50 domains — trivial — and 8e10 at 50,000
  domains, which chunking handles. The correct funnel is: all domain pairs
  -> predicted score -> top-k pairs -> interface-window residue pairs.
  All-pairs, sequence-adjacent and feature-space neighbours are all
  frame-invariant; only the coordinate-based prune is not.

WHAT IS PROVIDED
  A declared contact definition; four proposal strategies with exact
  ceiling arithmetic; an untrained chunked contact head; a training data
  contract with complex-level splitting and a leakage gate; ECE computed
  from data; a recall/precision harness that is the gating measurement; a
  validated handoff contract; and an iterative propose-dock-repropose loop
  that breaks the chicken-and-egg without claiming convergence.

WHAT REMAINS UNKNOWN
  The contact head is UNTRAINED. No PDB complexes are present. Candidate
  recall has not been measured on held-out structures, so the assembly's
  topology accuracy is UNKNOWN. Level 1 (AF3 / OpenFold) is gated and
  requires weights and MSAs. The LJ restraint is phenomenological, not a
  free energy. Complex-level separation does not prevent homology leakage.

WHAT IS REFUSED
  An arbitrary neighbour list presented as physical. A recall or accuracy
  number without ground truth. Training and testing on the same complex. A
  supplied calibration flag. AF3/OpenFold without weights. "Thermodynamic
  assembly" for a fitted surrogate. Production, SOTA and paradigm shift
  without their evidence.
""")
    return ok


# =============================================================================
# §14. CLI
# =============================================================================
def _clean(o):
    if isinstance(o, dict): return {str(k): _clean(v) for k,v in o.items()}
    if isinstance(o, (list,tuple)): return [_clean(v) for v in o]
    if isinstance(o, np.ndarray): return {"shape": list(o.shape)}
    if isinstance(o, (np.floating,np.integer)): return o.item()
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, float): return str(o) if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, (int,str,bool)) or o is None: return o
    return str(o)

def main() -> int:
    ap = argparse.ArgumentParser(description="inter-domain contact bridge (Level 2)")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","definition","ceiling","cost","arbitrariness",
                 "head","contract","calibration","benchmark","handoff",
                 "iterative","backends","refuse","philosophy"])
    ap.add_argument("--N", type=int, default=100_000)
    ap.add_argument("--D", type=int, default=2000)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "definition": out = definition_oracles()
        elif a.cmd == "ceiling": out = candidate_ceiling(a.N, a.D, a.k)
        elif a.cmd == "cost":
            n_dom = (a.N + a.D - 1)//a.D
            out = proposal_cost(n_dom)
        elif a.cmd == "arbitrariness": out = frame_arbitrariness_oracle()
        elif a.cmd == "head": out = head_oracles()
        elif a.cmd == "contract": out = data_contract_oracles()
        elif a.cmd == "calibration": out = calibration_oracles()
        elif a.cmd == "benchmark": out = benchmark_oracles()
        elif a.cmd == "handoff": out = handoff_oracles()
        elif a.cmd == "iterative": out = iterative_oracles()
        elif a.cmd == "backends": out = {k: backend_status(k) for k in BACKENDS}
        elif a.cmd == "refuse":
            gates = (("pre_docking_knn", lambda: centroid_knn_gate(False)),
                     ("no_ground_truth", lambda: training_data_gate([])),
                     ("leakage", lambda: leakage_gate(["C1"],["C1"])),
                     ("supplied_calibration", lambda: calibration_gate(supplied_flag=True)),
                     ("thermo_claim", thermo_claim_gate),
                     ("accuracy", lambda: accuracy_claim_gate("atomic at 1e8")),
                     ("production", lambda: production_gate()),
                     ("sota", lambda: sota_gate()),
                     ("world_change", lambda: world_change_gate("paradigm shift")))
            out = {}
            for name, fn in gates:
                try: fn(); out[name] = "NOT REFUSED (unexpected)"
                except Refusal as e: out[name] = {"REFUSED": str(e)}
            out["n_gates"] = len(gates)
            out["ALL_REFUSED"] = all(isinstance(v,dict) and "REFUSED" in v
                                     for k,v in out.items()
                                     if k not in ("n_gates","ALL_REFUSED"))
    except Refusal as e:
        out = {"REFUSED": str(e)}
    payload = _clean(out)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

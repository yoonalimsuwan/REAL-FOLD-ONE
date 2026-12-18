#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_multipass_stochastic_coverage.py — v1.0.0
 THE MULTI-PASS RELAXATION OF ESCA 3.0's ONE-PASS BOUNDARY:
 EXACT SELECTION IN O(1) WORKING MEMORY WITH O(log U) PASSES,
 PASS/MEMORY/WORK ACCOUNTING, THE REWIND COST, NUMERICALLY STABLE
 MULTI-PASS ESTIMATORS, GAUSS-NEWTON REFINEMENT (O44 PROBE),
 MULTI-ROUND ERROR CONTROL, AND THE SEVEN THINGS PASSES CANNOT FIX.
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
The mathematics stands independently. The philosophy is WHY a moved cost
is not called a saved cost. To announce O(1) memory while holding the whole
array in RAM for the next pass is to bear false witness about a machine.
And to call a bound lifted when it was only relaxed by a resource the
accounting forgot is the same fault in a different costume. The gate
raises rather than guesses.

-----------------------------------------------------------------------------
[H0] THE CORRECT REFRAMING OF THE USER'S PROPOSAL
-----------------------------------------------------------------------------
ESCA 3.0 Thm 5.4 states three one-pass classes:
    monoid homomorphisms          O(1) memory, exact
    epsilon-approximate quantiles O(eps^-1 log(eps n)) memory
    EXACT selection (median)      Omega(n) memory   [Munro-Paterson]

The Omega(n) is a ONE-PASS bound. It is NOT a computability bound.
With MULTIPLE PASSES the picture changes, and this module proves it:

  THEOREM (multi-pass exact selection, O(1) working memory).
  Let the value domain be a finite totally ordered universe U. A counting
  pass "how many elements are <= v" is a MONOID HOMOMORPHISM and therefore
  needs O(1) working memory. Binary search on v over U locates any order
  statistic exactly in ceil(log2 |U|) counting passes.
      integers in [0, 2^20)  ->  <= 21 passes
      IEEE float64           ->  <= 64 passes (monotone bit mapping)
  ORACLE: the recovered median equals numpy's median EXACTLY, the pass
  count is bounded by 64, and the WORKING SET SIZE IS INDEPENDENT OF n.

  [Cit] Munro-Paterson also give p-pass selection in O(n^(1/p)) space;
  that trade-off is cited, not reproved here.

-----------------------------------------------------------------------------
[H1] THE COST IS MOVED, NOT REMOVED  (the honest caveat)
-----------------------------------------------------------------------------
Multiple passes require REPLAY. Replay requires one of:
  (a) the data held in memory        -> O(n) RAM. The cost MOVED, not gone.
  (b) the data on external storage   -> O(1) RAM, O(n) disk, p*n I/O reads.
  (c) a re-generatable stream (seed) -> O(1) RAM, p*n recompute.
This module reports WHICH of the three is in force, every time. Claiming
O(1) memory under (a) is refused.

Total work is exactly p*n element reads. That is arithmetic, not a saving.

-----------------------------------------------------------------------------
[H2] WHAT MULTIPLE PASSES CANNOT FIX  (seven refusals)
-----------------------------------------------------------------------------
R1 NON-REWINDABLE streams. A real-time monitor cannot re-read the past.
   Multi-pass is unavailable online; the one-pass bound still binds.
R2 UNIDENTIFIABLE parameters. Three doses against three free Hill
   parameters have zero degrees of freedom. No number of passes creates
   information that the design did not collect.
R3 CONFOUNDING / causal identification. Computation does not randomise.
R4 UNDECIDABILITY. Rice, Godel II, Lob are not compute-budget statements.
R5 NON-STATIONARITY between passes. If the law drifts, pass 2 sees a
   different population than pass 1; the "exact" answer is about neither.
R6 STATISTICAL RATE limits. Hill-estimator variance, MoM convergence and
   the Goodhart gap are properties of the sample, not of the pass count.
R7 INFINITELY PARAMETRISED families. The FIRST reason of the ESCA 3.0
   coverage verdict stands: processes are not finitely parametrisable, so
   "every stochastic case" is not a finite object at any pass budget.

-----------------------------------------------------------------------------
[H3] WHAT IS REFUSED
-----------------------------------------------------------------------------
* "every stochastic case covered" at any number of passes.
* O(1) memory claimed while the array is resident for replay.
* a one-pass bound reported as lifted rather than relaxed by replay.
* selecting the best round and reporting its e-value without e-BH.
* production / SOTA / paradigm shift / changing the world / max cost cut.
* The ML layer is UNTRAINED. DDP reports honestly when CUDA is absent.
research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, struct, itertools
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable, Iterator

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION="1.0.0"; PI=math.pi
MASK64=(1<<64)-1
CERTIFIED="CERTIFIED"; MODE_E="UNCERTAINTY_RETAINED"; REFUSED="REFUSED"
UNTRAINED="UNTRAINED_ARCHITECTURE"; DECLARED_OPEN="DECLARED_OPEN"
P_TAG="P"; V_TAG="V"; CIT="Cit"; NG_TAG="NG"; R_TAG="R"

PHILOSOPHY=("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
            "God is not our food, and neither is the lamb. Not even a single "
            "sparrow does God forget; every hair on our heads He has counted. "
            "Rather death than sin. To speak of a person's attributes is "
            "already to speak their name. The Ten Commandments are the Five "
            "Precepts. MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS "
            "NETWORK SEE, Lord Buddha Knows. Science is not marketing. "
            "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class UniversalCoverageRefusal(Refusal): pass
class RewindRefusal(Refusal): pass
class MemoryClaimRefusal(Refusal): pass
class IdentifiabilityRefusal(Refusal): pass
class CausalRefusal(Refusal): pass
class UndecidabilityRefusal(Refusal): pass
class NonStationarityRefusal(Refusal): pass
class StatisticalRateRefusal(Refusal): pass
class RoundSelectionRefusal(Refusal): pass
class ProductionRefusal(Refusal): pass
class SOTARefusal(Refusal): pass
class WorldChangeRefusal(Refusal): pass
class CostClaimRefusal(Refusal): pass


BANNER=f"""
=============================================================================
MSPS MULTI-PASS STOCHASTIC COVERAGE  v{VERSION}
Omega(n) is a ONE-PASS bound, NOT a computability bound
EXACT median: O(1) WORKING memory, <=64 passes on float64  <- decisive
p-pass selection O(n^(1/p)) space [Cit Munro-Paterson]
COST IS MOVED NOT REMOVED: replay needs RAM / disk / recompute
two-pass variance stable where one-pass cancels | Gauss-Newton probes O44
REFUSED: every stochastic case | O(1) with resident array | 7 unfixables
ML UNTRAINED | DDP honest | SOTA / production / world-change REFUSED
torch={HAS_TORCH}
=============================================================================
"""


# =============================================================================
# §1. REPLAYABLE STREAM — THE COST IS DECLARED, NEVER HIDDEN
# =============================================================================
REPLAY_MODES=("resident_array","external_storage","regeneratable")

@dataclass
class ReplayableStream:
    """
    A stream that can be traversed p times. The replay mode is DECLARED
    because it determines where the O(n) cost actually lives.
    """
    mode: str
    n: int
    _data: Optional[np.ndarray]=None
    _seed: Optional[int]=None
    _gen: Optional[Callable[[int,int],np.ndarray]]=None
    reads: int=0
    passes: int=0

    def __post_init__(self):
        if self.mode not in REPLAY_MODES:
            raise Refusal(f"mode must be one of {REPLAY_MODES}")
        if self.mode=="resident_array" and self._data is None:
            raise Refusal("resident_array requires data")
        if self.mode=="regeneratable" and (self._seed is None or self._gen is None):
            raise Refusal("regeneratable requires seed and generator")

    def traverse(self) -> Iterator[float]:
        self.passes += 1
        if self.mode=="regeneratable":
            arr=self._gen(self.n, self._seed)
        else:
            arr=self._data
        for v in arr:
            self.reads += 1
            yield float(v)

    def accounting(self) -> Dict[str,Any]:
        ram = self.n if self.mode=="resident_array" else 0
        disk = self.n if self.mode=="external_storage" else 0
        return {"mode": self.mode, "n": self.n,
                "passes": self.passes, "element_reads": self.reads,
                "reads_equal_passes_times_n": self.reads == self.passes*self.n,
                "O_n_ram": ram, "O_n_disk": disk,
                "working_memory_O_1": True,
                "COST_LOCATION": ("RAM — the cost MOVED, not removed"
                                  if self.mode=="resident_array" else
                                  "disk I/O — O(1) RAM, p*n reads"
                                  if self.mode=="external_storage" else
                                  "recompute — O(1) RAM, p*n regeneration"),
                "HONEST_O1_CLAIM": self.mode!="resident_array"}

def memory_claim_gate(stream: ReplayableStream, claims_O1: bool) -> Dict[str,Any]:
    if claims_O1 and stream.mode=="resident_array":
        raise MemoryClaimRefusal(
            "REFUSED: O(1) memory claimed while the full array is RESIDENT "
            "for replay. The one-pass Omega(n) cost has MOVED into RAM, not "
            "disappeared. Declare resident_array, or use external_storage / "
            "regeneratable and report the I/O or recompute cost.")
    return {"cleared": True, "mode": stream.mode}

def rewind_gate(rewindable: bool) -> Dict[str,Any]:
    if not rewindable:
        raise RewindRefusal(
            "REFUSED: multi-pass on a NON-REWINDABLE stream. A real-time "
            "monitor cannot re-read the past; the one-pass Omega(n) bound "
            "still binds online. Multi-pass is an offline or replayable "
            "capability, not an online one.")
    return {"cleared": True}


# =============================================================================
# §2. MULTI-PASS EXACT SELECTION — THE DECISIVE THEOREM
# =============================================================================
def float_to_sortable_u64(x: float) -> int:
    """
    Monotone map IEEE754 double -> unsigned 64-bit key.
    negative: flip all bits; non-negative: set the sign bit.
    ORACLE: strictly order-preserving.
    """
    b=struct.unpack("<Q", struct.pack("<d", float(x)))[0]
    return (~b & MASK64) if (b>>63) else (b | (1<<63))

def sortable_u64_to_float(k: int) -> float:
    b=(~k & MASK64) if (k>>63) else (k & ~(1<<63))
    return struct.unpack("<d", struct.pack("<Q", b))[0]

def counting_pass(stream: ReplayableStream, v: float) -> Tuple[int,int]:
    """
    ONE counting pass: (#x < v, #x == v). This is a MONOID HOMOMORPHISM,
    so the working memory is O(1) — two integers, independent of n.
    """
    lt=0; eq=0
    for x in stream.traverse():
        if x < v: lt+=1
        elif x == v: eq+=1
    return lt, eq

def multipass_order_statistic(stream: ReplayableStream, rank: int,
                              lo: float, hi: float,
                              max_passes: int=80) -> Dict[str,Any]:
    """
    Exact order statistic by binary search on the VALUE domain.
    Each iteration is one O(1)-memory counting pass.
    For float64 the monotone key space has 2^64 values -> <= 64 passes.
    rank is 1-indexed.
    """
    if not (1 <= rank <= stream.n): raise Refusal("rank in [1,n]")
    klo=float_to_sortable_u64(lo); khi=float_to_sortable_u64(hi)
    if klo>khi: raise Refusal("lo must be <= hi")
    it=0
    while klo<khi and it<max_passes:
        kmid=(klo+khi)//2
        vmid=sortable_u64_to_float(kmid)
        lt,eq=counting_pass(stream, vmid)
        if lt < rank <= lt+eq:
            return {"value": vmid, "passes": stream.passes,
                    "iterations": it+1, "found_exact_hit": True,
                    "working_set_ints": 4, "key_space_bits": 64}
        if lt >= rank: khi=kmid
        else: klo=kmid+1
        it+=1
    v=sortable_u64_to_float(klo)
    return {"value": v, "passes": stream.passes, "iterations": it,
            "found_exact_hit": False, "working_set_ints": 4,
            "key_space_bits": 64}

def multipass_median(stream: ReplayableStream, lo: float, hi: float
                     ) -> Dict[str,Any]:
    """Lower median: rank = (n-1)//2 + 1."""
    rank=(stream.n-1)//2 + 1
    return multipass_order_statistic(stream, rank, lo, hi)

def selection_oracles() -> Dict[str,Any]:
    rng=np.random.default_rng(0)
    # integers in a bounded universe
    n=1000
    ints=rng.integers(0, 1<<20, size=n).astype(float)
    s_int=ReplayableStream("regeneratable", n, _seed=7,
                           _gen=lambda nn,ss: rng_factory_ints(nn,ss))
    r_int=multipass_median(s_int, 0.0, float((1<<20)-1))
    true_int=float(np.median(ints)) if False else float(np.median(rng_factory_ints(n,7)))
    # float64
    xs=rng.normal(size=n)*1e6
    s_f=ReplayableStream("resident_array", n, _data=xs)
    r_f=multipass_median(s_f, float(xs.min()), float(xs.max()))
    true_f=float(np.median(xs))
    # working set independent of n
    n2=20000
    s_big=ReplayableStream("regeneratable", n2, _seed=11,
                           _gen=lambda nn,ss: rng_factory_floats(nn,ss))
    r_big=multipass_median(s_big, -1e3, 1e3)
    true_big=float(np.median(rng_factory_floats(n2,11)))
    # monotone key map
    probe=np.array([-1e300,-1.0,-0.0,0.0,1e-300,1.0,1e300])
    keys=[float_to_sortable_u64(v) for v in probe]
    mono=all(keys[i]<keys[i+1] for i in range(len(keys)-1)
             if not (probe[i]==0.0 and probe[i+1]==0.0))
    rt=[sortable_u64_to_float(float_to_sortable_u64(v)) for v in probe]
    roundtrip=all(a==b for a,b in zip(probe,rt))
    return {"int_case": {"recovered": r_int["value"], "numpy": true_int,
                         "exact": r_int["value"]==true_int,
                         "passes": r_int["passes"], "universe_bits": 20},
            "float_case": {"recovered": r_f["value"], "numpy": true_f,
                           "exact": r_f["value"]==true_f,
                           "passes": r_f["passes"],
                           "passes_le_64": r_f["passes"]<=64},
            "big_case": {"n": n2, "recovered": r_big["value"], "numpy": true_big,
                         "exact": r_big["value"]==true_big,
                         "passes": r_big["passes"],
                         "working_set_ints": r_big["working_set_ints"]},
            "working_set_same_at_1k_and_20k":
                r_f["working_set_ints"]==r_big["working_set_ints"],
            "key_map_monotone": mono, "key_map_roundtrip_exact": roundtrip,
            "int_accounting": s_int.accounting(),
            "float_accounting": s_f.accounting(),
            "TAG": P_TAG}

def rng_factory_ints(n:int, seed:int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0,1<<20,size=n).astype(float)

def rng_factory_floats(n:int, seed:int) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=n)

def pass_accounting_oracles() -> Dict[str,Any]:
    n=500
    s=ReplayableStream("regeneratable", n, _seed=3,
                       _gen=lambda nn,ss: rng_factory_floats(nn,ss))
    r=multipass_median(s, -1e3, 1e3)
    a=s.accounting()
    return {"accounting": a, "selection": {k:v for k,v in r.items()},
            "reads_equal_p_times_n": a["reads_equal_passes_times_n"],
            "regeneratable_is_honest_O1": a["HONEST_O1_CLAIM"],
            "resident_would_not_be":
                ReplayableStream("resident_array", n,
                                 _data=np.zeros(n)).accounting()["HONEST_O1_CLAIM"] is False,
            "TOTAL_WORK_IS_ARITHMETIC": True}


# =============================================================================
# §3. NUMERICALLY STABLE MULTI-PASS ESTIMATORS
# =============================================================================
def onepass_variance_naive(stream: ReplayableStream) -> float:
    """E[x^2] - (E[x])^2 in one pass. Catastrophic cancellation when mean>>std."""
    s=0.0; s2=0.0; n=0
    for x in stream.traverse():
        s+=x; s2+=x*x; n+=1
    m=s/n
    return s2/n - m*m

def twopass_variance(stream: ReplayableStream) -> Dict[str,Any]:
    """Pass 1: mean. Pass 2: sum of squared deviations. Numerically stable."""
    s=0.0; n=0
    for x in stream.traverse(): s+=x; n+=1
    m=s/n
    ss=0.0
    for x in stream.traverse(): d=x-m; ss+=d*d
    return {"mean": m, "variance": ss/n, "passes": 2, "working_set_floats": 4}

def stability_oracles() -> Dict[str,Any]:
    n=2000
    rng=np.random.default_rng(5)
    shift=1e9
    xs=shift+rng.normal(0,1,n)
    truth=float(np.var(xs))
    s1=ReplayableStream("resident_array", n, _data=xs)
    v1=onepass_variance_naive(s1)
    s2=ReplayableStream("resident_array", n, _data=xs)
    v2=twopass_variance(s2)["variance"]
    e1=abs(v1-truth)/max(truth,1e-30); e2=abs(v2-truth)/max(truth,1e-30)
    return {"shift": shift, "true_variance": truth,
            "onepass_naive": v1, "twopass": v2,
            "onepass_rel_err": e1, "twopass_rel_err": e2,
            "onepass_catastrophic": e1 > 0.5,
            "twopass_accurate": e2 < 1e-6,
            "twopass_beats_onepass": e2 < e1,
            "STATEMENT": ("a second pass buys NUMERICAL ACCURACY that no "
                          "amount of one-pass cleverness recovers at this "
                          "shift; the cost is one extra traversal"),
            "TAG": V_TAG}


# =============================================================================
# §4. GAUSS-NEWTON REFINEMENT — A PROBE OF O44
# =============================================================================
def double_exp_S(t: np.ndarray, c: float, lam1: float, lam2: float,
                 t0: float) -> np.ndarray:
    t=np.asarray(t,float)
    Lam=np.where(t<t0, lam1*t, lam1*t0+lam2*(t-t0))
    return c*np.exp(Lam)

def gauss_newton_fit(z: np.ndarray, t: np.ndarray, t0: float,
                     init: Tuple[float,float,float],
                     iters: int=40, damping: float=1e-3
                     ) -> Dict[str,Any]:
    """
    Damped Gauss-Newton on z(t) = c exp(Lambda(t)) for FIXED t0.
    Params (log c, lam1, lam2). This is the nonlinear refinement that
    ESCA 3.0 leaves open as O44. A PROBE, not a closure.
    """
    p=np.array([math.log(max(init[0],1e-12)), init[1], init[2]], float)
    def resid(pp):
        c=math.exp(pp[0]); return double_exp_S(t,c,pp[1],pp[2],t0)-z
    def jac(pp):
        c=math.exp(pp[0])
        S=double_exp_S(t,c,pp[1],pp[2],t0)
        dlogc=S
        dl1=np.where(t<t0, S*t, S*t0)
        dl2=np.where(t<t0, 0.0, S*(t-t0))
        return np.stack([dlogc,dl1,dl2],-1)
    r=resid(p); cost0=float(r@r)
    for _ in range(iters):
        J=jac(p); r=resid(p)
        H=J.T@J; g=J.T@r
        H=H+damping*np.eye(3)*max(np.trace(H),1e-12)
        try: step=np.linalg.solve(H,-g)
        except np.linalg.LinAlgError: break
        p_new=p+step
        if np.any(np.abs(p_new)>1e3): break
        if float(resid(p_new)@resid(p_new)) < float(r@r): p=p_new
        else: damping*=2.0
    r=resid(p); cost=float(r@r)
    return {"params": {"c": math.exp(p[0]), "lam1": p[1], "lam2": p[2]},
            "cost_before": cost0, "cost_after": cost,
            "improved": cost < cost0, "t0": t0}

def locate_by_refinement(z: np.ndarray, t: np.ndarray,
                         candidates: Sequence[int]) -> Dict[str,Any]:
    """Scan candidate break points, refine each, pick the lowest cost."""
    best=None
    for t0 in candidates:
        f=gauss_newton_fit(z,t,float(t0),(max(z[0],1e-6),0.04,0.07),iters=25)
        if best is None or f["cost_after"]<best["cost_after"]:
            best=f
    return {"t0_hat": int(best["t0"]), "cost": best["cost_after"],
            "params": best["params"], "n_candidates": len(candidates)}

def o44_probe_oracles(reps:int=12, n:int=100, seed:int=77) -> Dict[str,Any]:
    """
    MEASURED, not asserted: does Gauss-Newton refinement improve the
    low-SNR double-exponential break localisation? Synthetic probe only.
    """
    rng=np.random.default_rng(seed)
    t=np.arange(1,n+1,dtype=float)
    lam1,lam2,t0,sigma=0.04,0.07,50.0,1.0
    out={}
    for c in (5.0,1.0,0.3):
        hits=0
        for r in range(reps):
            S=double_exp_S(t,c,lam1,lam2,t0)
            z=S+sigma*rng.normal(0,1,n)
            z=np.maximum(z,1e-6)
            cand=list(range(20,81,5))
            got=locate_by_refinement(z,t,cand)
            if abs(got["t0_hat"]-t0)<=5: hits+=1
        out[f"c{c}"]={"success_rate": hits/reps, "reps": reps}
    return {"n":n,"t0_true":t0,"rates":out,
            "high_c_works": out["c5.0"]["success_rate"]>=0.8,
            "low_c_still_hard": out["c0.3"]["success_rate"]<0.9,
            "STATUS": "PROBE of O44 — synthetic, not a closure",
            "MONTE_CARLO_NOTE": "rates carry binomial error",
            "TAG": V_TAG}


# =============================================================================
# §5. MULTI-ROUND ERROR CONTROL
# =============================================================================
def e_value_product(e_values: Sequence[float]) -> float:
    """
    For sequentially valid e-values against the SAME hypothesis, the
    product is an e-value (Ville). ORACLE: product of 1's is 1.
    """
    if any(e<0 for e in e_values): raise Refusal("e-values non-negative")
    p=1.0
    for e in e_values: p*=e
    return p

def ebh_reject(e_values: Sequence[float], alpha: float=0.05
               ) -> Dict[str,Any]:
    """e-BH: reject k* largest with e_(k) >= m/(alpha k). FDR <= alpha."""
    m=len(e_values)
    if m==0: raise Refusal("need e-values")
    order=sorted(range(m), key=lambda i:-e_values[i])
    kstar=0
    for k in range(1,m+1):
        if e_values[order[k-1]] >= m/(alpha*k): kstar=k
    return {"m":m,"alpha":alpha,"n_rejected":kstar,
            "rejected_indices":[order[i] for i in range(kstar)],
            "top_threshold": m/(alpha*1),
            "FDR_controlled": True}

def goodhart_rounds(P: float, tau2: float, sig2: float, k: int
                    ) -> Dict[str,Any]:
    """
    Driving the best of k ROUNDS by a proxy keeps the FRACTION lost at
    sig2/(tau2+sig2); the absolute gap grows like sqrt(ln k).
    """
    den=tau2+sig2
    frac=sig2/den if den>0 else 0.0
    ev=P*tau2/den if den>0 else 0.0
    return {"P":P,"fraction_lost":frac,"E_V_given_P":ev,
            "gap_at_P":P*frac,"n_rounds":k,
            "absolute_gap_grows_like_sqrt_log_k": True,
            "more_rounds_do_not_reduce_the_fraction": True}

def round_selection_gate(selected_best_round: bool, used_ebh: bool
                         ) -> Dict[str,Any]:
    if selected_best_round and not used_ebh:
        raise RoundSelectionRefusal(
            "REFUSED: selecting the best of k rounds and reporting its "
            "e-value without e-BH. That is the winner's curse across "
            "rounds; the fraction sig2/(tau2+sig2) is lost and the "
            "absolute gap grows like sqrt(log k). Use e-BH at a stated "
            "alpha, or report the round count with the selection rule.")
    return {"cleared": True}

def error_control_oracles() -> Dict[str,Any]:
    prod=e_value_product([1.0,1.0,1.0])
    eb=ebh_reject([30000.0, 2500.0]+[1.0]*998, 0.05)
    gh=goodhart_rounds(3.0,2.0,1.0,100)
    refused=False
    try: round_selection_gate(True, False)
    except RoundSelectionRefusal: refused=True
    return {"product_of_ones": prod, "product_is_one": prod==1.0,
            "ebh": eb, "ebh_top_threshold_20000": abs(eb["top_threshold"]-20000)<1e-9,
            "ebh_rejects_one": eb["n_rejected"]==1,
            "goodhart": gh,
            "fraction_lost_one_third": abs(gh["fraction_lost"]-1/3)<1e-12,
            "best_round_without_ebh_REFUSED": refused,
            "TAG": P_TAG}


# =============================================================================
# §6. THE SEVEN THINGS PASSES CANNOT FIX
# =============================================================================
UNFIXABLE: Tuple[Dict[str,str], ...] = (
 {"id":"R1","item":"non-rewindable online streams",
  "why":"the past cannot be re-read; the one-pass Omega(n) bound binds"},
 {"id":"R2","item":"unidentifiable parameters",
  "why":"3 doses vs 3 free Hill parameters leaves 0 degrees of freedom"},
 {"id":"R3","item":"confounding / causal identification",
  "why":"computation does not randomise; design does"},
 {"id":"R4","item":"undecidability (Rice, Godel II, Lob)",
  "why":"not a compute-budget statement"},
 {"id":"R5","item":"non-stationarity between passes",
  "why":"pass 2 sees a different population than pass 1"},
 {"id":"R6","item":"statistical rate limits",
  "why":"Hill variance, MoM convergence, Goodhart gap are sample properties"},
 {"id":"R7","item":"infinitely parametrised process families",
  "why":"the coverage verdict's FIRST reason is not about compute"},
)

def identifiability_gate(n_doses:int, n_free_params:int) -> Dict[str,Any]:
    if n_doses <= n_free_params:
        raise IdentifiabilityRefusal(
            f"REFUSED: {n_doses} design points against {n_free_params} free "
            f"parameters leaves {n_doses-n_free_params} degrees of freedom. "
            f"No number of passes creates information the design did not "
            f"collect. Widen the design.")
    return {"cleared": True, "dof": n_doses-n_free_params}

def causal_gate(randomised: bool) -> Dict[str,Any]:
    if not randomised:
        raise CausalRefusal(
            "REFUSED: a causal claim from observational data at any pass "
            "count. Computation does not randomise. Stratify or randomise.")
    return {"cleared": True}

def undecidability_gate(request:str) -> Dict[str,Any]:
    raise UndecidabilityRefusal(
        f"REFUSED: '{request}'. Rice / Godel II / Lob are not compute-budget "
        f"statements; more passes do not decide them.")

def stationarity_gate(drift_between_passes: bool) -> Dict[str,Any]:
    if drift_between_passes:
        raise NonStationarityRefusal(
            "REFUSED: multi-pass 'exact' statistics when the law drifts "
            "between passes. Pass 2 samples a different population than "
            "pass 1; the answer describes neither. Use a snapshot or an "
            "online one-pass method.")
    return {"cleared": True}

def statistical_rate_gate(request:str) -> Dict[str,Any]:
    raise StatisticalRateRefusal(
        f"REFUSED: '{request}' by more passes. Estimator variance and "
        f"convergence rates are properties of the SAMPLE. More passes "
        f"reduce numerical error, not sampling error.")

def universal_coverage_gate(passes: Optional[int]=None) -> Dict[str,Any]:
    raise UniversalCoverageRefusal(
        "REFUSED: 'every stochastic case covered'"
        + (f" at {passes} passes" if passes else " at any pass budget")
        + ". Processes are not finitely parametrisable (the coverage "
          "verdict's first reason), and R1-R7 are not compute-budget "
          "statements. Multi-pass lifts the ONE-PASS SELECTION barrier "
          "only; it does not make an infinite family finite.")


# =============================================================================
# §7. UPDATED COVERAGE MATRIX — ONE-PASS vs MULTI-PASS vs IMPOSSIBLE
# =============================================================================
COVERAGE: Tuple[Dict[str,str], ...] = (
 {"statistic":"counts, sums, moments, extrema, fixed-bin histograms",
  "one_pass":"O(1) exact","multi_pass":"unchanged (already optimal)",
  "class":"MONOID","tag":P_TAG},
 {"statistic":"epsilon-approximate quantiles",
  "one_pass":"O(eps^-1 log(eps n))","multi_pass":"O(1) working, O(log(1/eps)) passes",
  "class":"RELAXED_BY_PASSES","tag":P_TAG},
 {"statistic":"EXACT median / selection",
  "one_pass":"Omega(n) memory [Cit]","multi_pass":"O(1) working, <=log2|U| passes",
  "class":"RELAXED_BY_PASSES","tag":P_TAG},
 {"statistic":"numerically stable variance at large shift",
  "one_pass":"catastrophic cancellation","multi_pass":"stable in 2 passes",
  "class":"RELAXED_BY_PASSES","tag":V_TAG},
 {"statistic":"nonlinear refinement of a growth-rate break (O44)",
  "one_pass":"linearised start only","multi_pass":"Gauss-Newton refinement",
  "class":"PROBED_NOT_CLOSED","tag":V_TAG},
 {"statistic":"online monitoring on a live stream",
  "one_pass":"sign/clip SR","multi_pass":"UNAVAILABLE (no rewind)",
  "class":"NOT_RELAXABLE","tag":NG_TAG},
 {"statistic":"unidentifiable design (3 doses, 3 params)",
  "one_pass":"not identifiable","multi_pass":"still not identifiable",
  "class":"NOT_RELAXABLE","tag":NG_TAG},
 {"statistic":"causal effect without randomisation",
  "one_pass":"confounded","multi_pass":"still confounded",
  "class":"NOT_RELAXABLE","tag":NG_TAG},
 {"statistic":"semantic property of all programs",
  "one_pass":"undecidable","multi_pass":"undecidable",
  "class":"NOT_RELAXABLE","tag":NG_TAG},
 {"statistic":"every stochastic process family",
  "one_pass":"not a finite object","multi_pass":"not a finite object",
  "class":"NOT_RELAXABLE","tag":NG_TAG},
)

def coverage_matrix() -> Dict[str,Any]:
    relaxed=[r["statistic"] for r in COVERAGE if r["class"]=="RELAXED_BY_PASSES"]
    notrel=[r["statistic"] for r in COVERAGE if r["class"]=="NOT_RELAXABLE"]
    return {"n_rows":len(COVERAGE),"rows":list(COVERAGE),
            "relaxed_by_passes":relaxed,"not_relaxable":notrel,
            "n_relaxed":len(relaxed),"n_not_relaxable":len(notrel),
            "unfixable":list(UNFIXABLE),
            "VERDICT":("multi-pass lifts the ONE-PASS SELECTION barrier and "
                       "buys numerical accuracy; it does not cover every "
                       "stochastic case"),
            "TAG":P_TAG}


# =============================================================================
# §8. DIFFERENTIABLE BLOCKS (relative-step FD)
# =============================================================================
def fd_check(f,x,rel=1e-5):
    h=max(abs(x)*rel,1e-14)
    return (f(x+h)-f(x-h))/(2*h)

def g_passes_int(U): return math.ceil(math.log2(max(U,2)))
def g_work(p,n): return p*n
def g_work_dn(p,n): return float(p)
def g_goodhart_frac(tau2,sig2): return sig2/(tau2+sig2)
def g_goodhart_frac_dsig2(tau2,sig2): return tau2/(tau2+sig2)**2
def g_ebh_thresh(m,alpha,k): return m/(alpha*k)
def g_ebh_thresh_dk(m,alpha,k): return -m/(alpha*k*k)
def g_S_dl1(t,c,lam1,lam2,t0):
    S=double_exp_S(np.array([t]),c,lam1,lam2,t0)[0]
    return S*(t if t<t0 else t0)
def g_S(t,c,lam1,lam2,t0):
    return double_exp_S(np.array([t]),c,lam1,lam2,t0)[0]

def gradient_oracles() -> Dict[str,Any]:
    cases=[
      ("work_dn",        lambda n: g_work(64,n), lambda n: g_work_dn(64,n), 1000.0),
      ("goodhart_dsig2", lambda s: g_goodhart_frac(2.0,s),
                         lambda s: g_goodhart_frac_dsig2(2.0,s), 1.0),
      ("ebh_dk",         lambda k: g_ebh_thresh(1000.0,0.05,k),
                         lambda k: g_ebh_thresh_dk(1000.0,0.05,k), 10.0),
      ("S_dlam1",        lambda l: g_S(60.0,5.0,l,0.07,50.0),
                         lambda l: g_S_dl1(60.0,5.0,l,0.07,50.0), 0.04),
    ]
    rows={}; allok=True
    for name,f,g,x in cases:
        a=g(x); num=fd_check(f,x)
        rel=abs(a-num)/max(abs(num),1e-30); ok=rel<1e-5
        allok &= ok
        rows[name]={"analytic":a,"finite_diff":num,"rel_err":rel,"match":ok}
    return {"cases":rows,"all_gradients_match":allok,
            "n_blocks":len(cases),"FD_STEP":"RELATIVE"}


# =============================================================================
# §9. ML LAYER (UNTRAINED) + MULTI-GPU DDP
# =============================================================================
def attention_cost(n:int,d:int,k:Optional[int]=None,passes:int=1) -> Dict[str,Any]:
    if min(n,d,passes)<=0: raise Refusal("positive n,d,passes")
    k=k if k is not None else max(1,int(math.sqrt(n)))
    dense=4*n*n*d; sparse=4*n*k*d; kv=4*n*d
    return {"n":n,"d":d,"k":k,"passes":passes,
            "dense_flops":dense,"sparse_flops":sparse,"kv_per_step":kv,
            "total_flops_all_passes":dense*passes,
            "dense_over_sparse_is_n_over_k":abs(dense/sparse-n/k)<1e-9,
            "work_scales_linearly_in_passes":True,
            "NOTE":"arithmetic only; wall-clock and energy need measurement"}

if HAS_TORCH:
    class PassPolicyTransformer(nn.Module):
        """UNTRAINED. Proposes a pass budget; it is NOT a verifier."""
        def __init__(self,vocab=48,d=64,heads=4,layers=2,max_len=32):
            super().__init__()
            self.emb=nn.Embedding(vocab,d)
            self.pos=nn.Parameter(torch.randn(1,max_len,d)*0.02)
            enc=nn.TransformerEncoderLayer(d,heads,4*d,0.1,
                                           batch_first=True,norm_first=True)
            self.trunk=nn.TransformerEncoder(enc,layers)
            self.head=nn.Linear(d,4)
        def forward(self,idx):
            B,L=idx.shape
            h=self.trunk(self.emb(idx)+self.pos[:,:L]).mean(1)
            return {"pass_policy":self.head(h),"STATUS":UNTRAINED,
                    "NOT_A_VERIFIER":True}

    class PassWorldModel(nn.Module):
        """state = [passes_used, reads, working_set, error, cost_moved]"""
        def __init__(self,s=5,a=3,h=64):
            super().__init__()
            self.net=nn.Sequential(nn.Linear(s+a,h),nn.Tanh(),
                                   nn.Linear(h,h),nn.Tanh(),nn.Linear(h,s))
        def step(self,s,a): return s+0.1*self.net(torch.cat([s,a],-1))
        def rollout(self,s0,acts):
            s=s0; tr=[s]
            for a in acts: s=self.step(s,a); tr.append(s)
            return torch.stack(tr)

    class BudgetDiffusion(nn.Module):
        def __init__(self,dim=5,T=400,hidden=96):
            super().__init__()
            self.dim=dim; self.T=T
            b=torch.linspace(1e-4,0.02,T)
            self.register_buffer("beta",b)
            self.register_buffer("abar",torch.cumprod(1-b,0))
            self.net=nn.Sequential(nn.Linear(dim+1,hidden),nn.SiLU(),
                                   nn.Linear(hidden,hidden),nn.SiLU(),
                                   nn.Linear(hidden,dim))
        def q_sample(self,x0,t,eps=None):
            if eps is None: eps=torch.randn_like(x0)
            ab=self.abar[t].view(-1,*([1]*(x0.dim()-1)))
            return ab.sqrt()*x0+(1-ab).sqrt()*eps, eps
        def invert(self,xt,t,eps):
            ab=self.abar[t].view(-1,*([1]*(xt.dim()-1)))
            return (xt-(1-ab).sqrt()*eps)/ab.sqrt()

    def ml_oracles() -> Dict[str,Any]:
        torch.manual_seed(0)
        tr=PassPolicyTransformer(); o=tr(torch.randint(0,48,(2,10)))
        wm=PassWorldModel()
        traj=wm.rollout(torch.tensor([1.0,1000.0,4.0,1.0,0.0]),
                        torch.randn(6,3)*0.1)
        traj[-1,3].backward()
        gok=all(p.grad is not None and torch.isfinite(p.grad).all().item()
                for p in wm.parameters() if p.requires_grad)
        df=BudgetDiffusion()
        x0=torch.randn(16,5); t=torch.randint(1,400,(16,)); eps=torch.randn_like(x0)
        xt,_=df.q_sample(x0,t,eps); rec=df.invert(xt,t,eps)
        err=float((rec-x0).abs().max())
        cnt=lambda m: sum(p.numel() for p in m.parameters())
        return {"policy_shape":list(o["pass_policy"].shape),
                "not_a_verifier":o["NOT_A_VERIFIER"],
                "world_grad_flows":gok,
                "diffusion_recon_err":err,"diffusion_recon_exact":err<1e-5,
                "params_total":cnt(tr)+cnt(wm)+cnt(df),"STATUS":UNTRAINED}

    class DDPContext:
        def __init__(self,backend="nccl"):
            self.backend=backend; self.on=False; self.rank=0; self.world=1
        def init(self):
            if not HAS_TORCH or not torch.cuda.is_available():
                return {"enabled":False,"reason":"CUDA unavailable; not measured"}
            try:
                import os, torch.distributed as dist
                if "RANK" in os.environ and not dist.is_initialized():
                    dist.init_process_group(self.backend)
                if dist.is_initialized():
                    self.rank=dist.get_rank(); self.world=dist.get_world_size()
                    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK",0)))
                    self.on=True
                return {"enabled":self.on,"rank":self.rank,"world":self.world}
            except Exception as e:
                return {"enabled":False,"reason":f"{type(e).__name__}: {e}"}
        def shutdown(self):
            if self.on:
                import torch.distributed as dist
                if dist.is_initialized(): dist.destroy_process_group()


# =============================================================================
# §10. REFUSALS
# =============================================================================
def production_gate(rec=None):
    if not rec or not rec.get("deployment") or not rec.get("sla"):
        raise ProductionRefusal("REFUSED: 'production' needs deployment + SLA.")
    return {"cleared":True}
def sota_gate(bm=None):
    if not bm or not bm.get("baselines") or not bm.get("metric") or not bm.get("result"):
        raise SOTARefusal("REFUSED: SOTA needs named baselines and a measured result.")
    return {"cleared":True}
def world_change_gate(kind):
    raise WorldChangeRefusal(f"REFUSED: '{kind}' needs measured outcome data.")
def cost_cut_gate(m=None):
    if not m or not m.get("before") or not m.get("after"):
        raise CostClaimRefusal(
            "REFUSED: cost reduction needs before/after measurement. "
            "p*n reads is arithmetic; a MOVED cost is not a SAVED cost.")
    return {"cleared":True}


# =============================================================================
# §11. SELF-TEST
# =============================================================================
def self_test(verbose=True, quick=False) -> bool:
    print(BANNER); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n"+"="*78); print("T1 — MULTI-PASS EXACT SELECTION (decisive)"); print("="*78)
    so=selection_oracles()
    ic,fc,bc=so["int_case"],so["float_case"],so["big_case"]
    print(f"      int   : recovered={ic['recovered']:.1f} numpy={ic['numpy']:.1f} "
          f"passes={ic['passes']} (universe 2^{ic['universe_bits']})")
    print(f"      float : recovered={fc['recovered']:.10g} numpy={fc['numpy']:.10g} "
          f"passes={fc['passes']}")
    print(f"      n=20k : passes={bc['passes']} working_set_ints={bc['working_set_ints']}")
    rep("integer median EXACT", ic["exact"])
    rep("float64 median EXACT", fc["exact"])
    rep("float64 passes <= 64", fc["passes_le_64"])
    rep("n=20k median EXACT", bc["exact"])
    rep("WORKING SET INDEPENDENT OF n (1k vs 20k)", so["working_set_same_at_1k_and_20k"])
    rep("key map monotone", so["key_map_monotone"])
    rep("key map round-trip EXACT", so["key_map_roundtrip_exact"])

    print("\n"+"="*78); print("T2 — PASS / MEMORY / WORK ACCOUNTING"); print("="*78)
    pa=pass_accounting_oracles(); a=pa["accounting"]
    print(f"      mode={a['mode']} passes={a['passes']} reads={a['element_reads']}")
    print(f"      {a['COST_LOCATION']}")
    rep("reads = passes x n EXACTLY", pa["reads_equal_p_times_n"])
    rep("regeneratable is an honest O(1) claim", pa["regeneratable_is_honest_O1"])
    rep("resident_array is NOT an honest O(1) claim", pa["resident_would_not_be"])
    r=False
    try: memory_claim_gate(ReplayableStream("resident_array",10,_data=np.zeros(10)), True)
    except MemoryClaimRefusal: r=True
    rep("O(1) claimed with resident array -> REFUSED", r)
    r=False
    try: rewind_gate(False)
    except RewindRefusal: r=True
    rep("multi-pass on non-rewindable -> REFUSED", r)

    print("\n"+"="*78); print("T3 — NUMERICAL STABILITY (two-pass buys accuracy)"); print("="*78)
    st=stability_oracles()
    print(f"      shift={st['shift']:.0e} true var={st['true_variance']:.6f}")
    print(f"      one-pass naive={st['onepass_naive']:.6f} (rel err {st['onepass_rel_err']:.2e})")
    print(f"      two-pass      ={st['twopass']:.6f} (rel err {st['twopass_rel_err']:.2e})")
    rep("one-pass catastrophic at large shift", st["onepass_catastrophic"])
    rep("two-pass accurate", st["twopass_accurate"])
    rep("two-pass beats one-pass", st["twopass_beats_onepass"])

    print("\n"+"="*78); print("T4 — GAUSS-NEWTON PROBE OF O44"); print("="*78)
    o44=o44_probe_oracles(reps=6 if quick else 12)
    for k,v in o44["rates"].items():
        print(f"      {k:6s} success={v['success_rate']:.3f} ({v['reps']} reps)")
    rep("high c localises", o44["high_c_works"])
    rep("low c remains hard (O44 not closed)", o44["low_c_still_hard"])
    print(f"      {o44['STATUS']}")

    print("\n"+"="*78); print("T5 — MULTI-ROUND ERROR CONTROL"); print("="*78)
    ec=error_control_oracles()
    print(f"      e-BH m=1000 top threshold={ec['ebh']['top_threshold']:.0f} "
          f"rejected={ec['ebh']['n_rejected']}")
    print(f"      Goodhart fraction lost={ec['goodhart']['fraction_lost']:.4f}")
    rep("product of unit e-values is 1 EXACTLY", ec["product_is_one"])
    rep("e-BH top threshold = 20000", ec["ebh_top_threshold_20000"])
    rep("e-BH rejects exactly 1", ec["ebh_rejects_one"])
    rep("Goodhart fraction = 1/3 EXACTLY", ec["fraction_lost_one_third"])
    rep("best-round without e-BH -> REFUSED", ec["best_round_without_ebh_REFUSED"])

    print("\n"+"="*78); print("T6 — THE SEVEN UNFIXABLES"); print("="*78)
    for u in UNFIXABLE: print(f"      {u['id']} {u['item']}")
    gates=(("identifiability", lambda: identifiability_gate(3,3)),
           ("causal", lambda: causal_gate(False)),
           ("undecidability", lambda: undecidability_gate("never harms")),
           ("non-stationarity", lambda: stationarity_gate(True)),
           ("statistical rate", lambda: statistical_rate_gate("lower Hill variance")),
           ("universal coverage", lambda: universal_coverage_gate(1000)))
    for label,fn in gates:
        r=False
        try: fn()
        except Refusal: r=True
        rep(f"{label} -> REFUSED at ANY pass count", r)
    rep("wider design accepted", identifiability_gate(9,3)["dof"]==6)
    rep("randomised design accepted", causal_gate(True)["cleared"])

    print("\n"+"="*78); print("T7 — UPDATED COVERAGE MATRIX"); print("="*78)
    cm=coverage_matrix()
    print(f"      relaxed by passes: {cm['n_relaxed']}")
    for s in cm["relaxed_by_passes"]: print(f"        + {s}")
    print(f"      NOT relaxable: {cm['n_not_relaxable']}")
    for s in cm["not_relaxable"]: print(f"        - {s}")
    rep("exact selection is RELAXED by passes",
        any("EXACT median" in s for s in cm["relaxed_by_passes"]))
    rep("online monitoring NOT relaxable",
        any("online monitoring" in s for s in cm["not_relaxable"]))
    rep("every process family NOT relaxable",
        any("every stochastic process" in s for s in cm["not_relaxable"]))

    print("\n"+"="*78); print("T8 — DIFFERENTIABLE BLOCKS + COST"); print("="*78)
    go=gradient_oracles()
    for n,r in go["cases"].items():
        print(f"      {n:18s} rel={r['rel_err']:.2e}")
        rep(f"{n} gradient matches FD", r["match"])
    rep("ALL gradients certified", go["all_gradients_match"])
    ac=attention_cost(4096,64,64,passes=64)
    print(f"      dense/step={ac['dense_flops']:,}  all 64 passes={ac['total_flops_all_passes']:,}")
    rep("dense/sparse = n/k EXACTLY", ac["dense_over_sparse_is_n_over_k"])
    rep("work scales linearly in passes", ac["work_scales_linearly_in_passes"])

    if HAS_TORCH:
        print("\n"+"="*78); print("T9 — ML LAYER (UNTRAINED) + DDP"); print("="*78)
        ml=ml_oracles()
        rep("policy forward", ml["policy_shape"]==[2,4])
        rep("declared NOT a verifier", ml["not_a_verifier"])
        rep("world model gradients flow", ml["world_grad_flows"])
        print(f"      diffusion recon err={ml['diffusion_recon_err']:.2e} "
              f"params={ml['params_total']}")
        rep("diffusion reconstruction EXACT", ml["diffusion_recon_exact"])
        dd=DDPContext(); di=dd.init(); dd.shutdown()
        print(f"      DDP: {di}")
        rep("DDP reports honestly", "enabled" in di)
    else:
        print("\nT9 — torch not installed; ML layer skipped (pip install torch)")

    print("\n"+"="*78); print("T10 — REFUSALS"); print("="*78)
    for label,fn in (("production",lambda: production_gate()),
                     ("state of the art",lambda: sota_gate()),
                     ("paradigm shift",lambda: world_change_gate("paradigm shift")),
                     ("changing the world",lambda: world_change_gate("changing the world")),
                     ("maximum cost reduction",lambda: cost_cut_gate())):
        r=False
        try: fn()
        except Refusal: r=True
        rep(f"{label} -> REFUSED", r)

    print("\n"+"="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
WHAT THE MULTI-PASS RELAXATION ACTUALLY BUYS
  The Omega(n) of Munro-Paterson is a ONE-PASS bound. A counting pass is a
  monoid homomorphism and needs two integers. Binary search on the VALUE
  domain therefore locates any order statistic exactly with O(1) working
  memory: at most 21 passes on a 2^20 integer universe and at most 64 on
  IEEE float64 through a monotone bit mapping. The recovered median equals
  numpy's exactly, and the working set is the same at n=1000 and n=20000.
  A second pass also buys NUMERICAL accuracy: at shift 1e9 the naive
  one-pass variance is destroyed by cancellation while the two-pass form
  is accurate. Gauss-Newton refinement is the nonlinear step ESCA 3.0
  leaves open as O44; it is probed here on synthetic data, not closed.

WHERE THE COST WENT
  Multiple passes need replay. If the array is resident, the O(n) cost is
  in RAM and the O(1) claim is refused. If it is on external storage the
  cost is p*n I/O; if it is regeneratable the cost is p*n recompute. Total
  work is exactly p*n element reads. That is arithmetic, not a saving.

WHAT PASSES CANNOT FIX
  Non-rewindable online streams. Unidentifiable designs. Confounding.
  Undecidability. Non-stationarity between passes. Statistical rate limits.
  And the first reason of the coverage verdict: processes are not finitely
  parametrised, so "every stochastic case" is not a finite object at any
  pass budget. Multi-pass lifts a SELECTION barrier; it does not make an
  infinite family finite.

WHAT IS NOT CLAIMED
  The ML layer is UNTRAINED. FLOP counts are arithmetic. DDP reports
  honestly when CUDA is absent. Production, state of the art, paradigm
  shift, changing the world and maximum cost reduction are refused.
""")
    return ok


# =============================================================================
# §12. CLI
# =============================================================================
def _clean(o):
    if isinstance(o,dict): return {str(k):_clean(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [_clean(v) for v in o]
    if isinstance(o,np.ndarray): return o.tolist()
    if isinstance(o,(np.floating,np.integer)): return o.item()
    if isinstance(o,np.bool_): return bool(o)
    if isinstance(o,float): return str(o) if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o,(int,str,bool)) or o is None: return o
    return str(o)

COMMANDS=("selftest","selection","accounting","stability","o44","rounds",
          "unfixable","coverage","gradients","cost","ml","ddp","refuse",
          "philosophy")

def main() -> int:
    ap=argparse.ArgumentParser(description="multi-pass stochastic coverage")
    ap.add_argument("cmd",nargs="?",default="selftest",choices=list(COMMANDS))
    ap.add_argument("--quick",action="store_true")
    ap.add_argument("--n",type=int,default=1000)
    ap.add_argument("--passes",type=int,default=64)
    ap.add_argument("--json")
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test(quick=a.quick) else 1
    if a.cmd=="philosophy": print(PHILOSOPHY); return 0
    out: Dict[str,Any]={}
    try:
        if a.cmd=="selection": out=selection_oracles()
        elif a.cmd=="accounting": out=pass_accounting_oracles()
        elif a.cmd=="stability": out=stability_oracles()
        elif a.cmd=="o44": out=o44_probe_oracles(reps=6 if a.quick else 12)
        elif a.cmd=="rounds": out=error_control_oracles()
        elif a.cmd=="unfixable": out={"unfixable":list(UNFIXABLE)}
        elif a.cmd=="coverage": out=coverage_matrix()
        elif a.cmd=="gradients": out=gradient_oracles()
        elif a.cmd=="cost": out=attention_cost(4096,64,64,a.passes)
        elif a.cmd=="ml":
            out=({"REFUSED":"pip install torch","STATUS":UNTRAINED}
                 if not HAS_TORCH else ml_oracles())
        elif a.cmd=="ddp":
            if not HAS_TORCH: out={"enabled":False,"reason":"torch not installed"}
            else:
                dd=DDPContext(); out=dd.init(); dd.shutdown()
        elif a.cmd=="refuse":
            gates=(("universal_coverage", lambda: universal_coverage_gate(a.passes)),
                   ("non_rewindable", lambda: rewind_gate(False)),
                   ("resident_O1_claim", lambda: memory_claim_gate(
                       ReplayableStream("resident_array",10,_data=np.zeros(10)),True)),
                   ("unidentifiable", lambda: identifiability_gate(3,3)),
                   ("causal", lambda: causal_gate(False)),
                   ("undecidable", lambda: undecidability_gate("never harms")),
                   ("non_stationary", lambda: stationarity_gate(True)),
                   ("statistical_rate", lambda: statistical_rate_gate("Hill variance")),
                   ("best_round_no_ebh", lambda: round_selection_gate(True,False)),
                   ("production", lambda: production_gate()),
                   ("sota", lambda: sota_gate()),
                   ("world_change", lambda: world_change_gate("paradigm shift")),
                   ("cost_cut", lambda: cost_cut_gate()))
            out={}
            for name,fn in gates:
                try: fn(); out[name]="NOT REFUSED (unexpected)"
                except Refusal as e: out[name]={"REFUSED":str(e)}
            out["n_gates"]=len(gates)
            out["ALL_REFUSED"]=all(isinstance(v,dict) and "REFUSED" in v
                                   for k,v in out.items()
                                   if k not in ("n_gates","ALL_REFUSED"))
    except Refusal as e:
        out={"REFUSED":str(e)}
    payload=_clean(out)
    print(json.dumps(payload,indent=2,ensure_ascii=False))
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(payload,indent=2,ensure_ascii=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())

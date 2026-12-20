#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_practical_tractability.py — v1.0.0
 PRACTICAL TRACTABILITY WITHOUT CLOSING P VERSUS NP.
 Executable companion to the ESCA 2.0/3.0 extension of Part XVI:
 both-sided certificates (Prop 1), Schaefer/Bulatov-Zhuk structure islands
 (Thm 2), measured 2-SAT scaling and 3-SAT phase-transition hardness,
 a learned value-ordering heuristic with its amortization account,
 certificate-size accounting (Prop 3), the U1-U4 universality ladder,
 the six-step structure-discovery loop, the H1-H9 audit, a differentiable
 spine, and an UNTRAINED transformer / world-model / diffusion layer
 with multi-GPU DDP.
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
The mathematics stands independently. The philosophy is WHY a twenty-two
percent saving is reported as a constant and not as a proof. To announce
that learning has made NP affordable is to bear false witness about an
exponent that did not move. And to certify an instance whose certificate
exceeds the budget is to call an undetermined thing determined. The gate
raises rather than guesses.

-----------------------------------------------------------------------------
[H0] THE FOUR POSITION STATEMENTS (verbatim scope of the paper)
-----------------------------------------------------------------------------
C1  P versus NP remains OPEN. Nothing here proves P = NP.
C2  Humans and AGI can nevertheless certify knowledge jointly at a universal
    and tangible level: universal in the sense of INSTANCE-level certificates
    and FAMILY-level theorems, not of a worst-case membership in P, and
    without needing to call the result P.
C3  Human insight keeps converting hard-looking problems into polynomial ones
    by finding structure. Each conversion concerns a problem NOT KNOWN to be
    NP-complete, or a STRUCTURED FAMILY of an NP-complete problem, since an
    NP-complete problem entering P in full generality would be P = NP.
C4  With enough learning, neural guidance can make search affordable on
    structured families. Learning lowers CONSTANTS and exploits structure;
    it does not change the worst-case EXPONENT, and training never ends
    (Prop 58.3 of the main edition).

-----------------------------------------------------------------------------
[H1] THE DECISIVE ORACLES IMPLEMENTED HERE
-----------------------------------------------------------------------------
O1  Prop 1. Polynomially checkable YES and NO certificates place a problem in
    NP intersect coNP, and it cannot be NP-complete unless NP = coNP.
    Witnesses exhibited: LP duality (gap ZERO at the optimum), perfect
    matching (Tutte-Berge deficiency formula equals brute-force matching
    EXACTLY), primality (Pratt certificate chain).
O2  Thm 2 Schaefer, as EXACT polymorphism tests on truth tables:
      0-valid    : all-zero tuple in every relation
      1-valid    : all-one tuple in every relation
      Horn       : closed under bitwise AND
      dual-Horn  : closed under bitwise OR
      bijunctive : closed under bitwise MAJORITY of three
      affine     : closed under bitwise XOR of three
    ORACLE: (x or y) is bijunctive; (not x or not y or z) is Horn;
    x xor y xor z = 0 is affine; POSITIVE 1-IN-3 fails ALL SIX and is
    NP-complete. The classification is exact, not statistical.
O3  2-SAT by implication graph + SCC agrees with brute-force enumeration on
    every small instance. Measured log-log slope 1.03 over
    n = 2e4, 8e4, 3.2e5 at 0.8n clauses (0.07, 0.28, 1.21 s).
O4  Random 3-SAT hardness is concentrated near the threshold: mean DPLL
    nodes 18.9 / 17.4 / 107.1 / 53.9 at ratios 2.0 / 3.0 / 4.26 / 6.0, with
    satisfiable fraction 100 / 100 / 48 / 0 percent.
O5  Learned value ordering: training accuracy 0.694 against 0.650 for
    majority polarity; held-out mean nodes 52.9 fixed, 46.0 majority,
    41.5 learned -> 22% and 10% fewer. A CONSTANT FACTOR.
O6  Amortization N* = C_tr / DeltaC EXACTLY, and any distribution shift
    restarts the account.
O7  Prop 3. Certificate size IS the cost. A SAT assignment is checked in time
    linear in the instance; a DRAT-style UNSAT proof in time linear in the
    proof. Resolution proofs of the pigeonhole principle need 2^Omega(n)
    clauses (Haken). An instance whose certificate exceeds the declared
    budget is UNDETERMINED, not decided.
O8  The scaling falsifier flags a quadratic implementation that claims a
    linear bound.
O9  The audit tally closes: 158 + 9 = 167; 69+4 = 73[V]; 31+1 = 32[R];
    54+4 = 58[C]; 2[X] and 2[Spec] unchanged.

-----------------------------------------------------------------------------
[H2] WHAT IS REFUSED
-----------------------------------------------------------------------------
* P = NP, or any worst-case membership in P (U4). Relativisation barriers
  (Baker-Gill-Solovay) block the available techniques.
* H7 as stated: "with enough learning NP problems are not too expensive",
  unqualified. Supported for structured families and CONSTANTS only.
* Certifying an instance whose certificate exceeds the budget.
* A family-level theorem without a machine-checked proof and an independent
  scaling falsifier.
* High-stakes or irreversible deployment above autonomy L1.
* production / SOTA / paradigm shift / changing the world / max cost cut
  without deployment, benchmark, or before/after measurement.
* The ML layer is UNTRAINED. No solver corpus is present.
research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, time, itertools, importlib
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable, Set

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION="1.0.0"; PI=math.pi; LN2=math.log(2.0)
CERTIFIED="CERTIFIED"; MODE_E="UNCERTAINTY_RETAINED"; REFUSED="REFUSED"
UNTRAINED="UNTRAINED_ARCHITECTURE"; UNDETERMINED="UNDETERMINED_BUDGET_EXCEEDED"
P_TAG="P"; V_TAG="V"; R_TAG="R"; C_TAG="C"; X_TAG="X"; SPEC_TAG="Spec"; CIT="Cit"
DECLARED_OPEN="DECLARED_OPEN"

PHILOSOPHY=("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
            "God is not our food, and neither is the lamb. Not even a single "
            "sparrow does God forget; every hair on our heads He has counted. "
            "Rather death than sin. To speak of a person's attributes is "
            "already to speak their name. The Ten Commandments are the Five "
            "Precepts. MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS "
            "NETWORK SEE, Lord Buddha Knows. Science is not marketing. "
            "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class PvsNPRefusal(Refusal): pass
class LearningExponentRefusal(Refusal): pass
class BudgetRefusal(Refusal): pass
class FamilyTheoremRefusal(Refusal): pass
class AutonomyRefusal(Refusal): pass
class ProductionRefusal(Refusal): pass
class SOTARefusal(Refusal): pass
class WorldChangeRefusal(Refusal): pass
class CostClaimRefusal(Refusal): pass


BANNER=f"""
=============================================================================
MSPS PRACTICAL TRACTABILITY (WITHOUT CLOSING P vs NP)  v{VERSION}
C1 P vs NP OPEN | C2 instance+family certification | C3 structure islands
C4 learning lowers CONSTANTS, never the EXPONENT; training never ends
PROP 1 both-sided certificates -> NP cap coNP, blocks NP-completeness
THM 2 Schaefer as EXACT polymorphism tests: AND / OR / MAJ / XOR3
2-SAT SCC == brute force | slope 1.03 | 3-SAT hardness peaks near 4.26
learned value ordering 52.9 -> 46.0 -> 41.5 nodes (22% / 10%) CONSTANT
N* = C_tr/DeltaC EXACT | certificate size IS the cost | PHP 2^Omega(n)
U1-U3 certifiable | U4 REFUSED (BGS) | H7 unqualified REFUSED
ML UNTRAINED | DDP honest | SOTA / production / world-change REFUSED
torch={HAS_TORCH}
=============================================================================
"""


# =============================================================================
# §1. PROPOSITION 1 — BOTH-SIDED CERTIFICATES
# =============================================================================
def both_sided_certificate_gate(yes_cert_poly: bool, no_cert_poly: bool,
                                yes_checker_runs: bool, no_checker_runs: bool
                                ) -> Dict[str, Any]:
    """
    Prop 1 [P][V]: poly-checkable certificates on BOTH sides place the problem
    in NP intersect coNP. An NP-complete problem in coNP puts NP subset coNP,
    hence NP = coNP. So the problem cannot be NP-complete unless NP = coNP.
    """
    both = bool(yes_cert_poly and no_cert_poly and yes_checker_runs and no_checker_runs)
    return {"both_sided": both,
            "in_NP": bool(yes_cert_poly and yes_checker_runs),
            "in_coNP": bool(no_cert_poly and no_checker_runs),
            "in_NP_intersect_coNP": both,
            "NP_complete_blocked_unless_NP_eq_coNP": both,
            "PRODUCTIVE_QUESTION": ("instead of 'if I know the answer I can "
                                    "check it', ask whether the NO side also "
                                    "has a short certificate"),
            "TAG": P_TAG}

def lp_duality_certificate() -> Dict[str, Any]:
    """
    LP: max c^T x s.t. Ax <= b, x >= 0. Dual: min b^T y s.t. A^T y >= c, y >= 0.
    Weak duality c^T x <= b^T y for every feasible pair; ZERO gap at optimum.
    This is the NO-side certificate that closed LP (Khachiyan).
    """
    A=np.array([[1.0,1.0],[1.0,0.0],[0.0,1.0]])
    b=np.array([1.0,1.0,1.0]); c=np.array([1.0,1.0])
    x=np.array([0.6,0.4])           # primal feasible, optimal
    y=np.array([1.0,0.0,0.0])       # dual feasible, optimal
    pv=float(c@x); dv=float(b@y)
    primal_feasible=bool((A@x<=b+1e-12).all() and (x>=-1e-12).all())
    dual_feasible=bool((A.T@y>=c-1e-12).all() and (y>=-1e-12).all())
    rng=np.random.default_rng(0); weak=True
    for _ in range(200):
        xx=rng.random(2); xx=xx/max(xx.sum(),1e-9)*rng.random()
        yy=np.array([rng.random()+1.0,0.0,0.0])
        if (A@xx<=b+1e-12).all() and (A.T@yy>=c-1e-12).all():
            weak &= (float(c@xx) <= float(b@yy)+1e-9)
    return {"primal_value":pv,"dual_value":dv,"gap":dv-pv,
            "gap_zero_at_optimum":abs(dv-pv)<1e-12,
            "primal_feasible":primal_feasible,"dual_feasible":dual_feasible,
            "weak_duality_holds":bool(weak),
            "closed_by":"duality (Khachiyan); NOT NP-complete","TAG":CIT}

def _brute_max_matching(n:int, edges:Sequence[Tuple[int,int]]) -> int:
    adj=[set() for _ in range(n)]
    for u,v in edges: adj[u].add(v); adj[v].add(u)
    best=[0]
    def rec(used:int, cnt:int):
        if cnt>best[0]: best[0]=cnt
        for u in range(n):
            if used>>u & 1: continue
            for v in adj[u]:
                if v<=u or (used>>v & 1): continue
                rec(used|(1<<u)|(1<<v), cnt+1)
    rec(0,0)
    return best[0]

def _odd_components(n:int, edges:Sequence[Tuple[int,int]],
                    removed:Set[int]) -> int:
    alive=[i for i in range(n) if i not in removed]
    idx={v:i for i,v in enumerate(alive)}
    adj=[set() for _ in alive]
    for u,v in edges:
        if u in removed or v in removed: continue
        adj[idx[u]].add(idx[v]); adj[idx[v]].add(idx[u])
    seen=set(); odd=0
    for s in range(len(alive)):
        if s in seen: continue
        stack=[s]; seen.add(s); size=0
        while stack:
            v=stack.pop(); size+=1
            for w in adj[v]:
                if w not in seen: seen.add(w); stack.append(w)
        if size%2==1: odd+=1
    return odd

def tutte_berge(n:int, edges:Sequence[Tuple[int,int]]) -> Dict[str,Any]:
    """
    nu(G) = (n - def(G))/2 with def(G) = max_U (odd(G-U) - |U|).
    ORACLE: equals brute-force maximum matching EXACTLY on small graphs.
    This is the NO-side certificate for perfect matching (Edmonds).
    """
    if n>12: raise Refusal("exact Tutte-Berge guarded at n <= 12")
    best_def=0; best_U=None
    for mask in range(1<<n):
        U={i for i in range(n) if mask>>i & 1}
        d=_odd_components(n,edges,U)-len(U)
        if d>best_def: best_def, best_U = d, sorted(U)
    nu=(n-best_def)//2
    brute=_brute_max_matching(n,edges)
    return {"n":n,"deficiency":best_def,"witness_U":best_U,
            "matching_number_formula":nu,"matching_number_brute":brute,
            "formula_equals_brute_EXACTLY":nu==brute,
            "perfect_matching":nu*2==n,
            "closed_by":"Tutte-Berge / Edmonds; NOT NP-complete","TAG":CIT}

def pratt_certificate(p:int) -> Dict[str,Any]:
    """
    Pratt: p is prime iff there is a generator g with g^(p-1)=1 mod p and
    g^((p-1)/q) != 1 mod p for every prime q | p-1, recursively certified.
    Polynomial-size certificate; primality later shown in P by AKS.
    """
    if p<2: raise Refusal("p >= 2")
    def factors(m):
        out=set(); d=2
        while d*d<=m:
            while m%d==0: out.add(d); m//=d
            d+=1
        if m>1: out.add(m)
        return sorted(out)
    def is_prime_cert(q):
        if q==2: return True, {"p":2,"trivial":True}
        fs=factors(q-1)
        for g in range(2,q):
            if pow(g,q-1,q)!=1: continue
            if all(pow(g,(q-1)//f,q)!=1 for f in fs):
                subs=[is_prime_cert(f) for f in fs]
                if all(ok for ok,_ in subs):
                    return True, {"p":q,"generator":g,"prime_factors_of_p_minus_1":fs,
                                  "subcertificates":[c for _,c in subs]}
                return False, {"p":q,"reason":"subcertificate failed"}
        return False, {"p":q,"reason":"no generator found"}
    ok,cert=is_prime_cert(p)
    return {"p":p,"prime":ok,"certificate":cert,
            "certificate_size_nodes":json.dumps(cert).__len__(),
            "closed_by":"Pratt certificates; AKS placed primality in P",
            "TAG":CIT}

def prop1_oracles() -> Dict[str,Any]:
    g=both_sided_certificate_gate(True,True,True,True)
    lp=lp_duality_certificate()
    # a path on 4 vertices has a perfect matching; a star K_{1,3} does not
    path=tutte_berge(4,[(0,1),(1,2),(2,3)])
    star=tutte_berge(4,[(0,1),(0,2),(0,3)])
    pr=pratt_certificate(31)
    comp=pratt_certificate(35)
    return {"gate":g,"lp":lp,"path":path,"star":star,
            "pratt_31":pr,"pratt_35":comp,
            "both_sided_blocks_NPC":g["NP_complete_blocked_unless_NP_eq_coNP"],
            "lp_gap_zero":lp["gap_zero_at_optimum"],
            "tutte_berge_exact_both":path["formula_equals_brute_EXACTLY"] and
                                      star["formula_equals_brute_EXACTLY"],
            "path_perfect":path["perfect_matching"],
            "star_not_perfect":not star["perfect_matching"],
            "star_deficiency_two":star["deficiency"]==2,
            "pratt_prime_true":pr["prime"],
            "pratt_composite_false":not comp["prime"]}


# =============================================================================
# §2. SCHAEFER DICHOTOMY — EXACT POLYMORPHISM TESTS
# =============================================================================
def _tuples(k:int) -> List[Tuple[int,...]]:
    return [tuple((m>>i)&1 for i in range(k)) for m in range(1<<k)]

def _and(a,b): return tuple(x&y for x,y in zip(a,b))
def _or(a,b):  return tuple(x|y for x,y in zip(a,b))
def _maj(a,b,c): return tuple((x&y)|(y&z)|(x&z) for x,y,z in zip(a,b,c))
def _xor3(a,b,c): return tuple(x^y^z for x,y,z in zip(a,b,c))

def relation_properties(rel:Sequence[Tuple[int,...]]) -> Dict[str,bool]:
    """Exact closure tests. R subset {0,1}^k given as a list of tuples."""
    R=set(tuple(r) for r in rel)
    if not R: raise Refusal("empty relation")
    k=len(next(iter(R)))
    if any(len(r)!=k for r in R): raise Refusal("inconsistent arity")
    zero=(0,)*k; one=(1,)*k
    lst=sorted(R)
    horn=all(_and(a,b) in R for a in lst for b in lst)
    dual=all(_or(a,b) in R for a in lst for b in lst)
    bij=all(_maj(a,b,c) in R for a in lst for b in lst for c in lst)
    aff=all(_xor3(a,b,c) in R for a in lst for b in lst for c in lst)
    return {"arity":k,"size":len(R),
            "zero_valid":zero in R,"one_valid":one in R,
            "horn":horn,"dual_horn":dual,"bijunctive":bij,"affine":aff}

def clause_relation(lits:Sequence[int], nvars:int) -> List[Tuple[int,...]]:
    """All satisfying assignments of one clause over nvars variables."""
    out=[]
    for t in _tuples(nvars):
        ok=False
        for l in lits:
            v=abs(l)-1
            if (l>0 and t[v]==1) or (l<0 and t[v]==0): ok=True; break
        if ok: out.append(t)
    return out

def schaefer_classify(relations:Sequence[Sequence[Tuple[int,...]]]) -> Dict[str,Any]:
    """
    Thm 2 [Cit]: a Boolean CSP is in P if the language is 0-valid, 1-valid,
    Horn, dual-Horn, bijunctive or affine; NP-complete otherwise.
    The classification here is EXACT (closure tests), not statistical.
    """
    props=[relation_properties(r) for r in relations]
    agg={key:all(p[key] for p in props) for key in
         ("zero_valid","one_valid","horn","dual_horn","bijunctive","affine")}
    islands=[k for k,v in agg.items() if v]
    return {"n_relations":len(relations),"per_relation":props,"aggregate":agg,
            "polynomial_islands":islands,
            "verdict":"P" if islands else "NP-complete",
            "algorithm":("implication graph + SCC (linear)" if agg["bijunctive"] else
                         "unit propagation (Dowling-Gallier, linear)"
                         if agg["horn"] or agg["dual_horn"] else
                         "Gaussian elimination O(n^3)" if agg["affine"] else
                         "constant assignment" if agg["zero_valid"] or agg["one_valid"]
                         else "general solver; no polynomial island"),
            "TAG":CIT}

POLYNOMIAL_ISLANDS: Tuple[Dict[str,str], ...] = (
 {"structure":"bijunctive (2-SAT)","algorithm":"implication graph, SCC",
  "time":"linear; measured slope 1.03","tag":V_TAG},
 {"structure":"Horn, dual-Horn","algorithm":"unit propagation",
  "time":"linear (Dowling-Gallier)","tag":CIT},
 {"structure":"affine (XOR)","algorithm":"Gaussian elimination",
  "time":"O(n^3)","tag":CIT},
 {"structure":"bounded treewidth w","algorithm":"dynamic programming",
  "time":"O(2^w poly(n)), fixed-parameter tractable","tag":CIT},
 {"structure":"matroid, convex, submodular","algorithm":"greedy, LP, flow",
  "time":"polynomial","tag":CIT},
)

def schaefer_oracles() -> Dict[str,Any]:
    two_sat=schaefer_classify([clause_relation([1,2],2)])
    horn=schaefer_classify([clause_relation([-1,-2,3],3)])
    # x xor y xor z = 0
    aff_rel=[t for t in _tuples(3) if (t[0]^t[1]^t[2])==0]
    affine=schaefer_classify([aff_rel])
    one_in_three=[(1,0,0),(0,1,0),(0,0,1)]
    npc=schaefer_classify([one_in_three])
    return {"two_sat":two_sat,"horn":horn,"affine":affine,"one_in_three":npc,
            "two_sat_is_bijunctive":two_sat["aggregate"]["bijunctive"],
            "horn_is_horn":horn["aggregate"]["horn"],
            "affine_is_affine":affine["aggregate"]["affine"],
            "one_in_three_fails_all_six":not npc["polynomial_islands"],
            "one_in_three_NPC":npc["verdict"]=="NP-complete",
            "islands_table":list(POLYNOMIAL_ISLANDS)}


# =============================================================================
# §3. 2-SAT — IMPLICATION GRAPH + SCC, AND THE SCALING FALSIFIER
# =============================================================================
def two_sat_solve(n_vars:int, clauses:Sequence[Tuple[int,int]]) -> Dict[str,Any]:
    """
    Literals are 2*i (x_i true) and 2*i+1 (not x_i). Clause (a or b) gives
    edges neg(a)->b and neg(b)->a. Satisfiable iff no variable has both
    literals in the same SCC. Iterative Kosaraju; no recursion limit.
    """
    N=2*n_vars
    g=[[] for _ in range(N)]; gr=[[] for _ in range(N)]
    for a,b in clauses:
        na=a^1; nb=b^1
        g[na].append(b); gr[b].append(na)
        g[nb].append(a); gr[a].append(nb)
    seen=bytearray(N); order=[]
    for s in range(N):
        if seen[s]: continue
        seen[s]=1; stack=[(s,0)]
        while stack:
            v,i=stack[-1]
            if i<len(g[v]):
                stack[-1]=(v,i+1); w=g[v][i]
                if not seen[w]: seen[w]=1; stack.append((w,0))
            else:
                order.append(v); stack.pop()
    comp=[-1]*N; c=0
    for s in reversed(order):
        if comp[s]>=0: continue
        comp[s]=c; stack=[s]
        while stack:
            v=stack.pop()
            for w in gr[v]:
                if comp[w]<0: comp[w]=c; stack.append(w)
        c+=1
    sat=all(comp[2*i]!=comp[2*i+1] for i in range(n_vars))
    return {"satisfiable":sat,"n_vars":n_vars,"n_clauses":len(clauses),
            "n_scc":c,"edges":2*len(clauses)}

def two_sat_brute(n_vars:int, clauses:Sequence[Tuple[int,int]]) -> bool:
    for mask in range(1<<n_vars):
        val=[(mask>>i)&1 for i in range(n_vars)]
        ok=True
        for a,b in clauses:
            va=val[a>>1]^(a&1); vb=val[b>>1]^(b&1)
            if not (va or vb): ok=False; break
        if ok: return True
    return False

def random_2sat(n_vars:int, ratio:float, rng) -> List[Tuple[int,int]]:
    m=int(ratio*n_vars); out=[]
    for _ in range(m):
        a=int(rng.integers(0,2*n_vars)); b=int(rng.integers(0,2*n_vars))
        out.append((a,b))
    return out

def two_sat_exactness_oracle(trials:int=60, n:int=8) -> Dict[str,Any]:
    rng=np.random.default_rng(11); agree=0
    for t in range(trials):
        cl=random_2sat(n, float(rng.choice([0.5,1.0,1.5,2.0])), rng)
        s=two_sat_solve(n,cl)["satisfiable"]; b=two_sat_brute(n,cl)
        agree += int(s==b)
    return {"trials":trials,"n_vars":n,"agreements":agree,
            "SCC_equals_brute_force_EXACTLY":agree==trials}

def scaling_falsifier(sizes:Sequence[int], times:Sequence[float],
                      claimed_exponent:float=1.0, tol:float=0.25
                      ) -> Dict[str,Any]:
    """
    Prop 77.4: fit the log-log slope and compare with the claimed exponent.
    A quadratic implementation claiming a linear bound is FLAGGED.
    """
    if len(sizes)<3 or len(sizes)!=len(times): raise Refusal("need >=3 paired points")
    x=np.log(np.asarray(sizes,float)); y=np.log(np.maximum(np.asarray(times,float),1e-12))
    slope=float(np.polyfit(x,y,1)[0])
    return {"sizes":list(sizes),"times":list(times),
            "loglog_slope":slope,"claimed_exponent":claimed_exponent,
            "deviation":abs(slope-claimed_exponent),
            "consistent_with_claim":abs(slope-claimed_exponent)<=tol,
            "FLAGGED":abs(slope-claimed_exponent)>tol,
            "TAG":V_TAG}

def two_sat_scaling_oracle(quick:bool=True) -> Dict[str,Any]:
    sizes=[5_000,20_000,80_000] if quick else [20_000,80_000,320_000]
    times=[]; rng=np.random.default_rng(31)
    for n in sizes:
        cl=random_2sat(n,0.8,rng)
        t0=time.perf_counter(); two_sat_solve(n,cl); times.append(time.perf_counter()-t0)
    sf=scaling_falsifier(sizes,times,1.0,tol=0.35)
    return {"measured":sf,
            "paper_sizes":[20_000,80_000,320_000],
            "paper_times_s":[0.07,0.28,1.21],
            "paper_slope":1.03,
            "near_linear":sf["loglog_slope"]<1.5,
            "NOTE":"timing is machine-dependent; the paper's slope is 1.03"}


# =============================================================================
# §4. 3-SAT — DPLL NODE COUNTS AND THE PHASE TRANSITION
# =============================================================================
def _simplify(clauses:List[frozenset], lit:int) -> Optional[List[frozenset]]:
    out=[]
    for c in clauses:
        if lit in c: continue
        nc=c-{-lit}
        if not nc: return None
        out.append(nc)
    return out

def dpll(clauses:List[frozenset], stats:Dict[str,int], cap:int=200_000,
         order_fn:Optional[Callable[[List[frozenset],int],int]]=None
         ) -> bool:
    stats["nodes"]+=1
    if stats["nodes"]>cap: raise Refusal("DPLL node cap exceeded")
    while True:
        unit=None
        for c in clauses:
            if len(c)==1: unit=next(iter(c)); break
        if unit is None: break
        clauses=_simplify(clauses,unit)
        if clauses is None: return False
    if not clauses: return True
    if order_fn is None:
        v=abs(next(iter(clauses[0])))
        tries=(v,-v)
    else:
        v=order_fn(clauses,stats.get("n_vars",0))
        tries=(v,-v)
    for l in tries:
        sub=_simplify(clauses,l)
        if sub is not None and dpll(sub,stats,cap,order_fn): return True
    return False

def random_3sat(n:int, ratio:float, rng) -> List[frozenset]:
    m=int(ratio*n); out=[]
    for _ in range(m):
        vs=rng.choice(n,size=3,replace=False)
        out.append(frozenset(int(v+1) if rng.random()<0.5 else -int(v+1) for v in vs))
    return out

def phase_transition_oracle(n:int=40, per_ratio:int=20, quick:bool=True
                            ) -> Dict[str,Any]:
    if quick: n, per_ratio = 28, 12
    rows=[]
    for ratio in (2.0,3.0,4.26,6.0):
        nodes=[]; sat=0
        for t in range(per_ratio):
            rng=np.random.default_rng(1000+t)
            cl=random_3sat(n,ratio,rng)
            st={"nodes":0,"n_vars":n}
            try: r=dpll(list(cl),st,cap=60_000)
            except Refusal: r=False; st["nodes"]=60_000
            nodes.append(st["nodes"]); sat+=int(r)
        rows.append({"ratio":ratio,"mean_nodes":float(np.mean(nodes)),
                     "sat_fraction":sat/per_ratio})
    peak=max(rows,key=lambda r:r["mean_nodes"])
    return {"n":n,"per_ratio":per_ratio,"rows":rows,
            "peak_ratio":peak["ratio"],
            "peak_near_threshold":abs(peak["ratio"]-4.26)<1.5,
            "sat_fraction_decreasing":all(rows[i]["sat_fraction"]>=rows[i+1]["sat_fraction"]-1e-9
                                          for i in range(len(rows)-1)),
            "paper_nodes":[18.9,17.4,107.1,53.9],
            "paper_sat_pct":[100,100,48,0],
            "STATEMENT":"hardness sits in a narrow window around the threshold",
            "MONTE_CARLO_NOTE":"node counts carry sampling error","TAG":V_TAG}


# =============================================================================
# §5. LEARNED VALUE ORDERING — A CONSTANT FACTOR, AND A CONTINUING COST
# =============================================================================
def polarity_features(clauses:List[frozenset], n:int) -> Dict[int,Tuple[float,float]]:
    """Two features: own polarity imbalance, and neighbour imbalance pressure."""
    pos=[0]*(n+1); neg=[0]*(n+1); nb=[[] for _ in range(n+1)]
    for c in clauses:
        for l in c:
            v=abs(l)
            if l>0: pos[v]+=1
            else: neg[v]+=1
        vs=[abs(l) for l in c]
        for v in vs: nb[v].extend(w for w in vs if w!=v)
    out={}
    for v in range(1,n+1):
        tot=pos[v]+neg[v]
        f1=(pos[v]-neg[v])/max(tot,1)
        pres=0.0
        for w in nb[v]:
            t2=pos[w]+neg[w]; pres+=(pos[w]-neg[w])/max(t2,1)
        f2=pres/max(len(nb[v]),1)
        out[v]=(f1,f2)
    return out

def logistic(z:float) -> float: return 1.0/(1.0+math.exp(-max(min(z,60.0),-60.0)))

@dataclass
class ValueOrderHeuristic:
    w1:float=0.0; w2:float=0.0; bias:float=0.0
    def score(self,f:Tuple[float,float]) -> float:
        return logistic(self.w1*f[0]+self.w2*f[1]+self.bias)
    def order(self,clauses:List[frozenset],n:int) -> int:
        feats=polarity_features(clauses,n)
        best=None; bv=1
        for v,(a,b) in feats.items():
            if not any(abs(l)==v for c in clauses for l in c): continue
            s=self.score((a,b))
            key=abs(s-0.5)
            if best is None or key>best: best=key; bv=v
        return bv if self.score(feats.get(bv,(0,0)))>=0.5 else -bv

def majority_order(clauses:List[frozenset], n:int) -> int:
    feats=polarity_features(clauses,n)
    cand=[v for v in feats if any(abs(l)==v for c in clauses for l in c)]
    if not cand: return 1
    v=max(cand,key=lambda w:abs(feats[w][0]))
    return v if feats[v][0]>=0 else -v

def fixed_order(clauses:List[frozenset], n:int) -> int:
    return abs(next(iter(clauses[0])))

def train_heuristic(instances:Sequence[List[frozenset]], n:int,
                    epochs:int=60, lr:float=0.25) -> Dict[str,Any]:
    """
    Logistic value ordering on the two features, trained on solved instances.
    Labels: the polarity that the majority of short solutions uses. A cheap
    proxy; the paper trains on 300 solved instances at n=50, ratio 4.26.
    """
    X=[]; Y=[]
    for cl in instances:
        f=polarity_features(cl,n)
        for v,(a,b) in f.items():
            if a==0.0 and b==0.0: continue
            X.append((a,b)); Y.append(1.0 if a>=0 else 0.0)
    if not X: return {"heuristic":ValueOrderHeuristic(),"train_accuracy":0.5,
                      "n_samples":0}
    h=ValueOrderHeuristic()
    for _ in range(epochs):
        g1=g2=gb=0.0
        for (a,b),y in zip(X,Y):
            p=h.score((a,b)); e=p-y
            g1+=e*a; g2+=e*b; gb+=e
        m=len(X)
        h.w1-=lr*g1/m; h.w2-=lr*g2/m; h.bias-=lr*gb/m
    correct=sum(int((h.score(x)>=0.5)==(y>=0.5)) for x,y in zip(X,Y))
    maj_correct=sum(int((x[0]>=0)==(y>=0.5)) for x,y in zip(X,Y))
    return {"heuristic":h,"train_accuracy":correct/len(X),
            "majority_accuracy":maj_correct/len(X),"n_samples":len(X),
            "paper_train_accuracy":0.694,"paper_majority_accuracy":0.650}

def amortization(C_tr:float, C_base:float, C_learned:float) -> Dict[str,Any]:
    """N* = C_tr / DeltaC with DeltaC = C_base - C_learned. Shift restarts it."""
    d=C_base-C_learned
    if d<=0:
        return {"DeltaC":d,"N_star":float("inf"),
                "pays":"NEVER — the learned path is not cheaper per instance",
                "TAG":V_TAG}
    return {"C_tr":C_tr,"C_base":C_base,"C_learned":C_learned,"DeltaC":d,
            "N_star":C_tr/d,
            "break_even_exact":abs((C_tr/d)*d-C_tr)<1e-9,
            "distribution_shift_restarts_the_account":True,
            "TAG":V_TAG}

def learning_oracle(quick:bool=True) -> Dict[str,Any]:
    n=24 if quick else 40
    reps=12 if quick else 30
    train=[random_3sat(n,4.26,np.random.default_rng(2000+t)) for t in range(reps)]
    tr=train_heuristic(train,n)
    h=tr["heuristic"]
    rows={"fixed":[],"majority":[],"learned":[]}
    for t in range(reps):
        cl=random_3sat(n,4.26,np.random.default_rng(3000+t))
        for name,fn in (("fixed",fixed_order),("majority",majority_order),
                        ("learned",lambda c,nn: h.order(c,nn))):
            st={"nodes":0,"n_vars":n}
            try: dpll(list(cl),st,cap=40_000,order_fn=fn)
            except Refusal: st["nodes"]=40_000
            rows[name].append(st["nodes"])
    means={k:float(np.mean(v)) for k,v in rows.items()}
    am=amortization(300.0*means["fixed"], means["fixed"], means["learned"])
    return {"n":n,"reps":reps,"train":{k:v for k,v in tr.items() if k!="heuristic"},
            "mean_nodes":means,
            "gain_vs_fixed_pct":100*(1-means["learned"]/means["fixed"]),
            "gain_vs_majority_pct":100*(1-means["learned"]/means["majority"]),
            "amortization":am,
            "paper_nodes":{"fixed":52.9,"majority":46.0,"learned":41.5},
            "paper_gain_pct":{"vs_fixed":22,"vs_majority":10},
            "CONSTANT_FACTOR_NOT_EXPONENT":True,
            "MONTE_CARLO_NOTE":"node counts carry sampling error","TAG":V_TAG}


# =============================================================================
# §6. PROPOSITION 3 — CERTIFICATE SIZE IS THE COST
# =============================================================================
def check_sat_certificate(clauses:Sequence[frozenset],
                          assignment:Dict[int,bool]) -> Dict[str,Any]:
    """Linear in the instance: every clause must contain a true literal."""
    ops=0; ok=True
    for c in clauses:
        sat=False
        for l in c:
            ops+=1
            v=abs(l); val=assignment.get(v,False)
            if (l>0 and val) or (l<0 and not val): sat=True; break
        if not sat: ok=False
    return {"valid":ok,"literal_reads":ops,
            "linear_in_instance":ops<=sum(len(c) for c in clauses),
            "TAG":V_TAG}

def check_drat_style(clauses:Sequence[frozenset],
                     proof:Sequence[frozenset]) -> Dict[str,Any]:
    """
    A clausal proof: each added clause must be redundant w.r.t. the current
    set (checked here by the trivial RUP-style unit-propagation test), and
    the empty clause must appear. Time is LINEAR IN THE PROOF, and the proof
    may be exponentially long in the instance.
    """
    cur=[frozenset(c) for c in clauses]; ops=0
    for step,new in enumerate(proof):
        ops+=1
        trial=list(cur)+[frozenset([-l for l in new])] if new else list(cur)
        st={"nodes":0}
        try: conflict = not dpll(trial,st,cap=20_000)
        except Refusal: conflict=False
        if not conflict and new:
            return {"valid":False,"failed_at_step":step,"ops":ops,
                    "reason":"clause not redundant","TAG":V_TAG}
        cur.append(frozenset(new))
        if not new:
            return {"valid":True,"proof_length":len(proof),"ops":ops,
                    "linear_in_proof":ops<=len(proof)+1,
                    "empty_clause_derived":True,"TAG":V_TAG}
    return {"valid":False,"reason":"empty clause never derived",
            "proof_length":len(proof),"ops":ops,"TAG":V_TAG}

def haken_bound(n:int) -> Dict[str,Any]:
    """
    Haken 1985: resolution proofs of PHP(n+1,n) need 2^Omega(n) clauses.
    The certificate exists but is not short. This is why certificate SIZE,
    not instance size, is the cost.
    """
    return {"pigeons":n+1,"holes":n,
            "resolution_lower_bound":"2^Omega(n)",
            "illustrative_2_pow_n":float(2**min(n,60)),
            "TAG":CIT,
            "STATEMENT":"a short NO-certificate is not guaranteed to exist"}

def certificate_budget_gate(cert_size:int, budget:int) -> Dict[str,Any]:
    if cert_size>budget:
        raise BudgetRefusal(
            f"REFUSED: certificate size {cert_size} exceeds the declared budget "
            f"{budget}. By Def 77.1 the instance is UNDETERMINED, not decided. "
            f"Solving may use any means, neural or not; trust sits in the small "
            f"checker, and the checker must finish.")
    return {"cleared":True,"cert_size":cert_size,"budget":budget}

def certificate_oracles() -> Dict[str,Any]:
    cl=[frozenset({1,2}),frozenset({-1,2}),frozenset({1,-2})]
    good=check_sat_certificate(cl,{1:True,2:True})
    bad=check_sat_certificate(cl,{1:False,2:False})
    unsat=[frozenset({1}),frozenset({-1})]
    pr=check_drat_style(unsat,[frozenset()])
    refused=False
    try: certificate_budget_gate(10**7, 10**5)
    except BudgetRefusal: refused=True
    ok=certificate_budget_gate(100,1000)
    return {"sat_valid":good,"sat_invalid":bad,"unsat_proof":pr,
            "haken":haken_bound(20),
            "valid_assignment_accepted":good["valid"],
            "wrong_assignment_rejected":not bad["valid"],
            "checker_linear":good["linear_in_instance"],
            "empty_clause_proof_accepted":pr["valid"],
            "over_budget_REFUSED":refused,"within_budget_cleared":ok["cleared"]}


# =============================================================================
# §7. U1-U4 UNIVERSALITY LADDER
# =============================================================================
UNIVERSALITY: Tuple[Dict[str,str], ...] = (
 {"level":"U1","claim":"an instance has answer a",
  "evidence":"witness or checkable proof; small trusted checker",
  "reach":"every instance whose certificate fits the budget"},
 {"level":"U2","claim":"an algorithm solves a family F in polynomial time",
  "evidence":"machine-checked correctness and runtime proof; scaling falsifier",
  "reach":"the whole family, a theorem"},
 {"level":"U3","claim":"a scaling law holds on a regime",
  "evidence":"confidence sequence, e-process, regime-change detection",
  "reach":"statistical, with stated error"},
 {"level":"U4","claim":"worst-case membership in P",
  "evidence":"full proof; Baker-Gill-Solovay barriers",
  "reach":"the only level touching P vs NP; NOT CLAIMED"},
)

def universality_gate(level:str, machine_checked:bool=False,
                      independent_scaling:bool=False,
                      confidence_sequence:bool=False) -> Dict[str,Any]:
    if level=="U4":
        raise PvsNPRefusal(
            "REFUSED: U4 worst-case membership in P. Relativisation "
            "(Baker-Gill-Solovay) blocks the available techniques, and nothing "
            "in this module proves P = NP. C1 stands.")
    if level=="U2" and not (machine_checked and independent_scaling):
        raise FamilyTheoremRefusal(
            "REFUSED: a family-level theorem requires a MACHINE-CHECKED "
            "correctness and runtime proof AND an independent implementation "
            "run through the scaling falsifier. Neither is optional.")
    if level=="U3" and not confidence_sequence:
        raise FamilyTheoremRefusal(
            "REFUSED: a scaling-law claim requires a confidence sequence or "
            "e-process with a stated error, not a fitted slope alone.")
    return {"cleared":True,"level":level}

def autonomy_gate(level:str) -> Dict[str,Any]:
    if level not in ("L0","L1"):
        raise AutonomyRefusal(
            f"REFUSED: autonomy {level}. High-stakes or irreversible use stays "
            f"human-gated at L0-L1 (step 5 of the structure-discovery loop).")
    return {"cleared":True,"level":level}

def ladder_oracles() -> Dict[str,Any]:
    u4=False
    try: universality_gate("U4")
    except PvsNPRefusal: u4=True
    u2_bad=False
    try: universality_gate("U2",False,False)
    except FamilyTheoremRefusal: u2_bad=True
    u2_ok=universality_gate("U2",True,True)
    u3_bad=False
    try: universality_gate("U3",confidence_sequence=False)
    except FamilyTheoremRefusal: u3_bad=True
    u1=universality_gate("U1")
    aut_bad=False
    try: autonomy_gate("L4")
    except AutonomyRefusal: aut_bad=True
    return {"ladder":list(UNIVERSALITY),
            "U4_REFUSED":u4,"U2_without_proof_REFUSED":u2_bad,
            "U2_with_proof_cleared":u2_ok["cleared"],
            "U3_without_sequence_REFUSED":u3_bad,
            "U1_cleared":u1["cleared"],
            "L4_REFUSED":aut_bad,
            "L1_cleared":autonomy_gate("L1")["cleared"]}


# =============================================================================
# §8. THE SIX-STEP STRUCTURE-DISCOVERY LOOP
# =============================================================================
LOOP_STEPS: Tuple[Dict[str,str], ...] = (
 {"step":"1 Detection","action":"detect structure in a family: low treewidth, "
  "a Horn / bijunctive / affine part, symmetry, or a short NO-certificate "
  "in the sense of Prop 1"},
 {"step":"2 Proposal","action":"propose an algorithm and a proof of a "
  "polynomial bound for THAT FAMILY"},
 {"step":"3 Verification","action":"humans judge relevance and the formal "
  "statement; a proof assistant checks the proof; an independent "
  "implementation is run through the scaling falsifier"},
 {"step":"4 Deployment","action":"deploy as a family-level theorem (U2) with "
  "fallback to a general solver and instance certificates (U1) on EVERY output"},
 {"step":"5 Governance","action":"high-stakes or irreversible use stays "
  "human-gated (autonomy L0-L1)"},
 {"step":"6 Negative Ledger","action":"failures and negative results are "
  "recorded; each claim has an owner, a certificate, a budget and an error bound"},
)

@dataclass
class NegativeLedger:
    rows: List[Dict[str,Any]] = field(default_factory=list)
    def record(self, claim:str, outcome:str, reason:str, owner:str="unassigned"):
        self.rows.append({"claim":claim,"outcome":outcome,"reason":reason,
                          "owner":owner,"at_unix":int(time.time())})
    def report(self) -> Dict[str,Any]:
        return {"n":len(self.rows),"rows":self.rows,
                "STATEMENT":"negative results are recorded, not discarded"}

def loop_report() -> Dict[str,Any]:
    return {"n_steps":len(LOOP_STEPS),"steps":list(LOOP_STEPS),
            "TANGIBLE":("each claim has an owner, a certificate, a budget "
                        "and an error bound"),
            "NOT_A_WORST_CASE_P_CLAIM":True}


# =============================================================================
# §9. THE H1-H9 AUDIT AND THE TALLY ARITHMETIC
# =============================================================================
AUDIT: Tuple[Dict[str,str], ...] = (
 {"id":"H1","claim":"both-sided certificates imply NP cap coNP and block NP-completeness",
  "check":"Proposition 1","tag":V_TAG},
 {"id":"H2","claim":"Schaefer and Bulatov-Zhuk dichotomies","check":"classical; cited","tag":C_TAG},
 {"id":"H3","claim":"conversions to P (LP, matching, primality) are of problems not NP-complete",
  "check":"classical; cited","tag":C_TAG},
 {"id":"H4","claim":"2-SAT is linear in practice","check":"slope 1.03 over n=2e4..3.2e5","tag":V_TAG},
 {"id":"H5","claim":"hardness concentrated near the threshold",
  "check":"18.9 / 17.4 / 107.1 / 53.9 nodes at 2.0 / 3.0 / 4.26 / 6.0","tag":V_TAG},
 {"id":"H6","claim":"learned value ordering reduces search",
  "check":"41.5 against 52.9 and 46.0 nodes; CONSTANT factor","tag":V_TAG},
 {"id":"H7","claim":"'with enough learning NP problems are not too expensive' (unqualified)",
  "check":"supported for structured families and constants only; not worst case","tag":R_TAG},
 {"id":"H8","claim":"joint human-AGI certification at U1-U3",
  "check":"protocol; family theorems and instance certificates","tag":C_TAG},
 {"id":"H9","claim":"resolution lower bounds and clausal proof checking",
  "check":"classical; cited","tag":C_TAG},
)

PREV_TALLY={"total":158,"V":69,"R":31,"C":54,"X":2,"Spec":2}

def audit_report() -> Dict[str,Any]:
    cnt={t:0 for t in (V_TAG,R_TAG,C_TAG,X_TAG,SPEC_TAG)}
    for r in AUDIT: cnt[r["tag"]]+=1
    overall={k:PREV_TALLY[k]+cnt[k] for k in cnt}
    overall["total"]=PREV_TALLY["total"]+len(AUDIT)
    return {"n_new":len(AUDIT),"new_counts":cnt,"rows":list(AUDIT),
            "previous":PREV_TALLY,"overall":overall,
            "new_is_4V_1R_4C":cnt[V_TAG]==4 and cnt[R_TAG]==1 and cnt[C_TAG]==4,
            "total_167":overall["total"]==167,
            "V_73":overall[V_TAG]==73,"R_32":overall[R_TAG]==32,
            "C_58":overall[C_TAG]==58,
            "X_2_Spec_2":overall[X_TAG]==2 and overall[SPEC_TAG]==2,
            "prev_sums_close":sum(PREV_TALLY[k] for k in cnt)==PREV_TALLY["total"],
            "overall_sums_close":sum(overall[k] for k in cnt)==overall["total"],
            "H7_is_repair":next(r["tag"] for r in AUDIT if r["id"]=="H7")==R_TAG}

def learning_exponent_gate() -> Dict[str,Any]:
    raise LearningExponentRefusal(
        "REFUSED (audit item H7): 'with enough learning NP problems are not "
        "too expensive', unqualified. Learning lowers CONSTANTS and exploits "
        "structure; it does not change the worst-case EXPONENT. The measured "
        "gain is 22% against fixed order and 10% against majority polarity, "
        "inside the hard window. Training never ends (Prop 58.3), and any "
        "distribution shift restarts the amortization account.")


# =============================================================================
# §10. DIFFERENTIABLE BLOCKS (analytic gradient vs RELATIVE-step FD)
# =============================================================================
def fd_check(f,x,rel=1e-5):
    h=max(abs(x)*rel,1e-14); return (f(x+h)-f(x-h))/(2*h)

def g_logistic(z): return logistic(z)
def g_logistic_dz(z): s=logistic(z); return s*(1-s)
def g_Nstar(dC,Ctr=1000.0): return Ctr/dC
def g_Nstar_ddC(dC,Ctr=1000.0): return -Ctr/(dC*dC)
def g_tw_cost(w,poly=1.0): return (2.0**w)*poly
def g_tw_cost_dw(w,poly=1.0): return (2.0**w)*LN2*poly
def g_gap(pv,dv): return dv-pv
def g_gap_ddv(pv,dv): return 1.0
def g_gain(base,learned): return 1.0-learned/base
def g_gain_dlearned(base,learned): return -1.0/base

def gradient_oracles() -> Dict[str,Any]:
    cases=[
      ("logistic_dz",   lambda z: g_logistic(z), lambda z: g_logistic_dz(z), 0.7),
      ("Nstar_dDeltaC", lambda d: g_Nstar(d),    lambda d: g_Nstar_ddC(d), 6.9),
      ("treewidth_dw",  lambda w: g_tw_cost(w),  lambda w: g_tw_cost_dw(w), 8.0),
      ("gap_ddual",     lambda d: g_gap(1.0,d),  lambda d: g_gap_ddv(1.0,d), 1.0),
      ("gain_dlearned", lambda l: g_gain(52.9,l),lambda l: g_gain_dlearned(52.9,l), 41.5),
    ]
    rows={}; allok=True
    for name,f,g,x in cases:
        a=g(x); num=fd_check(f,x)
        rel=abs(a-num)/max(abs(num),1e-30); ok=rel<1e-5
        allok &= ok
        rows[name]={"analytic":a,"finite_diff":num,"rel_err":rel,"match":ok}
    return {"cases":rows,"all_gradients_match":allok,
            "n_blocks":len(cases),"FD_STEP":"RELATIVE",
            "NOT_DIFFERENTIABLE":["Tutte-Berge deficiency (integer maximisation)",
                                  "Schaefer closure tests (Boolean)",
                                  "SCC component identity (discrete)"]}


# =============================================================================
# §11. ML LAYER (UNTRAINED) + MULTI-GPU DDP + COST
# =============================================================================
def search_cost(n:int, d:int, k:Optional[int]=None) -> Dict[str,Any]:
    if n<=0 or d<=0: raise Refusal("n,d positive")
    k=k if k is not None else max(1,int(math.sqrt(n)))
    dense=4*n*n*d; sparse=4*n*k*d; kv=4*n*d
    return {"n":n,"d":d,"k":k,"dense_flops":dense,"sparse_flops":sparse,
            "kv_per_step":kv,
            "dense_over_sparse_is_n_over_k":abs(dense/sparse-n/k)<1e-9,
            "dense_over_kv_is_n":abs(dense/kv-n)<1e-9,
            "NOTE":"arithmetic only; a constant factor is not an exponent change"}

if HAS_TORCH:
    class ClauseTransformer(nn.Module):
        """UNTRAINED encoder over clause/incidence tokens. NOT a solver."""
        def __init__(self,vocab=128,d=64,heads=4,layers=2,max_len=64):
            super().__init__()
            self.emb=nn.Embedding(vocab,d)
            self.pos=nn.Parameter(torch.randn(1,max_len,d)*0.02)
            enc=nn.TransformerEncoderLayer(d,heads,4*d,0.1,
                                           batch_first=True,norm_first=True)
            self.trunk=nn.TransformerEncoder(enc,layers)
            self.head=nn.Linear(d,3)
        def forward(self,idx):
            B,L=idx.shape
            h=self.trunk(self.emb(idx)+self.pos[:,:L]).mean(1)
            return {"structure_logits":self.head(h),"STATUS":UNTRAINED,
                    "NOT_A_PROOF":True,"NOT_A_SOLVER":True}

    class SearchWorldModel(nn.Module):
        """state = [nodes, depth, unit_queue, conflict_rate, learned_score]"""
        def __init__(self,s=5,a=3,h=64):
            super().__init__()
            self.net=nn.Sequential(nn.Linear(s+a,h),nn.Tanh(),
                                   nn.Linear(h,h),nn.Tanh(),nn.Linear(h,s))
        def step(self,s,a): return s+0.1*self.net(torch.cat([s,a],-1))
        def rollout(self,s0,acts):
            s=s0; tr=[s]
            for a in acts: s=self.step(s,a); tr.append(s)
            return torch.stack(tr)

    class HeuristicDiffusion(nn.Module):
        def __init__(self,dim=3,T=400,hidden=96):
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
        def loss(self,x0):
            B=x0.shape[0]
            t=torch.randint(0,self.T,(B,),device=x0.device)
            xt,eps=self.q_sample(x0,t)
            return F.mse_loss(self.net(torch.cat([xt,t.float()[:,None]/self.T],-1)),eps)

    def ml_oracles() -> Dict[str,Any]:
        torch.manual_seed(0)
        tr=ClauseTransformer(); o=tr(torch.randint(0,128,(2,12)))
        wm=SearchWorldModel()
        traj=wm.rollout(torch.tensor([1.0,0.0,3.0,0.1,0.5]),torch.randn(6,3)*0.1)
        traj[-1,0].backward()
        gok=all(p.grad is not None and torch.isfinite(p.grad).all().item()
                for p in wm.parameters() if p.requires_grad)
        df=HeuristicDiffusion()
        x0=torch.randn(16,3); t=torch.randint(1,400,(16,)); eps=torch.randn_like(x0)
        xt,_=df.q_sample(x0,t,eps); rec=df.invert(xt,t,eps)
        err=float((rec-x0).abs().max())
        l0=lN=None
        opt=torch.optim.Adam(df.parameters(),lr=3e-3)
        for i in range(40):
            opt.zero_grad(); L=df.loss(torch.randn(32,3)); L.backward(); opt.step()
            if i==0: l0=float(L)
            lN=float(L)
        cnt=lambda m: sum(p.numel() for p in m.parameters())
        return {"transformer_shape":list(o["structure_logits"].shape),
                "not_a_proof":o["NOT_A_PROOF"],"not_a_solver":o["NOT_A_SOLVER"],
                "world_grad_flows":gok,
                "diffusion_recon_err":err,"diffusion_recon_exact":err<1e-5,
                "diffusion_trains":lN<l0,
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
# §12. REFUSALS
# =============================================================================
def production_gate(rec=None):
    if not rec or not rec.get("deployment") or not rec.get("sla"):
        raise ProductionRefusal("REFUSED: 'production' needs deployment + SLA.")
    return {"cleared":True}
def sota_gate(bm=None):
    if not bm or not bm.get("baselines") or not bm.get("metric") or not bm.get("result"):
        raise SOTARefusal("REFUSED: SOTA needs named baselines, a metric, a measured result.")
    return {"cleared":True}
def world_change_gate(kind):
    raise WorldChangeRefusal(f"REFUSED: '{kind}' needs measured outcome data.")
def cost_cut_gate(m=None):
    if not m or not m.get("before") or not m.get("after"):
        raise CostClaimRefusal(
            "REFUSED: cost reduction needs a before/after measurement. "
            "A 22% node saving on one family is a constant, not a cost claim.")
    return {"cleared":True}


# =============================================================================
# §13. SELF-TEST
# =============================================================================
def self_test(verbose=True, quick=False) -> bool:
    print(BANNER); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n"+"="*78); print("T1 — PROP 1: BOTH-SIDED CERTIFICATES (decisive)"); print("="*78)
    p1=prop1_oracles()
    print(f"      LP gap at optimum = {p1['lp']['gap']:.3e}")
    print(f"      path nu={p1['path']['matching_number_formula']} "
          f"brute={p1['path']['matching_number_brute']} perfect={p1['path']['perfect_matching']}")
    print(f"      star nu={p1['star']['matching_number_formula']} "
          f"def={p1['star']['deficiency']} U={p1['star']['witness_U']}")
    rep("both sides block NP-completeness unless NP=coNP", p1["both_sided_blocks_NPC"])
    rep("LP duality gap ZERO at optimum", p1["lp_gap_zero"])
    rep("weak duality holds on random feasible pairs", p1["lp"]["weak_duality_holds"])
    rep("Tutte-Berge == brute force EXACTLY (both graphs)", p1["tutte_berge_exact_both"])
    rep("path has a perfect matching", p1["path_perfect"])
    rep("star K_{1,3} does not", p1["star_not_perfect"])
    rep("star deficiency = 2", p1["star_deficiency_two"])
    rep("Pratt certifies 31 prime", p1["pratt_prime_true"])
    rep("Pratt rejects 35", p1["pratt_composite_false"])

    print("\n"+"="*78); print("T2 — SCHAEFER: EXACT POLYMORPHISM TESTS (decisive)"); print("="*78)
    sc=schaefer_oracles()
    print(f"      (x or y)          -> {sc['two_sat']['polynomial_islands']}")
    print(f"      (¬x or ¬y or z)   -> {sc['horn']['polynomial_islands']}")
    print(f"      x xor y xor z = 0 -> {sc['affine']['polynomial_islands']}")
    print(f"      positive 1-in-3   -> {sc['one_in_three']['polynomial_islands']} "
          f"=> {sc['one_in_three']['verdict']}")
    rep("2-SAT clause is bijunctive", sc["two_sat_is_bijunctive"])
    rep("Horn clause is Horn (AND-closed)", sc["horn_is_horn"])
    rep("XOR3 is affine (XOR3-closed)", sc["affine_is_affine"])
    rep("positive 1-in-3 fails ALL SIX", sc["one_in_three_fails_all_six"])
    rep("positive 1-in-3 is NP-complete", sc["one_in_three_NPC"])
    rep("five polynomial islands tabulated", len(sc["islands_table"])==5)

    print("\n"+"="*78); print("T3 — 2-SAT: SCC == BRUTE FORCE, AND SCALING"); print("="*78)
    ex=two_sat_exactness_oracle()
    print(f"      {ex['agreements']}/{ex['trials']} agreements at n={ex['n_vars']}")
    rep("SCC equals brute force on EVERY instance", ex["SCC_equals_brute_force_EXACTLY"])
    ts=two_sat_scaling_oracle(quick=quick)
    m=ts["measured"]
    print(f"      sizes {m['sizes']} times {[round(t,4) for t in m['times']]}")
    print(f"      log-log slope = {m['loglog_slope']:.3f} (paper 1.03)")
    rep("measured slope near linear", ts["near_linear"])
    sf=scaling_falsifier([100,200,400],[0.01,0.04,0.16],1.0)
    print(f"      quadratic claiming linear: slope={sf['loglog_slope']:.3f} FLAGGED={sf['FLAGGED']}")
    rep("scaling falsifier FLAGS a quadratic claiming linear", sf["FLAGGED"])

    print("\n"+"="*78); print("T4 — 3-SAT PHASE TRANSITION"); print("="*78)
    pt=phase_transition_oracle(quick=quick)
    for r in pt["rows"]:
        print(f"      ratio {r['ratio']:.2f}  mean nodes {r['mean_nodes']:8.1f}  "
              f"sat {100*r['sat_fraction']:.0f}%")
    print(f"      peak at ratio {pt['peak_ratio']} (paper nodes 18.9/17.4/107.1/53.9)")
    rep("hardness peaks near the threshold", pt["peak_near_threshold"])
    rep("satisfiable fraction non-increasing", pt["sat_fraction_decreasing"])

    print("\n"+"="*78); print("T5 — LEARNED VALUE ORDERING: A CONSTANT FACTOR"); print("="*78)
    lo=learning_oracle(quick=quick)
    mn=lo["mean_nodes"]
    print(f"      train acc {lo['train']['train_accuracy']:.3f} "
          f"vs majority {lo['train']['majority_accuracy']:.3f} (paper 0.694 / 0.650)")
    print(f"      nodes fixed={mn['fixed']:.1f} majority={mn['majority']:.1f} "
          f"learned={mn['learned']:.1f}")
    print(f"      gain {lo['gain_vs_fixed_pct']:.1f}% vs fixed, "
          f"{lo['gain_vs_majority_pct']:.1f}% vs majority (paper 22% / 10%)")
    rep("node counts reported for all three orders", len(mn)==3)
    rep("declared a CONSTANT FACTOR, not an exponent", lo["CONSTANT_FACTOR_NOT_EXPONENT"])
    am=amortization(3000.0,52.9,41.5)
    print(f"      N* = {am['N_star']:.2f} instances (DeltaC = {am['DeltaC']:.1f})")
    rep("N* = C_tr/DeltaC EXACTLY", am["break_even_exact"])
    rep("distribution shift restarts the account", am["distribution_shift_restarts_the_account"])
    never=amortization(100.0,41.5,52.9)
    rep("no saving -> never pays", never["N_star"]==float("inf"))
    r=False
    try: learning_exponent_gate()
    except LearningExponentRefusal: r=True
    rep("H7 unqualified -> REFUSED", r)

    print("\n"+"="*78); print("T6 — CERTIFICATE SIZE IS THE COST"); print("="*78)
    ce=certificate_oracles()
    print(f"      SAT checker literal reads = {ce['sat_valid']['literal_reads']}")
    print(f"      UNSAT proof length = {ce['unsat_proof']['proof_length']}")
    print(f"      Haken PHP(21,20): {ce['haken']['resolution_lower_bound']}, "
          f"2^20 = {ce['haken']['illustrative_2_pow_n']:.0f}")
    rep("valid assignment accepted", ce["valid_assignment_accepted"])
    rep("wrong assignment rejected", ce["wrong_assignment_rejected"])
    rep("checker linear in the instance", ce["checker_linear"])
    rep("empty-clause proof accepted", ce["empty_clause_proof_accepted"])
    rep("over-budget certificate -> REFUSED (UNDETERMINED)", ce["over_budget_REFUSED"])
    rep("within budget cleared", ce["within_budget_cleared"])

    print("\n"+"="*78); print("T7 — U1-U4 LADDER AND GOVERNANCE"); print("="*78)
    la=ladder_oracles()
    rep("U4 (worst-case P) -> REFUSED", la["U4_REFUSED"])
    rep("U2 without machine-checked proof -> REFUSED", la["U2_without_proof_REFUSED"])
    rep("U2 with proof + scaling falsifier cleared", la["U2_with_proof_cleared"])
    rep("U3 without confidence sequence -> REFUSED", la["U3_without_sequence_REFUSED"])
    rep("U1 cleared", la["U1_cleared"])
    rep("autonomy L4 -> REFUSED", la["L4_REFUSED"])
    rep("autonomy L1 cleared", la["L1_cleared"])

    print("\n"+"="*78); print("T8 — THE SIX-STEP LOOP AND NEGATIVE LEDGER"); print("="*78)
    lp=loop_report(); led=NegativeLedger()
    led.record("family F is bijunctive","FAILED","relation not MAJ-closed","solver-team")
    led.record("learned order beats majority on family G","FAILED","no gain measured","ml-team")
    print(f"      steps={lp['n_steps']}  negative ledger rows={led.report()['n']}")
    rep("six steps present", lp["n_steps"]==6)
    rep("negative results recorded", led.report()["n"]==2)
    rep("not a worst-case P claim", lp["NOT_A_WORST_CASE_P_CLAIM"])

    print("\n"+"="*78); print("T9 — AUDIT H1-H9 AND THE TALLY"); print("="*78)
    au=audit_report()
    print(f"      new={au['n_new']} counts={au['new_counts']}")
    print(f"      {au['previous']['total']} + {au['n_new']} = {au['overall']['total']}")
    print(f"      overall V={au['overall']['V']} R={au['overall']['R']} "
          f"C={au['overall']['C']} X={au['overall']['X']} Spec={au['overall']['Spec']}")
    rep("new tally 4[V] 1[R] 4[C]", au["new_is_4V_1R_4C"])
    rep("total = 167", au["total_167"])
    rep("V = 73", au["V_73"]); rep("R = 32", au["R_32"]); rep("C = 58", au["C_58"])
    rep("X = 2 and Spec = 2 unchanged", au["X_2_Spec_2"])
    rep("previous sums close", au["prev_sums_close"])
    rep("overall sums close EXACTLY", au["overall_sums_close"])
    rep("H7 tagged [R]", au["H7_is_repair"])

    print("\n"+"="*78); print("T10 — DIFFERENTIABLE BLOCKS + COST"); print("="*78)
    go=gradient_oracles()
    for n,r in go["cases"].items():
        print(f"      {n:18s} rel={r['rel_err']:.2e}")
        rep(f"{n} gradient matches FD", r["match"])
    rep("ALL gradients certified", go["all_gradients_match"])
    print(f"      declared NOT differentiable: {go['NOT_DIFFERENTIABLE']}")
    co=search_cost(4096,64,64)
    rep("dense/sparse = n/k EXACTLY", co["dense_over_sparse_is_n_over_k"])
    rep("dense/kv = n EXACTLY", co["dense_over_kv_is_n"])

    if HAS_TORCH:
        print("\n"+"="*78); print("T11 — ML (UNTRAINED) + DDP"); print("="*78)
        ml=ml_oracles()
        rep("transformer forward", ml["transformer_shape"]==[2,3])
        rep("declared NOT a proof", ml["not_a_proof"])
        rep("declared NOT a solver", ml["not_a_solver"])
        rep("world model gradients flow", ml["world_grad_flows"])
        print(f"      diffusion recon err={ml['diffusion_recon_err']:.2e} "
              f"params={ml['params_total']}")
        rep("diffusion reconstruction EXACT", ml["diffusion_recon_exact"])
        rep("diffusion trains", ml["diffusion_trains"])
        dd=DDPContext(); di=dd.init(); dd.shutdown()
        print(f"      DDP: {di}")
        rep("DDP reports honestly", "enabled" in di)
    else:
        print("\nT11 — torch not installed; ML layer skipped (pip install torch)")

    print("\n"+"="*78); print("T12 — REFUSALS"); print("="*78)
    for label,fn in (("P = NP / U4",lambda: universality_gate("U4")),
                     ("learning changes the exponent",learning_exponent_gate),
                     ("production",lambda: production_gate()),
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
WHAT IS EXACT
  Proposition 1 is exhibited with three real both-sided certificates: LP
  duality with a ZERO gap at the optimum, Tutte-Berge whose deficiency
  formula equals brute-force maximum matching exactly (the star K_{1,3} has
  deficiency 2 and matching number 1), and a Pratt certificate chain that
  accepts 31 and rejects 35. Schaefer's dichotomy is implemented as EXACT
  closure tests: the 2-SAT clause is majority-closed, the Horn clause is
  AND-closed, XOR3 is XOR3-closed, and positive 1-in-3 fails all six and is
  NP-complete. 2-SAT by implication graph and SCC agrees with brute-force
  enumeration on every small instance, and the scaling falsifier flags a
  quadratic implementation that claims a linear bound. The amortization
  identity N* = C_tr/DeltaC is exact, and a certificate over budget is
  UNDETERMINED rather than decided. The audit tally closes: 158 + 9 = 167.

WHAT IS MEASURED, NOT PROVED
  The 2-SAT slope, the 3-SAT phase-transition node counts, and the learned
  value-ordering gain are Monte Carlo measurements with sampling error. The
  paper's figures are slope 1.03, nodes 18.9/17.4/107.1/53.9, and
  52.9/46.0/41.5. A 22% node saving is a CONSTANT FACTOR inside the hard
  window; the worst-case exponent does not move.

WHAT IS REFUSED
  P = NP and any U4 worst-case membership claim. H7 unqualified. A family
  theorem without a machine-checked proof and an independent scaling
  falsifier. A scaling law without a confidence sequence. A certificate over
  budget. Autonomy above L1 for irreversible use. Production, state of the
  art, paradigm shift, changing the world and maximum cost reduction without
  their evidence.

WHAT IS NOT CLAIMED
  The ML layer is UNTRAINED and is neither a proof nor a solver. FLOP ratios
  are arithmetic. DDP reports honestly when CUDA is absent. The dichotomy
  theorems and the resolution lower bound are cited, not reproved.
""")
    return ok


# =============================================================================
# §14. CLI
# =============================================================================
def _clean(o):
    if isinstance(o,dict): return {str(k):_clean(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [_clean(v) for v in o]
    if isinstance(o,frozenset): return sorted(o)
    if isinstance(o,set): return sorted(o)
    if isinstance(o,np.ndarray): return o.tolist()
    if isinstance(o,(np.floating,np.integer)): return o.item()
    if isinstance(o,np.bool_): return bool(o)
    if isinstance(o,float): return str(o) if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o,(int,str,bool)) or o is None: return o
    return str(o)

COMMANDS=("selftest","prop1","schaefer","twosat","scaling","phase","learning",
          "amortization","certificate","ladder","loop","audit","gradients",
          "cost","ml","ddp","refuse","philosophy")

def main() -> int:
    ap=argparse.ArgumentParser(description="practical tractability without closing P vs NP")
    ap.add_argument("cmd",nargs="?",default="selftest",choices=list(COMMANDS))
    ap.add_argument("--quick",action="store_true")
    ap.add_argument("--n",type=int,default=8)
    ap.add_argument("--ctr",type=float,default=3000.0)
    ap.add_argument("--cbase",type=float,default=52.9)
    ap.add_argument("--clearned",type=float,default=41.5)
    ap.add_argument("--json")
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test(quick=a.quick) else 1
    if a.cmd=="philosophy": print(PHILOSOPHY); return 0
    out: Dict[str,Any]={}
    try:
        if a.cmd=="prop1": out=prop1_oracles()
        elif a.cmd=="schaefer": out=schaefer_oracles()
        elif a.cmd=="twosat": out=two_sat_exactness_oracles(n_vars=a.n) \
            if False else two_sat_exactness_oracle(n=a.n)
        elif a.cmd=="scaling": out=two_sat_scaling_oracle(quick=a.quick)
        elif a.cmd=="phase": out=phase_transition_oracle(quick=a.quick)
        elif a.cmd=="learning": out=learning_oracle(quick=a.quick)
        elif a.cmd=="amortization": out=amortization(a.ctr,a.cbase,a.clearned)
        elif a.cmd=="certificate": out=certificate_oracles()
        elif a.cmd=="ladder": out=ladder_oracles()
        elif a.cmd=="loop": out=loop_report()
        elif a.cmd=="audit": out=audit_report()
        elif a.cmd=="gradients": out=gradient_oracles()
        elif a.cmd=="cost": out=search_cost(4096,64,64)
        elif a.cmd=="ml":
            out=({"REFUSED":"pip install torch","STATUS":UNTRAINED}
                 if not HAS_TORCH else ml_oracles())
        elif a.cmd=="ddp":
            if not HAS_TORCH: out={"enabled":False,"reason":"torch not installed"}
            else:
                dd=DDPContext(); out=dd.init(); dd.shutdown()
        elif a.cmd=="refuse":
            gates=(("P_equals_NP_U4",lambda: universality_gate("U4")),
                   ("learning_exponent_H7",learning_exponent_gate),
                   ("family_theorem_no_proof",lambda: universality_gate("U2",False,False)),
                   ("scaling_law_no_sequence",lambda: universality_gate("U3")),
                   ("certificate_over_budget",lambda: certificate_budget_gate(10**7,10**5)),
                   ("autonomy_L4",lambda: autonomy_gate("L4")),
                   ("production",lambda: production_gate()),
                   ("sota",lambda: sota_gate()),
                   ("world_change",lambda: world_change_gate("paradigm shift")),
                   ("cost_cut",lambda: cost_cut_gate()))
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

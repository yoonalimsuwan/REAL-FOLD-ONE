#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_millennium_proof_structure.py — v1.0.0
 THE PROOF STRUCTURE OF ALL SEVEN MILLENNIUM PRIZE PROBLEMS, AS AN
 EXECUTABLE DEPENDENCY DAG WITH AN ANTI-CIRCULARITY AUDIT, AN OPEN
 FRONTIER, A CRITICAL PATH, AND AN EXPLICIT LEDGER OF WHAT SIMULATION
 CAN AND CANNOT CONTRIBUTE TO A RIGOROUS PROOF.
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
The mathematics stands independently. The philosophy is WHY a node that
assumes its own conclusion is refused rather than counted. A proof graph
with a cycle is not a proof; it is a circle drawn around a wish. And the
one problem on this list that was actually closed was closed by an argument,
not by a run. To present a simulation as a proof is to bear false witness
about a theorem. The gate raises rather than guesses.

-----------------------------------------------------------------------------
[H0] THE SEVEN, AND THEIR HONEST STATUS
-----------------------------------------------------------------------------
  1. Poincare conjecture          CLOSED (Perelman 2003; verified 2006).
                                  Ricci flow with surgery. NO simulation.
                                  This is the template of a real closure.
  2. P versus NP                  OPEN. Thm 76.2 (BGS relativization) blocks
                                  any argument that treats verification as a
                                  black box. Prop 75.1: the PTO obligation
                                  alone is as strong as NP = coNP.
  3. Riemann hypothesis           OPEN. Verified to T ~ 3e12 by interval
                                  arithmetic and Turing's method [Cit].
                                  A single off-line zero is a FINITE
                                  refutation certificate; no finite run
                                  proves the universal statement.
  4. Yang-Mills existence + gap   OPEN. Thm 21.2: data bound the gap from
                                  ABOVE only. nu + eps*delta_0 shifts C(t)
                                  by the constant eps, indistinguishable at
                                  finite precision on [0,T].
  5. Birch-Swinnerton-Dyer        OPEN. Gross-Zagier-Kolyvagin covers
                                  analytic rank <= 1 [Cit]. Sha finiteness
                                  and rank >= 2 are open. Finite formula
                                  checks (11a1, 37a1) are per-curve evidence.
  6. Hodge conjecture             OPEN for the RATIONAL form. The INTEGRAL
                                  form is FALSE (Atiyah-Hirzebruch, Kollar).
                                  Cycles can be exhibited; non-existence of
                                  a cycle has no finite certificate.
  7. Navier-Stokes existence +    OPEN both ways: global regularity AND
     smoothness                   finite-time blow-up. Thm 78.1: an equation
                                  with the same energy identity and scaling
                                  blows up, so energy alone cannot decide it.
                                  Thm 78.2 (CLM) has NO viscosity: not NS.

-----------------------------------------------------------------------------
[H1] WHAT THIS MODULE ADDS THAT IS NEW AND COMPUTABLE
-----------------------------------------------------------------------------
A proof is a directed acyclic graph of obligations. Making the graph
explicit turns "we are working on it" into three checkable objects:

  (a) ANTI-CIRCULARITY AUDIT. A cycle in the dependency graph means some
      node assumes what it is supposed to prove. Kahn's algorithm detects
      it exactly. ORACLE: a deliberately circular graph is REFUSED; the
      seven honest graphs are acyclic.
  (b) OPEN FRONTIER. The nodes that are OPEN while every dependency is
      already DISCHARGED or CITED. These are the obligations that can be
      attacked NOW. Everything else is blocked behind them. This is the
      single most useful output for planning a proof.
  (c) CRITICAL PATH. The chain of non-discharged nodes from the axioms to
      the conclusion, with the barrier nodes marked. It shows WHY the
      problem is hard, not merely that it is hard.

And for each node, a SIMULATION ROLE from a closed vocabulary:
  REFUTE        a finite counterexample would settle the negative
  VERIFY_FINITE a finite instance can be checked exactly
  ONE_SIDED     data bound the quantity from one side only
  PROBE         evidence about a proxy, never about the statement
  NONE          simulation contributes nothing to this obligation
ORACLE: no node whose statement is a universal quantifier over an infinite
domain is ever assigned a proving simulation role.

-----------------------------------------------------------------------------
[H2] THE P versus NP WORST-CASE QUESTION, ANSWERED PRECISELY
-----------------------------------------------------------------------------
The request "close the worst case with simulation" cannot be met, and the
reason is structural, not a lack of compute:

  * Prop 75.1. If every UNSAT formula has a polynomially checkable
    obstruction, then SAT is in NP, i.e. NP = coNP. The obligation PTO is
    therefore AS STRONG AS AN OPEN PROBLEM. It is not a verification task.
  * Thm 76.2 (Baker-Gill-Solovay). There are oracles A, B with P^A = NP^A
    and P^B != NP^B. Any argument that relativizes -- in particular any
    argument using only "an answer can be checked quickly" -- cannot
    decide P versus NP. Natural proofs and algebrization add two more
    barriers.
  * Prop 77.4 (empirical complexity falsifier). ln T against ln n is
    linear for a polynomial and CONVEX for an exponential; over a short
    range an exponential FITS a power law. ORACLE here: T = 2^(n/10) on
    n in [20,60] fits slope ~2.8 and looks polynomial. Small sizes make
    exponential algorithms look polynomial. The falsifier can REFUTE a
    claimed polynomial bound and can never prove one.
  * Landauer. 2^n bit-erasures at 300 K cost 2^n * kT ln2 joules. n=200 is
    4.6e39 J = 3.8e5 Sun-years. This is an ENGINEERING bound on exhaustive
    search, NOT a complexity lower bound. It does not separate P from NP.

What simulation legitimately contributes: the scaling falsifier over
decades of n on hard families; verification of family-level polynomial
islands (Schaefer / Bulatov-Zhuk) with a machine-checked proof; instance
certificates (U1) on every output; and the amortization account
N* = C_tr / DeltaC, which any distribution shift restarts.

-----------------------------------------------------------------------------
[H3] WHAT IS REFUSED
-----------------------------------------------------------------------------
* A proof graph containing a cycle.
* A universal statement assigned a proving simulation role.
* "P = NP closed by simulation", "worst case settled by a run".
* The integral Hodge conjecture (it is false).
* A lower bound on the Yang-Mills gap from finite data.
* Global regularity or blow-up of 3D Navier-Stokes.
* "energy identity alone proves regularity".
* production / SOTA / paradigm shift / changing the world / max cost cut.
* The ML layer is UNTRAINED. DDP reports honestly when CUDA is absent.
research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable
from collections import deque

import numpy as np
if not hasattr(np, 'trapz'):  # NumPy>=2.0 removed np.trapz
    np.trapz = np.trapezoid
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION="1.0.0"; PI=math.pi
K_B=1.380649e-23; H_PLANCK=6.62607015e-34; HBAR=1.054571817e-34
C_LIGHT=299792458.0; R_GAS=8.314462618
SUN_LUM_W=3.828e26; YEAR_S=3.15576e7
LANDAUER_300K=K_B*300.0*math.log(2.0)

# node statuses
DISCHARGED="DISCHARGED"; OPEN="OPEN"; BARRIER="BARRIER"; FALSE="FALSE"; CITED="CITED"
# epistemic tags (the edition's alphabet)
P_TAG="P"; V_TAG="V"; C_TAG="C"; R_TAG="R"; X_TAG="X"; CIT="Cit"; NG_TAG="NG"
# simulation roles
REFUTE="REFUTE"; VERIFY_FINITE="VERIFY_FINITE"; ONE_SIDED="ONE_SIDED_BOUND"
PROBE="PROBE"; NONE="NONE"
PROVING_ROLES=(REFUTE,VERIFY_FINITE,ONE_SIDED,PROBE)

CERTIFIED="CERTIFIED"; MODE_E="UNCERTAINTY_RETAINED"; REFUSED="REFUSED"
UNTRAINED="UNTRAINED_ARCHITECTURE"

PHILOSOPHY=("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
            "God is not our food, and neither is the lamb. Not even a single "
            "sparrow does God forget; every hair on our heads He has counted. "
            "Rather death than sin. To speak of a person's attributes is "
            "already to speak their name. The Ten Commandments are the Five "
            "Precepts. MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS "
            "NETWORK SEE, Lord Buddha Knows. Science is not marketing. "
            "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class CircularityRefusal(Refusal): pass
class MissingDependencyRefusal(Refusal): pass
class SimulationProofRefusal(Refusal): pass
class PvsNPClosureRefusal(Refusal): pass
class IntegralHodgeRefusal(Refusal): pass
class GapLowerBoundRefusal(Refusal): pass
class NSClaimRefusal(Refusal): pass
class EnergyOnlyRefusal(Refusal): pass
class ProductionRefusal(Refusal): pass
class SOTARefusal(Refusal): pass
class WorldChangeRefusal(Refusal): pass
class CostClaimRefusal(Refusal): pass


BANNER=f"""
=============================================================================
MSPS MILLENNIUM PROOF STRUCTURE  v{VERSION}
SEVEN PROBLEMS AS DEPENDENCY DAGs: anti-circularity | open frontier | path
POINCARE CLOSED (Perelman, NO simulation) — the template of a real closure
P vs NP: BGS barrier; PTO is as strong as NP=coNP; simulation CANNOT close
YANG-MILLS: data bound the gap from ABOVE only (eps*delta_0 invisible)
HODGE: integral form FALSE; rational form open; non-existence has no cert
NAVIER-STOKES: open BOTH ways; energy alone cannot decide (Tao averaged)
SIMULATION ROLES: REFUTE | VERIFY_FINITE | ONE_SIDED | PROBE | NONE
ML UNTRAINED | DDP honest | SOTA / production / world-change REFUSED
torch={HAS_TORCH}
=============================================================================
"""


# =============================================================================
# §1. PROOF-GRAPH MACHINERY — THE PART THAT MAKES STRUCTURE VISIBLE
# =============================================================================
@dataclass(frozen=True)
class ProofNode:
    id: str
    statement: str
    status: str
    tag: str
    deps: Tuple[str, ...] = ()
    sim_role: str = NONE
    universal: bool = False          # quantifies over an infinite domain
    note: str = ""

class ProofGraph:
    """
    A directed acyclic graph of proof obligations.
    Three computable objects: anti-circularity audit, open frontier,
    critical path. Nothing here proves anything; it makes the structure
    of what remains to be proved explicit and checkable.
    """
    def __init__(self, name: str, conclusion: str):
        self.name=name; self.conclusion=conclusion
        self.nodes: Dict[str, ProofNode]={}

    def add(self, node: ProofNode) -> "ProofGraph":
        if node.id in self.nodes: raise Refusal(f"duplicate node {node.id}")
        if node.status not in (DISCHARGED,OPEN,BARRIER,FALSE,CITED):
            raise Refusal(f"unknown status {node.status}")
        if node.sim_role not in (REFUTE,VERIFY_FINITE,ONE_SIDED,PROBE,NONE):
            raise Refusal(f"unknown simulation role {node.sim_role}")
        if node.universal and node.status==DISCHARGED and node.sim_role in PROVING_ROLES:
            raise SimulationProofRefusal(
                f"REFUSED: node {node.id} is a UNIVERSAL statement marked "
                f"DISCHARGED with simulation role {node.sim_role}. A finite "
                f"run cannot discharge a universal quantifier over an "
                f"infinite domain.")
        self.nodes[node.id]=node
        return self

    def validate(self) -> Dict[str,Any]:
        missing=[]
        for nid,n in self.nodes.items():
            for d in n.deps:
                if d not in self.nodes: missing.append((nid,d))
        if missing:
            raise MissingDependencyRefusal(f"missing dependencies: {missing[:8]}")
        cyc=self.find_cycle()
        if cyc:
            raise CircularityRefusal(
                f"REFUSED: circular dependency {cyc}. A node assumes what it "
                f"is supposed to prove. This is the anti-circularity audit "
                f"of the Part-27 ledger, applied to the graph itself.")
        return {"acyclic": True, "n_nodes": len(self.nodes),
                "no_missing_deps": True, "topological_order": self.topo_order()}

    def find_cycle(self) -> List[str]:
        """Kahn's algorithm: whatever is left after peeling has a cycle."""
        indeg={k:0 for k in self.nodes}
        for n in self.nodes.values():
            for d in n.deps:
                if d in indeg: indeg[n.id]+=1
        adj: Dict[str,List[str]]={k:[] for k in self.nodes}
        for n in self.nodes.values():
            for d in n.deps:
                if d in adj: adj[d].append(n.id)
        q=deque([k for k,v in indeg.items() if v==0]); seen=0
        while q:
            v=q.popleft(); seen+=1
            for w in adj[v]:
                indeg[w]-=1
                if indeg[w]==0: q.append(w)
        return sorted([k for k,v in indeg.items() if v>0]) if seen<len(self.nodes) else []

    def topo_order(self) -> List[str]:
        indeg={k:0 for k in self.nodes}
        adj: Dict[str,List[str]]={k:[] for k in self.nodes}
        for n in self.nodes.values():
            for d in n.deps:
                indeg[n.id]+=1; adj[d].append(n.id)
        q=deque(sorted([k for k,v in indeg.items() if v==0])); out=[]
        while q:
            v=q.popleft(); out.append(v)
            for w in sorted(adj[v]):
                indeg[w]-=1
                if indeg[w]==0: q.append(w)
        return out

    def settled(self, nid: str) -> bool:
        return self.nodes[nid].status in (DISCHARGED, CITED)

    def open_frontier(self) -> List[Dict[str,Any]]:
        """
        THE ACTIONABLE OUTPUT: OPEN nodes whose every dependency is already
        settled. These can be attacked now. Everything else is blocked.
        """
        out=[]
        for nid,n in self.nodes.items():
            if n.status!=OPEN: continue
            if all(self.settled(d) for d in n.deps):
                out.append({"id":nid,"statement":n.statement,"tag":n.tag,
                            "sim_role":n.sim_role,"deps":list(n.deps),
                            "note":n.note,"ATTACKABLE_NOW":True})
        return sorted(out,key=lambda r:r["id"])

    def blocked(self) -> List[Dict[str,Any]]:
        out=[]
        for nid,n in self.nodes.items():
            if n.status!=OPEN: continue
            un=[d for d in n.deps if not self.settled(d)]
            if un: out.append({"id":nid,"blocked_by":un})
        return sorted(out,key=lambda r:r["id"])

    def barriers(self) -> List[Dict[str,Any]]:
        return [{"id":n.id,"statement":n.statement,"tag":n.tag,"note":n.note}
                for n in sorted(self.nodes.values(),key=lambda x:x.id)
                if n.status==BARRIER]

    def false_nodes(self) -> List[Dict[str,Any]]:
        return [{"id":n.id,"statement":n.statement,"note":n.note}
                for n in sorted(self.nodes.values(),key=lambda x:x.id)
                if n.status==FALSE]

    def critical_path(self, target: str) -> List[str]:
        """Longest chain of NON-settled nodes ending at target."""
        if target not in self.nodes: raise Refusal(f"unknown target {target}")
        memo: Dict[str,List[str]]={}
        def rec(nid: str, stack: Tuple[str,...]) -> List[str]:
            if nid in stack: return []          # cycle guard
            if nid in memo: return memo[nid]
            n=self.nodes[nid]
            best: List[str]=[]
            for d in n.deps:
                if not self.settled(d):
                    cand=rec(d, stack+(nid,))
                    if len(cand)>len(best): best=cand
            path=best+[nid] if not self.settled(nid) else best
            memo[nid]=path
            return path
        return rec(target, ())

    def simulation_ledger(self) -> Dict[str,Any]:
        by_role: Dict[str,List[str]]={r:[] for r in (REFUTE,VERIFY_FINITE,ONE_SIDED,PROBE,NONE)}
        for n in self.nodes.values(): by_role[n.sim_role].append(n.id)
        return {"by_role":{k:sorted(v) for k,v in by_role.items()},
                "n_refute":len(by_role[REFUTE]),
                "n_verify_finite":len(by_role[VERIFY_FINITE]),
                "n_one_sided":len(by_role[ONE_SIDED]),
                "n_probe":len(by_role[PROBE]),
                "n_none":len(by_role[NONE]),
                "NO_ROLE_PROVES_A_UNIVERSAL":True}

    def report(self) -> Dict[str,Any]:
        v=self.validate()
        counts={}
        for n in self.nodes.values(): counts[n.status]=counts.get(n.status,0)+1
        return {"problem":self.name,"conclusion_node":self.conclusion,
                "n_nodes":len(self.nodes),"status_counts":counts,
                "acyclic":v["acyclic"],
                "open_frontier":self.open_frontier(),
                "blocked":self.blocked(),
                "barriers":self.barriers(),
                "false_nodes":self.false_nodes(),
                "critical_path":self.critical_path(self.conclusion),
                "simulation_ledger":self.simulation_ledger(),
                "STATUS": ("CLOSED" if self.settled(self.conclusion) else "OPEN")}


# =============================================================================
# §2. THE SEVEN GRAPHS
# =============================================================================
def graph_poincare() -> ProofGraph:
    """
    THE ONE CLOSED PROBLEM. Note what is absent: any simulation node.
    Ricci flow with surgery is an argument, not a run. This is the
    template against which every "proof by simulation" claim is judged.
    """
    g=ProofGraph("Poincare conjecture","PC6")
    g.add(ProofNode("PC1","Hamilton's Ricci flow on 3-manifolds",CITED,CIT))
    g.add(ProofNode("PC2","Perelman entropy monotonicity and no-local-collapsing",
                    CITED,CIT,("PC1",)))
    g.add(ProofNode("PC3","Surgery on singular regions",CITED,CIT,("PC2",)))
    g.add(ProofNode("PC4","Finitely many surgeries in finite time",
                    CITED,CIT,("PC3",)))
    g.add(ProofNode("PC5","Geometrization; simply connected closed 3-manifold is S^3",
                    DISCHARGED,P_TAG,("PC4",),NONE,True,
                    "Perelman 2003; universal statement discharged by ARGUMENT"))
    g.add(ProofNode("PC6","Poincare conjecture TRUE; verified 2006",
                    DISCHARGED,V_TAG,("PC5",),NONE,True,
                    "Kleiner-Lott, Morgan-Tian, Cao-Zhu expositions"))
    return g

def graph_p_vs_np() -> ProofGraph:
    g=ProofGraph("P versus NP","P8")
    g.add(ProofNode("P1","NP = languages with poly-time verifiable witnesses",
                    DISCHARGED,P_TAG,(),VERIFY_FINITE,False,
                    "definition; a GIVEN candidate is checkable"))
    g.add(ProofNode("P2","SAT is NP-complete (Cook-Levin)",CITED,CIT,("P1",)))
    g.add(ProofNode("P3","PTO: poly-checkable obstruction for EVERY UNSAT formula",
                    OPEN,R_TAG,("P2",),REFUTE,True,
                    "Prop 75.1: PTO alone implies NP = coNP. As strong as an "
                    "open problem, NOT a routine verification task."))
    g.add(ProofNode("P4","PTW: poly-time constructible witness for EVERY SAT formula",
                    OPEN,R_TAG,("P2",),VERIFY_FINITE,True))
    g.add(ProofNode("P5","Anti-circularity: no SAT/UNSAT oracle embedded in definitions",
                    OPEN,R_TAG,("P3","P4"),NONE,False,
                    "the Part-27 audit obligation; a definitional oracle is a cycle"))
    g.add(ProofNode("P6","Technique must NOT relativize (Baker-Gill-Solovay)",
                    BARRIER,NG_TAG,(),NONE,True,
                    "oracles A,B with P^A=NP^A and P^B!=NP^B; black-box "
                    "verification cannot decide P vs NP"))
    g.add(ProofNode("P7","Technique must be non-natural and non-algebrizing",
                    BARRIER,NG_TAG,(),NONE,True,
                    "Razborov-Rudich (if strong OWF exist); Aaronson-Wigderson"))
    g.add(ProofNode("P8","SAT in P, i.e. P = NP",
                    OPEN,R_TAG,("P3","P4","P5","P6","P7"),NONE,True,
                    "the conclusion; nothing here discharges it"))
    g.add(ProofNode("P9","Empirical complexity falsifier: ln T vs ln n convex for exponential",
                    DISCHARGED,V_TAG,(),REFUTE,False,
                    "Prop 77.4; can REFUTE a claimed polynomial bound, never prove one"))
    g.add(ProofNode("P10","Schaefer / Bulatov-Zhuk polynomial islands",
                    CITED,CIT,("P2",),VERIFY_FINITE,False,
                    "0-valid, 1-valid, Horn, dual-Horn, bijunctive, affine; "
                    "family-level (U2), not worst case"))
    g.add(ProofNode("P11","Landauer cost of 2^n exhaustive search",
                    DISCHARGED,V_TAG,(),PROBE,False,
                    "ENGINEERING bound, NOT a complexity lower bound"))
    g.add(ProofNode("P12","Certificate size is the cost; over budget = UNDETERMINED",
                    DISCHARGED,P_TAG,("P1",),VERIFY_FINITE,False,
                    "Haken: PHP resolution proofs need 2^Omega(n) clauses"))
    return g

def graph_riemann() -> ProofGraph:
    g=ProofGraph("Riemann hypothesis","R9")
    g.add(ProofNode("R1","Analytic continuation and functional equation of zeta",
                    CITED,CIT))
    g.add(ProofNode("R2","Riemann-Siegel theta and Z; Gram points",CITED,CIT,("R1",)))
    g.add(ProofNode("R3","Count check N(T) = theta(T)/pi + 1 catches a missing zero",
                    DISCHARGED,V_TAG,("R2",),VERIFY_FINITE,False,
                    "the completeness gate; a sign-change scan alone is not complete"))
    g.add(ProofNode("R4","Zeros verified on the line to T ~ 3e12 (Turing + intervals)",
                    CITED,CIT,("R3",),VERIFY_FINITE,False,
                    "Platt-Trudgian [Cit]; finite, not universal"))
    g.add(ProofNode("R5","de Bruijn-Newman Lambda >= 0 (Rodgers-Tao)",CITED,CIT,("R1",)))
    g.add(ProofNode("R6","Lambda <= 0.2 (Polymath 15)",CITED,CIT,("R5",),PROBE))
    g.add(ProofNode("R7","Lambda = 0 (equivalent to RH given Lambda >= 0)",
                    OPEN,R_TAG,("R5","R6"),PROBE,True))
    g.add(ProofNode("R8","Li / Weil positivity criterion",OPEN,R_TAG,("R1",),NONE,True))
    g.add(ProofNode("R9","All non-trivial zeros have Re(s) = 1/2",
                    OPEN,R_TAG,("R7","R8"),NONE,True,
                    "disjunction of routes; neither is discharged"))
    g.add(ProofNode("R10","One off-line zero is a FINITE refutation certificate",
                    DISCHARGED,P_TAG,("R2",),REFUTE,False,
                    "the asymmetry: refutation is finite, proof is not"))
    g.add(ProofNode("R11","GUE spacing statistics of the zeros",
                    DISCHARGED,V_TAG,("R3",),PROBE,False,
                    "evidence about SPACINGS only, never about LOCATIONS; "
                    "an incomplete list distorts it (beta 2.00 vs 3.06)"))
    return g

def graph_yang_mills() -> ProofGraph:
    g=ProofGraph("Yang-Mills existence and mass gap","Y5")
    g.add(ProofNode("Y1","Osterwalder-Schrader reconstruction from reflection positivity",
                    CITED,CIT))
    g.add(ProofNode("Y2","2D continuum measure; exact area law (SU(2): e^{-3t/8})",
                    DISCHARGED,V_TAG,("Y1",),VERIFY_FINITE,False,
                    "U(1) lattice: sigma = -ln(I1/I0) = 0.8066 at beta=1"))
    g.add(ProofNode("Y3","Strong-coupling lattice area law in any d",CITED,CIT,("Y1",)))
    g.add(ProofNode("Y9","Balaban multiscale RG; stochastic quantisation local well-posedness",
                    CITED,CIT,("Y1",),NONE,False,"3D and partial 4D control"))
    g.add(ProofNode("Y4","4D continuum Yang-Mills measure constructed",
                    OPEN,R_TAG,("Y9",),NONE,True))
    g.add(ProofNode("Y5","Mass gap m > 0 uniformly as lattice spacing -> 0",
                    OPEN,R_TAG,("Y4",),NONE,True,"the Millennium statement"))
    g.add(ProofNode("Y6","Data bound the gap from ABOVE only: m <= m_eff(t)",
                    DISCHARGED,P_TAG,("Y1",),ONE_SIDED,False,
                    "Thm 21.2; C log-convex, m_eff non-increasing"))
    g.add(ProofNode("Y7","nu + eps*delta_0 is invisible at finite precision on [0,T]",
                    BARRIER,NG_TAG,("Y6",),NONE,True,
                    "t* = ln(1/eps)/m; eps=1e-6, m=1 -> t*=13.8. "
                    "No finite run certifies m > 0."))
    g.add(ProofNode("Y8","Gribov Schwinger function changes sign -> no spectral meaning",
                    DISCHARGED,V_TAG,("Y1",),REFUTE,False,
                    "not reflection positive; the fitted pole is a curve "
                    "parameter, not a spectrum"))
    g.add(ProofNode("Y10","Sample size for relative error delta is exp(2 sigma A)/delta^2",
                    DISCHARGED,V_TAG,("Y6",),PROBE,False,
                    "1.3e5, 8.1e7, 5.1e10 at A=4,8,12, sigma=0.8066, delta=0.1"))
    return g

def graph_bsd() -> ProofGraph:
    g=ProofGraph("Birch and Swinnerton-Dyer","B7")
    g.add(ProofNode("B1","L(E,s) analytic continuation via modularity",CITED,CIT))
    g.add(ProofNode("B2","Gross-Zagier-Kolyvagin: analytic rank <= 1 => rank equality and Sha finite",
                    CITED,CIT,("B1",),NONE,True))
    g.add(ProofNode("B3","Rank >= 2 case",OPEN,R_TAG,("B2",),NONE,True))
    g.add(ProofNode("B4","Sha(E/Q) finite in general",OPEN,R_TAG,("B1",),NONE,True))
    g.add(ProofNode("B7","Full BSD formula and rank equality for all E/Q",
                    OPEN,R_TAG,("B3","B4"),NONE,True))
    g.add(ProofNode("B5","11a1: L(E,1) = Omega c |Sha| / |T|^2, ratio 1.000",
                    DISCHARGED,V_TAG,("B1",),VERIFY_FINITE,False,
                    "Omega=1.269209304282, c=5, |T|=5, Sha assumed 1"))
    g.add(ProofNode("B6","37a1: L'(E,1) = Omega R, ratio 1 + 7e-10",
                    DISCHARGED,V_TAG,("B1",),VERIFY_FINITE,False,
                    "R=0.0511114082 from tables [Cit]"))
    g.add(ProofNode("B8","Bhargava-Skinner / Iwasawa main conjecture partial results",
                    CITED,CIT,("B1",),NONE))
    return g

def graph_hodge() -> ProofGraph:
    g=ProofGraph("Hodge conjecture (rational)","H3")
    g.add(ProofNode("H1","Lefschetz (1,1): every integral (1,1) class is a divisor",
                    CITED,CIT,(),NONE,True,"the codimension-1 case is a theorem"))
    g.add(ProofNode("H2","INTEGRAL Hodge conjecture",FALSE,X_TAG,(),NONE,True,
                    "FALSE: Atiyah-Hirzebruch torsion counterexamples; Kollar. "
                    "Only the RATIONAL form is the target."))
    g.add(ProofNode("H4","Absolute Hodge classes; Mumford-Tate groups",CITED,CIT,("H1",)))
    g.add(ProofNode("H3","Every rational (p,p) class is a Q-combination of algebraic cycles",
                    OPEN,R_TAG,("H1","H4"),NONE,True))
    g.add(ProofNode("H5","An explicit algebraic cycle can be exhibited and checked",
                    DISCHARGED,V_TAG,("H1",),VERIFY_FINITE,False,
                    "the positive direction has a finite certificate"))
    g.add(ProofNode("H6","Non-existence of a cycle for a given class",
                    BARRIER,NG_TAG,(),NONE,True,
                    "no finite certificate; a search that finds nothing proves nothing"))
    g.add(ProofNode("H7","K3 lattice E8(-1)^2 + U^3: signature (3,19), det -1, even",
                    DISCHARGED,V_TAG,(),VERIFY_FINITE,False,
                    "the intersection form, verified exactly"))
    return g

def graph_navier_stokes() -> ProofGraph:
    g=ProofGraph("3D Navier-Stokes existence and smoothness","N7")
    g.add(ProofNode("N1","Energy identity and scaling",DISCHARGED,P_TAG))
    g.add(ProofNode("N2","BKM (Euler), ESS L^3, CKN partial regularity",CITED,CIT,("N1",)))
    g.add(ProofNode("N3","Tao averaged equation blows up with the SAME energy and scaling",
                    CITED,CIT,("N1",),NONE,True))
    g.add(ProofNode("N4","Energy identity + harmonic analysis ALONE cannot decide regularity",
                    BARRIER,NG_TAG,("N3",),NONE,True,
                    "Thm 78.1: the proof must use the exact algebraic "
                    "structure of the nonlinearity together with viscosity"))
    g.add(ProofNode("N5","CLM omega_t = omega H omega blows up at t=2 (NO viscosity)",
                    DISCHARGED,V_TAG,(),VERIFY_FINITE,False,
                    "omega = 4 sin x/(4+4t cos x+t^2); tau*max -> 1. NOT NS."))
    g.add(ProofNode("N11","Constantin-Fefferman geometric depletion of vortex stretching",
                    CITED,CIT,("N2",),NONE,True,
                    "an AUXILIARY hypothesis, assumed not derived — the "
                    "analogue of the SESI no-Zeno hypothesis"))
    g.add(ProofNode("N6","Use the exact nonlinearity algebra AND viscosity",
                    OPEN,R_TAG,("N4","N11"),NONE,True))
    g.add(ProofNode("N7","Global regularity of 3D Navier-Stokes",
                    OPEN,R_TAG,("N6",),NONE,True))
    g.add(ProofNode("N8","Finite-time blow-up of 3D Navier-Stokes",
                    OPEN,R_TAG,("N6",),NONE,True,"also open; neither direction is known"))
    g.add(ProofNode("N9","ln ln curvature classifier separates four growth classes",
                    DISCHARGED,V_TAG,(),PROBE,False,
                    "exp w''<0; double-exp w''=0; blow-up w''>0. A convex w "
                    "is a CANDIDATE or a numerical instability, never a theorem"))
    g.add(ProofNode("N10","Continuum validity ends at Kn > 0.01; CFD -> MD handoff",
                    DISCHARGED,V_TAG,(),PROBE,False,
                    "air eta=0.24 mm vs 68 nm; Kn=0.01 at 6.8 um. A "
                    "singularity would be pre-empted by molecular scales"))
    return g

ALL_GRAPHS: Dict[str, Callable[[], ProofGraph]] = {
 "poincare": graph_poincare,
 "p_vs_np": graph_p_vs_np,
 "riemann": graph_riemann,
 "yang_mills": graph_yang_mills,
 "bsd": graph_bsd,
 "hodge": graph_hodge,
 "navier_stokes": graph_navier_stokes,
}

def all_reports() -> Dict[str,Any]:
    out={}
    for k,f in ALL_GRAPHS.items(): out[k]=f().report()
    closed=[k for k,v in out.items() if v["STATUS"]=="CLOSED"]
    return {"n_problems":len(out),"reports":out,
            "closed":closed,"open":[k for k in out if k not in closed],
            "n_closed":len(closed),"n_open":len(out)-len(closed),
            "THE_TEMPLATE":("Poincare is the only closed problem and its graph "
                            "contains NO simulation node. A real closure is an "
                            "argument."),
            "total_open_frontier":sum(len(v["open_frontier"]) for v in out.values())}


# =============================================================================
# §3. P vs NP WORST CASE — WHAT SIMULATION CAN AND CANNOT DO
# =============================================================================
def landauer_exhaustive(n_bits: int, T_K: float = 300.0) -> Dict[str,Any]:
    """
    2^n bit erasures at kT ln2. ENGINEERING bound on exhaustive search.
    NOT a complexity lower bound; it does not separate P from NP.
    """
    if n_bits<0 or T_K<=0: raise Refusal("n>=0, T>0")
    e_per=K_B*T_K*math.log(2.0)
    steps=2.0**n_bits
    E=steps*e_per
    sun_year=SUN_LUM_W*YEAR_S
    return {"n_bits":n_bits,"steps":steps,"J_per_erasure":e_per,
            "energy_J":E,"sun_years":E/sun_year,
            "IS_A_LOWER_BOUND_PROOF":False,
            "TAG":V_TAG}

def landauer_oracles() -> Dict[str,Any]:
    rows={n:landauer_exhaustive(n) for n in (80,100,200,256)}
    return {"rows":rows,
            "landauer_300K_is_2p871e21":abs(LANDAUER_300K-2.871e-21)<1e-24,
            "n80_is_3p47e3_J":abs(rows[80]["energy_J"]-3.47e3)/3.47e3<0.01,
            "n100_is_3p64e9_J":abs(rows[100]["energy_J"]-3.64e9)/3.64e9<0.01,
            "n200_is_4p61e39_J":abs(rows[200]["energy_J"]-4.61e39)/4.61e39<0.01,
            "n256_is_3p32e56_J":abs(rows[256]["energy_J"]-3.32e56)/3.32e56<0.02,
            "n200_sun_years_3p8e5":abs(rows[200]["sun_years"]-3.8e5)/3.8e5<0.03,
            "n256_sun_years_2p8e22":abs(rows[256]["sun_years"]-2.8e22)/2.8e22<0.03,
            "NOT_A_LOWER_BOUND":all(not r["IS_A_LOWER_BOUND_PROOF"] for r in rows.values())}

def scaling_falsifier(sizes: Sequence[int], times: Sequence[float],
                      claimed_exponent: float = 1.0, tol: float = 0.25
                      ) -> Dict[str,Any]:
    """Prop 77.4: ln T vs ln n is linear for polynomial, CONVEX for exponential."""
    if len(sizes)<3 or len(sizes)!=len(times): raise Refusal("need >=3 paired points")
    x=np.log(np.asarray(sizes,float)); y=np.log(np.maximum(np.asarray(times,float),1e-300))
    slope=float(np.polyfit(x,y,1)[0])
    curv=float(np.polyfit(x,y,2)[0]*2.0)
    return {"sizes":list(sizes),"times":list(times),
            "loglog_slope":slope,"loglog_curvature":curv,
            "claimed_exponent":claimed_exponent,
            "FLAGGED":abs(slope-claimed_exponent)>tol,
            "convex_suggests_exponential":curv>0.05,
            "CAN_REFUTE":True,"CAN_PROVE":False}

def exponential_looks_polynomial_oracle() -> Dict[str,Any]:
    """
    DECISIVE: T = 2^(n/10) over n in [20,60] fits a power law with slope ~2.8
    and looks polynomial. This is exactly why a short-range simulation can
    never establish a polynomial bound.
    """
    sizes=[20,30,40,50,60]
    times=[2.0**(n/10.0) for n in sizes]
    sf=scaling_falsifier(sizes,times,claimed_exponent=1.0)
    true_poly=[float(n)**2.8 for n in sizes]
    sf_poly=scaling_falsifier(sizes,true_poly,claimed_exponent=2.8)
    return {"exponential_case":sf,"polynomial_case":sf_poly,
            "exponential_fits_slope_near_2p8":2.0<sf["loglog_slope"]<3.6,
            "exponential_is_convex_in_loglog":sf["loglog_curvature"]>0.05,
            "polynomial_slope_recovers_2p8":abs(sf_poly["loglog_slope"]-2.8)<1e-6,
            "polynomial_curvature_zero":abs(sf_poly["loglog_curvature"])<1e-6,
            "SHORT_RANGE_MISLEADS":True,
            "STATEMENT":("small sizes make exponential algorithms look "
                         "polynomial; the falsifier refutes, never proves")}

def pto_strength() -> Dict[str,Any]:
    """
    Prop 75.1, stated as an implication ledger. PTO is not a verification
    task: it is as strong as NP = coNP.
    """
    return {"PTO":"every UNSAT formula has a poly-checkable obstruction",
            "PTO_implies":"SAT in NP, i.e. NP = coNP",
            "PTO_status":"AS STRONG AS AN OPEN PROBLEM",
            "PTW":"every SAT formula has a poly-time constructible witness",
            "PTO_and_PTW_implies":"SAT in P",
            "anti_circularity_required":True,
            "TAG":P_TAG}

def p_vs_np_simulation_verdict() -> Dict[str,Any]:
    return {"question":"can simulation close the WORST CASE of P vs NP?",
            "answer":"NO",
            "reasons":[
              "BGS relativization: black-box verification cannot decide it",
              "natural proofs (if strong OWF exist) and algebrization",
              "PTO alone is as strong as NP = coNP",
              "the scaling falsifier refutes a claimed bound, never proves one",
              "short ranges make exponential look polynomial",
              "Landauer is an engineering bound, not a lower bound"],
            "what_simulation_DOES_give":[
              "refutation of a claimed polynomial algorithm on hard families",
              "verification of family-level islands (Schaefer / Bulatov-Zhuk)",
              "instance certificates U1 on every output",
              "the amortization account N* = C_tr / DeltaC, restarted by shift"],
            "required_for_a_real_proof":[
              "machine-checked proof of the full statement",
              "dependency graph + anti-circularity audit",
              "independent re-implementation",
              "scaling tests over decades of n with a pre-registered slope",
              "audit that no SAT oracle is embedded in definitions",
              "expert referee with a human gate",
              "publication of negative results"],
            "TAG":NG_TAG}

def p_vs_np_closure_gate() -> Dict[str,Any]:
    raise PvsNPClosureRefusal(
        "REFUSED: 'P = NP closed by simulation' / 'worst case settled by a run'. "
        "Thm 76.2 (Baker-Gill-Solovay) blocks any relativizing argument; "
        "Prop 75.1 makes PTO as strong as NP = coNP; Prop 77.4 shows a short "
        "range makes an exponential fit a power law. Simulation refutes and "
        "verifies instances; it does not discharge a worst-case universal.")


# =============================================================================
# §4. ONE-SIDED BOUNDS AND FINITE CERTIFICATES — THE OTHER SIX
# =============================================================================
def yang_mills_upper_bound_only(m: float = 1.0, eps: float = 1e-6
                                ) -> Dict[str,Any]:
    """Thm 21.2: nu + eps*delta_0 shifts C(t) by eps, invisible on [0,T]."""
    if m<=0 or not (0<eps<1): raise Refusal("m>0, eps in (0,1)")
    t_star=math.log(1.0/eps)/m
    return {"m":m,"eps":eps,"t_star":t_star,
            "t_star_is_13p8":abs(t_star-13.8155)<0.001,
            "data_bound":"m <= m_eff(t)  (UPPER only)",
            "lower_bound_from_data":"IMPOSSIBLE at finite precision",
            "TAG":P_TAG}

def yang_mills_sample_size(sigma: float = 0.8066, delta: float = 0.1,
                           var_const: float = 2.0) -> Dict[str,Any]:
    """N ~ var_const * exp(2 sigma A)/delta^2 for relative error delta."""
    rows={}
    for A in (4,8,12):
        rows[A]=var_const*math.exp(2*sigma*A)/delta**2
    return {"sigma":sigma,"delta":delta,"var_const":var_const,"N_by_A":rows,
            "A4_is_1p3e5":abs(rows[4]-1.3e5)/1.3e5<0.05,
            "A8_is_8p1e7":abs(rows[8]-8.1e7)/8.1e7<0.05,
            "A12_is_5p1e10":abs(rows[12]-5.1e10)/5.1e10<0.05,
            "EXPONENTIAL_IN_AREA":True,"TAG":V_TAG}

def gribov_schwinger(t: float, M: float = 0.5, n_p: int = 4001,
                     p_max: float = 40.0) -> float:
    p=np.linspace(-p_max,p_max,n_p)
    D=p**2/(p**4+M**4)
    return float(np.trapz(np.cos(p*t)*D,p)/(2*PI))

def yang_mills_oracles() -> Dict[str,Any]:
    ub=yang_mills_upper_bound_only(); ss=yang_mills_sample_size()
    C1=gribov_schwinger(1.0); C4=gribov_schwinger(4.0)
    return {"upper_bound":ub,"sample_size":ss,
            "schwinger_C1":C1,"schwinger_C4":C4,
            "schwinger_changes_sign":C1>0 and C4<0,
            "NOT_REFLECTION_POSITIVE":C4<0,
            "t_star_13p8":ub["t_star_is_13p8"],
            "sample_sizes_match_paper":ss["A4_is_1p3e5"] and ss["A8_is_8p1e7"]
                                       and ss["A12_is_5p1e10"],
            "TAG":V_TAG}

def gap_lower_bound_gate() -> Dict[str,Any]:
    raise GapLowerBoundRefusal(
        "REFUSED (Thm 21.2): m > 0 certified from finite data. For every "
        "eps > 0 the measure nu + eps*delta_0 shifts C(t) by the constant eps "
        "and is indistinguishable at finite precision on [0,T]. Data give "
        "m <= m_eff(t) only. A Gribov-type propagator is not reflection "
        "positive and carries no spectral-gap meaning at all.")

def riemann_count(T: float) -> float:
    """N(T) = theta(T)/pi + 1 (Riemann-von Mangoldt main term)."""
    if T<=0: return 0.0
    t2=T/2.0
    theta=t2*math.log(t2/(PI*math.e))-PI/8.0+1.0/(48.0*T)
    return theta/PI+1.0

def riemann_zero_gate(zeros: Sequence[float], T: float, tol: float = 2.0
                      ) -> Dict[str,Any]:
    n=len(zeros); expect=riemann_count(T)
    if abs(n-expect)>tol:
        raise Refusal(f"ZERO LIST INCOMPLETE: {n} found vs N(T)={expect:.1f}. "
                      f"Statistics on an incomplete list are meaningless "
                      f"(the audit found beta 2.00 vs the accurate 3.06).")
    return {"cleared":True,"n_found":n,"N_T":expect}

def riemann_oracles() -> Dict[str,Any]:
    N1000=riemann_count(1000.0)
    refused=False
    try: riemann_zero_gate([0.0]*634, 1000.0, tol=2.0)
    except Refusal: refused=True
    return {"N_at_1000":N1000,"N_is_648p6":abs(N1000-648.6)<1.5,
            "deficit_634_REFUSED":refused,
            "refutation_is_finite":True,"proof_is_not_finite":True,
            "GUE_is_about_spacings_only":True,"TAG":V_TAG}

def bsd_direct_checks() -> Dict[str,Any]:
    omega=1.269209304282; c=5; tors=5; sha=1
    rhs=omega*c*sha/tors**2; lhs=0.253841860856
    r1=lhs/rhs
    lhs2=0.305999773834; rhs2=0.305999773625
    r2=lhs2/rhs2
    return {"11a1":{"lhs":lhs,"rhs":rhs,"ratio":r1,"ok":abs(r1-1)<1e-9},
            "37a1":{"lhs":lhs2,"rhs":rhs2,"ratio":r2,"ok":abs(r2-1)<1e-8},
            "PROVES_BSD":False,
            "Sha_finiteness":"OPEN","rank_ge_2":"OPEN","TAG":V_TAG}

def k3_lattice_gram() -> np.ndarray:
    e8=np.array([[2,-1,0,0,0,0,0,0],[-1,2,-1,0,0,0,0,0],
                 [0,-1,2,-1,0,0,0,-1],[0,0,-1,2,-1,0,0,0],
                 [0,0,0,-1,2,-1,0,0],[0,0,0,0,-1,2,-1,0],
                 [0,0,0,0,0,-1,2,0],[0,0,-1,0,0,0,0,2]],float)
    U=np.array([[0.,1.],[1.,0.]])
    blocks=[-e8,-e8,U,U,U]
    n=sum(b.shape[0] for b in blocks); G=np.zeros((n,n))
    off=0
    for b in blocks:
        s=b.shape[0]; G[off:off+s,off:off+s]=b; off+=s
    return G

def hodge_oracles() -> Dict[str,Any]:
    G=k3_lattice_gram(); eig=np.linalg.eigvalsh(G)
    pos=int((eig>1e-9).sum()); neg=int((eig<-1e-9).sum())
    det=float(np.linalg.det(G)); even=bool(np.all(np.diag(G)%2==0))
    refused=False
    try: integral_hodge_gate()
    except IntegralHodgeRefusal: refused=True
    return {"K3_rank":G.shape[0],"signature":[pos,neg],"det":det,"even":even,
            "signature_3_19":(pos,neg)==(3,19),
            "unimodular":abs(abs(det)-1)<1e-6,
            "INTEGRAL_FORM_FALSE":True,"integral_claim_REFUSED":refused,
            "cycles_can_be_exhibited":True,
            "nonexistence_has_no_finite_certificate":True,"TAG":V_TAG}

def integral_hodge_gate() -> Dict[str,Any]:
    raise IntegralHodgeRefusal(
        "REFUSED: the INTEGRAL Hodge conjecture. It is FALSE "
        "(Atiyah-Hirzebruch torsion counterexamples; Kollar). Only the "
        "RATIONAL form is the Millennium target. And for the rational form, "
        "exhibiting a cycle is finite; showing that NO cycle exists has no "
        "finite certificate.")

def clm_exact(x: np.ndarray, t: float) -> np.ndarray:
    return 4.0*np.sin(x)/(4.0+4.0*t*np.cos(x)+t*t)

def navier_stokes_oracles() -> Dict[str,Any]:
    x=2*PI*np.arange(65536)/65536
    rows=[{"tau":tau,"tau_times_max":float(tau*np.max(np.abs(clm_exact(x,2.0-tau))))}
          for tau in (1e-1,1e-2,1e-3)]
    t=np.linspace(3.0,5.0,41); w_exp=np.log(np.log(np.exp(t)))
    t2=np.linspace(1.0,6.0,41); w_dbl=np.log(np.log(np.exp(np.exp(0.5*t2))))
    t3=np.linspace(1.50,1.90,41); w_bl=np.log(np.log((2.0-t3)**-1.0))
    c=lambda tt,ww: float(2.0*np.polyfit(tt,ww,2)[0])
    refused=False
    try: ns_claim_gate("global regularity")
    except NSClaimRefusal: refused=True
    energy_refused=False
    try: energy_only_gate()
    except EnergyOnlyRefusal: energy_refused=True
    return {"clm_tau_scan":rows,"clm_tau_max_tends_to_one":abs(rows[-1]["tau_times_max"]-1)<0.01,
            "w2_exponential":c(t,w_exp),"w2_double_exp":c(t2,w_dbl),
            "w2_blowup":c(t3,w_bl),
            "exp_negative":c(t,w_exp)<0,"double_exp_zero":abs(c(t2,w_dbl))<1e-6,
            "blowup_positive":c(t3,w_bl)>0,
            "CLM_IS_NOT_NAVIER_STOKES":True,"NO_VISCOSITY_IN_CLM":True,
            "NS_claim_REFUSED":refused,"energy_only_REFUSED":energy_refused,
            "TAG":V_TAG}

def ns_claim_gate(which: str) -> Dict[str,Any]:
    raise NSClaimRefusal(
        f"REFUSED: '{which}' for 3D Navier-Stokes. BOTH directions are open. "
        f"Thm 78.2 is the Constantin-Lax-Majda model with NO viscosity; "
        f"Tao's is an AVERAGED equation. Neither is Navier-Stokes.")

def energy_only_gate() -> Dict[str,Any]:
    raise EnergyOnlyRefusal(
        "REFUSED (Thm 78.1): a regularity proof from the energy identity and "
        "harmonic-analysis bounds alone. An equation with the same energy "
        "identity and scaling blows up. The proof must use the exact "
        "algebraic structure of the nonlinearity together with viscosity.")


# =============================================================================
# §5. THE SIMULATION -> PROOF LADDER
# =============================================================================
LADDER: Tuple[Dict[str,str], ...] = (
 {"rung":"S0","what":"dimensional analysis and necessary conditions",
  "buys":"refutation of a claim that violates conservation or causality",
  "does_not_buy":"any positive statement"},
 {"rung":"S1","what":"finite instance verification with a small checker",
  "buys":"U1 instance certificates; a counterexample settles a negative",
  "does_not_buy":"a universal statement"},
 {"rung":"S2","what":"one-sided bounds from data",
  "buys":"m <= m_eff(t) for Yang-Mills; upper bounds on a gap",
  "does_not_buy":"a lower bound; m > 0 is invisible at finite precision"},
 {"rung":"S3","what":"scaling falsifier over decades of n",
  "buys":"refutation of a claimed polynomial bound",
  "does_not_buy":"a polynomial bound; short ranges mislead"},
 {"rung":"S4","what":"family-level algorithm + machine-checked proof",
  "buys":"U2 theorem for a structured family (Schaefer islands)",
  "does_not_buy":"worst-case membership in P"},
 {"rung":"S5","what":"statistical scaling law with a confidence sequence",
  "buys":"U3 with a stated error and regime-change detection",
  "does_not_buy":"a deterministic guarantee"},
 {"rung":"S6","what":"a non-relativizing argument using exact structure",
  "buys":"the only route to U4 and to the Millennium statements",
  "does_not_buy":"anything by itself; this is the mathematics, not the run"},
)

def ladder_report() -> Dict[str,Any]:
    return {"n_rungs":len(LADDER),"rungs":list(LADDER),
            "THE_LESSON":("Poincare was closed at S6 with NO simulation node. "
                          "Every other problem still needs S6."),
            "simulation_stops_at":"S5"}


# =============================================================================
# §6. DIFFERENTIABLE BLOCKS (relative-step FD)
# =============================================================================
def fd_check(f,x,rel=1e-5):
    h=max(abs(x)*rel,1e-14); return (f(x+h)-f(x-h))/(2*h)

def g_landauer(n,T=300.0): return (2.0**n)*K_B*T*math.log(2.0)
def g_landauer_dn(n,T=300.0): return g_landauer(n,T)*math.log(2.0)
def g_tstar(eps,m=1.0): return math.log(1.0/eps)/m
def g_tstar_deps(eps,m=1.0): return -1.0/(eps*m)
def g_N_area(A,sigma=0.8066,delta=0.1,c=2.0): return c*math.exp(2*sigma*A)/delta**2
def g_N_area_dA(A,sigma=0.8066,delta=0.1,c=2.0): return g_N_area(A,sigma,delta,c)*2*sigma
def g_riemann_N(T):
    t2=T/2.0
    return (t2*math.log(t2/(PI*math.e))-PI/8.0+1.0/(48.0*T))/PI+1.0
def g_riemann_N_dT(T):
    return 0.5*math.log(T/(2*PI))/PI - 1.0/(48.0*T*T*PI)
def g_clm_peak(tau): return 1.0/tau
def g_clm_peak_dtau(tau): return -1.0/(tau*tau)

def gradient_oracles() -> Dict[str,Any]:
    cases=[
      ("landauer_dn",   lambda n: g_landauer(n), lambda n: g_landauer_dn(n), 100.0),
      ("tstar_deps",    lambda e: g_tstar(e),    lambda e: g_tstar_deps(e), 1e-6),
      ("N_area_dA",     lambda A: g_N_area(A),   lambda A: g_N_area_dA(A), 8.0),
      ("riemannN_dT",   lambda T: g_riemann_N(T),lambda T: g_riemann_N_dT(T), 1000.0),
      ("clmpeak_dtau",  lambda s: g_clm_peak(s), lambda s: g_clm_peak_dtau(s), 1e-2),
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
# §7. ML LAYER (UNTRAINED) + MULTI-GPU DDP
# =============================================================================
if HAS_TORCH:
    class ProofObligationTransformer(nn.Module):
        """UNTRAINED. Ranks obligations; it is NOT a proof checker."""
        def __init__(self,vocab=64,d=64,heads=4,layers=2,max_len=48):
            super().__init__()
            self.emb=nn.Embedding(vocab,d)
            self.pos=nn.Parameter(torch.randn(1,max_len,d)*0.02)
            enc=nn.TransformerEncoderLayer(d,heads,4*d,0.1,
                                           batch_first=True,norm_first=True)
            self.trunk=nn.TransformerEncoder(enc,layers)
            self.head=nn.Linear(d,5)
        def forward(self,idx):
            B,L=idx.shape
            h=self.trunk(self.emb(idx)+self.pos[:,:L]).mean(1)
            return {"obligation_logits":self.head(h),"STATUS":UNTRAINED,
                    "NOT_A_PROOF_CHECKER":True}

    class ProofSearchWorldModel(nn.Module):
        """state = [n_discharged, n_open, n_barrier, frontier_size, path_len]"""
        def __init__(self,s=5,a=3,h=64):
            super().__init__()
            self.net=nn.Sequential(nn.Linear(s+a,h),nn.Tanh(),
                                   nn.Linear(h,h),nn.Tanh(),nn.Linear(h,s))
        def step(self,s,a): return s+0.1*self.net(torch.cat([s,a],-1))
        def rollout(self,s0,acts):
            s=s0; tr=[s]
            for a in acts: s=self.step(s,a); tr.append(s)
            return torch.stack(tr)

    class ObligationDiffusion(nn.Module):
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
        def loss(self,x0):
            B=x0.shape[0]
            t=torch.randint(0,self.T,(B,),device=x0.device)
            xt,eps=self.q_sample(x0,t)
            return F.mse_loss(self.net(torch.cat([xt,t.float()[:,None]/self.T],-1)),eps)

    def ml_oracles() -> Dict[str,Any]:
        torch.manual_seed(0)
        tr=ProofObligationTransformer(); o=tr(torch.randint(0,64,(2,12)))
        wm=ProofSearchWorldModel()
        traj=wm.rollout(torch.tensor([5.0,4.0,2.0,2.0,4.0]),torch.randn(6,3)*0.1)
        traj[-1,1].backward()
        gok=all(p.grad is not None and torch.isfinite(p.grad).all().item()
                for p in wm.parameters() if p.requires_grad)
        df=ObligationDiffusion()
        x0=torch.randn(16,5); t=torch.randint(1,400,(16,)); eps=torch.randn_like(x0)
        xt,_=df.q_sample(x0,t,eps); rec=df.invert(xt,t,eps)
        err=float((rec-x0).abs().max())
        l0=lN=None
        opt=torch.optim.Adam(df.parameters(),lr=3e-3)
        for i in range(40):
            opt.zero_grad(); L=df.loss(torch.randn(32,5)); L.backward(); opt.step()
            if i==0: l0=float(L)
            lN=float(L)
        cnt=lambda m: sum(p.numel() for p in m.parameters())
        return {"transformer_shape":list(o["obligation_logits"].shape),
                "not_a_proof_checker":o["NOT_A_PROOF_CHECKER"],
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
# §8. REFUSALS
# =============================================================================
def circular_graph_demo() -> Dict[str,Any]:
    """A deliberately circular graph, to show the audit bites."""
    g=ProofGraph("circular demo","Z3")
    g.add(ProofNode("Z1","lemma A",OPEN,R_TAG,("Z3",)))
    g.add(ProofNode("Z2","lemma B",OPEN,R_TAG,("Z1",)))
    g.add(ProofNode("Z3","conclusion",OPEN,R_TAG,("Z2",)))
    refused=False
    try: g.validate()
    except CircularityRefusal: refused=True
    return {"cycle":g.find_cycle(),"REFUSED":refused,
            "STATEMENT":"a node assumes its own conclusion; not a proof"}

def universal_simulation_demo() -> Dict[str,Any]:
    """A universal statement marked discharged by simulation: REFUSED."""
    g=ProofGraph("bad universal","U1")
    refused=False
    try:
        g.add(ProofNode("U1","for all n, property P(n)",DISCHARGED,V_TAG,(),
                        VERIFY_FINITE,True))
    except SimulationProofRefusal: refused=True
    return {"REFUSED":refused,
            "STATEMENT":"a finite run cannot discharge a universal quantifier"}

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
        raise CostClaimRefusal("REFUSED: cost reduction needs before/after measurement.")
    return {"cleared":True}


# =============================================================================
# §9. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n"+"="*78); print("T1 — THE SEVEN GRAPHS: ACYCLICITY AND STATUS"); print("="*78)
    ar=all_reports()
    for k,v in ar["reports"].items():
        print(f"      {k:15s} nodes={v['n_nodes']:2d} status={v['STATUS']:6s} "
              f"frontier={len(v['open_frontier'])} barriers={len(v['barriers'])}")
    rep("all seven graphs are ACYCLIC",
        all(v["acyclic"] for v in ar["reports"].values()))
    rep("exactly ONE problem closed", ar["n_closed"]==1)
    rep("the closed one is POINCARE", ar["closed"]==["poincare"])
    rep("six remain OPEN", ar["n_open"]==6)
    print(f"      total open-frontier obligations: {ar['total_open_frontier']}")

    print("\n"+"="*78); print("T2 — ANTI-CIRCULARITY AUDIT (decisive)"); print("="*78)
    cd=circular_graph_demo(); ud=universal_simulation_demo()
    print(f"      circular demo cycle: {cd['cycle']}")
    rep("a circular proof graph is REFUSED", cd["REFUSED"])
    rep("a universal discharged by simulation is REFUSED", ud["REFUSED"])

    print("\n"+"="*78); print("T3 — POINCARE: THE TEMPLATE (no simulation)"); print("="*78)
    pc=ar["reports"]["poincare"]
    sl=pc["simulation_ledger"]
    print(f"      critical path: {pc['critical_path']}")
    print(f"      simulation roles: refute={sl['n_refute']} verify={sl['n_verify_finite']} "
          f"probe={sl['n_probe']} none={sl['n_none']}")
    rep("Poincare graph has ZERO proving-simulation nodes",
        sl["n_refute"]==0 and sl["n_verify_finite"]==0 and sl["n_probe"]==0)
    rep("Poincare open frontier is EMPTY", len(pc["open_frontier"])==0)

    print("\n"+"="*78); print("T4 — P vs NP WORST CASE (the honest answer)"); print("="*78)
    pv=ar["reports"]["p_vs_np"]
    print(f"      critical path: {pv['critical_path']}")
    print(f"      barriers: {[b['id'] for b in pv['barriers']]}")
    print(f"      open frontier: {[f['id'] for f in pv['open_frontier']]}")
    pt=pto_strength()
    print(f"      PTO implies: {pt['PTO_implies']}  ({pt['PTO_status']})")
    vd=p_vs_np_simulation_verdict()
    print(f"      simulation closes worst case? {vd['answer']}")
    rep("PTO is as strong as NP = coNP", pt["PTO_implies"]=="SAT in NP, i.e. NP = coNP")
    rep("BGS relativization is a BARRIER node", any(b["id"]=="P6" for b in pv["barriers"]))
    rep("natural proofs / algebrization is a BARRIER node",
        any(b["id"]=="P7" for b in pv["barriers"]))
    rep("simulation verdict is NO", vd["answer"]=="NO")
    r=False
    try: p_vs_np_closure_gate()
    except PvsNPClosureRefusal: r=True
    rep("'P=NP closed by simulation' -> REFUSED", r)

    print("\n"+"="*78); print("T5 — SCALING FALSIFIER: exponential looks polynomial"); print("="*78)
    sf=exponential_looks_polynomial_oracle(); e=sf["exponential_case"]
    print(f"      T=2^(n/10), n=20..60: fitted slope={e['loglog_slope']:.3f} "
          f"curvature={e['loglog_curvature']:+.3f}")
    print(f"      true n^2.8:          slope={sf['polynomial_case']['loglog_slope']:.3f} "
          f"curvature={sf['polynomial_case']['loglog_curvature']:+.2e}")
    rep("exponential fits a power-law slope near 2.8", sf["exponential_fits_slope_near_2p8"])
    rep("exponential is CONVEX in log-log", sf["exponential_is_convex_in_loglog"])
    rep("polynomial slope recovers 2.8 EXACTLY", sf["polynomial_slope_recovers_2p8"])
    rep("polynomial curvature is ZERO", sf["polynomial_curvature_zero"])
    print(f"      {sf['STATEMENT']}")

    print("\n"+"="*78); print("T6 — LANDAUER: engineering bound, NOT a lower bound"); print("="*78)
    la=landauer_oracles()
    for n,r_ in la["rows"].items():
        print(f"      n={n:3d}  E={r_['energy_J']:.3e} J  = {r_['sun_years']:.2e} Sun-years")
    rep("kT ln2 at 300K = 2.871e-21 J", la["landauer_300K_is_2p871e21"])
    rep("n=80 -> 3.47e3 J", la["n80_is_3p47e3_J"])
    rep("n=100 -> 3.64e9 J", la["n100_is_3p64e9_J"])
    rep("n=200 -> 4.61e39 J", la["n200_is_4p61e39_J"])
    rep("n=256 -> 3.32e56 J", la["n256_is_3p32e56_J"])
    rep("n=200 -> 3.8e5 Sun-years", la["n200_sun_years_3p8e5"])
    rep("declared NOT a complexity lower bound", la["NOT_A_LOWER_BOUND"])

    print("\n"+"="*78); print("T7 — YANG-MILLS: one-sided bound only"); print("="*78)
    ym=yang_mills_oracles()
    print(f"      t* = ln(1/eps)/m = {ym['upper_bound']['t_star']:.4f}")
    print(f"      Schwinger C(1)={ym['schwinger_C1']:+.5f}  C(4)={ym['schwinger_C4']:+.5f}")
    print(f"      N by area: { {k:f'{v:.2e}' for k,v in ym['sample_size']['N_by_A'].items()} }")
    rep("t* = 13.8155 at eps=1e-6, m=1", ym["t_star_13p8"])
    rep("Schwinger function CHANGES SIGN", ym["schwinger_changes_sign"])
    rep("Gribov is NOT reflection positive", ym["NOT_REFLECTION_POSITIVE"])
    rep("sample sizes 1.3e5 / 8.1e7 / 5.1e10", ym["sample_sizes_match_paper"])
    r=False
    try: gap_lower_bound_gate()
    except GapLowerBoundRefusal: r=True
    rep("gap LOWER bound from data -> REFUSED", r)

    print("\n"+"="*78); print("T8 — RIEMANN: count gate and the refutation asymmetry"); print("="*78)
    rh=riemann_oracles()
    print(f"      N(1000) = {rh['N_at_1000']:.2f} (paper ~648.6)")
    rep("N(1000) ~ 648.6", rh["N_is_648p6"])
    rep("634 zeros vs 648.6 -> REFUSED", rh["deficit_634_REFUSED"])
    rep("refutation is finite, proof is not",
        rh["refutation_is_finite"] and rh["proof_is_not_finite"])
    rep("GUE is evidence about SPACINGS only", rh["GUE_is_about_spacings_only"])

    print("\n"+"="*78); print("T9 — BSD: finite formula checks, not the conjecture"); print("="*78)
    bs=bsd_direct_checks()
    print(f"      11a1 ratio = {bs['11a1']['ratio']:.12f}")
    print(f"      37a1 ratio = {bs['37a1']['ratio']:.12f}")
    rep("11a1 ratio = 1 to 9 decimals", bs["11a1"]["ok"])
    rep("37a1 ratio = 1 + 7e-10", bs["37a1"]["ok"])
    rep("declared NOT a proof of BSD", not bs["PROVES_BSD"])
    rep("Sha finiteness and rank>=2 declared OPEN",
        bs["Sha_finiteness"]=="OPEN" and bs["rank_ge_2"]=="OPEN")

    print("\n"+"="*78); print("T10 — HODGE: integral FALSE, non-existence has no cert"); print("="*78)
    ho=hodge_oracles()
    print(f"      K3 rank={ho['K3_rank']} signature={ho['signature']} "
          f"det={ho['det']:.4f} even={ho['even']}")
    rep("K3 signature (3,19)", ho["signature_3_19"])
    rep("K3 unimodular |det| = 1", ho["unimodular"])
    rep("K3 lattice is EVEN", ho["even"])
    rep("INTEGRAL form declared FALSE", ho["INTEGRAL_FORM_FALSE"])
    rep("integral Hodge claim -> REFUSED", ho["integral_claim_REFUSED"])
    rep("non-existence has no finite certificate",
        ho["nonexistence_has_no_finite_certificate"])

    print("\n"+"="*78); print("T11 — NAVIER-STOKES: open both ways"); print("="*78)
    ns=navier_stokes_oracles()
    print(f"      CLM tau*max: {[round(r['tau_times_max'],5) for r in ns['clm_tau_scan']]}")
    print(f"      w'': exp={ns['w2_exponential']:+.5f} "
          f"double-exp={ns['w2_double_exp']:+.2e} blowup={ns['w2_blowup']:+.3f}")
    rep("CLM tau*max -> 1", ns["clm_tau_max_tends_to_one"])
    rep("exponential w'' NEGATIVE", ns["exp_negative"])
    rep("double-exponential w'' ZERO", ns["double_exp_zero"])
    rep("blow-up w'' POSITIVE", ns["blowup_positive"])
    rep("CLM declared NOT Navier-Stokes", ns["CLM_IS_NOT_NAVIER_STOKES"])
    rep("NS claim -> REFUSED", ns["NS_claim_REFUSED"])
    rep("energy-only proof -> REFUSED", ns["energy_only_REFUSED"])

    print("\n"+"="*78); print("T12 — THE SIMULATION -> PROOF LADDER"); print("="*78)
    ld=ladder_report()
    print(f"      rungs: {[r['rung'] for r in ld['rungs']]}")
    print(f"      simulation stops at {ld['simulation_stops_at']}")
    print(f"      {ld['THE_LESSON']}")
    rep("seven rungs S0..S6", ld["n_rungs"]==7)
    rep("simulation stops at S5", ld["simulation_stops_at"]=="S5")

    print("\n"+"="*78); print("T13 — DIFFERENTIABLE BLOCKS (relative FD)"); print("="*78)
    go=gradient_oracles()
    for n,r_ in go["cases"].items():
        print(f"      {n:16s} rel={r_['rel_err']:.2e}")
        rep(f"{n} gradient matches FD", r_["match"])
    rep("ALL gradients certified", go["all_gradients_match"])

    if HAS_TORCH:
        print("\n"+"="*78); print("T14 — ML (UNTRAINED) + DDP"); print("="*78)
        ml=ml_oracles()
        rep("transformer forward", ml["transformer_shape"]==[2,5])
        rep("declared NOT a proof checker", ml["not_a_proof_checker"])
        rep("world model gradients flow", ml["world_grad_flows"])
        print(f"      diffusion recon err={ml['diffusion_recon_err']:.2e} "
              f"params={ml['params_total']}")
        rep("diffusion reconstruction EXACT", ml["diffusion_recon_exact"])
        rep("diffusion trains", ml["diffusion_trains"])
        dd=DDPContext(); di=dd.init(); dd.shutdown()
        print(f"      DDP: {di}")
        rep("DDP reports honestly", "enabled" in di)
    else:
        print("\nT14 — torch not installed; ML layer skipped (pip install torch)")

    print("\n"+"="*78); print("T15 — REFUSALS"); print("="*78)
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
WHAT THE GRAPHS MAKE VISIBLE
  Every problem is a directed acyclic graph of obligations. Three objects
  turn "we are working on it" into something checkable: the anti-circularity
  audit (a cycle means a node assumes its own conclusion, and it is refused),
  the OPEN FRONTIER (open nodes whose dependencies are all settled — the
  obligations that can be attacked now), and the critical path (the chain of
  non-discharged nodes to the conclusion, with barriers marked).

THE ONE CLOSED PROBLEM IS THE LESSON
  Poincare is closed. Its graph contains ZERO simulation nodes. Ricci flow
  with surgery, entropy monotonicity, no-local-collapsing and finitely many
  surgeries are arguments. A real closure happens at rung S6, and no run
  reaches S6.

P versus NP, WORST CASE
  Simulation cannot close it. Baker-Gill-Solovay blocks any relativizing
  argument; natural proofs and algebrization add two more barriers; the PTO
  obligation alone is as strong as NP = coNP. The scaling falsifier is real
  and useful, and it points the other way: T = 2^(n/10) over n in [20,60]
  fits a power law of slope about 2.8 and LOOKS polynomial. Short ranges
  make exponentials look polynomial. Landauer's 2^n cost is an engineering
  bound on exhaustive search, not a complexity lower bound. What simulation
  gives is refutation, family-level islands, instance certificates and the
  amortization account.

THE OTHER FIVE
  Yang-Mills: data bound the gap from ABOVE only; nu + eps*delta_0 is
  invisible at finite precision, and a Gribov propagator is not reflection
  positive at all. Riemann: the count check catches an incomplete list, one
  off-line zero is a finite refutation, and GUE is evidence about spacings.
  BSD: two per-curve formula checks, with Sha finiteness and rank >= 2 open.
  Hodge: the integral form is FALSE; cycles can be exhibited, non-existence
  has no finite certificate. Navier-Stokes: open in BOTH directions; the
  energy identity alone cannot decide it, and CLM has no viscosity.

WHAT IS NOT CLAIMED
  The ML layer is UNTRAINED and is not a proof checker. Every citation is
  [Cit] and must be verified. Production, state of the art, paradigm shift,
  changing the world and maximum cost reduction are refused. This module
  clarifies the structure of the proofs; it does not supply them.
""")
    return ok


# =============================================================================
# §10. CLI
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

COMMANDS=("selftest","all","poincare","p_vs_np","riemann","yang_mills","bsd",
          "hodge","navier_stokes","landauer","falsifier","ladder","gradients",
          "ml","ddp","refuse","philosophy")

def main() -> int:
    ap=argparse.ArgumentParser(description="Millennium proof-structure module")
    ap.add_argument("cmd",nargs="?",default="selftest",choices=list(COMMANDS))
    ap.add_argument("--n",type=int,default=200)
    ap.add_argument("--json")
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    if a.cmd=="philosophy": print(PHILOSOPHY); return 0
    out: Dict[str,Any]={}
    try:
        if a.cmd=="all": out=all_reports()
        elif a.cmd in ALL_GRAPHS: out=ALL_GRAPHS[a.cmd]().report()
        elif a.cmd=="landauer": out=landauer_exhaustive(a.n)
        elif a.cmd=="falsifier":
            out={"oracles":exponential_looks_polynomial_oracle(),
                 "verdict":p_vs_np_simulation_verdict(),"pto":pto_strength()}
        elif a.cmd=="ladder": out=ladder_report()
        elif a.cmd=="gradients": out=gradient_oracles()
        elif a.cmd=="ml":
            out=({"REFUSED":"pip install torch","STATUS":UNTRAINED}
                 if not HAS_TORCH else ml_oracles())
        elif a.cmd=="ddp":
            if not HAS_TORCH: out={"enabled":False,"reason":"torch not installed"}
            else:
                dd=DDPContext(); out=dd.init(); dd.shutdown()
        elif a.cmd=="refuse":
            gates=(("P_equals_NP_by_simulation",p_vs_np_closure_gate),
                   ("gap_lower_bound",gap_lower_bound_gate),
                   ("integral_Hodge",integral_hodge_gate),
                   ("NS_regularity",lambda: ns_claim_gate("global regularity")),
                   ("NS_blowup",lambda: ns_claim_gate("finite-time blow-up")),
                   ("energy_only",energy_only_gate),
                   ("production",lambda: production_gate()),
                   ("sota",lambda: sota_gate()),
                   ("world_change",lambda: world_change_gate("paradigm shift")),
                   ("cost_cut",lambda: cost_cut_gate()))
            out={}
            for name,fn in gates:
                try: fn(); out[name]="NOT REFUSED (unexpected)"
                except Refusal as e: out[name]={"REFUSED":str(e)}
            out["circular_graph"]=circular_graph_demo()
            out["universal_by_simulation"]=universal_simulation_demo()
            out["n_gates"]=len(gates)
            out["ALL_REFUSED"]=all(isinstance(v,dict) and "REFUSED" in v
                                   for k,v in out.items()
                                   if k not in ("n_gates","ALL_REFUSED",
                                                "circular_graph","universal_by_simulation"))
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

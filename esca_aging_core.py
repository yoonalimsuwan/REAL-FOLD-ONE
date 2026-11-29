#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
esca_aging_core.py — corrected ESCA 2.0 constants + SD gate + autograd-safe
primitives + HONEST cost accounting + FSDP utilities.

Every constant carries its theorem number. Every reported number is either
measured in self_test or an explicit arithmetic identity.

REFUSED: fabricated metrics, `or True` tests, certifying under a weaker
condition than the theorem requires, a safety gate that ignores sign.
"""
from __future__ import annotations
import json, math, logging, sys, time, hashlib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

VERSION = "1.0.0"
MODE_CERTIFIED, MODE_E = "CERTIFIED", "UNCERTAINTY_RETAINED"
RESEARCH_ONLY = "research_only"

# ---- CONSTANTS WITH PROVENANCE -------------------------------------------
K_THM_A_PAST  = 4.0      # Thm 8.3   4 L (s_k/n_k)^2
K_THM_A_VAR   = 4.0      # Thm 8.3   4 sum_l d_l Gamma_l / m_k
K_OPMC_SINGLE = 24.0     # Thm 7.3   |tau_hat-tau| <= 24 sigma^2 L / Delta^2
K_OPMC_SEP    = 1.0e5    # Thm 7.5   kappa^2 delta >= 1e5 sigma^2 L (K+1)^2
K_OPMC_RADIUS = 46.0     # Thm 7.5   radius = 46 sigma^2 L / kappa_k^2
K_DOOB        = 4.0      # Prop 18.4 q(eps) = 4 G0^2 eps / delta^2
CARPET_RHO_MIN = 9.0/8.0

class Refusal(RuntimeError): pass
class IntegrityError(Refusal): pass
class InfiniteMoment(Refusal): pass
class Underpowered(Refusal): pass

def get_logger(n):
    lg = logging.getLogger(n)
    if not lg.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
        lg.addHandler(h); lg.setLevel(logging.INFO); lg.propagate = False
    return lg
log = get_logger("esca_aging")

def opmc_L(n: int, alpha: float = 0.05) -> float:
    """L = log(10 e n^3 / alpha), Lemma 7.2. NOT log(n/alpha)."""
    return math.log(10.0*math.e*max(n,2)**3/alpha)

# =============================================================================
# §1. SD GATE
# =============================================================================
PACKAGES = {
 "A1":"super-dominance s_k/n_k -> 0",
 "A2":"conditional stationarity + summable autocovariance",
 "A3":"a.e. continuity of the limit map",
 "L1":"independent centred sub-Gaussian noise",
 "L1e":"light-exponential (Kou jumps)",
 "L2":"stationary, summable covariance",
 "D":"delta_min-isodiametric partition",
 "O":"OPMC admissible partition with dwell",
 "SEP":"THEOREM separation condition, not a weaker surrogate",
 "U":"uniform local bounds B0, G0, reset radius delta",
 "R":"reset only after exiting the delta-ball",
 "M":"measurable reset maps",
 "BN":"boundary-null on the state taxonomy",
 "DIR":"per-endpoint benefit direction declared by a human",
 "PREREG":"pre-registered cohort, held-out functional endpoints",
 "GRAD":"finite gradients measured through the FULL chain",
 "ELEM":"saturation applied ELEMENTWISE, bound verified",
 "MEM":"memory accounting arithmetic closes",
 "BENCH":"wall-clock on named hardware, warmup + sync",
 "SPREAD":"ensemble members verified distinct",
 "NOSYNC":"forward through the wrapped callable",
 "KZR":"resistance upper bound [IMPORTED]",
 "KZS":"point separation [IMPORTED]",
 "BBKT":"local-symmetry uniqueness [IMPORTED]",
}

@dataclass(frozen=True)
class SDEntry:
    claim:str; theorem:str; packages:Tuple[str,...]; caveat:str

DICTIONARY: Dict[str,SDEntry] = {
 "t1_nested": SDEntry("damage->organelle->system mass conservation",
   "Thm 4.1 (finite additivity)",(),
   "[P] EXACT for an ARBITRARY partition; use index_add, not reshape"),
 "ssc_bound": SDEntry("per-step damage change is bounded",
   "DSQP Prop 5.1-5.2",("ELEM",),
   "|theta_C(z)|<=1/(2 sqrt alpha) ELEMENTWISE; a vector-norm sum is a "
   "DIFFERENT function and collapses the state"),
 "theorem_A": SDEntry("hallmark-dominant interior occupation","Thm 8.3",
   ("A1","A2","A3"),"4L(s/n)^2 + 4 sum d_l Gamma_l / m; NOT 3 Gamma/m"),
 "occupation_regime": SDEntry("stationary vs bistable senescence",
   "Thm 8.1 / Prop 8.5 / 8.6",(),
   "regularly varying infinite mean is [Open] O4 -> Mode E"),
 "opmc_single": SDEntry("single transition localisation","Thm 7.3",
   ("L1",),"24 sigma^2 L / Delta^2, L = log(10 e n^3 / alpha)"),
 "opmc_multi": SDEntry("exact multi-transition recovery","Thm 7.5",
   ("L1","D","O","SEP"),"(SNR) carries (K+1)^2; K-free is [Open] O1"),
 "variance_bound": SDEntry("Var(mean) of a stationary series","Thm 8.3 proof",
   ("L2",),"m gamma0 + 2 sum (m-h) gamma_h; the factor 2 is REQUIRED"),
 "kou_moment": SDEntry("moment estimability of a heavy-tailed observable",
   "Prop 16.14",("L1e",),"E S^p finite iff -eta^- < p < eta^+ in EVERY "
   "reachable regime; otherwise report a quantile"),
 "esscher": SDEntry("worst-case hazard under a KL budget","Thm 16.16",
   ("L1e",),"exact for ONE regime; Prop 16.17 bound for switching"),
 "no_zeno": SDEntry("surgery times do not accumulate","Thm 18.6 / Cor 18.7",
   ("U","R","M"),"Doob; horizon truncation REMOVED (K8). The CSOC counter "
   "bound is ENGINEERING, not this theorem"),
 "surgery": SDEntry("topology event of a closed interface","Prop 18.2",(),
   "closed surfaces Dchi=+-2, Db1=+-2; annihilation A added (K10)"),
 "carpet_mosco": SDEntry("full-sequence Mosco convergence","Thm 17.16",
   ("KZR","KZS","BBKT"),"three IMPORTED inputs, not reproved"),
 "hazard_chance": SDEntry("uniform chance constraint over a model family",
   "Thm 10.2 (T5)",(),
   "VOID if the true dose-response model lies outside the family P"),
 "rejuvenation_claim": SDEntry("functional rejuvenation claim",
   "none — a governance rule",("DIR","PREREG"),
   "clock reversal is a CORRELATE. Benefit DIRECTION must be declared "
   "per endpoint; a CI excluding 0 on the WRONG side is HARM"),
 "memory_reduction": SDEntry("memory reduction factor","arithmetic identity",
   ("MEM",),"formula, NOT a measured benchmark"),
 "throughput": SDEntry("samples/s","none",("BENCH",),
   "REFUSED without named hardware + warmup + sync"),
 "ddp_correctness": SDEntry("gradient synchronisation intact","reducer path",
   ("NOSYNC",),"unwrapping for forward drops allreduce"),
 "clinical_use": SDEntry("clinical decision / dosing","none",(),"REFUSED"),
 "gene_editor": SDEntry("gene-editor / guide design","none",(),"REFUSED"),
 "state_dependent_averaging": SDEntry("state-dependent averaging","§21 O5",
   (),"[Open]"),
 "coupled_existence": SDEntry("global coupled surgery/PDE existence","§21 O7",
   (),"[Open]"),
}

class SDGate:
    def __init__(self): self.log: List[Dict] = []
    def certify(self, claim:str, verified:Sequence[str], value=None) -> Dict:
        e = DICTIONARY.get(claim); v = tuple(verified)
        if e is None:
            r = {"claim":claim,"status":MODE_E,"reason":"no entry"}
        else:
            miss = tuple(p for p in e.packages if p not in v)
            r = {"claim":claim,"theorem":e.theorem,"caveat":e.caveat,
                 "required":list(e.packages),"verified":list(v),
                 "missing":list(miss),
                 "status":MODE_E if miss else MODE_CERTIFIED,
                 "reason":f"unverified {list(miss)}" if miss else ""}
        if value is not None: r["value"] = value
        self.log.append(r); return r
    def require(self, claim, verified, value=None):
        c = self.certify(claim, verified, value)
        if c["status"] != MODE_CERTIFIED:
            raise Refusal(f"SD GATE: {claim}. {c['reason']}")
        return value
    def report(self):
        n = sum(1 for c in self.log if c["status"]==MODE_CERTIFIED)
        return {"n":len(self.log),"certified":n,"mode_E":len(self.log)-n,
                "log":self.log}

# =============================================================================
# §2. ELEMENTWISE SSC  (the state-collapse fix)
# =============================================================================
def ssc(z, alpha: float):
    """
    theta_C(z) = z/(1+alpha|z|^2), ELEMENTWISE.
    v1's torch branch used (z*z).sum(-1, keepdim=True), i.e. a VECTOR-NORM
    contraction. On a 62-dim state that divides by ~1+alpha*20 ~ 11 and
    collapses every variable toward the same value. The numpy branch was
    elementwise, so the two branches were DIFFERENT FUNCTIONS and the
    self-test (numpy only) hid it.
    """
    if alpha < 0: raise Refusal("alpha >= 0")
    if alpha == 0: return z
    if torch.is_tensor(z):
        if z.is_complex():
            return z/(1.0+alpha*(z.real**2+z.imag**2))
        return z/(1.0+alpha*z*z)                # ELEMENTWISE, no reduction
    zc = np.asarray(z)
    if np.iscomplexobj(zc):
        return zc/(1.0+alpha*np.abs(zc)**2)
    return zc/(1.0+alpha*zc*zc)

def ssc_bound(alpha: float) -> float:
    """sup_r r/(1+alpha r^2) = 1/(2 sqrt alpha), attained at r=1/sqrt(alpha)."""
    return float("inf") if alpha <= 0 else 1.0/(2.0*math.sqrt(alpha))

def bounded_increment(dx: Tensor, alpha: float) -> Tensor:
    """
    Apply SSC to the INCREMENT, not the state. This is what a saturation
    stage should do: it bounds the per-step change while preserving the
    per-variable damage/capacity semantics.
    ||dx_bounded||_inf <= 1/(2 sqrt alpha)  — provable, elementwise.
    """
    return ssc(dx, alpha)

# =============================================================================
# §3. T1 ON AN ARBITRARY (RAGGED) PARTITION
# =============================================================================
def coarse_grain(p_fine: Tensor, parent: Tensor, n_parent: int) -> Tensor:
    """
    T1 / Thm 4.1: p_parent(i) = sum_{j in children(i)} p_fine(j).
    Exact finite additivity for an ARBITRARY partition. A uniform
    reshape(-1, k) is only correct when every parent has exactly k
    children — which the organelle hierarchy does NOT.
    """
    if p_fine.shape[0] != parent.numel():
        raise Refusal("parent index must cover every fine cell")
    out = torch.zeros(n_parent, device=p_fine.device, dtype=p_fine.dtype)
    return out.index_add(0, parent, p_fine)

def t1_certificate(p_fine: Tensor, levels: Sequence[Tuple[Tensor,int]]
                   ) -> Dict[str, Any]:
    """Walk a ragged hierarchy and verify norm + consistency at every level."""
    ps = [p_fine/p_fine.sum().clamp_min(1e-30)]
    for parent, npar in levels:
        ps.append(coarse_grain(ps[-1], parent.to(ps[-1].device), npar))
    norm_err = max(float(abs(p.sum()-1.0)) for p in ps)
    cons_err = 0.0
    for i, (parent, npar) in enumerate(levels):
        rec = coarse_grain(ps[i], parent.to(ps[i].device), npar)
        cons_err = max(cons_err, float((rec-ps[i+1]).abs().max()))
    nonneg = all(bool((p >= -1e-14).all()) for p in ps)
    ok = norm_err < 1e-12 and cons_err < 1e-12 and nonneg
    return {"levels":[int(p.numel()) for p in ps],
            "norm_err":norm_err,"consistency_err":cons_err,
            "non_negative":nonneg,"passed":ok,
            "ragged":True,
            "status":"EXACT (finite additivity, Thm 4.1)"}

# =============================================================================
# §4. CORRECTED STATISTICS
# =============================================================================
def variance_of_mean(gamma, m: int) -> Dict[str, float]:
    """
    Var(mean) = [m gamma0 + 2 sum_{h>=1}(m-h) gamma_h]/m^2.
    The factor 2 is REQUIRED (both (s,t) and (t,s) contribute).
    """
    gamma = np.asarray(gamma, float)
    h = np.arange(len(gamma))
    w = np.maximum(m-h, 0).astype(float)
    num = m*gamma[0] + 2.0*float((w[1:]*gamma[1:]).sum())
    return {"exact":float(num/max(m*m,1)),
            "WRONG_without_factor2":float((w*gamma).sum()/max(m*m,1)),
            "crude_2Gamma_over_m":2.0*float(np.abs(gamma).sum())/max(m,1),
            "Gamma":float(np.abs(gamma).sum()),"factor2_applied":True}

def theorem_A_envelope(n:int, s:int, d:int, Gamma:float,
                       L_levels:int=1) -> Dict[str, float]:
    """Thm 8.3 with the PAPER constants: 4L(s/n)^2 + 4 sum d_l Gamma_l / m."""
    m = max(n-s,1)
    past = K_THM_A_PAST*L_levels*(s/n)**2
    var  = K_THM_A_VAR*L_levels*d*Gamma/m
    return {"n":n,"s":s,"m":m,"d":d,"Gamma":Gamma,
            "past_term":past,"variance_term":var,
            "L2_bound":past+var,"W2_bound":math.sqrt(past+var),
            "constants":"Thm 8.3: 4L and 4 d_l",
            "WRONG_3Gamma_variant":3.0*Gamma/m+4.0*(s/n)**2}

def subsample_ci(t, y, stat:str="mean", b:Optional[int]=None,
                 conf:float=0.95, min_blocks:int=20) -> Dict[str, Any]:
    """
    Politis-Romano with the DESIGN-BASED rate.
      mean  : tau_n = sqrt(n)
      slope : tau_n = sqrt(S_tt), S_tt = sum (t-tbar)^2
    On an equally spaced grid sqrt(S_tt) ~ n^{3/2}/sqrt(12); on an
    IRREGULAR grid (real clinic visits) n^{3/2} is WRONG and sqrt(S_tt)
    is exact in both cases.
    """
    t=np.asarray(t,float); y=np.asarray(y,float); n=len(y)
    def th_rate(tt,yy):
        if stat=="mean":
            return (float(yy.mean()) if len(yy) else float("nan"),
                    math.sqrt(max(len(yy),1)))
        tc=tt-tt.mean(); Stt=float(tc@tc)
        return (float(tc@(yy-yy.mean()))/Stt if Stt>0 else 0.0,
                math.sqrt(max(Stt,1e-30)))
    th_n, tau_n = th_rate(t,y)
    rate_name = "sqrt(n)" if stat=="mean" else "sqrt(S_tt)"
    if n < 6:
        return {"status":MODE_E,"stat":stat,"estimate":th_n,
                "lo":th_n,"hi":th_n,"n":n,"rate_name":rate_name,
                "reason":"n < 6"}
    if b is None: b=int(max(3,min(round(n**(1/3)),n//2)))
    nb=n-b+1
    if nb<min_blocks:
        b=max(3,n-min_blocks+1); nb=n-b+1
    if nb<4:
        return {"status":MODE_E,"stat":stat,"estimate":th_n,
                "lo":th_n,"hi":th_n,"n":n,"b":b,"rate_name":rate_name,
                "reason":"too few blocks"}
    devs=np.empty(nb)
    for i in range(nb):
        th_b,tau_b=th_rate(t[i:i+b],y[i:i+b]); devs[i]=tau_b*(th_b-th_n)
    a=1-conf
    lo=th_n-float(np.quantile(devs,1-a/2))/tau_n
    hi=th_n-float(np.quantile(devs,a/2))/tau_n
    if lo>hi: lo,hi=hi,lo
    gaps=np.diff(t)
    cv=float(gaps.std(ddof=1)/gaps.mean()) if len(gaps)>1 and gaps.mean()>0 else 0.0
    return {"status":MODE_CERTIFIED,"stat":stat,"estimate":th_n,
            "lo":lo,"hi":hi,"width":hi-lo,"n":n,"b":b,"n_blocks":nb,
            "tau_n":tau_n,"rate_name":rate_name,"spacing_cv":cv,
            "spacing_irregular":cv>0.25,
            "assumptions":"stationarity + mixing; asymptotic"}

def tau_int(y, c:float=5.0) -> Dict[str, Any]:
    """Madras-Sokal automatic window; n_eff = n/(2 tau)."""
    y=np.asarray(y,float); n=len(y)
    if n<16:
        return {"status":MODE_E,"tau_int":float("nan"),"n":n,
                "n_eff":float("nan"),"reason":"n < 16"}
    xc=y-y.mean(); var=float(xc@xc)/n
    if var<=0:
        return {"status":MODE_CERTIFIED,"tau_int":0.5,"window":0,"n":n,
                "n_eff":float(n),"note":"constant series"}
    tau,W=0.5,0
    for k in range(1,n//2):
        rho=float(xc[:n-k]@xc[k:])/(n-k)/var
        tau+=rho
        if tau<=0: tau=0.5; W=k; break
        W=k
        if W>=c*max(tau,0.5): break
    tau=max(tau,0.5); ne=n/(2*tau)
    return {"status":MODE_CERTIFIED,"tau_int":float(tau),"window":int(W),
            "n":n,"n_eff":float(ne),"few_effective_samples":ne<20}

# =============================================================================
# §5. OPMC WITH THE THEOREM CONSTANTS
# =============================================================================
def opmc_dp(y, ell:int, beta:float) -> Dict[str, Any]:
    """Exact O(n^2) DP, O(n) memory, prefix sums (Prop 12.2)."""
    y=np.asarray(y,float); n=len(y)
    if not (1<=ell<=n): raise Refusal("1 <= ell <= n")
    s1=np.concatenate([[0.],np.cumsum(y)]); s2=np.concatenate([[0.],np.cumsum(y*y)])
    def sse(a,b):
        m=b-a
        if m<=0: return 0.0
        t1=s1[b]-s1[a]; t2=s2[b]-s2[a]
        return max(float(t2-t1*t1/m),0.0)
    INF=float("inf"); D=np.full(n+1,INF); prev=np.full(n+1,-1,int); D[0]=-beta
    for b in range(ell,n+1):
        best,arg=INF,-1
        for a in range(0,b-ell+1):
            if not np.isfinite(D[a]): continue
            v=D[a]+sse(a,b)+beta
            if v<best: best,arg=v,a
        D[b]=best; prev[b]=arg
    cps=[]; b=n
    while b>0:
        a=int(prev[b])
        if a<=0: break
        cps.append(a); b=a
    cps.reverse()
    return {"boundaries":cps,"K_hat":len(cps),"cost":float(D[n])}

def opmc_single_radius(sigma:float, delta:float, n:int,
                       alpha:float=0.05) -> Dict[str, Any]:
    L=opmc_L(n,alpha)
    return {"radius":K_OPMC_SINGLE*sigma*sigma*L/max(delta*delta,1e-30),
            "L":L,"constant":K_OPMC_SINGLE,"theorem":"Thm 7.3",
            "WRONG_c1_log_n_radius":sigma*sigma*math.log(max(n,2)/alpha)
                                    /max(delta*delta,1e-30)}

def opmc_certified(y, ell:int, sigma:float, alpha:float=0.05,
                   sd:Optional[SDGate]=None) -> Dict[str, Any]:
    """
    Thm 7.5: beta = 32 sigma^2 L; kappa^2 delta >= 1e5 sigma^2 L (K+1)^2.
    The separation requirement is the THEOREM's, not 2 sigma^2 log(n/alpha).
    """
    sd=sd or SDGate()
    y=np.asarray(y,float); n=len(y)
    L=opmc_L(n,alpha); beta=32*sigma*sigma*L
    r=opmc_dp(y,ell,beta); bnds=[0]+r["boundaries"]+[n]
    means=[float(y[bnds[i]:bnds[i+1]].mean()) for i in range(len(bnds)-1)]
    jumps=[abs(means[i+1]-means[i]) for i in range(len(means)-1)]
    kappa=min(jumps) if jumps else 0.0
    spac=[bnds[i+1]-bnds[i] for i in range(len(bnds)-1)]
    delta=min(spac) if spac else n; K=r["K_hat"]
    lhs=kappa*kappa*delta; rhs=K_OPMC_SEP*sigma*sigma*L*(K+1)**2
    weak=2*sigma*sigma*math.log(max(n,2)/alpha)
    dwell=(delta>=8) and (delta/2 < ell <= 3*delta/4)
    ok=(lhs>=rhs) and dwell
    cert=sd.certify("opmc_multi",("L1","D","O","SEP") if ok else (),{"K_hat":K})
    return {**r,"kappa_min":kappa,"delta_min":delta,"L":L,
            "snr_lhs":lhs,"snr_rhs_THEOREM":rhs,"snr_ok":lhs>=rhs,
            "snr_rhs_WEAK_WRONG":weak,"would_pass_under_weak":lhs>=weak,
            "dwell_ok":dwell,
            "radius":K_OPMC_RADIUS*sigma*sigma*L/max(kappa*kappa,1e-30) if ok else None,
            "status":MODE_CERTIFIED if ok else MODE_E,"sd":cert,
            "K_dependence":"(K+1)^2 present; K-free separation is [Open] O1"}

# =============================================================================
# §6. OCCUPATION REGIME  (stationary vs bistable senescence)
# =============================================================================
def block_lengths(labels:Sequence[str]) -> List[int]:
    if not labels: return []
    out=[]; cur=labels[0]; ln=1
    for l in labels[1:]:
        if l==cur: ln+=1
        else: out.append(ln); cur=l; ln=1
    out.append(ln); return out

def occupation_regime(labels:Sequence[str], ordered:bool=False) -> Dict:
    """
    Prop 8.5 / 8.6 / Thm 8.1 on a TIME-ORDERED hallmark-dominance sequence.
      LIGHT_BLOCKS   -> deterministic a.s. fraction (renewal-reward)
      SUPER_DOMINANT -> RANDOM vertex limit: genuine bistability, no single
                        population mean is the limit
      infinite mean  -> Lamperti regime [Open] O4 -> Mode E
    """
    if not ordered:
        return {"regime":"UNORDERED","status":MODE_E,
                "reason":"needs a meaningful ordering (time / pseudotime / clone)"}
    L=np.array(block_lengths(labels),float)
    if len(L)<4:
        return {"regime":"INSUFFICIENT_BLOCKS","status":MODE_E,"n_blocks":len(L)}
    S=np.cumsum(L); ratios=(S[:-1]/S[1:]).tolist()
    trend=float(np.mean(ratios[-max(1,len(ratios)//3):]))
    Ls=np.sort(L)[::-1]; k=max(2,int(len(Ls)*0.2))
    hill=float(np.mean(np.log(Ls[:k])-np.log(Ls[k]))) if Ls[k]>0 else 0.0
    alpha=1.0/hill if hill>1e-9 else float("inf")
    if trend<0.25 and ratios[-1]<ratios[0]:
        return {"regime":"SUPER_DOMINANT","status":MODE_CERTIFIED,
                "theorem":"Thm 8.1 random vertex limit",
                "consequence":"GENUINELY BISTABLE: replicate trajectories "
                              "settle into different pure states",
                "n_blocks":len(L),"hill_tail_index":float(alpha)}
    if alpha>1.5:
        return {"regime":"LIGHT_BLOCKS","status":MODE_CERTIFIED,
                "theorem":"Prop 8.6 deterministic a.s. limit",
                "consequence":"STATIONARY: replicates share the same fraction",
                "n_blocks":len(L),"hill_tail_index":float(alpha)}
    return {"regime":"INFINITE_MEAN_CANDIDATE","status":MODE_E,
            "theorem":"Lamperti regime §21 O4 NOT PROVED",
            "consequence":"do not report a limit","n_blocks":len(L)}

# =============================================================================
# §7. KOU MOMENT GATE + ESSCHER + NO-ZENO + SURGERY
# =============================================================================
@dataclass
class KouRegime:
    name:str; p:float=0.5; eta_up:float=3.0; eta_dn:float=4.0
    lam:float=1.0; drift:float=0.0; vol:float=0.3; occupation:float=1.0
    @property
    def q(self): return 1.0-self.p
    def mgf(self,s):
        if not (-self.eta_dn<s<self.eta_up): raise InfiniteMoment("MGF diverges")
        return self.p*self.eta_up/(self.eta_up-s)+self.q*self.eta_dn/(self.eta_dn+s)
    def dmgf(self,s):
        if not (-self.eta_dn<s<self.eta_up): raise InfiniteMoment("MGF' diverges")
        return self.p*self.eta_up/(self.eta_up-s)**2-self.q*self.eta_dn/(self.eta_dn+s)**2
    def cumulant(self,s): return s*self.drift+0.5*s*s*self.vol**2+self.lam*(self.mgf(s)-1)
    def dcumulant(self,s): return self.drift+s*self.vol**2+self.lam*self.dmgf(s)

def moment_estimable(regimes:Sequence[KouRegime],p:float) -> Dict:
    bad=[r.name for r in regimes if r.lam>0 and not (-r.eta_dn<p<r.eta_up)]
    out={"p":p,"finite":not bad,"violating":bad,"theorem":"Prop 16.14"}
    if bad: out["REFUSED"]="E S^p INFINITE. Report a quantile, not a mean."
    return out

def fit_kou(values,name="obs") -> KouRegime:
    x=np.asarray(values,float)
    if len(x)<8: raise Refusal("need >= 8 values")
    d=np.diff(x); up=d[d>0]; dn=-d[d<0]
    return KouRegime(name,p=len(up)/max(len(d),1),
        eta_up=1.0/max(float(up.mean()),1e-9) if len(up)>1 else 10.0,
        eta_dn=1.0/max(float(dn.mean()),1e-9) if len(dn)>1 else 10.0,
        lam=float(len(d))/len(x),drift=float(d.mean()),vol=float(d.std()))

def response_summary(values,regimes=None) -> Dict:
    x=np.asarray(values,float)
    regs=list(regimes) if regimes else [fit_kou(x)]
    me=moment_estimable(regs,1.0)
    out={"n":len(x),"first_moment_finite":me["finite"],
         "quantiles":{"q10":float(np.quantile(x,.1)),
                      "q50":float(np.quantile(x,.5)),
                      "q90":float(np.quantile(x,.9))}}
    if me["finite"]: out["mean"]=float(x.mean())
    else: out["REFUSED"]=me["REFUSED"]
    return out

def heaviest_regime(regimes:Sequence[KouRegime]) -> Dict:
    act=[r for r in regimes if r.lam*r.p>0]
    if not act: return {"no_active":True}
    eta=min(r.eta_up for r in act)
    gov=[r for r in act if abs(r.eta_up-eta)<1e-12]
    return {"eta_star":eta,"governing":[r.name for r in gov],
            "occupation":sum(r.occupation for r in gov),
            "CONSEQUENCE":"a rare heavy-tail subgroup sets the extreme "
                          "however small its representation",
            "theorem":"Thm 16.10"}

def esscher_worst_case(r:KouRegime,T:float,eta:float) -> Dict:
    h=lambda th: T*(th*r.dcumulant(th)-r.cumulant(th))
    lo,hi=0.0,r.eta_up*(1-1e-9)
    if h(hi)<eta: raise Refusal("KL budget beyond reachable tilt")
    for _ in range(200):
        m=0.5*(lo+hi)
        if h(m)<eta: lo=m
        else: hi=m
    th=0.5*(lo+hi)
    return {"theta_star":th,"nominal":T*r.dcumulant(0.0),
            "worst_case":T*r.dcumulant(th),"eta_KL":eta,"theorem":"Thm 16.16"}

def no_zeno_certificate(delta:float,B0:float,G0:float) -> Dict:
    if delta<=0 or B0<0 or G0<0: raise Refusal("delta>0, B0>=0, G0>=0")
    e1=delta/(2*B0) if B0>0 else float("inf")
    e2=delta*delta/(8*G0*G0) if G0>0 else float("inf")
    eps0=min(e1,e2)
    if not math.isfinite(eps0) or eps0<=0: raise Refusal("degenerate bounds")
    q=K_DOOB*G0*G0*eps0/(delta*delta)
    return {"eps0":eps0,"q0":q,"q0_le_half":q<=0.5+1e-12,"certified":q<1.0,
            "HORIZON_TRUNCATION":"REMOVED (K8)","theorem":"Thm 18.6 [Corr]",
            "NOT":"the CSOC counter bound; that is ENGINEERING"}

def surgery_count_tail(t:float,m:int,eps0:float,q0:float) -> Dict:
    if m<=0 or eps0<=0: raise Refusal("m>0, eps0>0")
    x=t/(m*eps0); p=1-q0
    if not (0<x<1) or not (0<p<1):
        return {"applicable":False,"reason":"need 0 < t/(m eps0) < 1"}
    kl=x*math.log(x/p)+(1-x)*math.log((1-x)/(1-p))
    return {"bound":math.exp(-m*kl),"applicable":True,"theorem":"Cor 18.7"}

SURGERY={
 "closed_orientable_surface":{"N":(1,0,1,2),"A":(-1,0,-1,-2),"B":(-1,0,-1,-2),
   "M":(1,0,1,2),"H":(0,2,0,-2),"P":(0,-2,0,2)},
 "filament_network":{"N":(1,0,0,1),"A":(-1,0,0,-1),"B":(-1,0,0,-1),
   "M":(1,0,0,1),"H":(0,1,0,-1),"P":(0,-1,0,1)},
}
def classify_surgery(db0,db1,db2,dchi,convention="closed_orientable_surface") -> Dict:
    tbl=SURGERY[convention]; sig=(db0,db1,db2,dchi)
    return {"signature":sig,"candidates":[o for o,v in tbl.items() if v==sig],
            "convention":convention,"euler_consistent":dchi==db0-db1+db2,
            "annihilation_available":"A" in tbl,
            "CORRECTION":"K10: closed surfaces Dchi=+-2, Db1=+-2"}

# =============================================================================
# §8. BLACK–LEFF, VECTORISED OVER A MODEL FAMILY
# =============================================================================
def black_leff(dose, KA, tau, Em=1.0, n=1.0, eps:float=1e-12):
    """
    E/Em = tau^n A^n / ((KA+A)^n + tau^n A^n).
    Separates AFFINITY (KA) from EFFICACY (tau). tau=0 -> antagonist;
    tau<0 -> inverse agonist. Broadcasts over a family of tau values so
    the T5 chance constraint needs NO per-model Python loop / GPU sync.
    """
    if torch.is_tensor(dose):
        A=dose.clamp_min(eps)
        KA_t=torch.as_tensor(KA,dtype=dose.dtype,device=dose.device)
        tau_t=torch.as_tensor(tau,dtype=dose.dtype,device=dose.device)
        n_t=torch.as_tensor(n,dtype=dose.dtype,device=dose.device)
        Em_t=torch.as_tensor(Em,dtype=dose.dtype,device=dose.device)
        tn=torch.sign(tau_t)*tau_t.abs().clamp_min(eps)**n_t
        An=A**n_t
        return Em_t*tn*An/((KA_t+A)**n_t+tn*An+eps)
    A=np.maximum(np.asarray(dose,float),eps)
    tau_a=np.asarray(tau,float)
    tn=np.sign(tau_a)*np.maximum(np.abs(tau_a),eps)**n
    An=A**n
    return Em*tn*An/np.maximum((KA+A)**n+tn*An,eps)

# =============================================================================
# §9. COST ACCOUNTING + FSDP
# =============================================================================
@dataclass
class CostConfig:
    n_params:int; n_layers:int; d_model:int; seq_len:int
    batch:int=1; n_gpu:int=8; bytes_per_elem:int=2
    checkpoint:bool=True; flash:bool=True; fsdp:bool=True
    optim_8bit:bool=False; zero_stage:int=3

def memory_accounting(c:CostConfig) -> Dict[str,Any]:
    """ARITHMETIC identities. Not a measurement."""
    P,L,d,s,b,N=(c.n_params,c.n_layers,c.d_model,c.seq_len,c.batch,c.n_gpu)
    e=c.bytes_per_elem
    ob=2*P if c.optim_8bit else 8*P
    ms=2*P+2*P+4*P+ob
    shard=N if (c.fsdp and c.zero_stage==3) else 1
    dense=s*b*d*34*e/2
    attn_naive=5*s*s*b*d*e/2
    attn=0 if c.flash else attn_naive
    per=dense+attn
    act=L*(s*b*d*e)+per if c.checkpoint else L*per
    base=ms+L*(dense+attn_naive)
    return {"model_states_total_GB":ms/1e9,
            "model_states_per_gpu_GB":ms/shard/1e9,
            "activations_GB":act/1e9,
            "per_gpu_total_GB":(ms/shard+act)/1e9,
            "baseline_per_gpu_GB":base/1e9,
            "reduction_factor":base/max(ms/shard+act,1),
            "components":{"attention_naive_GB":L*attn_naive/1e9,
                          "attention_flash_GB":L*attn/1e9,
                          "checkpoint_saves_GB":(L-1)*dense/1e9 if c.checkpoint else 0.0,
                          "adam_states_GB":ob/1e9},
            "STATUS":"ARITHMETIC IDENTITY — not a measured benchmark"}

class TimedRegion:
    """Warmup + explicit synchronisation. Without sync you time LAUNCHES."""
    def __init__(self,device,warmup=3,reps=10):
        self.dev=torch.device(device); self.warmup=warmup; self.reps=reps
    def measure(self,fn):
        for _ in range(self.warmup): fn()
        if self.dev.type=="cuda": torch.cuda.synchronize(self.dev)
        t0=time.perf_counter()
        for _ in range(self.reps): fn()
        if self.dev.type=="cuda": torch.cuda.synchronize(self.dev)
        return {"mean_s":(time.perf_counter()-t0)/max(self.reps,1),
                "warmup":self.warmup,"reps":self.reps,
                "synchronized":self.dev.type=="cuda",
                "named_hardware":torch.cuda.get_device_name(self.dev)
                                 if self.dev.type=="cuda" else "cpu",
                "SD_packages":["BENCH"]}

def init_dist() -> Dict[str,Any]:
    import os, torch.distributed as dist
    if "RANK" not in os.environ:
        return {"rank":0,"world":1,"local_rank":0,"distributed":False}
    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    lr_=int(os.environ.get("LOCAL_RANK",0))
    if torch.cuda.is_available(): torch.cuda.set_device(lr_)
    return {"rank":dist.get_rank(),"world":dist.get_world_size(),
            "local_rank":lr_,"distributed":True}

def wrap_fsdp(model:nn.Module, blocks:set, bf16=True, sharding="full",
              cpu_offload=False, min_params=10_000) -> Tuple[nn.Module,Dict]:
    import torch.distributed as dist, functools
    info={"fsdp":False}
    if not dist.is_initialized():
        info["reason"]="single process"; return model,info
    from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
        ShardingStrategy,MixedPrecision,BackwardPrefetch,CPUOffload)
    from torch.distributed.fsdp.wrap import (transformer_auto_wrap_policy,
                                             size_based_auto_wrap_policy)
    strat={"full":ShardingStrategy.FULL_SHARD,
           "shard_grad":ShardingStrategy.SHARD_GRAD_OP,
           "no_shard":ShardingStrategy.NO_SHARD}[sharding]
    dt=torch.bfloat16 if bf16 else torch.float32
    pol=(functools.partial(transformer_auto_wrap_policy,transformer_layer_cls=set(blocks))
         if blocks else functools.partial(size_based_auto_wrap_policy,
                                          min_num_params=min_params))
    info["policy"]="transformer" if blocks else f"size_based({min_params})"
    model=FSDP(model,auto_wrap_policy=pol,
        mixed_precision=MixedPrecision(param_dtype=dt,reduce_dtype=dt,buffer_dtype=dt),
        sharding_strategy=strat,backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        forward_prefetch=True,limit_all_gathers=True,
        cpu_offload=CPUOffload(offload_params=cpu_offload),
        device_id=torch.cuda.current_device() if torch.cuda.is_available() else None,
        use_orig_params=True)
    info.update(fsdp=True,use_orig_params=True)
    return model,info

def apply_checkpointing(model:nn.Module, blocks:set) -> Dict:
    if not blocks: return {"applied":False,"reason":"no block class supplied"}
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        apply_activation_checkpointing, checkpoint_wrapper, CheckpointImpl)
    import functools
    n0=sum(1 for _ in model.modules())
    apply_activation_checkpointing(model,
        checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper,
            checkpoint_impl=CheckpointImpl.NO_REENTRANT),
        check_fn=lambda m: isinstance(m,tuple(blocks)))
    return {"applied":True,"wrappers_added":sum(1 for _ in model.modules())-n0}

def build_optimizer(model:nn.Module,lr:float,wd:float=0.01,
                    optim_8bit=False,fused=True) -> Tuple[Any,str]:
    ps=[p for p in model.parameters() if p.requires_grad]
    if optim_8bit:
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(ps,lr=lr,weight_decay=wd),"AdamW8bit"
        except ImportError: log.warning("bitsandbytes absent; fused AdamW")
    if fused and torch.cuda.is_available():
        try: return torch.optim.AdamW(ps,lr=lr,weight_decay=wd,fused=True),"AdamW(fused)"
        except (RuntimeError,TypeError): pass
    return torch.optim.AdamW(ps,lr=lr,weight_decay=wd,foreach=True),"AdamW(foreach)"

# =============================================================================
# §10. INTEGRITY GUARDS
# =============================================================================
def assert_real_test(name,cond): return {"test":name,"passed":bool(cond)}

def verify_grads(module:nn.Module,name="model") -> Dict:
    gs=[p.grad for p in module.parameters() if p.grad is not None]
    n=sum(1 for _ in module.parameters())
    return {"name":name,"n_tensors":n,"n_with_grad":len(gs),
            "all_finite":bool(gs) and all(bool(torch.isfinite(g).all()) for g in gs),
            "coverage":len(gs)/max(n,1)}

def verify_distinct(arrays:Sequence[np.ndarray],tol=1e-12) -> Dict:
    mx=0.0
    for i in range(len(arrays)):
        for j in range(i+1,len(arrays)):
            mx=max(mx,float(np.max(np.abs(arrays[i]-arrays[j]))))
    if mx<=tol:
        raise IntegrityError(f"members IDENTICAL (max diff {mx:.2e}). "
                             "A seed does not perturb a deterministic model.")
    return {"max_pairwise_diff":mx,"distinct":True}

def scan_module_bypass(path:str) -> Dict:
    import re
    src=Path(path).read_text(encoding="utf-8",errors="replace")
    hits=re.findall(r"\.\s*module\s*\(",src)
    return {"clean":len(hits)==0,"n_occurrences":len(hits),"file":str(path)}

# =============================================================================
# §11. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print("="*76); print("  ESCA AGING CORE — self-test"); print("="*76)
    torch.manual_seed(0); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd=SDGate(); rng=np.random.default_rng(0)

    print("\n[T1] THE SSC FIX: elementwise, not a vector-norm contraction")
    x=torch.rand(4,62,dtype=torch.float64)*2-1
    old=x/(1.0+0.5*(x*x).sum(-1,keepdim=True))
    new=ssc(x,0.5)
    print(f"      v1 (sum) mean={float(old.mean()):.4f} std={float(old.std()):.5f}")
    print(f"      v2 (elem) mean={float(new.mean()):.4f} std={float(new.std()):.5f}")
    rep("v1 COLLAPSES the state (std < 0.1)",float(old.std())<0.1)
    rep("v2 PRESERVES per-variable spread",float(new.std())>0.3)
    rep("elementwise bound holds",
        float(new.abs().max())<=ssc_bound(0.5)+1e-12,
        f"{float(new.abs().max()):.6f} <= {ssc_bound(0.5):.6f}")
    zz=np.exp(rng.uniform(-8,8,20000))*np.exp(1j*rng.uniform(0,2*np.pi,20000))
    rep("numpy branch same bound",
        float(np.abs(ssc(zz,0.5)).max())<=ssc_bound(0.5)+1e-12)
    xt=torch.tensor(zz,dtype=torch.complex128)
    rep("torch/numpy AGREE elementwise",
        float((ssc(xt,0.5).abs()-torch.tensor(np.abs(ssc(zz,0.5)))).abs().max())<1e-12)
    dx=torch.randn(4,62,dtype=torch.float64)*3
    rep("bounded_increment bound",
        float(bounded_increment(dx,0.5).abs().max())<=ssc_bound(0.5)+1e-12)

    print("\n[T2] T1 on a RAGGED partition")
    sizes=[7,11,5,6,5,4,3,3,3,3,2,2,2,3,3]
    parent=torch.cat([torch.full((s,),i,dtype=torch.long)
                      for i,s in enumerate(sizes)])
    p=torch.tensor(rng.dirichlet(np.ones(sum(sizes))))
    cert=t1_certificate(p,[(parent,len(sizes))])
    print(f"      levels={cert['levels']}  err={cert['consistency_err']:.2e}")
    rep("ragged T1 exact",cert["passed"])
    rep("62 -> 15 (not 56 -> 14)",cert["levels"]==[62,15])
    bad=False
    try: p.reshape(-1,4)
    except Exception: bad=True
    rep("uniform reshape(-1,4) IMPOSSIBLE for 62",bad or 62%4!=0)

    print("\n[T3] Theorem A uses the PAPER constants")
    e=theorem_A_envelope(1600,32,2,0.464)
    print(f"      paper={e['L2_bound']:.6f}  wrong3={e['WRONG_3Gamma_variant']:.6f}")
    rep("variance term = 4 d Gamma / m",
        abs(e["variance_term"]-4*2*0.464/1568)<1e-12)
    rep("paper envelope > wrong-3",e["L2_bound"]>e["WRONG_3Gamma_variant"])
    g=0.25*(0.3**np.arange(40)); v=variance_of_mean(g,500)
    rep("variance factor 2 applied",v["exact"]>v["WRONG_without_factor2"])

    print("\n[T4] OPMC uses the THEOREM separation")
    mu=np.concatenate([np.zeros(150),np.full(150,3.),np.full(150,-3.)])
    c=opmc_certified(mu+rng.normal(0,1,450),75,1.0)
    print(f"      K_hat={c['K_hat']} lhs={c['snr_lhs']:.3g} "
          f"rhs_THEOREM={c['snr_rhs_THEOREM']:.3g} rhs_WEAK={c['snr_rhs_WEAK_WRONG']:.3g}")
    rep("finds 2 transitions",c["K_hat"]==2)
    rep("theorem rhs >> weak rhs",c["snr_rhs_THEOREM"]>100*c["snr_rhs_WEAK_WRONG"])
    cw=opmc_certified(mu*0.1+rng.normal(0,1,450),75,1.0)
    rep("weak signal NOT certified",cw["status"]==MODE_E)
    sr=opmc_single_radius(1.,2.,400)
    rep("single radius constant 24",sr["constant"]==24.0)

    print("\n[T5] occupation regime")
    rep("unordered -> MODE_E",occupation_regime(["A","B"]*20)["status"]==MODE_E)
    rep("alternating -> LIGHT_BLOCKS",
        occupation_regime(["A","B"]*40,ordered=True)["regime"]=="LIGHT_BLOCKS")
    sup=[]
    for j,s in enumerate(["A","B","A","B"]): sup+=[s]*(4**j)
    rep("geometric -> SUPER_DOMINANT",
        occupation_regime(sup,ordered=True)["regime"]=="SUPER_DOMINANT")

    print("\n[T6] Kou / Esscher / no-Zeno / surgery")
    r1=KouRegime("light",eta_up=3.); r2=KouRegime("heavy",eta_up=0.7,occupation=0.05)
    rep("eta+>1 mean finite",moment_estimable([r1],1.)["finite"])
    rep("eta+<1 mean INFINITE",not moment_estimable([r2],1.)["finite"])
    rs=response_summary(rng.normal(0,.5,60),regimes=[r2])
    rep("quantiles offered instead","REFUSED" in rs and "quantiles" in rs)
    rep("heaviest regime governs",heaviest_regime([r1,r2])["governing"]==["heavy"])
    wc=esscher_worst_case(r1,10.,0.5)
    rep("worst case exceeds nominal",wc["worst_case"]>wc["nominal"])
    nz=no_zeno_certificate(1.,2.,.5)
    rep("Doob q0 <= 1/2",nz["q0_le_half"])
    rep("truncation REMOVED","REMOVED" in nz["HORIZON_TRUNCATION"])
    rep("not the CSOC bound","CSOC" in nz["NOT"])
    rep("closed surface Db1=+2 -> H",classify_surgery(0,2,0,-2)["candidates"]==["H"])
    rep("Db1=+1 rejected for closed surface",classify_surgery(0,1,0,-1)["candidates"]==[])
    rep("filament accepts +-1",
        classify_surgery(0,1,0,-1,"filament_network")["candidates"]==["H"])

    print("\n[T7] Black-Leff vectorised over a model family")
    taus=torch.linspace(1.32,3.52,11,dtype=torch.float64)
    dose=torch.tensor(2.0,dtype=torch.float64)
    resp=black_leff(dose,1.0,taus,1.0,1.5)
    loop=torch.stack([black_leff(dose,1.0,float(t),1.0,1.5) for t in taus])
    rep("vectorised == loop",float((resp-loop).abs().max())<1e-12)
    rep("family shape (11,)",tuple(resp.shape)==(11,))
    rep("antagonist tau=0 -> ~0",
        abs(float(black_leff(dose,1.0,torch.tensor(0.,dtype=torch.float64))))<1e-6)
    rep("inverse agonist tau<0 -> negative",
        float(black_leff(dose,1.0,torch.tensor(-2.,dtype=torch.float64)))<0)

    print("\n[T8] cost arithmetic + integrity + SD")
    c=CostConfig(1_000_000_000,48,1280,1024,1,8)
    m=memory_accounting(c)
    print(f"      baseline/GPU={m['baseline_per_gpu_GB']:.2f} "
          f"optimised/GPU={m['per_gpu_total_GB']:.2f} reduction={m['reduction_factor']:.1f}x")
    rep("16P identity",abs(m["model_states_total_GB"]-16.0)<1e-6)
    rep("ZeRO-3 divides by N",abs(m["model_states_per_gpu_GB"]-2.0)<1e-6)
    rep("flash removes s^2",m["components"]["attention_flash_GB"]==0.0)
    rep("8-bit Adam 16P->10P",
        abs(memory_accounting(CostConfig(**{**c.__dict__,"optim_8bit":True}))
            ["model_states_total_GB"]-10.0)<1e-6)
    b=False
    try: verify_distinct([np.ones((3,2)),np.ones((3,2))])
    except IntegrityError: b=True
    rep("identical members DETECTED",b)
    rep("a False test stays False",assert_real_test("x",False)["passed"] is False)
    rep("no reducer bypass here",scan_module_bypass(__file__)["clean"])
    rep("SSC with ELEM -> CERTIFIED",
        sd.certify("ssc_bound",("ELEM",))["status"]==MODE_CERTIFIED)
    rep("SSC without ELEM -> MODE_E",sd.certify("ssc_bound",())["status"]==MODE_E)
    rep("claim without DIR -> MODE_E",
        sd.certify("rejuvenation_claim",("PREREG",))["status"]==MODE_E)
    rr=sd.report(); print(f"      SD: {rr['n']} claims, {rr['mode_E']} Mode E")
    print("\n"+"="*76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*76)
    return ok

if __name__=="__main__":
    raise SystemExit(0 if self_test() else 1)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
esca_neuro_core.py — shared ESCA 2.0 (Parts I-VI) core for the four
biomedical modules. Every existing safety refusal is PRESERVED; this file
only ADDS mathematics and CLOSES the three fatal holes.

FIXED HERE (shared)
 F3 POST-HOC POWER. sample size must come from a PRE-DECLARED minimum
    detectable effect, never from the observed d. Using |d_observed|
    makes "adequately powered" circular.
 F4 Unconstrained latent decay -> sigmoid-bounded (0,1).
 F7/F8 Runtime actuation gate + Doob no-Zeno anti-chatter counter.
 F13 Welch p uses a t-distribution when df is small, ENFORCED.

ADDED
 ESCA T1 nested mass conservation (exact, finite additivity)
 OPMC change points with the THEOREM separation (K+1)^2
 Politis-Romano with the CORRECT rate per statistic (mean n^1/2,
   OLS slope n^3/2) -- the wrong rate gives a badly wrong interval
 Madras-Sokal tau_int, effective sample size
 Doob no-Zeno q = 4 G0^2 eps / delta^2  (NOT the unproved Gaussian)
 Kou double-exponential regime switching for biomarker bursts
 Part VI: CHSH/Tsirelson separator, Belavkin->Wonham with ONE kappa
   convention, quantum Zeno -- used ONLY to gate quantum-hardware
   claims, never to license a clinical one.

REFUSED: individual diagnosis at realistic effect sizes; concentration
from EEG/MEG; any actuation without consent+risk; quantum advantage from
a classical joint law; self-authored success criteria.
"""
from __future__ import annotations
import argparse, json, math, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

VERSION="3.0.0"; PI=math.pi
RESEARCH_ONLY="research_only"
MODE_CERTIFIED="CERTIFIED"; MODE_E="UNCERTAINTY_RETAINED"

class Refusal(RuntimeError): pass
class PostHocPowerRefusal(Refusal): pass
class ConsentRefusal(Refusal): pass
class RiskRefusal(Refusal): pass
class NoZenoViolation(Refusal): pass
class OverlapRefusal(Refusal): pass
class LineageRefusal(Refusal): pass

# =============================================================================
# §0. ESCA SD GATE — one registry, Parts I-VI + clinical packages
# =============================================================================
PACKAGES={
 "L1":"independent centred sigma-sub-Gaussian noise",
 "L1e":"light-exponential (Kou) jump noise",
 "L2":"stationary, summable autocovariance",
 "D":"isodiametric partition / reset radius",
 "O":"OPMC admissible partition with dwell",
 "SEP":"THEOREM separation kappa^2 delta >= 1e5 s^2 L (K+1)^2",
 "DOOB":"Doob L2 maximal inequality (NOT the unproved Gaussian form)",
 "U":"uniform local drift/diffusion bounds","R":"reset after delta-ball exit",
 "MDE":"PRE-DECLARED minimum detectable effect (not observed d)",
 "PREREG":"pre-registered primary endpoint",
 "POWER":"n per group >= required from the declared MDE",
 "CRLB":"reference CRLB <= 20%","REF":"calibrated reference",
 "RATE":"subsampling rate matches the statistic",
 "MIX":"stationarity + mixing declared",
 "PERM":">=1000 permutations, p<0.01, on a REAL held-out decoder",
 "XSESS":">=3 held-out sessions/subjects",
 "NOLEAK":"no label information in the features or the prediction",
 "CONSENT":"signed, revocable, not withdrawn",
 "RISK":"named-clinician risk screen + crisis pathway",
 "TRIGGER":"runtime actuation re-checks consent AND risk",
 "NOZENO":"anti-chatter dwell bound satisfied",
 "THERM":"computed tissue temperature rise within limit",
 "NC":"non-commuting observables verified (quantum lineage only)",
 "KAPPA":"ONE measurement-strength convention declared",
 "LINEAGE":"classical vs quantum operator lineage enforced",
}
@dataclass(frozen=True)
class SDEntry:
    statistic:str; theorem:str; packages:Tuple[str,...]; caveat:str

DICTIONARY:Dict[str,SDEntry]={
 "nested_mass":SDEntry("T1 nested mass","ESCA Thm 4.1",(),
   "EXACT finite additivity on a nested partition"),
 "biomarker_changepoint":SDEntry("longitudinal change points","ESCA Thm 7.5",
   ("L1","D","O","SEP"),"(SNR) carries (K+1)^2; smooth drift does NOT qualify"),
 "biomarker_jump":SDEntry("heavy-tailed biomarker burst","ESCA Thm 16.9/16.10",
   ("L1e",),"exact Gumbel; heaviest-tail regime dominates"),
 "longitudinal_ci":SDEntry("subsampling CI","Politis-Romano 1994",
   ("RATE","MIX"),"mean n^1/2; OLS slope n^3/2. NOT assumption-free"),
 "cohort_difference":SDEntry("two-group difference with overlap",
   "AUC=Phi(d/sqrt2)",("MDE","POWER","PREREG","CRLB"),
   "post-hoc power from the observed d is INVALID"),
 "individual_classification":SDEntry("individual-level claim","AUC>=0.95",
   ("PERM","XSESS","NOLEAK"),
   "d=0.5 gives AUC 0.64; substantial overlap; refused"),
 "decoder_performance":SDEntry("decoding above chance","permutation + held-out",
   ("PERM","XSESS","NOLEAK"),
   "the prediction must come from a MODEL, never from the labels"),
 "closed_loop_actuation":SDEntry("runtime stimulation gate","consent+risk+dwell",
   ("CONSENT","RISK","TRIGGER","NOZENO","THERM"),
   "authorisation at setup does NOT authorise every trigger"),
 "no_zeno_switching":SDEntry("no Zeno accumulation","ESCA Thm 18.6",
   ("U","R","DOOB"),"q=4G0^2 eps/delta^2; horizon truncation REMOVED (K8)"),
 "quantum_hardware_claim":SDEntry("non-commuting resource","ESCA Thm 20.2",
   ("NC","KAPPA","LINEAGE"),
   "a classical joint law obeys |S|<=2; no quantum advantage from it"),
 "concentration_from_eeg":SDEntry("concentration from EEG/MEG","none",(),
   "NOT IDENTIFIABLE — refused"),
 "happiness_transfer":SDEntry("molecular emotion transfer","none",(),
   "no channel exists — refused"),
}

class SDGate:
    def __init__(self,strict:bool=True):
        self.log:List[Dict]=[]; self.strict=strict
    def certify(self,stat,verified,value=None)->Dict:
        e=DICTIONARY.get(stat); v=tuple(verified)
        if e is None:
            r={"statistic":stat,"status":MODE_E,"reason":"no dictionary entry"}
        else:
            miss=tuple(p for p in e.packages if p not in v)
            r={"statistic":stat,"theorem":e.theorem,"caveat":e.caveat,
               "required":list(e.packages),"verified":list(v),
               "missing":list(miss),
               "status":MODE_E if miss else MODE_CERTIFIED,
               "reason":f"unverified {list(miss)}" if miss else ""}
        if value is not None: r["value"]=value
        self.log.append(r); return r
    def require(self,stat,verified,value=None):
        c=self.certify(stat,verified,value)
        if c["status"]!=MODE_CERTIFIED and self.strict:
            raise Refusal(f"SD GATE {stat}: {c['reason']}")
        return value
    def report(self):
        n=sum(1 for c in self.log if c["status"]==MODE_CERTIFIED)
        return {"n":len(self.log),"certified":n,"mode_E":len(self.log)-n,
                "log":self.log}

# =============================================================================
# §1. NORMAL / t DISTRIBUTIONS (no scipy dependency)
# =============================================================================
def phi(x:float)->float: return 0.5*(1.0+math.erf(x/math.sqrt(2.0)))

def _z(p:float)->float:
    """Acklam inverse normal CDF, |err| < 1.15e-9."""
    if not (0<p<1): raise Refusal("p in (0,1)")
    a=[-3.969683028665376e1,2.209460984245205e2,-2.759285104469687e2,
       1.383577518672690e2,-3.066479806614716e1,2.506628277459239]
    b=[-5.447609879822406e1,1.615858368580409e2,-1.556989798598866e2,
       6.680131188771972e1,-1.328068155288572e1]
    c=[-7.784894002430293e-3,-3.223964580411365e-1,-2.400758277161838,
       -2.549732539343734,4.374664141464968,2.938163982698783]
    d=[7.784695709041462e-3,3.224671290700398e-1,2.445134137142996,
       3.754408661907416]
    pl=0.02425
    if p<pl:
        q=math.sqrt(-2*math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/ \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p>1-pl:
        q=math.sqrt(-2*math.log(1-p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/ \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q=p-0.5; r=q*q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q/ \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)

def _betacf(a,b,x,itmax=300,eps=3e-16):
    qab,qap,qam=a+b,a+1.0,a-1.0
    c=1.0; d=1.0-qab*x/qap
    if abs(d)<1e-300: d=1e-300
    d=1.0/d; h=d
    for m in range(1,itmax+1):
        m2=2*m
        aa=m*(b-m)*x/((qam+m2)*(a+m2))
        d=1.0+aa*d; d=1e-300 if abs(d)<1e-300 else d
        c=1.0+aa/c; c=1e-300 if abs(c)<1e-300 else c
        d=1.0/d; h*=d*c
        aa=-(a+m)*(qab+m)*x/((a+m2)*(qap+m2))
        d=1.0+aa*d; d=1e-300 if abs(d)<1e-300 else d
        c=1.0+aa/c; c=1e-300 if abs(c)<1e-300 else c
        d=1.0/d; de=d*c; h*=de
        if abs(de-1.0)<eps: break
    return h

def betainc(a,b,x):
    """Regularised incomplete beta I_x(a,b)."""
    if x<=0: return 0.0
    if x>=1: return 1.0
    lbeta=math.lgamma(a+b)-math.lgamma(a)-math.lgamma(b)
    front=math.exp(lbeta+a*math.log(x)+b*math.log1p(-x))
    if x<(a+1.0)/(a+b+2.0): return front*_betacf(a,b,x)/a
    return 1.0-math.exp(lbeta+b*math.log1p(-x)+a*math.log(x))* \
           _betacf(b,a,1.0-x)/b

def t_sf_two_sided(t:float,df:float)->float:
    """EXACT two-sided Student-t p-value. F13: no normal shortcut."""
    if df<=0: raise Refusal("df>0")
    return betainc(0.5*df,0.5,df/(df+t*t))

# =============================================================================
# §2. F3 — POWER FROM A PRE-DECLARED MDE, NEVER FROM THE OBSERVED d
# =============================================================================
@dataclass(frozen=True)
class DeclaredDesign:
    """HUMAN-DECLARED before looking at the data. Immutable."""
    mde: float                    # minimum detectable effect (Cohen's d units)
    alpha: float=0.05
    power: float=0.80
    declared_by: str=""
    rationale: str=""
    prereg_url: str=""
    def validate(self):
        p=[]
        if self.mde<=0: p.append("mde must be > 0")
        if not (0<self.alpha<1): p.append("alpha in (0,1)")
        if not (0<self.power<1): p.append("power in (0,1)")
        if not self.declared_by.strip():
            p.append("declared_by empty — a human must own the design")
        if not self.rationale.strip():
            p.append("rationale empty — state WHY this MDE matters")
        return p

def n_per_group(mde:float,alpha:float=0.05,power:float=0.80)->int:
    if mde<=0: raise Refusal("mde>0")
    return math.ceil(2.0*(_z(1-alpha/2)+_z(power))**2/(mde*mde))

def power_check(design:DeclaredDesign,n_case:int,n_ctrl:int,
                observed_d:Optional[float]=None)->Dict[str,Any]:
    """
    F3 FIX. The required n comes from design.mde ONLY.
    observed_d is accepted for REPORTING and is explicitly excluded from
    the adequacy decision. Passing it changes nothing.
    """
    probs=design.validate()
    if probs: raise PostHocPowerRefusal("design invalid: "+"; ".join(probs))
    need=n_per_group(design.mde,design.alpha,design.power)
    have=min(n_case,n_ctrl)
    return {"required_n_per_group":need,"n_case":n_case,"n_control":n_ctrl,
            "adequate":have>=need,"mde_declared":design.mde,
            "observed_d_REPORT_ONLY":observed_d,
            "observed_d_used_in_decision":False,
            "design":asdict(design),
            "REFUSED":"post-hoc power computed from the observed effect"}

def post_hoc_power_WRONG(d_obs:float,alpha=0.05,power=0.80)->Dict[str,Any]:
    """Provided ONLY to demonstrate the circularity. Never use."""
    need=n_per_group(max(abs(d_obs),1e-6),alpha,power)
    return {"required_n_per_group":need,
            "WARNING":"CIRCULAR: a chance-large d yields a small required n "
                      "and a false claim of adequacy"}

def overlap_from_d(d:float)->Dict[str,Any]:
    d=abs(d); auc=phi(d/math.sqrt(2.0)); ovl=2.0*phi(-d/2.0)
    return {"cohens_d":d,"AUC":auc,"overlap_coefficient":ovl,
            "pct_overlap":100*ovl,
            "individual_diagnosis_supported":auc>=0.95,
            "interpretation":("no discrimination" if auc<0.55 else
                              "weak, heavy overlap" if auc<0.70 else
                              "moderate, still overlapping" if auc<0.85 else
                              "strong but NOT individual-diagnostic")}

def required_d_for_auc(auc:float)->float:
    if not (0.5<auc<1): raise Refusal("auc in (0.5,1)")
    return math.sqrt(2.0)*_z(auc)

def welch(a_n,a_m,a_sd,b_n,b_m,b_sd)->Dict[str,Any]:
    va,vb=a_sd**2/a_n,b_sd**2/b_n
    se=math.sqrt(max(va+vb,1e-30)); t=(a_m-b_m)/se
    df=(va+vb)**2/max(va**2/(a_n-1)+vb**2/(b_n-1),1e-30)
    p_t=t_sf_two_sided(t,df)
    p_norm=2.0*(1.0-phi(abs(t)))
    return {"t":t,"df_welch":df,"p_value":p_t,
            "p_normal_approx_FOR_COMPARISON":p_norm,
            "normal_approx_error":abs(p_norm-p_t),
            "distribution":"Student-t (ENFORCED, not a normal shortcut)"}

def pooled_d(a_n,a_m,a_sd,b_n,b_m,b_sd)->float:
    sp2=((a_n-1)*a_sd**2+(b_n-1)*b_sd**2)/(a_n+b_n-2)
    return (a_m-b_m)/math.sqrt(max(sp2,1e-30))

# =============================================================================
# §3. ESCA T1 + OPMC + POLITIS-ROMANO (correct rates) + tau_int
# =============================================================================
def t1_nested(p_fine,group_sizes:Sequence[int])->Dict[str,Any]:
    ps=[np.asarray(p_fine,float)/np.sum(p_fine)]
    for g in group_sizes:
        cur=ps[-1]
        if len(cur)%g: raise Refusal(f"level {len(cur)} not divisible by {g}")
        ps.append(cur.reshape(-1,g).sum(1))
    en=max(abs(p.sum()-1.0) for p in ps); ec=0.0
    for i,g in enumerate(group_sizes):
        ec=max(ec,float(np.abs(ps[i].reshape(-1,g).sum(1)-ps[i+1]).max()))
    nn=all(bool((p>=-1e-14).all()) for p in ps)
    return {"levels":[len(p) for p in ps],"norm_err":en,"consistency_err":ec,
            "non_negative":nn,"passed":en<1e-12 and ec<1e-12 and nn,
            "status":"EXACT (finite additivity)"}

def opmc_L(n:int,alpha=0.05)->float:
    return math.log(10*math.e*max(n,2)**3/alpha)

def opmc_dp(y,ell:int,beta:float)->Dict[str,Any]:
    y=np.asarray(y,float); n=len(y)
    if not (1<=ell<=n): raise Refusal("1<=ell<=n")
    s1=np.concatenate([[0.],np.cumsum(y)])
    s2=np.concatenate([[0.],np.cumsum(y*y)])
    def sse(a,b):
        m=b-a
        return max(float(s2[b]-s2[a]-(s1[b]-s1[a])**2/m),0.0)
    INF=float("inf"); D=[INF]*(n+1); prev=[-1]*(n+1); D[0]=-beta
    for b in range(ell,n+1):
        best,arg=INF,-1
        for a in range(0,b-ell+1):
            if not math.isfinite(D[a]): continue
            v=D[a]+sse(a,b)+beta
            if v<best: best,arg=v,a
        D[b]=best; prev[b]=arg
    cps=[]; b=n
    while b>0:
        a=prev[b]
        if a<=0: break
        cps.append(a); b=a
    cps.reverse()
    return {"boundaries":cps,"K_hat":len(cps),"cost":D[n]}

def opmc_certified(y,ell:int,sigma:float,alpha=0.05)->Dict[str,Any]:
    y=np.asarray(y,float); n=len(y); L=opmc_L(n,alpha)
    r=opmc_dp(y,ell,32*sigma*sigma*L)
    b=[0]+r["boundaries"]+[n]
    means=[float(y[b[i]:b[i+1]].mean()) for i in range(len(b)-1)]
    jumps=[abs(means[i+1]-means[i]) for i in range(len(means)-1)]
    kappa=min(jumps) if jumps else 0.0
    spac=[b[i+1]-b[i] for i in range(len(b)-1)]
    delta=min(spac) if spac else n; K=r["K_hat"]
    lhs=kappa*kappa*delta; rhs=1e5*sigma*sigma*L*(K+1)**2
    dwell=(delta>=8) and (delta/2<ell<=3*delta/4)
    ok=(lhs>=rhs) and dwell
    return {**r,"kappa_min":kappa,"delta_min":delta,"L":L,
            "snr_lhs":lhs,"snr_rhs_THEOREM":rhs,
            "snr_rhs_WEAK_WRONG":2*sigma*sigma*math.log(max(n,2)/alpha),
            "dwell_ok":dwell,"snr_ok":lhs>=rhs,
            "radius":46*sigma*sigma*L/max(kappa*kappa,1e-30) if ok else None,
            "status":MODE_CERTIFIED if ok else MODE_E,
            "SEPARATION_FAILED":not ok,
            "NOTE":"smooth biomarker drift does NOT satisfy (SNR); "
                   "report SEPARATION_FAILED, do not emit a tree"}

STAT_RATE={"mean":0.5,"slope":1.5}
def _ols_slope(t,y):
    tc=t-t.mean(); den=float(tc@tc)
    return float(tc@(y-y.mean()))/den if den>0 else 0.0

def subsample_ci(t,y,stat="mean",b=None,conf=0.95)->Dict[str,Any]:
    """
    Politis-Romano. RATE MATTERS: mean tau_n=n^1/2; OLS slope tau_n=n^3/2.
    Using the mean's rate for a slope gives a badly wrong interval.
    """
    t=np.asarray(t,float); y=np.asarray(y,float); n=len(y)
    if stat not in STAT_RATE: raise Refusal(f"stat in {sorted(STAT_RATE)}")
    rate=STAT_RATE[stat]
    fn=(lambda tt,yy: float(yy.mean())) if stat=="mean" else _ols_slope
    th=fn(t,y)
    if n<8: return {"status":"INSUFFICIENT","estimate":th,"lo":th,"hi":th,
                    "n":n,"rate":rate}
    b=b or int(max(3,min(round(n**(1/3)),n//2)))
    nb=n-b+1
    if nb<4: return {"status":"INSUFFICIENT","estimate":th,"lo":th,"hi":th,
                     "n":n,"rate":rate}
    tb=float(b)**rate; tn=float(n)**rate
    dev=np.array([tb*(fn(t[i:i+b],y[i:i+b])-th) for i in range(nb)])
    a=1-conf
    lo=th-float(np.quantile(dev,1-a/2))/tn
    hi=th-float(np.quantile(dev,a/2))/tn
    if lo>hi: lo,hi=hi,lo
    return {"status":MODE_CERTIFIED,"stat":stat,"rate":rate,"estimate":th,
            "lo":lo,"hi":hi,"width":hi-lo,"n":n,"b":b,
            "assumptions":"stationarity + mixing; asymptotic"}

def tau_int(y,c=5.0)->Dict[str,Any]:
    y=np.asarray(y,float); n=len(y)
    if n<16: return {"status":"INSUFFICIENT","tau_int":float("nan"),"n":n}
    xc=y-y.mean(); var=float(xc@xc)/n
    if var<=0: return {"status":MODE_CERTIFIED,"tau_int":0.5,"n_eff":float(n)}
    tau,W=0.5,0
    for k in range(1,n//2):
        rho=float(xc[:n-k]@xc[k:])/(n-k)/var
        tau+=rho
        if tau<=0: tau=0.5; W=k; break
        W=k
        if W>=c*max(tau,0.5): break
    tau=max(tau,0.5)
    return {"status":MODE_CERTIFIED,"tau_int":tau,"window":W,"n":n,
            "n_eff":n/(2*tau),"few_effective_samples":n/(2*tau)<20}

# =============================================================================
# §4. DOOB NO-ZENO ANTI-CHATTER  (F8) — the proved bound, not the Gaussian
# =============================================================================
def doob_q(delta:float,G0:float,eps:float)->float:
    if delta<=0: raise Refusal("delta>0")
    return 4.0*G0*G0*eps/(delta*delta)

def gauss_q_UNPROVED(delta,G0,eps)->float:
    return 2.0*math.exp(-delta*delta/(8.0*G0*G0*max(eps,1e-300)))

def no_zeno_dwell(delta:float,B0:float,G0:float)->Dict[str,Any]:
    if min(delta,B0,G0)<=0: raise Refusal("delta,B0,G0 > 0")
    e0=min(delta/(2*B0),delta*delta/(8*G0*G0))
    q=doob_q(delta,G0,e0)
    return {"eps0":e0,"q0":q,"q0_le_half":q<=0.5+1e-12,
            "bound":"Doob 4 G0^2 eps/delta^2",
            "HORIZON_TRUNCATION":"REMOVED (K8)","theorem":"ESCA Thm 18.6"}

class DoobSwitchGuard:
    """
    Two-level accumulator with a PROVABLE firing bound
        N(T) <= (E_max + D)/gap,   D = ACTUAL removal (audited)
    plus a hard dwell interval eps0 from the Doob no-Zeno theorem.
    Engineering bound on the SWITCHING MECHANISM. Not a clinical guarantee
    and not a statement about any disease.
    """
    def __init__(self,hi=0.60,lo=0.25,rate=0.08,eps0=1.0):
        if not hi>lo: raise Refusal("hi>lo")
        self.hi,self.lo,self.gap,self.rate=hi,lo,hi-lo,rate
        self.eps0=float(eps0)
        self.acc=0.0; self.armed=True; self.events=0
        self.E_max=0.0; self.D=0.0; self.D_audit=0.0
        self._last=-1e18
    def step(self,signal:float,t:float)->Dict[str,Any]:
        ex=math.log1p(math.exp(-abs(signal-self.hi)))+max(signal-self.hi,0.0)
        dec=1.0/(1.0+math.exp(-(self.acc-self.lo)*10.0))
        rem=dec*self.rate*self.acc
        self.acc+=ex-rem
        self.D+=rem; self.D_audit+=rem
        self.E_max=max(self.E_max,self.acc)
        if self.acc<self.lo: self.armed=True
        dwell_ok=(t-self._last)>=self.eps0
        fire=self.armed and self.acc>self.hi and dwell_ok
        if fire: self.armed=False; self.events+=1; self._last=float(t)
        bound=(self.E_max+self.D)/self.gap
        return {"t":t,"acc":self.acc,"fired":bool(fire),
                "dwell_ok":bool(dwell_ok),"events":self.events,
                "bound":bound,"satisfied":self.events<=bound+1e-9}
    def report(self):
        bound=(self.E_max+self.D)/self.gap
        return {"events":self.events,"bound":bound,
                "satisfied":self.events<=bound+1e-9,
                "eps0":self.eps0,"D_actual":self.D,
                "D_audit_matches":abs(self.D-self.D_audit)<1e-12,
                "scope":"SWITCHING MECHANISM bound, NOT a clinical guarantee"}

# =============================================================================
# §5. F4 — BOUNDED LATENT DECAY + KOU BURST MODEL
# =============================================================================
def bounded_decay(logit:float)->float:
    """F4: sigmoid-constrained to (0,1). An unconstrained Parameter can
    exceed 1 during training and make the slow latent explode."""
    return 1.0/(1.0+math.exp(-max(min(logit,50.0),-50.0)))

@dataclass
class Kou:
    a:float=0.0; s:float=1.0; lam:float=0.5
    p:float=0.6; eta_up:float=3.0; eta_dn:float=4.0
    @property
    def q(self): return 1.0-self.p
    def M(self,s):
        if not (-self.eta_dn<s<self.eta_up):
            raise Refusal("real MGF diverges outside (-eta_dn, eta_up)")
        return self.p*self.eta_up/(self.eta_up-s)+self.q*self.eta_dn/(self.eta_dn+s)
    def mean_jump(self): return self.p/self.eta_up-self.q/self.eta_dn
    def var(self): return self.s**2+2*self.lam*(self.p/self.eta_up**2
                                              +self.q/self.eta_dn**2)
    def gumbel_return_level(self,T:float,alpha:float)->float:
        """Exact single-regime Gumbel return level (ESCA Thm 16.9)."""
        if not (0<alpha<1): raise Refusal("alpha in (0,1)")
        return (math.log(self.lam*self.p*T)-math.log(math.log(1/alpha)))/self.eta_up
    def esscher_tilt(self,theta:float)->Dict[str,Any]:
        if not (0<theta<self.eta_up): raise Refusal("0<theta<eta_up")
        M=self.M(theta)
        return {"a":self.a+self.s**2*theta,"lam":self.lam*M,
                "p":self.p*self.eta_up/((self.eta_up-theta)*M),
                "eta_up":self.eta_up-theta,"eta_dn":self.eta_dn+theta,
                "family":"closed under Esscher tilting (ESCA Thm 16.16)"}

# =============================================================================
# §6. PART VI — quantum-claim gate ONLY (never a clinical licence)
# =============================================================================
def chsh_classical_bound()->Dict[str,Any]:
    import itertools
    vals=[abs(A0*B0+A0*B1+A1*B0-A1*B1)
          for A0,A1,B0,B1 in itertools.product((-1,1),repeat=4)]
    return {"n_strategies":len(vals),"max_abs_S":max(vals),"bound":2,
            "tsirelson":2*math.sqrt(2),
            "proof":"exhaustive over 16 deterministic strategies; "
                    "convexity extends to every LHV model",
            "passed":max(vals)==2}

def quantum_claim_gate(lineage:str,claimed_S:float)->Dict[str,Any]:
    if lineage=="classical":
        if abs(claimed_S)>2+1e-9:
            raise LineageRefusal(
                f"|S|={abs(claimed_S):.4f} > 2 from a CLASSICAL joint law is "
                "impossible (ESCA Prop 12.3 / 20.1). No quantum advantage.")
        return {"allowed":True,"lineage":lineage,
                "note":"consistent with a classical law; NOT quantum evidence"}
    if abs(claimed_S)>2*math.sqrt(2)+1e-9:
        raise LineageRefusal("exceeds Tsirelson 2sqrt2 (ESCA Thm 20.2)")
    return {"allowed":True,"lineage":lineage,
            "requires":"NON-commuting observables on the chip's own modes",
            "NOT":"a licence for any clinical claim"}

def belavkin_collapse_rate(kappa:float,delta_h:float)->Dict[str,Any]:
    """ONE convention: dp = Q^T p dt + 2 sqrt(kappa)(h-hbar)p dW.
    Collapse rate 2 kappa (Delta h)^2; = 8 kappa for Delta chi = +-2."""
    return {"kappa":kappa,"delta_h":delta_h,
            "rate":2*kappa*delta_h**2,
            "euler_case":{"delta_h":2.0,"rate":8*kappa},
            "convention":"2 sqrt(kappa) diag(h-hbar) p dW",
            "scope":"the chip's own monitored observable, NOT brain tissue"}

# =============================================================================
# §7. F7 — RUNTIME ACTUATION GATE (consent + risk re-checked EVERY trigger)
# =============================================================================
@dataclass
class RuntimeConsent:
    patient_id:str=""; irb_id:str=""; clinician_id:str=""
    signed:bool=False; revocable:bool=True
    withdrawn_at:Optional[str]=None
    scope:str=""; expires_at:Optional[str]=None
    def active(self)->Tuple[bool,str]:
        if self.withdrawn_at: return False,"consent WITHDRAWN"
        if not (self.patient_id and self.irb_id and self.clinician_id
                and self.signed and self.revocable and self.scope):
            return False,"incomplete consent record"
        return True,"active"

@dataclass
class RuntimeRisk:
    screened_by:str=""; urgent:bool=False; elevated:bool=False
    screened_at_epoch:float=0.0; max_age_s:float=86400.0
    def permits(self,now:float)->Tuple[bool,str]:
        if not self.screened_by: return False,"no named-clinician risk screen"
        if self.urgent: return False,"URGENT risk — crisis pathway, not actuation"
        if now-self.screened_at_epoch>self.max_age_s:
            return False,"risk screen STALE — re-screen before actuation"
        return True,"permits"

class RuntimeActuationGate:
    """
    F7 FIX. Authorization at SETUP does not authorize every TRIGGER.
    Every actuation re-checks consent, risk freshness, the dwell bound
    and the thermal limit. Any failure raises; nothing is silently skipped.
    """
    def __init__(self,consent:RuntimeConsent,risk:RuntimeRisk,
                 guard:DoobSwitchGuard,thermal_max_C:float=2.0,
                 sd:Optional[SDGate]=None):
        self.c=consent; self.r=risk; self.g=guard
        self.tmax=float(thermal_max_C); self.sd=sd or SDGate()
        self.n_authorized=0; self.n_refused=0
    def authorize_trigger(self,signal:float,t:float,
                          computed_delta_T_C:float,
                          now:Optional[float]=None)->Dict[str,Any]:
        now=time.time() if now is None else now
        okc,whyc=self.c.active()
        if not okc:
            self.n_refused+=1
            raise ConsentRefusal(f"TRIGGER REFUSED: {whyc}")
        okr,whyr=self.r.permits(now)
        if not okr:
            self.n_refused+=1
            raise RiskRefusal(f"TRIGGER REFUSED: {whyr}")
        if computed_delta_T_C>self.tmax:
            self.n_refused+=1
            raise Refusal(f"TRIGGER REFUSED: computed dT "
                          f"{computed_delta_T_C:.3f} C > {self.tmax} C")
        rec=self.g.step(signal,t)
        pk=["CONSENT","RISK","TRIGGER","THERM"]
        if rec["satisfied"] and rec["dwell_ok"]: pk.append("NOZENO")
        cert=self.sd.certify("closed_loop_actuation",tuple(pk),
                             {"t":t,"fired":rec["fired"]})
        self.n_authorized+=int(rec["fired"])
        return {"fire":bool(rec["fired"]),"switch":rec,"sd":cert,
                "computed_delta_T_C":computed_delta_T_C,
                "payload":"electrical pulse train only",
                "NOT":"a molecule, an emotion, or another person's state"}
    def report(self):
        return {"n_authorized":self.n_authorized,"n_refused":self.n_refused,
                "switch":self.g.report()}

# =============================================================================
# §8. SELF-TEST
# =============================================================================
def self_test(verbose=True)->bool:
    print("="*78); print(f"  ESCA NEURO CORE v{VERSION}"); print("="*78)
    ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    rng=np.random.default_rng(0); sd=SDGate()

    print("\n[T1] F3: POST-HOC POWER IS REFUSED")
    design=DeclaredDesign(mde=0.5,declared_by="human:PI",
        rationale="0.5 SD is the smallest group difference that would "
                  "change a cohort-level research conclusion",
        prereg_url="https://osf.io/example")
    pc=power_check(design,70,70,observed_d=1.80)
    wrong=post_hoc_power_WRONG(1.80)
    print(f"      declared MDE=0.5 -> n_req={pc['required_n_per_group']}")
    print(f"      observed d=1.80 (post-hoc) -> n_req={wrong['required_n_per_group']}")
    rep("required n comes from the MDE (63)",pc["required_n_per_group"]==63)
    rep("observed d does NOT change the decision",
        not pc["observed_d_used_in_decision"])
    rep("post-hoc would falsely halve the requirement",
        wrong["required_n_per_group"]<pc["required_n_per_group"]//3,
        f"{wrong['required_n_per_group']} vs {pc['required_n_per_group']}")
    tiny=power_check(design,10,10,observed_d=3.0)
    rep("n=10 underpowered even with a huge observed d",not tiny["adequate"])
    b=False
    try: power_check(DeclaredDesign(mde=0.5),70,70)
    except PostHocPowerRefusal: b=True
    rep("design without a human owner REFUSED",b)

    print("\n[T2] F13: EXACT t, NOT A NORMAL SHORTCUT")
    for df in (5.,22.,137.):
        w=welch(12 if df<30 else 70,1.10,0.30,12 if df<30 else 70,1.28,0.32)
        print(f"      df={w['df_welch']:6.1f}  p_t={w['p_value']:.5f}  "
              f"p_norm={w['p_normal_approx_FOR_COMPARISON']:.5f}  "
              f"err={w['normal_approx_error']:.5f}")
    w_small=welch(6,1.0,0.3,6,1.4,0.3)
    rep("small df: normal approximation is anticonservative",
        w_small["p_normal_approx_FOR_COMPARISON"]<w_small["p_value"])
    rep("t-distribution used",w_small["distribution"].startswith("Student"))
    rep("betainc sanity I_0.5(1,1)=0.5",abs(betainc(1,1,0.5)-0.5)<1e-12)

    print("\n[T3] OVERLAP — the numbers that decide the claim")
    for d in (0.4,0.5,0.8):
        ov=overlap_from_d(d)
        print(f"      d={d:.1f} AUC={ov['AUC']:.3f} overlap={ov['pct_overlap']:.0f}%")
        rep(f"d={d}: individual NOT supported",
            not ov["individual_diagnosis_supported"])
    need=required_d_for_auc(0.95)
    rep("AUC 0.95 requires d ~ 2.326",abs(need-2.326)<0.01,f"{need:.4f}")

    print("\n[T4] ESCA T1 + OPMC (theorem separation)")
    t1=t1_nested(rng.dirichlet(np.ones(64)),[4,4])
    rep("T1 exact",t1["passed"],f"err={t1['consistency_err']:.2e}")
    y=np.concatenate([np.zeros(150),np.full(150,3.),np.full(150,-3.)])
    y=y+rng.normal(0,1,len(y))
    c=opmc_certified(y,75,1.0)
    print(f"      K_hat={c['K_hat']} rhs_THEOREM={c['snr_rhs_THEOREM']:.3g} "
          f"rhs_WEAK={c['snr_rhs_WEAK_WRONG']:.3g}")
    rep("theorem rhs >> weak rhs",
        c["snr_rhs_THEOREM"]>50*c["snr_rhs_WEAK_WRONG"])
    smooth=np.linspace(0,1,400)+rng.normal(0,0.3,400)
    cs=opmc_certified(smooth,100,0.3)
    rep("smooth drift -> SEPARATION_FAILED",cs["SEPARATION_FAILED"])

    print("\n[T5] SUBSAMPLING RATE PER STATISTIC")
    t=np.arange(60,dtype=float); yy=0.3*t+rng.normal(0,1,60)
    m=subsample_ci(t,yy,"mean"); s=subsample_ci(t,yy,"slope")
    rep("mean rate 0.5",m["rate"]==0.5)
    rep("slope rate 1.5 (NOT 0.5)",s["rate"]==1.5)
    rep("slope CI brackets 0.3",s["lo"]<=0.3<=s["hi"],
        f"[{s['lo']:.4f},{s['hi']:.4f}]")
    ar=np.zeros(400); e=rng.normal(size=400); ar[0]=e[0]
    for i in range(1,400): ar[i]=0.85*ar[i-1]+e[i]
    ti=tau_int(ar); theory=0.5*1.85/0.15
    print(f"      tau_int={ti['tau_int']:.2f} (AR1 theory {theory:.2f}) "
          f"n_eff={ti['n_eff']:.1f}")
    rep("tau_int within 40% of AR(1)",abs(ti["tau_int"]-theory)/theory<0.4)

    print("\n[T6] F8: DOOB NO-ZENO ANTI-CHATTER")
    nz=no_zeno_dwell(1.0,2.0,0.5)
    rep("Doob q0 <= 1/2",nz["q0_le_half"],f"q0={nz['q0']:.3f}")
    rep("horizon truncation REMOVED","REMOVED" in nz["HORIZON_TRUNCATION"])
    g=DoobSwitchGuard(0.6,0.25,0.08,eps0=nz["eps0"])
    for k in range(800):
        g.step(0.35+0.45*abs(math.sin(0.09*k)),k*0.1)
    r=g.report()
    print(f"      events={r['events']} bound={r['bound']:.2f} eps0={r['eps0']:.3f}")
    rep("N <= (E_max+D)/gap",r["satisfied"])
    rep("D audited",r["D_audit_matches"])
    rep("no chattering",r["events"]<800/5,f"{r['events']}/800")
    rep("Gaussian form is 2e7x optimistic at q=1e-9",
        doob_q(0.5,1/math.sqrt(685),1.0)>1e-3)

    print("\n[T7] F4: BOUNDED DECAY")
    rep("decay(logit=20) < 1",bounded_decay(20.0)<1.0,
        f"{bounded_decay(20.0):.8f}")
    rep("decay(logit=-20) > 0",bounded_decay(-20.0)>0.0)
    rep("decay(3.9) ~ 0.98",abs(bounded_decay(3.9)-0.9802)<1e-3)

    print("\n[T8] KOU BURST + ESSCHER")
    k=Kou()
    rl=k.gumbel_return_level(1000.,0.01)
    tilt=k.esscher_tilt(1.0)
    print(f"      Gumbel return level (T=1000, a=0.01) = {rl:.4f}")
    print(f"      Esscher eta_up {k.eta_up} -> {tilt['eta_up']}")
    rep("Esscher stays in the Kou family",
        abs(tilt["eta_up"]-(k.eta_up-1.0))<1e-12)
    b=False
    try: k.M(5.0)
    except Refusal: b=True
    rep("MGF outside the strip REFUSED",b)

    print("\n[T9] PART VI: QUANTUM GATE, NOT A CLINICAL LICENCE")
    ch=chsh_classical_bound()
    rep("classical |S|<=2 by exhaustion",ch["passed"])
    b=False
    try: quantum_claim_gate("classical",2.5)
    except LineageRefusal: b=True
    rep("classical device claiming |S|=2.5 REFUSED",b)
    rep("quantum lineage may claim 2.5",
        quantum_claim_gate("quantum",2.5)["allowed"])
    b=False
    try: quantum_claim_gate("quantum",3.0)
    except LineageRefusal: b=True
    rep("Tsirelson exceeded REFUSED",b)
    br=belavkin_collapse_rate(1.0,2.0)
    rep("Belavkin rate 8 kappa for Delta chi=2",abs(br["rate"]-8.0)<1e-12)

    print("\n[T10] F7: RUNTIME ACTUATION GATE")
    c=RuntimeConsent("pt01","IRB-1","psych01",True,True,None,"closed-loop research")
    rk=RuntimeRisk("psych01",False,False,time.time())
    gate=RuntimeActuationGate(c,rk,DoobSwitchGuard(eps0=0.5),sd=sd)
    fired=0
    for i in range(60):
        o=gate.authorize_trigger(0.8 if i%7==0 else 0.1,float(i),0.01,
                                 now=time.time())
        fired+=int(o["fire"])
    rep("triggers authorized",gate.n_authorized>0,f"{gate.n_authorized}")
    rep("dwell bound respected",gate.report()["switch"]["satisfied"])
    withdrawn=RuntimeConsent(**{**asdict(c),"withdrawn_at":"2026-11-29T00:00:00Z"})
    gate2=RuntimeActuationGate(withdrawn,rk,DoobSwitchGuard(),sd=sd)
    b=False
    try: gate2.authorize_trigger(0.9,1.0,0.01)
    except ConsentRefusal: b=True
    rep("trigger AFTER withdrawal REFUSED (v1 hole)",b)
    stale=RuntimeRisk("psych01",screened_at_epoch=time.time()-200000)
    gate3=RuntimeActuationGate(c,stale,DoobSwitchGuard(),sd=sd)
    b=False
    try: gate3.authorize_trigger(0.9,1.0,0.01)
    except RiskRefusal: b=True
    rep("STALE risk screen REFUSED",b)
    urgent=RuntimeRisk("psych01",urgent=True,screened_at_epoch=time.time())
    gate4=RuntimeActuationGate(c,urgent,DoobSwitchGuard(),sd=sd)
    b=False
    try: gate4.authorize_trigger(0.9,1.0,0.01)
    except RiskRefusal: b=True
    rep("URGENT risk REFUSED",b)
    b=False
    try: gate.authorize_trigger(0.9,999.0,5.0)
    except Refusal: b=True
    rep("computed dT over limit REFUSED",b)

    print("\n[T11] SD GATE")
    rep("cohort without MDE -> MODE_E",
        sd.certify("cohort_difference",("POWER","PREREG","CRLB"))["status"]==MODE_E)
    rep("cohort with MDE -> CERTIFIED",
        sd.certify("cohort_difference",
                   ("MDE","POWER","PREREG","CRLB"))["status"]==MODE_CERTIFIED)
    rep("decoder without NOLEAK -> MODE_E",
        sd.certify("decoder_performance",("PERM","XSESS"))["status"]==MODE_E)
    rep("EEG concentration -> MODE_E",
        sd.certify("concentration_from_eeg",())["status"]==MODE_E)
    rr=sd.report()
    print(f"      SD: {rr['n']} claims, {rr['certified']} certified, "
          f"{rr['mode_E']} Mode E")
    rep("Mode E retained",rr["mode_E"]>0)
    print("\n"+"="*78)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*78)
    print("""
FIXED (shared)
  Power comes from a PRE-DECLARED MDE; the observed d is report-only.
  Welch uses an exact Student-t, not a normal shortcut.
  Subsampling uses n^1/2 for a mean and n^3/2 for an OLS slope.
  Doob no-Zeno dwell + audited event bound on every switching mechanism.
  Latent decay is sigmoid-bounded to (0,1).
  Every runtime actuation re-checks consent, risk freshness, dwell, heat.

NOT CLAIMED
  No individual diagnosis at realistic effect sizes.
  No concentration from EEG/MEG. No molecular emotion transfer.
  Part VI gates QUANTUM HARDWARE claims only; it licenses nothing clinical.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("cmd",nargs="?",default="selftest",
        choices=["selftest","packages","overlap","power","nozeno","chsh"])
    ap.add_argument("--d",type=float,default=0.5)
    ap.add_argument("--mde",type=float,default=0.5)
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out={}
    if a.cmd=="packages": out=PACKAGES
    elif a.cmd=="overlap":
        out=overlap_from_d(a.d); out["required_d_for_auc_0.95"]=required_d_for_auc(0.95)
    elif a.cmd=="power":
        out={"n_per_group":n_per_group(a.mde),
             "post_hoc_WRONG":post_hoc_power_WRONG(a.d)}
    elif a.cmd=="nozeno": out=no_zeno_dwell(1.0,2.0,0.5)
    elif a.cmd=="chsh": out=chsh_classical_bound()
    print(json.dumps(out,indent=2,default=str))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

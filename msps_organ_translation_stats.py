#!/usr/bin/env python3
"""
msps_organ_translation_stats.py — v1.0.0
STATISTICAL SUPPORT FOR iPSC / ORGANOID / EDITED-CELL / ORGAN TRANSLATION  (NumPy + SciPy only)

PAI and Yoon A Limsuwan : MSPS NETWORK | ORCID 0009-0008-2374-0788 | MIT | 2026
What it is: release-gate statistics, rare-event detection arithmetic, graft surveillance monitors and a
scaling ledger (cell numbers, oxygen-diffusion limit, culture volume) for iPSC-derived tissues and organs.
What it is NOT: a protocol, a clinical-safety argument or a medical device. It gives CANDIDATE verdicts for
human review; every clinical, heritable or irreversible decision is REFUSED here. Organ cell counts and
physiological constants are order-of-magnitude literature values [Cit] and must be verified.
"""
from __future__ import annotations
import math, sys, argparse
import numpy as np
from scipy import stats

class Refusal(Exception): pass

# --------------------------------------------------------------------------- T1 anytime-valid purity, fixed-n rare fraction
def cs_halfwidth(t, alpha=0.05, sigma=0.5, rho=100.0):
    """Gaussian-mixture confidence sequence half-width per observation (Ville), sigma=1/2 for [0,1] data."""
    t=np.asarray(t,float); return sigma*np.sqrt((t+rho)*np.log((t+rho)/(rho*alpha**2)))/t

class BoundedCS:
    def __init__(self, alpha=0.05, rho=100.0): self.alpha=alpha; self.rho=rho; self.t=0; self.s=0.0
    def update(self, x):
        x=np.atleast_1d(np.asarray(x,float))
        if ((x<0)|(x>1)).any(): raise Refusal("observations must lie in [0,1]")
        self.t+=x.size; self.s+=float(x.sum())
    def bounds(self):
        if self.t==0: return 0.0,1.0
        m=self.s/self.t; h=float(cs_halfwidth(self.t,self.alpha,0.5,self.rho)); return max(0.0,m-h),min(1.0,m+h)

def cells_needed_zero_event(f_max, alpha=0.05):
    """Cells to score so that zero observed events certifies fraction <= f_max with confidence 1-alpha."""
    return int(math.ceil(math.log(alpha)/math.log1p(-f_max)))

def clopper_pearson_upper(k, n, alpha=0.05):
    return 1.0 if k>=n else float(stats.beta.ppf(1-alpha, k+1, n-k))

def release_verdict(purity_cs: BoundedCS, k_undiff, n_undiff, spec):
    """CANDIDATE_FOR_HUMAN_REVIEW | REJECT | UNDETERMINED.  Never a clinical release."""
    lo,hi=purity_cs.bounds(); ub=clopper_pearson_upper(k_undiff,n_undiff,spec.get("alpha",0.05))
    if hi < spec["purity_min"]: return "REJECT"
    if k_undiff>0 and stats.beta.ppf(spec.get("alpha",0.05), k_undiff, n_undiff-k_undiff+1) > spec["undiff_max"]: return "REJECT"
    if lo >= spec["purity_min"] and ub <= spec["undiff_max"]: return "CANDIDATE_FOR_HUMAN_REVIEW"
    return "UNDETERMINED"

# --------------------------------------------------------------------------- T2 variant detection depth (editing, genomic stability)
def detection_depth(vaf, err, alpha_site=1e-6, beta=0.05, nmax=200000):
    """Minimum read depth n and threshold k so that false-positive prob <= alpha_site at error rate err and
    power >= 1-beta at variant allele fraction vaf (exact binomial)."""
    pa=vaf+err*(1-vaf)
    for n in range(10,nmax,max(1,n//200 if False else 1) if nmax<5000 else 10):
        k=int(stats.binom.isf(alpha_site,n,err))+1   # smallest k with P(X>=k)<=alpha_site
        if stats.binom.sf(k-1,n,pa) >= 1-beta: return n,k
    return None,None

def poisson_binomial_no_event(p):
    p=np.asarray(p,float); return float(np.prod(1.0-p))

# --------------------------------------------------------------------------- T3 graft surveillance (heavy-tail-resilient)
def sign_sr_alarm_times(x, centre, B=200.0, lam=0.383):
    """Sign Shiryaev-Roberts: valid (E0 T >= B) when centre_t is a predictable conditional median under H0."""
    R=0.0
    for t,(xi,mi) in enumerate(zip(x,centre),1):
        R=(1.0+R)*(1.0+lam*np.sign(xi-mi))
        if R>=B: return t
    return None

# --------------------------------------------------------------------------- T4 scaling ledger  [Cit] order-of-magnitude values
ORGANS={ # target cells (whole organ), unit, source flag
 "liver":   dict(cells=2.0e11, kind="hepatocytes",            q=4.0e-16),
 "heart":   dict(cells=3.0e9,  kind="cardiomyocytes (LV+RV)", q=1.2e-15),
 "kidney":  dict(cells=1.0e10, kind="tubular epithelial (pair, rough)", q=1.0e-15),
 "brain":   dict(cells=8.6e10, kind="neurons",                q=3.0e-16),
 "retina":  dict(cells=1.0e8,  kind="photoreceptors",         q=1.5e-15),
 "pancreas":dict(cells=1.0e9,  kind="beta cells",             q=5.0e-16),
}
def oxygen_limit_um(q_per_cell, density_cells_per_m3=1.0e14, D=2.0e-9, C0=0.2):
    """Maximum slab thickness (um) fed from both faces: L = sqrt(2 D C0 / (rho q)) per face depth; returns penetration depth."""
    return 1e6*math.sqrt(2*D*C0/(density_cells_per_m3*q_per_cell))
def culture_volume_L(cells, density_per_mL=5.0e7):
    """Culture volume in litres: cells / (cells per mL) / 1000.  5e7/mL is a high-density perfused 3-D figure; 2e6/mL is typical suspension expansion."""
    return cells/density_per_mL/1000.0
def scaling_row(name, fraction=1.0):
    o=ORGANS[name]; n=o["cells"]*fraction
    return dict(organ=name, cells=n, volume_L=culture_volume_L(n), O2_depth_um=oxygen_limit_um(o["q"]), kind=o["kind"])

# --------------------------------------------------------------------------- refusal gate
FORBIDDEN=("safe for transplant","clinically ready","clinical readiness","guaranteed safe","cure","germline","heritable","autonomous release","state of the art","sota","approved for patients")
def claim_gate(text:str):
    low=text.lower()
    for f in FORBIDDEN:
        if f in low: raise Refusal(f"REFUSED: '{f}'. Statistics yield candidate verdicts for human review; clinical, heritable and irreversible decisions belong to clinicians, ethics and regulators.")
    return True

# --------------------------------------------------------------------------- self test
def self_test(quick=False):
    ok=True; rng=np.random.default_rng(7)
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p); print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    print("="*78); print("T1 — RELEASE GATE: anytime-valid purity CS and fixed-n rare fraction"); print("="*78)
    spec=dict(purity_min=0.95,undiff_max=1e-4,alpha=0.05)
    n0=cells_needed_zero_event(1e-4,0.05); print(f"      cells for zero-event bound 1e-4 at 95%: {n0}")
    rep("zero-event sample size = ln(0.05)/ln(1-1e-4) = 29956",n0==29956)
    cp=np.mean([clopper_pearson_upper(rng.binomial(3000,5e-4),3000)>=5e-4 for _ in range(2000)]); rep("Clopper-Pearson coverage >= 0.95",cp>=0.945,f"cov={cp:.3f}")
    R=150 if not quick else 80; falseC=0; trueC=0; ns=[]
    for r in range(R):
        for ptrue,store in ((0.94,"f"),(0.99,"t")):
            cs=BoundedCS(0.05,rho=200.0); verdict="UNDETERMINED"; n=0
            while n<20000 and verdict=="UNDETERMINED":
                cs.update(rng.random(200)<ptrue); n+=200
                lo,hi=cs.bounds(); verdict="CANDIDATE" if lo>=spec["purity_min"] else ("REJECT" if hi<spec["purity_min"] else "UNDETERMINED")
            if store=="f": falseC+=(verdict=="CANDIDATE")
            else: trueC+=(verdict=="CANDIDATE"); ns.append(n)
    print(f"      false candidate rate (true purity 0.94 < 0.95) = {falseC/R:.3f}; true-candidate rate (0.99) = {trueC/R:.2f}; median cells {int(np.median(ns))}")
    rep("anytime-valid: false candidate <= alpha",falseC/R<=0.05+1e-9)
    rep("a pure batch is eventually a candidate",trueC/R>0.9)
    cs=BoundedCS(); cs.update(np.ones(30000)); rep("verdict machinery returns CANDIDATE only for human review",release_verdict(cs,0,n0,spec)=="CANDIDATE_FOR_HUMAN_REVIEW")
    cs2=BoundedCS(); cs2.update(np.zeros(2000)); rep("impure batch -> REJECT",release_verdict(cs2,0,n0,spec)=="REJECT")
    print("\n"+"="*78); print("T2 — DETECTION DEPTH (editing off-target / clonal variants)"); print("="*78)
    for vaf,err in ((0.01,1e-3),(0.001,1e-4)):
        n,k=detection_depth(vaf,err,1e-6,0.05); print(f"      VAF {vaf:g}, error {err:g}: depth n={n}, call threshold k={k}")
        if n is None: rep(f"depth found for VAF {vaf:g}",False); continue
        pa=vaf+err*(1-vaf); fp=stats.binom.sf(k-1,n,err); pw=stats.binom.sf(k-1,n,pa)
        mc=np.mean(rng.binomial(n,pa,200000)>=k); rep(f"exact power {pw:.4f} matches Monte Carlo {mc:.4f}",abs(pw-mc)<4e-3 and pw>=0.95 and fp<=1e-6)
    p=rng.uniform(1e-7,5e-6,20000); pn=poisson_binomial_no_event(p); S=p.sum(); mc=np.mean(rng.random((20000,100))[:, :0].size==0)
    rep("Poisson-binomial: 1-S <= prod(1-p) <= exp(-S)",1-S<=pn<=math.exp(-S),f"S={S:.4f}, P(no off-target)={pn:.6f}")
    print("\n"+"="*78); print("T3 — GRAFT SURVEILLANCE (heavy tails)"); print("="*78)
    B=200.0; Rr=120 if not quick else 60; T0=[];Tg=[]
    for r in range(Rr):
        x=rng.standard_t(2.0,4000); T0.append(sign_sr_alarm_times(x,np.zeros_like(x),B) or 4000)   # null: median 0, heavy tails
        y=rng.standard_t(2.0,4000)+1.5; Tg.append(sign_sr_alarm_times(y,np.zeros_like(y),B))   # monitor started at the shift
    arl=float(np.mean(T0)); det=[t for t in Tg if t]
    print(f"      sign-SR under t2 noise (infinite variance), B=200: ARL0 = {arl:.0f}; mean delay after a +1.5 shift = {np.mean(det):.1f} steps")
    rep("ARL0 >= B under infinite-variance noise",arl>=B*0.95,f"ARL0={arl:.0f}")
    rep("shift detected",len(det)>0.9*Rr)
    print("\n"+"="*78); print("T4 — SCALING LEDGER [Cit order of magnitude]"); print("="*78)
    for nme,fr in (("liver",0.10),("heart",0.30),("kidney",1.0),("brain",1e-3),("retina",1.0),("pancreas",0.5)):
        r=scaling_row(nme,fr); print(f"      {nme:9s} fraction {fr:<6g} cells {r['cells']:.2e}  culture volume {r['volume_L']:.3g} L at 5e7/mL  O2 depth {r['O2_depth_um']:.0f} um")
    r=scaling_row("liver",0.1); rep("liver 10%: 2e10 cells -> 0.4 L at 5e7/mL (and 10 L at 2e6/mL)",abs(r["volume_L"]-0.4)<1e-12 and abs(culture_volume_L(2e10,2e6)-10)<1e-9)
    rep("whole liver 2e11 cells: 4 L at 5e7/mL, 100 L at 2e6/mL: cell NUMBER is not the binding constraint",abs(culture_volume_L(2e11)-4)<1e-9 and abs(culture_volume_L(2e11,2e6)-100)<1e-9)
    rep("hepatocyte oxygen depth within 100-250 um",100<scaling_row("liver")["O2_depth_um"]<250,f"{scaling_row('liver')['O2_depth_um']:.0f} um")
    rep("every organ needs vasculature/perfusion beyond ~0.5 mm",all(scaling_row(o)["O2_depth_um"]<500 for o in ORGANS))
    print("\n"+"="*78); print("T5 — REFUSAL GATE"); print("="*78)
    for c in ("this organoid is safe for transplant","germline editing result","autonomous release of the batch","we reach state of the art"):
        try: claim_gate(c); rep(f"refuse '{c}'",False)
        except Refusal: rep(f"refuse '{c}'",True)
    rep("neutral statement passes",claim_gate("batch purity candidate for review"))
    print("\n"+("SELF-TEST: ALL PASS" if ok else "SELF-TEST: SOME FAIL")); return ok

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("cmd",nargs="?",default="selftest",choices=["selftest","ledger"]); ap.add_argument("--quick",action="store_true"); a=ap.parse_args()
    if a.cmd=="ledger":
        for o in ORGANS: print(scaling_row(o)); return 0
    return 0 if self_test(a.quick) else 1
if __name__=="__main__": raise SystemExit(main())

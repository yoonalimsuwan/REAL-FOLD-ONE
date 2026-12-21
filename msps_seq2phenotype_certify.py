#!/usr/bin/env python3
"""
msps_seq2phenotype_certify.py — v1.0.0
CERTIFICATION TOOLKIT FOR SEQUENCE-TO-PHENOTYPE MODELS  (NumPy + SciPy only)

PAI and Yoon A Limsuwan : MSPS NETWORK | ORCID 0009-0008-2374-0788 | MIT | 2026
What it does: distance-stratified evaluation on a rugged synthetic (NK) landscape, split and Mondrian conformal
intervals, calibration (ECE, temperature scaling), e-BH false-discovery control for variant calls, and an
applicability-domain gate.  What it does NOT do: train a deep model, predict clinical outcomes, or support
heritable-editing decisions.  'State of the art' is REFUSED: it needs a benchmark, a distance-stratified
protocol and independent replication.
"""
from __future__ import annotations
import math, argparse
import numpy as np
from scipy import stats

class Refusal(Exception): pass

# ---------------------------------------------------------------- NK landscape
class NK:
    def __init__(self,N=20,K=3,seed=0):
        r=np.random.default_rng(seed); self.N=N; self.K=K
        self.nb=np.array([[i]+list(r.choice([j for j in range(N) if j!=i],K,replace=False)) for i in range(N)])
        self.tab=r.random((N,2**(K+1)))
        self.pw=2**np.arange(K+1)
    def f(self,X):
        X=np.atleast_2d(X); out=np.zeros(len(X))
        for i in range(self.N): out+=self.tab[i][(X[:,self.nb[i]]*self.pw).sum(1)]
        return out/self.N
def feats(X):
    X=np.atleast_2d(X).astype(float); N=X.shape[1]; iu=np.triu_indices(N,1)
    return np.hstack([np.ones((len(X),1)),X,X[:,iu[0]]*X[:,iu[1]]])
def ridge_fit(F,y,lam=1.0): return np.linalg.solve(F.T@F+lam*np.eye(F.shape[1]),F.T@y)
def seqs_at_distance(N,d,n,r):
    X=np.zeros((n,N),int)
    for k in range(n): X[k,r.choice(N,d,replace=False)]=1
    return X
def near_set(N,dmax):
    import itertools
    rows=[np.zeros(N,int)]
    for d in range(1,dmax+1):
        for c in itertools.combinations(range(N),d):
            x=np.zeros(N,int); x[list(c)]=1; rows.append(x)
    return np.array(rows)

# ---------------------------------------------------------------- conformal
def conformal_q(res,alpha): 
    n=len(res); k=min(n,int(math.ceil((n+1)*(1-alpha)))); return float(np.sort(np.abs(res))[k-1])

# ---------------------------------------------------------------- calibration
def ece(p,y,bins=15):
    idx=np.minimum((p*bins).astype(int),bins-1); e=0.0
    for b in range(bins):
        m=idx==b
        if m.any(): e+=m.mean()*abs(p[m].mean()-y[m].mean())
    return float(e)
def temp_scale(z,y,grid=np.linspace(0.3,4,371)):
    nll=[-(y*np.log(1/(1+np.exp(-z/T))+1e-12)+(1-y)*np.log(1-1/(1+np.exp(-z/T))+1e-12)).mean() for T in grid]
    return float(grid[int(np.argmin(nll))])

# ---------------------------------------------------------------- e-values, e-BH
def mixture_evalue(z,tau2=4.0): return (1/math.sqrt(1+tau2))*np.exp(np.asarray(z)**2*tau2/(2*(1+tau2)))
def e_bh(e,alpha):
    m=len(e); o=np.argsort(-e); ks=np.where(e[o]>=m/(alpha*np.arange(1,m+1)))[0]
    if len(ks)==0: return np.array([],int)
    return o[:ks.max()+1]

# ---------------------------------------------------------------- applicability domain
class DomainGate:
    def __init__(self,Xtr,alpha=0.01):
        self.mu=Xtr.mean(0); self.P=np.linalg.inv(np.cov(Xtr.T)+1e-9*np.eye(Xtr.shape[1])); self.thr=stats.chi2.ppf(1-alpha,Xtr.shape[1])
    def inside(self,X): d=X-self.mu; return np.einsum("ij,jk,ik->i",d,self.P,d)<=self.thr

FORBIDDEN=("state of the art","sota","clinical efficacy","predicts heritable","germline","safe for patients","guaranteed")
def claim_gate(text):
    low=text.lower()
    for f in FORBIDDEN:
        if f in low: raise Refusal(f"REFUSED '{f}': needs an independent, distance-stratified benchmark; no clinical or heritable claim from a statistical model.")
    return True

# ---------------------------------------------------------------- self test
def self_test():
    ok=True; rng=np.random.default_rng(11)
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p); print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    print("="*78); print("T1 — DISTANCE-STRATIFIED EVALUATION on a rugged NK landscape (N=20, K=3)"); print("="*78)
    L=NK(20,3,5); near=near_set(20,3); perm=rng.permutation(len(near)); tr,cal,te=near[perm[:700]],near[perm[700:1000]],near[perm[1000:]]
    w=ridge_fit(feats(tr),L.f(tr)); pred=lambda X: feats(X)@w
    rm={}
    for d in (1,2,3,5,8,12,16):
        X=seqs_at_distance(20,d,400,rng); y=L.f(X); rm[d]=float(np.sqrt(np.mean((pred(X)-y)**2)))
    print("      RMSE by Hamming distance:",{d:round(v,4) for d,v in rm.items()}); sd=float(np.std(L.f(seqs_at_distance(20,10,400,rng))))
    rep("error grows with distance from the training region",rm[12]>1.5*rm[2] and rm[16]>rm[3],f"RMSE d=2: {rm[2]:.4f}, d=12: {rm[12]:.4f}")
    print("\n"+"="*78); print("T2 — CONFORMAL COVERAGE: near calibration vs distance-matched (Mondrian) calibration"); print("="*78)
    alpha=0.1; q_near=conformal_q(L.f(cal)-pred(cal),alpha); cov_near={};cov_mond={}
    for d in (2,6,10,14):
        Xc=seqs_at_distance(20,d,300,rng); qd=conformal_q(L.f(Xc)-pred(Xc),alpha)
        Xt=seqs_at_distance(20,d,2000,rng); r_=np.abs(L.f(Xt)-pred(Xt)); cov_near[d]=float(np.mean(r_<=q_near)); cov_mond[d]=float(np.mean(r_<=qd))
    print("      coverage with near-region calibration:",{d:round(v,3) for d,v in cov_near.items()}); print("      coverage with distance-matched calibration:",{d:round(v,3) for d,v in cov_mond.items()})
    rep("near calibration under-covers far from the training region",cov_near[14]<0.8 and cov_near[10]<cov_near[2],f"d=14: {cov_near[14]:.2f}")
    rep("distance-matched calibration restores nominal 0.90 (+-0.04)",all(abs(v-0.9)<0.04 for v in cov_mond.values()))
    cc=np.mean([np.mean(np.abs(L.f(te)-pred(te))<=conformal_q(L.f(c_)-pred(c_),alpha)) for c_ in [cal[rng.choice(len(cal),200,replace=False)] for _ in range(20)]])
    rep("exchangeable case: split conformal coverage >= 0.9",cc>=0.88,f"cov={cc:.3f}")
    print("\n"+"="*78); print("T3 — CALIBRATION"); print("="*78)
    z=rng.normal(0,1.5,40000); p=1/(1+np.exp(-z)); y=(rng.random(40000)<p).astype(float)
    e_cal=ece(p,y); po=1/(1+np.exp(-2*z)); e_over=ece(po,y); T=temp_scale(2*z[:20000],y[:20000]); e_fix=ece(1/(1+np.exp(-2*z[20000:]/T)),y[20000:])
    print(f"      ECE calibrated {e_cal:.4f}; overconfident (temperature 1/2) {e_over:.4f}; after temperature scaling (T={T:.2f}) {e_fix:.4f}")
    rep("overconfidence is detected and repaired",e_cal<0.02 and e_over>0.05 and e_fix<0.02 and abs(T-2.0)<0.3)
    print("\n"+"="*78); print("T4 — e-BH FALSE-DISCOVERY CONTROL FOR VARIANT CALLS"); print("="*78)
    m=400; res={}
    for mu in (3.5,5.0):
        fd=[];pw=[]
        for r in range(300):
            nn=rng.random(m)<0.1; zz=rng.normal(0,1,m); zz[nn]+=mu*rng.choice([-1,1],nn.sum()); rej=e_bh(mixture_evalue(zz),0.1)
            fd.append(np.sum(~nn[rej])/max(1,len(rej))); pw.append(np.sum(nn[rej])/max(1,nn.sum()))
        res[mu]=(float(np.mean(fd)),float(np.mean(pw))); print(f"      effect {mu} sigma: mean FDP {res[mu][0]:.3f} (bound 0.1 x 0.9 = 0.09), power {res[mu][1]:.2f}")
    rep("FDR <= alpha (valid under arbitrary dependence)",all(v[0]<=0.1 for v in res.values()))
    rep("e-BH is conservative for moderate effects (price of dependence-free validity) but has power for strong ones",res[3.5][1]>0.1 and res[5.0][1]>0.9)
    print("\n"+"="*78); print("T5 — APPLICABILITY-DOMAIN GATE"); print("="*78)
    Xtr=rng.normal(size=(5000,10)); g=DomainGate(Xtr,0.01); fr=1-g.inside(rng.normal(size=(20000,10))).mean(); sh=g.inside(rng.normal(size=(2000,10))+3.0).mean()
    print(f"      false-reject rate {fr:.4f} (nominal 0.01); accepted fraction of a 3-sigma shifted batch {sh:.4f}")
    rep("false-reject near nominal",abs(fr-0.01)<0.006); rep("shifted batch is rejected",sh<0.01)
    print("\n"+"="*78); print("T6 — REFUSAL GATE"); print("="*78)
    for c in ("we reach state of the art","predicts heritable outcome","clinical efficacy shown"):
        try: claim_gate(c); rep(f"refuse '{c}'",False)
        except Refusal: rep(f"refuse '{c}'",True)
    rep("neutral statement passes",claim_gate("distance-stratified RMSE reported"))
    print("\n"+("SELF-TEST: ALL PASS" if ok else "SELF-TEST: SOME FAIL")); return ok
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("cmd",nargs="?",default="selftest"); ap.parse_args(); return 0 if self_test() else 1
if __name__=="__main__": raise SystemExit(main())

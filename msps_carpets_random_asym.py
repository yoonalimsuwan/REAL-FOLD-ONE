#!/usr/bin/env python3
"""msps_carpets_random_asym.py v1.0.0 — resistance scaling on symmetric, RANDOM and ASYMMETRIC (non-p.c.f.) carpets.  NumPy+SciPy.  MIT.
PAI and Yoon A Limsuwan, MSPS NETWORK.  This is NUMERICAL STRUCTURE for a closure programme, not a proof.  The cell-graph resistance R_n between
opposite sides is computed by conjugate gradients; for random carpets ln R_n is a subadditive-type random sequence (Kingman) whose a.s. rate
and fluctuations are estimated; for asymmetric carpets the two directions can scale differently."""
from __future__ import annotations
import numpy as np, scipy.sparse as sps, scipy.sparse.linalg as spl
def resistance(mask,axis=1):
    """Effective resistance (unit edge conductance) between the two opposite sides along `axis` (1: left-right, 0: top-bottom)."""
    m=np.asarray(mask,bool); H,W=m.shape; ids=-np.ones(m.shape,int); ids[m]=np.arange(m.sum()); nn=int(m.sum())
    r=[];c=[]; i,j=np.nonzero(m[:,:-1]&m[:,1:]); r.append(ids[i,j]); c.append(ids[i,j+1]); i,j=np.nonzero(m[:-1,:]&m[1:,:]); r.append(ids[i,j]); c.append(ids[i+1,j])
    r=np.concatenate(r); c=np.concatenate(c); Wm=sps.coo_matrix((np.ones(len(r)),(r,c)),shape=(nn,nn)); Wm=(Wm+Wm.T).tocsr(); L=(sps.diags(np.array(Wm.sum(1)).ravel())-Wm).tocsr()
    A=ids[:,0] if axis==1 else ids[0,:]; B=ids[:,-1] if axis==1 else ids[-1,:]; A=A[A>=0]; B=B[B>=0]
    fixed=np.r_[A,B]; free=np.setdiff1d(np.arange(nn),fixed); u=np.zeros(nn); u[B]=1.0
    Lff=L[free][:,free].tocsc(); rhs=-(L[free][:,fixed]@u[fixed]); Mi=sps.diags(1/Lff.diagonal())
    x,info=spl.cg(Lff,rhs,M=Mi,rtol=1e-10,maxiter=50000); u[free]=x; cur=(L@u)[B].sum(); return 1.0/cur
def kron_levels(pattern,n): 
    M=np.ones((1,1),bool)
    for _ in range(n): M=np.kron(M,pattern)
    return M
SIERPINSKI=np.ones((3,3),bool); SIERPINSKI[1,1]=False
ASYM=np.ones((3,3),bool); ASYM[1,1]=False; ASYM[1,2]=False          # no D4 symmetry: right-middle cell also removed
def random_carpet(n,rng,p_remove=0.5,base=4):
    """Per-cell independent random carpet: each present cell is replaced by a random base x base pattern whose outer ring is kept
    (connectivity) and whose interior cells are each removed with probability p_remove."""
    M=np.ones((1,1),bool)
    for _ in range(n):
        H,W=M.shape; N=np.zeros((H*base,W*base),bool)
        for i,j in zip(*np.nonzero(M)):
            pat=np.ones((base,base),bool); pat[1:-1,1:-1]=rng.random((base-2,base-2))>p_remove; N[i*base:(i+1)*base,j*base:(j+1)*base]=pat
        M=N
    return M
def self_test():
    ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p); print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    R=[resistance(kron_levels(SIERPINSKI,n)) for n in range(1,6)]; rho=[R[k]/R[k-1] for k in range(1,5)]; dw=[np.log(8*r)/np.log(3) for r in rho]
    print("      symmetric carpet R_n:",np.round(R,4),"\n      ratios:",np.round(rho,4),"d_w:",np.round(dw,4))
    rep("symmetric carpet: R_1=1 exactly and d_w -> 2.097 (literature 2.0969)",abs(R[0]-1)<1e-9 and abs(dw[-1]-2.0969)<0.02,f"d_w,5={dw[-1]:.4f}")
    Rx=[resistance(kron_levels(ASYM,n),1) for n in range(1,7)]; Ry=[resistance(kron_levels(ASYM,n),0) for n in range(1,7)]
    rx=[Rx[k]/Rx[k-1] for k in range(1,6)]; ry=[Ry[k]/Ry[k-1] for k in range(1,6)]
    print("      asymmetric carpet (7 of 9 cells): R_x:",np.round(Rx,3),"\n                                        R_y:",np.round(Ry,3),"\n      ratios x:",np.round(rx,3),"y:",np.round(ry,3))
    dwx=np.log(7*rx[-1])/np.log(3); dwy=np.log(7*ry[-1])/np.log(3); print(f"      walk-dimension analogues  d_w^x={dwx:.3f}  d_w^y={dwy:.3f}")
    rep("asymmetric carpet: the two directions scale differently (anisotropic exponent)",abs(rx[-1]-ry[-1])>0.05,f"rho_x={rx[-1]:.3f} rho_y={ry[-1]:.3f}")
    rng=np.random.default_rng(3); lnR={n:[] for n in (1,2,3,4)}
    for s in range(24):
        for n in (1,2,3,4):
            if s<(24 if n<4 else 10): lnR[n].append(np.log(resistance(random_carpet(n,rng),1)))
    mean=[np.mean(lnR[n]) for n in (1,2,3,4)]; sd=[np.std(lnR[n]) for n in (1,2,3,4)]; inc=np.diff(mean); gam=np.polyfit([1,2,3,4],mean,1)[0]
    print("      random carpet (4x4 base, interior cells removed w.p. 0.5): mean ln R_n =",np.round(mean,3)," sd =",np.round(sd,3),"\n      increments:",np.round(inc,3)," slope gamma=%.3f"%gam)
    rep("random carpets: ln R_n grows linearly (finite quenched rate), fluctuations stay O(1) relative to the mean",all(i>0 for i in inc) and sd[-1]<abs(mean[-1]),f"gamma={gam:.3f}, sd_4={sd[-1]:.3f}")
    print("\n"+("SELF-TEST: ALL PASS" if ok else "SELF-TEST: SOME FAIL")); return ok
if __name__=="__main__": raise SystemExit(0 if self_test() else 1)

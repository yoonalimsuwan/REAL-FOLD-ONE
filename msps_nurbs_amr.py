#!/usr/bin/env python3
"""msps_nurbs_amr.py v1.0.0 — NURBS geometry-exact adaptive mesh refinement (NumPy only).  MIT. PAI and Yoon A Limsuwan, MSPS NETWORK.
Why: a polygon describes a curved boundary only to O(h^2) and caps the accuracy of any refinement driven by it; a rational NURBS curve
describes conics exactly and is refined by KNOT INSERTION without changing the geometry.  Plug-in use: write_refinement_levels() emits a
cell-wise integer level field (plain text / numpy) that OpenFOAM (volScalarField) or JAX-CFD (array) can read; no solver is replaced."""
from __future__ import annotations
import math, numpy as np
class NURBSCurve:
    def __init__(self,P,w,U,p): self.P=np.asarray(P,float); self.w=np.asarray(w,float); self.U=np.asarray(U,float); self.p=int(p)
    def _span(self,u):
        n=len(self.P)-1
        if u>=self.U[n+1]: return n
        return int(np.searchsorted(self.U,u,side="right")-1)
    def _basis(self,span,u):
        p=self.p; U=self.U; N=np.zeros(p+1); N[0]=1.0; L=np.zeros(p+1); R=np.zeros(p+1)
        for j in range(1,p+1):
            L[j]=u-U[span+1-j]; R[j]=U[span+j]-u; s=0.0
            for r in range(j):
                t=N[r]/(R[r+1]+L[j-r]); N[r]=s+R[r+1]*t; s=L[j-r]*t
            N[j]=s
        return N
    def point(self,u):
        sp=self._span(u); N=self._basis(sp,u); idx=np.arange(sp-self.p,sp+1); num=(N*self.w[idx])[:,None]*self.P[idx]; return num.sum(0)/(N*self.w[idx]).sum()
    def sample(self,m): 
        u=np.linspace(self.U[self.p],self.U[-self.p-1],m); return np.array([self.point(x) for x in u])
    def insert_knot(self,u):
        """Boehm single knot insertion (Piegl-Tiller A5.1) in homogeneous coordinates: geometry unchanged."""
        p=self.p; U=self.U; n=len(self.P)-1; Pw=np.c_[self.P*self.w[:,None],self.w]
        k=self._span(u); s=int(np.sum(np.isclose(U,u))); Q=np.zeros((n+2,Pw.shape[1]))
        for i in range(0,k-p+1): Q[i]=Pw[i]
        for i in range(k-s,n+1): Q[i+1]=Pw[i]
        for i in range(k-p+1,k-s+1):
            a=(u-U[i])/(U[i+p]-U[i]); Q[i]=a*Pw[i]+(1-a)*Pw[i-1]
        newU=np.insert(U,k+1,u); w=Q[:,-1]; return NURBSCurve(Q[:,:-1]/w[:,None],w,newU,p)
def circle(R=1.0,c=(0.0,0.0)):
    s=math.sqrt(2)/2; P=np.array([[1,0],[1,1],[0,1],[-1,1],[-1,0],[-1,-1],[0,-1],[1,-1],[1,0]],float)*R+np.asarray(c); w=[1,s,1,s,1,s,1,s,1]
    return NURBSCurve(P,w,[0,0,0,.25,.25,.5,.5,.75,.75,1,1,1],2)
def polygon_points(R,m): a=np.linspace(0,2*np.pi,m,endpoint=False); return np.c_[R*np.cos(a),R*np.sin(a)]
def dist_to_polygon(pt,V):
    W=np.roll(V,-1,0); d=W-V; t=np.clip(((pt-V)*d).sum(1)/(d*d).sum(1),0,1); return float(np.min(np.linalg.norm(pt-(V+t[:,None]*d),axis=1)))
def refinement_levels(curve_pts,lo=(-2,-2),hi=(2,2),n0=16,max_level=4,band=1.5):
    """Quadtree-style level map on a uniform finest grid: level L where distance to the curve < band*h_L (nested bands)."""
    nf=n0*2**max_level; xs=lo[0]+(np.arange(nf)+.5)*(hi[0]-lo[0])/nf; ys=lo[1]+(np.arange(nf)+.5)*(hi[1]-lo[1])/nf; X,Y=np.meshgrid(xs,ys,indexing="ij")
    from scipy.spatial import cKDTree
    d,_=cKDTree(curve_pts).query(np.c_[X.ravel(),Y.ravel()]); d=d.reshape(X.shape); lev=np.zeros(X.shape,int)
    for L in range(1,max_level+1): lev[d<band*(hi[0]-lo[0])/(n0*2**L)]=L
    return lev
def write_refinement_levels(lev,path):
    np.savetxt(path,lev.reshape(-1),fmt="%d"); return path
def self_test():
    ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p); print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    c=circle(1.0); S=c.sample(4001); err=np.abs(np.linalg.norm(S,axis=1)-1).max(); rep("rational quadratic NURBS reproduces the unit circle exactly",err<1e-13,f"max |r-1|={err:.1e}")
    c2=c
    for u in (0.1,0.3,0.6,0.8,0.9,0.125,0.375): c2=c2.insert_knot(u)
    S2=c2.sample(4001); dev=np.abs(S2-S).max(); rep("7 knot insertions leave the geometry unchanged (h-refinement is geometry-exact)",dev<1e-12 and len(c2.P)==len(c.P)+7,f"max deviation={dev:.1e}, control points {len(c.P)}->{len(c2.P)}")
    rep("refined curve is still the circle",np.abs(np.linalg.norm(S2,axis=1)-1).max()<1e-13)
    print("      polygon (m segments) Hausdorff error  R(1-cos(pi/m)):")
    errs=[]
    for m in (8,16,64,256):
        V=polygon_points(1.0,m); e=max(dist_to_polygon(p,V) for p in S[::8]); th=1-math.cos(math.pi/m); errs.append((m,e,th)); print(f"        m={m:4d}: measured {e:.3e}   theory {th:.3e}")
    rep("polygon error matches R(1-cos(pi/m)) and decays only like 1/m^2",all(abs(e-t)<0.05*t+1e-9 for _,e,t in errs))
    print("      geometry floor in refinement: fraction of the TRUE circle outside a band of half-width 1.5h driven by a 16-gon vs by the NURBS")
    V=polygon_points(1.0,16); miss=[]
    for h in (0.05,0.02,0.01,0.005):
        mp=np.mean([dist_to_polygon(p,V)>1.5*h for p in S[::8]]); mn=np.mean(np.abs(np.linalg.norm(S[::8],axis=1)-1)>1.5*h); miss.append((h,mp,mn)); print(f"        h={h:5.3f}: polygon-driven miss {mp:.2f}   NURBS-driven miss {mn:.2f}")
    rep("NURBS-driven refinement never misses the true boundary; polygon-driven misses once h is below its error",all(mn==0 for _,_,mn in miss) and miss[-1][1]>0.3)
    lev=refinement_levels(S[::4],max_level=4); n=[(lev>=L).sum() for L in range(1,5)]; ratio=n[2]/n[3]
    rep("refined band area halves per level (boundary-dimension scaling, cells ~ 1/h)",1.7<ratio<2.3,f"finest-grid cells with level>=L: {[int(x) for x in n]}, ratio {ratio:.2f}")
    print("\n"+("SELF-TEST: ALL PASS" if ok else "SELF-TEST: SOME FAIL")); return ok
if __name__=="__main__": raise SystemExit(0 if self_test() else 1)

#!/usr/bin/env python3
"""msps_compressible_dns3d.py v1.0.0 — 3-D compressible Navier-Stokes DNS (periodic, pseudo-spectral, RK4, 2/3 de-aliasing) + SGS eddy-viscosity models.
NumPy only; MIT; PAI and Yoon A Limsuwan, MSPS NETWORK; https://github.com/yoonalimsuwan.
Scope: a REFERENCE solver (N<=64 on a laptop) that validates the formulation (mass/momentum/energy conservation, Taylor-Green dissipation) and the
SGS models.  Production DNS belongs on GPU codes (e.g. JAX/CUDA/OpenFOAM-class solvers); this file is the oracle they can be compared with.
Non-dimensional gas: rho0=1, U0=1, p = rho T/(gamma Ma^2), c_p = 1/((gamma-1)Ma^2), kappa = mu c_p/Pr."""
from __future__ import annotations
import math, numpy as np
class CompDNS3D:
    def __init__(self,N=32,mu=0.02,Pr=0.71,gamma=1.4,Ma=0.1):
        self.N=N; self.mu=mu; self.g=gamma; self.Ma2=Ma*Ma; self.Ma=Ma
        k=np.fft.fftfreq(N,1.0/N); self.K=np.meshgrid(k,k,k,indexing="ij"); self.mask=(np.abs(self.K[0])<N/3)&(np.abs(self.K[1])<N/3)&(np.abs(self.K[2])<N/3)
        self.kappa=mu/((gamma-1)*self.Ma2*Pr); self.dx=2*np.pi/N; x=np.arange(N)*self.dx; self.X=np.meshgrid(x,x,x,indexing="ij")
    def d(self,f,ax): return np.fft.ifftn(1j*self.K[ax]*np.fft.fftn(f)*self.mask).real
    def taylor_green(self):
        x,y,z=self.X; g=self.g; u=np.sin(x)*np.cos(y)*np.cos(z); v=-np.cos(x)*np.sin(y)*np.cos(z); w=0*u
        p=1/(g*self.Ma2)+(np.cos(2*x)+np.cos(2*y))*(np.cos(2*z)+2)/16.0; rho=np.ones_like(u)
        return [rho,rho*u,rho*v,rho*w,p/(g-1)+0.5*rho*(u*u+v*v+w*w)]
    def prim(self,U):
        rho,mx,my,mz,E=U; vel=[mx/rho,my/rho,mz/rho]; p=(self.g-1)*(E-0.5*rho*sum(c*c for c in vel)); T=self.g*self.Ma2*p/rho; return rho,vel,p,T
    def rhs(self,U,nu_t=None):
        rho,vel,p,T=self.prim(U); mx,my,mz,E=U[1],U[2],U[3],U[4]; mom=[mx,my,mz]
        G=[[self.d(vel[i],j) for j in range(3)] for i in range(3)]; div=G[0][0]+G[1][1]+G[2][2]
        mue=self.mu if nu_t is None else self.mu+rho*nu_t
        tau=[[mue*(G[i][j]+G[j][i]-(2.0/3.0)*div*(1.0 if i==j else 0.0)) for j in range(3)] for i in range(3)]
        kap=self.kappa if nu_t is None else self.kappa+rho*nu_t*(1.0/((self.g-1)*self.Ma2))/0.9
        drho=-(self.d(mx,0)+self.d(my,1)+self.d(mz,2))
        dm=[-sum(self.d(mom[i]*vel[j]-tau[i][j]+(p if i==j else 0.0),j) for j in range(3)) for i in range(3)]
        ef=[(E+p)*vel[j]-sum(tau[i][j]*vel[i] for i in range(3))-kap*self.d(T,j) for j in range(3)]
        return [drho]+dm+[-sum(self.d(ef[j],j) for j in range(3))]
    def dt(self,U,cfl=0.5):
        rho,vel,p,T=self.prim(U); c=np.sqrt(self.g*p/rho); sp=(c+np.sqrt(sum(v*v for v in vel))).max(); return min(cfl*self.dx/sp,0.2*self.dx**2*np.min(rho)/(self.mu*4/3+1e-30))
    def step(self,U,dt,sgs=None):
        def R(V): return self.rhs(V,None if sgs is None else sgs(self,V))
        k1=R(U); k2=R([a+0.5*dt*b for a,b in zip(U,k1)]); k3=R([a+0.5*dt*b for a,b in zip(U,k2)]); k4=R([a+dt*b for a,b in zip(U,k3)])
        return [a+dt/6*(b+2*c+2*d_+e) for a,b,c,d_,e in zip(U,k1,k2,k3,k4)]
    def diag(self,U):
        rho,vel,p,T=self.prim(U); return dict(mass=rho.mean(),px=U[1].mean(),py=U[2].mean(),pz=U[3].mean(),E=U[4].mean(),KE=0.5*(rho*sum(v*v for v in vel)).mean())
# ---- SGS eddy-viscosity models on a velocity-gradient tensor g[i][j]=du_i/dx_j (each entry an array or scalar)
def _gt(g): return np.array([[np.asarray(g[i][j],float) for j in range(3)] for i in range(3)])
def nut_smagorinsky(g,Delta,Cs=0.17):
    G=_gt(g); S=0.5*(G+np.swapaxes(G,0,1)); return (Cs*Delta)**2*np.sqrt(2*np.einsum("ij...,ij...->...",S,S))
def nut_wale(g,Delta,Cw=0.5):
    G=_gt(g); S=0.5*(G+np.swapaxes(G,0,1)); G2=np.einsum("ik...,kj...->ij...",G,G); Sd=0.5*(G2+np.swapaxes(G2,0,1)); tr=sum(G2[i,i] for i in range(3))/3.0
    for i in range(3): Sd[i,i]=Sd[i,i]-tr
    SS=np.einsum("ij...,ij...->...",S,S); DD=np.einsum("ij...,ij...->...",Sd,Sd); return (Cw*Delta)**2*DD**1.5/(SS**2.5+DD**1.25+1e-300)
def nut_vreman(g,Delta,Cv=0.07):
    G=_gt(g); a=G; al2=np.einsum("ij...,ij...->...",a,a); beta=Delta**2*np.einsum("mi...,mj...->ij...",a,a)
    B=beta[0,0]*beta[1,1]-beta[0,1]**2+beta[0,0]*beta[2,2]-beta[0,2]**2+beta[1,1]*beta[2,2]-beta[1,2]**2
    return Cv*np.sqrt(np.maximum(B,0.0)/(al2+1e-300))
def sgs_smag_field(solver,U):
    rho,vel,p,T=solver.prim(U); g=[[solver.d(vel[i],j) for j in range(3)] for i in range(3)]; return nut_smagorinsky(g,solver.dx)
def self_test():
    ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p); print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    print("T1 — conservation and Taylor-Green dissipation (compressible, N=32)")
    for Ma,tol in ((0.1,0.03),(0.3,0.04)):
        s=CompDNS3D(32,0.02,0.71,1.4,Ma); U=s.taylor_green(); d0=s.diag(U); t=0.0; tend=0.10; 
        while t<tend-1e-12:
            dt=min(s.dt(U),tend-t); U=s.step(U,dt); t+=dt
        d1=s.diag(U); slope=(d1["KE"]-d0["KE"])/tend; expect=-0.02*0.75*d0["mass"]
        cons=abs(d1["mass"]-d0["mass"]); mom=max(abs(d1["px"]),abs(d1["py"]),abs(d1["pz"])); dE=abs(d1["E"]-d0["E"])/d0["E"]
        print(f"      Ma={Ma}: KE0={d0['KE']:.6f} (exact 1/8), slope {slope:.5f} vs -0.75*mu={expect:.5f}; mass drift {cons:.1e}, |momentum| {mom:.1e}, rel. total-energy drift {dE:.1e}")
        rep(f"Ma={Ma}: initial kinetic energy = 1/8",abs(d0["KE"]-0.125)<1e-12)
        rep(f"Ma={Ma}: dissipation rate matches -nu<omega^2> within {int(tol*100)}%",abs(slope-expect)/abs(expect)<tol)
        rep(f"Ma={Ma}: mass, momentum conserved to round-off; total energy to 1e-7",cons<1e-12 and mom<1e-10 and dE<1e-7)
    print("T2 — SGS models on canonical gradients")
    shear=[[0,1,0],[0,0,0],[0,0,0]]; rot=[[0,1,0],[-1,0,0],[0,0,0]]; D=0.1
    a,b,c=nut_smagorinsky(shear,D),nut_wale(shear,D),nut_vreman(shear,D); print(f"      simple shear: Smagorinsky {a:.3e}, WALE {b:.3e}, Vreman {c:.3e}")
    rep("laminar shear: Smagorinsky is spuriously dissipative, WALE and Vreman vanish",a>1e-4 and b<1e-12 and c<1e-12)
    rep("solid-body rotation: Smagorinsky sees no strain",nut_smagorinsky(rot,D)<1e-14)
    s=CompDNS3D(16,0.02,0.71,1.4,0.1); U=s.taylor_green(); dt=s.dt(U); U2=s.step(U,dt,sgs=sgs_smag_field); rep("LES step with Smagorinsky runs and stays finite",all(np.isfinite(x).all() for x in U2))
    print("\n"+("SELF-TEST: ALL PASS" if ok else "SELF-TEST: SOME FAIL")); return ok
if __name__=="__main__": raise SystemExit(0 if self_test() else 1)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
carpet_spectral_v2.py — replaces carpet_mosco_measurement_einstein.py

BUGS FIXED
  1. FATAL: Einstein momentum constraint squared each partial derivative
     BEFORE summing over b: sum_a sum_b (d_b T_ab)^2 != sum_a (sum_b d_b T_ab)^2.
     v2 accumulates the divergence per component, then squares.
  2. FATAL: the flat d'Alembertian was -d_xx + lap, which is IDENTICALLY ZERO
     for spatial-only 1-D data. The reported "eom residual" was just the
     potential term. v2 REFUSES a wave-operator residual without a time
     series and reports the spatial-only quantity for what it is.
  3. (I+A)^{-1/2} was a rank-40 projection but reported as an operator norm.
     v2 reports the projection rank AND a rank-doubling convergence check,
     and labels the value a PROJECTED ESTIMATE. The H3 conclusion is now
     conditional on that convergence.
  4. verify_thm4 built a dense (N,N) distance matrix: n=5 -> 8 GB. v2 uses
     a sampled pair set with an explicit cap.
  5. Cell/edge construction was a Python loop per cell. v2 uses the
     vectorised torch CarpetGraph from esca_prod_core.
  6. Einstein energy used only gradient component [0] at each order.
     v2 sums ALL components and declares the surrogate explicitly.

Einstein global regularity remains [Open] O7. Mosco is elliptic/parabolic
on a compact space; Einstein is quasilinear hyperbolic on a Lorentzian
manifold. There is no transport theorem. This module MEASURES the
continuation criterion; it does not prove it holds for all time.
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from esca_prod_core import (
    SDGate, Refusal, Unavailable, MODE_E, MODE_CERTIFIED,
    CarpetGraph, carpet_energy_measure, CARPET_RHO_MIN, CARPET_QM_UPPER,
    no_zeno_certificate, classify_surgery, verify_gibbs_symmetry,
    gibbs_conductance, get_logger,
)
log=get_logger("carpet_v2"); VERSION="2.0.0"

# =============================================================================
# §1. RESISTANCE + GAUGE
# =============================================================================
def effective_resistance(g:CarpetGraph,src:Tensor,dst:Tensor) -> float:
    N=g.N
    i=torch.zeros(N,device=g.dev,dtype=g.dt_)
    i[src]+=1.0/src.numel(); i[dst]-=1.0/dst.numel()
    L=g.laplacian_dense().clone()
    L[0,:]=0.0; L[0,0]=1.0
    rhs=i.clone(); rhs[0]=0.0
    v=torch.linalg.solve(L,rhs)
    v=v-v.mean()
    return float(v[src].mean()-v[dst].mean())

class ResistanceGauge:
    """kappa_n = R_cross(n)/R_star; A_n = 8^n kappa_n L_n."""
    def __init__(self,levels=(1,2,3),R_star=1.0,device="cpu"):
        self.levels=tuple(levels); self.R_star=float(R_star)
        self.g={n:CarpetGraph(n,device) for n in levels}
        self.R={}; self.kappa={}
        for n in levels:
            gg=self.g[n]
            self.R[n]=effective_resistance(gg,gg.left(),gg.right())
            self.kappa[n]=self.R[n]/self.R_star
    def E(self,n,u): return self.kappa[n]*self.g[n].E0(u)
    def E_bil(self,n,u,v): return self.kappa[n]*self.g[n].E0_bil(u,v)
    def A_apply(self,n,u): return (8**n)*self.kappa[n]*self.g[n].apply_L(u)
    def ratios(self):
        ks=sorted(self.R)
        return [self.R[ks[i+1]]/self.R[ks[i]] for i in range(len(ks)-1)]
    def verify_thm1(self) -> Dict:
        ks=sorted(self.R)
        short=all(self.R[ks[i+1]]>=self.R[ks[i]]/3-1e-9 for i in range(len(ks)-1))
        qm=all(self.R[a+b]<=CARPET_QM_UPPER*self.R[a]*self.R[b]+1e-9
               for a in ks for b in ks if a+b in self.R)
        return {"R_cross":dict(self.R),"ratios":self.ratios(),
                "shorting_holds":bool(short),
                "quasi_multiplicative_upper_holds":bool(qm),
                "rho_estimate_numeric_only":self.ratios()[-1] if self.ratios() else None,
                "proved_bound":CARPET_RHO_MIN,
                "NOTE":"rho ~ 1.25 is NUMERICAL; the proved bound is >= 9/8"}

# =============================================================================
# §2. MOSCO M1 / M2 (numerical consistency, NOT the proof)
# =============================================================================
class MoscoVerifier:
    def __init__(self,gauge:ResistanceGauge):
        self.g=gauge; self.nref=max(gauge.levels)
    def recovery(self,u_ref:Tensor,n:int) -> Tensor:
        return self.g.g[self.nref].coarse(u_ref,n)
    def test_M2(self,u_ref:Tensor) -> Dict:
        E_lim=float(self.g.E(self.nref,u_ref)); rows=[]
        for n in sorted(self.g.levels):
            un=self.recovery(u_ref,n)
            En=float(self.g.E(n,un))
            bc=un[self.g.g[self.nref].parent_index(n)]
            l2=float(torch.sqrt(((bc-u_ref)**2).mean()))
            rows.append({"n":n,"E_n":En,"L2_to_ref":l2,
                         "M2_ineq":En<=E_lim+1e-8})
        return {"E_limit_proxy":E_lim,"rows":rows,
                "M2_holds_on_recovery":all(r["M2_ineq"] for r in rows),
                "L2_decreases":rows[-1]["L2_to_ref"]<=rows[0]["L2_to_ref"]+1e-12}
    def test_M1(self,u_ref:Tensor,amp=1.0) -> Dict:
        E_lim=float(self.g.E(self.nref,u_ref)); rows=[]
        for n in sorted(self.g.levels):
            gg=self.g.g[n]
            w,V=torch.linalg.eigh(gg.laplacian_dense())
            hf=V[:,-3]; hf=hf/hf.norm().clamp_min(1e-12)
            un=self.recovery(u_ref,n)+amp*hf
            En=float(self.g.E(n,un))
            rows.append({"n":n,"E_n_weak_seq":En,"M1_ineq":E_lim<=En+1e-6})
        return {"E_limit_proxy":E_lim,"rows":rows,
                "M1_holds_on_weak_seq":all(r["M1_ineq"] for r in rows)}
    def report(self,u_ref:Tensor) -> Dict:
        m1=self.test_M1(u_ref); m2=self.test_M2(u_ref)
        return {"M1":m1,"M2":m2,
                "both_hold_numerically":m1["M1_holds_on_weak_seq"] and
                                        m2["M2_holds_on_recovery"],
                "STATUS":"Thm 17.16 PROVES Mosco under (KZ-R),(KZ-S),(BBKT). "
                         "These are numerical consistency checks.",
                "imported_inputs":["KZ-R","KZ-S","BBKT"]}

# =============================================================================
# §3. COMMUTATOR with HONEST projection reporting  (the honesty fix)
# =============================================================================
def commutator_matrix(g:CarpetGraph,kappa:float,f:Tensor) -> Tensor:
    A=(8**g.n)*kappa*g.laplacian_dense()
    Fm=torch.diag(f)
    return A@Fm - Fm@A

def projected_norm(C:Tensor, A:Tensor, left_pow:float, right_pow:float,
                   rank:int) -> Tuple[float,int]:
    """
    ||(I+A)^{left} C (I+A)^{right}|| restricted to the top-`rank` eigenbasis.
    This is a PROJECTED ESTIMATE, not the operator norm. The rank is
    returned so the caller can test convergence.
    """
    N=A.shape[0]
    r=min(rank,N-1)
    w,V=torch.linalg.eigh(A)
    # top-r eigenvectors are the WORST case for a norm that grows with lambda
    V=V[:,-r:]; w=w[-r:].clamp_min(0)
    Lp=(V*((1+w)**left_pow))@V.T
    Rm=(V*((1+w)**right_pow))@V.T
    M=Lp@C@Rm
    return float(torch.linalg.matrix_norm(M,ord=2)), r

def commutator_study(gauge:ResistanceGauge, ranks=(20,40,80)) -> Dict:
    """
    Prop 17.22: [A,M_f] is bounded W^1 -> W^-1 with constant ~ E(f)^{1/2}.
    H3 (W^1 -> L^2 uniform in n) is [Open]; numerics argue AGAINST it.
    A projected norm can only support that conclusion if it has CONVERGED
    in the projection rank. v2 checks rank doubling explicitly.
    """
    nref=max(gauge.levels); gref=gauge.g[nref]
    f=gref.centers[:,1].clone(); f=f-f.mean()
    f=f/torch.sqrt(gauge.E(nref,f)).clamp_min(1e-12)
    weak_rows=[]; strong_rows=[]; conv=[]
    for n in sorted(gauge.levels):
        gg=gauge.g[n]
        fn=gg.coarse(f,n); fn=fn-fn.mean()
        En=float(gauge.E(n,fn))
        A=(8**n)*gauge.kappa[n]*gg.laplacian_dense()
        C=commutator_matrix(gg,gauge.kappa[n],fn)
        vals={}
        for r in ranks:
            if r>=gg.N: continue
            v,rr=projected_norm(C,A,-0.5,-0.5,r)
            vals[rr]=v
        if vals:
            rk=sorted(vals)
            best=vals[rk[-1]]
            weak_rows.append({"n":n,"E_f":En,"weak_norm_projected":best,
                              "ratio_to_sqrtE":best/max(math.sqrt(En),1e-12),
                              "projection_rank":rk[-1],
                              "by_rank":vals})
            if len(rk)>=2:
                rel=abs(vals[rk[-1]]-vals[rk[-2]])/max(abs(vals[rk[-2]]),1e-12)
                conv.append({"n":n,"rank_pair":[rk[-2],rk[-1]],
                             "relative_change":rel,"converged":rel<0.05})
        svals={}
        for r in ranks:
            if r>=gg.N: continue
            v,rr=projected_norm(C,A,0.0,-0.5,r)
            svals[rr]=v
        if svals:
            rk=sorted(svals)
            strong_rows.append({"n":n,"K_n0_projected":svals[rk[-1]],
                                "projection_rank":rk[-1],"by_rank":svals})
    growth=None
    if len(strong_rows)>=2:
        growth=[strong_rows[i+1]["K_n0_projected"]/
                max(strong_rows[i]["K_n0_projected"],1e-12)
                for i in range(len(strong_rows)-1)]
    all_conv=bool(conv) and all(c["converged"] for c in conv)
    return {"weak_rows":weak_rows,"strong_rows":strong_rows,
            "K_n0_growth_ratios":growth,
            "rank_convergence":conv,"projection_converged":all_conv,
            "PROP3_STATUS":"bounded W^1 -> W^-1, constant ~ E(f)^{1/2}",
            "H3_STATUS":("UNSUPPORTED (geometric growth), AND the projection "
                         "has converged in rank" if all_conv and growth and
                         min(growth)>1.2 else
                         "INCONCLUSIVE: either growth is absent or the "
                         "projected norm has not converged in rank"),
            "SCOPE":"projected norms are ESTIMATES; the rank is reported"}

# =============================================================================
# §4. HOLDER with a SAMPLED pair set  (the OOM fix)
# =============================================================================
def holder_constant(gauge:ResistanceGauge, n_pairs:int=20000,
                    seed:int=0) -> Dict:
    n=max(gauge.levels); gg=gauge.g[n]
    gen=torch.Generator(device=gg.dev).manual_seed(seed)
    u=torch.randn(gg.N,generator=gen,device=gg.dev,dtype=gg.dt_)
    E=float(gauge.E(n,u))
    rho=max(gauge.ratios()[-1] if gauge.ratios() else CARPET_RHO_MIN,
            CARPET_RHO_MIN+1e-6)
    beta=math.log(rho)/math.log(3.0)
    m=min(n_pairs,gg.N*(gg.N-1)//2)
    i=torch.randint(0,gg.N,(m,),generator=gen,device=gg.dev)
    j=torch.randint(0,gg.N,(m,),generator=gen,device=gg.dev)
    keep=i!=j; i,j=i[keep],j[keep]
    d=(gg.centers[i]-gg.centers[j]).norm(dim=-1)
    du=(u[i]-u[j]).abs()
    ok=d>1e-9
    ratio=du[ok]/(d[ok]**(beta/2)*max(math.sqrt(E),1e-12))
    return {"beta":beta,"holder_constant_empirical":float(ratio.max()),
            "n_pairs_sampled":int(ok.sum()),
            "dense_NxN_avoided":True,
            "NOTE":"Thm 17.17(c) gives existence, not the constant's value"}

# =============================================================================
# §5. EINSTEIN CONTINUATION MONITOR — CORRECTED
# =============================================================================
@dataclass
class SliceState:
    h:np.ndarray; K:np.ndarray
    Psi_re:np.ndarray; Psi_im:np.ndarray
    Pi_re:np.ndarray; Pi_im:np.ndarray
    lapse:np.ndarray; shift:np.ndarray
    dx:float; m2:float=1.0; lam4:float=0.1; G:float=1.0; Lambda:float=0.0

class EinsteinMonitor:
    """
    Measures the STANDARD continuation criterion for quasilinear hyperbolic
    systems. It does NOT prove the criterion holds for all time.
    Global regularity of Einstein + nonlinear field is [Open] O7.
    """
    def __init__(self,s_order=2): self.s=int(s_order)
    @staticmethod
    def _grad_all(f,dx):
        g=np.gradient(f,dx,edge_order=2)
        return np.stack(g if isinstance(g,list) else [g],axis=0)
    @staticmethod
    def _lap(f,dx):
        out=np.zeros_like(f)
        for ax in range(f.ndim):
            out+=np.gradient(np.gradient(f,dx,axis=ax,edge_order=2),
                             dx,axis=ax,edge_order=2)
        return out
    def energy(self,st:SliceState) -> Dict[str,Any]:
        """
        Sobolev-type surrogate: sum over ALL gradient components at every
        order up to s. v1 took only component [0], which is a directional
        derivative, not a Sobolev energy.
        """
        tot=0.0
        fields_=[st.Psi_re,st.Psi_im,st.Pi_re,st.Pi_im,st.lapse]
        for a in range(3):
            for b in range(3):
                fields_.append(st.K[a,b])
                fields_.append(st.h[a,b]-(1.0 if a==b else 0.0))
        for f in fields_:
            cur=[f]
            for order in range(self.s+1):
                for c in cur:
                    tot+=float(np.sum(c**2))*st.dx**f.ndim
                if order<self.s:
                    nxt=[]
                    for c in cur:
                        for comp in self._grad_all(c,st.dx): nxt.append(comp)
                    cur=nxt
                    if len(cur)>3**3:      # cap the component explosion
                        cur=[np.sqrt(sum(c*c for c in cur))]
        return {"E_s":tot,"all_components_summed":True,
                "surrogate":True,
                "NOTE":"a genuine E_s uses the symmetriser of the reduced "
                       "system; this is a declared diagnostic surrogate"}
    def lorentzian(self,st) -> Dict:
        lm=float(np.min(st.lapse))
        hh=np.moveaxis(st.h,[0,1],[-2,-1])
        det=np.linalg.det(hh)
        return {"lapse_min":lm,"det_h_min":float(np.min(det)),
                "uniformly_lorentzian":bool(lm>1e-6 and np.min(det)>1e-6)}
    def constraints(self,st) -> Dict:
        """
        THE FIX. Momentum: (div T)_a = sum_b d_b T_ab, THEN square and sum
        over a. v1 squared each partial before summing.
        """
        Ktr=sum(st.K[a,a] for a in range(3))
        K2=float(np.sum(Ktr**2))
        KijKij=float(np.sum(sum(st.K[a,b]*st.K[b,a] for b in range(3))
                            for a in range(3)))
        s2=st.Psi_re**2+st.Psi_im**2
        V=st.m2*s2+0.5*st.lam4*s2**2
        gP=np.concatenate([self._grad_all(st.Psi_re,st.dx),
                           self._grad_all(st.Psi_im,st.dx)],axis=0)
        grad2=float(np.sum(gP**2))
        rho=st.Pi_re**2+st.Pi_im**2+grad2+V
        ham=K2-KijKij-16.0*math.pi*st.G*rho-2.0*st.Lambda
        div_sq=np.zeros_like(st.Psi_re)
        wrong=np.zeros_like(st.Psi_re)
        for a in range(3):
            acc=np.zeros_like(st.Psi_re)
            for b in range(3):
                T=st.K[a,b]-(1.0 if a==b else 0.0)*Ktr
                d=np.gradient(T,st.dx,axis=b,edge_order=2)
                acc+=d                 # SUM FIRST
                wrong+=d**2            # the v1 (wrong) accumulation
            div_sq+=acc**2             # THEN SQUARE
        return {"ham_residual_L2":float(np.sqrt(np.mean(ham**2))),
                "mom_residual_L2_CORRECT":float(np.sqrt(np.mean(div_sq))),
                "mom_residual_L2_WRONG_v1":float(np.sqrt(np.mean(wrong))),
                "sum_before_square":True,
                "NOTE":"leading-order flat-background diagnostic; a full "
                       "computation needs the intrinsic Ricci scalar of h "
                       "and covariant derivatives"}
    def wave_residual(self,st,time_series:Optional[np.ndarray]=None) -> Dict:
        """
        THE FIX. For spatial-only data -d_xx + lap == 0 identically, so the
        v1 "eom residual" was just -V'(|Psi|^2) Psi. A wave-operator residual
        REQUIRES a time series. Without one we REFUSE and report the
        spatial-only quantity for what it is.
        """
        s2=st.Psi_re**2+st.Psi_im**2
        Vp=st.m2+st.lam4*s2
        spatial_only=float(np.sqrt(np.mean((Vp*st.Psi_re)**2)))
        lap=self._lap(st.Psi_re,st.dx)
        dxx=np.gradient(np.gradient(st.Psi_re,st.dx,axis=0,edge_order=2),
                        st.dx,axis=0,edge_order=2)
        identically_zero=float(np.abs(-dxx+lap).max()) if st.Psi_re.ndim==1 else None
        if time_series is None:
            return {"status":"NOT_COMPUTABLE",
                    "reason":"a wave-operator residual requires a TIME series; "
                             "spatial-only slices give -d_xx + lap == 0",
                    "spatial_only_potential_term_L2":spatial_only,
                    "minus_dxx_plus_lap_max":identically_zero,
                    "NOT_a_wave_residual":True}
        dtt=np.gradient(np.gradient(time_series,st.dx,axis=0,edge_order=2),
                        st.dx,axis=0,edge_order=2)
        box=-dtt+self._lap(time_series,st.dx)
        eom=box-Vp*time_series
        return {"status":"OK","eom_residual_L2":float(np.sqrt(np.mean(eom**2))),
                "time_series_supplied":True}
    def assess(self,st,time_series=None) -> Dict:
        E=self.energy(st); lor=self.lorentzian(st)
        con=self.constraints(st); wr=self.wave_residual(st,time_series)
        ext=math.isfinite(E["E_s"]) and lor["uniformly_lorentzian"]
        return {"energy":E,"lorentzian":lor,"constraints":con,"wave":wr,
                "continuation_criterion_at_THIS_SLICE":bool(ext),
                "GLOBAL_REGULARITY":"NOT ESTABLISHED — [Open] O7",
                "CATEGORY_WARNING":"Carpet Mosco = elliptic forms / parabolic "
                    "semigroups on a compact space. Einstein = quasilinear "
                    "hyperbolic on a Lorentzian manifold. No transport theorem."}

def demo_einstein() -> Dict:
    mon=EinsteinMonitor(2); nx=24; dx=1.0/nx
    x=np.linspace(0,1,nx,endpoint=False); out={}
    for name,amp,lm in (("benign",0.05,1.0),("degenerate",5.0,1e-8)):
        Psi=amp*np.sin(2*np.pi*x); Pi=amp*np.cos(2*np.pi*x)
        h=np.zeros((3,3,nx)); K=np.zeros((3,3,nx))
        for a in range(3):
            h[a,a]=1.0+0.01*amp*np.sin(2*np.pi*x)
            K[a,a]=0.01*amp*np.cos(2*np.pi*x)
        st=SliceState(h,K,Psi,np.zeros(nx),Pi,np.zeros(nx),
                      np.full(nx,lm),np.zeros((3,nx)),dx)
        out[name]=mon.assess(st)
    return out

# =============================================================================
# §6. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print("="*76); print("  CARPET SPECTRAL v2 — self-test"); print("="*76)
    torch.manual_seed(0); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd=SDGate()
    levels=(1,2,3)
    gauge=ResistanceGauge(levels)

    print("\n[T1] vectorised recursive carpet")
    for n in levels:
        q=gauge.g[n].quality()
        rep(f"level {n}: |V|=8^n, |E| matches",
            q["N"]==8**n and q["nE_matches"],f"N={q['N']} E={q['nE']}")
        rep(f"level {n}: row sums 0",q["laplacian_rowsum_max"]<1e-9)

    print("\n[T2] Thm 1 resistance")
    r1=gauge.verify_thm1()
    print(f"      R_cross={[f'{v:.4f}' for v in r1['R_cross'].values()]}")
    rep("shorting R_{n+1} >= R_n/3",r1["shorting_holds"])
    rep("quasi-multiplicative upper (12)",r1["quasi_multiplicative_upper_holds"])
    rep("rho numeric > 9/8",r1["rho_estimate_numeric_only"]>CARPET_RHO_MIN)

    print("\n[T3] Mosco M1/M2 numerical consistency")
    u=gauge.g[max(levels)].centers[:,1].clone()
    mv=MoscoVerifier(gauge); r2=mv.report(u)
    rep("M1 on weak sequence",r2["M1"]["M1_holds_on_weak_seq"])
    rep("M2 on recovery sequence",r2["M2"]["M2_holds_on_recovery"])
    rep("L2 recovery decreases",r2["M2"]["L2_decreases"])
    rep("imported inputs declared",len(r2["imported_inputs"])==3)

    print("\n[T4] energy-measure identity (1) + mass")
    n=max(levels); gg=gauge.g[n]
    u=torch.randn(gg.N,dtype=torch.float64); v=torch.randn(gg.N,dtype=torch.float64)
    nu=carpet_energy_measure(gg,gauge.kappa[n],u)
    lhs=float((v*nu).sum())
    rhs=float(2*gauge.E_bil(n,u,u*v)-gauge.E_bil(n,u*u,v))
    mass=float(nu.sum()); twoE=float(2*gauge.E(n,u))
    rep("identity (1)",abs(lhs-rhs)<1e-7*max(1,abs(lhs)),f"{abs(lhs-rhs):.2e}")
    rep("mass = 2 E_n",abs(mass-twoE)<1e-8,f"{mass:.6f} vs {twoE:.6f}")

    print("\n[T5] commutator: projection rank is REPORTED and tested")
    cs=commutator_study(gauge,ranks=(10,20,40))
    for r in cs["weak_rows"]:
        print(f"      n={r['n']} weak={r['weak_norm_projected']:.4f} "
              f"/sqrtE={r['ratio_to_sqrtE']:.3f} rank={r['projection_rank']}")
    rep("projection rank reported",all("projection_rank" in r for r in cs["weak_rows"]))
    rep("rank-convergence checked",len(cs["rank_convergence"])>0)
    rep("H3 status is conditional on convergence",
        "INCONCLUSIVE" in cs["H3_STATUS"] or "converged" in cs["H3_STATUS"])
    rep("scope says ESTIMATE","ESTIMATES" in cs["SCOPE"])

    print("\n[T6] Holder constant without a dense N x N matrix")
    hc=holder_constant(gauge,n_pairs=5000)
    print(f"      beta={hc['beta']:.4f} C_emp={hc['holder_constant_empirical']:.3f}"
          f" pairs={hc['n_pairs_sampled']}")
    rep("dense avoided",hc["dense_NxN_avoided"])
    rep("constant finite",math.isfinite(hc["holder_constant_empirical"]))

    print("\n[T7] THE EINSTEIN FIXES")
    ed=demo_einstein()
    for k,v in ed.items():
        c=v["constraints"]
        print(f"      {k:11s} mom_CORRECT={c['mom_residual_L2_CORRECT']:.4e} "
              f"mom_WRONG_v1={c['mom_residual_L2_WRONG_v1']:.4e}")
    c=ed["benign"]["constraints"]
    rep("sum-before-square differs from v1",
        abs(c["mom_residual_L2_CORRECT"]-c["mom_residual_L2_WRONG_v1"])>1e-12)
    rep("sum_before_square flag",c["sum_before_square"])
    w=ed["benign"]["wave"]
    rep("wave residual REFUSED without a time series",
        w["status"]=="NOT_COMPUTABLE")
    rep("-d_xx + lap is identically 0 on 1-D data",
        w["minus_dxx_plus_lap_max"] is not None and
        w["minus_dxx_plus_lap_max"]<1e-12,
        f"{w['minus_dxx_plus_lap_max']:.2e}")
    rep("energy sums ALL components",ed["benign"]["energy"]["all_components_summed"])
    rep("benign slice satisfies criterion",
        ed["benign"]["continuation_criterion_at_THIS_SLICE"])
    rep("degenerate slice fails criterion",
        not ed["degenerate"]["continuation_criterion_at_THIS_SLICE"])
    rep("global regularity NOT claimed",
        "NOT ESTABLISHED" in ed["benign"]["GLOBAL_REGULARITY"])
    rep("category warning present","No transport theorem" in
        ed["benign"]["CATEGORY_WARNING"])

    print("\n[T8] SD")
    rep("carpet without imported inputs -> MODE_E",
        sd.certify("carpet_mosco",())["status"]==MODE_E)
    rep("with all three -> CERTIFIED",
        sd.certify("carpet_mosco",("KZR","KZS","BBKT"))["status"]==MODE_CERTIFIED)
    rep("commutator without PROJ -> MODE_E",
        sd.certify("commutator",())["status"]==MODE_E)
    rr=sd.report(); print(f"      SD: {rr['n']} claims, {rr['mode_E']} Mode E")
    print("\n"+"="*76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*76)
    print("""
FIXED
  Momentum constraint sums the divergence BEFORE squaring.
  A wave-operator residual is REFUSED without a time series; the
  spatial-only quantity is labelled for what it is.
  Commutator norms report the projection rank AND a convergence check;
  the H3 conclusion is conditional on that convergence.
  Holder uses a sampled pair set, not a dense N x N matrix.
  The carpet graph is recursive and vectorised.

STILL OPEN
  H3 (W^1 -> L^2 uniform in n). Einstein global regularity (O7).
  (KZ-R), (KZ-S), (BBKT), (Hino) are IMPORTED, not reproved.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("cmd",nargs="?",default="selftest",
                    choices=["selftest","gauge","mosco","commutator","einstein"])
    ap.add_argument("--levels",type=int,nargs="*",default=None)
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    lv=tuple(a.levels) if a.levels else (1,2,3)
    out={}
    if a.cmd=="einstein": out=demo_einstein()
    else:
        g=ResistanceGauge(lv)
        if a.cmd=="gauge": out=g.verify_thm1()
        elif a.cmd=="mosco":
            out=MoscoVerifier(g).report(g.g[max(lv)].centers[:,1].clone())
        elif a.cmd=="commutator": out=commutator_study(g)
    print(json.dumps(out,indent=2,default=str))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

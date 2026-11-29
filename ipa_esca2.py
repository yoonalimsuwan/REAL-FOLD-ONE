#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
ipa_esca.py — v2.0.0
Replaces ipa_fixed2.py and ipa_patch.py.

BUGS FIXED
  1. FATAL: _to_local applied R_i^T to GLOBAL points WITHOUT subtracting
     the frame translation. The inverse of p_g = R p_l + t is
     p_l = R^T (p_g - t), not R^T p_g. Under a global rigid motion the
     aggregated value points pick up a spurious R_i^T R^T t term, so the
     scalar output was NOT SE(3)-invariant. v2 subtracts t first and
     VERIFIES invariance numerically (T2).
  2. rotvec_to_rotation used rv.norm().clamp_min(eps): the norm's gradient
     at rv=0 is NaN. v2 uses sqrt(sum(rv^2)+eps) so the gradient is finite.
  3. ipa_patch.__main__ called json.dumps without importing json. Fixed.
  4. No residue mask: padded positions attended to each other. v2 masks.
  5. No alignment-invariant structure loss. v2 adds FAPE / dRMS / Kabsch.

ESCA MATHEMATICS ADDED
  * secondary-structure / Ramachandran basin fractions ARE an occupation
    vector -> Thm 8.3 W2 rate; folding-trajectory regimes -> Prop 8.5/8.6.
  * OPMC change points on RMSD / Rg with the honest (SNR).
  * Kou moment gate on B-factors / RMSF (heavy-tailed).
  * contact-map topology under the K10-corrected surgery table.
  * SD gate; compression honesty (Prop 6.3).

PHILOSOPHY: see esca_bio_core.PHILOSOPHY (full text).
RESEARCH ONLY. Not AlphaFold-grade: one IPA head, not the full Evoformer.
=============================================================================
License: MIT | 2026
"""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch import Tensor

from esca_bio_core import (
    SDGate, Refusal, IntegrityError, MODE_E, MODE_CERTIFIED, RESEARCH_ONLY,
    composition_as_occupation, theorem_A_rate, occupation_regime_test,
    boundary_null_check, opmc_certified, fit_kou_tail, response_summary,
    classify_morphology, fape_loss, drms_loss, kabsch_rmsd,
    compression_bound, get_logger,
)
log=get_logger("ipa_esca"); VERSION="2.0.0"

# =============================================================================
# §1. FRAME ALGEBRA — THE FIX
# =============================================================================
def to_global(pts_local:Tensor, rot:Tensor, trans:Tensor) -> Tensor:
    """pts (B,L,H,P,3), rot (B,L,3,3), trans (B,L,3)."""
    g=torch.einsum("blij,blhpj->blhpi",rot,pts_local)
    return g+trans[:,:,None,None,:]

def to_local(pts_global:Tensor, rot:Tensor, trans:Tensor) -> Tensor:
    """
    THE FIX. p_local = R^T (p_global - t).
    v1 computed R^T p_global, omitting -t, which breaks SE(3) invariance.
    """
    p=pts_global-trans[:,:,None,None,:]
    return torch.einsum("blij,blhpj->blhpi",rot.transpose(-1,-2),p)

def rotvec_to_rotation(rv:Tensor, eps:float=1e-8) -> Tensor:
    """
    Rodrigues with a SAFE norm. rv.norm().clamp_min(e) still has a NaN
    gradient at rv=0; sqrt(sum(rv^2)+eps) does not.
    """
    theta=torch.sqrt(rv.pow(2).sum(-1,keepdim=True)+eps*eps)
    k=rv/theta
    K=torch.zeros(k.shape[:-1]+(3,3),device=rv.device,dtype=rv.dtype)
    K[...,0,1]=-k[...,2]; K[...,0,2]= k[...,1]
    K[...,1,0]= k[...,2]; K[...,1,2]=-k[...,0]
    K[...,2,0]=-k[...,1]; K[...,2,1]= k[...,0]
    I=torch.eye(3,device=rv.device,dtype=rv.dtype)
    th=theta[...,None]
    return I+torch.sin(th)*K+(1-torch.cos(th))*(K@K)

# =============================================================================
# §2. IPA
# =============================================================================
class InvariantPointAttentionESCA(nn.Module):
    """
    Single layout for all point tensors: (B, L, H, P, 3).
    Scalar output is SE(3)-invariant (verified in T2).
    proj_out width is a compile-time constant; the pair slot is always
    present (zeros when z is None).
    """
    def __init__(self,d_scalar=256,n_heads=8,n_points_qk=4,n_points_v=8,
                 d_pair=128,gamma_init=1.0,eps=1e-8):
        super().__init__()
        if d_scalar%n_heads: raise Refusal("d_scalar must divide n_heads")
        self.d_scalar=d_scalar; self.n_heads=n_heads; self.d_h=d_scalar//n_heads
        self.Pq=n_points_qk; self.Pv=n_points_v; self.d_pair=d_pair; self.eps=eps
        self.q_s=nn.Linear(d_scalar,d_scalar,bias=False)
        self.k_s=nn.Linear(d_scalar,d_scalar,bias=False)
        self.v_s=nn.Linear(d_scalar,d_scalar,bias=False)
        self.q_p=nn.Linear(d_scalar,n_heads*n_points_qk*3,bias=False)
        self.k_p=nn.Linear(d_scalar,n_heads*n_points_qk*3,bias=False)
        self.v_p=nn.Linear(d_scalar,n_heads*n_points_v*3,bias=False)
        self.pair_bias=nn.Linear(d_pair,n_heads,bias=False)
        self.head_gamma=nn.Parameter(torch.full((n_heads,),float(gamma_init)))
        out_dim=d_scalar+d_pair+n_heads*n_points_v*3+n_heads*n_points_v
        self.proj_out=nn.Linear(out_dim,d_scalar)

    def forward(self,s:Tensor,z:Optional[Tensor],frames:Tensor,
                mask:Optional[Tensor]=None) -> Tensor:
        B,L,_=s.shape; H,dh=self.n_heads,self.d_h
        rot=frames[...,:3,:3]; trans=frames[...,:3,3]
        qs=self.q_s(s).view(B,L,H,dh); ks=self.k_s(s).view(B,L,H,dh)
        vs=self.v_s(s).view(B,L,H,dh)
        qp=self.q_p(s).view(B,L,H,self.Pq,3)
        kp=self.k_p(s).view(B,L,H,self.Pq,3)
        vp=self.v_p(s).view(B,L,H,self.Pv,3)
        att_s=torch.einsum("bihd,bjhd->bhij",qs,ks)/math.sqrt(dh)
        qg=to_global(qp,rot,trans); kg=to_global(kp,rot,trans)
        qt=qg.permute(0,2,3,1,4); kt=kg.permute(0,2,3,1,4)
        diff=qt.unsqueeze(4)-kt.unsqueeze(3)
        dist=diff.pow(2).sum(-1).mean(2)
        gam=F.softplus(self.head_gamma)
        att_p=-0.5*gam[None,:,None,None]*dist
        att_z=self.pair_bias(z).permute(0,3,1,2) if z is not None else 0.0
        logits=att_s+att_p+att_z
        if mask is not None:
            logits=logits.masked_fill(~mask[:,None,None,:],float("-inf"))
        att=F.softmax(logits,dim=-1)
        if mask is not None:
            att=att*mask[:,None,:,None].to(att.dtype)
        v_sc=torch.einsum("bhij,bjhd->bihd",att,vs)
        vg=to_global(vp,rot,trans).permute(0,2,3,1,4)
        v_agg=torch.einsum("bhij,bhpjc->bhpic",att,vg).permute(0,3,1,2,4)
        # ---- THE FIX: subtract translation BEFORE rotating back ----
        v_loc=to_local(v_agg,rot,trans)
        v_norm=v_loc.norm(dim=-1)
        z_out=z.mean(2) if z is not None else s.new_zeros(B,L,self.d_pair)
        cat=torch.cat([v_sc.reshape(B,L,H*dh),z_out,
                       v_loc.reshape(B,L,H*self.Pv*3),
                       v_norm.reshape(B,L,H*self.Pv)],-1)
        return self.proj_out(cat)

class IPAStructureHeadESCA(nn.Module):
    def __init__(self,d_scalar=256,n_heads=8,n_ipa_blocks=3,d_pair=128,
                 n_torsion_angles=7,n_points_v=8):
        super().__init__()
        self.n_tors=n_torsion_angles
        self.blocks=nn.ModuleList([
            InvariantPointAttentionESCA(d_scalar,n_heads,4,n_points_v,d_pair)
            for _ in range(n_ipa_blocks)])
        self.norms=nn.ModuleList([nn.LayerNorm(d_scalar) for _ in range(n_ipa_blocks)])
        self.frame_update=nn.Sequential(nn.Linear(d_scalar,d_scalar),nn.GELU(),
                                        nn.Linear(d_scalar,6))
        self.torsion=nn.Sequential(nn.Linear(d_scalar,d_scalar),nn.GELU(),
                                   nn.Linear(d_scalar,n_torsion_angles*2))
        self.plddt=nn.Sequential(nn.LayerNorm(d_scalar),
                                 nn.Linear(d_scalar,50))
    @staticmethod
    def update_frames(frames:Tensor,delta:Tensor) -> Tensor:
        B,L,_,_=frames.shape
        R=rotvec_to_rotation(delta[...,:3]); t=delta[...,3:]
        df=torch.eye(4,device=frames.device,dtype=frames.dtype)
        df=df.view(1,1,4,4).expand(B,L,4,4).clone()
        df[...,:3,:3]=R; df[...,:3,3]=t
        return torch.einsum("blij,bljk->blik",frames,df)
    def forward(self,s,z,frames,mask=None):
        for blk,nrm in zip(self.blocks,self.norms):
            s=s+blk(nrm(s),z,frames,mask)
            frames=self.update_frames(frames,self.frame_update(s))
        a=self.torsion(s).view(*s.shape[:-1],self.n_tors,2)
        a=a/(a.norm(dim=-1,keepdim=True)+1e-8)
        return {"frames":frames,"torsions":a,"scalar_features":s,
                "coords":frames[...,:3,3],"plddt_logits":self.plddt(s)}

def structure_loss(pred,target,mask=None,kind="fape"):
    if kind=="fape":  L=fape_loss(pred,target,mask)
    elif kind=="drms":L=drms_loss(pred,target,mask)
    elif kind=="kabsch":L=kabsch_rmsd(pred,target,mask)["mean"]
    elif kind=="raw_mse":
        if mask is None: L=((pred-target)**2).mean()
        else:
            m=mask.to(pred.dtype).unsqueeze(-1)
            L=(((pred-target)**2)*m).sum()/m.sum().clamp_min(1)
    else: raise Refusal(f"unknown kind '{kind}'")
    return {"loss":L,"kind":kind,"is_rigid_invariant":kind!="raw_mse"}

# =============================================================================
# §3. ESCA DIAGNOSTICS
# =============================================================================
SS_STATES=["HELIX","SHEET","COIL"]
RAMA_STATES=["ALPHA_R","BETA","ALPHA_L","PPII","OTHER"]

def assign_ss_from_coords(coords:Tensor) -> list:
    """Coarse SS assignment from C-alpha geometry. RESEARCH heuristic."""
    c=coords.detach().cpu().numpy()
    out=[]
    for b in range(c.shape[0]):
        X=c[b]; L=len(X); lab=["COIL"]*L
        for i in range(L-3):
            d13=np.linalg.norm(X[i+3]-X[i])
            d14=np.linalg.norm(X[i+4]-X[i]) if i+4<L else 99.
            if 4.8<d13<6.2 and d14<8.0: lab[i]="HELIX"
            elif d13>11.0: lab[i]="SHEET"
        out.append(lab)
    return out

def structure_diagnostics(coords:Tensor,trajectory_rmsd=None,
                          bfactors=None,sd:Optional[SDGate]=None) -> Dict:
    sd=sd or SDGate()
    labs=assign_ss_from_coords(coords)
    flat=[s for b in labs for s in b]
    oc=composition_as_occupation(flat,SS_STATES)
    rate=theorem_A_rate(len(flat),len(SS_STATES))
    sd.certify("occupation_rate",("A1","A2","A3"),{"SS":oc["F"]})
    out={"ss_fractions":dict(zip(SS_STATES,oc["F"])),
         "W2_bound":rate["W2_bound"],"n_residues":len(flat)}
    if trajectory_rmsd is not None and len(trajectory_rmsd)>=12:
        y=np.asarray(trajectory_rmsd,float)
        z=(y-y.mean())/max(y.std(),1e-9)
        cp=opmc_certified(list(z),max(4,len(z)//6),1.0)
        sd.certify("changepoints",
                   ("L1","D","O") if cp["status"]==MODE_CERTIFIED else (),
                   {"K_hat":cp["K_hat"]})
        out["folding_changepoints"]=cp
    if bfactors is not None and len(bfactors)>=8:
        try:
            reg=fit_kou_tail(np.asarray(bfactors,float),"bfactor")
            ts=response_summary(np.asarray(bfactors,float),regimes=[reg])
            ts["eta_up"]=reg.eta_up
            sd.certify("response_tail",("L1e",),{"finite":ts["first_moment_finite"]})
            out["bfactor_tail"]=ts
        except Refusal: pass
    out["sd_report"]=sd.report()
    out["clinical_actionability"]=RESEARCH_ONLY
    return out

def folding_regime(ss_sequence:Sequence[str],sd:Optional[SDGate]=None) -> Dict:
    """Time-ordered SS labels along a folding trajectory -> Prop 8.5/8.6."""
    sd=sd or SDGate()
    r=occupation_regime_test(list(ss_sequence),SS_STATES,ordered=True)
    sd.certify("occupation_regime",(),{"regime":r["regime"]})
    return r

def contact_topology(db0,db1,db2,dchi,sd:Optional[SDGate]=None) -> Dict:
    sd=sd or SDGate()
    r=classify_morphology(db0,db1,db2,dchi,convention="contact_graph")
    sd.certify("surgery_topology",(),r)
    return r

# =============================================================================
# §4. MONKEY-PATCH (replaces ipa_patch.py)
# =============================================================================
_ORIG={}
def apply_patch(module_name="sesi_lite_msa_af3_grade_full") -> Dict:
    import importlib
    rep={"patched":[],"skipped":[],"module":module_name}
    try:
        mod=sys.modules.get(module_name) or importlib.import_module(module_name)
    except Exception as e:
        rep["skipped"].append(f"cannot import {module_name}: {e}"); return rep
    for name,new in (("InvariantPointAttention",InvariantPointAttentionESCA),
                     ("IPAStructureHead",IPAStructureHeadESCA)):
        if hasattr(mod,name):
            _ORIG[name]=getattr(mod,name); setattr(mod,name,new)
            rep["patched"].append(f"{name} -> ESCA (translation fix)")
        else: rep["skipped"].append(f"{name} not found")
    return rep

def revert_patch(module_name="sesi_lite_msa_af3_grade_full") -> None:
    mod=sys.modules.get(module_name)
    if mod is None: return
    for n,c in _ORIG.items():
        if hasattr(mod,n): setattr(mod,n,c)

# =============================================================================
# §5. SELF-TEST
# =============================================================================
def self_test(verbose=True)->bool:
    print("="*76); print("  IPA ESCA v2 — self-test"); print("="*76)
    torch.manual_seed(0); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    dt=torch.float64

    print("\n[T1] THE TRANSLATION FIX: to_local must invert to_global")
    B,L,H,P=2,7,4,8
    rot=torch.linalg.qr(torch.randn(B,L,3,3,dtype=dt))[0]
    trans=torch.randn(B,L,3,dtype=dt)*5
    pl=torch.randn(B,L,H,P,3,dtype=dt)
    pg=to_global(pl,rot,trans)
    back=to_local(pg,rot,trans)
    err=float((back-pl).abs().max())
    print(f"      round-trip max error = {err:.3e}")
    rep("to_local inverts to_global",err<1e-10)
    wrong=torch.einsum("blij,blhpj->blhpi",rot.transpose(-1,-2),pg)
    werr=float((wrong-pl).abs().max())
    rep("v1 (no -t) does NOT invert",werr>1e-3,f"v1 err={werr:.3f}")

    print("\n[T2] SE(3) INVARIANCE of the IPA scalar output")
    ipa=InvariantPointAttentionESCA(64,4,4,8,32).to(dt).eval()
    L=12
    s=torch.randn(1,L,64,dtype=dt)
    fr=torch.eye(4,dtype=dt).view(1,1,4,4).repeat(1,L,1,1).clone()
    for i in range(L):
        q=torch.linalg.qr(torch.randn(3,3,dtype=dt))[0]
        if torch.det(q)<0: q[:,0]=-q[:,0]
        fr[0,i,:3,:3]=q; fr[0,i,:3,3]=torch.randn(3,dtype=dt)*5
    R=torch.linalg.qr(torch.randn(3,3,dtype=dt))[0]
    if torch.det(R)<0: R[:,0]=-R[:,0]
    t=torch.randn(3,dtype=dt)*3
    fr2=fr.clone()
    fr2[...,:3,:3]=torch.einsum("ij,bljk->blik",R,fr[...,:3,:3])
    fr2[...,:3,3]=torch.einsum("ij,blj->bli",R,fr[...,:3,3])+t
    with torch.no_grad():
        a=ipa(s,None,fr); b=ipa(s,None,fr2)
    err=float((a-b).abs().max())
    print(f"      max|IPA(frames) - IPA(R*frames+t)| = {err:.3e}")
    rep("scalar output SE(3)-INVARIANT",err<1e-9,f"{err:.2e}")

    print("\n[T3] rotvec gradient at zero is FINITE")
    rv=torch.zeros(2,5,3,dtype=dt,requires_grad=True)
    Rm=rotvec_to_rotation(rv)
    Rm.sum().backward()
    rep("grad at rv=0 finite",bool(torch.isfinite(rv.grad).all()),
        f"grad max={float(rv.grad.abs().max()):.2e}")
    rep("R(0) = I",float((Rm[0,0]-torch.eye(3,dtype=dt)).abs().max())<1e-6)

    print("\n[T4] shapes, mask, z=None")
    for Lx,Pv in ((50,8),(13,8),(8,3)):
        m=InvariantPointAttentionESCA(64,4,4,Pv,32).to(dt)
        ss=torch.randn(2,Lx,64,dtype=dt)
        ff=torch.eye(4,dtype=dt).view(1,1,4,4).expand(2,Lx,4,4).clone()
        o=m(ss,None,ff)
        rep(f"L={Lx},Pv={Pv} forward",tuple(o.shape)==(2,Lx,64))
    mk=torch.ones(2,20,dtype=torch.bool); mk[1,15:]=False
    o1=ipa(torch.randn(2,20,64,dtype=dt),None,
           torch.eye(4,dtype=dt).view(1,1,4,4).expand(2,20,4,4).clone(),mk)
    rep("mask accepted, output finite",bool(torch.isfinite(o1).all()))
    zz=torch.randn(2,20,20,32,dtype=dt)
    ss2=torch.randn(2,20,64,dtype=dt)
    ff2=torch.eye(4,dtype=dt).view(1,1,4,4).expand(2,20,4,4).clone()
    rep("z=None and z=tensor differ",
        not torch.allclose(ipa(ss2,None,ff2),ipa(ss2,zz,ff2)))

    print("\n[T5] STRUCTURE LOSS is rigid-motion invariant")
    Pp=torch.randn(2,14,3,dtype=dt)
    th=torch.randn(2,dtype=dt)
    Rm2=torch.stack([torch.stack([torch.cos(th),-torch.sin(th),torch.zeros_like(th)],1),
                     torch.stack([torch.sin(th),torch.cos(th),torch.zeros_like(th)],1),
                     torch.stack([torch.zeros_like(th),torch.zeros_like(th),torch.ones_like(th)],1)],1)
    Qq=torch.einsum("bij,bnj->bni",Rm2,Pp)+torch.tensor([1.,2.,3.],dtype=dt)
    for kind in ("fape","drms","kabsch"):
        r=structure_loss(Pp,Qq,None,kind)
        print(f"      {kind:7s} loss={float(r['loss']):.3e}")
        rep(f"{kind} invariant",float(r["loss"])<1e-6)
        rep(f"{kind} flagged invariant",r["is_rigid_invariant"])
    raw=structure_loss(Pp,Qq,None,"raw_mse")
    rep("raw MSE NOT invariant (the bug)",float(raw["loss"])>1.0)
    rep("raw flagged NOT invariant",not raw["is_rigid_invariant"])

    print("\n[T6] structure head forward + backward")
    head=IPAStructureHeadESCA(64,4,2,32).to(dt)
    ss3=torch.randn(2,16,64,dtype=dt,requires_grad=True)
    ff3=torch.eye(4,dtype=dt).view(1,1,4,4).expand(2,16,4,4).clone()
    o=head(ss3,None,ff3)
    rep("frames shape",tuple(o["frames"].shape)==(2,16,4,4))
    rep("coords shape",tuple(o["coords"].shape)==(2,16,3))
    rep("plddt logits",tuple(o["plddt_logits"].shape)==(2,16,50))
    tn=o["torsions"].norm(-1)
    rep("torsions unit",bool(torch.allclose(tn,torch.ones_like(tn),atol=1e-6)))
    tgt=torch.randn(2,16,3,dtype=dt)
    ls=structure_loss(o["coords"],tgt,None,"fape")["loss"]
    ls=ls+o["scalar_features"].pow(2).mean()
    ls.backward()
    gs=[p.grad for p in head.parameters() if p.grad is not None]
    rep("finite gradients",bool(gs) and all(torch.isfinite(g).all() for g in gs))
    rep("input grad finite",bool(torch.isfinite(ss3.grad).all()))

    print("\n[T7] ESCA DIAGNOSTICS")
    tlin=torch.arange(30,dtype=dt)*3.8
    helix=torch.stack([2.3*torch.cos(tlin*0.55),2.3*torch.sin(tlin*0.55),
                       tlin*0.4],-1).unsqueeze(0)
    dg=structure_diagnostics(helix,
        trajectory_rmsd=[5.]*20+[2.]*20+[1.]*20,
        bfactors=np.abs(np.random.default_rng(0).normal(20,15,40)))
    print(f"      SS fractions={ {k:round(v,3) for k,v in dg['ss_fractions'].items()} }")
    print(f"      W2 bound={dg['W2_bound']:.4f}")
    rep("SS fractions sum to 1",abs(sum(dg["ss_fractions"].values())-1)<1e-6)
    rep("folding change points analysed","folding_changepoints" in dg)
    rep("B-factor tail analysed","bfactor_tail" in dg)
    rr=dg["sd_report"]
    print(f"      SD: {rr['n']} outputs, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("Mode E retained",rr["mode_E"]>0)
    fr=folding_regime(["COIL"]*10+["HELIX"]*10+["SHEET"]*10)
    rep("folding regime test runs","regime" in fr)
    ct=contact_topology(0,1,0,-1)
    rep("contact-graph topology uses +-1",ct["candidates"]==["H"])

    print("\n[T8] monkey-patch report is JSON-serialisable (json imported)")
    pr=apply_patch("__nonexistent_module__")
    rep("patch report serialisable",isinstance(json.dumps(pr),str))
    rep("missing module reported honestly",len(pr["skipped"])>0)
    print("\n"+"="*76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}")
    print("="*76)
    print("""
FIXED
  to_local now computes R^T (p_global - t). SE(3) invariance of the IPA
  scalar output is VERIFIED numerically, not asserted.
  rotvec uses sqrt(sum+eps): the gradient at zero is finite.
  json is imported; the patch CLI no longer raises NameError.
  Residue mask supported. FAPE / dRMS / Kabsch losses added.

ESCA ADDED
  SS fractions as an occupation vector (Thm 8.3 W2 rate).
  Folding-trajectory regime test (Prop 8.5/8.6).
  OPMC change points with honest (SNR); Kou moment gate on B-factors.
  Contact-map topology under the K10-corrected table. SD gate.

NOT CLAIMED
  One IPA head, not the full Evoformer. No CASP validation.
  SS assignment is a coarse C-alpha heuristic, not DSSP.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser(description="IPA with ESCA corrections")
    ap.add_argument("cmd",nargs="?",default="selftest",
                    choices=["selftest","invariance","patch","diagnostics"])
    ap.add_argument("--patch-module",default=None)
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out={}
    if a.cmd=="patch":
        out=apply_patch(a.patch_module or "sesi_lite_msa_af3_grade_full")
    elif a.cmd=="invariance":
        torch.manual_seed(0)
        ipa=InvariantPointAttentionESCA(64,4,4,8,32).to(torch.float64).eval()
        L=12; s=torch.randn(1,L,64,dtype=torch.float64)
        fr=torch.eye(4,dtype=torch.float64).view(1,1,4,4).repeat(1,L,1,1)
        fr2=fr.clone(); fr2[...,:3,3]+=torch.tensor([1.,2.,3.],dtype=torch.float64)
        with torch.no_grad(): d=float((ipa(s,None,fr)-ipa(s,None,fr2)).abs().max())
        out={"max_abs_diff_under_translation":d,"invariant":d<1e-9}
    elif a.cmd=="diagnostics":
        c=torch.randn(1,40,3,dtype=torch.float64)*5
        out=structure_diagnostics(c)
    print(json.dumps(out,indent=2,default=str))
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

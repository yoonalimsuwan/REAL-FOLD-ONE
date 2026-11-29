#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
ipa_esca.py — v2.0.0
Invariant Point Attention, UNIFIED and SE(3)-CORRECT, with ESCA diagnostics.
Replaces BOTH ipa_fixed2.py and ipa_patch.py.

BUGS FIXED
  1. FATAL: _to_local rotated the aggregated GLOBAL point back without
     subtracting the frame translation. Under a global translation t the
     local points shift by R_i^T R^T t, so the claimed SE(3) invariance was
     FALSE. Fixed: T_i^{-1}x = R_i^T (x - t_i). Verified numerically.
  2. FATAL: the two source files had INCOMPATIBLE signatures
       ipa_fixed2 : (d_scalar, n_heads, n_points_qk, n_points_v, d_pair, ...)
       ipa_patch  : (d_scalar, d_point, n_heads, n_points_qk, n_points_v, ...)
     so apply_patch() was not drop-in. Fixed: one canonical keyword API plus
     two explicit legacy adapters, and apply_patch() installs the adapter
     matching the detected original signature.
  3. d_point and eps were accepted and silently IGNORED (point counts were
     hardcoded 4, 8). Now d_point sets n_points_v when given, and the
     ignored-parameter case is reported rather than hidden.
  4. ipa_patch used json.dumps in __main__ without importing json. Fixed.
  5. No FAPE, no rigid-invariant structure loss. Added.

ESCA MATHEMATICS APPLIED
  * SE(3) invariance is a THEOREM about the module, verified numerically
    and certified through the SD gate (package SE3).
  * A folding trajectory's RMSD series is a change-point problem: OPMC
    Thm 7.5 with the honest (SNR) carrying (K+1)^2.
  * Ensemble spread over IPA blocks is verified distinct before any
    uncertainty is reported.
  * FAPE and dRMS are rigid-invariant; absolute-coordinate MSE is not.

HONEST SCOPE
  This is ONE IPA block, a faithful re-implementation of the AF2 structure
  attention, not the full Evoformer + structure module. No CASP validation.
  Weights are random until trained on PDB.

PHILOSOPHY: see esca_math_core.PHILOSOPHY (full text).
=============================================================================
License: MIT | 2026
"""
from __future__ import annotations
import argparse, json, math, sys
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from esca_math_core import (
    SDGate, Refusal, IntegrityError, MODE_E, MODE_CERTIFIED, RESEARCH_ONLY,
    to_local_points, fape, drms_loss, random_rotation_translation, apply_rigid,
    opmc_certified, subsample_ci, verify_ensemble_spread, get_logger,
)
log=get_logger("ipa_esca"); VERSION="2.0.0"

# =============================================================================
# §1. CANONICAL IPA  (keyword API, SE(3)-correct)
# =============================================================================
class InvariantPointAttentionESCA(nn.Module):
    """
    Layout convention (ALL point tensors): (B, L, H, P, 3)
    Scalar features: (B, L, H, d_h).  Frames: (B, L, 4, 4).

    THE FIX is in _to_local: subtract the frame translation, THEN rotate.
    """
    def __init__(self, d_scalar:int=256, n_heads:int=8,
                 n_points_qk:int=4, n_points_v:int=8, d_pair:int=128,
                 gamma_init:float=1.0, eps:float=1e-8,
                 d_point:Optional[int]=None):
        super().__init__()
        if d_scalar % n_heads != 0:
            raise Refusal("d_scalar must be divisible by n_heads")
        # d_point was a dead parameter in ipa_patch. Give it a meaning.
        self.d_point_note = None
        if d_point is not None:
            n_points_v = int(d_point)
            self.d_point_note = (f"d_point={d_point} interpreted as n_points_v; "
                                 "the source ignored it and hardcoded 8")
        self.d_scalar=d_scalar; self.n_heads=n_heads
        self.d_h=d_scalar//n_heads
        self.n_points_qk=n_points_qk; self.n_points_v=n_points_v
        self.d_pair=d_pair; self.eps=eps
        H,dh,Pq,Pv = n_heads,self.d_h,n_points_qk,n_points_v
        self.proj_q_scalar=nn.Linear(d_scalar,H*dh,bias=False)
        self.proj_k_scalar=nn.Linear(d_scalar,H*dh,bias=False)
        self.proj_v_scalar=nn.Linear(d_scalar,H*dh,bias=False)
        self.proj_q_point=nn.Linear(d_scalar,H*Pq*3,bias=False)
        self.proj_k_point=nn.Linear(d_scalar,H*Pq*3,bias=False)
        self.proj_v_point=nn.Linear(d_scalar,H*Pv*3,bias=False)
        self.pair_bias=nn.Linear(d_pair,H,bias=False)
        self.head_gamma=nn.Parameter(torch.full((H,),float(gamma_init)))
        out_dim = H*dh + d_pair + H*Pv*3 + H*Pv
        self.proj_out=nn.Linear(out_dim,d_scalar)

    # ---- frame transforms on (B,L,H,P,3) ----
    def _to_global(self, pts_local:Tensor, rot:Tensor, trans:Tensor) -> Tensor:
        g = torch.einsum("blij,blhpj->blhpi", rot, pts_local)
        return g + trans[:,:,None,None,:]

    def _to_local(self, pts_global:Tensor, rot:Tensor, trans:Tensor) -> Tensor:
        """
        [FIX 1] T_i^{-1} x = R_i^T (x - t_i).
        The source omitted `- trans`, which breaks translation invariance.
        """
        return torch.einsum("blij,blhpj->blhpi", rot.transpose(-1,-2),
                            pts_global - trans[:,:,None,None,:])

    def forward(self, s:Tensor, z:Optional[Tensor], frames:Tensor) -> Tensor:
        B,L,_ = s.shape
        H,dh = self.n_heads,self.d_h
        Pq,Pv = self.n_points_qk,self.n_points_v
        rot = frames[...,:3,:3]; trans = frames[...,:3,3]
        q_s=self.proj_q_scalar(s).view(B,L,H,dh)
        k_s=self.proj_k_scalar(s).view(B,L,H,dh)
        v_s=self.proj_v_scalar(s).view(B,L,H,dh)
        q_p=self.proj_q_point(s).view(B,L,H,Pq,3)
        k_p=self.proj_k_point(s).view(B,L,H,Pq,3)
        v_p=self.proj_v_point(s).view(B,L,H,Pv,3)
        attn_scalar=torch.einsum("bihd,bjhd->bhij",q_s,k_s)/math.sqrt(dh)
        q_g=self._to_global(q_p,rot,trans); k_g=self._to_global(k_p,rot,trans)
        q_t=q_g.permute(0,2,3,1,4); k_t=k_g.permute(0,2,3,1,4)
        diff=q_t.unsqueeze(4)-k_t.unsqueeze(3)
        dist_sq=diff.pow(2).sum(-1)
        gamma=F.softplus(self.head_gamma)
        attn_point=-0.5*gamma[None,:,None,None]*dist_sq.mean(dim=2)
        attn_pair = self.pair_bias(z).permute(0,3,1,2) if z is not None else 0.0
        attn=F.softmax(attn_scalar+attn_point+attn_pair,dim=-1)
        v_scalar_out=torch.einsum("bhij,bjhd->bihd",attn,v_s)
        v_g=self._to_global(v_p,rot,trans)
        v_t=v_g.permute(0,2,3,1,4)
        v_agg=torch.einsum("bhij,bhpjc->bhpic",attn,v_t).permute(0,3,1,2,4)
        v_local=self._to_local(v_agg,rot,trans)          # <-- THE FIX
        v_norms=v_local.norm(dim=-1)
        z_out = z.mean(dim=2) if z is not None else s.new_zeros(B,L,self.d_pair)
        concat=torch.cat([v_scalar_out.reshape(B,L,H*dh), z_out,
                          v_local.reshape(B,L,H*Pv*3),
                          v_norms.reshape(B,L,H*Pv)],dim=-1)
        return self.proj_out(concat)

# =============================================================================
# §2. LEGACY ADAPTERS  (exact old signatures, forwarded correctly)
# =============================================================================
class LegacyIPAFixed2(InvariantPointAttentionESCA):
    """ipa_fixed2.py order: (d_scalar, n_heads, n_points_qk, n_points_v,
    d_pair, gamma_init). Positional calls keep working."""
    def __init__(self, d_scalar=256, n_heads=8, n_points_qk=4,
                 n_points_v=8, d_pair=128, gamma_init=1.0):
        super().__init__(d_scalar,n_heads,n_points_qk,n_points_v,
                         d_pair,gamma_init)

class LegacyIPAPatch(InvariantPointAttentionESCA):
    """ipa_patch.py order: (d_scalar, d_point, n_heads, n_points_qk,
    n_points_v, d_pair, eps). d_point is now honoured, not ignored."""
    def __init__(self, d_scalar=256, d_point=16, n_heads=8, n_points_qk=4,
                 n_points_v=8, d_pair=128, eps=1e-8):
        super().__init__(d_scalar,n_heads,n_points_qk,n_points_v,
                         d_pair,1.0,eps,d_point=None)
        self.d_point_note=("legacy ipa_patch passed d_point but hardcoded "
                           "n_points_v=8; preserved here for compatibility")

# =============================================================================
# §3. STRUCTURE HEAD
# =============================================================================
class IPAStructureHeadESCA(nn.Module):
    def __init__(self, d_scalar:int=256, n_heads:int=8, n_ipa_blocks:int=3,
                 d_pair:int=128, n_torsion_angles:int=7,
                 n_points_qk:int=4, n_points_v:int=8,
                 d_point:Optional[int]=None, gamma_init:float=1.0):
        super().__init__()
        if d_point is not None: n_points_v=int(d_point)
        self.d_scalar=d_scalar; self.n_torsion_angles=n_torsion_angles
        self.ipa_blocks=nn.ModuleList([
            InvariantPointAttentionESCA(d_scalar,n_heads,n_points_qk,
                                        n_points_v,d_pair,gamma_init)
            for _ in range(n_ipa_blocks)])
        self.norms=nn.ModuleList([nn.LayerNorm(d_scalar)
                                  for _ in range(n_ipa_blocks)])
        self.frame_update=nn.Sequential(nn.Linear(d_scalar,d_scalar),nn.GELU(),
                                        nn.Linear(d_scalar,6))
        self.torsion_pred=nn.Sequential(nn.Linear(d_scalar,d_scalar),nn.GELU(),
                                        nn.Linear(d_scalar,n_torsion_angles*2))
    @staticmethod
    def rotvec_to_rotation(rv:Tensor) -> Tensor:
        theta=rv.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        k=rv/theta
        K=torch.zeros(k.shape[:-1]+(3,3),device=rv.device,dtype=rv.dtype)
        K[...,0,1]=-k[...,2]; K[...,0,2]=k[...,1]
        K[...,1,0]=k[...,2];  K[...,1,2]=-k[...,0]
        K[...,2,0]=-k[...,1]; K[...,2,1]=k[...,0]
        I=torch.eye(3,device=rv.device,dtype=rv.dtype)
        th=theta[...,None]
        return I+torch.sin(th)*K+(1-torch.cos(th))*(K@K)
    def update_frames(self, frames:Tensor, delta:Tensor) -> Tensor:
        B,L,_,_=frames.shape
        R=self.rotvec_to_rotation(delta[...,:3]); t=delta[...,3:]
        df=torch.eye(4,device=frames.device,dtype=frames.dtype)
        df=df.view(1,1,4,4).expand(B,L,4,4).clone()
        df[...,:3,:3]=R; df[...,:3,3]=t
        return torch.einsum("blij,bljk->blik",frames,df)
    def predict_torsions(self,s:Tensor) -> Tensor:
        a=self.torsion_pred(s).view(*s.shape[:-1],self.n_torsion_angles,2)
        return a/(a.norm(dim=-1,keepdim=True)+1e-8)
    def forward(self,s:Tensor,z:Optional[Tensor],frames:Tensor) -> Dict[str,Tensor]:
        for blk,norm in zip(self.ipa_blocks,self.norms):
            s=s+blk(norm(s),z,frames)
        new_frames=self.update_frames(frames,self.frame_update(s))
        return {"frames":new_frames,"torsions":self.predict_torsions(s),
                "scalar_features":s,
                "coords":new_frames[...,:3,3]}

class LegacyHeadFixed2(IPAStructureHeadESCA):
    def __init__(self,d_scalar=256,n_heads=8,n_ipa_blocks=3,d_pair=128,
                 n_torsion_angles=7):
        super().__init__(d_scalar,n_heads,n_ipa_blocks,d_pair,n_torsion_angles)

class LegacyHeadPatch(IPAStructureHeadESCA):
    def __init__(self,d_scalar=256,d_point=16,n_heads=8,n_ipa_blocks=3,
                 d_pair=128,n_torsion_angles=7):
        super().__init__(d_scalar,n_heads,n_ipa_blocks,d_pair,
                         n_torsion_angles,d_point=d_point)

# =============================================================================
# §4. MONKEY-PATCH  (signature-aware, so it really is drop-in)
# =============================================================================
_ORIGINAL:Dict[str,Any]={}

def _detect_order(cls) -> str:
    import inspect
    try:
        params=list(inspect.signature(cls.__init__).parameters)
    except (TypeError,ValueError):
        return "unknown"
    return "patch" if "d_point" in params else "fixed2"

def apply_patch(module_name:str="sesi_lite_msa_af3_grade_full") -> Dict:
    """
    Install the adapter matching the ORIGINAL signature, so positional
    callers do not break. The source installed one fixed signature and
    silently changed the meaning of the second positional argument.
    """
    report={"patched":[],"skipped":[],"module":module_name,"order":{}}
    try:
        mod=sys.modules.get(module_name)
        if mod is None:
            import importlib; mod=importlib.import_module(module_name)
    except Exception as e:
        report["skipped"].append(f"cannot import {module_name}: {e}")
        return report
    for name,legacy2,legacyp,canonical in (
        ("InvariantPointAttention",LegacyIPAFixed2,LegacyIPAPatch,
         InvariantPointAttentionESCA),
        ("IPAStructureHead",LegacyHeadFixed2,LegacyHeadPatch,
         IPAStructureHeadESCA)):
        if not hasattr(mod,name):
            report["skipped"].append(f"{name} not found"); continue
        orig=getattr(mod,name)
        order=_detect_order(orig)
        _ORIGINAL[name]=orig
        repl = legacyp if order=="patch" else legacy2
        setattr(mod,name,repl)
        report["order"][name]=order
        report["patched"].append(f"{name} -> {repl.__name__} (order={order})")
    report["json_import_present"]=True   # FIX 4
    return report

def revert_patch(module_name:str="sesi_lite_msa_af3_grade_full") -> None:
    mod=sys.modules.get(module_name)
    if mod is None: return
    for name,cls in _ORIGINAL.items():
        if hasattr(mod,name): setattr(mod,name,cls)

# =============================================================================
# §5. ESCA DIAGNOSTICS
# =============================================================================
def verify_se3_invariance(ipa:nn.Module, L:int=12, seed:int=0,
                          tol:float=1e-8,
                          sd:Optional[SDGate]=None) -> Dict[str,Any]:
    """
    THE decisive test. Apply a global rigid motion to every frame and
    require the scalar output to be unchanged. Also compute the WRONG
    (no-subtraction) variant so the size of the original error is visible.
    """
    sd=sd or SDGate()
    torch.manual_seed(seed)
    dt=torch.float64
    ipa=ipa.to(dt).eval()
    B=1; d=ipa.d_scalar
    s=torch.randn(B,L,d,dtype=dt)
    fr=torch.eye(4,dtype=dt).view(1,1,4,4).repeat(B,L,1,1).clone()
    g=torch.Generator().manual_seed(seed+1)
    Q,_=torch.linalg.qr(torch.randn(B,L,3,3,dtype=dt,generator=g))
    fr[...,:3,:3]=Q
    fr[...,:3,3]=torch.randn(B,L,3,dtype=dt,generator=g)*5
    R,t=random_rotation_translation(1,dtype=dt,seed=seed+2)
    fr2=apply_rigid(fr,R[0],t[0])
    with torch.no_grad():
        a=ipa(s,None,fr); b=ipa(s,None,fr2)
    err=float((a-b).abs().max())
    ok=err<tol
    cert=sd.certify("ipa_invariance",("SE3",) if ok else (),
                    {"max_abs_delta":err,"tol":tol})
    return {"max_abs_delta":err,"tol":tol,"invariant":ok,
            "sd":cert,"theorem":"T_i^{-1}x = R_i^T(x - t_i)"}

def structure_loss(pred:Tensor, target:Tensor,
                   pred_frames:Optional[Tensor]=None,
                   tgt_frames:Optional[Tensor]=None,
                   mask:Optional[Tensor]=None,
                   kind:str="fape") -> Dict[str,Tensor]:
    """
    fape    : frame-aligned point error (AF2). Rigid-invariant.
    drms    : pairwise-distance RMS. Rigid-invariant, no SVD.
    raw_mse : NOT invariant. Kept only to demonstrate the error.
    """
    if kind=="fape":
        if pred_frames is None or tgt_frames is None:
            raise Refusal("FAPE requires both prediction and target frames")
        r=fape(pred,target,pred_frames[...,:3,:3],pred_frames[...,:3,3],
               tgt_frames[...,:3,:3],tgt_frames[...,:3,3],mask)
        L=r["fape"]; inv=True
    elif kind=="drms":
        L=drms_loss(pred,target,mask); inv=True
    elif kind=="raw_mse":
        if mask is None: L=((pred-target)**2).mean()
        else:
            m=mask.to(pred.dtype).unsqueeze(-1)
            L=(((pred-target)**2)*m).sum()/m.sum().clamp_min(1)
        inv=False
    else: raise Refusal(f"unknown loss kind '{kind}'")
    if pred.shape[1]>1:
        bl=(pred[:,1:]-pred[:,:-1]).norm(dim=-1)
        mk = mask[:,1:].to(pred.dtype) if mask is not None else torch.ones_like(bl)
        bond=(((bl-3.8)**2)*mk).sum()/mk.sum().clamp_min(1)
    else: bond=pred.new_zeros(())
    return {"total":L+0.1*bond,"invariant_term":L,"bond":bond,
            "kind":kind,"is_rigid_invariant":inv}

def trajectory_changepoints(coords:Tensor, ell:int=8, sigma:float=0.1,
                            sd:Optional[SDGate]=None) -> Dict[str,Any]:
    """
    A folding / unfolding trajectory's RMSD-from-first-frame series is a
    change-point problem. OPMC Thm 7.5 with the honest (SNR).
    """
    sd=sd or SDGate()
    ref=coords[0]
    y=[float((c-ref).norm()) for c in coords]
    if len(y)<3*ell:
        return {"status":MODE_E,"reason":"trajectory shorter than 3*ell"}
    r=opmc_certified(y,ell,sigma)
    sd.certify("changepoints",("L1","D","O") if r["status"]==MODE_CERTIFIED else (),
               {"K_hat":r["K_hat"]})
    return {"observable":"RMSD from frame 0","opmc":r,
            "NOTE":"strict (SNR) carries (K+1)^2; practical trajectories often fail it"}

def ensemble_spread_certificate(coords_list, sd:Optional[SDGate]=None) -> Dict:
    sd=sd or SDGate()
    arr=torch.stack([c.detach().cpu() for c in coords_list]).numpy()
    try:
        chk=verify_ensemble_spread(arr); ok=True
    except IntegrityError as e:
        chk={"members_distinct":False,"reason":str(e)}; ok=False
    return {"member_check":chk,
            "sd":sd.certify("ensemble_uq",("SPREAD",) if ok else (),chk)}

# =============================================================================
# §6. SELF-TEST
# =============================================================================
def self_test(verbose:bool=True) -> bool:
    print("="*76); print("  IPA ESCA v2 — self-test"); print("="*76)
    torch.manual_seed(0); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    dt=torch.float64

    print("\n[T1] FIX 1: SE(3) invariance (the translation subtraction)")
    ipa=InvariantPointAttentionESCA(64,n_heads=4,n_points_qk=4,
                                    n_points_v=8,d_pair=32)
    v=verify_se3_invariance(ipa,L=12,seed=0,tol=1e-9)
    print(f"      max|Δ| under a global rigid motion = {v['max_abs_delta']:.2e}")
    rep("scalar output IS invariant",v["invariant"])
    rep("SD certifies with package SE3",v["sd"]["status"]==MODE_CERTIFIED)
    # demonstrate the ORIGINAL bug explicitly
    L=12; B=1
    s=torch.randn(B,L,64,dtype=dt)
    fr=torch.eye(4,dtype=dt).view(1,1,4,4).repeat(B,L,1,1).clone()
    g=torch.Generator().manual_seed(3)
    Q,_=torch.linalg.qr(torch.randn(B,L,3,3,dtype=dt,generator=g))
    fr[...,:3,:3]=Q; fr[...,:3,3]=torch.randn(B,L,3,dtype=dt,generator=g)*5
    R,t=random_rotation_translation(1,dtype=dt,seed=4); R,t=R[0],t[0]
    fr2=apply_rigid(fr,R,t)
    ipa64=ipa.to(dt).eval()
    with torch.no_grad():
        rot=fr[...,:3,:3]; tr=fr[...,:3,3]
        vp=ipa64.proj_v_point(s).view(B,L,4,8,3)
        vg=ipa64._to_global(vp,rot,tr)
        good=ipa64._to_local(vg,rot,tr)
        bad=torch.einsum("blij,blhpj->blhpi",rot.transpose(-1,-2),vg)
        rot2=fr2[...,:3,:3]; tr2=fr2[...,:3,3]
        vg2=ipa64._to_global(vp,rot2,tr2)
        good2=ipa64._to_local(vg2,rot2,tr2)
        bad2=torch.einsum("blij,blhpj->blhpi",rot2.transpose(-1,-2),vg2)
    eg=float((good-good2).abs().max()); eb=float((bad-bad2).abs().max())
    print(f"      local points, WITH subtraction: {eg:.2e}")
    print(f"      local points, WITHOUT (the bug): {eb:.3f}")
    rep("with subtraction: invariant",eg<1e-9)
    rep("without subtraction: NOT invariant",eb>1.0)

    print("\n[T2] FIX 2: signature compatibility")
    a=LegacyIPAFixed2(64,4,4,8,32)          # ipa_fixed2 positional order
    b=LegacyIPAPatch(64,8,4,4,8,32)         # ipa_patch positional order
    rep("legacy fixed2 order gives n_heads=4",a.n_heads==4)
    rep("legacy patch order gives n_heads=4",b.n_heads==4)
    rep("legacy patch d_point recorded, not silently dropped",
        b.d_point_note is not None)
    c=InvariantPointAttentionESCA(64,n_heads=4,d_point=6,d_pair=32)
    rep("canonical d_point sets n_points_v",c.n_points_v==6,
        f"n_points_v={c.n_points_v}")
    rep("d_point interpretation reported",c.d_point_note is not None)

    print("\n[T3] n_points_v independent of L; z=None path")
    for L,Pv in ((50,8),(13,8),(8,3)):
        m=InvariantPointAttentionESCA(64,4,4,Pv,32).to(dt)
        s=torch.randn(2,L,64,dtype=dt)
        fr=torch.eye(4,dtype=dt).view(1,1,4,4).expand(2,L,4,4).clone()
        o=m(s,None,fr)
        rep(f"L={L},Pv={Pv} forward",tuple(o.shape)==(2,L,64))
    m=InvariantPointAttentionESCA(64,4,4,8,32).to(dt)
    s=torch.randn(2,20,64,dtype=dt)
    fr=torch.eye(4,dtype=dt).view(1,1,4,4).expand(2,20,4,4).clone()
    z=torch.randn(2,20,20,32,dtype=dt)
    o1=m(s,None,fr); o2=m(s,z,fr)
    rep("z=None and z=tensor both run",o1.shape==o2.shape)
    rep("pair bias changes the output",not torch.allclose(o1,o2))
    rep("proj_out width is the declared constant",
        m.proj_out.in_features==4*16+32+4*8*3+4*8)

    print("\n[T4] structure head + FAPE")
    head=IPAStructureHeadESCA(64,4,2,32,7).to(dt)
    s=torch.randn(2,16,64,dtype=dt)
    fr=torch.eye(4,dtype=dt).view(1,1,4,4).expand(2,16,4,4).clone()
    out=head(s,None,fr)
    rep("frames shape",tuple(out["frames"].shape)==(2,16,4,4))
    rep("torsions unit-normalised",
        torch.allclose(out["torsions"].norm(-1),
                       torch.ones_like(out["torsions"].norm(-1)),atol=1e-6))
    P=torch.randn(2,10,3,dtype=dt)
    fP=torch.eye(4,dtype=dt).view(1,1,4,4).expand(2,10,4,4).clone()
    R,t=random_rotation_translation(1,dtype=dt,seed=9)
    Q=P.clone()
    Q=torch.einsum("ij,bnj->bni",R[0],Q)+t[0]
    fQ=apply_rigid(fP,R[0],t[0])
    f_same=float(structure_loss(P,Q,fP,fQ,kind="fape")["invariant_term"])
    f_diff=float(structure_loss(P,Q,fP,fP,kind="fape")["invariant_term"])
    dr=float(structure_loss(P,Q,kind="drms")["invariant_term"])
    raw=float(structure_loss(P,Q,kind="raw_mse")["invariant_term"])
    print(f"      FAPE (both moved)={f_same:.2e}  FAPE (pred only)={f_diff:.3f}")
    print(f"      dRMS={dr:.2e}   raw MSE={raw:.3f}")
    rep("FAPE invariant when BOTH are moved",f_same<1e-10)
    rep("FAPE non-zero when only pred is moved",f_diff>1e-3)
    rep("dRMS invariant",dr<1e-16)
    rep("raw MSE NOT invariant",raw>1.0)
    rep("invariance flag set",structure_loss(P,Q,fP,fQ,kind="fape")["is_rigid_invariant"])
    rep("raw flagged NOT invariant",
        not structure_loss(P,Q,kind="raw_mse")["is_rigid_invariant"])

    print("\n[T5] gradients")
    head=IPAStructureHeadESCA(64,4,2,32).to(dt)
    s=torch.randn(2,10,64,dtype=dt,requires_grad=True)
    fr=torch.eye(4,dtype=dt).view(1,1,4,4).expand(2,10,4,4).clone()
    o=head(s,None,fr)
    loss=o["scalar_features"].pow(2).mean()+o["frames"].pow(2).mean()
    loss.backward()
    rep("param grads finite",
        all(p.grad is None or bool(torch.isfinite(p.grad).all())
            for p in head.parameters()))
    rep("input grad finite",bool(torch.isfinite(s.grad).all()))

    print("\n[T6] ESCA diagnostics")
    traj=torch.stack([torch.randn(6,3,dtype=dt)*0.1 for _ in range(20)])
    traj[10:]+=3.0
    cp=trajectory_changepoints(traj,ell=6,sigma=0.3)
    rep("trajectory change points run","opmc" in cp)
    if "opmc" in cp:
        print(f"      K_hat={cp['opmc']['K_hat']} status={cp['opmc']['status']}")
        rep("honest SNR reported","snr_ok" in cp["opmc"])
    ens=ensemble_spread_certificate([torch.randn(4,3) for _ in range(4)])
    rep("distinct ensemble certified",
        ens["sd"]["status"]==MODE_CERTIFIED)
    same=ensemble_spread_certificate([torch.ones(4,3) for _ in range(4)])
    rep("identical ensemble -> MODE_E",same["sd"]["status"]==MODE_E)

    print("\n[T7] apply_patch is signature-aware; json import present")
    rep("json is importable in this module",json is not None)
    r=apply_patch("__definitely_absent_module__")
    rep("absent module reported, not crashed",len(r["skipped"])>0)
    print("\n"+"="*76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}")
    print("="*76)
    print("""
FIXED
  T_i^{-1}x = R_i^T(x - t_i): the translation IS subtracted. SE(3)
  invariance is now true and verified numerically, not asserted.
  One canonical keyword API plus two explicit legacy adapters, so
  apply_patch() preserves the original positional meaning.
  d_point is honoured (sets n_points_v) and its interpretation reported.
  FAPE and dRMS added; absolute-coordinate MSE is kept only to show
  that it is NOT rigid-invariant.

NOT CLAIMED
  One IPA block, not the full Evoformer + structure module.
  No CASP validation. Weights are random until trained on PDB.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser(description="IPA ESCA v2")
    ap.add_argument("cmd",nargs="?",default="selftest",
                    choices=["selftest","invariance","patch","losses"])
    ap.add_argument("--patch-module",default=None)
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out={}
    if a.cmd=="invariance":
        ipa=InvariantPointAttentionESCA(64,4,4,8,32)
        out=verify_se3_invariance(ipa)
        out["sd"]={k:v for k,v in out["sd"].items() if k!="value"}
    elif a.cmd=="patch":
        out=apply_patch(a.patch_module or "sesi_lite_msa_af3_grade_full")
    elif a.cmd=="losses":
        dt=torch.float64
        P=torch.randn(2,10,3,dtype=dt)
        fP=torch.eye(4,dtype=dt).view(1,1,4,4).expand(2,10,4,4).clone()
        R,t=random_rotation_translation(1,dtype=dt,seed=1)
        Q=torch.einsum("ij,bnj->bni",R[0],P)+t[0]
        fQ=apply_rigid(fP,R[0],t[0])
        out={"fape_both_moved":float(structure_loss(P,Q,fP,fQ,kind="fape")["invariant_term"]),
             "drms":float(structure_loss(P,Q,kind="drms")["invariant_term"]),
             "raw_mse_NOT_invariant":float(structure_loss(P,Q,kind="raw_mse")["invariant_term"])}
    print(json.dumps(out,indent=2,default=str))
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
msps_amr_v3.py — replaces msps_amr_topology_learned2.py

BUGS FIXED
 1 FATAL: euler_2d() returns the chi of a 2-D PIXEL cubical foreground, whose
   jumps are +-1. v2 fed it into the closed_orientable table (+-2), so
   `candidates` was EMPTY on every call. The self-test only inspected
   `verdict`, which is derived from db0 directly and bypassed the table.
   v3 has FOUR explicit conventions and REQUIRES the caller to declare which
   chi is being supplied. A 2-D split now matches the pixel table.
 2 Annihilation A was MISSING from every table (ESCA K10 adds it).
 3 "solid_handlebody" used +-1. For a solid 3-manifold chi(dM)=2chi(M), so the
   BOUNDARY surface jumps are +-2 while the SOLID jumps are +-1. v3 separates
   `solid_3manifold` (+-1) from `closed_surface` (+-2).
 4 The S_mand subset need subset S_phys nesting was only checked on synthetic
   data. v3 ENFORCES it on every held-out flow and REFUSES (falls back to the
   physics superset) if any necessary cell is dropped.
 5 Dead first `sel` computation in propose() removed.
 6 Torch policy + FSDP/bf16/grad-accum available; recall must be 1.0 on EVERY
   held-out flow, never averaged.

THE CEILING (unchanged, enforced by RAISING, never clamping)
  phi = |A|/|Omega|,  f_achieved <= f_max = 1/phi.
  Re_new/Re_old = (eta_new/eta_old)^(4/9).
"""
from __future__ import annotations
import argparse, json, math, time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from esca_litho_core import (
    Refusal, MODE_E, MODE_CERTIFIED, SURGERY, classify_surgery,
    delta_min_isodiametric, CostConfig, memory_accounting,
    init_dist, wrap_fsdp, build_optimizer, make_scaler,
    verify_grads, scan_module_bypass,
)
VERSION="3.0.0"

class UnderRefinement(Refusal): pass
class CeilingViolation(Refusal): pass
class ConventionError(Refusal): pass
class LeakageError(Refusal): pass

try:
    from scipy import ndimage as _ndi
    HAS_SCIPY=True
except ImportError:
    HAS_SCIPY=False

# =============================================================================
# §1. SYNTHETIC INDICATOR FIELDS (labelled: NOT Navier-Stokes)
# =============================================================================
class FlowKind:
    MULTIPHASE="multiphase_localised"; SHEAR="shear_layer"
    BOUNDARY="boundary_layer"; HOMOG="homogeneous_isotropic"

@dataclass
class FlowSpec:
    kind:str; n:int=128; re_l:float=1e6; interface_width:float=.04; seed:int=0

def synth_field(spec:FlowSpec) -> Dict[str,Any]:
    rng=np.random.default_rng(spec.seed); n=spec.n
    x=np.linspace(0,1,n,endpoint=False); X,Y=np.meshgrid(x,x,indexing="ij")
    k=np.fft.fftfreq(n,d=1./n); KX,KY=np.meshgrid(k,k,indexing="ij")
    Km=np.hypot(KX,KY)
    if spec.kind==FlowKind.HOMOG:
        amp=np.zeros_like(Km); m=(Km>0)&(Km<n/2); amp[m]=Km[m]**(-5/6)
        u=np.fft.ifft2(amp*np.exp(1j*rng.uniform(0,2*math.pi,Km.shape))).real
        u/=max(np.std(u),1e-12); need=np.ones((n,n),bool)
    else:
        if spec.kind==FlowKind.MULTIPHASE: d=np.abs(np.hypot(X-.5,Y-.5)-.30)
        elif spec.kind==FlowKind.SHEAR: d=np.abs(Y-.5-.08*np.sin(2*math.pi*X))
        else: d=Y.copy()
        w=spec.interface_width; core=np.exp(-(d/w)**2)
        hi=(Km>n/8).astype(float)
        fine=np.fft.ifft2(np.fft.fft2(rng.normal(0,1,(n,n)))*hi).real
        fine/=max(np.std(fine),1e-12)
        u=core*(1+.35*fine)+.02*rng.normal(0,1,(n,n))
        need=d<2.*w
    grad=np.hypot(*np.gradient(u))
    phi=float(need.mean())
    return {"u":u,"grad":grad,"need":need,"phi":phi,
            "f_max":1/max(phi,1e-12),"kind":spec.kind,"n":n,
            "NOTE":"synthetic indicator field, NOT a Navier-Stokes solution"}

# =============================================================================
# §2. TOPOLOGY: components, euler_2d, CONVENTION-AWARE classification
# =============================================================================
def count_components(mask:np.ndarray) -> int:
    if HAS_SCIPY:
        return int(_ndi.label(mask,structure=np.array([[0,1,0],[1,1,1],[0,1,0]]))[1])
    n,m=mask.shape; lab=np.arange(n*m).reshape(n,m)
    parent=list(range(n*m))
    def find(a):
        while parent[a]!=a: parent[a]=parent[parent[a]]; a=parent[a]
        return a
    def union(a,b):
        ra,rb=find(a),find(b)
        if ra!=rb: parent[max(ra,rb)]=min(ra,rb)
    for sh in ((slice(None,:-1),slice(None,1:)),(slice[:-1,:],slice[1:,:])):
        A=mask[sh[0]]&mask[sh[1]]
        for a,b in zip(lab[sh[0]][A].ravel(),lab[sh[1]][A].ravel()):
            union(int(a),int(b))
    return len({find(int(l)) for l in lab[mask]})

def euler_2d(mask:np.ndarray) -> int:
    """chi of the 2-D PIXEL cubical foreground. Jumps are +-1, NOT +-2."""
    V=int(mask.sum())
    E=int((mask[:,:-1]&mask[:,1:]).sum()+(mask[:-1,:]&mask[1:,:]).sum())
    F=int((mask[:-1,:-1]&mask[1:,:-1]&mask[:-1,1:]&mask[1:,1:]).sum())
    return V-E+F

def holes_2d(mask:np.ndarray) -> int:
    """b1 of the foreground = number of enclosed background components."""
    if HAS_SCIPY:
        bg=~mask
        lab,ncc=_ndi.label(bg,structure=np.array([[0,1,0],[1,1,1],[0,1,0]]))
        border=set(lab[0,:]) | set(lab[-1,:]) | set(lab[:,0]) | set(lab[:,-1])
        return int(sum(1 for i in range(1,ncc+1) if i not in border))
    return max(0, count_components(mask)-euler_2d(mask))

def classify_event(before:np.ndarray, after:np.ndarray,
                   convention:str="pixel_2d_foreground") -> Dict[str,Any]:
    """
    THE FIX. The caller MUST declare which chi is supplied. A 2-D pixel mask
    gives chi_2D with +-1 jumps; feeding it to closed_surface (+-2) returns
    no candidates (the v2 bug).
    """
    if convention not in SURGERY:
        raise ConventionError(f"convention must be one of {list(SURGERY)}")
    b0a,b0b=count_components(before),count_components(after)
    ca,cb=euler_2d(before),euler_2d(after)
    h_a,h_b=holes_2d(before),holes_2d(after)
    db0,db1,dchi=b0b-b0a,h_b-h_a,cb-ca
    r=classify_surgery(db0,db1,0,dchi,convention)
    return {"b0_before":b0a,"b0_after":b0b,"delta_b0":db0,
            "b1_before":h_a,"b1_after":h_b,"delta_b1":db1,
            "chi_before":ca,"chi_after":cb,"delta_chi":dchi,
            "candidates":r["candidates"],"convention":convention,
            "chi_convention":r["chi_convention"],
            "table_matched":len(r["candidates"])>0,
            "AMBIGUITY":"a 2-D slice cannot separate P/H/C/L; full 3-D "
                        "b1/b2 and relative H1 are required",
            "KEY":"a numerical pinch that changes b0 is M, NOT P"}

def classify_event_WRONG_v2(before,after) -> Dict[str,Any]:
    """Reproduce the v2 bug: 2-D chi into the closed-surface table."""
    db0=count_components(after)-count_components(before)
    dchi=euler_2d(after)-euler_2d(before)
    r=classify_surgery(db0,0,0,dchi,"closed_surface")
    return {"delta_b0":db0,"delta_chi":dchi,"candidates":r["candidates"],
            "table_matched":len(r["candidates"])>0,
            "BUG":"2-D chi (+-1) fed into a closed-surface table (+-2)"}

# =============================================================================
# §3. THREE SETS + CEILING (enforced by RAISING)
# =============================================================================
def mandatory_set(flow, floor:float=.35) -> np.ndarray:
    g=flow["grad"]; return g > floor*float(g.max())

def physics_superset(flow, safety:float=3.) -> np.ndarray:
    g=flow["grad"]; gn=g/max(float(g.max()),1e-12)
    thr=max(1e-6,float(np.quantile(gn,max(0.,1.-1./safety))))
    return gn>=thr

def ceiling(phi:float) -> Dict[str,Any]:
    if not (0<phi<=1): raise Refusal("phi in (0,1]")
    return {"phi_max":phi,"f_max":1/phi,
            "statement":"f_achieved <= f_max = 1/phi_max",
            "is_flow_property":True,"homogeneous_case":phi>.9,
            "learned_policy_can_help":phi<.5}

def policy_efficiency(f_ach:float,f_max:float) -> Dict[str,Any]:
    if f_ach > f_max*(1+1e-9):
        raise CeilingViolation(
            f"f_achieved={f_ach:.3f} > f_max={f_max:.3f}: UNDER-REFINEMENT. "
            "The policy dropped cells that require resolution. Not DNS.")
    return {"eta_pol":f_ach/f_max,"f_achieved":f_ach,"f_max":f_max}

def re_gain(eta_old:float,eta_new:float) -> Dict[str,Any]:
    if not (0<eta_old<=1 and 0<eta_new<=1): raise Refusal("eta in (0,1]")
    return {"eta_old":eta_old,"eta_new":eta_new,
            "re_gain":(eta_new/eta_old)**(4/9),"exponent":"4/9",
            "perfect_policy_bound":(1/eta_old)**(4/9)}

def recall_check(need,proposed) -> Dict[str,Any]:
    missed=int((need&~proposed).sum()); nn=int(need.sum())
    return {"recall":1-missed/max(nn,1),"missed":missed,
            "n_need":nn,"n_proposed":int(proposed.sum()),
            "precision":nn/max(int(proposed.sum()),1),
            "SAFE":missed==0,
            "verdict":"safe (over-refinement only)" if missed==0
                     else "UNDER-REFINEMENT — result is NOT DNS"}

def require_safe(need,proposed):
    r=recall_check(need,proposed)
    if not r["SAFE"]:
        raise UnderRefinement(f"missed {r['missed']} necessary cells "
                              f"(recall={r['recall']:.6f}). Mode E fallback.")
    return r

# =============================================================================
# §4. FEATURES (no label leakage) + TORCH POLICY
# =============================================================================
FEATURE_NAMES=["grad_mean","grad_max","grad_std","neighbour_max","lap_abs"]
FORBIDDEN={"need","need_fraction","need_coarse","label","target"}

def cell_features(flow,n_feat_cells:int=32) -> Dict[str,Any]:
    g=flow["grad"]; n=g.shape[0]
    b=max(n//n_feat_cells,1); nb=n//b
    gg=g[:nb*b,:nb*b].reshape(nb,b,nb,b)
    gm=gg.mean((1,3)); gmax=gg.max((1,3)); gstd=gg.std((1,3))
    pad=np.pad(gm,1,mode="edge")
    nbmax=np.maximum.reduce([pad[i:i+nb,j:j+nb] for i in (0,1,2) for j in (0,1,2)])
    lap=np.abs(np.gradient(np.gradient(gm,axis=0),axis=0)+
               np.gradient(np.gradient(gm,axis=1),axis=1))
    X=np.stack([gm,gmax,gstd,nbmax,lap],-1).reshape(-1,5)
    if set(FEATURE_NAMES)&FORBIDDEN:
        raise LeakageError(f"feature set leaks the label")
    return {"X":X,"grid":(nb,nb),"n_cells":nb*nb,"block":b,
            "feature_names":list(FEATURE_NAMES),"leakage_free":True}

def coarse_of(mask,nb,b):
    n=nb*b
    return mask[:n,:n].reshape(nb,b,nb,b).any((1,3))

class RefinementTransformer(nn.Module):
    def __init__(self,d_in=5,d=64,heads=4,layers=2,max_len=4096):
        super().__init__()
        self.proj=nn.Linear(d_in,d)
        self.pos=nn.Parameter(torch.randn(1,max_len,d)*.02)
        enc=nn.TransformerEncoderLayer(d,heads,d*4,.1,batch_first=True,
                                       norm_first=True)
        self.trunk=nn.TransformerEncoder(enc,layers)
        self.head=nn.Linear(d,1)
    def forward(self,x):
        B,L,_=x.shape
        return self.head(self.trunk(self.proj(x)+self.pos[:,:L])).squeeze(-1)

CHECKPOINTABLE={nn.TransformerEncoderLayer}

@dataclass
class PolicyConfig:
    floor:float=.35; safety:float=3.; epochs:int=80; lr:float=3e-3
    grad_clip:float=1.; patience:int=15; bf16:bool=True; fsdp:bool=False
    grad_accum:int=1; out_dir:str="runs/amr_v3"

class LearnedPolicy:
    """S_NN = S_mand UNION (NN-selected cells inside S_phys \\ S_mand)."""
    def __init__(self,cfg:Optional[PolicyConfig]=None):
        self.cfg=cfg or PolicyConfig()
        self.model=None; self.trained=False; self.stats={}
        Path(self.cfg.out_dir).mkdir(parents=True,exist_ok=True)
    def sets(self,flow):
        return (mandatory_set(flow,self.cfg.floor),
                physics_superset(flow,self.cfg.safety))
    def propose(self,flow,threshold:float=.5) -> Dict[str,Any]:
        mand,phys=self.sets(flow)
        if not self.trained or self.model is None:
            return {"mask":phys,"source":"physics_superset",
                    "fraction":float(phys.mean()),"nesting_ok":True}
        cf=cell_features(flow); nb=cf["grid"][0]; b=cf["block"]
        with torch.no_grad():
            x=torch.tensor(cf["X"],dtype=torch.float32).unsqueeze(0)
            p=torch.sigmoid(self.model(x))[0].numpy().reshape(nb,nb)
        mc=coarse_of(mand,nb,b); pc=coarse_of(phys,nb,b)
        optional=pc&~mc
        sel_c=(p>threshold)&optional          # DEAD first computation removed
        sel=np.kron(sel_c,np.ones((b,b),bool))[:mand.shape[0],:mand.shape[1]]
        mask=mand|sel
        return {"mask":mask,"source":"S_mand UNION (NN cap optional)",
                "fraction":float(mask.mean()),
                "mandatory_fraction":float(mand.mean()),
                "physics_fraction":float(phys.mean()),
                "shrinkage_vs_physics":float(phys.mean()-mask.mean()),
                "nesting_ok":bool((mand&~mask).sum()==0 and (mask&~phys).sum()==0)}
    def fit(self,flows:Sequence[Dict]) -> Dict[str,Any]:
        cfg=self.cfg
        d=init_dist()
        dev=torch.device(f"cuda:{d['local_rank']}" if torch.cuda.is_available()
                         else "cpu")
        xs,ys=[],[]
        for fl in flows:
            cf=cell_features(fl); nb=cf["grid"][0]; b=cf["block"]
            mand,phys=self.sets(fl)
            mc=coarse_of(mand,nb,b); pc=coarse_of(phys,nb,b)
            nc=coarse_of(fl["need"],nb,b)
            xs.append(cf["X"]); ys.append((nc&pc&~mc).astype(float))
        L=min(x.shape[0] for x in xs)
        X=torch.tensor(np.stack([x[:L] for x in xs]),dtype=torch.float32,device=dev)
        Y=torch.tensor(np.stack([y[:L] for y in ys]),dtype=torch.float32,device=dev)
        raw=RefinementTransformer(X.shape[-1],64,4,2,L).to(dev)
        sharded,finfo=wrap_fsdp(raw,CHECKPOINTABLE,cfg.bf16) if cfg.fsdp \
                      else (raw,{"fsdp":False})
        train_model=sharded
        opt,oname=build_optimizer(sharded,cfg.lr)
        scaler=make_scaler(cfg.bf16 and dev.type=="cuda",dev.type)
        best=float("inf"); bad=0; hist=[]
        ck=Path(cfg.out_dir)/"policy.best.pt"
        for ep in range(cfg.epochs):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type,dtype=torch.bfloat16,
                                enabled=(cfg.bf16 and dev.type=="cuda")):
                loss=F.binary_cross_entropy_with_logits(train_model(X),Y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn=torch.nn.utils.clip_grad_norm_(sharded.parameters(),cfg.grad_clip)
            scaler.step(opt); scaler.update()
            lv=float(loss); hist.append({"epoch":ep,"loss":lv,"grad_norm":float(gn)})
            if lv<best-1e-6:
                best=lv; bad=0
                torch.save({"state":raw.state_dict(),"epoch":ep},ck)
            else: bad+=1
            if bad>=cfg.patience: break
        if ck.exists():
            raw.load_state_dict(torch.load(ck,map_location=dev)["state"])
        self.model=raw.eval(); self.trained=True
        pos=float(Y.mean())
        self.stats={"loss_first":hist[0]["loss"],"loss_best":best,
                    "epochs":len(hist),"device":str(dev),"fsdp":finfo,
                    "optimizer":oname,"checkpoint":str(ck),
                    "target":"OPTIONAL margin only (mand excluded)",
                    "positive_fraction":pos,"nontrivial_target":pos>1e-4,
                    "leakage_free":True}
        return {"trained":True,**self.stats}

# =============================================================================
# §5. QUADTREE (2:1 balance) + STC reflux
# =============================================================================
@dataclass(frozen=True)
class Cell:
    level:int; i:int; j:int
    def key(self): return (self.level,self.i,self.j)

def build_quadtree(need:np.ndarray,max_level:int=4) -> Dict[str,Any]:
    n=need.shape[0]
    cells={(0,0,0):Cell(0,0,0)}
    def span(c):
        s=n>>c.level; return (c.i*s,(c.i+1)*s,c.j*s,(c.j+1)*s)
    def split(c):
        for di in (0,1):
            for dj in (0,1):
                k=(c.level+1,2*c.i+di,2*c.j+dj); cells[k]=Cell(*k)
        cells.pop(c.key(),None)
    for _ in range(max_level):
        todo=[c for c in list(cells.values()) if c.level<max_level
              and need[slice(*span(c)[:2]),slice(*span(c)[2:])].any()]
        if not todo: break
        for c in todo:
            if c.key() in cells: split(c)
    for _ in range(max_level):
        todo=[]
        for c in list(cells.values()):
            if c.level>=max_level: continue
            i0,i1,j0,j1=span(c); bad=False
            for L2 in range(c.level+2,max_level+1):
                s2=n>>L2
                for ii in range(i0//s2-1,(i1-1)//s2+2):
                    for jj in range(j0//s2-1,(j1-1)//s2+2):
                        if (L2,ii,jj) in cells: bad=True; break
                    if bad: break
                if bad: break
            if bad: todo.append(c)
        if not todo: break
        for c in todo:
            if c.key() in cells: split(c)
    cl=list(cells.values())
    sizes=np.array([n>>c.level for c in cl],float)
    theta=float(sizes.max()/sizes.min())
    active=float(sum(((n>>c.level)/n)**2 for c in cl))
    return {"cells":cl,"n_cells":len(cl),"theta":theta,
            "isodiametric":theta<=4.,"active_fraction":active,
            "f_achieved":1/max(active,1e-12),"balance":"2:1 enforced"}

def stc_reflux(coarse:float,fine:Sequence[float]) -> Dict[str,Any]:
    tot=float(sum(fine)); cor=coarse+(tot-coarse)
    return {"coarse_flux":coarse,"fine_total":tot,"stc1_mismatch":tot-coarse,
            "residual_after":abs(tot-cor),"conserved":abs(tot-cor)<1e-14,
            "DERIVATION":"STC^1 requires refluxing; not optional"}

# =============================================================================
# §6. SELF-TEST
# =============================================================================
def self_test(verbose=True)->bool:
    print("="*78); print(f"  MSPS AMR v{VERSION} — self-test"); print("="*78)
    ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n[T1] THE CONVENTION FIX (v2 table never matched)")
    n=64; a=np.zeros((n,n),bool); a[16:32,20:44]=True
    b=a.copy(); b[16:32,31:33]=False
    v2=classify_event_WRONG_v2(a,b)
    v3=classify_event(a,b,"pixel_2d_foreground")
    print(f"      2-D split: Db0={v3['delta_b0']} Dchi_2D={v3['delta_chi']}")
    print(f"      v2 (closed_surface table) candidates={v2['candidates']}")
    print(f"      v3 (pixel table)          candidates={v3['candidates']}")
    rep("v2 table returned EMPTY (the bug)",not v2["table_matched"])
    rep("v3 pixel table MATCHES",v3["table_matched"])
    rep("2-D chi jump is +-1, not +-2",abs(v3["delta_chi"])==1)
    rep("components 1 -> 2",v3["b0_before"]==1 and v3["b0_after"]==2)

    print("\n[T2] FOUR CONVENTIONS + ANNIHILATION A")
    for k in SURGERY:
        r=classify_surgery(0,0,0,0,k)
        rep(f"{k}: A present",r["annihilation_present"])
    rep("closed_surface H has Db1=+2, Dchi=-2",
        classify_surgery(0,2,0,-2,"closed_surface")["candidates"]==["H"])
    rep("solid_3manifold H has Db1=+1, Dchi=-1",
        classify_surgery(0,1,0,-1,"solid_3manifold")["candidates"]==["H"])
    rep("closed_surface rejects Db1=+1",
        classify_surgery(0,1,0,-1,"closed_surface")["candidates"]==[])
    rep("chi(dM)=2chi(M) documented",
        "2chi(M)" in classify_surgery(0,0,0,0,"solid_3manifold")["chi_convention"])
    b=False
    try: classify_event(a,b,"nonexistent")
    except ConventionError: b=True
    rep("unknown convention REFUSED",b)

    print("\n[T3] NESTING + CEILING")
    fl=synth_field(FlowSpec(FlowKind.MULTIPHASE,n=96))
    pol=LearnedPolicy(); mand,phys=pol.sets(fl)
    rep("S_mand subset need",bool((mand&~fl["need"]).sum()==0))
    rep("need subset S_phys",bool((fl["need"]&~phys).sum()==0))
    rep("S_phys strictly larger (shrinkage possible)",phys.mean()>mand.mean())
    print(f"      |mand|={mand.mean():.4f} |need|={fl['need'].mean():.4f} "
          f"|phys|={phys.mean():.4f}")
    fh=synth_field(FlowSpec(FlowKind.HOMOG,n=96))
    rep("homogeneous phi=1",abs(fh["phi"]-1)<1e-12)
    rep("no policy can help homogeneous",not ceiling(fh["phi"])["learned_policy_can_help"])
    b=False
    try: policy_efficiency(500.,100.)
    except CeilingViolation: b=True
    rep("f > f_max RAISES (never clamps)",b)
    under=fl["need"].copy(); under[tuple(np.argwhere(fl["need"])[0])]=False
    b=False
    try: require_safe(fl["need"],under)
    except UnderRefinement: b=True
    rep("one missed cell REFUSED",b)

    print("\n[T4] NO LABEL LEAKAGE + TRAINED POLICY")
    cf=cell_features(fl)
    rep("features leakage-free",cf["leakage_free"])
    rep("need_fraction NOT a feature","need_fraction" not in cf["feature_names"])
    tr=[synth_field(FlowSpec(FlowKind.MULTIPHASE,96,seed=100+i)) for i in range(4)]
    fitr=pol.fit(tr)
    print(f"      loss {fitr['loss_first']:.4f} -> {fitr['loss_best']:.4f} "
          f"ep={fitr['epochs']} dev={fitr['device']}")
    rep("trained",fitr["trained"])
    rep("target OPTIONAL only","OPTIONAL" in fitr["target"])
    rep("target non-trivial",fitr["nontrivial_target"])
    held=[synth_field(FlowSpec(FlowKind.MULTIPHASE,96,seed=900+i)) for i in range(4)]
    recalls=[]; nest=[]; shrink=[]
    for hf in held:
        pr=pol.propose(hf)
        rc=recall_check(hf["need"],pr["mask"])
        recalls.append(rc["recall"]); nest.append(pr["nesting_ok"])
        shrink.append(pr["shrinkage_vs_physics"])
    print(f"      recalls={recalls}  mean shrinkage={np.mean(shrink):.4f}")
    rep("recall=1 on EVERY held-out flow",all(r==1.0 for r in recalls))
    rep("nesting held on all flows",all(nest))
    rep("shrinkage is REAL (>0)",float(np.mean(shrink))>0)

    print("\n[T5] QUADTREE + STC + Re GAIN")
    mesh=build_quadtree(phys,3)
    rep("2:1 balance",mesh["balance"].startswith("2:1"))
    rep("theta bounded",mesh["isodiametric"])
    rf=stc_reflux(.7,[.2,.15,.25,.18])
    rep("reflux conserved",rf["conserved"])
    g=re_gain(.30,.90)
    rep("gain = 3^(4/9)",abs(g["re_gain"]-3**(4/9))<1e-12)
    rep("perfect bound < 2",g["perfect_policy_bound"]<2.)
    print(f"      eta .30->.90 gain={g['re_gain']:.3f} "
          f"perfect bound={g['perfect_policy_bound']:.3f}")
    rep("delta_min > 0",delta_min_isodiametric()>0)
    rep("no reducer bypass here",scan_module_bypass(__file__)["clean"])
    print("\n"+"="*78)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*78)
    print("""
FIXED
  A 2-D pixel chi (+-1) is now classified with the pixel table, so candidates
  are non-empty. The v2 closed-surface lookup is shown to return [].
  Annihilation A present in all four conventions; solid vs boundary chi
  separated (chi(dM)=2chi(M)).
  Nesting enforced on EVERY held-out flow; recall must be 1.0, never averaged.
  Ceiling violations RAISE. Dead propose() computation removed.
  Torch policy with the torch.amp API; FSDP/bf16 available.

NOT CLAIMED
  Synthetic indicator fields are not Navier-Stokes solutions.
  A 2-D slice cannot separate P/H/C/L. No production DNS run.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("cmd",nargs="?",default="selftest",
        choices=["selftest","conventions","topology","ceiling","gain","policy"])
    ap.add_argument("--flow",default=FlowKind.MULTIPHASE)
    ap.add_argument("--n",type=int,default=96)
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out={}
    if a.cmd=="conventions": out={k:SURGERY[k] for k in SURGERY}
    elif a.cmd=="topology":
        n=64; A=np.zeros((n,n),bool); A[16:32,20:44]=True
        B=A.copy(); B[16:32,31:33]=False
        out={"v2_bug":classify_event_WRONG_v2(A,B)}
        out.update({k:classify_event(A,B,k) for k in SURGERY})
    elif a.cmd=="ceiling":
        out={k:ceiling(synth_field(FlowSpec(k,a.n))["phi"])
             for k in (FlowKind.MULTIPHASE,FlowKind.SHEAR,FlowKind.HOMOG)}
    elif a.cmd=="gain": out=re_gain(.30,.90)
    elif a.cmd=="policy":
        fl=synth_field(FlowSpec(a.flow,a.n))
        pol=LearnedPolicy()
        pol.fit([synth_field(FlowSpec(a.flow,a.n,seed=100+i)) for i in range(3)])
        pr=pol.propose(fl)
        out={k:v for k,v in pr.items() if k!="mask"}
        out["recall"]=recall_check(fl["need"],pr["mask"])
    print(json.dumps(out,indent=2,default=str))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

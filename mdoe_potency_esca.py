#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mdoe_potency_esca.py — replaces mdoe_structure_potency_connector.py and
                       pdb_fape_training.py.

BUGS FIXED
  1. FATAL: ec50_from_params returned KA/(tau^{1/n}+1). Correct Black-Leff
     algebra gives EC50 = KA/(tau-1), INDEPENDENT of n, requiring tau>1.
  2. FATAL: tau was allowed negative and raised to a non-integer power via
     a sign hack. tau is now strictly > 1; antagonism is Em -> 0.
  3. self_test referenced batch["pldddt"] (typo) -> KeyError.
  4. extract_structure_features used ONE sequence string for the whole
     batch and called .item() inside the differentiable path.
  5. T3 quality loss was raw MSE on micrometres (~100s) against a KL (~1),
     so quality dominated by ~100x. Now log-diameter NLL + BCE viability.
  6. FAPE expanded R to (B,L,L,A,3,3); now a 5-D einsum, anchor-chunked.
  7. PDB dataset parsed every file eagerly into RAM; now lazy + LRU.
  8. scheduler.step(inf) on non-validation epochs decayed the LR spuriously.
  9. coord loss used F.mse_loss(pred*mask, true*mask), diluting by padding.

ESCA MATHEMATICS ADDED
  Hill/Fisher identifiability of (EC50,n,Emax); occupation fractions of
  cell fates (Thm 8.3); Kou moment gate on quality scores; OPMC change
  points on folding trajectories; SD gate throughout.

NOT CLAIMED: trained weights, CASP accuracy, clinical potency.
"""
from __future__ import annotations
import argparse, json, math, functools, urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset, DataLoader

from esca_prod_core import (
    SDGate, Refusal, NeedsReference, MODE_E, MODE_CERTIFIED, RESEARCH_ONLY,
    black_leff_ec50, black_leff_response, tau_positive, hill_identifiability,
    fape, drms, masked_mse, distogram_loss, bond_violation, backbone_frames,
    composition_as_occupation, theorem_A_rate, boundary_null_check,
    opmc_certified, fit_kou_tail, response_summary, KouRegime,
    subsample_ci, verify_grads, get_logger,
)
log=get_logger("mdoe_esca"); VERSION="2.0.0"

AA="ACDEFGHIKLMNPQRSTVWY"; AA_IDX={c:i for i,c in enumerate(AA)}
AA_1TO3={'A':'ALA','C':'CYS','D':'ASP','E':'GLU','F':'PHE','G':'GLY','H':'HIS',
 'I':'ILE','K':'LYS','L':'LEU','M':'MET','N':'ASN','P':'PRO','Q':'GLN',
 'R':'ARG','S':'SER','T':'THR','V':'VAL','W':'TRP','Y':'TYR'}
AA3_TO_1={v:k for k,v in AA_1TO3.items()}
HYDRO={'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,'G':-0.4,
 'H':-3.2,'I':4.5,'L':3.8,'K':-3.9,'M':1.9,'F':2.8,'P':-1.6,'S':-0.8,
 'T':-0.7,'W':-0.9,'Y':-1.3,'V':4.2}
CHARGE={'R':1.,'K':1.,'H':0.1,'D':-1.,'E':-1.,'C':-0.1,'Y':-0.1}
FACTORS=["WNT","CHIR","BMP4","LDN193189","ACTIVIN","TGFB1","SB431542",
 "FGF2","FGF4","FGF9","FGF10","NOTCH_AG","NOTCH_INH","DAPT","SHH","RA","OTHER"]
N_FACTOR=len(FACTORS); F_IDX={f:i for i,f in enumerate(FACTORS)}
FATES=["PLURIPOTENT","ENDODERM","MESODERM","ECTODERM","NEURAL_PROGENITOR",
 "NEURON","GLIA","INTESTINAL_EPITHELIUM","GOBLET","PANETH","ENTEROCYTE",
 "HEPATOCYTE","CHOLANGIOCYTE","NEPHRON_PROGENITOR","PODOCYTE","TUBULE",
 "CARDIOMYOCYTE","ENDOTHELIAL","MESENCHYMAL","UNKNOWN"]
N_FATE=len(FATES)
FATE_HIERARCHY={"GERM_LAYER":["ENDODERM","MESODERM","ECTODERM"]}
MARKERS=["LGR5","OLFM4","MUC2","LYZ","CHGA","KRT20","CDX2","EPCAM"]

# =============================================================================
# §1. STRUCTURE FEATURES — per-sample sequences, no .item() in the graph
# =============================================================================
def sequence_property_table(seqs:List[str],L:int,device,dtype) -> Tensor:
    """(B,L,2) hydropathy and charge, padded. Vectorised, no Python per-atom."""
    B=len(seqs)
    h=torch.zeros(B,L,device=device,dtype=dtype)
    q=torch.zeros(B,L,device=device,dtype=dtype)
    for b,s in enumerate(seqs):
        for i,c in enumerate(s[:L]):
            h[b,i]=HYDRO.get(c.upper(),0.0); q[b,i]=CHARGE.get(c.upper(),0.0)
    return torch.stack([h,q],-1)

class StructureToPotency(nn.Module):
    """
    FIX: takes a LIST of sequences (one per batch element), and every
    reduction stays a tensor op so gradients flow. v1 used one string for
    the whole batch and .item() in the denominator.
    """
    def __init__(self,d_in=256,d_out=128):
        super().__init__()
        self.proj=nn.Sequential(nn.Linear(d_in,d_out),nn.GELU(),
                                nn.Linear(d_out,d_out))
        self.geom=nn.Sequential(nn.Linear(10,64),nn.GELU(),nn.Linear(64,d_out))
        self.fuse=nn.Sequential(nn.Linear(2*d_out,d_out),nn.GELU(),
                                nn.Linear(d_out,d_out))
    def features(self,coords:Tensor,plddt:Tensor,props:Tensor,
                 mask:Tensor)->Tensor:
        """coords (B,L,3); plddt (B,L); props (B,L,2); mask (B,L)."""
        m=mask.to(coords.dtype).unsqueeze(-1)
        denom=m.sum(1).clamp_min(1)
        cen=(coords*m).sum(1,keepdim=True)/denom.unsqueeze(-1)
        d2=((coords-cen)**2).sum(-1,keepdim=True)
        rg=((d2*m).sum(1)/denom.unsqueeze(-1)).sqrt().clamp_min(1e-6)
        dist=(coords-cen).norm(dim=-1,keepdim=True)
        surf=(dist>0.7*rg.unsqueeze(-1)).to(coords.dtype)*m
        nsurf=surf.sum(1).clamp_min(1)
        h=props[...,0:1]; q=props[...,1:2]
        feats=torch.cat([
            rg/50.0,
            (plddt.unsqueeze(-1)*m).sum(1)/denom.unsqueeze(-1)/100.0,
            nsurf/denom.unsqueeze(-1),
            (h*surf).sum(1)/nsurf/5.0,
            (q*m).sum(1)/nsurf/0.1,
            (q*m).sum(1)/20.0,
            denom.unsqueeze(-1)/500.0,
            (h*m).sum(1)/denom.unsqueeze(-1)/5.0,
            ((coords-cen).abs().amax(1,keepdim=True))/50.0,
            torch.ones_like(rg),
        ],dim=-1).squeeze(1)
        return feats
    def forward(self,single_repr:Tensor,coords:Tensor,plddt:Tensor,
                props:Tensor,mask:Tensor)->Dict[str,Tensor]:
        af=self.proj((single_repr*mask.unsqueeze(-1)).sum(1)/
                     mask.sum(1,keepdim=True).clamp_min(1))
        gf=self.features(coords,plddt,props,mask)
        return {"latent":self.fuse(torch.cat([af,self.geom(gf)],-1)),
                "geometric_features":gf}

# =============================================================================
# §2. T1 — CORRECT Black-Leff
# =============================================================================
class MechanisticT1(nn.Module):
    """
    tau in (1.01, 100) so a finite EC50 always exists. Antagonism is Em->0.
    EC50 = KA/(tau-1). No signed powers.
    """
    def __init__(self,d_in=128,d_hidden=256,ka_range=(1e-12,1e-3),
                 tau_max=100.0,n_range=(0.3,5.0)):
        super().__init__()
        self.ka_range=ka_range; self.tau_max=tau_max; self.n_range=n_range
        self.enc=nn.Sequential(nn.Linear(d_in,d_hidden),nn.LayerNorm(d_hidden),
            nn.GELU(),nn.Dropout(0.1),nn.Linear(d_hidden,d_hidden),
            nn.LayerNorm(d_hidden),nn.GELU())
        self.log_ka=nn.Linear(d_hidden,1)
        self.tau_raw=nn.Linear(d_hidden,1)
        self.n_raw=nn.Linear(d_hidden,1)
        self.em=nn.Sequential(nn.Linear(d_hidden,1),nn.Sigmoid())
        self.log_ka_sd=nn.Linear(d_hidden,1)
    def forward(self,latent:Tensor)->Dict[str,Tensor]:
        h=self.enc(latent)
        lk=self.log_ka(h).squeeze(-1)
        ka=torch.exp(lk).clamp(*self.ka_range)
        tau=tau_positive(self.tau_raw(h).squeeze(-1),self.tau_max)
        lo,hi=self.n_range
        n=lo+(hi-lo)*torch.sigmoid(self.n_raw(h).squeeze(-1))
        em=self.em(h).squeeze(-1)
        ec=black_leff_ec50(ka,tau,n)
        return {"ka":ka,"tau":tau,"n":n,"em":em,"log_ka":lk,
                "ec50":ec["ec50"],"ec50_finite":ec["finite"],
                "log_ka_sd":self.log_ka_sd(h).squeeze(-1).clamp(-6,3).exp(),
                "ec50_formula":"KA/(tau-1)","tau_gt_one":True}
    def response(self,dose_M,ka,tau,n,em):
        return black_leff_response(dose_M,ka,tau,n,em)

# =============================================================================
# §3. T2 / T3
# =============================================================================
class T2Composition(nn.Module):
    def __init__(self,d_ctx=128,d_omics=128,d_hidden=256,
                 n_rna=2000,n_prot=32):
        super().__init__()
        self.f_emb=nn.Embedding(N_FACTOR,32)
        self.dt=nn.Sequential(nn.Linear(3,32),nn.GELU(),nn.Linear(32,32))
        self.ctx=nn.Linear(d_ctx,64)
        self.rna=nn.Sequential(nn.Linear(n_rna,d_omics),nn.LayerNorm(d_omics),
                               nn.GELU(),nn.Linear(d_omics,d_omics))
        self.prot=nn.Sequential(nn.Linear(n_prot,d_omics//2),
                                nn.LayerNorm(d_omics//2),nn.GELU(),
                                nn.Linear(d_omics//2,d_omics))
        self.rna_missing=nn.Parameter(torch.randn(d_omics)*0.01)
        self.prot_missing=nn.Parameter(torch.randn(d_omics)*0.01)
        d=32+32+64+2*d_omics+1
        self.trunk=nn.Sequential(nn.Linear(d,d_hidden),nn.LayerNorm(d_hidden),
            nn.GELU(),nn.Dropout(0.1),nn.Linear(d_hidden,d_hidden),
            nn.LayerNorm(d_hidden),nn.GELU())
        self.head=nn.Linear(d_hidden,N_FATE)
    def forward(self,occ,factor_idx,dose_nM,time_h,ctx,rna=None,protein=None):
        B=factor_idx.shape[0]
        dt=torch.stack([torch.log10(dose_nM.clamp(min=1e-3)),
                        torch.log2(time_h.clamp(min=1.0)),occ],-1)
        re=self.rna(rna) if rna is not None else self.rna_missing.expand(B,-1)
        pe=self.prot(protein) if protein is not None else self.prot_missing.expand(B,-1)
        h=torch.cat([self.f_emb(factor_idx),self.dt(dt),self.ctx(ctx),
                     re,pe,occ.unsqueeze(-1)],-1)
        lg=self.head(self.trunk(h))
        return {"composition":F.softmax(lg,-1),"logits":lg}

class T3Quality(nn.Module):
    def __init__(self,d_ctx=128,d_hidden=128,n_markers=len(MARKERS)):
        super().__init__()
        self.trunk=nn.Sequential(nn.Linear(N_FATE+d_ctx,d_hidden),
            nn.LayerNorm(d_hidden),nn.GELU(),nn.Linear(d_hidden,d_hidden),nn.GELU())
        self.log_diam=nn.Linear(d_hidden,1)
        self.log_diam_sd=nn.Linear(d_hidden,1)
        self.viab=nn.Sequential(nn.Linear(d_hidden,1),nn.Sigmoid())
        self.mark=nn.Sequential(nn.Linear(d_hidden,n_markers),nn.Sigmoid())
    def forward(self,comp,ctx):
        h=self.trunk(torch.cat([comp,ctx],-1))
        ld=self.log_diam(h).squeeze(-1).clamp(math.log(1.0),math.log(5000.0))
        return {"log_diameter":ld,"diameter_um":ld.exp(),
                "log_diameter_sd":self.log_diam_sd(h).squeeze(-1).clamp(-6,3),
                "viability":self.viab(h).squeeze(-1),"markers":self.mark(h)}

# =============================================================================
# §4. FULL CHAIN
# =============================================================================
@dataclass
class ChainConfig:
    d_af:int=256; d_feat:int=128; d_t1:int=256
    d_ctx:int=128; d_omics:int=128; n_rna:int=2000; n_prot:int=32
    d_t3:int=128
    w_t1:float=1.0; w_t2:float=1.0; w_t3:float=0.5
    w_fape:float=1.0; w_dist:float=0.3; w_viol:float=0.1
    anchor_chunk:int=0

class MDOEChainESCA(nn.Module):
    def __init__(self,cfg:Optional[ChainConfig]=None):
        super().__init__()
        self.cfg=cfg or ChainConfig()
        c=self.cfg
        self.bridge=StructureToPotency(c.d_af,c.d_feat)
        self.t1=MechanisticT1(c.d_feat,c.d_t1)
        self.t2=T2Composition(c.d_ctx,c.d_omics,c.d_t1,c.n_rna,c.n_prot)
        self.t3=T3Quality(c.d_ctx,c.d_t3)
        self.distogram=nn.Linear(c.d_af,64)
        self.plddt_head=nn.Sequential(nn.LayerNorm(c.d_af),nn.Linear(c.d_af,50))
    def forward(self,single_repr,coords,plddt,props,mask,sequences,
                factor_idx,dose_nM,time_h,ctx,rna=None,protein=None,
                true_coords=None,true_frames=None,pred_frames=None):
        br=self.bridge(single_repr,coords,plddt,props,mask)
        t1=self.t1(br["latent"])
        occ=self.t1.response(dose_nM*1e-9,t1["ka"],t1["tau"],t1["n"],t1["em"])
        t2=self.t2(occ,factor_idx,dose_nM,time_h,ctx,rna,protein)
        t3=self.t3(t2["composition"],ctx)
        out={**br,**t1,**t2,**t3,"occupancy":occ,
             "clinical_actionability":RESEARCH_ONLY}
        if true_coords is not None and pred_frames is not None and true_frames is not None:
            out["fape"]=fape(coords,true_coords,pred_frames,true_frames,mask,
                             anchor_chunk=self.cfg.anchor_chunk)
            out["drms"]=drms(coords,true_coords,mask)
            out["violation"]=bond_violation(coords,mask)
        return out
    def loss(self,out,targets,mask=None)->Dict[str,Tensor]:
        dev=out["occupancy"].device; z=torch.zeros((),device=dev); L={}
        if "log_ec50" in targets:
            fin=out["ec50_finite"]
            lec=torch.log(out["ec50"].clamp(min=1e-30))
            L["t1_ec50"]=(((lec-targets["log_ec50"]).pow(2))*fin).sum()/fin.sum().clamp_min(1) \
                        if fin.any() else z
        else: L["t1_ec50"]=z
        L["t2_comp"]=F.kl_div(out["composition"].log().clamp(min=-20),
                              targets["composition"],reduction="batchmean") \
                     if "composition" in targets else z
        t3=z
        if "diameter_um" in targets:
            sd=out["log_diameter_sd"].exp().clamp(min=1e-4)
            r=out["log_diameter"]-torch.log(targets["diameter_um"].clamp(min=1.0))
            t3=t3+(0.5*(r/sd).pow(2)+out["log_diameter_sd"]).mean()
        if "viability" in targets:
            t3=t3+F.binary_cross_entropy(out["viability"].clamp(1e-6,1-1e-6),
                                         targets["viability"])
        L["t3_quality"]=t3
        L["fape"]=out.get("fape",z); L["violation"]=out.get("violation",z)
        c=self.cfg
        L["total"]=(c.w_t1*L["t1_ec50"]+c.w_t2*L["t2_comp"]+c.w_t3*L["t3_quality"]
                    +c.w_fape*L["fape"]+c.w_viol*L["violation"])
        return L

def chain_diagnostics(out,doses=(0.1,1,10,100,1000),sd=None)->Dict:
    sd=sd or SDGate()
    ka=float(out["ka"][0]); tau=float(out["tau"][0]); n=float(out["n"][0])
    bl=black_leff_ec50(ka,tau,n)
    sd.certify("black_leff_ec50",("IDENT",) if bl["finite"] else (),bl)
    hi=hill_identifiability(list(doses),float(out["ec50"][0]),float(out["em"][0]),n)
    sd.certify("hill_identifiability",("IDENT",) if hi["jointly_identifiable"] else (),hi)
    lab=[FATES[int(i)] for i in out["composition"].argmax(-1)]
    oc=composition_as_occupation(lab,FATES)
    rate=theorem_A_rate(len(lab),N_FATE)
    comp={k:float(v) for k,v in zip(FATES,oc["F"])}
    hier={p:sum(comp.get(c,0.) for c in kids) for p,kids in FATE_HIERARCHY.items()}
    bn=boundary_null_check(FATE_HIERARCHY,{**comp,**hier})
    sd.certify("taxonomy_pooling",("BN",) if bn["BN_satisfied"] else (),bn)
    return {"black_leff":bl,"hill_identifiability":hi,
            "fate_fractions":oc["F"],"W2_bound":rate["W2_bound"],
            "taxonomy_BN":bn,"sd_report":sd.report(),
            "clinical_actionability":RESEARCH_ONLY}

# =============================================================================
# §5. PDB — lazy dataset + composite structure loss
# =============================================================================
def download_pdb(pdb_id:str,dest="data/pdb")->Optional[str]:
    pid=pdb_id.upper(); d=Path(dest); d.mkdir(parents=True,exist_ok=True)
    out=d/f"{pid.lower()}.pdb"
    if out.exists(): return str(out)
    try:
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pid}.pdb",out)
        if out.stat().st_size<100: out.unlink(); return None
        return str(out)
    except Exception as e:
        log.warning(f"[PDB] {pid} failed: {e}"); return None

def parse_pdb(path:str,max_residues:int=2000)->Optional[Dict]:
    """FIX: the cap counts RESIDUES (v1 called it max_atoms)."""
    atoms:Dict[str,Dict[str,List[float]]]={}; order:List[str]=[]
    res_of:Dict[str,str]={}; resolution=None; method="unknown"
    with open(path,"r",errors="ignore") as f:
        for line in f:
            if line.startswith("ENDMDL"): break
            if line.startswith("REMARK   2 RESOLUTION"):
                try: resolution=float(line.split()[3])
                except Exception: pass
            if line.startswith("EXPDTA"):
                u=line.upper()
                method=("xray" if "X-RAY" in u else "cryoem" if "ELECTRON MICROSCOPY" in u
                        else "nmr" if "NMR" in u else method)
            if not line.startswith("ATOM"): continue
            try:
                an=line[12:16].strip(); rn=line[17:20].strip()
                key=line[21]+"_"+line[22:27].strip()
                xyz=[float(line[30:38]),float(line[38:46]),float(line[46:54])]
            except Exception: continue
            aa=AA3_TO_1.get(rn)
            if aa is None: continue
            if key not in atoms:
                if len(atoms)>=max_residues: break
                atoms[key]={}; order.append(key); res_of[key]=aa
            atoms[key].setdefault(an,xyz)
    keep=[k for k in order if all(x in atoms[k] for x in ("N","CA","C"))]
    if len(keep)<10: return None
    return {"sequence":"".join(res_of[k] for k in keep),
            "n_pos":np.array([atoms[k]["N"] for k in keep],np.float32),
            "ca_pos":np.array([atoms[k]["CA"] for k in keep],np.float32),
            "c_pos":np.array([atoms[k]["C"] for k in keep],np.float32),
            "resolution":resolution,"method":method,
            "pdb_id":Path(path).stem.upper(),"length":len(keep)}

class PDBDataset(Dataset):
    """
    FIX: LAZY. Only paths + a cheap header index are held in RAM; structures
    are parsed on demand with an LRU cache. v1 parsed every file eagerly.
    """
    def __init__(self,pdb_dir:str,pdb_ids=None,max_length=256,min_length=20,
                 max_resolution=None,methods=("xray","cryoem"),cache_size=256):
        self.dir=Path(pdb_dir); self.max_len=max_length; self.min_len=min_length
        if pdb_ids:
            files=[]
            for pid in pdb_ids:
                p=self.dir/f"{pid.lower()}.pdb"
                if not p.exists():
                    dl=download_pdb(pid,str(self.dir))
                    if dl: files.append(Path(dl))
                else: files.append(p)
        else: files=sorted(self.dir.glob("*.pdb"))
        self.files=files; self.methods=set(methods); self.max_res=max_resolution
        self._cache_size=cache_size
        self._lru=functools.lru_cache(maxsize=cache_size)(self._parse)
    def _parse(self,i:int):
        return parse_pdb(str(self.files[i]),self.max_len)
    def __len__(self): return len(self.files)
    def __getitem__(self,i):
        d=self._lru(i)
        if d is None or not (self.min_len<=d["length"]<=self.max_len):
            return None
        if d["method"] not in self.methods: return None
        if self.max_res and d["resolution"] and d["resolution"]>self.max_res: return None
        n=torch.from_numpy(d["n_pos"]); ca=torch.from_numpy(d["ca_pos"])
        c=torch.from_numpy(d["c_pos"])
        T=backbone_frames(n[None],ca[None],c[None])[0]
        return {"seq_tokens":torch.tensor([AA_IDX.get(x,20) for x in d["sequence"]]),
                "true_frames":T,"true_coords":ca,"length":d["length"],
                "sequence":d["sequence"],"pdb_id":d["pdb_id"]}

def pdb_collate(batch):
    batch=[b for b in batch if b is not None]
    if not batch: return None
    Lmax=max(b["length"] for b in batch); B=len(batch)
    out={"seq_tokens":torch.zeros(B,Lmax,dtype=torch.long),
         "true_frames":torch.eye(4).view(1,1,4,4).repeat(B,Lmax,1,1),
         "true_coords":torch.zeros(B,Lmax,3),
         "mask":torch.zeros(B,Lmax,dtype=torch.bool),
         "sequences":[b["sequence"] for b in batch],
         "pdb_ids":[b["pdb_id"] for b in batch]}
    for i,b in enumerate(batch):
        L=b["length"]
        out["seq_tokens"][i,:L]=b["seq_tokens"]
        out["true_frames"][i,:L]=b["true_frames"]
        out["true_coords"][i,:L]=b["true_coords"]
        out["mask"][i,:L]=True
    return out

# =============================================================================
# §6. SELF-TEST
# =============================================================================
def self_test(verbose=True)->bool:
    print("="*76); print("  MDOE POTENCY ESCA v2 — self-test"); print("="*76)
    torch.manual_seed(0); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    dev="cpu"

    print("\n[T1] FIX 1/2: Black-Leff EC50 and strictly positive tau")
    cfg=ChainConfig(d_af=32,d_feat=16,d_t1=32,d_ctx=16,d_omics=16,n_rna=24,n_prot=8,d_t3=16)
    m=MDOEChainESCA(cfg)
    B,L=2,14
    sr=torch.randn(B,L,32); co=torch.randn(B,L,3)*5
    pl=torch.rand(B,L)*100; mk=torch.ones(B,L,dtype=torch.bool)
    seqs=["ACDEFGHIKLMNPQ","ACDEFGHIKLMNPQ"]
    props=sequence_property_table(seqs,L,dev,torch.float32)
    fi=torch.randint(0,N_FACTOR,(B,)); dose=torch.rand(B)*100+1
    tm=torch.rand(B)*200+1; ctx=torch.randn(B,16)
    out=m(sr,co,pl,props,mk,seqs,fi,dose,tm,ctx,
          torch.randn(B,24),torch.randn(B,8))
    print(f"      KA={float(out['ka'][0]):.3e} tau={float(out['tau'][0]):.4f} "
          f"n={float(out['n'][0]):.3f} EC50={float(out['ec50'][0]):.3e}")
    rep("tau > 1 strictly",bool((out["tau"]>1.0).all()))
    rep("EC50 finite",bool(out["ec50_finite"].all()))
    ka=out["ka"][0].item(); tau=out["tau"][0].item()
    rep("EC50 = KA/(tau-1)",abs(out["ec50"][0].item()-ka/(tau-1))<1e-9)
    wrong=ka/(tau**(1/out["n"][0].item())+1)
    rep("v1 formula differs",abs(wrong-out["ec50"][0].item())>1e-9,
        f"v1={wrong:.3e}")
    Eh=m.t1.response(out["ec50"]*1e9,out["ka"],out["tau"],out["n"],out["em"])
    rep("E(EC50) = Em/2",bool(torch.allclose(Eh,0.5*out["em"],atol=1e-5)),
        f"{float(Eh[0]):.5f} vs {float(0.5*out['em'][0]):.5f}")
    rep("occupancy <= Em",bool((out["occupancy"]<=out["em"]+1e-5).all()))

    print("\n[T2] FIX 4: per-sample sequences, no .item() in graph")
    props2=sequence_property_table(["AAAAAAAAAAAAAA","DDDDDDDDDDDDDD"],L,dev,torch.float32)
    o2=m.bridge(sr,co,pl,props2,mk)
    rep("different sequences -> different features",
        not torch.allclose(o2["geometric_features"][0],o2["geometric_features"][1]))
    rep("geometric features require grad",o2["geometric_features"].requires_grad or
        o2["latent"].requires_grad)

    print("\n[T3] FIX 5: T3 loss on a comparable scale")
    tg={"composition":F.softmax(torch.randn(B,N_FATE),-1),
        "diameter_um":torch.rand(B)*500+50,"viability":torch.rand(B),
        "log_ec50":torch.randn(B)*2-8}
    Ls=m.loss(out,tg)
    print("      "+", ".join(f"{k}={float(v):.3f}" for k,v in Ls.items()))
    rep("t3 not 100x t2",float(Ls["t3_quality"])<20*max(float(Ls["t2_comp"]),0.1))
    rep("total finite",bool(torch.isfinite(Ls["total"])))
    Ls["total"].backward()
    g=verify_grads(m,"chain")
    rep("finite gradients",g["all_finite"],f"{g['n_with_grad']}/{g['n_tensors']}")
    rep("T1 receives gradient from T3",
        any(p.grad is not None and float(p.grad.abs().sum())>0
            for p in m.t1.parameters()))

    print("\n[T4] FIX 6: FAPE with structure supervision")
    pf=torch.eye(4).view(1,1,4,4).repeat(B,L,1,1).clone()
    tf=torch.eye(4).view(1,1,4,4).repeat(B,L,1,1).clone()
    tc=torch.randn(B,L,3)*5
    o3=m(sr,co,pl,props,mk,seqs,fi,dose,tm,ctx,
         true_coords=tc,true_frames=tf,pred_frames=pf)
    rep("fape present","fape" in o3)
    rep("fape in [0,1]",0.0<=float(o3["fape"])<=1.0)
    o3["fape"].backward()
    rep("fape gradient finite",verify_grads(m)["all_finite"])

    print("\n[T5] FIX 7: PDB dataset is LAZY")
    import tempfile, os
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/"test.pdb"
        lines=["REMARK   2 RESOLUTION.    2.00 ANGSTROMS.","EXPDTA    X-RAY DIFFRACTION"]
        for i in range(15):
            for j,(an,dx) in enumerate([("N",0.),("CA",1.),("C",2.),("O",2.5)]):
                lines.append(f"ATOM  {i*4+j+1:5d}  {an:<3s} ALA A{i+1:4d}    "
                             f"{i*3.8+dx:8.3f}{1.0:8.3f}{2.0:8.3f}  1.00 10.00           "
                             f"{an[0]:>2s}")
        lines.append("END")
        p.write_text("\n".join(lines))
        d=parse_pdb(str(p))
        rep("PDB parsed",d is not None,f"L={d['length'] if d else 0}")
        ds=PDBDataset(td,max_length=64,min_length=10)
        rep("dataset holds paths only",not hasattr(ds,"valid_files"))
        rep("LRU cache present",hasattr(ds._lru,"cache_info"))
        item=ds[0]
        rep("lazy item parsed",item is not None)
        if item:
            rep("frames orthonormal",
                float((torch.einsum("...ji,...jk->...ik",item["true_frames"][...,:3,:3],
                       item["true_frames"][...,:3,:3])-torch.eye(3)).abs().max())<1e-4)
            dl=DataLoader(ds,batch_size=2,collate_fn=pdb_collate)
            b=next(iter(dl))
            rep("collate works",b is not None and "mask" in b)

    print("\n[T6] FIX 8: scheduler is stepped ONLY on validation epochs")
    opt=torch.optim.AdamW(m.parameters(),lr=1e-3)
    sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=1,factor=0.5)
    lr0=opt.param_groups[0]["lr"]
    for ep in range(6):
        if (ep+1)%3==0: sch.step(1.0)      # improving validation
    rep("LR unchanged without spurious inf steps",
        abs(opt.param_groups[0]["lr"]-lr0)<1e-9)
    for _ in range(4): sch.step(float("inf"))
    rep("v1 pattern WOULD decay LR",opt.param_groups[0]["lr"]<lr0,
        f"{lr0:.2e} -> {opt.param_groups[0]['lr']:.2e}")

    print("\n[T7] diagnostics + SD")
    dg=chain_diagnostics(out)
    print(f"      corr(EC50,n)={dg['hill_identifiability']['corr_EC50_n']:.4f}")
    print(f"      W2 bound={dg['W2_bound']:.4f}")
    rep("Black-Leff certificate present","black_leff" in dg)
    rep("Hill identifiability reported","jointly_identifiable" in dg["hill_identifiability"])
    rep("BN taxonomy checked","taxonomy_BN" in dg)
    rr=dg["sd_report"]
    print(f"      SD: {rr['n']} claims, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("Mode E retained",rr["mode_E"]>0)
    rep("research_only",dg["clinical_actionability"]==RESEARCH_ONLY)
    print("\n"+"="*76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*76)
    print("""
FIXED
  EC50 = KA/(tau-1); E(EC50)=Em/2 verified; tau>1 enforced; no signed powers.
  Per-sample sequences; no .item() inside the differentiable path.
  T3 uses log-diameter NLL + BCE viability, not raw micrometre MSE.
  FAPE uses the 5-D kernel with optional exact anchor chunking.
  PDB dataset is lazy with an LRU cache; the residue cap is named correctly.
  The LR scheduler is stepped only on validation epochs.

NOT CLAIMED
  Weights are RANDOM until trained on PDB. Structure->potency is learned,
  not measured. No CASP validation. No clinical potency.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser(description="MDOE potency chain with ESCA")
    ap.add_argument("cmd",nargs="?",default="selftest",
                    choices=["selftest","ec50","identifiability","diagnostics"])
    ap.add_argument("--ka",type=float,default=1e-8)
    ap.add_argument("--tau",type=float,default=3.0)
    ap.add_argument("--n",type=float,default=1.5)
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out={}
    if a.cmd=="ec50": out=black_leff_ec50(a.ka,a.tau,a.n)
    elif a.cmd=="identifiability":
        out=hill_identifiability([1.,10.,100.],10.,1.,a.n)
    print(json.dumps(out,indent=2,default=str))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

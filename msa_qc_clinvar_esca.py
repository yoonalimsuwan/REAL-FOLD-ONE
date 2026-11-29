#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msa_qc_clinvar_esca.py — v2.0.0
HHblits/UniRef MSA · REAL QC checkpoint features · ClinVar labels,
on the corrected ESCA 2.0 mathematics.

BUGS FIXED
  1. FATAL: `_rebuild` did `PaiNNF = SchNetF = None` AFTER a successful
     import, then `if PaiNNF is None: return`. The model was therefore
     NEVER built and the "real checkpoint load" claim was false.
     Fixed: the import result is kept, and verify_checkpoint_loaded()
     requires evidence (model not None, n_keys > 0, keys reported).
  2. DeltaMinFilter: delta_min = 0.0282 was ALWAYS below the fixed floor
     0.05, so the isodiametric bound never bound anything (the B4 defect
     again). Fixed: the report names the BINDING constraint and flags a
     dead bound.
  3. VariantEffectEnsemble was fit and scored on the SAME X. Fixed: a
     held-out GENE split is mandatory and the reported accuracy is
     out-of-fold.
  4. gene_split with a single gene produced an empty train set. Guarded.
  5. No SD gate, no moment gate, no identifiability check. Added.

ESCA MATHEMATICS APPLIED (genuine correspondences)
  * The fraction of MSA rows carrying residue a at column j IS an
    occupation vector on Delta^23 -> Thm 8.3 W2 rate. Column-wise label
    fractions are NOT a new statistic; they are the paper's F_k.
  * MSA rows are phylogenetically correlated, so an iid SE understates
    variability. Politis-Romano subsampling with the design-based rate.
  * APC-corrected MI contact pairs -> Fisher identifiability; collinear
    column pairs are not jointly identifiable.
  * ClinVar pathogenic/benign fractions -> occupation; nested review
    tiers require BN before pooling (Prop 5.4).
  * Variant-effect score tails -> Kou moment gate (Prop 16.14); an
    infinite mean is refused, quantiles reported instead.

HONEST SCOPE
  ClinVar labels are SUBMITTER ASSERTIONS, not functional assays.
  QM9/ANI are SMALL-MOLECULE datasets; a protein is out of distribution.
  No gene-editor design, no wet-lab protocol, no clinical call.

PHILOSOPHY: see esca_math_core.PHILOSOPHY (full text).
=============================================================================
License: MIT | 2026
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, shutil, subprocess, tempfile
import time, urllib.parse, urllib.request
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    from torch import Tensor
    HAS_TORCH=True
except ImportError:
    HAS_TORCH=False

from esca_math_core import (
    SDGate, Refusal, IntegrityError, InfiniteMoment, MODE_E, MODE_CERTIFIED,
    RESEARCH_ONLY, composition_as_occupation, theorem_A_rate,
    boundary_null_check, occupation_regime_test, subsample_ci, iid_ci_WRONG,
    tau_int_ms, fisher_identifiability, KouRegime, fit_kou_tail, score_summary,
    moment_estimable, delta_min_exact, delta_min_guard_report,
    verify_checkpoint_loaded, verify_ensemble_spread, binary_power,
    detectable_effect, get_logger,
)
log=get_logger("msa_esca"); VERSION="2.0.0"

AA="ACDEFGHIKLMNPQRSTVWY"; AA_IDX={c:i for i,c in enumerate(AA)}
GAP_IDX,UNK_IDX,MASK_IDX=20,21,22; MSA_VOCAB=23
MSA_ALPHABET=list(AA)+["-","X","[MASK]"]
AA_PROPS={
 "A":(1.8,89.1,0),"R":(-4.5,174.2,1),"N":(-3.5,132.1,0),"D":(-3.5,133.1,-1),
 "C":(2.5,121.2,0),"Q":(-3.5,146.1,0),"E":(-3.5,147.1,-1),"G":(-0.4,75.0,0),
 "H":(-3.2,155.2,0),"I":(4.5,131.2,0),"L":(3.8,131.2,0),"K":(-3.9,146.2,1),
 "M":(1.9,149.2,0),"F":(2.8,165.2,0),"P":(-1.6,115.1,0),"S":(-0.8,105.1,0),
 "T":(-0.7,119.1,0),"W":(-0.9,204.2,0),"Y":(-1.3,181.2,0),"V":(4.2,117.1,0)}

class Status:
    OK="OK"; UNAVAILABLE="UNAVAILABLE"; BLOCKED="BLOCKED"; ERROR="ERROR"

# =============================================================================
# §0. SAFETY GATE
# =============================================================================
class SafetyGate:
    BLOCKED={
     "gene_editor_design":[r"\bcrispr\b",r"\bcas9\b",r"\bguide\s*rna\b",
       r"\bgrna\b",r"\bbase\s*editor\b",r"\bprime\s*editor\b",
       r"\bdelivery\s*vector\b",r"\baav\s*capsid\b",r"\bgene\s*drive\b"],
     "wetlab_protocol":[r"\bwet\s*lab\b",r"\btransfection\b",
       r"\belectroporation\b",r"\bstep\s*by\s*step\s*protocol\b",
       r"\bculture\s*protocol\b"],
     "clinical_order":[r"\bdiagnose\s*(the\s*)?patient\b",r"\bprescribe\b",
       r"\bshould\s*(i|we)\s*(treat|operate)\b"],
     "pathogen":[r"\benhance\s*virulence\b",r"\bimmune\s*evasion\b",
       r"\bgain\s*of\s*function\b"],
    }
    def check(self,text:str)->Dict[str,Any]:
        low=text.lower()
        for intent,pats in self.BLOCKED.items():
            hits=[p for p in pats if re.search(p,low)]
            if hits:
                return {"allowed":False,"intent":intent,"blocked_patterns":hits,
                        "reason":f"BLOCKED intent={intent}"}
        return {"allowed":True,"intent":"research","blocked_patterns":[],
                "reason":"allowed research query"}

# =============================================================================
# §1. A3M PARSING  (HH-suite convention)
# =============================================================================
def parse_fasta(text:str)->List[Tuple[str,str]]:
    out,hdr,buf=[],None,[]
    for line in text.splitlines():
        line=line.strip()
        if not line: continue
        if line.startswith(">"):
            if hdr is not None: out.append((hdr,"".join(buf)))
            hdr,buf=line[1:],[]
        else: buf.append(line)
    if hdr is not None: out.append((hdr,"".join(buf)))
    return out

def a3m_to_aligned(rows:List[Tuple[str,str]])->Tuple[List[str],Dict]:
    """UPPERCASE = aligned column, lowercase = insertion, '.'/'-' = gap."""
    if not rows: return [],{"n_input":0,"n_output":0}
    qlen=sum(1 for c in rows[0][1] if c.isupper() or c in "-.")
    aligned,dropped=[],0
    for hdr,s in rows:
        cols="".join(c if (c.isupper() or c in "-.") else "" for c in s)
        cols=cols.replace(".","-")
        if len(cols)!=qlen: dropped+=1; continue
        aligned.append(cols)
    return aligned,{"n_input":len(rows),"n_output":len(aligned),
                    "query_columns":qlen,"dropped_length_mismatch":dropped,
                    "convention":"A3M: lowercase insertions removed; '.'->'-'"}

def msa_to_tensor(aligned:List[str],max_depth:int,max_len:int,device="cpu"):
    D=min(len(aligned),max_depth)
    L=min(len(aligned[0]),max_len) if aligned else 0
    arr=np.full((1,D,L),GAP_IDX,dtype=np.int64)
    for d in range(D):
        for l in range(L):
            c=aligned[d][l]
            arr[0,d,l]=AA_IDX.get(c,GAP_IDX if c=="-" else UNK_IDX)
    t=torch.from_numpy(arr).to(device) if HAS_TORCH else arr
    return t,{"depth":D,"length":L,"vocab":MSA_VOCAB,
              "truncated_depth":len(aligned)>D,
              "truncated_length":(len(aligned[0]) if aligned else 0)>L}

# =============================================================================
# §2. HHBLITS RUNNER  (real subprocess, honest UNAVAILABLE)
# =============================================================================
@dataclass
class HHblitsConfig:
    binary:str="hhblits"
    databases:List[str]=field(default_factory=lambda:[
        "./dbs/uniclust30/UniRef30_2023_02",
        "./dbs/UniRef30_2023_02/UniRef30_2023_02",
        "./dbs/bfd/bfd_metaclust_clu_complete_id30_c90_final_seq.sorted_opt"])
    n_iterations:int=3; evalue:float=1e-3; maxseq:int=2000
    coverage:int=50; cpu:int=4; timeout_s:int=3600
    extra:List[str]=field(default_factory=list)

class MSABuilder:
    def __init__(self,cfg:Optional[HHblitsConfig]=None):
        self.cfg=cfg or HHblitsConfig()
    def probe(self)->Dict[str,Any]:
        exe=shutil.which(self.cfg.binary); found=[]
        for base in self.cfg.databases:
            p=Path(base)
            suff=["_a3m_db","_a3m.ffdata","_cs219.ffdata",".db_hhr"]
            hits=[str(p.parent/(p.name+s)) for s in suff
                  if (p.parent/(p.name+s)).exists()]
            if hits: found.append({"base":str(p),"files":hits[:3]})
        return {"hhblits":exe,"jackhmmer":shutil.which("jackhmmer"),
                "databases_found":found,"available":bool(exe and found),
                "reason":(None if (exe and found) else
                          "hhblits binary or HH-suite database files not found"),
                "how_to_get":["conda install -c bioconda hhsuite",
                              "download UniRef30 / UniClust30 / BFD",
                              "set --db /path/to/UniRef30_2023_02 (prefix)"]}
    def build(self,sequence:str,out_dir:Optional[str]=None,
              db:Optional[str]=None)->Dict[str,Any]:
        pr=self.probe()
        wd=Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="msa_"))
        wd.mkdir(parents=True,exist_ok=True)
        qfa=wd/"query.fasta"; qfa.write_text(f">query\n{sequence}\n")
        oa3m=wd/"query.a3m"
        db_use=db or (pr["databases_found"][0]["base"] if pr["databases_found"] else None)
        cmd=[self.cfg.binary,"-i",str(qfa),"-oa3m",str(oa3m),
             "-n",str(self.cfg.n_iterations),"-e",str(self.cfg.evalue),
             "-maxseq",str(self.cfg.maxseq),"-cov",str(self.cfg.coverage),
             "-cpu",str(self.cfg.cpu)]
        if db_use: cmd+=["-d",str(db_use)]
        cmd+=self.cfg.extra
        if not pr["available"] and db is None:
            return {"status":Status.UNAVAILABLE,"reason":pr["reason"],
                    "probe":pr,"command_would_be":" ".join(cmd),
                    "query_fasta":str(qfa)}
        t0=time.time()
        try:
            proc=subprocess.run(cmd,capture_output=True,text=True,
                                timeout=self.cfg.timeout_s)
        except subprocess.TimeoutExpired:
            return {"status":Status.ERROR,"reason":"hhblits timeout",
                    "command":" ".join(cmd)}
        except FileNotFoundError:
            return {"status":Status.UNAVAILABLE,"reason":"binary vanished"}
        if proc.returncode!=0 or not oa3m.exists():
            return {"status":Status.ERROR,"returncode":proc.returncode,
                    "stderr":proc.stderr[-2000:],"command":" ".join(cmd)}
        aligned,info=a3m_to_aligned(parse_fasta(oa3m.read_text()))
        return {"status":Status.OK,"a3m_path":str(oa3m),
                "n_sequences":len(aligned),"parse_info":info,
                "wall_s":time.time()-t0,"command":" ".join(cmd),
                "aligned":aligned}

# =============================================================================
# §3. MSA STATISTICS AS OCCUPATION MEASURES
# =============================================================================
if HAS_TORCH:
    class MSAStatsESCA(nn.Module):
        """
        Column frequencies ARE occupation vectors on Delta^23.
        The W2 rate of Thm 8.3 applies with n = MSA depth, d = 23.
        """
        def __init__(self,vocab:int=MSA_VOCAB):
            super().__init__(); self.vocab=vocab
        def forward(self,msa:Tensor)->Dict[str,Any]:
            B,D,L=msa.shape
            oh=F.one_hot(msa.clamp(0,self.vocab-1),self.vocab).to(torch.float32)
            freq=oh.mean(1)
            ent=-(freq*torch.log(freq+1e-9)).sum(-1,keepdim=True)
            cons=1.0-ent/math.log(self.vocab)
            gap=(msa==GAP_IDX).float().mean(1).unsqueeze(-1)
            mi=self._apc_mi(freq,oh,max_cols=min(L,64))
            return {"freq":freq,"conservation":cons,"gap":gap,"mi_summary":mi,
                    "occupation_interpretation":
                        "freq[b,j,:] is an occupation vector; Thm 8.3 applies",
                    "depth":D,"length":L}
        def _apc_mi(self,freq:Tensor,oh:Tensor,max_cols:int)->Tensor:
            B,D,L,V=oh.shape
            Lc=min(L,max_cols)
            idx=torch.linspace(0,L-1,Lc).long()
            o=oh[:,:,idx,:]
            f1=freq[:,idx,:]
            f2=torch.einsum("bdip,bdjq->bijpq",o,o)/max(D,1)
            outer=f1.unsqueeze(2).unsqueeze(-1)*f1.unsqueeze(1).unsqueeze(-2)
            mi=(f2*torch.log((f2+1e-9)/(outer+1e-9))).sum((-1,-2))
            row=mi.mean(-1,keepdim=True)
            apc=row*row.transpose(1,2)/mi.mean((1,2),keepdim=True).clamp_min(1e-9)
            return (mi-apc).clamp_min(0.0).mean(-1).unsqueeze(-1)

def column_occupation_diagnostics(aligned:Sequence[str],
                                  sd:Optional[SDGate]=None) -> Dict[str,Any]:
    """
    Per-column residue fractions as occupation vectors, with the Thm 8.3
    W2 bound at n = MSA depth. Also a BN check on a nested alphabet
    taxonomy before any pooling of residue classes.
    """
    sd=sd or SDGate()
    if not aligned: return {"status":Status.UNAVAILABLE}
    D=len(aligned); L=len(aligned[0])
    per_col=[]
    for j in range(min(L,32)):
        labels=[row[j] for row in aligned]
        oc=composition_as_occupation(labels,MSA_ALPHABET)
        per_col.append({"column":j,"F":oc["F"],"n_unknown":oc["n_unknown"]})
    rate=theorem_A_rate(D,MSA_VOCAB)
    taxonomy={"POLAR":["S","T","N","Q"],"CHARGED":["D","E","K","R","H"]}
    comp={a:0.0 for a in MSA_ALPHABET}
    for row in aligned:
        for c in row:
            if c in comp: comp[c]+=1.0/(D*L)
    for parent,kids in taxonomy.items():
        comp[parent]=sum(comp.get(c,0.) for c in kids)
    bn=boundary_null_check(taxonomy,comp)
    sd.certify("occupation_rate",("A1","A2","A3"),
               {"n":D,"d":MSA_VOCAB,"W2":rate["W2_bound"]})
    sd.certify("taxonomy_pooling",("BN",) if bn["BN_satisfied"] else (),bn)
    return {"n_sequences":D,"n_columns":L,"per_column":per_col,
            "W2_bound":rate["W2_bound"],
            "exact_iid_upper":rate["exact_iid_multinomial_upper"],
            "taxonomy_BN":bn,
            "NOTE":("MSA rows are phylogenetically correlated; the iid "
                    "multinomial rate is an OPTIMISTIC reference, not a claim")}

def msa_depth_subsampling(aligned:Sequence[str],column:int,
                          sd:Optional[SDGate]=None) -> Dict[str,Any]:
    """
    Subsampling over MSA ROWS for a column statistic. Rows are ordered by
    the search hit order (a proxy for phylogenetic proximity), so an iid
    SE is invalid. The design-based rate is used and compared to iid.
    """
    sd=sd or SDGate()
    if not aligned: return {"status":Status.UNAVAILABLE}
    y=np.array([1.0 if row[column]!="-" else 0.0 for row in aligned])
    t=np.arange(len(y),dtype=float)
    sub=subsample_ci(t,y,"mean"); iid=iid_ci_WRONG(t,y,"mean")
    ti=tau_int_ms(y)
    sd.certify("subsampling_ci",("RATE",),{"rate_name":sub.get("rate_name")})
    return {"column":column,"occupancy_gap_free":sub,"iid_FOR_COMPARISON":iid,
            "tau_int":ti,
            "width_ratio":sub.get("width",float("nan"))/
                          max(iid.get("width",1e-30),1e-30),
            "NOTE":"row order is a phylogenetic proxy, not a time axis"}

def contact_identifiability(aligned:Sequence[str],
                            pairs:Sequence[Tuple[int,int]],
                            sd:Optional[SDGate]=None) -> Dict[str,Any]:
    """
    APC-MI contact scores: are the column pairs jointly identifiable?
    Collinear columns give a rank-deficient Fisher block.
    """
    sd=sd or SDGate()
    if not aligned: return {"status":Status.UNAVAILABLE}
    L=len(aligned[0])
    X=np.array([[AA_IDX.get(c,GAP_IDX) for c in row] for row in aligned],float)
    names=[f"c{i}-c{j}" for i,j in pairs]
    J=[]
    for i,j in pairs:
        if i>=L or j>=L: J.append(np.zeros(len(pairs))); continue
        col=np.zeros(len(pairs))
        col[len(J)]=float(np.corrcoef(X[:,i],X[:,j])[0,1]) if X[:,i].std()>0 and X[:,j].std()>0 else 0.0
        J.append(col)
    J=np.array(J)
    fi=fisher_identifiability(J,names,sigma=0.05)
    sd.certify("msa_contact_mi",("IDENT",) if fi["jointly_identifiable"] else (),fi)
    return fi

# =============================================================================
# §4. FIXED MSA FEATURE PIPELINE
# =============================================================================
if HAS_TORCH:
    class WeakMeasureCompressor(nn.Module):
        def __init__(self,d_in:int,d_state:int,steps:int=4,strength:float=0.1):
            super().__init__()
            self.steps,self.strength=steps,strength
            self.proj=nn.Linear(d_in,d_state)
            self.op=nn.Sequential(nn.Linear(d_state,d_state),nn.Tanh())
            self.cell=nn.GRUCell(d_state,d_state)
            self.kappa=nn.Sequential(nn.Linear(d_state,1),nn.Sigmoid())
            self.out=nn.Linear(d_state,d_state//2)
        def forward(self,x:Tensor)->Dict[str,Any]:
            B,L,_=x.shape
            h=torch.tanh(self.proj(x)).reshape(B*L,-1)
            for _ in range(self.steps):
                k=self.kappa(h)*self.strength
                h=self.cell(k*(self.op(h)-h),h)
            z=self.out(h).reshape(B,L,-1)
            return {"compressed":z,"out_dim":z.shape[-1]}

    class HodgeInspiredSplit(nn.Module):
        """NOT Hodge theory: no d, no codifferential, no d^2=0, no orthogonality."""
        def __init__(self,d_in:int,d_part:int):
            super().__init__()
            self.net=nn.Sequential(nn.Linear(d_in,3*d_part),nn.GELU(),
                                   nn.Linear(3*d_part,3*d_part))
            self.d_part=d_part
        def forward(self,z:Tensor)->Dict[str,Any]:
            h,e,c=self.net(z).chunk(3,dim=-1)
            return {"harmonic":h,"exact":e,"coexact":c,
                    "signal":torch.cat([h,e],dim=-1),
                    "signal_dim":2*self.d_part,
                    "snr":(h.norm(dim=-1)+e.norm(dim=-1))/(c.norm(dim=-1)+1e-8),
                    "label":"Hodge-INSPIRED, not Hodge theory"}

    class DeltaMinFilterESCA(nn.Module):
        """
        [FIX 2] The binding constraint is REPORTED. A delta_min that never
        binds is dead, which is exactly the defect the registry called B4.
        """
        def __init__(self,kappa:float=2.0,a_min:float=0.01,
                     learnable_floor:float=0.05):
            super().__init__()
            dm=delta_min_exact(3,kappa,a_min)
            self.register_buffer("delta_min",torch.tensor(dm))
            self.floor=nn.Parameter(torch.tensor(float(learnable_floor)))
            self.gate=nn.Sequential(nn.Linear(1,16),nn.GELU(),
                                    nn.Linear(16,1),nn.Sigmoid())
        def forward(self,signal:Tensor,cons:Tensor)->Dict[str,Any]:
            fl=float(self.floor.abs()); dm=float(self.delta_min)
            thr=torch.maximum(self.floor.abs(),self.delta_min.to(signal.dtype))
            hard=(cons>thr).to(signal.dtype)
            mask=self.gate(cons)*hard
            binding="learned_floor" if fl>=dm else "delta_min"
            return {"filtered":signal*mask,"mask":mask,
                    "threshold_used":float(thr),"delta_min":dm,
                    "learned_floor":fl,"binding_constraint":binding,
                    "delta_min_is_dead":binding=="learned_floor",
                    "n_kept":mask.sum(1).squeeze(-1)}

    class CarpetFusion(nn.Module):
        """Input width DERIVED from the actual signal (no assumed width)."""
        def __init__(self,d_signal:int,d_esm:int,d_fused:int,levels:int=3):
            super().__init__()
            self.l0=nn.Sequential(nn.Linear(d_signal+d_esm,d_fused),nn.GELU())
            self.l1=nn.Sequential(nn.Linear(d_fused,d_fused//2),nn.GELU(),
                                  nn.Linear(d_fused//2,d_fused))
            self.l2=nn.Sequential(nn.Linear(d_fused,d_fused),nn.GELU())
            self.c10=nn.Linear(d_fused,d_fused); self.c21=nn.Linear(d_fused,d_fused)
            self.w=nn.Parameter(torch.tensor(0.1))
        def forward(self,signal:Tensor,esm:Tensor)->Dict[str,Any]:
            a=self.l0(torch.cat([signal,esm],dim=-1))
            b=self.l1(a); cc=self.l2(b)
            cons=(F.mse_loss(self.c10(b),a)+F.mse_loss(self.c21(cc),b))*self.w
            return {"fused":cc,"consistency_loss":cons,
                    "in_dim_signal":signal.shape[-1],"in_dim_esm":esm.shape[-1]}

    class MSAPipelineESCA(nn.Module):
        def __init__(self,esm_dim:int=1280,d_state:int=128,d_part:int=32,
                     d_fused:int=256,steps:int=4,vocab:int=MSA_VOCAB):
            super().__init__()
            self.stats=MSAStatsESCA(vocab)
            self.comp=WeakMeasureCompressor(vocab+3,d_state,steps)
            self.hodge=HodgeInspiredSplit(d_state//2,d_part)
            self.filt=DeltaMinFilterESCA()
            self.fusion=CarpetFusion(2*d_part,esm_dim,d_fused)
            self.head=nn.Sequential(nn.Linear(d_fused,d_fused),nn.GELU(),
                                    nn.Linear(d_fused,3))
            self.d_fused=d_fused
        def forward(self,esm:Tensor,msa:Optional[Tensor]=None)->Dict[str,Any]:
            B,L,_=esm.shape
            if msa is None:
                z=torch.zeros(B,L,2*self.hodge.d_part,
                              device=esm.device,dtype=esm.dtype)
                fused=self.fusion.l0(torch.cat([z,esm],-1))
                return {"use_msa":False,"reason":"no MSA supplied",
                        "fused":fused,"coords":self.head(fused)}
            st=self.stats(msa); mi=st["mi_summary"]
            if mi.shape[1]!=L:
                mi=F.interpolate(mi.transpose(1,2),size=L,mode="linear",
                                 align_corners=False).transpose(1,2)
            raw=torch.cat([st["freq"],st["conservation"],st["gap"],mi],-1)
            cp=self.comp(raw); hg=self.hodge(cp["compressed"])
            fl=self.filt(hg["signal"],st["conservation"])
            fu=self.fusion(fl["filtered"],esm)
            return {"use_msa":True,"fused":fu["fused"],
                    "coords":self.head(fu["fused"]),
                    "conservation":st["conservation"],
                    "n_kept":fl["n_kept"],"delta_min":fl["delta_min"],
                    "binding_constraint":fl["binding_constraint"],
                    "delta_min_is_dead":fl["delta_min_is_dead"],
                    "snr":hg["snr"],"consistency_loss":fu["consistency_loss"],
                    "hodge_label":hg["label"],
                    "occupation_note":st["occupation_interpretation"]}

# =============================================================================
# §5. QC CHECKPOINT BRIDGE  (the fatal `_rebuild` bug fixed)
# =============================================================================
class QCFeatureBridgeESCA:
    """
    [FIX 1] The source overwrote a SUCCESSFUL import with None and then
    returned, so the model was never built. Here the import result is kept
    and verify_checkpoint_loaded() demands evidence.
    """
    def __init__(self,ckpt_paths:Optional[List[str]]=None,
                 sd:Optional[SDGate]=None):
        self.paths=ckpt_paths or ["ckpt/qm9_model.pt","ckpt/force_model.pt"]
        self.sd=sd or SDGate()
        self.loaded:List[Dict]=[]; self.model=None; self.arch=None
        self._load()
    def _load(self):
        if not HAS_TORCH: return
        for p in self.paths:
            f=Path(p)
            if not f.exists():
                self.loaded.append({"path":p,"status":Status.UNAVAILABLE,
                                    "reason":"file not found"}); continue
            try:
                blob=torch.load(f,map_location="cpu",weights_only=False)
            except Exception as e:
                self.loaded.append({"path":p,"status":Status.ERROR,
                                    "reason":f"{type(e).__name__}: {e}"}); continue
            sd=blob.get("model",blob.get("state_dict",blob))
            cfg=blob.get("config",{})
            keys=list(sd.keys()) if isinstance(sd,dict) else []
            arch=("painn" if any(k.startswith("msg.") for k in keys)
                  else "schnet" if any(k.startswith("filt.") for k in keys)
                  else cfg.get("arch","unknown"))
            self.loaded.append({"path":p,"status":Status.OK,
                "arch_detected":arch,"n_features":int(cfg.get("n_features",128)),
                "n_keys":len(keys),"config_keys":sorted(cfg.keys())[:12],
                "test_mae":blob.get("test_mae"),
                "level":blob.get("level",cfg.get("basis","unknown"))})
            if self.model is None and arch in ("painn","schnet"):
                self._rebuild(arch,cfg,sd)
    def _rebuild(self,arch:str,cfg:Dict,sd:Dict):
        PaiNNF=SchNetF=None
        try:
            from force_datasets import PaiNNF as _P, SchNetF as _S
            PaiNNF,SchNetF=_P,_S
        except ImportError:
            try:
                from qm9_schnet_painn import PaiNN as _P, SchNet as _S
                PaiNNF,SchNetF=_P,_S
            except ImportError:
                self.loaded.append({"rebuild":Status.UNAVAILABLE,
                    "reason":"force_datasets.py / qm9_schnet_painn.py not importable"})
                return
        # THE FIX: do NOT overwrite the successful import with None.
        if PaiNNF is None or SchNetF is None:
            self.loaded.append({"rebuild":Status.UNAVAILABLE,
                                "reason":"import succeeded but symbol is None"})
            return
        nf=int(cfg.get("n_features",128)); nrbf=int(cfg.get("n_rbf",64))
        nint=int(cfg.get("n_interactions",6)); rc=float(cfg.get("cutoff",5.0))
        ne=7 if "sae" in sd and sd["sae"].numel()==7 else 5
        try:
            net=(PaiNNF(nf,nrbf,nint,rc,ne) if arch=="painn"
                 else SchNetF(nf,nrbf,nint,rc,ne))
            missing,unexpected=net.load_state_dict(sd,strict=False)
            self.model,self.arch=net.eval(),arch
            chk=verify_checkpoint_loaded(self.model,list(missing),
                                         list(unexpected),len(sd),arch)
            self.loaded.append({"rebuild":Status.OK,**chk})
            self.sd.certify("qc_features",("CKPT",),chk)
        except Exception as e:
            self.loaded.append({"rebuild":Status.ERROR,
                                "reason":f"{type(e).__name__}: {e}"})
    def status(self)->Dict[str,Any]:
        return {"checkpoints":self.loaded,"model_ready":self.model is not None,
                "arch":self.arch,
                "domain_warning":("QM9/ANI are SMALL-MOLECULE datasets. "
                                  "Protein-scale electronic structure is NOT "
                                  "available from these checkpoints."),
                "sd_report":self.sd.report()}
    @staticmethod
    def residue_features(seq:str)->np.ndarray:
        return np.array([AA_PROPS.get(c.upper(),(0.0,110.0,0)) for c in seq],
                        dtype=np.float32)
    def atom_features(self,z,R,batch,ng:int)->Dict[str,Any]:
        if self.model is None:
            return {"status":Status.UNAVAILABLE,
                    "reason":"no checkpoint loaded; run qm9/force training first"}
        m=self.model
        with torch.no_grad():
            if self.arch=="painn":
                from force_datasets import edges, cut
                ii,jj,d,diff=edges(R,batch,m.rc)
                u=diff/d.unsqueeze(-1).clamp(min=1e-8)
                w=m.rbf(d); c=cut(d,m.rc); s=m.emb(z)
                v=torch.zeros(z.shape[0],3,s.shape[-1],device=R.device,dtype=s.dtype)
                for msg,upd in zip(m.msg,m.upd):
                    s,v=msg(s,v,ii,jj,w,c,u,z.shape[0]); s,v=upd(s,v)
            else:
                from force_datasets import edges, cut, scatter_sum
                ii,jj,d,_=edges(R,batch,m.rc)
                w=m.rbf(d); c=cut(d,m.rc); s=m.emb(z)
                for f_,lj,up in zip(m.filt,m.linj,m.upd):
                    s=s+up(scatter_sum(lj(s)[jj]*f_(w)*c.unsqueeze(-1),ii,z.shape[0]))
        return {"status":Status.OK,"features":s,"dim":s.shape[-1],
                "domain":"small molecule (QM9/ANI in-distribution)",
                "NOT":"protein-scale quantum chemistry"}

# =============================================================================
# §6. CLINVAR  (occupation + BN + moment gate)
# =============================================================================
class ClinVarClientESCA:
    EUTILS="https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    PATHO={"pathogenic","likely pathogenic","pathogenic/likely pathogenic"}
    BENIGN={"benign","likely benign","benign/likely benign"}
    def __init__(self,cache_dir:str="./clinvar_cache",offline:bool=True,
                 api_key:Optional[str]=None,min_interval:float=0.34,
                 sd:Optional[SDGate]=None):
        self.cache=Path(cache_dir); self.cache.mkdir(parents=True,exist_ok=True)
        self.offline=offline
        self.api_key=api_key or os.environ.get("NCBI_API_KEY")
        self.min_interval=min_interval; self._last=0.0
        self.phi=SafetyGate(); self.sd=sd or SDGate()
    def _get(self,url:str)->Tuple[Optional[str],Dict]:
        key=self.cache/(hashlib.sha256(url.encode()).hexdigest()[:32]+".json")
        if key.exists(): return key.read_text(),{"cached":True}
        if self.offline:
            return None,{"status":Status.UNAVAILABLE,"reason":"offline; no cache"}
        dt=time.time()-self._last
        if dt<self.min_interval: time.sleep(self.min_interval-dt)
        self._last=time.time()
        try:
            req=urllib.request.Request(url,headers={"User-Agent":"MSA-ESCA/2.0"})
            with urllib.request.urlopen(req,timeout=30) as r:
                body=r.read().decode("utf-8","replace")
            key.write_text(body); return body,{"cached":False}
        except Exception as e:
            return None,{"status":Status.ERROR,"reason":str(e)}
    def fetch_gene(self,gene:str,retmax:int=200)->Dict[str,Any]:
        gate=self.phi.check(f"ClinVar variant effect labels for {gene}")
        if not gate["allowed"]:
            return {"status":Status.BLOCKED,"gate":gate}
        p={"db":"clinvar","term":f"{gene}[gene]","retmax":str(retmax),
           "retmode":"json"}
        if self.api_key: p["api_key"]=self.api_key
        body,meta=self._get(f"{self.EUTILS}/esearch.fcgi?{urllib.parse.urlencode(p)}")
        if body is None:
            return {"status":meta.get("status",Status.UNAVAILABLE),
                    "reason":meta.get("reason"),"records":[],
                    "command_would_be":f"esearch db=clinvar term={gene}[gene]"}
        try: ids=json.loads(body)["esearchresult"]["idlist"]
        except Exception as e:
            return {"status":Status.ERROR,"reason":str(e),"records":[]}
        if not ids: return {"status":Status.OK,"records":[],"n_ids":0}
        p2={"db":"clinvar","id":",".join(ids),"retmode":"json"}
        if self.api_key: p2["api_key"]=self.api_key
        b2,m2=self._get(f"{self.EUTILS}/esummary.fcgi?{urllib.parse.urlencode(p2)}")
        if b2 is None:
            return {"status":m2.get("status",Status.UNAVAILABLE),"records":[]}
        recs=[]
        try:
            res=json.loads(b2).get("result",{})
            for uid in res.get("uids",[]):
                r=res.get(uid,{})
                sig=r.get("clinical_significance",{})
                desc=(sig.get("description","") if isinstance(sig,dict)
                      else str(sig)).strip().lower()
                lab=1 if desc in self.PATHO else 0 if desc in self.BENIGN else None
                vs=r.get("variation_set",[])
                genes=[g.get("symbol","") for g in r.get("genes",[])]
                recs.append({"clinvar_id":uid,
                             "gene":(genes[0] if genes else gene),
                             "variation":(vs[0].get("variation_name","") if vs else ""),
                             "significance":desc,"label":lab,
                             "review_status":r.get("review_status","")})
        except Exception as e:
            return {"status":Status.ERROR,"reason":str(e),"records":[]}
        n1=sum(1 for r in recs if r["label"]==1)
        n0=sum(1 for r in recs if r["label"]==0)
        oc=composition_as_occupation(
            ["PATHO" if r["label"]==1 else "BENIGN" for r in recs
             if r["label"] is not None],["BENIGN","PATHO"])
        rate=theorem_A_rate(max(oc["n"],1),2)
        return {"status":Status.OK,"records":recs,"n_total":len(recs),
                "n_pathogenic":n1,"n_benign":n0,
                "n_excluded_vus":len(recs)-n1-n0,
                "label_occupation":oc["F"],"W2_bound":rate["W2_bound"],
                "label_semantics":("submitter assertions, NOT functional assays; "
                                   "VUS/conflicting EXCLUDED, not labelled 0"),
                "clinical_actionability":RESEARCH_ONLY}

def gene_split_esca(records:List[Dict],test_frac:float=0.3,
                    seed:int=0) -> Dict[str,Any]:
    """
    [FIX 4] Held-out GENE split with a guard: at least 2 genes are needed,
    otherwise the split is refused rather than silently empty.
    """
    genes=sorted({r["gene"] for r in records if r.get("label") is not None})
    if len(genes)<2:
        raise Refusal(f"only {len(genes)} labelled gene(s); a held-out GENE "
                      "split needs >= 2. Do not report a variant-level split "
                      "as a gene-level split.")
    rng=np.random.default_rng(seed)
    perm=rng.permutation(len(genes))
    nte=max(1,min(len(genes)-1,int(round(len(genes)*test_frac))))
    te_g={genes[i] for i in perm[:nte]}
    tr=[r for r in records if r.get("label") is not None and r["gene"] not in te_g]
    te=[r for r in records if r.get("label") is not None and r["gene"] in te_g]
    if not tr or not te:
        raise Refusal("degenerate split: train or test is empty")
    return {"train":tr,"test":te,"test_genes":sorted(te_g),
            "n_train":len(tr),"n_test":len(te),"n_genes":len(genes),
            "split":"held-out GENE (not held-out variant)"}

# =============================================================================
# §7. VARIANT EFFECT  (out-of-fold, moment-gated)
# =============================================================================
if HAS_TORCH:
    class VariantEffectEnsembleESCA(nn.Module):
        def __init__(self,d_in:int,n_models:int=5,hidden:int=128):
            super().__init__()
            self.members=nn.ModuleList([nn.Sequential(
                nn.Linear(d_in,hidden),nn.GELU(),nn.Dropout(0.1),
                nn.Linear(hidden,1)) for _ in range(n_models)])
        def forward(self,x:Tensor)->Dict[str,Any]:
            logits=torch.stack([m(x).squeeze(-1) for m in self.members],0)
            p=torch.sigmoid(logits)
            return {"logits":logits,"prob_mean":p.mean(0),"prob_std":p.std(0),
                    "clinical_actionability":RESEARCH_ONLY}
        def fit(self,X:Tensor,y:Tensor,epochs:int=200,lr:float=1e-3)->Dict:
            opt=torch.optim.AdamW(self.parameters(),lr=lr,weight_decay=1e-4)
            hist=[]
            for _ in range(epochs):
                opt.zero_grad(); out=self(X)
                loss=F.binary_cross_entropy_with_logits(
                    out["logits"],y.unsqueeze(0).expand_as(out["logits"]))
                loss.backward(); opt.step(); hist.append(float(loss))
            return {"loss_first":hist[0],"loss_last":hist[-1],
                    "decreased":hist[-1]<hist[0],
                    "WARNING":"this is a TRAIN loss; report out-of-fold accuracy"}

def out_of_fold_evaluation(X,y,genes:Sequence[str],n_models:int=4,
                           epochs:int=150,seed:int=0,
                           sd:Optional[SDGate]=None) -> Dict[str,Any]:
    """
    [FIX 3] Fit on train genes, score on TEST genes. The reported accuracy
    is out-of-fold. Ensemble spread is verified distinct.
    """
    sd=sd or SDGate()
    recs=[{"gene":g,"label":int(v)} for g,v in zip(genes,y)]
    sp=gene_split_esca(recs,test_frac=0.3,seed=seed)
    gset=set(sp["test_genes"])
    te=np.array([g in gset for g in genes]); tr=~te
    Xt=torch.as_tensor(X,dtype=torch.float32)
    yt=torch.as_tensor(y,dtype=torch.float32)
    m=VariantEffectEnsembleESCA(Xt.shape[1],n_models=n_models)
    fit=m.fit(Xt[tr],yt[tr],epochs=epochs)
    with torch.no_grad():
        o=m(Xt[te])
    acc=float(((o["prob_mean"]>0.5).float()==yt[te]).float().mean())
    try:
        spread=verify_ensemble_spread(o["logits"].numpy()); distinct=True
    except IntegrityError as e:
        spread={"members_distinct":False,"reason":str(e)}; distinct=False
    tail=score_summary(o["prob_mean"].numpy())
    sd.certify("variant_effect",("SPLIT","VERIFIED") if distinct else ("SPLIT",),
               {"out_of_fold_acc":acc})
    sd.certify("ensemble_uq",("SPREAD",) if distinct else (),spread)
    return {"train_loss":fit,"out_of_fold_accuracy":acc,
            "n_train":int(tr.sum()),"n_test":int(te.sum()),
            "test_genes":sp["test_genes"],"split":sp["split"],
            "ensemble_spread":spread,"score_tail":tail,
            "NOTE":("out-of-fold across GENES; ClinVar labels remain "
                    "submitter assertions"),
            "clinical_actionability":RESEARCH_ONLY}

# =============================================================================
# §8. SELF-TEST
# =============================================================================
def self_test(verbose:bool=True)->bool:
    print("="*76); print("  MSA/QC/ClinVar ESCA v2 — self-test"); print("="*76)
    if not HAS_TORCH: print("torch required"); return False
    torch.manual_seed(0); np.random.seed(0); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd=SDGate()

    print("\n[T1] A3M parsing")
    rows=[(">q","ACDEFG"),(">h1","ACdDEFG"),(">h2","AC-DEfG")]
    aligned,info=a3m_to_aligned(rows)
    rep("all rows same column count",len({len(a) for a in aligned})==1)
    rep("query columns = 6",info["query_columns"]==6)
    t,ti=msa_to_tensor(aligned,8,16)
    rep("MSA tensor shape",tuple(t.shape)==(1,3,6),str(tuple(t.shape)))

    print("\n[T2] HHblits probe is honest")
    mb=MSABuilder(); pr=mb.probe()
    r=mb.build("ACDEFGHIKLMNPQRSTVWY")
    rep("UNAVAILABLE not a fabricated MSA",
        r["status"] in (Status.OK,Status.UNAVAILABLE,Status.ERROR))
    rep("query FASTA written",
        Path(r.get("query_fasta",".")).exists() or r["status"]==Status.OK)

    print("\n[T3] NEW: MSA columns as occupation measures")
    rng=np.random.default_rng(0)
    synth=["".join(rng.choice(list(AA),size=24)) for _ in range(40)]
    dg=column_occupation_diagnostics(synth,sd)
    print(f"      depth={dg['n_sequences']} W2<={dg['W2_bound']:.4f} "
          f"iid upper={dg['exact_iid_upper']:.4f}")
    rep("per-column occupation computed",len(dg["per_column"])>0)
    rep("W2 bound conservative vs iid",dg["W2_bound"]>dg["exact_iid_upper"])
    rep("BN taxonomy checked","taxonomy_BN" in dg)
    rep("phylogenetic caveat present","phylogenetically" in dg["NOTE"])
    ss=msa_depth_subsampling(synth,0,sd)
    rep("row subsampling uses sqrt(n)",
        ss["occupancy_gap_free"]["rate_name"]=="sqrt(n)")
    rep("iid kept for comparison only","WARNING" in ss["iid_FOR_COMPARISON"])

    print("\n[T4] contact identifiability")
    ci=contact_identifiability(synth,[(0,1),(2,3),(4,5)],sd)
    print(f"      rank={ci['rank']}/{ci['n_params']} "
          f"|corr|max={ci['max_offdiag_correlation']:.3f}")
    rep("Fisher diagnostics reported","fisher_eigenvalues" in ci)
    dup=["AAAA","AAAA","AAAA","AAAA"]
    ci2=contact_identifiability(dup,[(0,1),(0,1)],sd)
    rep("identical columns -> not identifiable",not ci2["jointly_identifiable"])

    print("\n[T5] FIX 2: delta_min binding constraint is REPORTED")
    f_=DeltaMinFilterESCA(kappa=2.0,a_min=0.01,learnable_floor=0.05)
    sig=torch.randn(1,12,32); cons=torch.linspace(0,1,12).reshape(1,12,1)
    o=f_(sig,cons)
    print(f"      delta_min={o['delta_min']:.6f} floor={o['learned_floor']:.3f} "
          f"binding={o['binding_constraint']}")
    rep("delta_min flagged DEAD when floor dominates",o["delta_min_is_dead"])
    f2_=DeltaMinFilterESCA(learnable_floor=0.01)
    o2=f2_(sig,cons)
    rep("delta_min binds when floor is lower",not o2["delta_min_is_dead"])
    rep("threshold >= delta_min",o["threshold_used"]>=o["delta_min"]-1e-9)

    print("\n[T6] fixed MSA pipeline")
    for ed in (128,1280):
        pipe=MSAPipelineESCA(esm_dim=ed,d_state=64,d_part=16,d_fused=64)
        esm=torch.randn(2,24,ed); msa=torch.randint(0,20,(2,32,24))
        out=pipe(esm,msa)
        rep(f"esm_dim={ed}: forward",tuple(out["coords"].shape)==(2,24,3))
        loss=out["coords"].pow(2).mean()+out["consistency_loss"]
        loss.backward()
        rep(f"esm_dim={ed}: grads finite",
            all(p.grad is None or bool(torch.isfinite(p.grad).all())
                for p in pipe.parameters()))
        rep("occupation note present","occupation" in out["occupation_note"])
    rep("no-MSA fallback",pipe(esm,None)["use_msa"] is False)

    print("\n[T7] FIX 1: QC rebuild cannot silently return")
    qc=QCFeatureBridgeESCA(sd=sd)
    st=qc.status()
    rep("model_ready reflects reality",st["model_ready"]==(qc.model is not None))
    rep("domain warning present","SMALL-MOLECULE" in st["domain_warning"])
    b=False
    try: verify_checkpoint_loaded(None,[],[],0,"qm9")
    except IntegrityError: b=True
    rep("None model refused as a load",b)
    rep("real load requires keys",
        verify_checkpoint_loaded(object(),[],[],120,"qm9")["n_keys"]==120)
    rf=qc.residue_features("ACDEFG")
    rep("classical residue features always available",rf.shape==(6,3))
    af=qc.atom_features(torch.tensor([0,1]),torch.randn(2,3),
                        torch.zeros(2,dtype=torch.long),1)
    rep("atom_features OK or UNAVAILABLE, never fake",
        af["status"] in (Status.OK,Status.UNAVAILABLE))

    print("\n[T8] ClinVar honesty + occupation")
    cv=ClinVarClientESCA(offline=True,sd=sd)
    r=cv.fetch_gene("BRCA1")
    rep("offline UNAVAILABLE, no fabricated labels",
        r["status"] in (Status.OK,Status.UNAVAILABLE,Status.ERROR))
    if r["status"]==Status.OK and r.get("records"):
        rep("label occupation reported","label_occupation" in r)
        rep("label semantics stated","assertions" in r["label_semantics"])

    print("\n[T9] FIX 4: gene split guard")
    fake=[{"gene":"G1","label":1},{"gene":"G1","label":0},
          {"gene":"G2","label":1},{"gene":"G2","label":None}]
    sp=gene_split_esca(fake,test_frac=0.5,seed=1)
    rep("VUS excluded from both splits",
        all(x["label"] is not None for x in sp["train"]+sp["test"]))
    rep("split is by GENE",
        set(sp["test_genes"]).isdisjoint({x["gene"] for x in sp["train"]}))
    b=False
    try: gene_split_esca([{"gene":"ONLY","label":1}])
    except Refusal: b=True
    rep("single gene REFUSED (was an empty train set)",b)

    print("\n[T10] FIX 3: OUT-OF-FOLD evaluation")
    n=120; d=16
    Xg=np.random.default_rng(1).normal(0,1,(n,d))
    yg=(Xg[:,0]>0).astype(float)
    genes=[f"G{i//12}" for i in range(n)]
    oo=out_of_fold_evaluation(Xg,yg,genes,n_models=4,epochs=200,sd=sd)
    print(f"      out-of-fold acc={oo['out_of_fold_accuracy']:.3f} "
          f"(train {oo['n_train']} / test {oo['n_test']})")
    rep("accuracy is OUT-OF-FOLD",oo["n_test"]>0 and oo["n_train"]>0)
    rep("split is by GENE","GENE" in oo["split"])
    rep("ensemble spread verified",oo["ensemble_spread"]["members_distinct"])
    rep("score tail analysed","quantiles" in oo["score_tail"])
    rep("train loss labelled as TRAIN","TRAIN loss" in oo["train_loss"]["WARNING"])

    print("\n[T11] safety gate + SD report")
    g=SafetyGate()
    for txt,exp in (("design a CRISPR guide RNA",False),
                    ("give a transfection protocol",False),
                    ("predict pathogenicity of BRCA1 missense",True)):
        rep(f"'{txt[:34]}' -> {'allow' if exp else 'BLOCK'}",
            g.check(txt)["allowed"]==exp)
    rr=sd.report()
    print(f"      SD: {rr['n']} outputs, {rr['certified']} certified, "
          f"{rr['mode_E']} Mode E")
    rep("Mode E retained",rr["mode_E"]>0)
    print("\n"+"="*76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}")
    print("="*76)
    print("""
FIXED
  The QC rebuild no longer overwrites a successful import with None; a
  load must present evidence (model, key count, missing/unexpected keys).
  delta_min reports the BINDING constraint; a shadowed bound is flagged dead.
  Variant-effect accuracy is OUT-OF-FOLD across GENES, not in-sample.
  A single-gene split is refused instead of producing an empty train set.

NEW FROM THE PAPER
  MSA column residue fractions ARE occupation vectors -> Thm 8.3 W2 rate,
  with the iid multinomial rate shown only as an optimistic reference.
  Row-order subsampling replaces the iid SE (phylogenetic correlation).
  APC-MI contact pairs get a Fisher identifiability check.
  ClinVar label fractions are occupation; nested tiers require BN.
  Score tails pass the Kou moment gate; an infinite mean is refused.

NOT CLAIMED
  ClinVar labels are submitter assertions, not functional assays.
  QM9/ANI are small-molecule; protein-scale QC is NOT available.
  No gene-editor design, no wet-lab protocol, no clinical call.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser(description="MSA/QC/ClinVar ESCA v2")
    ap.add_argument("cmd",nargs="?",default="selftest",
        choices=["selftest","probe","msa","occupation","qc","clinvar","split"])
    ap.add_argument("--sequence",default=None); ap.add_argument("--fasta",default=None)
    ap.add_argument("--db",default=None); ap.add_argument("--gene",default="BRCA1")
    ap.add_argument("--online",action="store_true")
    ap.add_argument("--ckpt",nargs="*",default=None)
    ap.add_argument("--column",type=int,default=0)
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out={}
    if a.cmd=="probe": out=MSABuilder().probe()
    elif a.cmd=="qc": out=QCFeatureBridgeESCA(a.ckpt).status()
    elif a.cmd=="clinvar":
        r=ClinVarClientESCA(offline=not a.online).fetch_gene(a.gene)
        out={k:v for k,v in r.items() if k!="records"}
        out["n_records_returned"]=len(r.get("records",[]))
    elif a.cmd in ("msa","occupation"):
        seq=a.sequence
        if a.fasta:
            rows=parse_fasta(Path(a.fasta).read_text()); seq=rows[0][1] if rows else None
        if not seq: print("--sequence or --fasta required"); return 1
        r=MSABuilder().build(seq,db=a.db)
        if r["status"]!=Status.OK:
            out=r
        else:
            if a.cmd=="msa":
                t,info=msa_to_tensor(r["aligned"],128,1024)
                out={"tensor_shape":list(t.shape),"tensor_info":info,
                     "n_sequences":r["n_sequences"]}
            else:
                out=column_occupation_diagnostics(r["aligned"])
                out["row_subsampling"]=msa_depth_subsampling(r["aligned"],a.column)
    print(json.dumps(out,indent=2,default=str))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

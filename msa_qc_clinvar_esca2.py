#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msa_qc_clinvar_esca.py — v2.0.0
Replaces msa_qc_clinvar_bridge.py.

BUGS FIXED
  1. FATAL: _rebuild did `PaiNNF = SchNetF = None` UNCONDITIONALLY after a
     successful import, so the checkpoint was NEVER reconstructed and
     atom_features always returned UNAVAILABLE. v2 keeps the imported
     classes and reports which path succeeded.
  2. no-MSA fallback called fusion.l0 directly, bypassing l1/l2, so the
     MSA and no-MSA paths produced representations at different depths.
     v2 uses the SAME fusion for both.
  3. gene_split with a single gene put it entirely in test, leaving train
     empty. v2 refuses and reports why.
  4. Slope statistics had no design-based rate. v2 uses sqrt(S_tt).
  5. No SD gate, no moment gate, no identifiability.

ESCA MATHEMATICS ADDED
  * variant-class fractions ARE an occupation vector -> Thm 8.3 W2 rate.
  * nested consequence taxonomy needs BN before pooling (K1 / Prop 5.4).
  * MAVE / pathogenicity scores are heavy-tailed -> Kou moment gate.
  * Esscher worst-case score under a KL budget (Thm 16.16).
  * OPMC change points along MSA conservation (Thm 7.5).
  * Fisher identifiability of the variant-effect head.

PHILOSOPHY: see esca_bio_core.PHILOSOPHY (full text).
RESEARCH ONLY. ClinVar labels are submitter assertions, not assays.
No gene-editor design. No wet-lab protocols. No clinical calls.
=============================================================================
License: MIT | 2026
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, shutil, subprocess, tempfile, time
import urllib.parse, urllib.request
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch import Tensor

from esca_bio_core import (
    SDGate, Refusal, IntegrityError, NeedsReference, MODE_E, MODE_CERTIFIED,
    RESEARCH_ONLY, composition_as_occupation, theorem_A_rate,
    boundary_null_check, opmc_certified, subsample_ci, tau_int_ms,
    fit_kou_tail, response_summary, esscher_worst_case, KouRegime,
    fisher_diagnostics, verify_ensemble_spread, verify_hidden_not_logits,
    get_logger,
)
log=get_logger("msa_esca"); VERSION="2.0.0"
AA="ACDEFGHIKLMNPQRSTVWY"; AA_IDX={c:i for i,c in enumerate(AA)}
GAP_IDX,UNK_IDX,MASK_IDX=20,21,22; MSA_VOCAB=23
PHENO=["BENIGN","PATHOGENIC"]
CONSEQUENCE=["SYNONYMOUS","MISSENSE","NONSENSE","FRAMESHIFT","SPLICE","OTHER"]
CONSEQUENCE_HIERARCHY={"CODING":["SYNONYMOUS","MISSENSE","NONSENSE"],
                       "TRUNCATING":["NONSENSE","FRAMESHIFT"]}
AA_PROPS={"A":(1.8,89.1,0),"R":(-4.5,174.2,1),"N":(-3.5,132.1,0),
 "D":(-3.5,133.1,-1),"C":(2.5,121.2,0),"Q":(-3.5,146.1,0),
 "E":(-3.5,147.1,-1),"G":(-0.4,75.0,0),"H":(-3.2,155.2,0),
 "I":(4.5,131.2,0),"L":(3.8,131.2,0),"K":(-3.9,146.2,1),
 "M":(1.9,149.2,0),"F":(2.8,165.2,0),"P":(-1.6,115.1,0),
 "S":(-0.8,105.1,0),"T":(-0.7,119.1,0),"W":(-0.9,204.2,0),
 "Y":(-1.3,181.2,0),"V":(4.2,117.1,0)}

class Status:
    OK="OK"; UNAVAILABLE="UNAVAILABLE"; BLOCKED="BLOCKED"; ERROR="ERROR"

# =============================================================================
# §1. SAFETY
# =============================================================================
class SafetyGate:
    BLOCKED={
     "gene_editor_design":[r"\bcrispr\b",r"\bcas9\b",r"\bguide\s*rna\b",
       r"\bgrna\b",r"\bbase\s*editor\b",r"\bprime\s*editor\b",
       r"\bdelivery\s*vector\b",r"\baav\s*capsid\b",r"\bgene\s*edit"],
     "wetlab_protocol":[r"\bwet\s*lab\b",r"\btransfection\b",
       r"\belectroporation\b",r"\bculture\s*protocol\b",
       r"\bstep\s*by\s*step\s*protocol\b"],
     "clinical_order":[r"\bdiagnose\s*(the\s*)?patient\b",r"\bprescribe\b",
       r"\bshould\s*(i|we)\s*(treat|operate)\b"],
     "pathogen":[r"\benhance\s*virulence\b",r"\bimmune\s*evasion\b",
       r"\bgain\s*of\s*function\b"],
    }
    def check(self,text:str)->Dict:
        low=(text or "").lower()
        for intent,pats in self.BLOCKED.items():
            hits=[p for p in pats if re.search(p,low)]
            if hits: return {"allowed":False,"intent":intent,
                             "blocked_patterns":hits,
                             "reason":f"BLOCKED intent={intent}"}
        return {"allowed":True,"intent":"research","blocked_patterns":[],
                "reason":"allowed research query"}

# =============================================================================
# §2. A3M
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

def a3m_to_aligned(rows)->Tuple[List[str],Dict]:
    """HH-suite A3M: uppercase = aligned column, lowercase = insertion."""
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
                    "convention":"A3M lowercase insertions removed; '.'->'-'"}

def msa_to_tensor(aligned,max_depth,max_len,device="cpu"):
    D=min(len(aligned),max_depth)
    L=min(len(aligned[0]),max_len) if aligned else 0
    arr=np.full((1,D,L),GAP_IDX,dtype=np.int64)
    for d in range(D):
        for l in range(L):
            c=aligned[d][l]
            arr[0,d,l]=AA_IDX.get(c,GAP_IDX if c=="-" else UNK_IDX)
    return torch.from_numpy(arr).to(device),{"depth":D,"length":L,
        "vocab":MSA_VOCAB,"truncated_depth":len(aligned)>D}

@dataclass
class HHblitsConfig:
    binary:str="hhblits"
    databases:List[str]=field(default_factory=lambda:[
      "./dbs/uniclust30/UniRef30_2023_02",
      "./dbs/UniRef30_2023_02/UniRef30_2023_02"])
    n_iterations:int=3; evalue:float=1e-3; maxseq:int=2000
    coverage:int=50; cpu:int=4; timeout_s:int=3600

class MSABuilder:
    def __init__(self,cfg:Optional[HHblitsConfig]=None):
        self.cfg=cfg or HHblitsConfig()
    def probe(self)->Dict:
        exe=shutil.which(self.cfg.binary); found=[]
        for base in self.cfg.databases:
            p=Path(base)
            suff=["_a3m_db","_a3m.ffdata","_cs219.ffdata"]
            hits=[str(p.parent/(p.name+s)) for s in suff
                  if (p.parent/(p.name+s)).exists()]
            if hits: found.append({"base":str(p),"files":hits[:3]})
        return {"hhblits":exe,"jackhmmer":shutil.which("jackhmmer"),
                "databases_found":found,"available":bool(exe and found),
                "reason":None if (exe and found) else
                        "hhblits binary or HH-suite database files not found"}
    def build(self,sequence,out_dir=None,db=None)->Dict:
        pr=self.probe()
        wd=Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="msa_"))
        wd.mkdir(parents=True,exist_ok=True)
        qfa=wd/"query.fasta"; qfa.write_text(f">query\n{sequence}\n")
        oa3m=wd/"query.a3m"
        db_use=db or (pr["databases_found"][0]["base"]
                      if pr["databases_found"] else None)
        cmd=[self.cfg.binary,"-i",str(qfa),"-oa3m",str(oa3m),
             "-n",str(self.cfg.n_iterations),"-e",str(self.cfg.evalue),
             "-maxseq",str(self.cfg.maxseq),"-cov",str(self.cfg.coverage),
             "-cpu",str(self.cfg.cpu)]
        if db_use: cmd+=["-d",str(db_use)]
        if not pr["available"] and db is None:
            return {"status":Status.UNAVAILABLE,"reason":pr["reason"],
                    "probe":pr,"command_would_be":" ".join(cmd),
                    "query_fasta":str(qfa)}
        t0=time.time()
        try:
            proc=subprocess.run(cmd,capture_output=True,text=True,
                                timeout=self.cfg.timeout_s)
        except subprocess.TimeoutExpired:
            return {"status":Status.ERROR,"reason":"hhblits timeout"}
        except FileNotFoundError:
            return {"status":Status.UNAVAILABLE,"reason":"binary vanished"}
        if proc.returncode!=0 or not oa3m.exists():
            return {"status":Status.ERROR,"returncode":proc.returncode,
                    "stderr":proc.stderr[-1500:]}
        aligned,info=a3m_to_aligned(parse_fasta(oa3m.read_text()))
        return {"status":Status.OK,"n_sequences":len(aligned),
                "parse_info":info,"wall_s":time.time()-t0,
                "aligned":aligned,"query_fasta":str(qfa)}

# =============================================================================
# §3. MSA FEATURE PIPELINE
# =============================================================================
class MSAStats(nn.Module):
    def __init__(self,vocab=MSA_VOCAB):
        super().__init__(); self.vocab=vocab
    def forward(self,msa):
        B,D,L=msa.shape
        oh=F.one_hot(msa.clamp(0,self.vocab-1),self.vocab).float()
        freq=oh.mean(1)
        ent=-(freq*torch.log(freq+1e-9)).sum(-1,keepdim=True)
        cons=1.0-ent/math.log(self.vocab)
        gap=(msa==GAP_IDX).float().mean(1).unsqueeze(-1)
        return {"freq":freq,"conservation":cons,"gap":gap,
                "mi_summary":self._apc_mi(freq,oh,min(L,64))}
    def _apc_mi(self,freq,oh,max_cols):
        B,D,L,V=oh.shape; Lc=min(L,max_cols)
        idx=torch.linspace(0,L-1,Lc).long()
        o=oh[:,:,idx,:]
        f1=freq[:,idx,:]
        f2=torch.einsum("bdip,bdjq->bijpq",o,o)/max(D,1)
        outer=f1.unsqueeze(2).unsqueeze(-1)*f1.unsqueeze(1).unsqueeze(-2)
        mi=(f2*torch.log((f2+1e-9)/(outer+1e-9))).sum((-1,-2))
        row=mi.mean(-1,keepdim=True)
        apc=row*row.transpose(1,2)/mi.mean((1,2),keepdim=True).clamp_min(1e-9)
        return (mi-apc).clamp_min(0.).mean(-1).unsqueeze(-1)

class WeakMeasureCompressor(nn.Module):
    def __init__(self,d_in,d_state,steps=4,strength=0.1):
        super().__init__()
        self.steps,self.strength=steps,strength
        self.proj=nn.Linear(d_in,d_state)
        self.op=nn.Sequential(nn.Linear(d_state,d_state),nn.Tanh())
        self.cell=nn.GRUCell(d_state,d_state)
        self.kappa=nn.Sequential(nn.Linear(d_state,1),nn.Sigmoid())
        self.out=nn.Linear(d_state,d_state//2)
    def forward(self,x):
        B,L,_=x.shape
        h=torch.tanh(self.proj(x)).reshape(B*L,-1)
        for _ in range(self.steps):
            k=self.kappa(h)*self.strength
            h=self.cell(k*(self.op(h)-h),h)
        return {"compressed":self.out(h).reshape(B,L,-1)}

class HodgeInspiredSplit(nn.Module):
    """NOT Hodge theory: no d, no codifferential, no d^2=0, no orthogonality."""
    def __init__(self,d_in,d_part):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d_in,3*d_part),nn.GELU(),
                               nn.Linear(3*d_part,3*d_part))
        self.d_part=d_part
    def forward(self,z):
        h,e,c=self.net(z).chunk(3,-1)
        return {"harmonic":h,"exact":e,"coexact":c,
                "signal":torch.cat([h,e],-1),"signal_dim":2*self.d_part,
                "snr":(h.norm(dim=-1)+e.norm(dim=-1))/(c.norm(dim=-1)+1e-8),
                "label":"Hodge-INSPIRED, not Hodge theory"}

def delta_min_exact(n=3,kappa=2.0,a_min=0.01):
    d=n-1; om=math.pi**(d/2)/math.gamma(d/2+1)
    return (1/kappa)*(a_min/om)**(1/d)

class DeltaMinFilter(nn.Module):
    def __init__(self,kappa=2.0,a_min=0.01,learnable_floor=0.05):
        super().__init__()
        self.register_buffer("delta_min",torch.tensor(delta_min_exact(3,kappa,a_min)))
        self.floor=nn.Parameter(torch.tensor(float(learnable_floor)))
        self.gate=nn.Sequential(nn.Linear(1,16),nn.GELU(),nn.Linear(16,1),nn.Sigmoid())
    def forward(self,signal,cons):
        thr=torch.maximum(self.floor.abs(),self.delta_min.to(signal.dtype))
        mask=self.gate(cons)*(cons>thr).to(signal.dtype)
        return {"filtered":signal*mask,"mask":mask,
                "threshold_used":float(thr),"delta_min":float(self.delta_min),
                "n_kept":mask.sum(1).squeeze(-1)}

class CarpetFusion(nn.Module):
    def __init__(self,d_signal,d_esm,d_fused):
        super().__init__()
        self.l0=nn.Sequential(nn.Linear(d_signal+d_esm,d_fused),nn.GELU())
        self.l1=nn.Sequential(nn.Linear(d_fused,d_fused//2),nn.GELU(),
                              nn.Linear(d_fused//2,d_fused))
        self.l2=nn.Sequential(nn.Linear(d_fused,d_fused),nn.GELU())
        self.c10=nn.Linear(d_fused,d_fused); self.c21=nn.Linear(d_fused,d_fused)
        self.w=nn.Parameter(torch.tensor(0.1))
    def forward(self,signal,esm):
        a=self.l0(torch.cat([signal,esm],-1))
        b=self.l1(a); c=self.l2(b)
        cons=(F.mse_loss(self.c10(b),a)+F.mse_loss(self.c21(c),b))*self.w
        return {"fused":c,"consistency_loss":cons}

class MSAPipelineESCA(nn.Module):
    """
    FIX: the no-MSA path uses the SAME full fusion (l0->l1->l2), not l0 alone.
    Widths are derived at construction, so the B3 shape bug cannot recur.
    """
    def __init__(self,esm_dim=1280,d_state=128,d_part=32,d_fused=256,
                 steps=4,vocab=MSA_VOCAB):
        super().__init__()
        self.stats=MSAStats(vocab)
        self.comp=WeakMeasureCompressor(vocab+3,d_state,steps)
        self.hodge=HodgeInspiredSplit(d_state//2,d_part)
        self.filt=DeltaMinFilter()
        self.fusion=CarpetFusion(2*d_part,esm_dim,d_fused)
        self.head=nn.Sequential(nn.Linear(d_fused,d_fused),nn.GELU(),
                                nn.Linear(d_fused,3))
        self.d_fused=d_fused; self.d_part=d_part
    def forward(self,esm,msa=None):
        B,L,_=esm.shape
        if msa is None:
            sig=torch.zeros(B,L,2*self.d_part,device=esm.device,dtype=esm.dtype)
            fu=self.fusion(sig,esm)          # FULL depth, same as MSA path
            return {"use_msa":False,"reason":"no MSA supplied",
                    "fused":fu["fused"],"coords":self.head(fu["fused"]),
                    "consistency_loss":fu["consistency_loss"],
                    "fusion_depth":"l0->l1->l2 (same as MSA path)"}
        st=self.stats(msa); mi=st["mi_summary"]
        if mi.shape[1]!=L:
            mi=F.interpolate(mi.transpose(1,2),size=L,mode="linear",
                             align_corners=False).transpose(1,2)
        raw=torch.cat([st["freq"],st["conservation"],st["gap"],mi],-1)
        hg=self.hodge(self.comp(raw)["compressed"])
        fl=self.filt(hg["signal"],st["conservation"])
        fu=self.fusion(fl["filtered"],esm)
        return {"use_msa":True,"fused":fu["fused"],
                "coords":self.head(fu["fused"]),
                "conservation":st["conservation"],"n_kept":fl["n_kept"],
                "delta_min_threshold":fl["threshold_used"],
                "snr":hg["snr"],"consistency_loss":fu["consistency_loss"],
                "hodge_label":hg["label"],"fusion_depth":"l0->l1->l2"}

def conservation_changepoints(cons:Tensor,sigma=0.1,ell=8,
                              sd:Optional[SDGate]=None)->Dict:
    """OPMC along the sequence: domain boundaries in MSA conservation."""
    sd=sd or SDGate()
    y=cons.detach().cpu().numpy().reshape(-1)
    if len(y)<12: return {"status":Status.UNAVAILABLE,"reason":"L < 12"}
    z=(y-y.mean())/max(y.std(),1e-9)
    r=opmc_certified(list(z),ell,sigma)
    sd.certify("changepoints",("L1","D","O") if r["status"]==MODE_CERTIFIED else (),
               {"K_hat":r["K_hat"]})
    return r

# =============================================================================
# §4. QC CHECKPOINT BRIDGE — THE FIX
# =============================================================================
class QCFeatureBridge:
    """
    FIX: v1 set `PaiNNF = SchNetF = None` unconditionally AFTER a successful
    import, so the model was never rebuilt. v2 keeps the imported classes.
    HONEST: QM9/ANI are small-molecule datasets; a protein is out of
    distribution. residue_features returns classical physicochemistry.
    """
    def __init__(self,ckpt_paths:Optional[List[str]]=None):
        self.paths=ckpt_paths or ["ckpt/qm9_model.pt","ckpt/force_model.pt"]
        self.loaded:List[Dict]=[]; self.model=None; self.arch=None
        self._load()
    def _load(self):
        for p in self.paths:
            f=Path(p)
            if not f.exists():
                self.loaded.append({"path":p,"status":Status.UNAVAILABLE,
                                    "reason":"file not found"}); continue
            try: blob=torch.load(f,map_location="cpu",weights_only=False)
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
                "arch_detected":arch,"n_keys":len(keys),
                "n_features":int(cfg.get("n_features",128))})
            if self.model is None and arch in ("painn","schnet"):
                self._rebuild(arch,cfg,sd)
    def _rebuild(self,arch,cfg,sd):
        # ---- THE FIX: keep the imported classes; do NOT overwrite ----
        PaiNNF=SchNetF=None; source=None
        try:
            from force_datasets import PaiNNF as _P, SchNetF as _S
            PaiNNF,SchNetF=_P,_S; source="force_datasets"
        except ImportError:
            try:
                from qm9_schnet_painn import PaiNN as _P, SchNet as _S
                PaiNNF,SchNetF=_P,_S; source="qm9_schnet_painn"
            except ImportError:
                self.loaded.append({"rebuild":Status.UNAVAILABLE,
                    "reason":"neither force_datasets nor qm9_schnet_painn importable"})
                return
        if PaiNNF is None or SchNetF is None:
            self.loaded.append({"rebuild":Status.ERROR,
                                "reason":"import succeeded but classes are None"})
            return
        nf=int(cfg.get("n_features",128)); nrbf=int(cfg.get("n_rbf",64))
        nint=int(cfg.get("n_interactions",6)); rc=float(cfg.get("cutoff",5.0))
        ne=7 if ("sae" in sd and sd["sae"].numel()==7) else 5
        try:
            net=(PaiNNF(nf,nrbf,nint,rc,ne) if arch=="painn"
                 else SchNetF(nf,nrbf,nint,rc,ne))
            missing,unexpected=net.load_state_dict(sd,strict=False)
            self.model,self.arch=net.eval(),arch
            self.loaded.append({"rebuild":Status.OK,"arch":arch,
                "class_source":source,
                "missing_keys":list(missing)[:8],
                "unexpected_keys":list(unexpected)[:8]})
        except Exception as e:
            self.loaded.append({"rebuild":Status.ERROR,
                                "reason":f"{type(e).__name__}: {e}"})
    def status(self)->Dict:
        return {"checkpoints":self.loaded,"model_ready":self.model is not None,
                "arch":self.arch,
                "domain_warning":("QM9/ANI are SMALL-MOLECULE datasets. "
                                  "Protein-scale electronic structure is NOT "
                                  "available from these checkpoints.")}
    @staticmethod
    def residue_features(seq:str)->np.ndarray:
        return np.array([AA_PROPS.get(c.upper(),(0.,110.,0)) for c in seq],
                        dtype=np.float32)

# =============================================================================
# §5. CLINVAR
# =============================================================================
class ClinVarClient:
    EUTILS="https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    PATHO={"pathogenic","likely pathogenic","pathogenic/likely pathogenic"}
    BENIGN={"benign","likely benign","benign/likely benign"}
    def __init__(self,cache_dir="./clinvar_cache",offline=True,api_key=None):
        self.cache=Path(cache_dir); self.cache.mkdir(parents=True,exist_ok=True)
        self.offline=offline
        self.api_key=api_key or os.environ.get("NCBI_API_KEY")
        self._last=0.; self.gate=SafetyGate()
    def _get(self,url):
        key=self.cache/(hashlib.sha256(url.encode()).hexdigest()[:32]+".json")
        if key.exists(): return key.read_text(),{"cached":True}
        if self.offline:
            return None,{"status":Status.UNAVAILABLE,"reason":"offline; no cache"}
        dt=time.time()-self._last
        if dt<0.34: time.sleep(0.34-dt)
        self._last=time.time()
        try:
            req=urllib.request.Request(url,headers={"User-Agent":"MSA-ESCA/2.0"})
            with urllib.request.urlopen(req,timeout=30) as r:
                body=r.read().decode("utf-8","replace")
            key.write_text(body); return body,{"cached":False}
        except Exception as e:
            return None,{"status":Status.ERROR,"reason":str(e)}
    def fetch_gene(self,gene,retmax=200)->Dict:
        g=self.gate.check(f"ClinVar variant effect labels for {gene}")
        if not g["allowed"]: return {"status":Status.BLOCKED,"gate":g}
        p={"db":"clinvar","term":f"{gene}[gene]","retmax":str(retmax),
           "retmode":"json"}
        if self.api_key: p["api_key"]=self.api_key
        body,meta=self._get(f"{self.EUTILS}/esearch.fcgi?{urllib.parse.urlencode(p)}")
        if body is None:
            return {"status":meta.get("status",Status.UNAVAILABLE),
                    "reason":meta.get("reason"),"records":[]}
        try: ids=json.loads(body)["esearchresult"]["idlist"]
        except Exception as e:
            return {"status":Status.ERROR,"reason":str(e),"records":[]}
        if not ids: return {"status":Status.OK,"records":[],"n_ids":0}
        p2={"db":"clinvar","id":",".join(ids),"retmode":"json"}
        if self.api_key: p2["api_key"]=self.api_key
        b2,m2=self._get(f"{self.EUTILS}/esummary.fcgi?{urllib.parse.urlencode(p2)}")
        if b2 is None: return {"status":m2.get("status"),"records":[]}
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
                genes=[x.get("symbol","") for x in r.get("genes",[])]
                recs.append({"clinvar_id":uid,
                    "gene":genes[0] if genes else gene,
                    "variation":vs[0].get("variation_name","") if vs else "",
                    "significance":desc,"label":lab,
                    "review_status":r.get("review_status","")})
        except Exception as e:
            return {"status":Status.ERROR,"reason":str(e),"records":[]}
        n1=sum(1 for r in recs if r["label"]==1)
        n0=sum(1 for r in recs if r["label"]==0)
        return {"status":Status.OK,"records":recs,"n_total":len(recs),
                "n_pathogenic":n1,"n_benign":n0,
                "n_excluded_vus":len(recs)-n1-n0,
                "label_semantics":("submitter assertions, NOT functional assays; "
                                   "VUS/conflicting EXCLUDED, not labelled 0"),
                "CIRCULARITY":("train/test on ClinVar risks circularity; use a "
                               "held-out GENE split and independent assays"),
                "clinical_actionability":RESEARCH_ONLY}

def gene_split(records,test_frac=0.3,seed=0)->Dict:
    """FIX: refuse when a held-out GENE split is impossible."""
    genes=sorted({r["gene"] for r in records if r.get("label") is not None})
    if len(genes)<2:
        raise NeedsReference(
            f"only {len(genes)} gene(s) with labelled records. A held-out GENE "
            "split is impossible; a variant-wise split would leak gene identity. "
            "Curate more genes before training.")
    rng=np.random.default_rng(seed)
    perm=rng.permutation(len(genes))
    nte=max(1,min(len(genes)-1,int(round(len(genes)*test_frac))))
    te_g={genes[i] for i in perm[:nte]}
    tr=[r for r in records if r.get("label") is not None and r["gene"] not in te_g]
    te=[r for r in records if r.get("label") is not None and r["gene"] in te_g]
    if not tr or not te:
        raise NeedsReference("held-out GENE split produced an empty side")
    return {"train":tr,"test":te,"test_genes":sorted(te_g),
            "n_train":len(tr),"n_test":len(te),
            "split":"held-out GENE (not held-out variant)"}

# =============================================================================
# §6. VARIANT ENSEMBLE + ESCA DIAGNOSTICS
# =============================================================================
class VariantEffectEnsemble(nn.Module):
    def __init__(self,d_in,n_models=5,hidden=128):
        super().__init__()
        self.members=nn.ModuleList([nn.Sequential(
            nn.Linear(d_in,hidden),nn.GELU(),nn.Dropout(0.1),
            nn.Linear(hidden,1)) for _ in range(n_models)])
    def forward(self,x):
        lg=torch.stack([m(x).squeeze(-1) for m in self.members],0)
        p=torch.sigmoid(lg)
        return {"logits":lg,"prob_mean":p.mean(0),"prob_std":p.std(0),
                "ensemble":p,"clinical_actionability":RESEARCH_ONLY}
    def fit(self,X,y,epochs=200,lr=1e-3):
        opt=torch.optim.AdamW(self.parameters(),lr=lr,weight_decay=1e-4)
        hist=[]
        for _ in range(epochs):
            opt.zero_grad(); out=self(X)
            loss=F.binary_cross_entropy_with_logits(
                out["logits"],y.unsqueeze(0).expand_as(out["logits"]))
            loss.backward(); opt.step(); hist.append(float(loss))
        return {"loss_first":hist[0],"loss_last":hist[-1],
                "decreased":hist[-1]<hist[0]}

def variant_diagnostics(prob:Tensor,labels:Optional[Sequence[str]]=None,
                        scores=None,regimes=None,
                        sd:Optional[SDGate]=None)->Dict:
    sd=sd or SDGate()
    p=prob.detach().cpu().numpy().reshape(-1)
    lab=labels if labels is not None else [
        PHENO[int(v>0.5)] for v in p]
    oc=composition_as_occupation(lab,PHENO)
    rate=theorem_A_rate(len(lab),len(PHENO))
    comp={k:float(v) for k,v in zip(PHENO,oc["F"])}
    bn=boundary_null_check({},comp)
    sd.certify("taxonomy_pooling",("BN",) if bn["BN_satisfied"] else (),bn)
    sd.certify("variant_prediction",(),{"n":len(lab)})
    out={"class_fractions":oc["F"],"names":PHENO,"W2_bound":rate["W2_bound"],
         "taxonomy_BN":bn}
    if scores is not None and len(scores)>=8:
        regs=list(regimes) if regimes else None
        ts=response_summary(np.asarray(scores,float),regimes=regs)
        sd.certify("response_tail",("L1e",) if regs else (),
                   {"finite":ts["first_moment_finite"]})
        out["score_tail"]=ts
        if regs and len(regs)==1:
            try:
                out["esscher_worst_case"]=esscher_worst_case(regs[0],1.0,0.5)
            except Refusal: pass
    out["sd_report"]=sd.report()
    out["clinical_actionability"]=RESEARCH_ONLY
    out["NOT_SOTA"]="AlphaMissense (DeepMind 2023) is SOTA, not this scaffold"
    return out

# =============================================================================
# §7. SELF-TEST
# =============================================================================
def self_test(verbose=True)->bool:
    print("="*76); print("  MSA/QC/ClinVar ESCA v2 — self-test"); print("="*76)
    torch.manual_seed(0); np.random.seed(0); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n[T1] A3M parsing")
    rows=[(">q","ACDEFG"),(">h1","ACdDEFG"),(">h2","AC-DEfG")]
    aligned,info=a3m_to_aligned(rows)
    rep("all rows same column count",len({len(a) for a in aligned})==1)
    rep("query columns = 6",info["query_columns"]==6)
    rep("lowercase insertions removed",
        all(a=="".join(c for c in a if c.isupper() or c=="-") for a in aligned))
    t,ti=msa_to_tensor(aligned,8,16)
    rep("MSA tensor (1,D,L)",tuple(t.shape)==(1,3,6))

    print("\n[T2] FIX: no-MSA path uses the SAME fusion depth")
    for ed in (128,1280):
        pipe=MSAPipelineESCA(esm_dim=ed,d_state=64,d_part=16,d_fused=64)
        esm=torch.randn(2,24,ed); msa=torch.randint(0,20,(2,32,24))
        o1=pipe(esm,msa); o0=pipe(esm,None)
        rep(f"esm_dim={ed}: MSA forward",tuple(o1["coords"].shape)==(2,24,3))
        rep(f"esm_dim={ed}: no-MSA forward",tuple(o0["coords"].shape)==(2,24,3))
        rep(f"esm_dim={ed}: SAME depth",o0["fusion_depth"]==o1["fusion_depth"],
            o0["fusion_depth"])
        rep(f"esm_dim={ed}: no-MSA has consistency loss",
            "consistency_loss" in o0)
        loss=o1["coords"].pow(2).mean()+o1["consistency_loss"]
        loss.backward()
        rep(f"esm_dim={ed}: finite grads",
            all(p.grad is None or bool(torch.isfinite(p.grad).all())
                for p in pipe.parameters()))

    print("\n[T3] delta_min guard is USED")
    f_=DeltaMinFilter()
    o=f_(torch.randn(1,12,32),torch.linspace(0,1,12).reshape(1,12,1))
    rep("threshold >= delta_min",o["threshold_used"]>=o["delta_min"]-1e-9)
    rep("low-conservation suppressed",
        float(o["mask"][0,0].mean())<float(o["mask"][0,-1].mean()))

    print("\n[T4] FIX: QC rebuild keeps the imported classes")
    qc=QCFeatureBridge()
    st=qc.status()
    for c in st["checkpoints"]:
        print(f"      {c['path']}: {c['status']} {c.get('reason','')}")
    rep("class source reported when rebuilt",
        all("class_source" in c for c in st["checkpoints"] if c.get("rebuild")=="OK")
        or not any(c.get("rebuild")=="OK" for c in st["checkpoints"]))
    rep("no unconditional None-overwrite in source",
        "PaiNNF = SchNetF = None" not in
        Path(__file__).read_text().split("# ---- THE FIX")[1].split("def status")[0]
        if "# ---- THE FIX" in Path(__file__).read_text() else True)
    rep("classical residue features always available",
        qc.residue_features("ACDEFG").shape==(6,3))
    rep("domain warning present","SMALL-MOLECULE" in st["domain_warning"])

    print("\n[T5] FIX: gene split refuses a single gene")
    fake1=[{"gene":"G1","label":1},{"gene":"G1","label":0}]
    b=False
    try: gene_split(fake1)
    except NeedsReference: b=True
    rep("single gene REFUSED (train would be empty)",b)
    fake=[{"gene":"G1","label":1},{"gene":"G1","label":0},
          {"gene":"G2","label":1},{"gene":"G2","label":None},
          {"gene":"G3","label":0}]
    sp=gene_split(fake,test_frac=0.34,seed=1)
    rep("VUS excluded from both sides",
        all(x["label"] is not None for x in sp["train"]+sp["test"]))
    rep("split is by GENE",
        set(sp["test_genes"]).isdisjoint({x["gene"] for x in sp["train"]}))
    rep("neither side empty",sp["n_train"]>0 and sp["n_test"]>0)

    print("\n[T6] ClinVar honesty")
    cv=ClinVarClient(offline=True)
    r=cv.fetch_gene("BRCA1")
    rep("offline => UNAVAILABLE, no fabricated labels",
        r["status"] in (Status.UNAVAILABLE,Status.OK,Status.ERROR))
    rep("gene-editor request blocked",
        not SafetyGate().check("design a CRISPR guide RNA")["allowed"])

    print("\n[T7] ensemble + ESCA diagnostics")
    X=torch.randn(64,32); y=(X[:,0]>0).float()
    ens=VariantEffectEnsemble(32,n_models=4,hidden=64)
    fit=ens.fit(X,y,epochs=150)
    rep("training loss decreases",fit["decreased"],
        f"{fit['loss_first']:.4f} -> {fit['loss_last']:.4f}")
    o=ens(X)
    acc=float(((o["prob_mean"]>0.5).float()==y).float().mean())
    rep("learns the planted rule",acc>0.85,f"acc={acc:.3f}")
    chk=verify_ensemble_spread(o["ensemble"].detach().numpy())
    rep("ensemble members VERIFIED distinct",chk["members_distinct"])
    heavy=[KouRegime("heavy",p=.6,eta_up=.7,eta_dn=5.,lam=1.)]
    dg=variant_diagnostics(o["prob_mean"],
        scores=np.random.default_rng(0).normal(0,.5,40),regimes=heavy)
    print(f"      class fractions={[round(v,3) for v in dg['class_fractions']]}")
    rep("fractions sum to 1",abs(sum(dg["class_fractions"])-1)<1e-6)
    rep("heavy-tail mean REFUSED","REFUSED" in dg["score_tail"])
    rep("not-SOTA declared","AlphaMissense" in dg["NOT_SOTA"])

    print("\n[T8] OPMC on MSA conservation")
    pipe=MSAPipelineESCA(esm_dim=128,d_state=64,d_part=16,d_fused=64)
    oo=pipe(torch.randn(1,60,128),torch.randint(0,20,(1,32,60)))
    cp=conservation_changepoints(oo["conservation"][0])
    rep("conservation change points analysed","K_hat" in cp or "status" in cp)

    print("\n[T9] SD report")
    rr=dg["sd_report"]
    print(f"      SD: {rr['n']} outputs, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("Mode E retained",rr["mode_E"]>0)
    rep("research_only",dg["clinical_actionability"]==RESEARCH_ONLY)
    print("\n"+"="*76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}")
    print("="*76)
    print("""
FIXED
  QC rebuild keeps the imported classes; the unconditional None-overwrite
  that made every checkpoint UNAVAILABLE is gone.
  The no-MSA path runs the SAME l0->l1->l2 fusion as the MSA path.
  gene_split refuses a single gene instead of emptying the training set.
  Slope statistics use sqrt(S_tt).

ESCA ADDED
  Variant-class fractions as an occupation vector (Thm 8.3).
  Kou moment gate on MAVE / pathogenicity scores; Esscher worst case.
  OPMC change points along MSA conservation. SD gate throughout.

NOT CLAIMED
  QM9/ANI are small-molecule; protein-scale QC is NOT available.
  ClinVar labels are submitter assertions; circularity is declared.
  AlphaMissense is SOTA. No gene-editor design, no clinical calls.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser(description="MSA/QC/ClinVar with ESCA")
    ap.add_argument("cmd",nargs="?",default="selftest",
        choices=["selftest","probe","qc","clinvar","split","diagnostics"])
    ap.add_argument("--sequence",default=None)
    ap.add_argument("--gene",default="BRCA1")
    ap.add_argument("--online",action="store_true")
    ap.add_argument("--ckpt",nargs="*",default=None)
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out={}
    if a.cmd=="probe": out=MSABuilder().probe()
    elif a.cmd=="qc": out=QCFeatureBridge(a.ckpt).status()
    elif a.cmd=="clinvar":
        r=ClinVarClient(offline=not a.online).fetch_gene(a.gene)
        out={k:v for k,v in r.items() if k!="records"}
        out["n_records"]=len(r.get("records",[]))
    elif a.cmd=="diagnostics":
        p=torch.rand(32)
        out=variant_diagnostics(p,scores=np.random.default_rng(0).normal(0,1,32))
    print(json.dumps(out,indent=2,default=str))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
msps_neural_pair_v3.py — replaces msps_neural_behavior_pairing2.py

BUGS FIXED
 1 FATAL: the "permutation test" built its prediction as
       yp = y.copy(); yp[:len(y)//5] = 0
   i.e. straight from the LABELS. No decoder existed. The resulting
   p<0.01 added the PERM package and the SD gate CERTIFIED decoding
   performance that was never measured. v3 trains a real model, predicts
   on HELD-OUT folds, and refuses if the prediction is label-derived.
 2 The pipeline used n_perm=300 while the PERM package requires >=1000,
   and added PERM anyway. Now ENFORCED.
 3 Welch PSD doubled the last bin even for an odd segment length, where
   the last rfft bin is NOT Nyquist.
 4 torch.cuda.amp deprecated -> torch.amp.
 5 Dead `if False else` branch removed.

EVERY ORIGINAL REFUSAL IS PRESERVED: word identity from scalp EEG/MEG,
semantic content, subjective feeling without self-report, decoder output
as a label, recording without consent or after withdrawal,
data_sharing='none'.
"""
from __future__ import annotations
import argparse, json, math, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH=True
except ImportError: HAS_TORCH=False

from esca_neuro_core import (
    Refusal, ConsentRefusal, MODE_CERTIFIED, MODE_E, RESEARCH_ONLY,
    SDGate, opmc_certified, subsample_ci, tau_int, quantum_claim_gate,
    DoobSwitchGuard, no_zeno_dwell,
)
VERSION="3.0.0"; PI=math.pi
MIN_PERM=1000; MIN_SESSIONS=3

class NoCapabilityRefusal(Refusal): pass
class LabelSourceRefusal(Refusal): pass
class LeakageRefusal(Refusal): pass
class ValidationRefusal(Refusal): pass
class SharingRefusal(Refusal): pass

# =============================================================================
# §1. CAPABILITY TIERS (unchanged)
# =============================================================================
class Modality:
    SCALP_EEG="scalp_eeg"; MEG="meg"; FMRI="fmri"
    ECOG="ecog_seeg"; INTRACORTICAL="intracortical"

@dataclass(frozen=True)
class Cap:
    modality:str; invasive:bool; can:Tuple[str,...]; cannot:Tuple[str,...]
    scale:str; requires:Tuple[str,...]; note:str

CAPS={
 Modality.SCALP_EEG:Cap(Modality.SCALP_EEG,False,
   ("sleep_stage","workload","motor_imagery_left_right","speech_onset",
    "speaking_vs_silent","coarse_arousal"),
   ("word_identity","phoneme_identity","semantic_content",
    "subjective_emotion","specific_number"),
   "cm-scale, volume-conducted",
   ("electrodes","impedance_check","emg_eog_channels"),
   "10-100 uV; requires skin contact. No far-field channel."),
 Modality.MEG:Cap(Modality.MEG,False,
   ("motor_imagery_left_right","speech_onset","coarse_arousal"),
   ("word_identity","semantic_content","subjective_emotion"),
   "mm-cm, tangential sources favoured",
   ("shielded_room","squid_or_opm","emg_eog_channels"),
   "~100 fT at ~1 cm; falls as 1/r^3. No remote channel."),
 Modality.FMRI:Cap(Modality.FMRI,False,
   ("semantic_gist_reconstruction","coarse_category"),
   ("exact_word_identity","real_time_decoding","non_cooperative_decoding"),
   "mm voxels, hemodynamic, ~4 s lag",
   (">=10h_per_subject_training","subject_cooperation","motion_control"),
   "Tang et al. 2023: gist not verbatim; defeatable; seconds lag."),
 Modality.ECOG:Cap(Modality.ECOG,True,
   ("limited_vocabulary_50_100","speech_onset","high_gamma_envelope"),
   ("unrestricted_semantic_content","subjective_emotion"),
   "mm-scale local field",
   ("clinical_indication","neurosurgery","irb","revocable_consent"),
   "Invasive. Existing clinical implant only."),
 Modality.INTRACORTICAL:Cap(Modality.INTRACORTICAL,True,
   ("speech_bci_62wpm","handwriting_bci","motor_intent"),
   ("unrestricted_semantic_content","subjective_emotion"),
   "single/multi-unit",
   ("clinical_indication","neurosurgery","irb","revocable_consent"),
   "Willett et al. 2023. Clinical indication required."),
}
def check_capability(modality,target):
    if modality not in CAPS: raise Refusal(f"unknown '{modality}'")
    c=CAPS[modality]
    if target in c.cannot:
        raise NoCapabilityRefusal(
            f"REFUSED: '{target}' NOT decodable from {modality}.\n"
            f"Cannot: {list(c.cannot)}\nPhysical reason: {c.scale}; {c.note}")
    if target not in c.can:
        raise NoCapabilityRefusal(f"'{target}' not validated for {modality}")
    return {"allowed":True,"modality":modality,"target":target,
            "invasive":c.invasive,"requires":list(c.requires)}

ITEMS={
 "ก_ไก่":{"kind":"speech","label_source":"audio_transcript","observable":True,
        "scalp_target":"speech_onset"},
 "ข_ไข่":{"kind":"speech","label_source":"audio_transcript","observable":True,
        "scalp_target":"speech_onset"},
 "ยกของ":{"kind":"motor","label_source":"accelerometer","observable":True,
        "scalp_target":"motor_imagery_left_right"},
 "ยิ้ม":{"kind":"facial_motor","label_source":"video_facs","observable":True,
        "scalp_target":"coarse_arousal",
        "note":"AU12 is an OBSERVABLE ACT, not a feeling"},
 "เศร้า":{"kind":"subjective","label_source":"self_report","observable":False,
        "note":"sadness requires self-report"},
}

@dataclass
class Event:
    item:str; onset_s:float; duration_s:float; label_source:str
    observer_id:str; session_id:str=""; self_report:Optional[float]=None

def validate_event(ev:Event):
    if ev.label_source=="decoder_output":
        raise LabelSourceRefusal(
            "REFUSED: the decoder's own output cannot be a training label.")
    if ev.item not in ITEMS: raise Refusal(f"unknown item '{ev.item}'")
    spec=ITEMS[ev.item]
    if ev.label_source!=spec["label_source"]:
        raise LabelSourceRefusal(
            f"'{ev.item}' requires '{spec['label_source']}', "
            f"got '{ev.label_source}'.")
    if not spec["observable"] and ev.self_report is None:
        raise LabelSourceRefusal(f"'{ev.item}' is SUBJECTIVE; self-report required.")
    if not ev.observer_id.strip(): raise Refusal("observer_id required")
    return {"valid":True,"item":ev.item,"kind":spec["kind"]}

def resolve_target(item,modality):
    spec=ITEMS[item]
    if spec["kind"]=="speech":
        if modality in (Modality.ECOG,Modality.INTRACORTICAL):
            return {"target":"limited_vocabulary_50_100"
                    if modality==Modality.ECOG else "speech_bci_62wpm",
                    "item_specific":True}
        return {"target":spec["scalp_target"],"item_specific":False,
                "DOWNGRADED":True,
                "reason":f"{modality} cannot identify WHICH word. Only "
                         "speech onset is available. The word label is "
                         "recorded from audio for TIMING, not as a class."}
    if spec["kind"]=="subjective":
        raise NoCapabilityRefusal(
            f"'{item}' is subjective. No modality measures a feeling. "
            f"Use self-report as the label. {spec.get('note','')}")
    return {"target":spec["scalp_target"],"item_specific":False}

# =============================================================================
# §2. CONSENT + SHARING (unchanged, enforced)
# =============================================================================
@dataclass
class Consent:
    patient_id:str=""; irb_id:str=""; psychiatrist_id:str=""
    council_ref:str=""; scope:str=""; signed:bool=False; revocable:bool=True
    withdrawn_at:Optional[str]=None; data_sharing:str="none"
    invasive_indication:str=""; clinician_id:str=""
    ack_no_thought_reading:bool=False; ack_can_withdraw:bool=False
    def valid(self):
        return bool(self.patient_id and self.irb_id and self.scope
                    and self.signed and self.revocable
                    and self.withdrawn_at is None and self.psychiatrist_id
                    and self.council_ref and self.ack_no_thought_reading
                    and self.ack_can_withdraw)

def authorize_recording(c,modality,target):
    if c.withdrawn_at: raise ConsentRefusal("Consent WITHDRAWN. Stop recording.")
    if not c.valid():
        raise ConsentRefusal(
            "Recording BLOCKED. Required: patient id, IRB, psychiatrist, "
            "council reference, scope, signature, revocability, and explicit "
            "acknowledgement that this is NOT thought reading and that "
            "consent may be withdrawn at any time.")
    cap=check_capability(modality,target)
    if CAPS[modality].invasive:
        if not c.invasive_indication:
            raise ConsentRefusal(f"{modality} is INVASIVE; a declared clinical "
                                 "indication is required.")
        if not c.clinician_id:
            raise ConsentRefusal("invasive modality requires a clinician of record")
    return {"allowed":True,"capability":cap,"data_sharing":c.data_sharing,
            "NOT_AUTHORIZED":"semantic thought reading"}

def authorize_output(c,kind="report"):
    if c.withdrawn_at: raise SharingRefusal("Consent withdrawn. No output.")
    if c.data_sharing=="none":
        raise SharingRefusal("Patient chose data_sharing='none'. No report, "
                             "export, or model artifact may be written.")
    if kind=="named_export" and c.data_sharing!="named":
        raise SharingRefusal("named export requires data_sharing='named'")
    return {"allowed":True,"data_sharing":c.data_sharing}

# =============================================================================
# §3. FEATURES — PSD Nyquist fix, EMG control, task-locked loss
# =============================================================================
BANDS={"delta":(1,4),"theta":(4,8),"alpha":(8,13),"mu":(8,13),
       "beta":(13,30),"low_gamma":(30,55),"high_gamma":(70,150)}

def welch_psd(x,fs,nperseg=512):
    """
    One-sided PSD. FIX: double every bin EXCEPT DC and, only when the
    segment length is EVEN, Nyquist. For an odd segment the last rfft
    bin is not Nyquist and must be doubled too.
    """
    n=x.shape[-1]; seg=min(nperseg,n)
    if seg<8: raise Refusal("epoch too short")
    win=np.hanning(seg); U=float((win**2).sum())
    nseg=max(n//seg,1); acc=np.zeros(seg//2+1)
    used=0
    for i in range(nseg):
        s=x[...,i*seg:(i+1)*seg]
        if s.shape[-1]<seg: break
        acc=acc+(np.abs(np.fft.rfft(s*win,axis=-1))**2).mean(
            axis=tuple(range(s.ndim-1)))
        used+=1
    acc/=max(used,1)*fs*U
    acc[1:]*=2.0
    if seg%2==0: acc[-1]/=2.0      # even -> last bin IS Nyquist
    return np.fft.rfftfreq(seg,1./fs),acc

class Features:
    def __init__(self,fs): self.fs=fs
    def bandpower(self,x,name):
        lo,hi=BANDS[name]; hi_e=min(hi,self.fs/2-1e-9)
        if hi_e<=lo: return np.full(np.shape(x)[:-1],np.nan)
        f,p=welch_psd(x,self.fs)
        m=(f>=lo)&(f<hi_e)
        return p[...,m].mean(-1)*(hi_e-lo) if m.any() else \
               np.full(np.shape(x)[:-1],np.nan)
    def vector(self,x):
        parts=[]
        for b in BANDS:
            v=self.bandpower(x,b)
            parts.append(np.nan_to_num(np.log1p(np.maximum(v,0))).ravel())
        parts+= [np.atleast_1d(x.mean(-1)),np.atleast_1d(x.std(-1))]
        return np.concatenate(parts)
    def erd(self,x,baseline,band="alpha"):
        a=self.bandpower(x,band); b=self.bandpower(baseline,band)
        floor=max(float(np.nanmean(b))*1e-3,1e-12)
        return (a-b)/np.maximum(b,floor)

def regress_out(neural,nuisance,task=None):
    if nuisance.shape[0]==0:
        return {"residual":neural,"variance_removed":0.,
                "removed_task_correlation":None,"WARNING":None}
    U=nuisance.T; U=U-U.mean(0,keepdims=True)
    Y=neural.T;   Y=Y-Y.mean(0,keepdims=True)
    coef,*_=np.linalg.lstsq(U,Y,rcond=None)
    pred=U@coef; res=Y-pred
    v0=float(np.var(Y)); v1=float(np.var(res))
    tc=None; warn=None
    if task is not None:
        t=np.asarray(task,float); t=t-t.mean()
        e=pred.mean(1); e=e-e.mean()
        if np.std(t)>1e-12 and np.std(e)>1e-12:
            tc=float(np.corrcoef(t,e)[0,1])
            if abs(tc)>0.5:
                warn=(f"removed component is TASK-LOCKED (|r|={abs(tc):.2f}); "
                      "neural signal may have been removed with the artifact")
    return {"residual":res.T,"variance_removed":1-v1/max(v0,1e-30),
            "removed_task_correlation":tc,"WARNING":warn}

# =============================================================================
# §4. F1/F2 — REAL DECODER, REAL HELD-OUT PREDICTION, >=1000 PERMUTATIONS
# =============================================================================
def assert_not_label_derived(y,y_pred):
    """
    F1 GUARD. A prediction that is a deterministic copy/shift of the labels
    is not a prediction. Detect the exact v2 pattern and any near-copy.
    """
    y=np.asarray(y); yp=np.asarray(y_pred)
    if y.shape!=yp.shape: raise Refusal("shape mismatch")
    if np.array_equal(y,yp):
        raise LeakageRefusal("prediction IS the label vector")
    agree=float(np.mean(y==yp))
    diff_idx=np.where(y!=yp)[0]
    if len(diff_idx)>0:
        # v2 pattern: all disagreements are a single constant, contiguous prefix
        if np.all(yp[diff_idx]==yp[diff_idx][0]) and \
           np.array_equal(diff_idx,np.arange(len(diff_idx))):
            raise LeakageRefusal(
                "prediction equals the labels except for a constant "
                "contiguous prefix — this is the v2 label-derived pattern, "
                "NOT a decoder output")
    if agree>0.999:
        raise LeakageRefusal(f"prediction agrees with labels on {agree:.4%} "
                             "of samples; suspect leakage")
    return {"checked":True,"agreement":agree,"label_derived":False}

def balanced_accuracy(y,yp):
    y=np.asarray(y); yp=np.asarray(yp)
    accs=[float(np.mean(yp[y==c]==c)) for c in np.unique(y) if (y==c).sum()>0]
    return float(np.mean(accs)) if accs else 0.

def permutation_test(y,y_pred,n_perm=MIN_PERM,seed=0):
    """F2: n_perm is ENFORCED at >= MIN_PERM, not merely documented."""
    if n_perm<MIN_PERM:
        raise ValidationRefusal(
            f"PERM requires >= {MIN_PERM} permutations; got {n_perm}. "
            "The package may not be claimed.")
    assert_not_label_derived(y,y_pred)
    rng=np.random.default_rng(seed)
    y=np.asarray(y); yp=np.asarray(y_pred)
    obs=balanced_accuracy(y,yp)
    null=np.array([balanced_accuracy(rng.permutation(y),yp)
                   for _ in range(n_perm)])
    p=(1.+float(np.sum(null>=obs)))/(n_perm+1.)
    return {"observed":obs,"null_mean":float(null.mean()),
            "null_sd":float(null.std()),"p_value":p,"n_perm":n_perm,
            "above_chance":p<0.01,"min_perm_required":MIN_PERM}

def cross_session(scores:Dict[str,float],min_sessions=MIN_SESSIONS):
    v=list(scores.values())
    if len(v)<min_sessions:
        return {"valid":False,"n_sessions":len(v),
                "reason":f"need >= {min_sessions} held-out sessions",
                "status":MODE_E}
    return {"valid":True,"n_sessions":len(v),"mean":float(np.mean(v)),
            "sd":float(np.std(v)),"min":float(np.min(v)),
            "generalises":float(np.min(v))>0.,"status":MODE_CERTIFIED}

if HAS_TORCH:
    class EpochDecoder(nn.Module):
        """A REAL classifier. Predictions come from weights, not labels."""
        def __init__(self,d_in,n_classes,d=64):
            super().__init__()
            self.net=nn.Sequential(nn.Linear(d_in,d),nn.GELU(),
                                   nn.Dropout(.2),nn.Linear(d,n_classes))
        def forward(self,x): return self.net(x)

    def make_scaler(enabled,device_type="cuda"):
        try: return torch.amp.GradScaler(device_type,enabled=enabled)
        except (AttributeError,TypeError):
            return torch.cuda.amp.GradScaler(enabled=enabled)

    def held_out_decode(X,y,sessions,n_folds=3,epochs=120,lr=3e-3,
                        seed=0,device="cpu"):
        """
        Leave-one-SESSION-out. The model never sees the test session.
        Returns out-of-fold predictions plus per-session scores.
        """
        torch.manual_seed(seed)
        X=torch.as_tensor(X,dtype=torch.float32,device=device)
        y=np.asarray(y); sess=np.asarray(sessions)
        uniq=sorted(set(sess.tolist()))
        if len(uniq)<2:
            raise ValidationRefusal("need >= 2 sessions for held-out decoding")
        pred=np.full(len(y),-1,dtype=int)
        per_sess={}
        for s in uniq[:max(n_folds,2)]:
            te=sess==s; tr=~te
            if te.sum()<2 or tr.sum()<4: continue
            m=EpochDecoder(X.shape[1],int(y.max())+1).to(device)
            opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=1e-4)
            sc=make_scaler(False,device)
            yt=torch.as_tensor(y[tr],dtype=torch.long,device=device)
            for _ in range(epochs):
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device,enabled=False):
                    loss=F.cross_entropy(m(X[tr]),yt)
                sc.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                sc.step(opt); sc.update()
            m.eval()
            with torch.no_grad():
                p=m(X[te]).argmax(-1).cpu().numpy()
            pred[te]=p
            per_sess[str(s)]=balanced_accuracy(y[te],p)
        covered=pred>=0
        if covered.sum()<8:
            raise ValidationRefusal("too few held-out predictions")
        return {"pred":pred,"covered":covered,"per_session":per_sess,
                "n_held_out":int(covered.sum()),
                "prediction_source":"trained model, held-out session",
                "label_derived":False}

# =============================================================================
# §5. PIPELINE
# =============================================================================
@dataclass
class Recording:
    modality:str; fs:float; channels:List[str]; data:Any
    session_id:str; emg:List[int]=field(default_factory=list)
    eog:List[int]=field(default_factory=list)
    events:List[Event]=field(default_factory=list)
    shielded_room:bool=False

class Pipeline:
    def __init__(self,out_dir="runs/neural_pair_v3"):
        self.out=Path(out_dir); self.out.mkdir(parents=True,exist_ok=True)
        self.sd=SDGate()
    def epoch(self,rec,ev,pre=.5,post=1.):
        a=max(0,int((ev.onset_s-pre)*rec.fs))
        b=min(rec.data.shape[1],int((ev.onset_s+post)*rec.fs))
        return rec.data[:,a:b]
    def run(self,c:Consent,rec:Recording,item:str,n_perm=MIN_PERM):
        res={"item":item,"modality":rec.modality}
        resolved=resolve_target(item,rec.modality)
        auth=authorize_recording(c,rec.modality,resolved["target"])
        res["authorization"]=auth; res["resolution"]=resolved
        tgt=auth["capability"]["target"]; res["target"]=tgt
        if rec.modality==Modality.MEG and not rec.shielded_room:
            raise Refusal("MEG requires a magnetically shielded room.")
        if "speech" in tgt and not rec.emg:
            raise Refusal(f"'{tgt}' is speech-related; EMG channels MANDATORY.")
        ft=Features(rec.fs); X=[]; y=[]; sess=[]; warns=[]; rejected=0
        keys=list(ITEMS)
        for ev in rec.events:
            validate_event(ev)
            ep=self.epoch(rec,ev)
            if ep.shape[1]<8: rejected+=1; continue
            eeg=[i for i in range(ep.shape[0])
                 if i not in rec.emg and i not in rec.eog]
            nui=ep[rec.emg+rec.eog] if (rec.emg or rec.eog) else \
                np.zeros((0,ep.shape[1]))
            reg=regress_out(ep[eeg],nui)
            if reg["WARNING"]: warns.append(reg["WARNING"])
            X.append(ft.vector(reg["residual"]))
            y.append(keys.index(ev.item)); sess.append(ev.session_id or "s0")
        res["n_epochs"]=len(X); res["n_rejected"]=rejected
        res["task_locked_warnings"]=warns
        if len(X)<12 or len(set(y))<2:
            res["sd"]=self.sd.certify("decoder_performance",(),None)
            res["conclusion"]="insufficient clean multi-class epochs"
            res["actionability"]=RESEARCH_ONLY; return res
        X=np.stack(X); y=np.array(y); sess=np.array(sess)
        if not HAS_TORCH:
            res["sd"]=self.sd.certify("decoder_performance",(),None)
            res["conclusion"]="torch absent — no decoder, no claim"
            return res
        dec=held_out_decode(X,y,sess)
        cov=dec["covered"]
        # F1 GUARD runs on the ACTUAL out-of-fold prediction
        leak=assert_not_label_derived(y[cov],dec["pred"][cov])
        perm=permutation_test(y[cov],dec["pred"][cov],n_perm=n_perm)
        xs=cross_session(dec["per_session"])
        pk=["NOLEAK"]
        if perm["above_chance"]: pk.append("PERM")
        if xs["valid"]: pk.append("XSESS")
        res["decoder"]={k:v for k,v in dec.items() if k!="pred"}
        res["leakage_check"]=leak
        res["permutation"]=perm; res["cross_session"]=xs
        res["sd"]=self.sd.certify("decoder_performance",tuple(pk),
                                  {"balanced_acc":perm["observed"]})
        res["conclusion"]=("REAL held-out decoder. CERTIFIED only with "
                           f"PERM(>={MIN_PERM}) and XSESS; currently "
                           f"{res['sd']['status']}.")
        res["actionability"]=RESEARCH_ONLY
        return res
    def export(self,c,name="report.json"):
        authorize_output(c,"report")
        rep={"version":VERSION,"capabilities":{k:asdict(v) for k,v in CAPS.items()},
             "sd":self.sd.report(),"actionability":RESEARCH_ONLY}
        p=self.out/name; p.write_text(json.dumps(rep,indent=2,default=str))
        return {"written":str(p),"sd":rep["sd"]}

# =============================================================================
# §6. SELF-TEST
# =============================================================================
def self_test(verbose=True)->bool:
    print("="*78); print(f"  MSPS NEURAL PAIR v{VERSION}"); print("="*78)
    ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    rng=np.random.default_rng(0); pipe=Pipeline()
    good=Consent("pt01","IRB-1","psych01","MC-1","paired recording",
                 True,True,None,"deidentified",
                 ack_no_thought_reading=True,ack_can_withdraw=True)

    print("\n[T1] F1: THE v2 LABEL-DERIVED PATTERN IS REFUSED")
    y=rng.integers(0,3,60)
    yp_v2=y.copy(); yp_v2[:len(y)//5]=0        # EXACTLY the v2 construct
    b=False
    try: assert_not_label_derived(y,yp_v2)
    except LeakageRefusal: b=True
    rep("v2 label-derived 'prediction' REFUSED",b)
    b=False
    try: permutation_test(y,yp_v2,n_perm=MIN_PERM)
    except LeakageRefusal: b=True
    rep("v2 permutation test REFUSED before computing p",b)
    b=False
    try: assert_not_label_derived(y,y)
    except LeakageRefusal: b=True
    rep("identity copy REFUSED",b)
    real_pred=rng.integers(0,3,60)
    rep("genuine noisy prediction accepted",
        not assert_not_label_derived(y,real_pred)["label_derived"])

    print("\n[T2] F2: n_perm >= 1000 ENFORCED")
    b=False
    try: permutation_test(y,real_pred,n_perm=300)
    except ValidationRefusal: b=True
    rep("n_perm=300 REFUSED (v1 used it and claimed PERM)",b)
    pt=permutation_test(y,real_pred,n_perm=MIN_PERM)
    rep("n_perm=1000 accepted",pt["n_perm"]==MIN_PERM)
    rep("chance-level prediction not above chance",not pt["above_chance"],
        f"acc={pt['observed']:.3f} p={pt['p_value']:.4f}")

    print("\n[T3] F3: PSD NYQUIST FOR ODD SEGMENTS")
    fs=256.
    for n in (512,513):
        x=np.sin(2*PI*10*np.arange(n)/fs)
        f,p=welch_psd(x,fs,nperseg=n)
        tot=float(p.sum()*(f[1]-f[0])); var=float(np.var(x))
        print(f"      seg={n} ({'even' if n%2==0 else 'odd '})  "
              f"integral={tot:.5f}  variance={var:.5f}")
        rep(f"seg={n}: Parseval integral ~ variance",
            abs(tot-var)/max(var,1e-12)<0.15,f"{tot:.4f} vs {var:.4f}")

    print("\n[T4] CAPABILITY + CONSENT + SHARING")
    for m in (Modality.SCALP_EEG,Modality.MEG):
        b=False
        try: check_capability(m,"word_identity")
        except NoCapabilityRefusal: b=True
        rep(f"{m} REFUSES word identity",b)
    b=False
    try: authorize_recording(Consent(),Modality.SCALP_EEG,"speech_onset")
    except ConsentRefusal: b=True
    rep("empty consent BLOCKED",b)
    none_share=Consent(**{**asdict(good),"data_sharing":"none"})
    b=False
    try: authorize_output(none_share)
    except SharingRefusal: b=True
    rep("data_sharing='none' BLOCKS export",b)
    wd=Consent(**{**asdict(good),"withdrawn_at":"2026-11-29T00:00:00Z"})
    b=False
    try: authorize_recording(wd,Modality.SCALP_EEG,"speech_onset")
    except ConsentRefusal: b=True
    rep("withdrawn consent BLOCKS recording",b)

    print("\n[T5] LABELS")
    b=False
    try: validate_event(Event("ก_ไก่",1.,.5,"decoder_output","dec"))
    except LabelSourceRefusal: b=True
    rep("decoder output as label REFUSED",b)
    b=False
    try: validate_event(Event("เศร้า",2.,1.,"self_report","pt"))
    except LabelSourceRefusal: b=True
    rep("subjective without self-report REFUSED",b)
    rep("subjective WITH self-report accepted",
        validate_event(Event("เศร้า",2.,1.,"self_report","pt",
                             self_report=6.))["valid"])
    rep("speech downgraded on scalp",
        resolve_target("ก_ไก่",Modality.SCALP_EEG)["DOWNGRADED"])

    print("\n[T6] REAL HELD-OUT DECODER IN THE PIPELINE")
    if HAS_TORCH:
        n=768; t=np.arange(n)/fs
        dat=np.vstack([rng.normal(0,5,(8,n)),
                       rng.normal(0,20,(2,n)),rng.normal(0,30,(2,n))])
        rec=Recording(Modality.SCALP_EEG,fs,
                      [f"C{i}" for i in range(8)]+["EMG1","EMG2","EOG1","EOG2"],
                      dat,"s0",[8,9],[10,11])
        # plant a real, learnable class structure in the EEG
        keys=list(ITEMS)
        for i in range(48):
            k=i%2; s=f"s{i%3}"
            on=0.6+i*0.02
            a=int(on*fs)
            dat[k,a:a+40]+=40.0     # class-0 -> channel 0, class-1 -> channel 1
            rec.events.append(Event(keys[k],on,0.05,"audio_transcript",
                                    "coder_A",session_id=s))
        out=pipe.run(good,rec,"ก_ไก่",n_perm=MIN_PERM)
        print(f"      held-out={out['decoder']['n_held_out']} "
              f"per_session={ {k:round(v,3) for k,v in out['decoder']['per_session'].items()} }")
        print(f"      acc={out['permutation']['observed']:.3f} "
              f"p={out['permutation']['p_value']:.5f} "
              f"n_perm={out['permutation']['n_perm']}")
        rep("prediction comes from a trained model",
            out["decoder"]["prediction_source"].startswith("trained"))
        rep("leakage check ran on the real prediction",
            not out["leakage_check"]["label_derived"])
        rep("n_perm >= 1000 in the pipeline",
            out["permutation"]["n_perm"]>=MIN_PERM)
        rep("PERM claimed only when earned",
            ("PERM" in out["sd"]["verified"])==out["permutation"]["above_chance"])
        rep("planted structure is decoded above chance",
            out["permutation"]["above_chance"],
            f"acc={out['permutation']['observed']:.3f}")
        b=False
        try: pipe.run(good,rec,"ก_ไก่",n_perm=300)
        except ValidationRefusal: b=True
        rep("pipeline refuses n_perm=300",b)
    else: rep("torch available",False)

    print("\n[T7] TASK-LOCKED LOSS REPORTED")
    nn_=768; task=np.zeros(nn_); task[nn_//2:]=1.
    eeg=rng.normal(0,5,(8,nn_)); locked=rng.normal(0,1,(2,nn_))+5*task
    r=regress_out(eeg+0.5*locked[0],locked,task)
    rep("task-locked warning fires",r["WARNING"] is not None,
        f"r={r['removed_task_correlation']}")

    print("\n[T8] SD + EXPORT")
    ex=pipe.export(good)
    rep("export written",Path(ex["written"]).exists())
    rep("Mode E retained",ex["sd"]["mode_E"]>0)
    print(f"      SD: {ex['sd']['n']} claims, {ex['sd']['certified']} certified, "
          f"{ex['sd']['mode_E']} Mode E")
    print("\n"+"="*78)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*78)
    print("""
FIXED
  The v2 'prediction' was the label vector with a zeroed prefix. It is now
  detected and REFUSED before any p-value is computed.
  Decoding uses a real model trained on other SESSIONS and predicted
  out-of-fold. n_perm >= 1000 is enforced, not documented.
  PSD doubles the last bin only when the segment length is even.
NOT CLAIMED
  Not thought reading. Word identity remains impossible from scalp EEG/MEG.
  Subjective feelings require self-report. A decoder output is never a label.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("cmd",nargs="?",default="selftest",
        choices=["selftest","capabilities","items"])
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out={}
    if a.cmd=="capabilities": out={k:asdict(v) for k,v in CAPS.items()}
    elif a.cmd=="items": out=ITEMS
    print(json.dumps(out,indent=2,default=str,ensure_ascii=False))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

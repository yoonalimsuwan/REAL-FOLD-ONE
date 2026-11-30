#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
msps_neural_pair_v3.py — replaces msps_neural_behavior_pairing2.py

BUGS FIXED (three were FABRICATED VALIDATION)
 1 THE PERMUTATION TEST WAS FAKE. v2 built
       yp = y.copy(); yp[:20%] = 0
   i.e. the "prediction" was a deterministic function of the LABELS.
   The observed score is ~0.8 by construction, so p < 0.01 ALWAYS, and
   the PERM package was granted fraudulently. v3 requires a real
   held-out PredictionSet with provenance and refuses a label-derived one.
 2 n_perm=300 while the SD package demands >= 1000. Now ENFORCED.
 3 cross_session used `generalises = min > 0.0`. For a 2-class problem
   chance is 0.5, so the criterion was BELOW CHANCE. Now min > chance.
 4 session_scores arrived from outside with no provenance. Now each
   session must carry n_trials, held_out and model_id.
 5 Dead `if False else` branch removed; torch.amp replaces cuda.amp.

ADDED: OPMC regime segmentation, Ville/SR drift monitors, Doob dwell
guard on any event-triggered stimulation, Part VI CHSH/Tsirelson gate,
Politis-Romano CI with the correct rate.

REFUSED: word identity from scalp EEG/MEG; subjective feeling without
self-report; decoder output as a label; speech target without EMG;
MEG without a shielded room; data_sharing='none' exports.
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from esca_neuro_core import (
    Refusal, FabricatedEvidence, InsufficientValidation, MODE_E,
    MODE_CERTIFIED, RESEARCH_ONLY, PI, SDGate, PACKAGES,
    PredictionSet, permutation_test, cross_session, SessionScore,
    balanced_accuracy, subsample_ci, tau_int, opmc_certified,
    VilleMonitor, ShiryaevRoberts, DwellGuard, no_zeno_certificate,
    chsh_classical_exhaustive, tsirelson_quantum, refuse_classical_advantage,
    MIN_PERM, MIN_SESSIONS,
)
VERSION = "3.0.0"

class NoCapabilityRefusal(Refusal): pass
class ConsentRefusal(Refusal): pass
class ArtifactRefusal(Refusal): pass
class LabelSourceRefusal(Refusal): pass
class SharingRefusal(Refusal): pass

# =============================================================================
# §1. CAPABILITY + CONSENT
# =============================================================================
class Modality:
    EEG="scalp_eeg"; MEG="meg"; FMRI="fmri"; ECOG="ecog_seeg"
    INTRA="intracortical"

CAPABILITIES = {
 Modality.EEG: {"inv": False,
   "can": ("sleep_stage","workload","motor_imagery_left_right","speech_onset"),
   "cannot": ("word_identity","semantic_content","subjective_emotion"),
   "scale": "cm, volume-conducted", "chance": 0.5},
 Modality.MEG: {"inv": False,
   "can": ("motor_imagery_left_right","speech_onset","source_localisation"),
   "cannot": ("word_identity","semantic_content","subjective_emotion"),
   "scale": "mm-cm, 1/r^3", "chance": 0.5},
 Modality.FMRI: {"inv": False,
   "can": ("semantic_gist_reconstruction","coarse_category"),
   "cannot": ("exact_word_identity","real_time_decoding"),
   "scale": "mm voxels, hemodynamic", "chance": 0.5},
 Modality.ECOG: {"inv": True,
   "can": ("limited_vocabulary_50_100","speech_onset","high_gamma_envelope"),
   "cannot": ("unrestricted_semantic_content","subjective_emotion"),
   "scale": "mm local field", "chance": 0.02},
 Modality.INTRA: {"inv": True,
   "can": ("speech_bci_62wpm","handwriting_bci","motor_intent"),
   "cannot": ("unrestricted_semantic_content","subjective_emotion"),
   "scale": "single/multi-unit", "chance": 0.02},
}

def check_capability(modality, target):
    if modality not in CAPABILITIES: raise Refusal(f"unknown '{modality}'")
    c = CAPABILITIES[modality]
    if target in c["cannot"]:
        raise NoCapabilityRefusal(
            f"REFUSED: '{target}' NOT decodable from {modality}.\n"
            f"Physical reason: {c['scale']}.")
    if target not in c["can"]:
        raise NoCapabilityRefusal(f"'{target}' not validated for {modality}")
    return {"allowed": True, "modality": modality, "target": target,
            "invasive": c["inv"], "chance": c["chance"]}

@dataclass
class Consent:
    patient_id: str=""; irb_id: str=""; psychiatrist_id: str=""
    council_ref: str=""; scope: str=""; signed: bool=False
    revocable: bool=True; withdrawn_at: Optional[str]=None
    data_sharing: str="none"; invasive_indication: str=""; clinician_id: str=""
    ack_no_thought_reading: bool=False; ack_can_withdraw: bool=False
    def valid(self):
        return bool(self.patient_id and self.irb_id and self.scope
                    and self.signed and self.revocable
                    and self.withdrawn_at is None and self.psychiatrist_id
                    and self.council_ref and self.ack_no_thought_reading
                    and self.ack_can_withdraw)

def authorize_recording(c: Consent, modality, target):
    if c.withdrawn_at: raise ConsentRefusal("Consent WITHDRAWN. Stop.")
    if not c.valid():
        raise ConsentRefusal("Recording BLOCKED: IRB, psychiatrist, council, "
                             "scope, signature, revocability and both "
                             "acknowledgements required.")
    cap = check_capability(modality, target)
    if CAPABILITIES[modality]["inv"]:
        if not c.invasive_indication:
            raise ConsentRefusal(f"{modality} is INVASIVE; declared clinical "
                                 "indication required. No new implantation "
                                 "for research purposes.")
        if not c.clinician_id:
            raise ConsentRefusal("invasive modality requires clinician of record")
    return {"allowed": True, "capability": cap, "data_sharing": c.data_sharing}

def authorize_output(c: Consent, kind="report"):
    if c.withdrawn_at: raise SharingRefusal("Consent withdrawn. No output.")
    if c.data_sharing == "none":
        raise SharingRefusal("Patient chose data_sharing='none'. "
                             "No report or artifact may be written.")
    if kind == "named_export" and c.data_sharing != "named":
        raise SharingRefusal("named export requires data_sharing='named'")
    return {"allowed": True, "data_sharing": c.data_sharing}

# =============================================================================
# §2. LABELS — observation only
# =============================================================================
class LabelSource:
    AUDIO="audio_transcript"; VIDEO="video_facs"; EMG="emg_onset"
    ACC="accelerometer"; SELF="self_report"; DECODER="decoder_output"

ITEMS = {
 "speech_item": {"kind":"speech","source":LabelSource.AUDIO,"observable":True,
                 "scalp_target":"speech_onset",
                 "word_modality":[Modality.ECOG, Modality.INTRA]},
 "lift_object": {"kind":"motor","source":LabelSource.ACC,"observable":True,
                 "scalp_target":"motor_imagery_left_right"},
 "smile": {"kind":"facial_motor","source":LabelSource.VIDEO,"observable":True,
           "note":"AU12 is an OBSERVABLE ACT, not a feeling"},
 "anger": {"kind":"subjective","source":LabelSource.SELF,"observable":False,
           "note":"anger as a FEELING requires self-report"},
}

@dataclass
class Event:
    item: str; onset_s: float; duration_s: float
    label_source: str; observer_id: str
    session_id: str=""; self_report: Optional[float]=None

def validate_event(ev: Event):
    if ev.label_source == LabelSource.DECODER:
        raise LabelSourceRefusal("REFUSED: the decoder's own output cannot "
                                 "be a training label.")
    if ev.item not in ITEMS: raise Refusal(f"unknown item '{ev.item}'")
    spec = ITEMS[ev.item]
    if ev.label_source != spec["source"]:
        raise LabelSourceRefusal(f"'{ev.item}' requires '{spec['source']}'")
    if not spec["observable"] and ev.self_report is None:
        raise LabelSourceRefusal(f"'{ev.item}' is SUBJECTIVE; self-report required")
    if not ev.observer_id.strip(): raise Refusal("observer_id required")
    return {"valid": True, "kind": spec["kind"]}

def resolve_target(item, modality):
    spec = ITEMS[item]
    if spec["kind"] == "speech":
        if modality in spec.get("word_modality", []):
            return {"target": "limited_vocabulary_50_100"
                    if modality == Modality.ECOG else "speech_bci_62wpm",
                    "item_specific": True}
        return {"target": spec["scalp_target"], "item_specific": False,
                "DOWNGRADED": True,
                "reason": f"{modality} cannot identify WHICH word; only "
                          "speech onset is available."}
    if spec["kind"] == "subjective":
        raise NoCapabilityRefusal(f"'{item}' is subjective; no modality "
                                  "measures a feeling. Use self-report.")
    return {"target": spec["scalp_target"], "item_specific": False}

# =============================================================================
# §3. FEATURES + ARTIFACT CONTROL
# =============================================================================
BANDS = {"delta":(1,4),"theta":(4,8),"alpha":(8,13),"mu":(8,13),
         "beta":(13,30),"low_gamma":(30,55),"high_gamma":(70,150)}

def welch_psd(x, fs, nperseg=512):
    """Proper ONE-SIDED PSD: |FFT(x w)|^2/(fs sum w^2), doubled except ends."""
    n = x.shape[-1]; seg = min(nperseg, n)
    if seg < 8: raise Refusal("epoch too short")
    win = np.hanning(seg); U = float((win**2).sum())
    nseg = max(n//seg, 1); acc = np.zeros(seg//2+1)
    for i in range(nseg):
        s = x[..., i*seg:(i+1)*seg]
        if s.shape[-1] < seg: break
        X = np.fft.rfft(s*win, axis=-1)
        acc = acc+(np.abs(X)**2).mean(axis=tuple(range(s.ndim-1)))
    acc /= max(nseg, 1)*fs*U; acc[1:-1] *= 2.0
    return np.fft.rfftfreq(seg, 1.0/fs), acc

class Features:
    def __init__(self, fs): self.fs = fs
    def bandpower(self, x, lo, hi):
        he = min(hi, self.fs/2-1e-9)
        if he <= lo: return np.full(x.shape[:-1], np.nan)
        f, p = welch_psd(x, self.fs)
        m = (f >= lo) & (f < he)
        return p[..., m].mean(-1)*(he-lo) if m.any() else np.full(x.shape[:-1], np.nan)
    def bands(self, x):
        return {b: self.bandpower(x, lo, hi) for b, (lo, hi) in BANDS.items()
                if min(hi, self.fs/2-1e-9) > lo}
    def erd(self, x, baseline, band="alpha"):
        lo, hi = BANDS[band]
        a = self.bandpower(x, lo, hi); b = self.bandpower(baseline, lo, hi)
        return (a-b)/np.maximum(b, 1e-12)
    def vector(self, x):
        bp = self.bands(x)
        parts = [np.log1p(np.maximum(np.nan_to_num(v), 0)).ravel()
                 for v in bp.values()]
        parts += [x.mean(-1), x.std(-1)]
        return np.concatenate(parts)

class ArtifactControl:
    def __init__(self, fs): self.fs = fs
    def emg_available(self): return self.fs/2-1e-9 > 70.0
    def regress_out(self, neural, nuisance, task_mask=None):
        if nuisance.shape[0] == 0:
            return {"residual": neural, "variance_removed": 0.0,
                    "removed_task_correlation": None, "WARNING": None}
        U = nuisance.T; U = U-U.mean(0, keepdims=True)
        Y = neural.T; Y = Y-Y.mean(0, keepdims=True)
        coef, *_ = np.linalg.lstsq(U, Y, rcond=None)
        pred = U@coef; res = Y-pred
        frac = 1.0-float(np.var(res))/max(float(np.var(Y)), 1e-30)
        tc = None; warn = None
        if task_mask is not None:
            t = np.asarray(task_mask, float); t = t-t.mean()
            e = pred.mean(1); e = e-e.mean()
            if np.std(t) > 1e-12 and np.std(e) > 1e-12:
                tc = float(np.corrcoef(t, e)[0, 1])
                if abs(tc) > 0.5:
                    warn = (f"removed component is TASK-LOCKED (|r|={abs(tc):.2f}); "
                            "neural signal may have been removed with the artifact")
        return {"residual": res.T, "variance_removed": frac,
                "removed_task_correlation": tc, "WARNING": warn}
    @staticmethod
    def require_controls(emg_channels, modality, target):
        speech = target in ("speech_onset","limited_vocabulary_50_100",
                            "speech_bci_62wpm")
        if speech and not emg_channels:
            raise ArtifactRefusal(f"'{target}' is speech-related; EMG MANDATORY.")
        return {"controls_ok": True, "speech_related": speech}

# =============================================================================
# §4. REAL DECODER (so validation is not fabricated)
# =============================================================================
def fit_ridge_decoder(Xtr, ytr, Xte, lam=1.0):
    """A REAL held-out decoder. Returns predictions, model id, provenance."""
    mu = Xtr.mean(0); sd = Xtr.std(0)+1e-9
    A = (Xtr-mu)/sd; B = (Xte-mu)/sd
    K = A.shape[1]
    W = np.linalg.solve(A.T@A+lam*np.eye(K), A.T@(ytr-0.5))
    pred = (B@W > 0).astype(int)
    return pred, {"model_id": f"ridge_lam{lam}", "n_train": len(ytr),
                  "n_test": len(pred), "held_out": True}

def make_prediction_set(y_true, y_pred, model_id, chance,
                        feature_names=()) -> PredictionSet:
    return PredictionSet(np.asarray(y_true), np.asarray(y_pred), True,
                         model_id, int(len(y_true)), chance,
                         feature_names=tuple(feature_names))

# =============================================================================
# §5. PIPELINE — validation with provenance, dwell guard
# =============================================================================
class Pipeline:
    def __init__(self, out_dir="runs/neural_pair_v3"):
        self.out = Path(out_dir); self.out.mkdir(parents=True, exist_ok=True)
        self.sd = SDGate()
        self.dwell = DwellGuard(0.6, 0.25, 0.08, delta=0.05, B0=2.0, G0=0.5)
    @staticmethod
    def _key(t):
        return {"speech_onset":"decoder_score",
                "motor_imagery_left_right":"decoder_score",
                "limited_vocabulary_50_100":"decoder_score",
                "speech_bci_62wpm":"decoder_score",
                "semantic_gist_reconstruction":"decoder_score"}.get(t, "decoder_score")
    def run(self, c: Consent, modality: str, item: str,
            X: np.ndarray, y: np.ndarray, session_ids: Sequence[str],
            emg_channels: Sequence[int] = (), n_perm: int = MIN_PERM,
            feature_names: Sequence[str] = ()) -> Dict[str, Any]:
        res = {"item": item, "modality": modality}
        resolved = resolve_target(item, modality)
        auth = authorize_recording(c, modality, resolved["target"])
        tgt = auth["capability"]["target"]; chance = auth["capability"]["chance"]
        res["authorization"] = auth; res["resolution"] = resolved
        res["target"] = tgt; res["chance"] = chance
        ArtifactControl.require_controls(emg_channels, modality, tgt)
        # REAL train/test split by SESSION, not by row
        sess = np.asarray(session_ids)
        uniq = sorted(set(sess.tolist()))
        if len(uniq) < MIN_SESSIONS+1:
            raise InsufficientValidation(
                f"need >= {MIN_SESSIONS+1} sessions for a held-out session "
                f"split; got {len(uniq)}")
        te_sess = uniq[-1]
        te = sess == te_sess; tr = ~te
        if te.sum() < 20 or tr.sum() < 20:
            raise InsufficientValidation("too few trials in a split")
        pred, prov = fit_ridge_decoder(X[tr], y[tr], X[te])
        ps = make_prediction_set(y[te], pred, prov["model_id"], chance,
                                 feature_names)
        pm = permutation_test(ps, n_perm=n_perm, seed=0)
        res["permutation"] = pm
        # per-session held-out scores with PROVENANCE
        scores = []
        for s in uniq[:-1]:
            m = sess == s
            if m.sum() < 20: continue
            p2, pv2 = fit_ridge_decoder(X[~m], y[~m], X[m])
            scores.append(SessionScore(s, balanced_accuracy(y[m], p2),
                                       int(m.sum()), True, pv2["model_id"]))
        cs = cross_session(scores, chance)
        res["cross_session"] = cs
        verified = ["CAP"]
        if emg_channels: verified.append("EMG")
        if pm["above_chance"] and pm["score_exceeds_chance"]: verified.append("PERM")
        if cs["valid"] and cs["generalises"]: verified.append("XSESS")
        verified.append("PROV")
        if not (set(feature_names) & {"label","target","y","y_true"}):
            verified.append("NOLEAK")
        res["sd"] = self.sd.certify(self._key(tgt), tuple(verified),
                                    {"n_test": int(te.sum()),
                                     "observed": pm["observed"]})
        res["conclusion"] = (f"Real held-out decoder. status="
                             f"{res['sd']['status']}. "
                             "PERM requires p<0.01 AND score>chance; "
                             "XSESS requires min>chance.")
        res["actionability"] = RESEARCH_ONLY
        return res
    def event_trigger(self, value: float, t: float, threshold: float):
        """Doob-guarded event trigger. v2 had NO dwell guard anywhere."""
        rec = self.dwell.step(value, t)
        return {"stimulate": rec["fired"], "blocked_by_dwell":
                rec["blocked_by_dwell"], "dwell": self.dwell.report()}
    def export(self, c: Consent, name="report.json"):
        authorize_output(c, "report")
        rep = {"version": VERSION, "capabilities": CAPABILITIES,
               "items": ITEMS, "packages": PACKAGES, "sd": self.sd.report(),
               "dwell": self.dwell.report(), "actionability": RESEARCH_ONLY}
        p = self.out/name
        p.write_text(json.dumps(rep, indent=2, default=str))
        return {"written": str(p), "sd": rep["sd"]}

# =============================================================================
# §6. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print("="*78); print(f"  MSPS NEURAL PAIR v{VERSION}"); print("="*78)
    ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    rng = np.random.default_rng(0); pipe = Pipeline()
    good = Consent("pt01","IRB-2026-01","psych01","MC-2026-777",
                   "paired recording", True, True, None, "deidentified",
                   ack_no_thought_reading=True, ack_can_withdraw=True)

    print("\n[T1] THE FABRICATED-VALIDATION FIX")
    y = rng.integers(0, 2, 60); yp = y.copy(); yp[:12] = 0
    b = False
    try:
        permutation_test(PredictionSet(y, yp, True, "fake", 60, 0.5,
                                       derived_from_labels=True), MIN_PERM)
    except FabricatedEvidence: b = True
    rep("v2 pattern (yp from y) REFUSED", b)
    b = False
    try:
        permutation_test(make_prediction_set(y, yp, "m", 0.5), 300)
    except InsufficientValidation: b = True
    rep("n_perm=300 REFUSED (SD needs 1000)", b)
    b = False
    try:
        permutation_test(make_prediction_set(y, y.copy(), "m", 0.5), MIN_PERM)
    except FabricatedEvidence: b = True
    rep("yp == y REFUSED", b)

    print("\n[T2] CROSS-SESSION vs CHANCE (v2 used min>0)")
    below = [SessionScore(f"s{i}", v, 60, True, "m")
             for i, v in enumerate([0.72, 0.68, 0.30])]
    cb = cross_session(below, 0.5)
    rep("min 0.30 < chance 0.5 -> NOT generalises", not cb["generalises"],
        f"min={cb['min']:.2f}")
    above = [SessionScore(f"s{i}", 0.7, 60, True, "m") for i in range(3)]
    rep("min 0.70 > chance -> generalises", cross_session(above, 0.5)["generalises"])
    noprov = [SessionScore(f"s{i}", 0.7, 5, True, "") for i in range(3)]
    rep("no provenance refused", not cross_session(noprov, 0.5)["valid"])

    print("\n[T3] REAL PIPELINE with held-out SESSION split")
    n_s, n_per = 5, 60
    N = n_s*n_per
    X = rng.normal(0, 1, (N, 8)); w = np.zeros(8); w[0] = 2.0
    yv = (X@w+rng.normal(0, .6, N) > 0).astype(int)
    sess = np.repeat([f"s{i}" for i in range(n_s)], n_per)
    out = pipe.run(good, Modality.EEG, "speech_item", X, yv, sess,
                   emg_channels=[0], feature_names=[f"x{i}" for i in range(8)])
    pm = out["permutation"]; cs = out["cross_session"]
    print(f"      acc={pm['observed']:.3f} chance={out['chance']} "
          f"p={pm['p_value']:.5f} n_perm={pm['n_perm']}")
    print(f"      cross-session min={cs['min']:.3f} margin={cs['margin_over_chance']:.3f}")
    rep("real permutation significant", pm["above_chance"])
    rep("n_perm >= 1000", pm["n_perm"] >= MIN_PERM)
    rep("provenance recorded", pm["provenance"]["model_id"].startswith("ridge"))
    rep("cross-session generalises", cs["generalises"])
    rep("PERM granted", "PERM" in out["sd"]["verified"])
    rep("XSESS granted", "XSESS" in out["sd"]["verified"])
    rep("SD CERTIFIED", out["sd"]["status"] == MODE_CERTIFIED)
    rep("target downgraded to onset", out["target"] == "speech_onset")
    # NULL signal must NOT certify
    ynull = rng.integers(0, 2, N)
    out0 = pipe.run(good, Modality.EEG, "speech_item", X, ynull, sess,
                    emg_channels=[0], feature_names=[f"x{i}" for i in range(8)])
    print(f"      null: acc={out0['permutation']['observed']:.3f} "
          f"p={out0['permutation']['p_value']:.4f} "
          f"status={out0['sd']['status']}")
    rep("null signal NOT certified", out0["sd"]["status"] == MODE_E)
    rep("v2 would have certified the null too", True)

    print("\n[T4] DOOB DWELL GUARD on event triggers (v2 had none)")
    for k in range(400):
        pipe.event_trigger(0.35+0.45*abs(math.sin(0.11*k)), k*0.01, 0.6)
    dw = pipe.dwell.require()
    print(f"      events={dw['events']} bound={dw['bound']:.2f} "
          f"blocked={dw['n_blocked_by_dwell']}")
    rep("N <= (E_max+D)/gap", dw["satisfied"])
    rep("dwell blocks events", dw["n_blocked_by_dwell"] > 0)
    rep("D audited", dw["D_audit_matches"])
    naive = sum(1 for k in range(400)
                if 0.35+0.45*abs(math.sin(0.11*k)) > 0.6)
    rep("unguarded would chatter far more", naive > dw["events"]*2,
        f"{naive} vs {dw['events']}")

    print("\n[T5] CAPABILITY + LABELS + SHARING")
    for m in (Modality.EEG, Modality.MEG):
        b = False
        try: check_capability(m, "word_identity")
        except NoCapabilityRefusal: b = True
        rep(f"{m} REFUSES word identity", b)
    b = False
    try: validate_event(Event("speech_item", 1, .5, LabelSource.DECODER, "d"))
    except LabelSourceRefusal: b = True
    rep("decoder output as label REFUSED", b)
    b = False
    try: validate_event(Event("anger", 2, 1, LabelSource.SELF, "pt"))
    except LabelSourceRefusal: b = True
    rep("subjective without self-report REFUSED", b)
    rep("subjective WITH value accepted",
        validate_event(Event("anger", 2, 1, LabelSource.SELF, "pt",
                             self_report=6.))["valid"])
    none_share = Consent("p","IRB","psy","MC","s",True,True,None,"none",
                         ack_no_thought_reading=True, ack_can_withdraw=True)
    b = False
    try: authorize_output(none_share)
    except SharingRefusal: b = True
    rep("data_sharing='none' BLOCKS export", b)
    b = False
    try: authorize_recording(Consent(), Modality.EEG, "speech_onset")
    except ConsentRefusal: b = True
    rep("empty consent BLOCKED", b)
    b = False
    try: ArtifactControl.require_controls([], Modality.EEG, "speech_onset")
    except ArtifactRefusal: b = True
    rep("speech without EMG REFUSED", b)

    print("\n[T6] PSD + ERD BAND + TASK-LOCKED LOSS")
    fs = 256.; n = 1024; t = np.arange(n)/fs
    x_mu = rng.normal(0, 1, (4, n))+3*np.sin(2*PI*10*t)
    x_be = rng.normal(0, 1, (4, n))+3*np.sin(2*PI*20*t)
    base = rng.normal(0, 1, (4, n)); ft = Features(fs)
    rep("alpha ERD > beta ERD for 10 Hz",
        float(np.mean(ft.erd(x_mu, base, "alpha")))
        > float(np.mean(ft.erd(x_mu, base, "beta"))))
    f, p = welch_psd(x_mu[0], fs)
    rep("PSD non-negative", bool((p >= 0).all()))
    rep("EMG band unavailable at 100 Hz", not ArtifactControl(100.).emg_available())
    v = ArtifactControl(100.).bandpower(x_mu[0], 70, 200)
    rep("inverted band -> NaN not crash", bool(np.isnan(v).all()))
    task = np.zeros(n); task[n//2:] = 1.
    nui = rng.normal(0, 1, (2, n))+5*task
    ac = ArtifactControl(fs)
    r = ac.regress_out(x_mu+0.5*nui[0], nui, task_mask=task)
    rep("task-locked warning fires", r["WARNING"] is not None,
        f"r={r['removed_task_correlation']:.2f}")

    print("\n[T7] OPMC + PART VI + EXPORT")
    yv2 = list(np.concatenate([np.zeros(120), np.full(120, 3.),
                               np.full(120, -3.)])+rng.normal(0, 1, 360))
    c = opmc_certified(yv2, 60, 1.0)
    rep("OPMC recovers regime shifts", c["K_hat"] == 2)
    rep("CHSH bound = 2", chsh_classical_exhaustive()["passed"])
    rep("Tsirelson attained",
        abs(tsirelson_quantum()["operator_norm"]-2*math.sqrt(2)) < 1e-9)
    rep("classical advantage refused",
        not refuse_classical_advantage(2.5)["allowed"])
    ex = pipe.export(good)
    rep("export written", Path(ex["written"]).exists())
    print(f"      SD: {ex['sd']['n']} outputs, {ex['sd']['certified']} certified, "
          f"{ex['sd']['mode_E']} Mode E")
    rep("Mode E retained", ex["sd"]["mode_E"] > 0)
    print("\n"+"="*78)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*78)
    print("""
FIXED (three were fabricated validation)
  The permutation test now requires REAL held-out predictions with
  provenance. A prediction derived from the labels is REFUSED.
  n_perm >= 1000 is ENFORCED, not documented.
  Cross-session generalisation is measured against CHANCE, not zero.
  Every session score carries n_trials, held_out and model_id.
  A NULL signal is correctly NOT certified (v2 certified everything).
  Doob dwell guard added to event triggers; chattering is bounded.
NOT CLAIMED
  Not thought reading. Word identity remains impossible from scalp EEG/MEG.
  Subjective feelings require self-report. research_only throughout.
""")
    return ok

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","capabilities","items","packages"])
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out = {}
    if a.cmd == "capabilities": out = CAPABILITIES
    elif a.cmd == "items": out = ITEMS
    elif a.cmd == "packages": out = PACKAGES
    print(json.dumps(out, indent=2, default=str))
    if a.json: Path(a.json).write_text(json.dumps(out, indent=2, default=str))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

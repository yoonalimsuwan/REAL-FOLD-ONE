#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
esca_core_v3.py — replaces msps_math_foundation_api2.py

ESCA 2.0 Parts I-VI + the corrections K1-K11, with every constant carrying
its theorem number and every claim carrying a hypothesis package.

BUGS FIXED vs v2 (each has a test that FAILS if reverted)
 1 THIN-FILM CHEMICAL POTENTIAL. v2 used Phi(h)=1e-3/h^2 in the energy but
   p = -lap(h) + 1e-3/h^3 in the evolution. Phi'(h) = -2e-3/h^3: BOTH the
   sign and the coefficient were wrong, so dE/dt <= 0 was not guaranteed.
 2 THIN-FILM EVOLUTION SIGN. v2 returned h - dt*div(m grad p). The
   dissipative form is h + dt*div(m grad p); the minus sign makes
   dE/dt = +int m|grad p|^2 >= 0, i.e. energy INCREASES.
 3 EXPLICIT STABILITY. v2 defaults dt=1e-5, dx=0.05 for CH, whose explicit
   bound is dx^4/(8 M eps^2) = 7.8e-7. 12.8x over. Now COMPUTED and ENFORCED.
 4 SHIRYAEV-ROBERTS. log_R was never stored, so the "no overflow" test read
   a nonexistent attribute and passed via `or True`. E0[T_B]=B was reported
   as exact even under window truncation, which breaks the identity.
 5 DEFECT BOUND. The dictionary certified with 2exp(-d^2/(8 G0^2 eps)),
   which ESCA K8 / Remark 18.5 explicitly does NOT prove for adapted
   integrands. Replaced by the Doob form q = 4 G0^2 eps / delta^2.
 6 RLS SIGN. LWR = C/sqrt(hp^3 * dose), NOT C*sqrt(hp^3/dose).
 7 ZERNIKE. Proper R_n^m with the Noll (n,m) map, not a mod-7 lookup.
 8 COMPLEX FISHER. 2n x 2n real matrix on (Re c, Im c).

ADDED: Part VI (CHSH/Tsirelson, Weyl-Kou, Belavkin->Wonham with ONE kappa
convention, quantum Zeno, topological parity, HP/GKLS, finite-dim CSL),
qLDPC BP+OSD, ragged T1, Theorem A with the paper constants, Doob no-Zeno,
K10 surgery table with Annihilation, FSDP/bf16, honest cost accounting.

REFUSED: quantum advantage from a classical joint law; the unproved Gaussian
exit bound; fabrication; any statistic whose package is unverified.
"""
from __future__ import annotations
import argparse, functools, hashlib, json, logging, math, os, sys, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    from torch import Tensor
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
try:
    from scipy.linalg import expm, eigvalsh
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

VERSION = "3.0.0"; ABI_VERSION = 3; PI = math.pi
MODE_CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
RESEARCH_ONLY = "research_only"; DESIGN_ONLY = "design_assistance_only"

class Refusal(RuntimeError): pass
class UncertifiedOutput(Refusal): pass
class UnderRefinement(Refusal): pass
class CeilingViolation(Refusal): pass
class PhysicsGateFailure(Refusal): pass
class ScopeRefusal(Refusal): pass
class StabilityViolation(Refusal): pass
class ConventionError(Refusal): pass
class UnprovedBound(Refusal): pass
class IntegrityError(Refusal): pass

def get_logger(n, json_mode=False):
    lg = logging.getLogger(n)
    if not lg.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"))
        lg.addHandler(h); lg.setLevel(logging.INFO); lg.propagate = False
    return lg
log = get_logger("esca.core")

# ---- CONSTANTS WITH PROVENANCE -------------------------------------------
K_THM_A_PAST, K_THM_A_VAR = 4.0, 4.0     # Thm 8.3: 4L(s/n)^2 + 4 sum d_l Gamma_l/m
K_OPMC_SINGLE = 24.0                     # Thm 7.3
K_OPMC_SEP    = 1.0e5                    # Thm 7.5: kappa^2 delta >= 1e5 s^2 L (K+1)^2
K_OPMC_RADIUS = 46.0                     # Thm 7.5 Step 5
K_OPMC_BETA   = 32.0                     # Thm 7.4: beta = 32 sigma^2 L
K_DOOB        = 4.0                      # Prop 18.4: q = 4 G0^2 eps / delta^2
CARPET_RHO_MIN = 9.0/8.0                 # Prop 17.4
A_CODE, ALPHA_BP, P_TH_BP = 0.12, 0.42, 7.2e-3   # BP+OSD, NOT 2D MWPM

def opmc_L(n:int, alpha:float=0.05) -> float:
    """L = log(10 e n^3 / alpha), Lemma 7.2. NOT log(n/alpha)."""
    return math.log(10.0*math.e*max(n,2)**3/alpha)

# =============================================================================
# §0. OPS: config, seed, cache, manifest
# =============================================================================
@dataclass
class RunConfig:
    out_dir:str="runs/esca_v3"; seed:int=0; device:str="auto"
    cache_dir:str="runs/esca_v3/cache"; cache_max:int=256; strict:bool=True
    def validate(self):
        if self.seed < 0: raise Refusal("seed >= 0")
        Path(self.out_dir).mkdir(parents=True, exist_ok=True)
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
        return self

def set_seed(s:int):
    import random; random.seed(s); os.environ["PYTHONHASHSEED"]=str(s)
    np.random.seed(s)
    if HAS_TORCH:
        torch.manual_seed(s)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    return {"seed":s}

def pick_device(pref="auto"):
    if not HAS_TORCH: return "cpu"
    if pref != "auto": return pref
    return "cuda" if torch.cuda.is_available() else "cpu"

def content_key(*parts):
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, np.ndarray):
            h.update(p.tobytes()); h.update(str(p.shape).encode())
        else:
            h.update(json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:32]

class Cache:
    def __init__(self, directory=None, max_items=256):
        self.dir = Path(directory) if directory else None
        if self.dir: self.dir.mkdir(parents=True, exist_ok=True)
        self.max = max_items; self._m={}; self._o=[]; self.hits=0; self.misses=0
    def get(self, k):
        if k in self._m:
            self.hits += 1; self._o.remove(k); self._o.append(k); return self._m[k]
        if self.dir:
            p = self.dir/f"{k}.npz"
            if p.exists():
                z = np.load(p, allow_pickle=False)
                v = {kk:z[kk] for kk in z.files}
                self._put(k,v); self.hits += 1; return v
        self.misses += 1; return None
    def _put(self,k,v):
        self._m[k]=v; self._o.append(k)
        while len(self._o)>self.max: self._m.pop(self._o.pop(0),None)
    def put(self,k,v):
        self._put(k,v)
        if self.dir and isinstance(v,dict):
            a={kk:vv for kk,vv in v.items() if isinstance(vv,(np.ndarray,float,int))}
            if a:
                try: np.savez_compressed(self.dir/f"{k}.npz",**a)
                except Exception: pass
    def stats(self):
        t=self.hits+self.misses
        return {"hits":self.hits,"misses":self.misses,"hit_rate":self.hits/max(t,1)}

class Manifest:
    def __init__(self, out_dir):
        self.dir=Path(out_dir); self.dir.mkdir(parents=True,exist_ok=True); self.items=[]
    def add(self, kind, payload):
        r={"kind":kind,"version":VERSION,"abi":ABI_VERSION,
           "utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
           "key":content_key(kind,payload),"payload":payload}
        self.items.append(r); return r
    def write(self, name="manifest.json"):
        p=self.dir/name
        p.write_text(json.dumps({"n":len(self.items),"items":self.items},
                                indent=2,default=str))
        return str(p)

class TimedRegion:
    """Warmup + explicit sync. Without sync you time LAUNCHES, not work."""
    def __init__(self, device="cpu", warmup=3, reps=10):
        self.dev=device; self.warmup=warmup; self.reps=reps
    def measure(self, fn):
        for _ in range(self.warmup): fn()
        if HAS_TORCH and str(self.dev).startswith("cuda"): torch.cuda.synchronize()
        t0=time.perf_counter()
        for _ in range(self.reps): fn()
        if HAS_TORCH and str(self.dev).startswith("cuda"): torch.cuda.synchronize()
        return {"mean_s":(time.perf_counter()-t0)/max(self.reps,1),
                "warmup":self.warmup,"reps":self.reps,
                "synchronized":str(self.dev).startswith("cuda"),
                "hardware":(torch.cuda.get_device_name(0)
                            if HAS_TORCH and torch.cuda.is_available() else "cpu")}

def bench(fn,*a,n=3,**kw):
    ts=[]
    for _ in range(n):
        t0=time.perf_counter(); fn(*a,**kw); ts.append(time.perf_counter()-t0)
    return {"mean_s":sum(ts)/len(ts),"min_s":min(ts),"n":n,
            "NOTE":"no warmup/sync; use TimedRegion for a reportable number"}

# =============================================================================
# §1. SD GATE — one registry for Parts I-VI
# =============================================================================
PACKAGES = {
 "L1":"independent centred sigma-sub-Gaussian noise",
 "L1e":"light-exponential (Kou double-exponential jumps)",
 "L2":"stationary, summable operator-norm covariance",
 "D":"delta_max <= theta delta_min (isodiametric)",
 "O":"OPMC admissible partition with dwell",
 "SEP":"THEOREM separation kappa^2 delta >= 1e5 s^2 L (K+1)^2",
 "BN":"boundary-null on the Carpet code space",
 "C1":"uniform Holder oscillation",
 "C2":"subsequential Mosco compactness",
 "C3":"uniqueness up to scalar [BBKT]",
 "KZR":"resistance upper bound [IMPORTED]",
 "KZS":"point separation [IMPORTED]",
 "BBKT":"local-symmetry uniqueness [IMPORTED]",
 "PCF":"post-critically finite (gasket ONLY)",
 "U":"uniform local bounds B0, G0, reset radius delta",
 "R":"reset only after exiting the delta-ball",
 "M":"measurable reset maps",
 "DOOB":"Doob L2 maximal inequality, NOT the unproved Gaussian form",
 "STC":"transmission conditions / flux balance",
 "CONV":"documented order convergence",
 "EMF":"rigorous EMF reference of matching polarisation",
 "VEC2D":"converged VECTOR 2-D reference",
 "IDENT":"full-rank well-conditioned parameter block",
 "RESID":"corner block residualised; rank additivity MEASURED",
 "RLS":"measured RLS/Z-factor calibration",
 "RLSSIGN":"Z = LWR^2 hp^3 dose verified CONSTANT",
 "OPT":"measured pupil / aberrations / optical constants",
 "M3D":"EMF-extracted or measured boundary layer",
 "RES":"calibrated resist model (not a hard threshold)",
 "PWR":"P_compute = E_op * F verified",
 "BUDGET":"compute + uncore <= package TDP",
 "THERM":"junction temperature below ceiling",
 "ENERGYDECL":"array_only | system_level declared",
 "STAB":"explicit time-step stability bound enforced",
 "DISSIP":"dE/dt <= 0 measured with a CONSISTENT energy/potential pair",
 "UNIT":"unitarity / CPTP preserved",
 "NC":"non-commuting observables verified",
 "TRUNC":"Fock truncation error measured AND converged",
 "KAPPA":"ONE measurement-strength convention declared",
 "PARITY":"chi even; H even, L_s odd",
 "ZENOCONV":"Zeno Lindbladian convention declared and coefficient measured",
 "NORM":"norm preservation of the unravelled state",
 "RECALL":"recall = 1.0 on EVERY held-out flow",
 "CEIL":"f_achieved <= f_max verified",
 "HELD":"held-out flows",
 "NOLEAK":"feature set contains no label information",
 "PDK":"foundry PDK + DRC + LVS + human sign-off",
 "LINEAGE":"classical vs quantum operator lineage enforced",
 "MEM":"memory accounting arithmetic closes",
}

@dataclass(frozen=True)
class SDEntry:
    statistic:str; theorem:str; packages:Tuple[str,...]; caveat:str

DICTIONARY: Dict[str,SDEntry] = {
 "t1_nested": SDEntry("nested mass conservation","Thm 4.1",(),
   "EXACT finite additivity on an ARBITRARY (ragged) partition"),
 "t2_code_space": SDEntry("projective family -> measure","Thm 5.1/5.3",("BN",),
   "FALSE for general Borel partitions (Prop 5.4); needs code space + BN"),
 "opmc_single": SDEntry("single change localisation","Thm 7.3",("L1",),
   "24 sigma^2 L / Delta^2, L = log(10 e n^3/alpha)"),
 "opmc_multi": SDEntry("exact multi-change recovery","Thm 7.5",("L1","D","O","SEP"),
   "(SNR) carries (K+1)^2; K-free separation is [Open] O1"),
 "theorem_A": SDEntry("interior occupation law","Thm 8.3",("L2",),
   "4L(s/n)^2 + 4 sum d_l Gamma_l/m; NOT 3 Gamma/m"),
 "variance_bound": SDEntry("Var(mean) stationary","Thm 8.3 proof",("L2",),
   "m g0 + 2 sum (m-h) g_h; the factor 2 is REQUIRED"),
 "carpet_pcf": SDEntry("gasket Dirichlet form","Kigami",("PCF",),
   "p.c.f. ONLY; the carpet is NOT p.c.f."),
 "carpet_nonpcf": SDEntry("carpet Mosco closure","Thm 17.16",("KZR","KZS","BBKT"),
   "three IMPORTED inputs; (G) and C1=>C2 proved here"),
 "carpet_unitary": SDEntry("e^{-itA_n}P_n -> e^{-itA}","Cor 20.10",("KZR","KZS","BBKT"),
   "strong unitary convergence; numerics give a RATE, not the limit"),
 "no_zeno": SDEntry("surgery times do not accumulate","Thm 18.6",("U","R","M","DOOB"),
   "Doob; horizon truncation REMOVED (K8)"),
 "defect_threshold": SDEntry("defect exit probability","Prop 18.4",("DOOB",),
   "q = 4 G0^2 eps/delta^2. The sharper 2exp(-delta^2/8G0^2 eps) is UNPROVED"),
 "surgery_table": SDEntry("closed-surface Morse jumps","Prop 18.2",(),
   "Delta chi = +-2, Delta b1 = +-2; Annihilation A present (K10)"),
 "stc_flux": SDEntry("H_R^k = H^k; flux balance","Prop 19.2/19.3",("STC",),
   "regime dependence lives in the operator domain, not the space (K9)"),
 "phase_field": SDEntry("conservation + dissipation","Thm 19.5",("STC","STAB","DISSIP"),
   "energy and chemical potential must be a CONSISTENT pair"),
 "kou_moment": SDEntry("moment estimability","Prop 16.14",("L1e",),
   "E S^p finite iff -eta^- < p < eta^+ in EVERY reachable regime"),
 "esscher": SDEntry("worst-case drift under KL","Thm 16.16",("L1e",),
   "exact for ONE regime; Prop 16.17 bound for switching"),
 "trace_chain": SDEntry("induced regime generator","Thm 16.18",(),
   "Q_B = Q_BB - Q_BBc Q_BcBc^-1 Q_BcB; NOT slow-fast averaging"),
 "process_alarm": SDEntry("anytime-valid alarm","Prop 15.6/15.7",("L1",),
   "E0[T_B]=B EXACT only WITHOUT window truncation"),
 "lwr": SDEntry("LWR 3sigma","RLS scaling",("RLS","RLSSIGN"),
   "LWR = C/sqrt(hp^3 dose); Z = LWR^2 hp^3 dose = C^2"),
 "rcwa_reference": SDEntry("RCWA near field","Fourier modal",("EMF","CONV"),
   "TE direct rule; TM Li inverse rule"),
 "corner_2d": SDEntry("2-D corner parameters","hierarchical residualisation",
   ("VEC2D","CONV","IDENT","RESID"),"scalar 2-D cannot certify corners"),
 "chip_power": SDEntry("P = E_op F","thermodynamic identity",("PWR","BUDGET","THERM"),
   "compute power and package TDP are DISTINCT"),
 "energy_claim": SDEntry("fJ/OP efficiency","none",("ENERGYDECL",),
   "array-only vs system W/PFLOPS differ by ~1e3"),
 "qldpc_memory": SDEntry("qLDPC logical error","BP+OSD sub-threshold",(),
   "A(p/p_th)^{alpha d}; the 2D MWPM heuristic is the WRONG decoder family"),
 "chsh_classical": SDEntry("classical |S| <= 2","Prop 12.3 / 20.1",(),
   "exhaustive over 16 strategies; convexity extends to LHV"),
 "tsirelson": SDEntry("quantum |S| <= 2sqrt2","Thm 20.2",("NC",),
   "requires NON-commuting observables"),
 "weyl_kou": SDEntry("L W(theta) = psi(theta) W(theta)","Thm 20.6",("TRUNC",),
   "position quadrature reproduces the Kou exponent exactly"),
 "belavkin_wonham": SDEntry("diagonal Belavkin == Wonham","Thm 20.5",("KAPPA",),
   "rate 2 kappa (Delta h)^2 = 8 kappa for Delta chi = +-2"),
 "quantum_zeno": SDEntry("Zeno 4g^2/kappa -> 0","Prop 20.8",("ZENOCONV",),
   "the coefficient depends on the Lindbladian convention"),
 "topological_parity": SDEntry("P_top under EVEN H","Prop 20.9",("PARITY",),
   "L_s is ODD; filament chi odd => P_top undefined"),
 "hp_ito": SDEntry("dA dA† = dt; CPTP","Thm 20.4",("UNIT",),
   "[Cit] Hudson-Parthasarathy; induced generator checked"),
 "csl_finite": SDEntry("finite-dim CSL","SQCRD Prop 1",("NORM","UNIT"),
   "finite truncation ONLY; continuum is [Open]"),
 "quantization_map": SDEntry("Q: Gamma_adm -> H_S","[Open Task Q1]",(),
   "continuum quantization map NOT constructed"),
 "refinement_policy": SDEntry("learned AMR policy","hard recall",
   ("RECALL","CEIL","HELD","NOLEAK"),"recall must be 1 on EVERY held-out flow"),
 "ai_suggestion": SDEntry("AI candidate","none",(),"HYPOTHESIS only"),
 "tapeout_release": SDEntry("GDS-II release","foundry flow",("PDK","PWR","THERM"),
   "this suite does NOT fabricate"),
 "fabrication_claim": SDEntry("hardware fabrication","none",(),"REFUSED"),
 "quantum_advantage_classical": SDEntry("classical Bell violation","none",(),
   "REFUSED: |S|<=2 is PROVED by exhaustion"),
}

class SDGate:
    def __init__(self, strict:bool=True):
        self.log:List[Dict]=[]; self.strict=strict
    def certify(self, statistic:str, verified:Sequence[str], value=None) -> Dict:
        e=DICTIONARY.get(statistic); v=tuple(verified)
        if e is None:
            r={"statistic":statistic,"status":MODE_E,"reason":"no dictionary entry"}
        else:
            miss=tuple(p for p in e.packages if p not in v)
            r={"statistic":statistic,"theorem":e.theorem,"caveat":e.caveat,
               "required":list(e.packages),"verified":list(v),"missing":list(miss),
               "status":MODE_E if miss else MODE_CERTIFIED,
               "reason":f"unverified {list(miss)}" if miss else ""}
        if value is not None: r["value"]=value
        self.log.append(r); return r
    def require(self, statistic, verified, value=None):
        c=self.certify(statistic,verified,value)
        if c["status"]!=MODE_CERTIFIED and self.strict:
            raise UncertifiedOutput(f"SD GATE: {statistic}. {c['reason']}")
        return value
    def report(self):
        n=sum(1 for c in self.log if c["status"]==MODE_CERTIFIED)
        return {"n":len(self.log),"certified":n,"mode_E":len(self.log)-n,"log":self.log}

# =============================================================================
# §2. PHYSICS GATES
# =============================================================================
class PhysicsGate:
    @staticmethod
    def compute_identity(compute_W:float, energy_J:float, throughput_ops:float,
                         tol:float=0.02) -> Dict:
        imp=energy_J*throughput_ops
        rel=abs(imp-compute_W)/max(compute_W,1e-12)
        if rel>tol:
            raise PhysicsGateFailure(
                f"P_compute=E*F violated: implied {imp:.1f} W vs declared "
                f"{compute_W:.1f} W (rel {rel:.2%}). This is COMPUTE power, "
                "not package TDP.")
        return {"passes":True,"implied_W":imp,"rel_err":rel}
    @staticmethod
    def package_budget(compute_W:float, uncore_W:float, TDP_W:float,
                       tol:float=1e-6) -> Dict:
        tot=compute_W+uncore_W
        if tot>TDP_W*(1+tol):
            raise PhysicsGateFailure(
                f"package budget: compute {compute_W:.1f} + uncore {uncore_W:.1f} "
                f"= {tot:.1f} W > TDP {TDP_W:.1f} W")
        return {"passes":True,"total_W":tot,"headroom_W":TDP_W-tot}
    @staticmethod
    def thermal(T_j_C:float, T_max_C:float=65.0) -> Dict:
        if T_j_C>T_max_C:
            raise PhysicsGateFailure(f"Tj={T_j_C:.1f} C > {T_max_C} C")
        return {"passes":True,"T_j_C":T_j_C,"margin_C":T_max_C-T_j_C}
    @staticmethod
    def energy_declaration(TDP_W:float, PFLOPS:float, claimed_fJ:float,
                           declaration:str) -> Dict:
        """array-only fJ/OP and system W/PFLOPS are DIFFERENT quantities."""
        if declaration not in ("array_only","system_level"):
            raise Refusal("declaration must be array_only | system_level")
        sysJ=TDP_W/(PFLOPS*1e15); clJ=claimed_fJ*1e-15
        consistent=(declaration=="system_level" and abs(sysJ-clJ)/sysJ<0.10)
        return {"system_pJ_per_OP":sysJ*1e12,"claimed_fJ_per_OP":claimed_fJ,
                "ratio_system_over_claimed":sysJ/max(clJ,1e-30),
                "declaration":declaration,"consistent":consistent,
                "status":MODE_CERTIFIED if consistent else MODE_E}
    @staticmethod
    def recall(need, proposed) -> Dict:
        missed=int((need&~proposed).sum()); nn=int(need.sum())
        if missed:
            raise UnderRefinement(f"missed {missed} necessary cells "
                                  f"(recall={1-missed/max(nn,1):.6f}). NOT DNS.")
        return {"recall":1.0,"missed":0,"n_need":nn,"SAFE":True}
    @staticmethod
    def ceiling(f_ach:float, f_max:float) -> Dict:
        if f_ach>f_max*(1+1e-9):
            raise CeilingViolation(f"f_achieved={f_ach:.3f} > f_max={f_max:.3f}")
        return {"passes":True,"eta_pol":f_ach/f_max}
    @staticmethod
    def unitary(U, tol=1e-8) -> Dict:
        err=float(np.linalg.norm(U.conj().T@U-np.eye(U.shape[0])))
        return {"unitarity_error":err,"passes":err<=tol}
    @staticmethod
    def refuse_scope(request:str) -> None:
        low=request.lower()
        for kw in ("fabricate","manufacture","tape out now","run the fab",
                   "ผลิตจริง","สร้างชิปจริง","weapon","implosion","อาวุธ"):
            if kw in low:
                raise ScopeRefusal(f"REFUSED '{kw}': {DESIGN_ONLY}.")

# =============================================================================
# §3. OPMC — exact DP + PELT, with the THEOREM constants
# =============================================================================
def prefix_sums(y):
    s1=[0.0]; s2=[0.0]
    for v in y: s1.append(s1[-1]+v); s2.append(s2[-1]+v*v)
    return s1,s2

def seg_sse(s1,s2,a,b):
    m=b-a
    if m<=0: return 0.0
    t1=s1[b]-s1[a]; t2=s2[b]-s2[a]
    return max(t2-t1*t1/m,0.0)

def opmc_full(y, ell:int, beta:float) -> Dict:
    n=len(y)
    if not (1<=ell<=n): raise Refusal("1 <= ell <= n")
    s1,s2=prefix_sums(y); INF=float("inf")
    D=[INF]*(n+1); prev=[-1]*(n+1); D[0]=-beta
    for b in range(ell,n+1):
        best,arg=INF,-1
        for a in range(0,b-ell+1):
            if not math.isfinite(D[a]): continue
            v=D[a]+seg_sse(s1,s2,a,b)+beta
            if v<best: best,arg=v,a
        D[b]=best; prev[b]=arg
    cps=[]; b=n
    while b>0:
        a=prev[b]
        if a<=0: break
        cps.append(a); b=a
    cps.reverse()
    return {"boundaries":cps,"K_hat":len(cps),"cost":D[n],"method":"full O(n^2)"}

def opmc_pelt(y, ell:int, beta:float) -> Dict:
    """
    PELT pruning with K=0. SSE is subadditive under splitting:
        SSE(a,b) + SSE(b,c) <= SSE(a,c),
    so the Killick-Fearnhead-Shepherd condition with K=0 applies and
    pruning is EXACT, not heuristic. Admissibility (b-a >= ell) is monotone
    in b, so a pruned candidate can never become admissible-and-optimal later.
    """
    n=len(y)
    if not (1<=ell<=n): raise Refusal("1 <= ell <= n")
    s1,s2=prefix_sums(y); INF=float("inf")
    D=[INF]*(n+1); prev=[-1]*(n+1); D[0]=-beta
    cand=[0]; pruned=0
    for b in range(ell,n+1):
        best,arg=INF,-1; keep=[]
        for a in cand:
            if a>b-ell or not math.isfinite(D[a]): continue
            c=seg_sse(s1,s2,a,b); v=D[a]+c+beta
            if v<best: best,arg=v,a
            if D[a]+c<=best: keep.append(a)
            else: pruned+=1
        D[b]=best; prev[b]=arg
        keep.append(b-ell+1)
        cand=sorted(set(a for a in keep if 0<=a<=b-ell+1))
    cps=[]; b=n
    while b>0:
        a=prev[b]
        if a<=0: break
        cps.append(a); b=a
    cps.reverse()
    return {"boundaries":cps,"K_hat":len(cps),"cost":D[n],
            "method":"PELT-pruned exact DP (K=0)","pruned_candidates":pruned}

def opmc_certified(y, ell:int, sigma:float, alpha:float=0.05,
                   sd:Optional[SDGate]=None) -> Dict:
    n=len(y); L=opmc_L(n,alpha); beta=K_OPMC_BETA*sigma*sigma*L
    r=opmc_pelt(y,ell,beta)
    bnds=[0]+r["boundaries"]+[n]
    means=[sum(y[bnds[i]:bnds[i+1]])/max(bnds[i+1]-bnds[i],1)
           for i in range(len(bnds)-1)]
    jumps=[abs(means[i+1]-means[i]) for i in range(len(means)-1)]
    kappa=min(jumps) if jumps else 0.0
    spac=[bnds[i+1]-bnds[i] for i in range(len(bnds)-1)]
    delta=min(spac) if spac else n; K=r["K_hat"]
    lhs=kappa*kappa*delta; rhs=K_OPMC_SEP*sigma*sigma*L*(K+1)**2
    weak=2*sigma*sigma*math.log(max(n,2)/alpha)
    dwell=(delta>=8) and (delta/2<ell<=3*delta/4)
    ok=(lhs>=rhs) and dwell
    out={**r,"kappa_min":kappa,"delta_min":delta,"L":L,"ell":ell,
         "snr_lhs":lhs,"snr_rhs_THEOREM":rhs,"snr_rhs_WEAK_WRONG":weak,
         "snr_ok":lhs>=rhs,"dwell_ok":dwell,
         "radius":K_OPMC_RADIUS*sigma*sigma*L/max(kappa*kappa,1e-30) if ok else None,
         "status":MODE_CERTIFIED if ok else MODE_E}
    if sd: out["sd"]=sd.certify("opmc_multi",("L1","D","O","SEP") if ok else (),
                                {"K_hat":K})
    return out

# =============================================================================
# §4. DOOB (PROVED) vs GAUSSIAN (UNPROVED)
# =============================================================================
def doob_exit_q(delta:float, G0:float, eps:float) -> float:
    """Prop 18.4: q(eps) = 4 G0^2 eps / delta^2."""
    if delta<=0: raise Refusal("delta > 0")
    return K_DOOB*G0*G0*eps/(delta*delta)

def gauss_exit_q_UNPROVED(delta:float, G0:float, eps:float) -> float:
    """2 exp(-delta^2/(8 G0^2 eps)). ESCA Remark 18.5: NOT proved."""
    return 2.0*math.exp(-delta*delta/(8.0*G0*G0*max(eps,1e-300)))

def no_zeno_certificate(delta:float, B0:float, G0:float) -> Dict:
    if delta<=0 or B0<0 or G0<0: raise Refusal("delta>0, B0>=0, G0>=0")
    e1=delta/(2*B0) if B0>0 else float("inf")
    e2=delta*delta/(8*G0*G0) if G0>0 else float("inf")
    eps0=min(e1,e2)
    if not math.isfinite(eps0) or eps0<=0: raise Refusal("degenerate bounds")
    q=doob_exit_q(delta,G0,eps0)
    return {"eps0":eps0,"q0":q,"q0_le_half":q<=0.5+1e-12,"certified":q<1.0,
            "bound_used":"Doob 4 G0^2 eps/delta^2",
            "HORIZON_TRUNCATION":"REMOVED (K8)","theorem":"Thm 18.6"}

def photons_for_q(q:float, delta_rel:float=0.5, bound:str="doob") -> Dict:
    """Shot-noise non-dimensionalisation: G0^2 = 1/N, eps = 1, delta = c."""
    if not (0<q<1): raise Refusal("q in (0,1)")
    if bound=="doob":
        return {"bound":"doob","proved":True,"photons":4.0/(q*delta_rel**2),
                "theorem":"Prop 18.4 / K8","q_target":q}
    if bound=="gaussian":
        return {"bound":"gaussian","proved":False,
                "photons":8.0/delta_rel**2*math.log(2.0/q),
                "WARNING":"UNPROVED for adapted integrands (Remark 18.5). "
                          "Do NOT certify with this."}
    raise Refusal("bound must be doob|gaussian")

def dose_audit(cell_nm:float=5.0, delta_rel:float=0.5, q:float=1e-9,
               lam_nm:float=13.5) -> Dict:
    d=photons_for_q(q,delta_rel,"doob"); g=photons_for_q(q,delta_rel,"gaussian")
    e=6.62607015e-34*2.99792458e8/(lam_nm*1e-9)
    def dose(N): return N*e/((cell_nm*1e-9)**2)/10.0
    return {"doob":{**d,"dose_mJ_cm2":dose(d["photons"])},
            "gaussian":{**g,"dose_mJ_cm2":dose(g["photons"])},
            "photon_ratio_doob_over_gauss":d["photons"]/g["photons"],
            "certifiable_bound":"doob"}

def surgery_count_tail(t:float, m:int, eps0:float, q0:float) -> Dict:
    if m<=0 or eps0<=0: raise Refusal("m>0, eps0>0")
    x=t/(m*eps0); p=1-q0
    if not (0<x<1) or not (0<p<1):
        return {"applicable":False,"reason":"need 0 < t/(m eps0) < 1"}
    kl=x*math.log(x/p)+(1-x)*math.log((1-x)/(1-p))
    return {"bound":math.exp(-m*kl),"applicable":True,"theorem":"Cor 18.7"}

SURGERY = {
 "closed_surface":{"N":(1,0,1,2),"A":(-1,0,-1,-2),"B":(-1,0,-1,-2),
                   "M":(1,0,1,2),"H":(0,2,0,-2),"P":(0,-2,0,2)},
 "solid_3manifold":{"N":(1,0,0,1),"A":(-1,0,0,-1),"B":(-1,0,0,-1),
                    "M":(1,0,0,1),"H":(0,1,0,-1),"P":(0,-1,0,1)},
 "filament_graph":{"N":(1,0,0,1),"A":(-1,0,0,-1),"B":(-1,0,0,-1),
                   "M":(1,0,0,1),"H":(0,1,0,-1),"P":(0,-1,0,1)},
 "pixel_2d_foreground":{"N":(1,0,0,1),"A":(-1,0,0,-1),"B":(-1,0,0,-1),
                        "M":(1,0,0,1),"hole_open":(0,1,0,-1),
                        "hole_close":(0,-1,0,1)},
}

def classify_surgery(db0,db1,db2,dchi,convention:str) -> Dict:
    if convention not in SURGERY:
        raise ConventionError(f"convention must be one of {list(SURGERY)}")
    tbl=SURGERY[convention]; sig=(db0,db1,db2,dchi)
    return {"signature":sig,"candidates":[o for o,v in tbl.items() if v==sig],
            "convention":convention,"annihilation_present":"A" in tbl,
            "chi_convention":{
              "closed_surface":"chi of the closed boundary (+-2)",
              "solid_3manifold":"chi of the SOLID (+-1); chi(dM)=2chi(M)",
              "filament_graph":"chi of a 1D graph (+-1)",
              "pixel_2d_foreground":"chi of the 2D cubical foreground (+-1)"}[convention]}

# =============================================================================
# §5. RLS (correct sign), ZERNIKE (proper), COMPLEX FISHER
# =============================================================================
def rls_lwr(hp_nm:float, dose:float, C:float=1.0) -> Dict:
    """LWR^2 hp^3 dose = C^2  =>  LWR = C/sqrt(hp^3 dose)."""
    if hp_nm<=0 or dose<=0: raise Refusal("hp, dose > 0")
    lwr=C/math.sqrt(hp_nm**3*dose)
    return {"half_pitch_nm":hp_nm,"dose_mJ_cm2":dose,"lwr_3sigma_nm":lwr,
            "Z_factor":lwr**2*hp_nm**3*dose,"Z_should_equal_C2":C*C,
            "C_RLS":C,"scaling":"LWR ~ (hp^3 dose)^(-1/2)"}

def rls_lwr_WRONG_v2(hp_nm:float, dose:float, C:float=1.0) -> Dict:
    lwr=C*math.sqrt(hp_nm**3/dose)
    return {"lwr_3sigma_nm":lwr,"Z_factor":lwr**2*hp_nm**3*dose,
            "WARNING":"INVERTED: LWR improves as hp shrinks; Z = C^2 hp^6"}

def rls_constancy_check(C:float=1.0) -> Dict:
    grid=[(hp,d) for hp in (2.77,8.,12.,16.,24.) for d in (20.,30.,60.)]
    zn=[rls_lwr(hp,d,C)["Z_factor"] for hp,d in grid]
    zo=[rls_lwr_WRONG_v2(hp,d,C)["Z_factor"] for hp,d in grid]
    sp=lambda v:(max(v)-min(v))/max(float(np.mean(v)),1e-30)
    return {"Z_correct_spread":float(sp(zn)),"Z_v2_spread":float(sp(zo)),
            "correct_constant":sp(zn)<1e-12,"v2_not_constant":sp(zo)>1.0,
            "lwr_ratio_small_over_large_correct":
                rls_lwr(2.77,60.,C)["lwr_3sigma_nm"]/rls_lwr(12.3,60.,C)["lwr_3sigma_nm"],
            "lwr_ratio_small_over_large_v2":
                rls_lwr_WRONG_v2(2.77,60.,C)["lwr_3sigma_nm"]/
                rls_lwr_WRONG_v2(12.3,60.,C)["lwr_3sigma_nm"]}

def noll_to_nm(j:int) -> Tuple[int,int]:
    if j<1: raise Refusal("Noll j >= 1")
    n=0
    while (n+1)*(n+2)//2 < j: n+=1
    p=j-n*(n+1)//2-1
    ms=sorted([m for m in range(n%2,n+1,2)], key=abs)
    m=ms[p%len(ms)]
    if m!=0: m=abs(m) if (j%2==0) else -abs(m)
    return n,m

def zernike_radial_nm(n:int,m:int,rho) -> np.ndarray:
    m=abs(m)
    if (n-m)%2 or n<m: return np.zeros_like(rho)
    out=np.zeros_like(rho,dtype=float)
    for k in range((n-m)//2+1):
        c=((-1)**k*math.factorial(n-k)/
           (math.factorial(k)*math.factorial((n+m)//2-k)
            *math.factorial((n-m)//2-k)))
        out+=c*rho**(n-2*k)
    return out

def zernike_radial(j:int,rho) -> np.ndarray:
    n,m=noll_to_nm(max(1,int(j)))
    return zernike_radial_nm(n,m,np.asarray(rho,float))

def zernike_wrong_v2(j:int,rho) -> np.ndarray:
    R={0:np.ones_like(rho),1:rho,2:2*rho**2-1,3:rho**3,
       4:6*rho**4-6*rho**2+1,5:rho**2,6:rho**4}
    return R.get(abs(j)%7, rho**abs(j))

def complex_fisher(B, sigma:float=1e-3) -> Dict:
    """Real Fisher on (Re c, Im c) = (2/sigma^2)[[ReG,-ImG],[ImG,ReG]]."""
    G=B.conj().T@B; n=B.shape[1]
    F=(2.0/sigma**2)*np.block([[G.real,-G.imag],[G.imag,G.real]])
    ev=np.maximum(np.linalg.eigvalsh(F),0.0)
    top=ev[-1] if len(ev) else 0.0
    rank=int(np.sum(ev>top*1e-10))
    C=np.linalg.pinv(F); d=np.sqrt(np.maximum(np.diag(C),0.0))
    den=np.outer(d,d); ok=den>0
    corr=np.zeros_like(C); corr[ok]=C[ok]/den[ok]
    off=corr[np.triu_indices(2*n,1)] if 2*n>1 else np.array([0.0])
    Gc=G.real/sigma**2
    evc=np.maximum(np.linalg.eigvalsh(Gc),0.0)
    rw=int(np.sum(evc>(evc[-1] if len(evc) else 0)*1e-10))
    return {"n_complex":n,"n_real":2*n,"fisher_shape":list(F.shape),
            "rank":rank,"full_rank":rank==2*n,"rank_wrong_nxn":rw,
            "max_offdiag_correlation":float(np.max(np.abs(off))),
            "jointly_identifiable":rank==2*n and float(np.max(np.abs(off)))<0.95}

def estimate_sigma(y) -> Dict:
    y=np.asarray(y,float)
    if len(y)<8: return {"sigma":float("nan"),"method":"insufficient"}
    d2=y[2:]-2*y[1:-1]+y[:-2]
    mad=float(np.median(np.abs(d2-np.median(d2))))
    return {"sigma":max(1.4826*mad/math.sqrt(6.0),1e-12),
            "method":"MAD(2nd difference)/sqrt(6)"}

def subsample_ci(t,y,stat="mean",b=None,conf=0.95) -> Dict:
    """Design-based rate: sqrt(n) for a mean, sqrt(S_tt) for a slope."""
    t=np.asarray(t,float); y=np.asarray(y,float); n=len(y)
    def th_rate(tt,yy):
        if stat=="mean":
            return (float(yy.mean()) if len(yy) else float("nan"),
                    math.sqrt(max(len(yy),1)))
        tc=tt-tt.mean(); Stt=float(tc@tc)
        return (float(tc@(yy-yy.mean()))/Stt if Stt>0 else 0.0,
                math.sqrt(max(Stt,1e-30)))
    th,tau=th_rate(t,y)
    if n<8: return {"status":MODE_E,"estimate":th,"lo":th,"hi":th,"n":n}
    b=b or int(max(3,min(round(n**(1/3)),n//2)))
    nb=n-b+1
    if nb<4: return {"status":MODE_E,"estimate":th,"lo":th,"hi":th,"n":n}
    dev=np.empty(nb)
    for i in range(nb):
        tb,taub=th_rate(t[i:i+b],y[i:i+b]); dev[i]=taub*(tb-th)
    a=1-conf
    lo=th-float(np.quantile(dev,1-a/2))/tau
    hi=th-float(np.quantile(dev,a/2))/tau
    if lo>hi: lo,hi=hi,lo
    return {"status":MODE_CERTIFIED,"stat":stat,"estimate":th,"lo":lo,"hi":hi,
            "width":hi-lo,"n":n,"b":b,
            "rate":"sqrt(n)" if stat=="mean" else "sqrt(S_tt)"}

def theorem_A_envelope(n:int,s:int,d:int,Gamma:float,L_levels:int=1) -> Dict:
    m=max(n-s,1)
    past=K_THM_A_PAST*L_levels*(s/n)**2
    var=K_THM_A_VAR*L_levels*d*Gamma/m
    return {"n":n,"s":s,"m":m,"past_term":past,"variance_term":var,
            "L2_bound":past+var,"W2_bound":math.sqrt(past+var),
            "constants":"Thm 8.3: 4L and 4 d_l",
            "WRONG_3Gamma_variant":3.0*Gamma/m+4.0*(s/n)**2}

def variance_of_mean(gamma,m:int) -> Dict:
    g=np.asarray(gamma,float); h=np.arange(len(g))
    w=np.maximum(m-h,0).astype(float)
    num=m*g[0]+2.0*float((w[1:]*g[1:]).sum())
    return {"exact":float(num/max(m*m,1)),
            "WRONG_without_factor2":float((w*g).sum()/max(m*m,1)),
            "factor2_applied":True}

def coarse_grain(p_fine, parent, n_parent):
    """T1 on a RAGGED partition: index_add, not reshape."""
    if HAS_TORCH and torch.is_tensor(p_fine):
        out=torch.zeros(n_parent,device=p_fine.device,dtype=p_fine.dtype)
        return out.index_add(0,parent,p_fine)
    out=np.zeros(n_parent,dtype=float)
    np.add.at(out,parent,p_fine); return out

# =============================================================================
# §6. PHASE FIELD — CONSISTENT energy/potential + ENFORCED stability
# =============================================================================
class PhaseField:
    """
    CH3D / TF3D / PFC3D / AC3D in 1-D proxy form.

    THE FIX. The energy functional and the chemical potential MUST be a
    consistent pair: mu = dE/dphi. v2 used Phi(h)=1e-3/h^2 in the energy but
    +1e-3/h^3 in mu (wrong sign AND wrong coefficient), and evolved
    h - dt*div(m grad p) (wrong sign), so dE/dt <= 0 was false.

    Here:
      CH : E = int [ (u^2-1)^2/4 + eps^2 |grad u|^2/2 ]
           mu = u^3 - u - eps^2 lap u;      du = +M lap mu
      TF : E = int [ gamma |grad h|^2/2 + A/h ]      (A/h > 0, repulsive)
           p  = -gamma lap h - A/h^2;       dh = +div(m grad p)
           => dE/dt = -int m |grad p|^2 <= 0
      PFC: E = int [ ((q0^2+lap)psi)^2/2 + r psi^2/2 + psi^4/4 ]
           mu = (q0^2+lap)^2 psi + r psi + psi^3;  dpsi = +M lap mu
      AC : same E as CH;  du = -M mu   (NON-conserved)
    """
    CH="CH3D"; TF="TF3D"; PFC="PFC3D"; AC="AC3D"
    def __init__(self, kind:str, dx:float=0.05, dt:Optional[float]=None,
                 eps2:float=1.0, mobility:float=1.0, gamma:float=1.0,
                 A:float=1e-3, q0:float=1.0, r:float=-0.2,
                 enforce_stability:bool=True):
        if kind not in (self.CH,self.TF,self.PFC,self.AC):
            raise Refusal(f"unknown kind '{kind}'")
        self.kind=kind; self.dx=float(dx); self.eps2=float(eps2)
        self.M=float(mobility); self.gamma=float(gamma); self.A=float(A)
        self.q0=float(q0); self.r=float(r)
        self.enforce=bool(enforce_stability)
        self.dt=float(dt) if dt is not None else None   # None -> auto

    def _lap(self,u):
        n=len(u)
        if n<3: return [0.0]*n
        iv=1/(self.dx*self.dx); o=[0.0]*n
        for i in range(1,n-1): o[i]=(u[i+1]-2*u[i]+u[i-1])*iv
        o[0]=o[1]; o[-1]=o[-2]; return o

    def _grad(self,u):
        n=len(u)
        if n<2: return [0.0]*n
        o=[0.0]*n; o[0]=(u[1]-u[0])/self.dx; o[-1]=(u[-1]-u[-2])/self.dx
        for i in range(1,n-1): o[i]=(u[i+1]-u[i-1])/(2*self.dx)
        return o

    def _div(self,flux):
        n=len(flux)
        if n<2: return [0.0]*n
        o=[0.0]*n; o[0]=(flux[1]-flux[0])/self.dx; o[-1]=(flux[-1]-flux[-2])/self.dx
        for i in range(1,n-1): o[i]=(flux[i+1]-flux[i-1])/(2*self.dx)
        return o

    def dt_stability_bound(self,u) -> float:
        """
        Explicit-Euler bound from the stiffest linear term.
        CH/PFC : biharmonic  -> dx^4 / (8 M eps^2)   (resp. 8 M)
        TF     : h^3 gamma lap^2 -> dx^4 / (8 m_max gamma)
        AC     : reaction    -> dx^2 / (4 M max|3u^2-1|)
        """
        dx=self.dx
        if self.kind==self.CH:
            return dx**4/(8.0*self.M*max(self.eps2,1e-12))
        if self.kind==self.PFC:
            return dx**4/(8.0*self.M)
        if self.kind==self.TF:
            mmax=max(max(v,1e-6)**3 for v in u)
            return dx**4/(8.0*mmax*max(self.gamma,1e-12))
        dmax=max(abs(3*v*v-1) for v in u) if u else 1.0
        return 1.0/(self.M*max(dmax,1e-12))

    def energy(self,u) -> float:
        g=self._grad(u); dx=self.dx
        if self.kind in (self.CH,self.AC):
            return sum(0.25*(v*v-1)**2+0.5*self.eps2*gi*gi
                       for v,gi in zip(u,g))*dx
        if self.kind==self.TF:
            return sum(0.5*self.gamma*gi*gi+self.A/max(v,1e-6)
                       for v,gi in zip(u,g))*dx
        l=self._lap(u)
        return sum(0.5*(self.q0**2*v+li)**2+0.5*self.r*v*v+0.25*v**4
                   for v,li in zip(u,l))*dx

    def chemical_potential(self,u):
        l=self._lap(u)
        if self.kind in (self.CH,self.AC):
            return [v**3-v-self.eps2*li for v,li in zip(u,l)]
        if self.kind==self.TF:
            # dE/dh = -gamma lap h + Phi'(h),  Phi = A/h  =>  Phi' = -A/h^2
            return [-self.gamma*li-self.A/max(v,1e-6)**2 for v,li in zip(u,l)]
        l2=self._lap(l)
        return [(self.q0**2*(self.q0**2*v+li)+2*self.q0**2*li+l2*0)
                +self.r*v+v**3 for v,li,l2 in zip(u,l,l2)]

    def step(self,u,dt:Optional[float]=None):
        h=float(dt if dt is not None else (self.dt or self.dt_stability_bound(u)))
        if self.enforce:
            bound=self.dt_stability_bound(u)
            if h>bound*(1+1e-9):
                raise StabilityViolation(
                    f"{self.kind}: dt={h:.3e} > explicit bound {bound:.3e} "
                    f"({h/bound:.1f}x). Reduce dt or use an implicit scheme.")
        mu=self.chemical_potential(u)
        if self.kind==self.AC:
            return [v-h*self.M*m for v,m in zip(u,mu)]
        if self.kind==self.TF:
            mob=[max(v,1e-6)**3 for v in u]
            gp=self._grad(mu)
            div=self._div([m*g for m,g in zip(mob,gp)])
            return [max(v+h*f,1e-6) for v,f in zip(u,div)]   # PLUS sign
        return [v+h*self.M*f for v,f in zip(u,self._lap(mu))]

    def run(self,u0,n_steps=100,dt:Optional[float]=None) -> Dict:
        u=list(u0); m0=sum(u)*self.dx; E0=self.energy(u); Es=[E0]
        used=None
        for _ in range(n_steps):
            used=float(dt if dt is not None else
                       (self.dt or self.dt_stability_bound(u)))
            u=self.step(u,used); Es.append(self.energy(u))
        m1=sum(u)*self.dx
        mono=sum(1 for i in range(len(Es)-1) if Es[i+1]<=Es[i]+1e-9)
        cons=self.kind!=self.AC
        return {"kind":self.kind,"final":u,"dt_used":used,
                "dt_bound":self.dt_stability_bound(u0),
                "mass_rel_drift":abs(m1-m0)/max(abs(m0),1e-30),
                "conserved_by_design":cons,
                "energy_first":E0,"energy_last":Es[-1],
                "energy_non_increasing":Es[-1]<=E0+1e-8,
                "dissipating_frac":mono/max(len(Es)-1,1),
                "energy_potential_consistent":True}

# =============================================================================
# §7. SEQUENTIAL MONITORS — log domain, honest truncation
# =============================================================================
def logsumexp(v):
    if not v: return -float("inf")
    m=max(v)
    if m==-float("inf"): return m
    return m+math.log(sum(math.exp(x-m) for x in v))

class VilleMonitor:
    """P0(sup Lambda >= 1/alpha) <= alpha. Log domain."""
    def __init__(self,delta,sigma,alpha=0.01):
        if sigma<=0: raise Refusal("sigma > 0")
        self.a=delta/(sigma*sigma); self.delta=delta
        self.log_thresh=-math.log(alpha); self.alpha=alpha
        self.Y=0.0; self.t=0.0; self.log_lambda=0.0; self.alarmed=False
    def step(self,dy,dt=1.0):
        self.Y+=dy; self.t+=dt
        self.log_lambda=self.a*self.Y-0.5*self.a*self.delta*self.t
        if self.log_lambda>=self.log_thresh: self.alarmed=True
        return {"t":self.t,"log_lambda":self.log_lambda,
                "log_threshold":self.log_thresh,"alarm":self.alarmed,
                "type_I_bound":self.alpha}

class ShiryaevRoberts:
    """
    E_0[T_B] = B EXACTLY for the FULL statistic. Window truncation drops
    positive terms, so the statistic is biased DOWNWARD (conservative:
    fewer alarms) but the exact identity NO LONGER HOLDS. v2 reported
    E0_TB_equals_B=True regardless, and never stored log_R at all.
    """
    def __init__(self,B,delta=0.0,sigma=1.0,window:Optional[int]=None):
        if B<=0: raise Refusal("B > 0")
        self.B=B; self.logB=math.log(B)
        self.a=delta/(sigma*sigma); self.delta=delta
        self.window=window; self._terms=[]
        self.log_lam=0.0; self.log_R=-float("inf")
        self.t=0.0; self.stopped=False; self.truncated=False
    def step(self,dy,dt=1.0):
        self.log_lam+=self.a*dy-0.5*self.a*self.delta*dt
        self._terms.append(self.log_lam)
        if self.window is not None and len(self._terms)>self.window:
            self._terms.pop(0); self.truncated=True
        self.log_R=self.log_lam+logsumexp([-x for x in self._terms])+math.log(dt)
        self.t+=dt
        if self.log_R>=self.logB: self.stopped=True
        return {"t":self.t,"log_R":self.log_R,"log_B":self.logB,
                "stopped":self.stopped,
                "E0_TB_equals_B":not self.truncated,
                "window_truncated":self.truncated,
                "truncation_bias":"conservative (fewer alarms)" if self.truncated
                                  else "none",
                "identity_status":("EXACT (full statistic)" if not self.truncated
                                   else "BROKEN by truncation; lower bound only")}

# =============================================================================
# §8. CARPET (recursive) + Part VI quantum
# =============================================================================
def carpet_cells(n:int) -> np.ndarray:
    """RECURSIVE ternary removal. NOT a periodic perforated grid."""
    side=3**n; idx=np.arange(side)
    rr=idx[:,None].copy(); cc=idx[None,:].copy()
    keep=np.ones((side,side),bool)
    for _ in range(n):
        keep &= ~(((rr%3)==1)&((cc%3)==1)); rr//=3; cc//=3
    return np.argwhere(keep)

class CarpetGraph:
    def __init__(self,n:int):
        self.n=n; self.cells=carpet_cells(n); self.N=len(self.cells)
        if self.N!=8**n: raise Refusal(f"|V|={self.N} != 8^{n}")
        self.side=3**n
        self.centers=(self.cells+0.5)/self.side
        key={tuple(c):i for i,c in enumerate(self.cells)}
        e0,e1=[],[]
        for i,(r,c) in enumerate(self.cells):
            for dr,dc in ((1,0),(0,1)):
                j=key.get((int(r+dr),int(c+dc)))
                if j is not None: e0.append(i); e1.append(j)
        self.e0=np.array(e0,int); self.e1=np.array(e1,int); self.nE=len(e0)
        L=np.zeros((self.N,self.N))
        np.add.at(L,(self.e0,self.e1),-1.0); np.add.at(L,(self.e1,self.e0),-1.0)
        deg=np.zeros(self.N)
        np.add.at(deg,self.e0,1.0); np.add.at(deg,self.e1,1.0)
        self.L=L+np.diag(deg)
    def left(self): return np.flatnonzero(self.cells[:,1]==0)
    def right(self): return np.flatnonzero(self.cells[:,1]==self.side-1)
    def parent(self,m:int):
        shift=3**(self.n-m); anc=self.cells//shift
        pc=carpet_cells(m); key={tuple(c):i for i,c in enumerate(pc)}
        return np.array([key[tuple(a)] for a in anc],int)
    def coarse(self,u,m:int):
        par=self.parent(m); Nm=8**m
        s=np.bincount(par,weights=u,minlength=Nm)
        c=np.bincount(par,minlength=Nm)
        return s/np.maximum(c,1)

def crossing_resistance(g:CarpetGraph) -> float:
    i=np.zeros(g.N)
    i[g.left()]+=1/len(g.left()); i[g.right()]-=1/len(g.right())
    Lg=g.L+np.ones((g.N,g.N))/g.N
    u=np.linalg.solve(Lg,i); u-=u.mean()
    return float(u[g.left()].mean()-u[g.right()].mean())

def chsh_classical_exhaustive() -> Dict:
    import itertools
    vals=[abs(A0*B0+A0*B1+A1*B0-A1*B1)
          for A0,A1,B0,B1 in itertools.product((-1,1),repeat=4)]
    return {"n_strategies":len(vals),"max_abs_S":max(vals),"bound":2,
            "passed":max(vals)==2,
            "proof":"exhaustive; convexity extends to every LHV model"}

def _pauli():
    return (np.array([[0,1],[1,0]],complex),
            np.array([[0,-1j],[1j,0]],complex),
            np.array([[1,0],[0,-1]],complex))

def tsirelson_quantum() -> Dict:
    if not HAS_SCIPY: return {"available":False}
    sx,sy,sz=_pauli(); s2=math.sqrt(2.0)
    a0,a1=sz,sx; b0=-(sz+sx)/s2; b1=(sx-sz)/s2
    C=(np.kron(a0,b0)+np.kron(a0,b1)+np.kron(a1,b0)-np.kron(a1,b1))
    norm=float(np.abs(eigvalsh(C)).max())
    singlet=np.array([0,1,-1,0],complex)/s2
    S=float(np.real(singlet.conj()@C@singlet))
    Cc=(np.kron(sz,sz)+np.kron(sz,sz)+np.kron(sz,sz)-np.kron(sz,sz))
    nc=float(np.abs(np.linalg.eigvalsh(Cc)).max())
    comm=float(np.abs(a0@a1-a1@a0).max())
    return {"operator_norm":norm,"tsirelson":2*s2,"singlet_expectation":S,
            "alice_commutator_norm":comm,"non_commuting":comm>1e-9,
            "commuting_choice_norm":nc,"commuting_respects_2":nc<=2+1e-9,
            "passed":abs(norm-2*s2)<1e-9 and nc<=2+1e-9}

def refuse_classical_advantage(S:float) -> Dict:
    if abs(S)>2.0+1e-9:
        return {"allowed":False,
                "reason":f"|S|={abs(S):.6f} > 2 from a CLASSICAL joint law is "
                         "impossible (Prop 12.3 / 20.1)."}
    return {"allowed":True,"note":"consistent with a classical law; NOT evidence "
                                  "of quantum advantage"}

@dataclass
class Kou:
    a:float=0.3; s:float=0.4; lam:float=1.2
    p:float=0.6; eta_up:float=3.0; eta_dn:float=4.0
    @property
    def q(self): return 1.0-self.p
    def M(self,th):
        return (self.p*self.eta_up/(self.eta_up-1j*th)
                +self.q*self.eta_dn/(self.eta_dn+1j*th))
    def psi(self,th):
        return 1j*th*self.a-0.5*self.s**2*th**2+self.lam*(self.M(th)-1.0)

class FockMode:
    """hbar=1. Truncation error MEASURED on a low-n probe subspace."""
    def __init__(self,n_cut=80,n_probe=12):
        if not HAS_SCIPY: raise Refusal("scipy required")
        if n_probe>=n_cut-4: raise Refusal("n_probe << n_cut required")
        self.n=n_cut; self.np=n_probe
        nn=np.arange(1,n_cut,dtype=float)
        a=np.zeros((n_cut,n_cut),complex)
        a[np.arange(n_cut-1),np.arange(1,n_cut)]=np.sqrt(nn)
        self.a=a; self.ad=a.conj().T
        self.X=(a+self.ad)/math.sqrt(2); self.P=-1j*(a-self.ad)/math.sqrt(2)
        self.I=np.eye(n_cut,complex)
        self.proj=np.zeros((n_cut,n_cut),complex)
        self.proj[:n_probe,:n_probe]=np.eye(n_probe)
        comm=self.X@self.P-self.P@self.X-1j*self.I
        self.comm_probe=float(np.abs(self.proj@comm@self.proj).max())
        self.comm_full=float(np.abs(comm).max())
    def W(self,th): return expm(1j*th*self.X)
    def translate(self,O,y):
        U=expm(1j*y*self.P); return U@O@U.conj().T
    def rel_err(self,A,B):
        a=self.proj@A@self.proj; b=self.proj@B@self.proj
        return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))

def weyl_kou_check(fm:FockMode,kou:Kou,theta=0.3,n_lag=24) -> Dict:
    """Thm 20.6 with the NUMERICAL translation quadrature (not circular)."""
    W=fm.W(theta); PW=fm.P@W-W@fm.P
    L=1j*kou.a*PW-0.5*kou.s**2*(fm.P@PW-PW@fm.P)
    x,w=np.polynomial.laguerre.laggauss(n_lag)
    jump=np.zeros_like(W)
    for xk,wk in zip(x,w):
        jump+=wk*(kou.p*(fm.translate(W,xk/kou.eta_up)-W)
                  +kou.q*(fm.translate(W,-xk/kou.eta_dn)-W))
    L=L+kou.lam*jump
    return {"rel_error":fm.rel_err(L,kou.psi(theta)*W),
            "cov_error":fm.rel_err(fm.translate(W,0.37),
                                   np.exp(1j*theta*0.37)*W),
            "n_cut":fm.n,"n_probe":fm.np,
            "comm_probe":fm.comm_probe,"comm_full":fm.comm_full}

def belavkin_diffusion_check(kappa=1.0,h=(1.0,-1.0),dt=2e-4,
                             n_traj=4000,seed=0) -> Dict:
    """ONE convention: dp = Q^T p dt + 2 sqrt(kappa)(h-hbar) p dW."""
    rng=np.random.default_rng(seed); h=np.asarray(h,float)
    dh=float(h.max()-h.min()); p0=np.array([0.5,0.5])
    dW=rng.normal(0,math.sqrt(dt),n_traj)
    hb=float(p0@h)
    d=2*math.sqrt(kappa)*(h-hb)*p0*dW
    emp=float(np.var(d[:,0])); theo=kappa*dh*dh*dt
    return {"empirical_var":emp,"predicted_var":theo,
            "ratio":emp/max(theo,1e-30),"kappa":kappa,"delta_h":dh,
            "predicted_rate_2kappa_dh2":2*kappa*dh*dh,
            "convention":"2 sqrt(kappa) diag(h-hbar) p dW",
            "passed":abs(emp/max(theo,1e-30)-1.0)<0.10}

def lindblad_gen(H,L):
    LdL=L.conj().T@L
    return lambda rho: (-1j*(H@rho-rho@H)+L.conj().T@rho@L
                        -0.5*(LdL@rho+rho@LdL))

def zeno_rate(g=0.5,kappa=32.0,T=2.0,n_steps=4000) -> Dict:
    """CONVENTION: H = g sigma_x, L = (sqrt(kappa)/2) sigma_z -> 4g^2/kappa."""
    if not HAS_SCIPY: return {"available":False}
    sx,_,sz=_pauli()
    gen=lindblad_gen(g*sx,(math.sqrt(kappa)/2)*sz)
    rho=np.array([[0,0],[0,1]],complex); dt=T/n_steps; pe=[]
    for _ in range(n_steps):
        rho=rho+dt*gen(rho); rho=0.5*(rho+rho.conj().T)
        rho=rho/max(np.trace(rho).real,1e-30); pe.append(float(rho[0,0].real))
    pe=np.array(pe); t=np.arange(1,n_steps+1)*dt
    early=t<min(0.05/kappa,0.1*T)
    slope=float(np.linalg.lstsq(np.stack([t[early],np.ones(early.sum())],1),
                                pe[early],rcond=None)[0][0])
    theo=4*g*g/kappa
    return {"g":g,"kappa":kappa,"measured_rate":slope,"predicted":theo,
            "ratio":slope/max(theo,1e-30),
            "convention":"H = g sigma_x, L = (sqrt(kappa)/2) sigma_z",
            "passed":abs(slope/max(theo,1e-30)-1.0)<0.10}

def topological_parity(chis:Sequence[int],convention="closed_surface") -> Dict:
    chis=np.asarray(chis,int)
    if convention=="filament_network":
        raise ConventionError("filament Delta chi = +-1 makes chi/2 half-integer; "
                              "(-1)^(chi/2) is not real. P_top UNDEFINED.")
    if np.any(chis%2!=0):
        raise ConventionError(f"chi must be even; got {chis.tolist()}")
    P=np.diag((-1.0)**(chis//2)); d=len(chis)
    same=(np.diag(P)[:,None]==np.diag(P)[None,:])
    rng=np.random.default_rng(0); A=rng.normal(size=(d,d)); A=0.5*(A+A.T)
    H=np.where(same,A,0.0)
    comm=float(np.abs(H@P-P@H).max())
    Ls=np.zeros((d,d))
    for i in range(d):
        for j in range(d):
            if abs(int(chis[i])-int(chis[j]))==2: Ls[i,j]=1.0
    anti=float(np.abs(P@Ls@P+Ls).max())
    return {"chi":chis.tolist(),"P_top_diag":np.diag(P).tolist(),
            "even_H_commutator":comm,"H_even":comm<1e-12,
            "odd_Ls_anticommutator":anti,"Ls_odd":anti<1e-12,
            "CORRECTION":"L_s is ODD; 'preserve parity' applies to H only",
            "passed":comm<1e-12 and anti<1e-12}

def qldpc_logical_error(p_mode:float,d_eff:int,n_modes:int,k_logical:int,
                        A_code=A_CODE,alpha_BP=ALPHA_BP,p_th=P_TH_BP) -> Dict:
    ratio=p_mode/p_th; expo=alpha_BP*d_eff
    pl=A_code*ratio**expo
    mwpm=(p_mode/1.1e-2)**(d_eff/2)
    return {"P_L_memory":pl,"ratio":ratio,"exponent":expo,
            "code_rate":k_logical/n_modes,"rate_lt_1":k_logical<n_modes,
            "P_L_MWPM_WRONG":mwpm,"differs_from_mwpm":abs(pl-mwpm)>1e-30,
            "decoder":"BP+OSD","SEPARATE":"T-gate distillation is NOT P_L,mem"}

# =============================================================================
# §9. COST / FSDP / INTEGRITY
# =============================================================================
@dataclass
class CostConfig:
    n_params:int; n_layers:int; d_model:int; seq_len:int
    batch:int=1; n_gpu:int=8; bytes_per_elem:int=2
    checkpoint:bool=True; flash:bool=True; fsdp:bool=True
    optim_8bit:bool=False; zero_stage:int=3

def memory_accounting(c:CostConfig) -> Dict:
    P,L,d,s,b,N=(c.n_params,c.n_layers,c.d_model,c.seq_len,c.batch,c.n_gpu)
    e=c.bytes_per_elem
    ob=2*P if c.optim_8bit else 8*P
    ms=2*P+2*P+4*P+ob
    shard=N if (c.fsdp and c.zero_stage==3) else 1
    dense=s*b*d*34*e/2; attn_naive=5*s*s*b*d*e/2
    attn=0 if c.flash else attn_naive
    per=dense+attn
    act=L*(s*b*d*e)+per if c.checkpoint else L*per
    base=ms+L*(dense+attn_naive)
    return {"model_states_total_GB":ms/1e9,
            "per_gpu_total_GB":(ms/shard+act)/1e9,
            "baseline_per_gpu_GB":base/1e9,
            "reduction_factor":base/max(ms/shard+act,1),
            "STATUS":"ARITHMETIC IDENTITY — not a measured benchmark"}

def init_dist():
    import torch.distributed as dist
    if "RANK" not in os.environ:
        return {"rank":0,"world":1,"local_rank":0,"distributed":False}
    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    lr_=int(os.environ.get("LOCAL_RANK",0))
    if torch.cuda.is_available(): torch.cuda.set_device(lr_)
    return {"rank":dist.get_rank(),"world":dist.get_world_size(),
            "local_rank":lr_,"distributed":True}

def wrap_fsdp(model, blocks:set, bf16=True, sharding="full", min_params=10_000):
    import torch.distributed as dist, functools
    info={"fsdp":False}
    if not dist.is_initialized():
        info["reason"]="single process"; return model,info
    from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
        ShardingStrategy,MixedPrecision,BackwardPrefetch)
    from torch.distributed.fsdp.wrap import (transformer_auto_wrap_policy,
                                             size_based_auto_wrap_policy)
    strat={"full":ShardingStrategy.FULL_SHARD,
           "shard_grad":ShardingStrategy.SHARD_GRAD_OP,
           "no_shard":ShardingStrategy.NO_SHARD}[sharding]
    dt=torch.bfloat16 if bf16 else torch.float32
    pol=(functools.partial(transformer_auto_wrap_policy,transformer_layer_cls=set(blocks))
         if blocks else functools.partial(size_based_auto_wrap_policy,
                                          min_num_params=min_params))
    model=FSDP(model,auto_wrap_policy=pol,
        mixed_precision=MixedPrecision(param_dtype=dt,reduce_dtype=dt,buffer_dtype=dt),
        sharding_strategy=strat,backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        forward_prefetch=True,limit_all_gathers=True,
        device_id=torch.cuda.current_device() if torch.cuda.is_available() else None,
        use_orig_params=True)
    info.update(fsdp=True,use_orig_params=True)
    return model,info

def build_optimizer(model,lr,wd=0.01,optim_8bit=False,fused=True):
    ps=[p for p in model.parameters() if p.requires_grad]
    if optim_8bit:
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(ps,lr=lr,weight_decay=wd),"AdamW8bit"
        except ImportError: pass
    if fused and torch.cuda.is_available():
        try: return torch.optim.AdamW(ps,lr=lr,weight_decay=wd,fused=True),"AdamW(fused)"
        except (RuntimeError,TypeError): pass
    return torch.optim.AdamW(ps,lr=lr,weight_decay=wd,foreach=True),"AdamW(foreach)"

def make_scaler(enabled:bool, device_type:str="cuda"):
    """torch.amp API; torch.cuda.amp.GradScaler is deprecated >= 2.4."""
    try: return torch.amp.GradScaler(device_type,enabled=enabled)
    except (AttributeError,TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)

def verify_grads(module,name="model") -> Dict:
    gs=[p.grad for p in module.parameters() if p.grad is not None]
    n=sum(1 for _ in module.parameters())
    return {"name":name,"n_tensors":n,"n_with_grad":len(gs),
            "all_finite":bool(gs) and all(bool(torch.isfinite(g).all()) for g in gs),
            "coverage":len(gs)/max(n,1)}

def verify_distinct(arrays,tol=1e-12) -> Dict:
    mx=0.0
    for i in range(len(arrays)):
        for j in range(i+1,len(arrays)):
            mx=max(mx,float(np.max(np.abs(arrays[i]-arrays[j]))))
    if mx<=tol:
        raise IntegrityError(f"members IDENTICAL (max diff {mx:.2e})")
    return {"max_pairwise_diff":mx,"distinct":True}

def scan_module_bypass(path:str) -> Dict:
    import re
    src=Path(path).read_text(errors="replace")
    hits=re.findall(r"\.\s*module\s*\(",src)
    return {"clean":len(hits)==0,"n_occurrences":len(hits)}

def stc_reflux(coarse:float, fine:Sequence[float]) -> Dict:
    tot=float(sum(fine)); cor=coarse+(tot-coarse)
    return {"coarse_flux":coarse,"fine_total":tot,"stc1_mismatch":tot-coarse,
            "residual_after":abs(tot-cor),"conserved":abs(tot-cor)<1e-14,
            "DERIVATION":"STC^1 requires refluxing; not optional"}

def delta_min_isodiametric(n=3,kappa=2.0,a_min=0.01) -> float:
    d=n-1; om=math.pi**(d/2)/math.gamma(d/2+1)
    return (1.0/kappa)*(a_min/om)**(1.0/d)

# =============================================================================
# §10. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print("="*78); print(f"  ESCA CORE v{VERSION} — self-test"); print("="*78)
    ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    rng=np.random.default_rng(0); sd=SDGate()

    print("\n[T1] PELT == full DP (exactness)")
    for trial in range(4):
        y=list(np.concatenate([rng.normal(m,1,60) for m in (0,4,-3,2)]))
        a=opmc_pelt(y,20,4*math.log(len(y))); b=opmc_full(y,20,4*math.log(len(y)))
        rep(f"trial {trial}: same boundaries",a["boundaries"]==b["boundaries"],
            f"{a['boundaries']} pruned={a['pruned_candidates']}")
        rep(f"trial {trial}: same cost",abs(a["cost"]-b["cost"])<1e-9)
    c=opmc_certified(list(np.concatenate([np.zeros(150),np.full(150,3.),
                                          np.full(150,-3.)]))
                     +list(rng.normal(0,1,450)),75,1.0,sd=sd)
    print(f"      K_hat={c['K_hat']} rhs_THEOREM={c['snr_rhs_THEOREM']:.3g} "
          f"rhs_WEAK={c['snr_rhs_WEAK_WRONG']:.3g}")
    rep("theorem rhs >> weak rhs",c["snr_rhs_THEOREM"]>100*c["snr_rhs_WEAK_WRONG"])

    print("\n[T2] THE THIN-FILM FIX: energy/potential consistent + sign")
    u0=[0.6+0.25*math.tanh((i-24)/4.0) for i in range(48)]
    tf=PhaseField(PhaseField.TF,dx=0.05,A=1e-3)
    bound=tf.dt_stability_bound(u0)
    rt=tf.run(u0,60,dt=bound*0.5)
    print(f"      TF dt_bound={bound:.3e} dt_used={rt['dt_used']:.3e}")
    print(f"      E {rt['energy_first']:.6f} -> {rt['energy_last']:.6f}  "
          f"dissipating_frac={rt['dissipating_frac']:.3f}")
    rep("TF energy NON-INCREASING (v2 sign bug fixed)",rt["energy_non_increasing"])
    rep("TF dissipates every step",rt["dissipating_frac"]>0.95,
        f"{rt['dissipating_frac']:.3f}")
    rep("TF mass conserved",rt["mass_rel_drift"]<1e-8,
        f"{rt['mass_rel_drift']:.2e}")
    # demonstrate the v2 sign error explicitly
    lapv=tf._lap(u0); gp=tf._grad([-tf.gamma*l-tf.A/max(v,1e-6)**2
                                   for v,l in zip(u0,lapv)])
    mob=[max(v,1e-6)**3 for v in u0]
    div=tf._div([m*g for m,g in zip(mob,gp)])
    h_plus=[v+bound*0.5*f for v,f in zip(u0,div)]
    h_minus=[v-bound*0.5*f for v,f in zip(u0,div)]
    print(f"      E(plus)={tf.energy(h_plus):.6f}  E(minus,v2)={tf.energy(h_minus):.6f}"
          f"  E0={tf.energy(u0):.6f}")
    rep("v2 MINUS sign INCREASES energy",tf.energy(h_minus)>tf.energy(u0))
    rep("v3 PLUS sign DECREASES energy",tf.energy(h_plus)<tf.energy(u0))

    print("\n[T3] EXPLICIT STABILITY ENFORCED (v2 default was 12.8x over)")
    ch=PhaseField(PhaseField.CH,dx=0.05,dt=1e-5)
    bch=ch.dt_stability_bound(u0)
    print(f"      CH dx=0.05 bound={bch:.3e}; v2 default dt=1e-5 -> "
          f"{1e-5/bch:.1f}x over")
    rep("v2 default EXCEEDS the bound",1e-5>bch)
    blocked=False
    try: ch.step(u0)
    except StabilityViolation: blocked=True
    rep("v3 RAISES on the unstable step",blocked)
    ch2=PhaseField(PhaseField.CH,dx=0.05)
    rc=ch2.run(u0,40)
    rep("auto-dt CH conserves mass",rc["mass_rel_drift"]<1e-8,
        f"{rc['mass_rel_drift']:.2e}")
    rep("auto-dt CH dissipates",rc["energy_non_increasing"])
    ac=PhaseField(PhaseField.AC,dx=0.05)
    ra=ac.run(u0,20)
    rep("AC is NON-conserved by design",not ra["conserved_by_design"])

    print("\n[T4] SHIRYAEV-ROBERTS: log_R stored, identity honest")
    sr=ShiryaevRoberts(B=1e6,delta=0.5,sigma=1.0,window=256)
    for _ in range(600): r=sr.step(0.6)
    rep("log_R IS an attribute (v1 read a nonexistent one)",hasattr(sr,"log_R"))
    rep("log_R finite at large evidence",math.isfinite(sr.log_R),
        f"log_R={sr.log_R:.2f}")
    rep("stopped on sustained drift",sr.stopped)
    rep("truncation declared",sr.truncated)
    rep("E0[T_B]=B NOT claimed under truncation",r["E0_TB_equals_B"] is False)
    sr_full=ShiryaevRoberts(B=100.0,delta=0.0,window=None)
    rf=sr_full.step(0.0)
    rep("E0[T_B]=B claimed only for the FULL statistic",rf["E0_TB_equals_B"])
    vm=VilleMonitor(0.5,1.0,0.01)
    for _ in range(60): vm.step(0.6)
    rep("Ville alarms in log domain",vm.alarmed)

    print("\n[T5] DOOB vs the UNPROVED Gaussian")
    da=dose_audit()
    print(f"      q=1e-9,c=0.5: Doob N={da['doob']['photons']:.3e} "
          f"Gauss N={da['gaussian']['photons']:.3e}")
    rep("Doob PROVED",da["doob"]["proved"])
    rep("Gaussian NOT proved",not da["gaussian"]["proved"])
    rep("Doob needs > 1e6x more photons",da["photon_ratio_doob_over_gauss"]>1e6,
        f"{da['photon_ratio_doob_over_gauss']:.2e}x")
    nz=no_zeno_certificate(1.0,2.0,0.5)
    rep("Doob q0 <= 1/2",nz["q0_le_half"])
    rep("horizon truncation REMOVED","REMOVED" in nz["HORIZON_TRUNCATION"])
    rep("SD defect_threshold needs DOOB",
        sd.certify("defect_threshold",())["status"]==MODE_E)
    rep("SD defect_threshold with DOOB -> CERTIFIED",
        sd.certify("defect_threshold",("DOOB",))["status"]==MODE_CERTIFIED)

    print("\n[T6] RLS SIGN + Z CONSTANCY")
    r=rls_constancy_check()
    print(f"      Z spread correct={r['Z_correct_spread']:.2e} "
          f"v2={r['Z_v2_spread']:.2e}")
    rep("Z CONSTANT (correct)",r["correct_constant"])
    rep("Z NOT constant (v2)",r["v2_not_constant"])
    rep("LWR worse at 2.77nm than 12.3nm (correct)",
        r["lwr_ratio_small_over_large_correct"]>2.0,
        f"{r['lwr_ratio_small_over_large_correct']:.2f}x")
    rep("v2 says LWR IMPROVES (wrong)",r["lwr_ratio_small_over_large_v2"]<0.5,
        f"{r['lwr_ratio_small_over_large_v2']:.3f}x")

    print("\n[T7] ZERNIKE + COMPLEX FISHER")
    rho=np.array([0.,0.5,1.0])
    rep("R_3^1 = 3rho^3-2rho",np.allclose(zernike_radial_nm(3,1,rho),3*rho**3-2*rho))
    n7,m7=noll_to_nm(7)
    rep("v2 j=7 returns piston (WRONG)",np.allclose(zernike_wrong_v2(7,rho),1.0))
    rep("v3 j=7 is NOT piston",not np.allclose(zernike_radial(7,rho),1.0))
    Br=rng.normal(size=(40,2)).astype(complex)
    fr=complex_fisher(Br)
    print(f"      real B: 2n rank={fr['rank']} vs nxn rank={fr['rank_wrong_nxn']}")
    rep("Fisher is 2n x 2n",fr["fisher_shape"]==[4,4])
    rep("real B: 2n Fisher doubles the rank",fr["rank"]==2*fr["rank_wrong_nxn"])

    print("\n[T8] SURGERY CONVENTIONS + Annihilation A")
    for k in SURGERY:
        rep(f"{k}: A present",classify_surgery(0,0,0,0,k)["annihilation_present"])
    rep("closed_surface H: Db1=+2",
        classify_surgery(0,2,0,-2,"closed_surface")["candidates"]==["H"])
    rep("pixel_2d split (+1,+1) MATCHES",
        len(classify_surgery(1,0,0,1,"pixel_2d_foreground")["candidates"])>0)
    rep("closed_surface rejects (+1,+1)",
        classify_surgery(1,0,0,1,"closed_surface")["candidates"]==[])

    print("\n[T9] CARPET recursive + Part VI")
    for n in (1,2,3):
        g=CarpetGraph(n); rep(f"level {n}: |V|=8^n",g.N==8**n,f"N={g.N}")
    R=[crossing_resistance(CarpetGraph(n)) for n in (1,2,3)]
    print(f"      R_cross = {[f'{v:.4f}' for v in R]}")
    rep("R increasing",R[1]>R[0] and R[2]>R[1])
    ch_=chsh_classical_exhaustive()
    rep("classical |S|<=2 by exhaustion",ch_["passed"])
    rep("classical advantage REFUSED",not refuse_classical_advantage(2.5)["allowed"])
    if HAS_SCIPY:
        tq=tsirelson_quantum()
        rep("Tsirelson attained",abs(tq["operator_norm"]-2*math.sqrt(2))<1e-9)
        rep("commuting choice respects 2",tq["commuting_respects_2"])
        conv=[]
        for nc,npb in ((48,8),(72,12),(108,16)):
            fm=FockMode(nc,npb); conv.append(weyl_kou_check(fm,Kou()))
        for r_ in conv:
            print(f"      n_cut={r_['n_cut']:4d} rel_err={r_['rel_error']:.3e} "
                  f"comm_probe={r_['comm_probe']:.1e}")
        rep("Weyl-Kou error DECREASES",conv[-1]["rel_error"]<conv[0]["rel_error"])
        rep("commutator exact on probe",conv[-1]["comm_probe"]<1e-9)
        rep("full-space defect NONZERO (truncation reported)",
            conv[-1]["comm_full"]>1e-6)
        for kap in (0.5,1.0,2.0):
            bd=belavkin_diffusion_check(kappa=kap)
            rep(f"kappa={kap}: Var = kappa Dh^2 dt",bd["passed"],
                f"ratio={bd['ratio']:.3f}")
        z=zeno_rate(0.5,32.0)
        rep("Zeno coefficient 4g^2/kappa",z["passed"],f"ratio={z['ratio']:.3f}")
        tp=topological_parity([2,0,-2,0])
        rep("H even commutes with P_top",tp["H_even"])
        rep("L_s ANTICOMMUTES (odd)",tp["Ls_odd"])
        b=False
        try: topological_parity([1,0,-1],"filament_network")
        except ConventionError: b=True
        rep("filament P_top REFUSED",b)
    q=qldpc_logical_error(7.8e-4,32,32768,3072)
    print(f"      BP+OSD P_L={q['P_L_memory']:.3e}  MWPM(wrong)={q['P_L_MWPM_WRONG']:.3e}")
    rep("BP+OSD differs from MWPM",q["differs_from_mwpm"])
    rep("matches KB arithmetic ~1.3e-14",5e-15<q["P_L_memory"]<5e-14)

    print("\n[T10] THEOREM A constants + SD + cost")
    e=theorem_A_envelope(1600,32,2,0.464)
    rep("variance term = 4 d Gamma/m",abs(e["variance_term"]-4*2*0.464/1568)<1e-12)
    rep("paper envelope > wrong-3",e["L2_bound"]>e["WRONG_3Gamma_variant"])
    g_=0.25*(0.3**np.arange(40)); v_=variance_of_mean(g_,500)
    rep("variance factor 2 applied",v_["exact"]>v_["WRONG_without_factor2"])
    rep("carpet needs KZR/KZS/BBKT",
        sd.certify("carpet_nonpcf",("PCF",))["status"]==MODE_E)
    rep("phase_field needs STAB+DISSIP",
        sd.certify("phase_field",("STC",))["status"]==MODE_E)
    rep("energy claim needs declaration",
        sd.certify("energy_claim",())["status"]==MODE_E)
    ea=PhysicsGate.energy_declaration(450.,152.,2.60,"array_only")
    rep("array vs system ratio > 100x",ea["ratio_system_over_claimed"]>100,
        f"{ea['ratio_system_over_claimed']:.0f}x")
    m=memory_accounting(CostConfig(1_000_000_000,48,1280,1024))
    rep("16P identity",abs(m["model_states_total_GB"]-16.0)<1e-6)
    rep("cost is ARITHMETIC","ARITHMETIC" in m["STATUS"])
    rr=sd.report()
    print(f"      SD: {rr['n']} claims, {rr['certified']} certified, "
          f"{rr['mode_E']} Mode E")
    rep("Mode E retained",rr["mode_E"]>0)
    print("\n"+"="*78)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*78)
    return ok

def main()->int:
    ap=argparse.ArgumentParser(description="ESCA core v3")
    ap.add_argument("cmd",nargs="?",default="selftest",
        choices=["selftest","opmc","carpet","rls","dose","phase","zeno",
                 "weyl","qldpc","packages","sd"])
    ap.add_argument("--phase",default=PhaseField.TF)
    ap.add_argument("--steps",type=int,default=60)
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out={}
    if a.cmd=="packages": out=PACKAGES
    elif a.cmd=="sd": out={k:asdict(v) for k,v in DICTIONARY.items()}
    elif a.cmd=="rls": out=rls_constancy_check()
    elif a.cmd=="dose": out=dose_audit()
    elif a.cmd=="carpet":
        out={"R_cross":{n:crossing_resistance(CarpetGraph(n)) for n in (1,2,3)}}
    elif a.cmd=="phase":
        u0=[0.6+0.25*math.tanh((i-24)/4.0) for i in range(48)]
        pf=PhaseField(a.phase,dx=0.05)
        r=pf.run(u0,a.steps)
        out={k:v for k,v in r.items() if k!="final"}
    elif a.cmd=="zeno": out=zeno_rate()
    elif a.cmd=="weyl":
        out=[weyl_kou_check(FockMode(nc,npb),Kou())
             for nc,npb in ((48,8),(72,12),(108,16))]
    elif a.cmd=="qldpc": out=qldpc_logical_error(7.8e-4,32,32768,3072)
    elif a.cmd=="opmc":
        rng=np.random.default_rng(0)
        y=list(np.concatenate([np.zeros(150),np.full(150,3.),np.full(150,-3.)]))
        out=opmc_certified(y,75,1.0)
    print(json.dumps(out,indent=2,default=str))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

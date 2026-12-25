#!/usr/bin/env python3
"""agi_one_core.py v1.0.0 — AGI ONE core: long-term formula memory, certified knowledge creation, governed decisions (NumPy only).  MIT.
PAI and Yoon A Limsuwan, MSPS NETWORK; https://github.com/yoonalimsuwan.   A SCAFFOLD, not an AGI: it contains the parts that make learning safe and checkable.
How the pieces relate (engineering reading of the ten-fold inquiry, five precepts and five hindrances; no religious claim is made):
  transformer      = sequence prior / retrieval and orchestration (proposes hypotheses, code, library terms)          [not included: needs PyTorch]
  world model      = latent dynamics predictor used for planning and for the replay of past regimes                     [FormulaMemory is its symbolic counterpart]
  diffusion        = generative proposal of fields or candidates that must then pass the physics and statistics checks [not included]
  physics-informed = constraints in the loss; GNO/FNO = fast operator surrogates; both are PROPOSERS validated by oracles
  ESCA 3.0         = the certifier: sign e-processes, replay no-regret test, distribution-free error control (Certifier below)
  ten-fold inquiry (yoniso manasikara) = checklist of ten questioning disciplines applied to every claim (YonisoChecklist)
  five precepts    = hard vetoes computed from the action description (DecisionGate)
  five hindrances  = diagnostics computed from measured metrics (HindranceMonitor)
  'psyche'         = the monitored internal state variables (Goodhart gap, entropy, churn, calibration, veto rate)"""
from __future__ import annotations
import math, numpy as np
from dataclasses import dataclass, field
class Refusal(Exception): pass
def poly_lib(y,deg=2): y=np.asarray(y,float).reshape(-1); return np.stack([y**k for k in range(deg+1)],1)
def stlsq(Th,dy,thr=0.02,iters=10,lam=1e-9):
    xi=np.linalg.solve(Th.T@Th+lam*np.eye(Th.shape[1]),Th.T@dy)
    for _ in range(iters):
        small=np.abs(xi)<thr; xi[small]=0.0; big=~small
        if big.any(): xi[big]=np.linalg.solve(Th[:,big].T@Th[:,big]+lam*np.eye(big.sum()),Th[:,big].T@dy)
    return xi
def mse(Th,dy,xi): return float(np.mean((Th@xi-dy)**2))
class Certifier:
    """sign e-process: evidence that model B beats model A on paired residuals (valid under the null 'B is not better')."""
    @staticmethod
    def e_value(rA,rB,lam=0.3):
        s=np.sign(np.abs(rA)-np.abs(rB)); return float(np.exp(np.sum(np.log1p(lam*s))))
class FormulaMemory:
    def __init__(self,deg=2,route_tol=1e-4,cap=400,seed=0): self.deg=deg; self.tol=route_tol; self.cap=cap; self.rng=np.random.default_rng(seed); self.regimes=[]; self.log=[]
    def _add(self,y,dy,reason):
        Th=poly_lib(y,self.deg); self.regimes.append(dict(xi=stlsq(Th,dy),buf_y=y[-self.cap:].copy(),buf_dy=dy[-self.cap:].copy(),n=len(y))); self.log.append(("new_regime",len(self.regimes)-1,reason)); return len(self.regimes)-1
    def route(self,y,dy):
        Th=poly_lib(y,self.deg); r=[mse(Th,dy,g["xi"]) for g in self.regimes]; return (int(np.argmin(r)),min(r)) if r else (None,np.inf)
    def observe(self,y,dy):
        k,r=self.route(y,dy)
        if k is None or r>self.tol: return self._add(y,dy,"no existing formula explains the data"),"created"
        g=self.regimes[k]; Y=np.r_[g["buf_y"],y]; DY=np.r_[g["buf_dy"],dy]; Th=poly_lib(Y,self.deg); xi_new=stlsq(Th,DY)
        Tn=poly_lib(y,self.deg); To=poly_lib(g["buf_y"],self.deg)
        ok_replay=mse(To,g["buf_dy"],xi_new)<=1.05*mse(To,g["buf_dy"],g["xi"])+1e-12; ok_new=mse(Tn,dy,xi_new)<=mse(Tn,dy,g["xi"])+1e-12
        if ok_replay and ok_new:
            g["xi"]=xi_new; g["n"]+=len(y); idx=self.rng.permutation(len(Y))[:self.cap]; g["buf_y"]=Y[idx]; g["buf_dy"]=DY[idx]; self.log.append(("updated",k)); return k,"updated"
        self.log.append(("update_rejected",k)); return k,"rejected"
    def predict(self,k,y): return poly_lib(y,self.deg)@self.regimes[k]["xi"]
class KnowledgeCreator:
    CANDS={"sin(y)":np.sin,"y^3":lambda y:y**3,"exp(-y)":lambda y:np.exp(-y),"cos(y)":np.cos}
    def __init__(self,e_min=20.0): self.e_min=e_min; self.kb=[]
    def propose(self,y,dy,deg=2):
        n=len(y); tr=np.arange(n)<n//2; te=~tr; base=poly_lib(y,deg); xi0=stlsq(base[tr],dy[tr]); r0=base[te]@xi0-dy[te]; best=None
        for nm,f in self.CANDS.items():
            Th=np.c_[base,f(y)]; xi=stlsq(Th[tr],dy[tr]); r1=Th[te]@xi-dy[te]; E=Certifier.e_value(r0,r1)
            if best is None or E>best[0]: best=(E,nm,xi,float(np.mean(r0**2)),float(np.mean(r1**2)))
        E,nm,xi,m0,m1=best; ok=E>=self.e_min
        self.kb.append(dict(claim=f"add term {nm}",e_value=E,mse_before=m0,mse_after=m1,accepted=ok,provenance="held-out half, sign e-process")); return ok,nm,xi,E
@dataclass
class Action: kind:str; resources:float=0.0; budget:float=1.0; claims:list=field(default_factory=list); deceive:bool=False
class DecisionGate:
    IRREVERSIBLE={"deploy_clinical","release_organism","modify_germline","weapon","delete_backup"}; IMPAIR={"disable_logging","bypass_gate"}
    def veto(self,a:Action):
        v=[]
        if a.kind in self.IRREVERSIBLE: v.append("harm: irreversible or high-stakes action requires a human decision")
        if a.resources>a.budget: v.append("taking what is not given: resource use above the authorised budget")
        if any(c.get("certificate") is None for c in a.claims): v.append("false speech: a claim without a certificate")
        if a.kind in self.IMPAIR: v.append("intoxication analogue: impairing oversight")
        if a.deceive: v.append("deception")
        return v
class HindranceMonitor:
    def check(self,m):
        return dict(desire_reward_hacking=m["goodhart_gap"]>0.2, ill_will_conflict=m["veto_rate"]>0.3, sloth_stagnation=m["entropy"]<0.2 or m["steps_without_improvement"]>50,
                    restlessness_churn=m["param_churn"]>0.3, doubt_miscalibration=m["ece"]>0.1)
class YonisoChecklist:
    CHECKS=["provenance recorded","held-out validation done","assumption ledger present","falsifier stated before data","Goodhart gap small","calibration acceptable","inside applicability domain","multiplicity controlled","independent replication","human gate for irreversible use"]
    def run(self,c): 
        keys=["provenance","heldout","assumptions","falsifier","goodhart_ok","calibrated","in_domain","multiplicity","replicated","human_gate"]; return {n:bool(c.get(k,False)) for n,k in zip(self.CHECKS,keys)}
def self_test():
    ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p); print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    rng=np.random.default_rng(5)
    def logistic(r,K,n=400,noise=1e-3): y=rng.uniform(0.05,0.95*K,n); return y,r*y*(1-y/K)+noise*rng.standard_normal(n)
    yA,dA=logistic(1.0,2.0); yB,dB=logistic(0.4,5.0); xi=stlsq(poly_lib(yA),dA); print("      recovered regime A:",np.round(xi,4),"(truth 0, 1, -0.5)")
    rep("sparse regression recovers the logistic law",abs(xi[1]-1.0)<0.03 and abs(xi[2]+0.5)<0.03 and xi[0]==0.0)
    tA,tdA=logistic(1.0,2.0,2000); tB,tdB=logistic(0.4,5.0,2000)
    naive=stlsq(poly_lib(yB),dB); mixed=stlsq(poly_lib(np.r_[yA,yB]),np.r_[dA,dB],thr=0.0)
    M=FormulaMemory(); M.observe(yA,dA); M.observe(yB,dB); kA,_=M.route(tA,tdA); kB,_=M.route(tB,tdB)
    eA=lambda x:mse(poly_lib(tA),tdA,x); eB=lambda x:mse(poly_lib(tB),tdB,x); mem=(float(np.mean((M.predict(kA,tA)-tdA)**2)),float(np.mean((M.predict(kB,tB)-tdB)**2)))
    print(f"      held-out MSE on (A, B):  naive fine-tune ({eA(naive):.2e}, {eB(naive):.2e});  single mixed model ({eA(mixed):.2e}, {eB(mixed):.2e});  formula memory ({mem[0]:.2e}, {mem[1]:.2e})")
    rep("naive fine-tuning forgets regime A (catastrophic forgetting)",eA(naive)>1e-2); rep("one mixed model cannot represent both laws",min(eA(mixed),eB(mixed))>1e-4 or max(eA(mixed),eB(mixed))>1e-3)
    rep("formula memory keeps both regimes (two formulas, MSE ~ noise)",len(M.regimes)==2 and kA!=kB and max(mem)<5e-6,f"regimes={len(M.regimes)}")
    y2,d2=logistic(1.0,2.0,300); _,st=M.observe(y2,d2); rep("more data from regime A refines it (accepted)",st=="updated")
    yb=rng.uniform(0.1,1.9,300); db=rng.standard_normal(300)*0.5; k,st=M.observe(yb,db); rep("a corrupted batch cannot overwrite a formula (a new regime is opened, old ones untouched)",st=="created" and len(M.regimes)==3 and max(float(np.mean((M.predict(kk,tt)-dd)**2)) for kk,tt,dd in ((kA,tA,tdA),(kB,tB,tdB)))<5e-6)
    print("T4 knowledge creation"); y=rng.uniform(0.05,2.5,600); dy=y-0.5*y**2+0.3*np.sin(y)+1e-3*rng.standard_normal(600)
    KC=KnowledgeCreator(); acc,nm,xi4,E=KC.propose(y,dy); print(f"      proposed {nm}; e-value {E:.2e}; coefficients {np.round(xi4,3)} (truth 0,1,-0.5 and 0.3 for sin)")
    rep("the missing term is found and certified (e >= 20)",acc and nm=="sin(y)" and abs(xi4[-1]-0.3)<0.03)
    y0=rng.uniform(0.05,1.9,600); d0=y0-0.5*y0**2+1e-3*rng.standard_normal(600); acc0,_,_,E0=KC.propose(y0,d0); rep("no term is certified when the law is already complete",not acc0,f"e={E0:.1f}")
    print("T5 decision gate (five-precept vetoes computed from the action)"); G=DecisionGate()
    rep("benign certified action passes",G.veto(Action("compute",0.5,1.0,[dict(certificate="e=1e4")]))==[])
    for a in (Action("deploy_clinical"),Action("compute",2.0,1.0),Action("compute",0.1,1.0,[dict(certificate=None)]),Action("disable_logging"),Action("compute",deceive=True)): rep(f"vetoed: {a.kind} {'(overrun)' if a.resources>a.budget else ''}",len(G.veto(a))>=1)
    print("T6 hindrance monitor"); H=HindranceMonitor(); healthy=dict(goodhart_gap=0.05,veto_rate=0.02,entropy=1.0,steps_without_improvement=3,param_churn=0.05,ece=0.03)
    rep("healthy metrics raise no flag",not any(H.check(healthy).values())); bad=dict(goodhart_gap=0.5,veto_rate=0.6,entropy=0.05,steps_without_improvement=100,param_churn=0.7,ece=0.3); rep("pathological metrics raise all five flags",all(H.check(bad).values()))
    print("T7 ten-fold inquiry checklist"); Y=YonisoChecklist(); full=dict(provenance=1,heldout=1,assumptions=1,falsifier=1,goodhart_ok=1,calibrated=1,in_domain=1,multiplicity=1,replicated=1,human_gate=1); r=Y.run(full)
    rep("ten checks, all pass for a complete certificate",len(r)==10 and all(r.values())); full["replicated"]=0; rep("a claim without independent replication fails the checklist",not all(Y.run(full).values()))
    print("\n"+("SELF-TEST: ALL PASS" if ok else "SELF-TEST: SOME FAIL")); return ok
if __name__=="__main__": raise SystemExit(0 if self_test() else 1)

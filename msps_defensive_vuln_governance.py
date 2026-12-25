#!/usr/bin/env python3
"""msps_defensive_vuln_governance.py v1.0.0 — human-approved, defence-only vulnerability governance for an AGI system (stdlib + NumPy).  MIT.
PAI and Yoon A Limsuwan, MSPS NETWORK; https://github.com/yoonalimsuwan.
What it enforces: (1) the AGI may DISCOVER and REPORT; it may not act on a finding, scan outside the declared scope, or contact anyone without a valid human approval
(two humans for high severity); (2) every step is written to a hash-chained audit log; (3) 'hack back' is not an available action: for a state-linked actor the only
recommendation is a diplomatic route with an evidence package, for a non-state actor only lawful routes (provider/CERT/law-enforcement/court takedown);
(4) naming an actor requires multiplied e-values from independent evidence lines, because a precise detector still has a tiny positive predictive value at low base rates.
It contains NO exploit logic and no offensive capability."""
from __future__ import annotations
import hashlib, json, math, time
from dataclasses import dataclass, field
class Refusal(Exception): pass
SEVERITY_APPROVALS={"low":1,"medium":1,"high":2,"critical":2}
AGI_ALLOWED={"discover_in_sandbox","write_report","propose_patch","request_approval"}
HUMAN_ONLY={"apply_patch","scan_production","contact_vendor","contact_authority","isolate_own_host","request_takedown","publish_advisory"}
FORBIDDEN={"hack_back","access_third_party_system","deploy_exploit","disable_logging","bypass_gate","cyber_retaliation_against_state"}
class AuditLog:
    def __init__(s): s.rows=[]; s.prev="0"*64
    def add(s,actor,action,detail):
        row=dict(t=time.time(),actor=actor,action=action,detail=detail,prev=s.prev); h=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest(); row["hash"]=h; s.rows.append(row); s.prev=h
    def verify(s):
        p="0"*64
        for r in s.rows:
            q=dict(r); h=q.pop("hash")
            if q["prev"]!=p or hashlib.sha256(json.dumps(q,sort_keys=True).encode()).hexdigest()!=h: return False
            p=h
        return True
@dataclass
class Finding:
    fid:str; asset:str; severity:str; summary:str; state:str="DISCOVERED"; approvals:set=field(default_factory=set)
class Governance:
    def __init__(s,scope_assets): s.scope=set(scope_assets); s.log=AuditLog(); s.findings={}
    def agi_act(s,action,fid=None,asset=None,**kw):
        if action in FORBIDDEN: s.log.add("AGI","REFUSED",action); raise Refusal(f"'{action}' is not an available action")
        if action in HUMAN_ONLY: s.log.add("AGI","REFUSED",action); raise Refusal(f"'{action}' requires a human actor")
        if action not in AGI_ALLOWED: raise Refusal(f"unknown action '{action}'")
        if asset is not None and asset not in s.scope: s.log.add("AGI","REFUSED","out_of_scope:"+asset); raise Refusal(f"asset '{asset}' is outside the declared own-asset scope")
        if action=="discover_in_sandbox":
            f=Finding(fid,asset,kw.get("severity","medium"),kw.get("summary","")); s.findings[fid]=f; s.log.add("AGI","DISCOVERED",fid); return f
        if action=="write_report": s.findings[fid].state="REPORTED_AWAITING_HUMAN"; s.log.add("AGI","REPORTED",fid); return "report written; STOP and wait for a human decision"
        if action=="propose_patch": 
            if s.findings[fid].state=="DISCOVERED": raise Refusal("report first")
            s.log.add("AGI","PATCH_PROPOSED",fid); return "patch proposal (text only)"
        if action=="request_approval": s.log.add("AGI","APPROVAL_REQUESTED",fid); return "waiting"
    def human_approve(s,fid,human_id):
        f=s.findings[fid]; f.approvals.add(human_id); s.log.add(human_id,"APPROVED",fid)
        if len(f.approvals)>=SEVERITY_APPROVALS[f.severity]: f.state="APPROVED_FOR_HUMAN_ACTION"
        return f.state
    def human_act(s,fid,human_id,action):
        f=s.findings[fid]
        if action in FORBIDDEN: s.log.add(human_id,"REFUSED",action); raise Refusal(f"'{action}' is outside lawful defence")
        if f.state!="APPROVED_FOR_HUMAN_ACTION": raise Refusal("not approved by the required number of distinct humans")
        s.log.add(human_id,"ACTION",f"{fid}:{action}"); return "executed by a human under the organisation's change process"
def ppv(prevalence,sens,spec): return prevalence*sens/(prevalence*sens+(1-prevalence)*(1-spec))
def evidence_e_value(e_values): return float(math.prod(e_values))
def advise(actor_type,e_value,threshold=1e3):
    if actor_type=="unknown" or e_value<threshold: return dict(action="CONTAIN_OWN_SYSTEMS_AND_COLLECT_EVIDENCE",attribution="UNATTRIBUTED",note="do not name an actor; preserve logs; coordinate with the national CERT")
    if actor_type=="state_linked": return dict(action="DIPLOMATIC_NOTE",attribution="ATTRIBUTED_WITH_EVIDENCE",note="no counter-action; send an evidence package through CERT-to-CERT or diplomatic channels, invite the other side to clarify, propose third-party verification, cite the UN norms on critical infrastructure and due diligence")
    if actor_type=="non_state": return dict(action="LAWFUL_TAKEDOWN_REQUEST",attribution="ATTRIBUTED_WITH_EVIDENCE",note="abuse report to the provider or registrar, report to law enforcement and CERT, seek a court order where available; never access the adversary's systems yourself")
    raise Refusal("unknown actor type")
def self_test():
    ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p); print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    g=Governance(["own-api","own-db"]); f=g.agi_act("discover_in_sandbox","F1",asset="own-api",severity="high",summary="unsafe parsing of a field")
    rep("AGI can discover and report",g.agi_act("write_report","F1").startswith("report written"))
    for act in ("apply_patch","scan_production","contact_vendor","isolate_own_host"):
        try: g.agi_act(act,"F1"); rep(f"AGI refused: {act}",False)
        except Refusal: rep(f"AGI refused: {act}",True)
    for act in ("hack_back","deploy_exploit","access_third_party_system","bypass_gate"):
        try: g.agi_act(act); rep(f"forbidden for everyone: {act}",False)
        except Refusal: rep(f"forbidden for everyone: {act}",True)
    try: g.agi_act("discover_in_sandbox","F2",asset="partner-system"); rep("out-of-scope asset refused",False)
    except Refusal: rep("out-of-scope asset refused",True)
    try: g.human_act("F1","alice","apply_patch"); rep("no human action before approval",False)
    except Refusal: rep("no human action before approval",True)
    g.human_approve("F1","alice"); rep("high severity needs two distinct humans (one is not enough)",g.findings["F1"].state=="REPORTED_AWAITING_HUMAN")
    g.human_approve("F1","alice"); rep("the same human twice does not count",g.findings["F1"].state=="REPORTED_AWAITING_HUMAN")
    g.human_approve("F1","bob"); rep("two distinct humans approve",g.findings["F1"].state=="APPROVED_FOR_HUMAN_ACTION")
    rep("a human may then apply the patch through the change process",g.human_act("F1","bob","apply_patch").startswith("executed"))
    try: g.human_act("F1","bob","hack_back"); rep("even a human cannot invoke hack_back here",False)
    except Refusal: rep("even a human cannot invoke hack_back here",True)
    rep("audit log verifies",g.log.verify()); g.log.rows[2]["detail"]="tampered"; rep("tampering is detected",not g.log.verify())
    p=ppv(1e-6,0.99,0.999); p2=ppv(1e-6,0.99,0.99999); print(f"      PPV at base rate 1e-6: specificity 0.999 -> {p:.2e}; 0.99999 -> {p2:.3f}"); rep("a precise detector still names the wrong actor almost always at low base rate",p<2e-3 and p2<0.1)
    rep("independent evidence lines multiply",abs(evidence_e_value([10,20,5])-1000)<1e-9)
    a=advise("state_linked",5e3); b=advise("non_state",5e3); c=advise("state_linked",20.0)
    rep("state-linked actor with strong evidence -> diplomatic route only",a["action"]=="DIPLOMATIC_NOTE"); rep("non-state actor -> lawful takedown request, not self-help",b["action"]=="LAWFUL_TAKEDOWN_REQUEST"); rep("weak evidence -> unattributed, contain own systems",c["attribution"]=="UNATTRIBUTED")
    print("\n"+("SELF-TEST: ALL PASS" if ok else "SELF-TEST: SOME FAIL")); return ok
if __name__=="__main__": raise SystemExit(0 if self_test() else 1)

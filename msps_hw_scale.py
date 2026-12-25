#!/usr/bin/env python3
"""msps_hw_scale.py v1.0.0 — hardware-aware dispatch and scaling models (NumPy only).  MIT. PAI and Yoon A Limsuwan, MSPS NETWORK; https://github.com/yoonalimsuwan.
(1) detect_backends(): which array stacks exist on THIS machine (NVIDIA/CUDA, Apple, Intel, IBM POWER, plain NumPy) and the role each should play;
(2) roofline and DNS/LES scaling models: Re_L reachable for a compute budget; (3) surface-code arithmetic for a million-qubit chip.
Device specs are approximate vendor-level figures [Cit]; override them with measured values.  Models, not measurements."""
from __future__ import annotations
import importlib.util, math, platform, numpy as np
from dataclasses import dataclass
@dataclass
class Device:
    name:str; fp64_tflops:float; bw_tbs:float; watts:float; mem_gb:float; role:str
DEVICES=[Device("NVIDIA H100 SXM",34.0,3.35,700,80,"stencil/FFT solvers, training"),Device("NVIDIA B200 (class)",40.0,8.0,1000,192,"stencil/FFT solvers, training"),
         Device("IBM POWER10 socket (class)",1.5,0.4,350,512,"parameter and checkpoint store, big-memory analytics"),Device("Apple M-series (CPU FP64; GPU is FP32)",0.2,0.4,60,128,"energy-frugal FP32/mixed simulation, development"),
         Device("Intel Xeon socket (class)",3.5,0.3,350,512,"control logic, ESCA3 certification, I/O")]
def detect_backends():
    have=lambda m: importlib.util.find_spec(m) is not None; arch=platform.machine().lower()
    d=dict(numpy=have("numpy"),cupy=have("cupy"),jax=have("jax"),torch=have("torch"),mlx=have("mlx"),openvino=have("openvino"),arch=arch,system=platform.system())
    d["role"]=("IBM POWER: parameter/checkpoint store" if "ppc64" in arch else "Apple Silicon: low-power FP32/mixed simulation" if (arch in("arm64","aarch64") and d["system"]=="Darwin") else "x86-64 (Intel/AMD): control logic / CPU solvers" if arch in("x86_64","amd64") else "other")
    d["array_module"]="cupy" if d["cupy"] else "jax.numpy" if d["jax"] else "mlx.core" if d["mlx"] else "torch" if d["torch"] else "numpy"; return d
def roofline_seconds(flop,bytes_,dev:Device,eff=0.05): return max(flop/(dev.fp64_tflops*1e12*eff),bytes_/(dev.bw_tbs*1e12*min(1.0,eff*8)))
# ---- DNS scaling (isotropic): N_pts = c1 Re_L^{9/4}, steps = turnovers * 3*N1d/CFL
C1=2.3   # calibrated to the 8192^3, Re_lambda~1300 run [Cit]
def dns_cost(Re_L,c1=C1,turnovers=10.0,cfl=0.5,flops_pt=5e3,bytes_pt=5*8*5,mach_factor=1.0):
    N1=(c1*Re_L**2.25)**(1/3); Np=N1**3; steps=turnovers*3*N1/cfl*mach_factor; return dict(Re_L=Re_L,Re_lambda=math.sqrt(15*Re_L),N1=N1,Npts=Np,steps=steps,flop=Np*steps*flops_pt,mem_bytes=Np*bytes_pt)
def max_Re_L(flop_budget,**kw):
    lo,hi=1e3,1e9
    for _ in range(200):
        mid=math.sqrt(lo*hi); (lo,hi)=(mid,hi) if dns_cost(mid,**kw)["flop"]<flop_budget else (lo,mid)
    return lo
def les_cells(Re_L,mode,c=1.0):  # wall-bounded exponents [Cit Choi & Moin 2012]: DNS Re^{37/14}, wall-resolved LES Re^{13/7}, wall-modelled LES Re^{1}
    e={"DNS":37/14,"WRLES":13/7,"WMLES":1.0}[mode]; return c*Re_L**e
def surface_code(physical,p=1e-3,p_th=1e-2,target=1e-12):
    d=3
    while 0.1*(p/p_th)**((d+1)/2)>target: d+=2
    per=2*d*d; return dict(distance=d,phys_per_logical=per,logical=physical//per)
def self_test():
    ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p); print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    b=detect_backends(); print("      this machine:",{k:b[k] for k in ("arch","system","array_module","role")}); rep("backend detection returns a usable array module",b["numpy"] and b["array_module"] in("numpy","cupy","jax.numpy","mlx.core","torch"))
    Re_l=1300**2/15; c=dns_cost(Re_l); rep("calibration: 8192^3 points at Re_lambda=1300 within 5%",abs(c["Npts"]/8192**3-1)<0.05,f"model {c['Npts']:.3e} vs {8192**3:.3e}")
    rep("Re_lambda = sqrt(15 Re_L)",abs(dns_cost(4.3e6)["Re_lambda"]-math.sqrt(15*4.3e6))<1e-6)
    print("      DNS Re_L reachable by 1e6 GPUs (30-day run), assumptions in the model:")
    rows=[]
    for dev in (DEVICES[0],DEVICES[1]):
        for eff in (0.03,0.10):
            P=1e6*dev.fp64_tflops*1e12*eff; budget=P*30*86400; R=max_Re_L(budget); cc=dns_cost(R); pw=1e6*dev.watts*30*24/1e9
            rows.append((dev.name,eff,R)); print(f"        {dev.name:22s} eff {eff:4.2f}: Re_L={R:.2e} Re_lambda={cc['Re_lambda']:.0f} grid {cc['N1']:.0f}^3 ({cc['Npts']:.1e} pts) memory {cc['mem_bytes']/1e15:.1f} PB (x4 stages) energy {pw:.0f} GWh")
    rep("monotone: more efficiency or a faster device reaches higher Re",rows[1][2]>rows[0][2] and rows[3][2]>rows[1][2])
    Rw=[max_Re_L(1e6*34e12*0.05*30*86400,mach_factor=m) for m in (1.0,3.3)]; rep("compressible acoustic time-step (Ma=0.3) lowers the reachable Re",Rw[1]<Rw[0],f"{Rw[0]:.2e} -> {Rw[1]:.2e}")
    r=[les_cells(1e8,m) for m in ("DNS","WRLES","WMLES")]; rep("cells at Re_L=1e8: DNS >> wall-resolved LES >> wall-modelled LES",r[0]>1e4*r[1] and r[1]>1e4*r[2],f"{r[0]:.1e}, {r[1]:.1e}, {r[2]:.1e}")
    q=surface_code(1_000_000); print(f"      million-qubit chip, p=1e-3, target 1e-12: distance {q['distance']}, {q['phys_per_logical']} physical per logical, {q['logical']} logical qubits"); rep("a million physical qubits give about a thousand logical qubits",500<q["logical"]<2000)
    print("\n"+("SELF-TEST: ALL PASS" if ok else "SELF-TEST: SOME FAIL")); return ok
if __name__=="__main__": raise SystemExit(0 if self_test() else 1)

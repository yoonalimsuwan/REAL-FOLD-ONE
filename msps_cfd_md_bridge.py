#!/usr/bin/env python3
"""msps_cfd_md_bridge.py v1.0.0 — CFD diagnostics, blow-up classification, VOF-AMR level plug-in, CFD->MD handoff and tool templates.
NumPy (+SciPy for one test). MIT. PAI and Yoon A Limsuwan, MSPS NETWORK; https://github.com/yoonalimsuwan.
Design: a plug-in that sits NEXT TO JAX-CFD / OpenFOAM / any solver (reads fields or time series, returns a verdict or a level field); it replaces nothing.
Rule: a CFD run that blows up is NOT evidence that 3-D Navier-Stokes blows up; the verdict separates numerical instability, under-resolution and a candidate singularity."""
from __future__ import annotations
import math, numpy as np
KB=1.380649e-23; AMU=1.66053906660e-27
ARGON=dict(sigma=3.405e-10,eps=119.8*KB,mass=39.948*AMU)
def lj_time_unit(sigma,eps,mass): return sigma*math.sqrt(mass/eps)
def kolmogorov(nu,eps): return (nu**3/eps)**0.25
def knudsen(mfp,ell): return mfp/ell
def regime(Kn): return "continuum" if Kn<0.01 else "slip" if Kn<0.1 else "transition" if Kn<10 else "free-molecular"
def blowup_verdict(hs,Ts):
    """hs: resolutions (increasing); Ts: apparent blow-up time at each (np.inf if none).  Physical candidate = geometric convergence to a POSITIVE limit."""
    T=np.array(Ts,float); k=0
    while k<len(T) and not np.isfinite(T[k]) and k<len(T)-1: k+=1          # coarse levels that cannot see the event yet are skipped
    T=T[k:]
    if not np.all(np.isfinite(T)): return "NUMERICAL_OR_UNDERRESOLVED"
    if len(T)<4: return "UNDETERMINED"
    d=np.diff(T)
    if T[-1]>0 and abs(d[-1])<=1e-3*abs(T[-1]) and abs(d[-2])<=5e-3*abs(T[-1]): return "CANDIDATE_SINGULARITY"   # converged to a positive limit within tolerance
    if abs(d[-1]-d[-2])<1e-300: return "UNDETERMINED"
    L=T[-1]-d[-1]**2/(d[-1]-d[-2]); r=d[-1]/d[-2] if d[-2]!=0 else 0.0
    return "CANDIDATE_SINGULARITY" if (abs(r)<0.75 and L>0 and 0.5*L<=T[-1]<=2*L) else "NUMERICAL_INSTABILITY"
def central_euler_advection_Tb(N,c=0.2,amp=1e-3,Z=1e3):
    j=np.arange(N); u=amp*np.sin(2*np.pi*(N//4)*j/N); dx=2*np.pi/N; dt=c*dx; t=0.0
    for _ in range(100000):
        u=u-0.5*c*(np.roll(u,-1)-np.roll(u,1)); t+=dt
        if np.abs(u).max()>=Z*amp: return t
    return np.inf
def clm_grid_Tz(N,Z=10.0):
    x=np.arange(N)*2*np.pi/N; ts=np.linspace(1.0,1.9999,40000); 
    for t in ts:
        if (4*np.sin(x)/(4+4*t*np.cos(x)+t*t)).max()>=Z: return t
    return np.inf
# ---- VOF + NURBS + flow level plug-in (2-D / 3-D)
def vof_amr_levels(alpha,vel_mag,geom_level,max_level=4,base_level=1,grad_thresh=0.15):
    alpha=np.asarray(alpha,float); ga=np.sqrt(sum(g*g for g in np.gradient(alpha)))
    iface=((alpha>1e-3)&(alpha<1-1e-3))|(ga>grad_thresh)
    gu=np.sqrt(sum(g*g for g in np.gradient(np.asarray(vel_mag,float)))); uref=max(float(np.percentile(gu,99)),1e-12)
    flow=np.clip(np.ceil(gu/uref*(max_level-base_level))+base_level,base_level,max_level).astype(int)
    lev=np.maximum.reduce([np.asarray(geom_level,int),np.where(iface,max_level,base_level),flow]); return np.clip(lev,0,max_level)
def conservative_restrict(a,f=2):
    sh=[s//f for s in a.shape]; r=a.reshape(sum(([s,f] for s in sh),[])); return r.mean(axis=tuple(range(1,2*a.ndim,2)))
def inject_prolong(a,f=2):
    for ax in range(a.ndim): a=np.repeat(a,f,axis=ax)
    return a
def cfl_subcycle_work(counts):
    """counts[L]=cells at level L; time step dt0/2^L.  Returns (global-min-dt work, subcycled work) in cell-updates per coarse step."""
    n=len(counts); glob=sum(counts)*2**(n-1); sub=sum(c*2**L for L,c in enumerate(counts)); return glob,sub
class HandoffController:
    """Hysteresis + minimum dwell: finite number of CFD<->MD switches in finite time (no-Zeno analogue)."""
    def __init__(s,on=0.01,off=0.005,dwell=20): s.on=on; s.off=off; s.dwell=dwell; s.mode="CFD"; s.age=0; s.switches=0
    def update(s,Kn):
        s.age+=1
        if s.age>=s.dwell:
            if s.mode=="CFD" and Kn>s.on: s.mode="KINETIC_OR_MD"; s.age=0; s.switches+=1
            elif s.mode!="CFD" and Kn<s.off: s.mode="CFD"; s.age=0; s.switches+=1
        return s.mode
# ---- templates (text); none require the external packages to be installed
def openmm_water_box_script(T_K=300.0,P_bar=1.0,box_nm=3.0,steps=50000):
    return f'''import openmm as mm, openmm.app as app, openmm.unit as u
ff=app.ForceField("amber14-all.xml","amber14/tip3pfb.xml")
mod=app.Modeller(app.Topology(),[]); mod.addSolvent(ff,boxSize=mm.Vec3({box_nm},{box_nm},{box_nm})*u.nanometer,model="tip3p")
system=ff.createSystem(mod.topology,nonbondedMethod=app.PME,nonbondedCutoff=1.0*u.nanometer,constraints=app.HBonds)
system.addForce(mm.MonteCarloBarostat({P_bar}*u.bar,{T_K}*u.kelvin))
integ=mm.LangevinMiddleIntegrator({T_K}*u.kelvin,1/u.picosecond,0.002*u.picoseconds)
sim=app.Simulation(mod.topology,system,integ); sim.context.setPositions(mod.positions); sim.minimizeEnergy()
sim.reporters.append(app.StateDataReporter("md.csv",1000,step=True,temperature=True,density=True,potentialEnergy=True))
sim.step({steps})
'''
def lammps_lj_input(rho=0.8,T=1.0,n=6,steps=20000):
    return f"units lj\natom_style atomic\nlattice fcc {rho}\nregion box block 0 {n} 0 {n} 0 {n}\ncreate_box 1 box\ncreate_atoms 1 box\nmass 1 1.0\npair_style lj/cut 2.5\npair_coeff 1 1 1.0 1.0 2.5\nvelocity all create {T} 4928459 dist gaussian\nfix 1 all nvt temp {T} {T} 0.5\ntimestep 0.005\nrun {steps}\n"
def gromacs_mdp(T=300.0,P=1.0,nsteps=500000):
    return f"integrator = md\ndt = 0.002\nnsteps = {nsteps}\ntcoupl = v-rescale\ntc-grps = System\ntau_t = 0.1\nref_t = {T}\npcoupl = C-rescale\nref_p = {P}\ntau_p = 2.0\ncompressibility = 4.5e-5\ncoulombtype = PME\nrvdw = 1.0\nrcoulomb = 1.0\nconstraints = h-bonds\n"
def pyscf_script(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",basis="def2-svp",xc="b3lyp"):
    return f'''from pyscf import gto, dft
mol=gto.M(atom="{atom}",basis="{basis}",verbose=0)
mf=dft.RKS(mol); mf.xc="{xc}"; e=mf.kernel(); print("E_total (Hartree) =",e)
'''
def openfoam_function_objects(fields=("U","p","alpha.water")):
    f="\n".join(f"    minmax_{x.replace('.','_')} {{ type fieldMinMax; libs (\"libfieldFunctionObjects.so\"); fields ({x}); writeControl timeStep; writeInterval 1; }}" for x in fields)
    return "functions\n{\n"+f+"\n}\n// feed the min/max time series to the monitor of this module (blowup_verdict / ln-ln classifier)\n"
def jax_cfd_hook():
    return '''def esca3_hook(step, state, history):
    """Call every step from a jax-cfd loop: history is a list of (t, max_vorticity, kinetic_energy, cfl)."""
    import numpy as np
    t,w,e,c = history[-1]
    return {"finite": bool(np.isfinite(w) and np.isfinite(e)), "cfl_ok": bool(c < 1.0)}
'''
TOOLS={"OpenMM":"https://openmm.org","LAMMPS":"https://www.lammps.org","GROMACS":"https://www.gromacs.org","OpenFOAM":"https://openfoam.org","JAX-CFD":"https://github.com/google/jax-cfd","PySCF":"https://pyscf.org","Psi4":"https://psicode.org","ORCA":"https://orcaforum.kofo.mpg.de","CP2K":"https://www.cp2k.org","xtb":"https://github.com/grimme-lab/xtb","block2":"https://github.com/block-hczhai/block2-preview"}
def self_test():
    ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p); print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    print("T1 units"); tau=lj_time_unit(**ARGON); rep("argon LJ time unit ~2.16 ps",abs(tau-2.156e-12)<0.03e-12,f"tau={tau:.3e} s")
    print("T2 scales"); eta=kolmogorov(1.5e-5,1.0); rep("air Kolmogorov scale 0.24 mm; Kn=0.01 at 6.8 um",abs(eta-2.41e-4)<1e-5 and abs(68e-9/0.01-6.8e-6)<1e-12,f"eta={eta:.3e}")
    rep("regimes",regime(0.001)=="continuum" and regime(0.05)=="slip" and regime(1.0)=="transition" and regime(50)=="free-molecular")
    print("T3 blow-up classification (a CFD blow-up is not a Navier-Stokes blow-up)")
    Ns=[64,128,256,512]; Ta=[central_euler_advection_Tb(N) for N in Ns]; va=blowup_verdict(Ns,Ta)
    print("      central-Euler advection, apparent blow-up times",np.round(Ta,3),"->",va); rep("numerical instability: blow-up time halves with every refinement (limit 0)",va=="NUMERICAL_INSTABILITY" and abs(Ta[1]/Ta[0]-0.5)<0.05)
    Nc=[16,32,64,128,256,512,1024,2048]; Tc=[clm_grid_Tz(N) for N in Nc]; vc=blowup_verdict(Nc,Tc)
    print("      CLM model, grid blow-up-time (max>=10):",np.round(Tc,4),"->",vc); rep("physical candidate: converges geometrically to a positive limit (exact 1.90)",vc=="CANDIDATE_SINGULARITY" and abs(Tc[-1]-1.90)<0.01)
    rep("a run whose blow-up disappears under refinement is flagged under-resolved",blowup_verdict([1,2,3],[5.0,np.inf,np.inf])=="NUMERICAL_OR_UNDERRESOLVED")
    print("T4 VOF-AMR levels and conservative transfer")
    n=64; x=(np.arange(n)+.5)/n; X,Y=np.meshgrid(x,x,indexing="ij"); R=np.hypot(X-.5,Y-.5); alpha=np.clip((0.25-R)/0.02+0.5,0,1); vel=np.exp(-((R-0.25)/0.1)**2)
    geom=np.where(np.abs(np.hypot(X-.5,Y-.5)-0.4)<0.02,3,0); lev=vof_amr_levels(alpha,vel,geom,4,1)
    iface=(alpha>1e-3)&(alpha<1-1e-3); rep("levels within [0,max]; interface cells at max level; NURBS wall band >= its level",lev.min()>=0 and lev.max()==4 and (lev[iface]==4).all() and (lev[geom==3]>=3).all())
    from scipy.ndimage import zoom
    a=(R<0.3).astype(float); c=conservative_restrict(a); rep("conservative restriction preserves sum(alpha*V) to round-off",abs(c.sum()*4-a.sum())<1e-9)
    f=inject_prolong(c); rep("injection prolongation preserves it too",abs(f.sum()/4-c.sum())<1e-9)
    leak=abs(np.clip(zoom(c,2,order=1),0,1).sum()/4-c.sum())/c.sum(); print(f"      naive bilinear prolongation + clip: relative mass change {leak:.2e}"); rep("naive interpolation does NOT conserve mass (hence conservative remap is required)",leak>1e-4)
    a3=np.random.default_rng(2).random((16,16,16)); l3=vof_amr_levels(a3>0.5,a3,np.zeros_like(a3,int),3,1); rep("3-D version runs and respects bounds",l3.min()>=0 and l3.max()<=3)
    g,s=cfl_subcycle_work([1000,800,600,400,200]); rep("subcycling cuts work relative to a global minimum dt",s<g,f"{g} vs {s} cell-updates ({g/s:.1f}x)")
    print("T5 handoff controller (no chattering)")
    hc=HandoffController(0.01,0.005,20); rng=np.random.default_rng(1); modes=[hc.update(0.0075+0.004*rng.standard_normal()) for _ in range(2000)]
    rep("finite switches under a noisy Knudsen signal around the threshold",hc.switches<=2000//20+1,f"{hc.switches} switches in 2000 steps")
    print("T6 templates compile / contain required keywords")
    for nm,txt in (("OpenMM",openmm_water_box_script()),("PySCF",pyscf_script()),("JAX hook",jax_cfd_hook())):
        try: compile(txt,nm,"exec"); rep(f"{nm} template is valid Python",True)
        except SyntaxError as e: rep(f"{nm} template is valid Python",False,str(e))
    rep("LAMMPS/GROMACS/OpenFOAM templates",all(k in lammps_lj_input() for k in ("fix 1 all nvt","run"))and "integrator = md" in gromacs_mdp() and "fieldMinMax" in openfoam_function_objects())
    rep("tool registry lists download pages (verify before use)",len(TOOLS)>=10 and all(v.startswith("https://") for v in TOOLS.values()))
    print("\n"+("SELF-TEST: ALL PASS" if ok else "SELF-TEST: SOME FAIL")); return ok
if __name__=="__main__": raise SystemExit(0 if self_test() else 1)

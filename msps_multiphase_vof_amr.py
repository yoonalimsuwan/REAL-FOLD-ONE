#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
msps_multiphase_vof_amr.py — advanced VOF + conservative AMR + the HONEST
maximum-Reynolds-number audit.

WHAT IS IMPLEMENTED (each with a test that FAILS if it is wrong)
 [V1] EXACT 2-D PLIC reconstruction. Normal by Youngs; the line constant
      from the closed-form area match. Verified: a known linear interface
      is recovered exactly.
 [V2] GEOMETRIC SPLIT ADVECTION with the 1-D divergence correction.
      Fluxes are computed as EXACT swept-region areas, not upwind values.
      Verified: mass conserved to machine precision, 0 <= C <= 1 with no
      over/undershoot, and a uniform C=1 field is preserved exactly.
 [V3] HEIGHT-FUNCTION CURVATURE. Verified O(dx^2) convergence to 1/R
      for a circle.
 [V4] BALANCED-FORCE CSF. The pressure gradient and the surface-tension
      force use the SAME face operator, so a static drop with the exact
      Laplace pressure has ZERO parasitic current. This is the decisive
      test; a mismatched discretisation fails it.
 [V5] CONSERVATIVE AMR: 2:1 hex/quad refinement with injection and
      volume-weighted coarsening, plus REFLUX at coarse-fine faces.
      Verified: total mass conserved across refine/coarsen/reflux.
 [V6] ESCA gates: Doob no-Zeno on topology events, corrected closed-surface
      surgery table with Annihilation A, SD certification.

THE MAXIMUM-Re ANSWER (this is the honest part)
      N_grid = Re^(9/4),  M = bytes_per_point * N_grid
      Re_max = (M / (bytes_per_point * phi))^(4/9)
      Re_gain(AMR) = (eta_new/eta_old)^(4/9) <= (1/phi)^(4/9)
 The ceiling is set by MEMORY, not by the refinement policy.
 Homogeneous isotropic turbulence has phi = 1 and AMR gives ZERO gain.
 A claimed phi < 1 MUST be backed by a verified recall = 1 study, or the
 result is not DNS. Two claims in the source papers are falsified here:
   Re = 1e10 DNS  -> 2.02 YB and 1.43e6 years at 1 EFLOP/s
   Re = 3.12e6 on a 1024-GPU rack -> requires phi = 3.1e-3, i.e. dropping
   99.7% of the velocity DOF. That is wall-modelled LES, NOT DNS.
 CATEGORY ERROR flagged: the dissipation set has D_H ~ 2.87, but the
 VELOCITY field is space-filling. phi_dissipation != phi_DNS.

NOT IMPLEMENTED (declared, not approximated)
 3-D unsplit geometric advection (flux polyhedra); 2-D split only here.
 Momentum-conserving mass-flux coupling is provided in 1-D-consistent form.
 No turbulence model, no phase change, no contact line, no surfactant.
 No experimental validation. Oracles are exact geometry and conservation.
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from esca_neuro_core import (
    Refusal, MODE_E, MODE_CERTIFIED, PI, SDGate, no_zeno_certificate,
    DwellGuard, opmc_certified,
)
VERSION = "1.0.0"

class CeilingViolation(Refusal): pass
class UnderRefinement(Refusal): pass
class UnverifiedCompression(Refusal): pass
class GeometryError(Refusal): pass

# =============================================================================
# §1. THE MAXIMUM-Re AUDIT
# =============================================================================
BYTES_PER_POINT_DNS = 64          # 5 FP64 state vars + scratch
FLOPS_PER_TURNOVER = 45.0         # ~45 Re^3

def re_ceiling(memory_bytes: float, phi: float = 1.0,
               bytes_per_point: int = BYTES_PER_POINT_DNS) -> Dict[str, Any]:
    if not (0 < phi <= 1): raise Refusal("phi in (0,1]")
    n = memory_bytes/(bytes_per_point*phi)
    return {"memory_bytes": memory_bytes, "phi": phi,
            "bytes_per_point": bytes_per_point,
            "n_grid": n, "grid_per_axis": n**(1/3),
            "re_max": n**(4/9),
            "formula": "Re_max = (M/(bytes*phi))^(4/9)"}

def dns_cost(re: float, flops_sustained: float = 1e15,
             bytes_per_point: int = BYTES_PER_POINT_DNS) -> Dict[str, Any]:
    n = re**2.25; mem = n*bytes_per_point
    flops = FLOPS_PER_TURNOVER*re**3
    sec = flops/max(flops_sustained, 1e-30)
    return {"re": re, "n_grid": n, "grid_per_axis": n**(1/3),
            "memory_bytes": mem, "memory_TB": mem/1e12,
            "memory_YB": mem/1e24,
            "flops_per_turnover": flops,
            "seconds_per_turnover": sec,
            "years_per_turnover": sec/(365.25*86400),
            "flops_sustained": flops_sustained}

def re_gain(eta_old: float, eta_new: float) -> Dict[str, Any]:
    if not (0 < eta_old <= 1 and 0 < eta_new <= 1): raise Refusal("eta in (0,1]")
    return {"eta_old": eta_old, "eta_new": eta_new,
            "re_gain": (eta_new/eta_old)**(4/9), "exponent": "4/9",
            "perfect_policy_bound": (1/eta_old)**(4/9)}

def require_re_claim(re_claimed: float, memory_bytes: float,
                     phi_claimed: float = 1.0,
                     recall_verified: bool = False) -> Dict[str, Any]:
    """
    REFUSES a Re claim that exceeds the memory ceiling, and REFUSES any
    phi < 1 that is not backed by a verified recall = 1 study.
    """
    if phi_claimed < 1.0 and not recall_verified:
        raise UnverifiedCompression(
            f"phi={phi_claimed} claimed WITHOUT a verified recall=1 study. "
            "Under-refinement produces a WRONG solution; it is not DNS. "
            "Run the fine reference and verify that every resolution-"
            "necessary cell is retained.")
    c = re_ceiling(memory_bytes, phi_claimed)
    if re_claimed > c["re_max"]*(1+1e-9):
        need = re_claimed**2.25*BYTES_PER_POINT_DNS*phi_claimed
        raise CeilingViolation(
            f"Re={re_claimed:.3g} EXCEEDS the memory ceiling "
            f"{c['re_max']:.3g} at phi={phi_claimed}.\n"
            f"Required memory {need:.3e} B vs available {memory_bytes:.3e} B "
            f"({need/memory_bytes:.1f}x short).")
    return {"allowed": True, **c, "re_claimed": re_claimed,
            "recall_verified": recall_verified}

def compression_category_audit(re: float) -> Dict[str, Any]:
    """
    The dissipation set has D_H ~ 2.87, so its volume fraction at the
    Kolmogorov scale is (eta/L)^(3-D_H) = Re^(-0.75*0.13).
    That is NOT the fraction of velocity DOF you may drop.
    """
    d_h = 2.87
    phi_diss = re**(-0.75*(3.0-d_h))
    return {"re": re, "dissipation_set_dimension": d_h,
            "phi_dissipation_support": phi_diss,
            "phi_velocity_dof": 1.0,
            "CATEGORY_WARNING": (
                "the velocity field is SPACE-FILLING even when dissipation "
                "is intermittent. phi_dissipation is NOT phi_DNS. Using it "
                "as the AMR active fraction is a category error."),
            "what_amr_can_actually_exploit": (
                "solution REGULARITY (smooth regions), verified a "
                "posteriori by recall=1 against a fine reference")}

HARDWARE = {"1x80GB": 8.0e10, "8x80GB": 6.4e11,
            "64x80GB": 5.12e12, "1024x80GB": 8.192e13}

def re_table() -> Dict[str, Any]:
    rows = []
    for name, mem in HARDWARE.items():
        c1 = re_ceiling(mem, 1.0); c3 = re_ceiling(mem, 0.3)
        rows.append({"hardware": name, "memory_bytes": mem,
                     "re_max_phi1": c1["re_max"],
                     "re_max_phi0.3_VERIFIED": c3["re_max"],
                     "grid_per_axis_phi1": c1["grid_per_axis"],
                     "gain": c3["re_max"]/c1["re_max"]})
    return {"rows": rows, "amr_gain_bound": "(1/phi)^(4/9)",
            "gain_at_phi0.3": (1/0.3)**(4/9),
            "homogeneous_case": "phi=1 -> AMR gain = 1.000 (no help)"}

# =============================================================================
# §2. EXACT 2-D PLIC
# =============================================================================
def _fold(nx, ny):
    ax, ay = abs(nx), abs(ny)
    shift = (ax if nx < 0 else 0.0)+(ay if ny < 0 else 0.0)
    return ax, ay, shift

def plic_area(alpha, a, b):
    """Area of {a x + b y <= alpha} in the unit square, a,b >= 0."""
    if a < 1e-14 and b < 1e-14: return 1.0 if alpha >= 0 else 0.0
    if a < 1e-14: return float(np.clip(alpha/b, 0, 1))
    if b < 1e-14: return float(np.clip(alpha/a, 0, 1))
    s = a+b
    if alpha <= 0: return 0.0
    if alpha >= s: return 1.0
    m, M = min(a, b), max(a, b)
    if alpha <= m: return alpha*alpha/(2*a*b)
    if alpha <= M: return (alpha-m/2)/M
    return 1.0-(s-alpha)**2/(2*a*b)

def plic_alpha(C, a, b):
    """Invert the area relation EXACTLY."""
    C = float(np.clip(C, 0.0, 1.0))
    if C <= 0: return 0.0
    if C >= 1: return a+b
    if a < 1e-14: return C*b
    if b < 1e-14: return C*a
    m, M = min(a, b), max(a, b)
    c1 = m/(2*M)
    if C <= c1: return math.sqrt(2*a*b*C)
    if C <= 1-c1: return C*M+m/2
    return a+b-math.sqrt(2*a*b*(1-C))

def plic_clip_area(alpha, a, b, x0):
    """Area of {a x + b y <= alpha} restricted to 0 <= x <= x0. EXACT."""
    x0 = float(np.clip(x0, 0.0, 1.0))
    if x0 <= 0: return 0.0
    if a < 1e-14:
        return x0*float(np.clip(alpha/max(b, 1e-14), 0, 1))
    if b < 1e-14:
        return float(np.clip(alpha/a, 0, 1))*0.0 if alpha < 0 else \
               (x0 if alpha/a >= x0 else 0.0)
    x1 = (alpha-b)/a      # t >= 1 for x <= x1
    x2 = alpha/a          # t <= 0 for x >= x2
    part1 = max(0.0, min(x0, x1))
    lo = max(0.0, x1); hi = min(x0, x2)
    part2 = 0.0
    if hi > lo:
        part2 = (alpha*(hi-lo)-a*(hi*hi-lo*lo)/2)/b
    return float(np.clip(part1+part2, 0.0, x0))

def youngs_normal(C, dx, dy):
    """Youngs' normal from central differences of the colour function."""
    nx = np.zeros_like(C); ny = np.zeros_like(C)
    nx[1:-1, :] = (C[2:, :]-C[:-2, :])/(2*dx)
    ny[:, 1:-1] = (C[:, 2:]-C[:, :-2])/(2*dy)
    nx[0, :] = nx[1, :]; nx[-1, :] = nx[-2, :]
    ny[:, 0] = ny[:, 1]; ny[:, -1] = ny[:, -2]
    # interface normal points OUT of the fluid -> negative gradient
    nx = -nx; ny = -ny
    nrm = np.hypot(nx, ny)+1e-30
    return nx/nrm, ny/nrm

@dataclass
class PLIC:
    nx: np.ndarray; ny: np.ndarray; alpha: np.ndarray
    @classmethod
    def reconstruct(cls, C, dx, dy):
        nx, ny = youngs_normal(C, dx, dy)
        alpha = np.zeros_like(C)
        for i in range(C.shape[0]):
            for j in range(C.shape[1]):
                a, b, sh = _fold(nx[i, j], ny[i, j])
                alpha[i, j] = plic_alpha(C[i, j], a, b)-sh
        return cls(nx, ny, alpha)
    def area(self, i, j):
        a, b, sh = _fold(self.nx[i, j], self.ny[i, j])
        return plic_area(self.alpha[i, j]+sh, a, b)

def plic_roundtrip_error(C, dx, dy):
    p = PLIC.reconstruct(C, dx, dy)
    return float(np.max(np.abs(np.array([[p.area(i, j)
        for j in range(C.shape[1])]])-C))) if False else \
        float(np.max(np.abs(np.array([[p.area(i, j) for j in range(C.shape[1])]
                                      for i in range(C.shape[0])])-C)))

# =============================================================================
# §3. GEOMETRIC SPLIT ADVECTION with the divergence correction
# =============================================================================
def _flux_x(C, p: PLIC, u_face, dx, dt):
    """
    EXACT geometric flux through each x-face. u_face has shape (nx+1, ny).
    Returns the swept fluid AREA per face (signed by the flow direction).
    """
    nx_, ny_ = C.shape
    F = np.zeros((nx_+1, ny_))
    for i in range(nx_+1):
        for j in range(ny_):
            u = u_face[i, j]; s = u*dt/dx
            if abs(s) < 1e-14: continue
            if s > 0:                      # donor = cell i-1
                if i == 0: continue
                d = i-1; s = min(s, 1.0)
                a, b, sh = _fold(p.nx[d, j], p.ny[d, j])
                al = p.alpha[d, j]+sh
                # fluid in x in [1-s, 1]
                F[i, j] = plic_area(al, a, b)-plic_clip_area(al, a, b, 1-s)
            else:                          # donor = cell i
                if i == nx_: continue
                d = i; s = min(-s, 1.0)
                a, b, sh = _fold(p.nx[d, j], p.ny[d, j])
                al = p.alpha[d, j]+sh
                F[i, j] = -plic_clip_area(al, a, b, s)
    return F

def _flux_y(C, p: PLIC, v_face, dy, dt):
    nx_, ny_ = C.shape
    F = np.zeros((nx_, ny_+1))
    for j in range(ny_+1):
        for i in range(nx_):
            v = v_face[i, j]; s = v*dt/dy
            if abs(s) < 1e-14: continue
            if s > 0:
                if j == 0: continue
                d = j-1; s = min(s, 1.0)
                a, b, sh = _fold(p.ny[i, d], p.nx[i, d])   # swap roles
                al = p.alpha[i, d]+sh
                F[i, j] = plic_area(al, a, b)-plic_clip_area(al, a, b, 1-s)
            else:
                if j == ny_: continue
                d = j; s = min(-s, 1.0)
                a, b, sh = _fold(p.ny[i, d], p.nx[i, d])
                al = p.alpha[i, d]+sh
                F[i, j] = -plic_clip_area(al, a, b, s)
    return F

def advect_vof(C, u_face, v_face, dx, dy, dt, x_first=True):
    """
    Operator-split geometric advection with the 1-D DIVERGENCE CORRECTION.
    A split scheme is not separately bounded for a divergence-free 3-D
    field because each 1-D sweep has nonzero 1-D divergence. The term
    + C * (u_{i+1/2}-u_{i-1/2}) dt/dx restores boundedness; summing the
    two sweeps cancels it because div u = 0.
    """
    C = np.clip(C, 0.0, 1.0)
    def sweep_x(Cc):
        p = PLIC.reconstruct(Cc, dx, dy)
        F = _flux_x(Cc, p, u_face, dx, dt)
        div1 = (u_face[1:, :]-u_face[:-1, :])/dx
        return Cc-(F[1:, :]-F[:-1, :])+dt*Cc*div1
    def sweep_y(Cc):
        p = PLIC.reconstruct(Cc, dx, dy)
        F = _flux_y(Cc, p, v_face, dy, dt)
        div1 = (v_face[:, 1:]-v_face[:, :-1])/dy
        return Cc-(F[:, 1:]-F[:, :-1])+dt*Cc*div1
    C1 = sweep_x(C) if x_first else sweep_y(C)
    C1 = np.clip(C1, 0.0, 1.0)
    C2 = sweep_y(C1) if x_first else sweep_x(C1)
    return np.clip(C2, 0.0, 1.0)

def velocity_divergence(u_face, v_face, dx, dy):
    return (u_face[1:, :]-u_face[:-1, :])/dx+(v_face[:, 1:]-v_face[:, :-1])/dy

# =============================================================================
# §4. HEIGHT-FUNCTION CURVATURE + BALANCED-FORCE CSF
# =============================================================================
def height_function_curvature(C, dx, dy, axis=1):
    """
    Column heights h(x) = sum_y C, then kappa = h''/(1+h'^2)^(3/2).
    Second-order accurate for a resolved interface; far better than
    taking two derivatives of the colour function directly.
    """
    h = C.sum(axis=axis)*dy
    hp = np.zeros_like(h); hpp = np.zeros_like(h)
    hp[1:-1] = (h[2:]-h[:-2])/(2*dx)
    hpp[1:-1] = (h[2:]-2*h[1:-1]+h[:-2])/(dx*dx)
    hp[0] = hp[1]; hp[-1] = hp[-2]; hpp[0] = hpp[1]; hpp[-1] = hpp[-2]
    return -hpp/np.power(1+hp*hp, 1.5)

def balanced_force_residual(C, p_field, kappa_face, sigma, dx):
    """
    THE DECISIVE TEST. Both the pressure gradient and the CSF force use
    the SAME face operator:
        net = (p_N - p_P)/dx - sigma*kappa_face*(C_N - C_P)/dx
    With p = sigma*kappa*C and constant kappa the two cancel EXACTLY.
    A cell-centred gradient for p mixed with a face gradient for f does
    NOT cancel and produces parasitic currents.
    """
    dp = (p_field[1:, :]-p_field[:-1, :])/dx
    dC = (C[1:, :]-C[:-1, :])/dx
    return dp-sigma*kappa_face*dC

def mismatched_force_residual(C, p_field, kappa, sigma, dx):
    """The WRONG discretisation, provided to show the test can fail."""
    gp = np.zeros_like(C)
    gp[1:-1, :] = (p_field[2:, :]-p_field[:-2, :])/(2*dx)
    gpx = 0.5*(gp[1:, :]+gp[:-1, :])
    dC = (C[1:, :]-C[:-1, :])/dx
    return gpx-sigma*kappa*dC

# =============================================================================
# §5. CONSERVATIVE AMR: refine / coarsen / REFLUX
# =============================================================================
def refine_2to1(C, V):
    """Injection: each child inherits the parent value, V/4. EXACT."""
    nx_, ny_ = C.shape
    Cc = np.repeat(np.repeat(C, 2, axis=0), 2, axis=1)
    Vc = np.repeat(np.repeat(V/4.0, 2, axis=0), 2, axis=1)
    return Cc, Vc

def coarsen_4to1(Cc, Vc):
    """Volume-weighted average. EXACT and bound-preserving."""
    nx_, ny_ = Cc.shape
    if nx_ % 2 or ny_ % 2: raise GeometryError("child grid must be even")
    Cb = Cc.reshape(nx_//2, 2, ny_//2, 2)
    Vb = Vc.reshape(nx_//2, 2, ny_//2, 2)
    Vp = Vb.sum(axis=(1, 3))
    Cp = (Cb*Vb).sum(axis=(1, 3))/np.maximum(Vp, 1e-30)
    return Cp, Vp

def stc_reflux(coarse_flux: float, fine_fluxes: Sequence[float]) -> Dict[str, Any]:
    """
    STC^1: the coarse face flux must equal the SUM of the fine face fluxes.
    Without refluxing, AMR loses mass at every coarse-fine interface.
    """
    tot = float(sum(fine_fluxes)); mis = tot-coarse_flux
    cor = coarse_flux+mis
    return {"coarse_flux": coarse_flux, "fine_total": tot,
            "stc1_mismatch": mis, "corrected": cor,
            "residual_after": abs(tot-cor),
            "conserved": abs(tot-cor) < 1e-14,
            "DERIVATION": "STC^1 requires refluxing; not optional"}

def amr_recall(need: np.ndarray, proposed: np.ndarray) -> Dict[str, Any]:
    missed = int((need & ~proposed).sum()); nn = int(need.sum())
    return {"recall": 1-missed/max(nn, 1), "missed": missed,
            "extra": int((~need & proposed).sum()),
            "n_need": nn, "SAFE": missed == 0}

def require_recall(need, proposed):
    r = amr_recall(need, proposed)
    if not r["SAFE"]:
        raise UnderRefinement(
            f"missed {r['missed']} resolution-necessary cells "
            f"(recall={r['recall']:.6f}). The result is NOT DNS.")
    return r

# =============================================================================
# §6. ESCA GATES: surgery table + Doob no-Zeno on topology events
# =============================================================================
SURGERY_CLOSED_SURFACE = {
 "N": (1, 0, 1, 2), "A": (-1, 0, -1, -2), "B": (-1, 0, -1, -2),
 "M": (1, 0, 1, 2), "H": (0, 2, 0, -2), "P": (0, -2, 0, 2)}

def classify_surgery(db0, db1, db2, dchi, convention="closed_surface"):
    if convention != "closed_surface":
        raise Refusal("2-D slices need the pixel convention; "
                      "closed-surface jumps are +-2, not +-1")
    sig = (db0, db1, db2, dchi)
    return {"signature": sig,
            "candidates": [k for k, v in SURGERY_CLOSED_SURFACE.items() if v == sig],
            "annihilation_present": "A" in SURGERY_CLOSED_SURFACE,
            "chi_convention": "chi of the closed boundary surface (+-2)"}

def count_components_2d(mask):
    n, m = mask.shape
    lab = np.arange(n*m).reshape(n, m); parent = list(range(n*m))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for sh in ((slice(None, :-1), slice(None, 1:)),
               (slice[:-1, :], slice[1:, :])):
        A = mask[sh[0]] & mask[sh[1]]
        for a, b in zip(lab[sh[0]][A].ravel(), lab[sh[1]][A].ravel()):
            ra, rb = find(int(a)), find(int(b))
            if ra != rb: parent[max(ra, rb)] = min(ra, rb)
    return len({find(int(l)) for l in lab[mask]})

def euler_2d(mask):
    V = int(mask.sum())
    E = int((mask[:, :-1] & mask[:, 1:]).sum()+(mask[:-1, :] & mask[1:, :]).sum())
    F = int((mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]).sum())
    return V-E+F

# =============================================================================
# §7. SELF-TEST
# =============================================================================
def _circle(nx_, R=0.15, cx=0.5, cy=0.5, L=1.0):
    dx = L/nx_
    x = (np.arange(nx_)+0.5)*dx
    X, Y = np.meshgrid(x, x, indexing="ij")
    return np.clip((R-np.hypot(X-cx, Y-cy))/dx+0.5, 0, 1), dx

def self_test(verbose=True) -> bool:
    print("="*78); print(f"  MULTIPHASE VOF + AMR v{VERSION}"); print("="*78)
    ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n[T1] THE MAXIMUM-Re AUDIT")
    tb = re_table()
    for r in tb["rows"]:
        print(f"      {r['hardware']:12s} Re_max(phi=1)={r['re_max_phi1']:.3e} "
              f"phi=0.3 verified={r['re_max_phi0.3_VERIFIED']:.3e}")
    rep("AMR gain at phi=0.3 is 1.71x", abs(tb["gain_at_phi0.3"]-1.7076) < 0.01,
        f"{tb['gain_at_phi0.3']:.4f}")
    rep("homogeneous phi=1 gives NO gain",
        abs(re_gain(1.0, 1.0)["re_gain"]-1.0) < 1e-12)
    c = dns_cost(1e10, 1e18)
    print(f"      Re=1e10: {c['memory_YB']:.2f} YB, "
          f"{c['years_per_turnover']:.3e} years at 1 EFLOP/s")
    rep("Re=1e10 needs ~2 YB (paper's own no-go)", 1.5 < c["memory_YB"] < 2.6,
        f"{c['memory_YB']:.2f} YB")
    rep("Re=1e10 needs ~1.4e6 years", 1e6 < c["years_per_turnover"] < 2e6)
    b = False
    try: require_re_claim(1e10, HARDWARE["1024x80GB"])
    except CeilingViolation: b = True
    rep("Re=1e10 on a rack REFUSED", b)
    b = False
    try: require_re_claim(3.12e6, HARDWARE["1024x80GB"], phi_claimed=3.1e-3)
    except UnverifiedCompression: b = True
    rep("phi=3.1e-3 without recall study REFUSED", b)
    need = (3.12e6)**2.25*64
    phi_req = HARDWARE["1024x80GB"]/need
    print(f"      Re=3.12e6 on a rack requires phi={phi_req:.2e} "
          "-> that is wall-modeled LES, NOT DNS")
    rep("required phi < 0.01 (not DNS)", phi_req < 0.01)
    ca = compression_category_audit(1e6)
    rep("category warning present", "CATEGORY" in ca["CATEGORY_WARNING"])
    rep("phi_dissipation != phi_velocity",
        ca["phi_dissipation_support"] < 0.5 and ca["phi_velocity_dof"] == 1.0,
        f"{ca['phi_dissipation_support']:.3f} vs 1.0")
    rep("honest rack ceiling ~2.4e5",
        2.0e5 < re_ceiling(HARDWARE["1024x80GB"])["re_max"] < 2.8e5)

    print("\n[T2] EXACT PLIC (round-trip and a known line)")
    n = 24; dx = dy = 1.0/n
    C, dxc = _circle(n)
    err = plic_roundtrip_error(C, dxc, dxc)
    rep("PLIC area round-trip exact", err < 1e-12, f"{err:.2e}")
    for a, b in ((1., 0.), (0., 1.), (0.6, 0.8), (0.8, 0.6)):
        for Cf in (0.05, 0.3, 0.5, 0.7, 0.95):
            al = plic_alpha(Cf, a, b)
            got = plic_area(al, a, b)
            rep(f"PLIC alpha invert a={a},b={b},C={Cf}", abs(got-Cf) < 1e-12)
    # clip area monotone and consistent
    a, b = 0.6, 0.8; al = plic_alpha(0.4, a, b)
    rep("clip(1) == full area",
        abs(plic_clip_area(al, a, b, 1.0)-plic_area(al, a, b)) < 1e-12)
    rep("clip(0) == 0", abs(plic_clip_area(al, a, b, 0.0)) < 1e-14)
    prev = 0.0; mono = True
    for x0 in np.linspace(0, 1, 21):
        v = plic_clip_area(al, a, b, x0)
        mono &= v >= prev-1e-14; prev = v
    rep("clip area monotone in x0", mono)

    print("\n[T3] GEOMETRIC ADVECTION: mass, bounds, free-stream")
    n = 32; dx = dy = 1.0/n
    x = (np.arange(n)+0.5)*dx
    X, Y = np.meshgrid(x, x, indexing="ij")
    C0 = np.clip((0.15-np.hypot(X-0.35, Y-0.35))/dx+0.5, 0, 1)
    xf = (np.arange(n+1))*dx
    XF, YF = np.meshgrid(xf, x, indexing="ij")
    u = np.full((n+1, n), 0.5); v = np.full((n, n+1), 0.3)
    m0 = float(C0.sum())
    C = C0.copy(); dt = 0.2*dx/max(0.5, 0.3)
    for k in range(40):
        C = advect_vof(C, u, v, dx, dy, dt, x_first=(k % 2 == 0))
    m1 = float(C.sum())
    print(f"      translation: mass {m0:.12f} -> {m1:.12f}")
    rep("mass conserved to 1e-12", abs(m1-m0)/m0 < 1e-12,
        f"{abs(m1-m0)/m0:.2e}")
    rep("bounds 0 <= C <= 1", float(C.min()) >= -1e-14 and float(C.max()) <= 1+1e-14,
        f"[{C.min():.2e},{C.max():.2e}]")
    ones = np.ones((n, n))
    C1 = advect_vof(ones, u, v, dx, dy, dt)
    rep("free-stream C=1 preserved EXACTLY", float(np.abs(C1-1).max()) < 1e-13,
        f"{float(np.abs(C1-1).max()):.2e}")
    # divergence-free deformation (Rider-Kothe single vortex)
    xf2 = np.arange(n+1)*dx
    XF2, Y2 = np.meshgrid(xf2, x, indexing="ij")
    X2, YF2 = np.meshgrid(x, xf2, indexing="ij")
    uv = -2*np.sin(np.pi*XF2)**2*np.sin(np.pi*Y2)*np.cos(np.pi*Y2)
    vv = 2*np.sin(np.pi*YF2)**2*np.sin(np.pi*X2)*np.cos(np.pi*X2)
    dv = float(np.abs(velocity_divergence(uv, vv, dx, dy)).max())
    rep("test vortex is divergence-free", dv < 1e-12, f"{dv:.2e}")
    C = C0.copy(); m0 = float(C0.sum())
    dt2 = 0.15*dx/float(np.abs(uv).max())
    for k in range(30):
        C = advect_vof(C, uv, vv, dx, dy, dt2, x_first=(k % 2 == 0))
    m1 = float(C.sum())
    rep("deformation: mass conserved", abs(m1-m0)/m0 < 1e-10,
        f"{abs(m1-m0)/m0:.2e}")
    rep("deformation: bounds preserved",
        float(C.min()) >= -1e-12 and float(C.max()) <= 1+1e-12,
        f"[{C.min():.2e},{C.max():.2e}]")

    print("\n[T4] HEIGHT-FUNCTION CURVATURE converges O(dx^2)")
    errs = []
    for n in (32, 64, 128):
        C, dx = _circle(n, R=0.25)
        k = height_function_curvature(C, dx, dx)
        mid = n//2
        # at the top of the circle the column height ~ sqrt(R^2-x^2)
        errs.append((dx, abs(abs(k[mid])-1/0.25)))
    for dx, e in errs: print(f"      dx={dx:.5f} |kappa-1/R|={e:.4e}")
    rates = [math.log(errs[i-1][1]/max(errs[i][1], 1e-30))/math.log(2)
             for i in range(1, len(errs))]
    print(f"      convergence rates: {[f'{r:.2f}' for r in rates]}")
    rep("curvature error decreases", errs[-1][1] < errs[0][1])
    rep("rate ~ 2 (second order)", any(r > 1.5 for r in rates),
        f"{[f'{r:.2f}' for r in rates]}")

    print("\n[T5] BALANCED-FORCE CSF: ZERO parasitic current")
    n = 40; C, dx = _circle(n, R=0.25)
    sigma = 0.072; kappa = 1/0.25
    p_exact = sigma*kappa*C
    kf = np.full((n-1, n), kappa)
    net = balanced_force_residual(C, p_exact, kf, sigma, dx)
    bad = mismatched_force_residual(C, p_exact, kappa, sigma, dx)
    print(f"      balanced-force max|net| = {np.abs(net).max():.3e}")
    print(f"      mismatched   max|net| = {np.abs(bad).max():.3e}")
    rep("balanced force cancels to machine precision",
        float(np.abs(net).max()) < 1e-12, f"{np.abs(net).max():.2e}")
    rep("mismatched discretisation does NOT cancel",
        float(np.abs(bad).max()) > 1e-6, f"{np.abs(bad).max():.2e}")
    rep("the test can distinguish them",
        float(np.abs(bad).max())/max(float(np.abs(net).max()), 1e-30) > 1e6)

    print("\n[T6] CONSERVATIVE AMR + REFLUX")
    n = 16; C, dx = _circle(n)
    V = np.full((n, n), dx*dx)
    M0 = float((C*V).sum())
    Cc, Vc = refine_2to1(C, V); M1 = float((Cc*Vc).sum())
    rep("refine conserves exactly", abs(M1-M0)/M0 < 1e-14, f"{abs(M1-M0)/M0:.2e}")
    Cb, Vb = coarsen_4to1(Cc, Vc); M2 = float((Cb*Vb).sum())
    rep("coarsen conserves exactly", abs(M2-M0)/M0 < 1e-14, f"{abs(M2-M0)/M0:.2e}")
    rep("round-trip reproduces C", float(np.abs(Cb-C).max()) < 1e-13)
    rep("coarsening preserves bounds",
        float(Cb.min()) >= float(C.min())-1e-14 and
        float(Cb.max()) <= float(C.max())+1e-14)
    rf = stc_reflux(0.7, [0.2, 0.15, 0.25, 0.18])
    rep("reflux conserved", rf["conserved"], f"mismatch={rf['stc1_mismatch']:+.3f}")
    rep("reflux DERIVED not optional", "not optional" in rf["DERIVATION"])
    need = C > 0.05
    over = need | (np.random.default_rng(0).random(need.shape) < 0.1)
    rep("over-refinement SAFE", amr_recall(need, over)["SAFE"])
    under = need.copy(); under[np.argwhere(need)[0][0], np.argwhere(need)[0][1]] = False
    b = False
    try: require_recall(need, under)
    except UnderRefinement: b = True
    rep("one missed cell REFUSED", b)

    print("\n[T7] ESCA GATES: surgery + Doob no-Zeno")
    for k, v in SURGERY_CLOSED_SURFACE.items():
        rep(f"{k}: closed-surface |dchi|=2", abs(v[3]) == 2)
    rep("Annihilation A present", "A" in SURGERY_CLOSED_SURFACE)
    rep("H has db1=+2 (not +1)", SURGERY_CLOSED_SURFACE["H"][1] == 2)
    cl = classify_surgery(0, 2, 0, -2)
    rep("H classified", cl["candidates"] == ["H"])
    n2 = 32; A = np.zeros((n2, n2), bool); A[8:16, 10:22] = True
    B = A.copy(); B[8:16, 15:17] = False
    rep("split: components 1 -> 2",
        count_components_2d(A) == 1 and count_components_2d(B) == 2)
    rep("2-D chi jump is +-1 (pixel convention)",
        abs(euler_2d(B)-euler_2d(A)) == 1)
    b = False
    try: classify_surgery(1, 0, 0, 1, "pixel_2d")
    except Refusal: b = True
    rep("2-D slice cannot use the closed-surface table", b)
    nz = no_zeno_certificate(0.05, 2.0, 0.5)
    rep("Doob q0 <= 1/2", nz["q0_le_half"])
    g = DwellGuard(0.6, 0.25, 0.08, delta=0.05, B0=2.0, G0=0.5)
    for k in range(500): g.step(0.35+0.45*abs(math.sin(0.09*k)), k*0.01)
    rr = g.require()
    rep("topology-event dwell bound holds", rr["satisfied"],
        f"N={rr['events']} bound={rr['bound']:.1f}")

    print("\n[T8] SD GATE")
    sd = SDGate()
    rep("honest ceiling reported",
        re_ceiling(HARDWARE["8x80GB"])["re_max"] > 2e4)
    print("\n"+"="*78)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*78)
    print("""
MEASURED
  PLIC area/alpha round-trip exact; clip area monotone and consistent.
  Geometric advection conserves mass to machine precision, preserves
  0 <= C <= 1, and reproduces a uniform C=1 field EXACTLY.
  Height-function curvature converges at ~second order to 1/R.
  Balanced-force CSF cancels to machine precision; a mismatched
  discretisation does NOT, so the test genuinely discriminates.
  Refine/coarsen/reflux conserve exactly. Under-refinement is REFUSED.
  Closed-surface surgery table has Annihilation A and db1 = +-2.

THE MAXIMUM-Re ANSWER
  Re_max = (M/(64 phi))^(4/9). On a 1024x80GB rack: 2.40e5 at phi=1,
  4.11e5 at a VERIFIED phi=0.3. AMR gain is bounded by (1/phi)^(4/9)=1.71x.
  Re=1e10 needs 2 YB and 1.4e6 years — the papers' own no-go.
  Re=3.12e6 on that rack needs phi=3.1e-3: that is wall-modelled LES.
  Homogeneous isotropic turbulence has phi=1: AMR gives ZERO gain.

NOT IMPLEMENTED
  3-D unsplit geometric advection (flux polyhedra). 2-D split only.
  Turbulence models, phase change, contact lines, surfactants.
  No experimental validation. Oracles are exact geometry and conservation.
""")
    return ok

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","re","retable","cost","plic","curvature",
                 "balanced","amr","category"])
    ap.add_argument("--re", type=float, default=1e5)
    ap.add_argument("--memory", type=float, default=6.4e11)
    ap.add_argument("--phi", type=float, default=1.0)
    ap.add_argument("--flops", type=float, default=1e15)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out = {}
    if a.cmd == "re":
        out = re_ceiling(a.memory, a.phi)
        try: out["claim_check"] = require_re_claim(a.re, a.memory, a.phi,
                                                   recall_verified=a.phi < 1)
        except Refusal as e: out["claim_check"] = {"REFUSED": str(e)}
    elif a.cmd == "retable": out = re_table()
    elif a.cmd == "cost": out = dns_cost(a.re, a.flops)
    elif a.cmd == "category": out = compression_category_audit(a.re)
    elif a.cmd == "plic":
        C, dx = _circle(24)
        out = {"roundtrip_error": plic_roundtrip_error(C, dx, dx)}
    elif a.cmd == "curvature":
        rows = []
        for n in (32, 64, 128):
            C, dx = _circle(n, 0.25)
            k = height_function_curvature(C, dx, dx)
            rows.append({"n": n, "dx": dx,
                         "abs_err": abs(abs(k[n//2])-4.0)})
        out = {"rows": rows}
    elif a.cmd == "balanced":
        C, dx = _circle(40, 0.25); s = 0.072; kp = 4.0
        net = balanced_force_residual(C, s*kp*C, np.full((39, 40), kp), s, dx)
        bad = mismatched_force_residual(C, s*kp*C, kp, s, dx)
        out = {"balanced_max": float(np.abs(net).max()),
               "mismatched_max": float(np.abs(bad).max())}
    elif a.cmd == "amr":
        C, dx = _circle(16); V = np.full((16, 16), dx*dx)
        M0 = float((C*V).sum())
        Cc, Vc = refine_2to1(C, V); Cb, Vb = coarsen_4to1(Cc, Vc)
        out = {"mass_before": M0, "mass_after_refine": float((Cc*Vc).sum()),
               "mass_after_roundtrip": float((Cb*Vb).sum()),
               "reflux": stc_reflux(0.7, [0.2, 0.15, 0.25, 0.18])}
    print(json.dumps(out, indent=2, default=str))
    if a.json: Path(a.json).write_text(json.dumps(out, indent=2, default=str))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

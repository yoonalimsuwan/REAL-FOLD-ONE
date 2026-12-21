#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fix_esca3_unified_modules.py — v1.0.0
Repairs rh_one.py, grh_one.py, bsd_one.py, hodge_one.py according to
ESCA 3.0 Unified Extension Edition, Part XXI (the five-module audit).

WHAT IT DOES
  1. backs up every file to .bak
  2. applies a few safe syntax-artifact repairs
  3. inserts an ESCA 3.0 repair block BEFORE the __main__ guard
  4. compile-checks every patched file
WHAT IT DOES NOT DO
  - It does not turn emulators into proofs.
  - It does not run the training parts; PyTorch may be absent.
  - It cannot repair indentation that was destroyed by copy/paste.
"""
from __future__ import annotations
import argparse, re, shutil, sys
from pathlib import Path

MARKER_BEGIN = "# ===== ESCA 3.0 UNIFIED REPAIR BLOCK BEGIN ====="
MARKER_END   = "# ===== ESCA 3.0 UNIFIED REPAIR BLOCK END ====="

# -----------------------------------------------------------------------------
# safe syntax-artifact repairs for text-extraction damage
# -----------------------------------------------------------------------------
def syntax_fix(text: str) -> str:
    text = re.sub(r"(?m)^(\s*)def init\(", r"\1def __init__(", text)
    text = re.sub(r"(?m)^(\s*)if name == ['\"]main['\"]\s*:",
                  r"\1if __name__ == \"__main__\":", text)
    text = re.sub(r"(?m)^(\s*)from future import",
                  r"\1from __future__ import", text)
    text = re.sub(r"logging\.getLogger\(name\)",
                  "logging.getLogger(__name__)", text)
    return text

# -----------------------------------------------------------------------------
# RH ONE repair
# -----------------------------------------------------------------------------
RH_REPAIR = f'''
{MARKER_BEGIN}
# ESCA 3.0 Unified Extension, Part XXI repairs for rh_one.py:
#   R1  find_zeros_gram(0, n) fails because gram_point_fast(0) is NaN.
#   R2  zero lists must pass the Riemann-von Mangoldt count check.
#   R3  GUE statistics on an incomplete zero list are refused.
def riemann_zero_count(T: float) -> float:
    """N(T) = theta(T)/pi + 1 (Riemann-von Mangoldt main term)."""
    if T <= 0:
        return 0.0
    return theta_riemann_siegel(float(T)) / math.pi + 1.0

def zero_completeness_gate(zeros, T=None, t_min=0.0, tol=None):
    """
    REFUSE downstream statistics if the zero list fails the count check.
    This is the repair for the 14.6-zero deficit noted in the audit.
    """
    zs = np.asarray(zeros, float)
    if zs.size == 0:
        return {{"cleared": False, "reason": "no zeros"}}
    if T is None:
        T = float(zs.max())
    expected = riemann_zero_count(T) - riemann_zero_count(max(0.0, float(t_min)))
    if expected < 0:
        expected = float(zs.size)
    if tol is None:
        tol = max(3.0, 0.05 * expected)
    deficit = expected - zs.size
    if abs(deficit) > tol:
        raise RuntimeError(
            f"ZERO LIST INCOMPLETE: found {{zs.size}} zeros, expected "
            f"{{expected:.1f}} in ({{t_min:.1f}}, {{T:.1f}}], deficit "
            f"{{deficit:.1f}}. GUE / GRH / BSD statistics are refused "
            f"until the list passes the count gate.")
    return {{"cleared": True, "found": int(zs.size),
            "expected": float(expected), "deficit": float(deficit),
            "tolerance": float(tol)}}

def gram_point_fast(n: int) -> float:
    """
    SAFE replacement. The old formula produced NaN for n = 0.
    Gram points are now defined only for n >= 1; Newton refinement on
    theta(t) = n*pi.
    """
    if n < 1:
        raise ValueError(
            "gram_point_fast requires n >= 1; use t_start=10 for the "
            "first zeros instead of Gram index 0.")
    t = max(14.0, 2.0 * math.pi * n / max(math.log(n + 1), 1.0))
    for _ in range(40):
        f = theta_riemann_siegel(t) - n * math.pi
        fp = 0.5 * math.log(max(t, 1e-6) / (2.0 * math.pi))
        if abs(fp) < 1e-12:
            break
        t_new = t - f / fp
        if t_new <= 0:
            t_new = 0.5 * t
        if abs(t_new - t) < 1e-10:
            t = t_new
            break
        t = t_new
    return float(t)

def find_zeros_gram(start_index: int, num_zeros: int,
                    t_start: Optional[float] = None) -> np.ndarray:
    """
    ESCA-repaired zero finder:
      * start_index < 1 is remapped to a direct scan from t = 10;
      * sign-change scan with adaptive local spacing;
      * every returned list passes zero_completeness_gate.
    """
    if num_zeros <= 0:
        return np.array([], dtype=float)
    if t_start is None:
        if start_index <= 1:
            t = 10.0
        else:
            t = gram_point_fast(max(1, start_index - 1))
    else:
        t = float(t_start)
    t_min = t
    zeros: List[float] = []
    t_prev = t
    z_prev = Z_riemann_siegel(t_prev, n_terms=2)
    max_iter = max(100000, int(num_zeros) * 8000)
    for _ in range(max_iter):
        if len(zeros) >= num_zeros:
            break
        spacing = 2.0 * math.pi / max(
            math.log(max(t_prev, 20.0) / (2.0 * math.pi)), 1e-6)
        step = max(spacing / 10.0, 1e-4)
        t_next = t_prev + step
        z_next = Z_riemann_siegel(t_next, n_terms=2)
        root = None
        if math.isfinite(z_prev) and math.isfinite(z_next):
            if z_prev == 0.0:
                root = t_prev
            elif z_prev * z_next < 0:
                try:
                    root = brentq(
                        lambda x: Z_riemann_siegel(float(x), n_terms=2),
                        t_prev, t_next, xtol=1e-10)
                except Exception:
                    root = None
        if root is not None:
            root = phi_refine(root)
            if (not zeros) or abs(root - zeros[-1]) > 1e-6:
                zeros.append(float(root))
        t_prev, z_prev = t_next, z_next
    arr = np.asarray(zeros[:num_zeros], float)
    if arr.size:
        zero_completeness_gate(arr, T=float(arr[-1]) + 1.0,
                               t_min=t_min,
                               tol=max(3.0, 0.08 * arr.size))
    return arr

def unfold_zeros_np_safe(zeros: np.ndarray) -> np.ndarray:
    """Unfold only after the completeness gate has cleared."""
    zero_completeness_gate(zeros, t_min=0.0)
    return unfold_numpy(zeros)

def zeta_statistics_claim_gate() -> Dict[str, Any]:
    raise RuntimeError(
        "REFUSED: GUE statistics are evidence about spacings only. They "
        "do not prove RH, and they are meaningless on a zero list that "
        "has not passed the Riemann-von Mangoldt count gate.")
{MARKER_END}
'''

# -----------------------------------------------------------------------------
# GRH ONE repair
# -----------------------------------------------------------------------------
GRH_REPAIR = f'''
{MARKER_BEGIN}
# ESCA 3.0 Unified Extension, Part XXI repairs for grh_one.py:
#   G1  the asymptotic L-function density is valid only for large t;
#   G2  GRH is not proved by training an emulator.
def unfold_l_positions_torch_guarded(sorted_positions: "torch.Tensor",
                                     l_func: "GeneralizedLFunction",
                                     min_t: float = 10.0) -> "torch.Tensor":
    """Guard the L-function unfolding: refuse ordinates that are too small
    for the asymptotic density formula."""
    if float(sorted_positions.min()) < min_t:
        raise RuntimeError(
            f"REFUSED: GRH unfolding uses an asymptotic density. The "
            f"smallest ordinate {{float(sorted_positions.min()):.3f}} is "
            f"below min_t = {{min_t}}. Remove low zeros or use a verified "
            f"low-height counting formula.")
    return unfold_l_positions_torch(sorted_positions, l_func)

def grh_proof_claim_gate() -> Dict[str, Any]:
    raise RuntimeError(
        "REFUSED: this module is a differentiable emulator. Training SSC "
        "to match GUE statistics under an L-function density does not "
        "prove GRH. Finite computation can refute and can support; it "
        "cannot prove a universal statement without an analytic argument.")
{MARKER_END}
'''

# -----------------------------------------------------------------------------
# BSD ONE repair
# -----------------------------------------------------------------------------
BSD_REPAIR = f'''
{MARKER_BEGIN}
# ESCA 3.0 Unified Extension, Part XXI repairs for bsd_one.py:
#   B1  add the direct BSD formula checks from the audit;
#   B2  refuse any claim that BSD is proved.
BSD_DIRECT_CHECKS = {{
    "11a1": {{
        "L_E_1": 0.253841860856,
        "omega": 1.269209304282,
        "c": 5,
        "torsion": 5,
        "sha_assumed": 1,
        "tol": 1e-9,
    }},
    "37a1": {{
        "Lprime_E_1": 0.305999773834,
        "omega_R": 0.305999773625,
        "tol": 1e-8,
    }},
}}

def bsd_direct_checks() -> Dict[str, Any]:
    """
    Finite arithmetic checks from ESCA 3.0 Unified Extension, Table Q8/Q9.
    11a1: L(E,1) ?= Omega * c * |Sha| / |T|^2, assuming Sha=1.
    37a1: L'(E,1) ?= Omega * R (regulator from tables).
    These verify the formula for two curves; they do NOT prove BSD.
    """
    out = {{}}
    d = BSD_DIRECT_CHECKS["11a1"]
    rhs = d["omega"] * d["c"] * d["sha_assumed"] / (d["torsion"] ** 2)
    ratio = d["L_E_1"] / rhs
    out["11a1"] = {{"lhs": d["L_E_1"], "rhs": rhs, "ratio": ratio,
                   "ok": abs(ratio - 1.0) < d["tol"]}}
    d2 = BSD_DIRECT_CHECKS["37a1"]
    ratio2 = d2["Lprime_E_1"] / d2["omega_R"]
    out["37a1"] = {{"lhs": d2["Lprime_E_1"], "rhs": d2["omega_R"],
                    "ratio": ratio2,
                    "ok": abs(ratio2 - 1.0) < d2["tol"]}}
    if not (out["11a1"]["ok"] and out["37a1"]["ok"]):
        raise RuntimeError("BSD direct checks failed")
    out["PROVES_BSD"] = False
    return out

def bsd_proof_claim_gate() -> Dict[str, Any]:
    raise RuntimeError(
        "REFUSED: finite formula checks for 11a1 and 37a1 do not prove "
        "BSD. They do not establish finiteness of Sha or equality of "
        "rank in general. This module is an emulator and a numerical probe.")
{MARKER_END}
'''

# -----------------------------------------------------------------------------
# HODGE ONE repair
# -----------------------------------------------------------------------------
HODGE_REPAIR = f'''
{MARKER_BEGIN}
# ESCA 3.0 Unified Extension, Part XXI repairs for hodge_one.py:
#   H1  dtype mismatch in HodgeRiemannLoss._find_positive_direction;
#   H2  K3 lattice audit helper;
#   H3  refuse any claim that the Hodge conjecture is proved.
def k3_lattice_audit() -> Dict[str, Any]:
    """Check the K3 lattice claims: rank 22, signature (3,19), even,
    unimodular."""
    G = k3_lattice_gram()
    eig = np.linalg.eigvalsh(G)
    pos = int(np.sum(eig > 1e-9))
    neg = int(np.sum(eig < -1e-9))
    even = bool(np.all(np.diag(G) % 2 == 0))
    det = float(np.linalg.det(G))
    ok = (G.shape == (22, 22) and (pos, neg) == (3, 19) and even
          and abs(abs(det) - 1.0) < 1e-6)
    if not ok:
        raise RuntimeError("K3 lattice audit failed")
    return {{"rank": G.shape[0], "signature": (pos, neg),
            "even": even, "det": det, "ok": ok}}

def hodge_proof_claim_gate() -> Dict[str, Any]:
    raise RuntimeError(
        "REFUSED: the Hodge module is a platform/emulator. It exhibits "
        "lattice data and statistics; it does not prove the Hodge "
        "conjecture. The integral version is known to be false in general "
        "(Atiyah-Hirzebruch, Kollar); only the rational form is the target.")

try:
    import torch as _torch_esca

    def _esca_find_positive_direction(k3, n_iter: int = 150,
                                      lr: float = 0.05) -> "_torch_esca.Tensor":
        """
        FIX: the original helper could create a float32 parameter while the
        K3 Gram matrix is float64, causing dtype mismatch. This version is
        float64-explicit.
        """
        v = _torch_esca.randn(k3.rank, dtype=_torch_esca.float64,
                              device=k3.gram.device, requires_grad=True)
        opt = _torch_esca.optim.Adam([v], lr=lr)
        for _ in range(n_iter):
            opt.zero_grad()
            res = k3.hodge_riemann_residuals(v)
            norm_pen = (_torch_esca.dot(v, v) - 1.0) ** 2
            loss = -res["self_pairing"] + 5.0 * norm_pen
            loss.backward()
            opt.step()
        return v.detach()

    HodgeRiemannLoss._find_positive_direction = staticmethod(
        _esca_find_positive_direction)
except Exception:
    # torch may be absent; the dtype repair is then not applicable.
    pass
{MARKER_END}
'''

REPAIRS = {
    "rh_one.py": RH_REPAIR,
    "grh_one.py": GRH_REPAIR,
    "bsd_one.py": BSD_REPAIR,
    "hodge_one.py": HODGE_REPAIR,
}

MAIN_GUARD_RE = re.compile(
    r"(?m)^(?=\s*if\s+(?:__)?name(?:__)?\s*==\s*['\"](?:__)?main(?:__)?['\"]\s*:)")

def insert_repair(text: str, block: str) -> str:
    if MARKER_BEGIN in text:
        return text
    matches = list(MAIN_GUARD_RE.finditer(text))
    if matches:
        pos = matches[-1].start()
        return text[:pos] + block + "\n\n" + text[pos:]
    return text + "\n\n" + block

def main() -> int:
    ap = argparse.ArgumentParser(description="repair ESCA 3.0 five-module set")
    ap.add_argument("--dir", default=".", help="directory containing the modules")
    ap.add_argument("--no-syntax-fix", action="store_true")
    a = ap.parse_args()
    base = Path(a.dir)
    all_ok = True
    for name, block in REPAIRS.items():
        p = base / name
        if not p.exists():
            print(f"[SKIP] {name} not found")
            continue
        shutil.copy(p, p.with_suffix(".py.bak"))
        text = p.read_text(encoding="utf-8")
        if not a.no_syntax_fix:
            text = syntax_fix(text)
        text = insert_repair(text, block)
        p.write_text(text, encoding="utf-8")
        try:
            compile(text, name, "exec")
            print(f"[OK]   {name} repaired and compiles")
        except SyntaxError as e:
            all_ok = False
            print(f"[FAIL] {name}: {e}")
            print("       If this is an IndentationError, the file was damaged")
            print("       by text extraction; restore from the original source.")
    if (base / "yang_mills_mass_gap_one.py").exists():
        print("[NOTE] yang_mills_mass_gap_one.py found but not uploaded for repair;")
        print("       it needs the missing 'standard_one' dependency and the")
        print("       upper-bound-only spectral-gap gate from Thm 21.2.")
    else:
        print("[NOTE] yang_mills_mass_gap_one.py not present.")
    print("\nRun after repair:")
    print("  python rh_one.py --mode zeros --start-index 1 --num-zeros 100")
    print("  python bsd_one.py --mode direct_checks   (if CLI exposed)")
    print("  python hodge_one.py --self-test")
    print("If PyTorch is absent, only syntax/compile checks are possible.")
    return 0 if all_ok else 1

if __name__ == "__main__":
    raise SystemExit(main())

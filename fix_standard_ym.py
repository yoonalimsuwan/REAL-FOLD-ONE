#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fix_standard_ym.py — repair standard_one.py and yang_mills_mass_gap_one.py
according to ESCA 3.0 Unified Extension (Part XXI) and Full Edition v9.
Backs up, repairs, compile-checks. Does NOT turn a probe into a proof.
"""
from __future__ import annotations
import argparse, re, shutil
from pathlib import Path

MARK = "# ===== ESCA v9 REPAIR BLOCK ====="

# --- generic text-extraction damage -----------------------------------------
GENERIC = [
    (r"(?m)^(\s*)def\s+init\s*\(",              r"\1def __init__("),
    (r"(?m)^(\s*)def\s+init\s+\(",              r"\1def __init__("),
    (r"super\(\)\s*\.\s*init\s*\(\s*\)",        "super().__init__()"),
    (r"(?m)^(\s*)if\s+name\s*==\s*['\"]main['\"]\s*:",
     r'\1if __name__ == "__main__":'),
    (r"(?m)^(\s*)from\s+future\s+import",       r"\1from __future__ import"),
    (r"logging\.getLogger\(name\)",             "logging.getLogger(__name__)"),
    (r'"\s+"\s+"',                              '"""'),
    (r"(?m)^([=\-]{5,})\s*$",                   r"# \1"),
]

# --- standard_one.py specific ------------------------------------------------
STD = [
    (r"-1\s+3\s*:", "-13:"), (r"2\s+5\s*:", "25:"),
    (r"self\.sqrts\s+_grid", "self.sqrts_grid"),
    (r"se\s+lf\.engine", "self.engine"),
    (r"self\.engin\s+e\s*=", "self.engine ="),
    (r"\bass\s+ert\b", "assert"),
    (r"\blikel\s+ihood\b", "likelihood"),
    (r"laplace_approxima\s+tion", "laplace_approximation"),
    (r"\bret\s+urn\b", "return"),
    (r"\bcho\s+ices\s*=", "choices="),
    (r"type=st\s+r\b", "type=str"),
    (r"add_argum\s+ent", "add_argument"),
    (r"'--use-d\s+glap'", "'--use-dglap'"),
    (r"'--shower\b", "'--shower"),
    (r"action='store_tru\s+e'", "action='store_true'"),
    (r"cosmopower\.file\b", "cosmopower.__file__"),
    (r"\(\(-1\.\)\(k\)\)", "((-1.)**(k))"),
    (r"/\s*k2\b", "/ k**2"), (r"/\s*k3\b", "/ k**3"),
    (r"3s1s2", "3*s1*s2"),
    (r'f\s+"PID\{pid\}\s+"', 'f"PID{pid}"'),
    # SHADOWING BUG: local float chi2 hides scipy.stats.chi2
    (r"p_value\s*=\s*1\s*-\s*chi2\.cdf\(chi2,\s*ndof\)",
     "p_value = 1 - _chi2_dist.cdf(chi2_stat, ndof)"),
    (r"chi2\s*=\s*torch\.sum\(\(\(xsec_pred\s*-\s*xsec_data\)\s*/\s*total_err\)\*\*2\)\.item\(\)",
     "chi2_stat = torch.sum(((xsec_pred - xsec_data) / total_err)**2).item()"),
    (r"'chi2':\s*chi2,", "'chi2': chi2_stat,"),
    (r"ndof\}/\{ndof\}", "ndof}/{ndof}"),
    (r"\{chi2:\.1f\}", "{chi2_stat:.1f}"),
    (r"from scipy\.stats import linregress, chi2, norm",
     "from scipy.stats import linregress, norm\nfrom scipy.stats import chi2 as _chi2_dist"),
]

# --- yang_mills_mass_gap_one.py specific -------------------------------------
YM = [
    (r"math\.log\(M4\)",  "math.log(M**4)"),
    (r"math\.log\(m2\)",  "math.log(m**2)"),
    (r"math\.log\(m04\)", "math.log(m0**4)"),
    (r"math\.log\(m12\)", "math.log(m1**2)"),
    (r"1\.0\s*/\s*\(p\s+2\s*\+\s*0\.5\s+2\)", "1.0 / (p**2 + 0.5**2)"),
    (r"1\.0\s*/\s*\(p\s+2\s*\+\s*0\.3\s+2\)", "1.0 / (p**2 + 0.3**2)"),
    # ternary precedence: `1.0 + 0.1*f(x) if cond else 1.0` binds wrongly
    (r"modulation\s*=\s*1\.0\s*\+\s*0\.1\s*\*\s*self\.csoc\(r\)\s*if\s*hasattr\(self\.csoc,\s*'forward'\)\s*else\s*1\.0",
     "modulation = (1.0 + 0.1*self.csoc(r)) if callable(self.csoc) else 1.0"),
]

YM_APPEND = f'''
{MARK}
# ESCA 3.0 Unified Extension, Part XXI / Theorem 21.2 repairs.
# The Gribov Schwinger function CHANGES SIGN, so it is not the two-point
# function of a reflection-positive state and carries NO spectral-gap
# meaning. Data bound the gap from ABOVE only.

def schwinger_gribov(t, M=0.5, n_p=4001, p_max=40.0):
    """C(t) = int dp/(2pi) e^(ipt) p^2/(p^4+M^4). Sign-changing."""
    import numpy as np
    p = np.linspace(-p_max, p_max, n_p)
    D = p**2/(p**4 + M**4)
    return float(np.trapz(np.cos(p*t)*D, p)/(2*np.pi))

def schwinger_sign_check(M=0.5):
    ts = [1.0, 4.0, 6.0, 10.0]
    vals = [schwinger_gribov(t, M) for t in ts]
    return {{"t": ts, "C_t": vals,
            "changes_sign": any(v < 0 for v in vals),
            "REFLECTION_POSITIVE": False,
            "SPECTRAL_GAP_MEANING": False}}

def effective_mass(C, dt=1.0):
    """m_eff(t) = ln(C(t)/C(t+dt)); non-increasing, >= m. UPPER bound only."""
    import numpy as np
    C = np.asarray(C, float)
    if np.any(C <= 0):
        raise RuntimeError("REFUSED: C(t) <= 0; no positive spectral measure")
    return np.log(C[:-1]/C[1:])/dt

def gap_lower_bound_refusal():
    raise RuntimeError(
        "REFUSED (Thm 21.2): finite data cannot certify m > 0. For every "
        "eps > 0 the measure nu + eps*delta_0 shifts C(t) by the constant "
        "eps, indistinguishable at finite precision on [0,T]. Data give "
        "m <= m_eff(t), never m > 0.")

def sample_size_exponential(sigma, A, delta=0.1):
    """Prop 21.3: N >~ exp(2 sigma A)/delta^2 for relative error delta."""
    import math
    return math.exp(2*sigma*A)/delta**2

def su2_2d_area_law(t):
    """2D SU(2): <W(C)> = exp(-3t/8), t = enclosed area. [Cit][V]"""
    import math
    return math.exp(-3.0*t/8.0)

def u1_string_tension(beta=1.0):
    """U(1) lattice: <W> = (I1(beta)/I0(beta))^A; sigma = -ln(I1/I0)."""
    import math
    from scipy.special import i0, i1
    return -math.log(float(i1(beta)/i0(beta)))

_orig_extract = YangMillsMassGap.extract_mass_gap
def extract_mass_gap(self, method="pole_scan"):
    """WRAPPED: the returned number is a property of a FITTED CURVE,
    not of the spectrum of H. See Thm 21.2 and the sign check above."""
    val = _orig_extract(self, method)
    import logging
    logging.getLogger("YMGapOne").warning(
        "extract_mass_gap returns a fitted-curve parameter, NOT a spectral "
        "gap. Gribov Schwinger function changes sign; data bound the gap "
        "from above only (ESCA Thm 21.2).")
    return val
YangMillsMassGap.extract_mass_gap = extract_mass_gap
{MARK} END
'''


def patch(path: Path, rules, append: str = "") -> bool:
    src = path.read_text(encoding="utf-8")
    if MARK in src:
        print(f"[SKIP] {path.name} already repaired"); return True
    shutil.copy(path, path.with_suffix(".py.bak"))
    for pat, rep in GENERIC + rules:
        src = re.sub(pat, rep, src)
    if append:
        m = list(re.finditer(
            r"(?m)^(?=\s*if\s+__name__\s*==\s*['\"]__main__['\"]\s*:)", src))
        src = (src[:m[-1].start()] + append + "\n\n" + src[m[-1].start():]
               if m else src + "\n" + append)
    path.write_text(src, encoding="utf-8")
    try:
        compile(src, path.name, "exec")
        print(f"[OK]   {path.name} repaired and compiles"); return True
    except SyntaxError as e:
        print(f"[FAIL] {path.name}: {e}")
        print("       IndentationError => the copy lost indentation;")
        print("       restore the original source, then re-run.")
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    a = ap.parse_args(); base = Path(a.dir); ok = True
    for name, rules, app in (("standard_one.py", STD, ""),
                             ("yang_mills_mass_gap_one.py", YM, YM_APPEND)):
        p = base / name
        if p.exists(): ok &= patch(p, rules, app)
        else: print(f"[SKIP] {name} not found")
    print("\nThen run the CFD supplement:  python msps_ns_cfd_way_out.py selftest")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

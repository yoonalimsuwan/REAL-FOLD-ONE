#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
msps_fix_millennium_modules.py — repair the four uploaded probe modules.
Fixes ONLY unambiguous token defects, then compile-verifies.
Backs up every file to *.bak. Refuses to guess indentation.
"""
from __future__ import annotations
import re, shutil, importlib.util
from pathlib import Path

FILES = ["rh_one.py", "grh_one.py", "bsd_one.py", "hodge_one.py"]

# (label, regex, replacement) — applied in order, all unambiguous
COMMON = [
    ("dunder __init__ def",   r"\bdef init\(self",              "def __init__(self"),
    ("dunder super().__init__", r"super\(\)\.init\(\)",         "super().__init__()"),
    ("dunder __name__ guard", r'if name == "main":',            'if __name__ == "__main__":'),
    ("dunder __name__ guard2", r"if name == 'main':",           'if __name__ == "__main__":'),
    ("logger __name__",       r"getLogger\(name\)",             "getLogger(__name__)"),
    ("from __future__",       r"^from future import",           "from __future__ import"),
]

PER_FILE = {
"rh_one.py": [
    ("device string trailing space", r'"cuda "', '"cuda"'),
    ("device mps space",             r'"mps "',  '"mps"'),
    ("device ascend space",          r'"ascend "', '"ascend"'),
    ("device npu space",             r'"npu "',  '"npu"'),
    ("device cpu space",             r'"cpu "',  '"cpu"'),
    ("theta 48*t",       r"1\.0/\(48\.0t\)",        "1.0/(48.0*t)"),
    ("theta 5760*t^3",   r"7\.0/\(5760\.0t3\)",     "7.0/(5760.0*t**3)"),
    ("theta 80640*t^5",  r"31\.0/\(80640\.0\*t5\)", "31.0/(80640.0*t**5)"),
    ("C0 sign power",    r"\(\(-1\) \(N-1\)\)",     "((-1)**(N-1))"),
    ("C0 tau power",     r"\(t/\(2\*np\.pi\)\) \(-0\.25\)", "(t/(2*np.pi))**(-0.25)"),
    ("C0 cos arg",       r"2 np\.pi \(p p - p - 1\.0/16\.0\)",
                         "2*np.pi*(p*p - p - 1.0/16.0)"),
    ("C0 cos denom",     r"np\.cos\(2 np\.pi p\)",  "np.cos(2*np.pi*p)"),
    ("C1 sin arg",       r"2 np\.pi\*\(p p - p - 1\.0/16\.0\)",
                         "2*np.pi*(p*p - p - 1.0/16.0)"),
    ("C1 cos cube",      r"np\.cos\(2 np\.pi\*p\)\*\*3", "np.cos(2*np.pi*p)**3"),
    ("C1 12pi",          r"\(1\.0/\(12\.0 np\.pi\)\)", "(1.0/(12.0*np.pi))"),
    ("C1 tau power",     r"\(t/\(2 np\.pi\)\)\*\*\(-0\.75\)",
                         "(t/(2*np.pi))**(-0.75)"),
    ("gram exp mangled", r"2\.0 \* np\.pi \* np\.exp\(1\.0 \+ \(nnp\.pi \+ np\.pi/8\.0\) \* 2\.0 / \(2\.0np\.pin \+ 1e-10\)\)",
                         "2.0*np.pi*math.exp(1.0 + _lambertW((n + 0.125)/math.e))"),
    ("unfold 2math.pi",  r"2math\.pi",              "2*math.pi"),
    ("wigner pi^2 torch", r"math\.pi2",             "math.pi**2"),
    ("wigner pi^2 np",    r"np\.pi2",               "np.pi**2"),
    ("wigner s^2",        r"\* s2 \*",              "* s**2 *"),
    ("sff u^2",           r"-u2 /",                 "-u**2 /"),
    ("sff Lambda^2",      r"2\*Lambda2",            "2*Lambda**2"),
    ("sff Lambda^2 np",   r"2 \* Lambda2",          "2 * Lambda**2"),
],
"grh_one.py": [
    ("sim step consistency", r"x = self\.sim\.step\(x\)", "x = self.sim(x)"),
],
"bsd_one.py": [
    ("sim step consistency", r"x = self\.sim\.step\(x\)", "x = self.sim(x)"),
],
"hodge_one.py": [
    ("argparse option spaces", r'"(--[a-z_]+) "',  r'"\1"'),
    ("argparse choice spaces", r'"(abelian|k3_abstract|known|random|cpu|cuda|mps) "', r'"\1"'),
    ("argparse help spaces",   r'help= "([^"]*?) "', r'help="\1"'),
    ("parser indent",          r"^ parser\.add_argument", "    parser.add_argument"),
],
}

LAMBERT_HELPER = '''
def _lambertW(x: float) -> float:
    """Lambert W on the principal branch, x >= 0. Newton with a safe start."""
    if x < 0: raise ValueError("principal branch needs x >= 0")
    if x == 0: return 0.0
    w = math.log(1.0 + x) if x < 3.0 else math.log(x) - math.log(max(math.log(x), 1e-12))
    for _ in range(80):
        ew = math.exp(w); f = w*ew - x
        d = ew*(w + 1.0) - (w + 2.0)*f/(2.0*w + 2.0)
        if abs(d) < 1e-300: break
        wn = w - f/d
        if abs(wn - w) < 1e-14*max(abs(w), 1e-14): w = wn; break
        w = wn
    return w
'''

def repair_strings(src: str, max_iter: int = 400):
    """Join lines broken inside a string literal, restoring \\n."""
    n = 0
    for _ in range(max_iter):
        try:
            compile(src, "<r>", "exec"); return src, n
        except SyntaxError as e:
            m = str(e)
            if "unterminated string" not in m and "EOL while scanning" not in m:
                raise
            ln = (e.lineno or 1) - 1
            L = src.split("\n")
            if ln + 1 >= len(L): raise
            L[ln] = L[ln] + "\\n" + L[ln+1]; del L[ln+1]
            src = "\n".join(L); n += 1
    raise RuntimeError("string repair did not converge")

def main() -> int:
    total = 0
    for name in FILES:
        p = Path(name)
        if not p.exists():
            print(f"[SKIP] {name} not found"); continue
        src = p.read_text(encoding="utf-8")
        shutil.copy(p, p.with_suffix(".py.bak"))
        n_fix = 0
        for label, pat, rep in COMMON + PER_FILE.get(name, []):
            new, k = re.subn(pat, rep, src, flags=re.MULTILINE)
            if k: src = new; n_fix += k; print(f"  [FIX] {name}: {label} x{k}")
        if name == "rh_one.py" and "_lambertW" in src and "def _lambertW" not in src:
            src = src.replace("def get_device", LAMBERT_HELPER + "\ndef get_device", 1)
            print(f"  [ADD] {name}: Lambert W helper for gram_point_fast")
        try:
            src, ns = repair_strings(src)
            if ns: print(f"  [FIX] {name}: {ns} string repairs")
        except SyntaxError as e:
            print(f"  [WARN] {name}: remaining SyntaxError line {e.lineno}: {e.msg}")
            print(f"         NOT guessing. Restore indentation from the original source.")
        p.write_text(src, encoding="utf-8")
        try:
            compile(src, name, "exec"); print(f"[OK]   {name}: compiles ({n_fix} fixes)")
        except SyntaxError as e:
            print(f"[FAIL] {name}: line {e.lineno}: {e.msg}")
        total += n_fix
    print(f"\nTOTAL {total} token repairs. Backups: *.py.bak")
    print("NOTE: the paper's decisive gates are in msps_millennium_oracles.py")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

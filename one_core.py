"""one_core.py — compatibility alias: the supplied core is one_core_v3.py (modules import it as `one_core`)."""
from one_core_v3 import *  # noqa
import one_core_v3 as _v3
for _n in dir(_v3):
    if not _n.startswith("__"): globals()[_n]=getattr(_v3,_n)

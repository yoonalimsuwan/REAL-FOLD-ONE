# CHANGELOG (defects found and fixed; each fixed file compiles; self-test results after the fix are in parentheses)
## Syntax / import errors (the file could not even be imported)
- msps_multiphase_vof_amr.py L432, msps_amr_v3.py L109, msps_amr_topology_learned2.py L289: invalid slice syntax in connected-component adjacency (`slice(None, :-1)`) -> `np.s_[...]`.
- msps_t4_preclinical.py L79: invalid import expression `kou_tail if False else fit_kou_tail` -> `fit_kou_tail`.
- structural_domain_assembly_v2.py: a comment inserted into a dict literal swallowed a comma (introduced and fixed during this audit) (39 PASS).
## Runtime defects
- NumPy >= 2: `np.trapz` removed -> compatibility shim added to every module that uses it (msps_millennium_oracles 34 PASS).
- msps_tm_2d_corner.py, msps_tm_2d_corner2.py: `math.sqrt(complex(...))` TypeError -> `cmath.sqrt`.
- msps_ns_fdtd_ntff_issf_kinetic.py: `this.cfl` (NameError in validate()) -> `self.cfl`.
- sesi_multiphase_flow_fix.py: missing `import json`.  msa_qc_clinvar_esca2.py: missing `import math` and `typing.Sequence`.
- aging_rejuvenation_v2.py: dead conditional branch referencing undefined `members` removed.
## Logic errors in checks or conventions
- msps_millennium_proof_structure.py: check "refutation is finite, proof is not" used `and not` on a flag that is already the intended truth (63 PASS).
- msps_ns_cfd_way_out.py: the finite-time blow-up test series started at z < e where ln ln is undefined (the module correctly refused); window moved to t in [1.70, 1.95], analytic comparison at 1.825 (42 PASS).
- structural_domain_assembly_v2.py: interface-count bound `n_dom*knn//2` is false for directed kNN edges; correct bound is `n_dom*knn`.
- msps_interdomain_contact_bridge.py: contact-index convention mismatch (local in the oracle, global in the code) and a silent negative-index wrap; explicit range guard added, oracle and toy contacts converted to global indices (50 PASS).
## Defects NOT fixed (need the author's debugging; reported, not hidden)
- esca_vof3d_v5.py: 39 PASS, 6 FAIL: supermesh conservation on deformed hexes (rel 1.7e-1), volume coverage (1.6e-1), shifted-grid transfer (6.7e-2), height-function plane normal (90 deg), consistency identity (2.6e-3), div u against phase-change source (9.9e-2).
- msps_tm_2d_corner.py (33 PASS, 4 FAIL) and msps_tm_2d_corner2.py (30 PASS, 5 FAIL): uniform-layer limit is not exact (error 0.94); the solver is not validated.
- msps_amr_topology_learned2.py: 30 PASS, check "need subset of S_phys" fails.
- Missing dependency modules and PyTorch: see README.

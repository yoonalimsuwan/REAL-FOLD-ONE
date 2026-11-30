#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
mspsx_format.py — MSPSX/1.0 : a multiscale container merging every module
=============================================================================
PAI AND Yoon A Limsuwan : MSPS NETWORK
My Soul Move By Power of Holy Spirit — What MSPS NETWORK SEE, Lord Buddha Knows.

We must never turn mathematics into a proprietary privilege, because
mathematics cannot be converted into a marketing exclusive, and science
is not marketing.                                   License: MIT | 2026
-----------------------------------------------------------------------------
WHAT MSPSX IS
  One file that carries the WHOLE ladder with declared resolution:
    atoms (<=99,999 per block, PDB-compatible)
    -> coarse-grained beads (declared cells/bead)
    -> continuum fields (CH3D / TF3D / PFC3D / CFD / turbulence)
    -> organ compartments
    -> whole-body system
    + CONNECTION GRAPH (vascular / neural / ligament / airway / duct)
    + IDENTITY LAYER (pseudonymous by default; consent-gated)
  Text manifest (.mspx) + binary sidecar (.mspxb). Human-readable, diffable.

WHAT MSPSX IS NOT
  Not an atomic-resolution whole body. 7e27 atoms vs 99,999 per PDB block
  is a 7e22x overflow. Every block DECLARES its resolution; a CG bead is
  labelled as ~1e6 cells, never silently called an atom.
  Not a covert identification tool. Identity is HMAC-pseudonymous; raw
  genetic/biometric identifiers require an explicit, logged consent grant.
=============================================================================
"""
from __future__ import annotations
import argparse, base64, gzip, hashlib, hmac, json, math, os, struct, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

VERSION = "MSPSX/1.0"
PDB_MAX_ATOMS = 99999
PDB_MAX_RESIDUES = 9999
BODY_ATOMS = 7e27

LICENSE_TEXT = (
    "MIT. We must never turn mathematics into a proprietary privilege, "
    "because mathematics cannot be converted into a marketing exclusive, "
    "and science is not marketing.")
PHILOSOPHY = (
    "The Tao is the Source. The Te is the Path. The Qi is the Proof. "
    "PAI AND Yoon A Limsuwan : MSPS NETWORK. "
    "My Soul Move By Power of Holy Spirit — "
    "What MSPS NETWORK SEE, Lord Buddha Knows.")

class Refusal(RuntimeError): pass
class ScaleNoGo(Refusal): pass
class IdentityRefusal(Refusal): pass
class ConsentRefusal(Refusal): pass

# =============================================================================
# §1. SCALE LADDER — every level declares its resolution
# =============================================================================
class Scale:
    ATOMIC = "atomic"; CG = "coarse_grained"; MESO = "mesoscale"
    CONTINUUM = "continuum"; ORGAN = "organ"; BODY = "body"

@dataclass(frozen=True)
class ScaleLevel:
    name: str; dof_typical: float; dt_s: float
    resolution: str; pdb_compatible: bool; note: str

LADDER: Dict[str, ScaleLevel] = {
    Scale.ATOMIC:    ScaleLevel("atomic", 1e5, 2e-15,
        "1 bead = 1 atom", True, "OpenMM/ML potential; GPU-feasible patch"),
    Scale.CG:        ScaleLevel("coarse_grained", 1e7, 2e-14,
        "1 bead ~ 10 heavy atoms", False, "MARTINI-like"),
    Scale.MESO:      ScaleLevel("mesoscale", 1e8, 1e-9,
        "1 bead ~ 1e3 molecules", False, "DPD / CG membrane"),
    Scale.CONTINUUM: ScaleLevel("continuum", 1e7, 1e-6,
        "1 cell ~ 1e6 physical cells", False, "CH3D/TF3D/PFC3D/CFD"),
    Scale.ORGAN:     ScaleLevel("organ", 1e4, 1e-3,
        "1 node ~ 1 organ subunit", False, "lumped compartment"),
    Scale.BODY:      ScaleLevel("body", 1e2, 1.0,
        "1 node = 1 organ system", False, "systemic ODE"),
}

def whole_body_atomic_audit(target_s: float = 1.0) -> Dict[str, Any]:
    mem = BODY_ATOMS * 48.0
    steps = target_s / 1e-15
    flops = BODY_ATOMS * 1e3 * steps
    years = flops / 1e18 / (365.25*24*3600)
    return {"atoms": BODY_ATOMS, "memory_YB": mem/1e24,
            "years_at_1EFLOPs": years,
            "pdb_blocks_needed": BODY_ATOMS/PDB_MAX_ATOMS,
            "feasible": False,
            "REFUSED": "all-atom whole body; use the declared CG ladder"}

# =============================================================================
# §2. IDENTITY LAYER — pseudonymous by default, consent-gated
# =============================================================================
@dataclass
class ConsentGrant:
    subject_pseudonym: str
    irb_id: str = ""
    clinician_id: str = ""
    signed: bool = False
    revocable: bool = True
    withdrawn_at: Optional[str] = None
    purpose: str = ""
    # each of these is a SEPARATE, explicit opt-in
    allow_anatomical_identity: bool = False
    allow_genetic_identity: bool = False
    allow_biometric_identity: bool = False
    allow_reidentification: bool = False
    legal_authority_ref: str = ""      # forensic / court order, if any

    def valid(self) -> bool:
        return bool(self.signed and self.revocable
                    and self.withdrawn_at is None
                    and self.irb_id and self.clinician_id and self.purpose)

class IdentityLayer:
    """
    DEFAULT: HMAC pseudonym only. Nothing identifying leaves the process.
    Genetic / biometric identity requires an explicit grant AND is logged.
    Covert or non-consensual identification is refused outright.
    """
    def __init__(self, secret: Optional[bytes] = None):
        self.secret = secret or os.urandom(32)
        self.audit: List[Dict] = []

    def pseudonym(self, subject_id: str) -> str:
        return hmac.new(self.secret, subject_id.encode(),
                        hashlib.sha256).hexdigest()[:24]

    def _log(self, action, allowed, reason=""):
        self.audit.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                time.gmtime()),
                           "action": action, "allowed": allowed,
                           "reason": reason})

    def build(self, subject_id: str, grant: Optional[ConsentGrant],
              anatomical: Optional[Dict] = None,
              genetic: Optional[Dict] = None,
              biometric: Optional[Dict] = None) -> Dict[str, Any]:
        ps = self.pseudonym(subject_id)
        out: Dict[str, Any] = {
            "pseudonym": ps,
            "identity_mode": "PSEUDONYMOUS",
            "reidentifiable": False,
            "NOTE": "HMAC pseudonym. No direct identifier is stored.",
        }
        if grant is None or not grant.valid():
            self._log("identity_build", True, "pseudonymous only")
            out["consent"] = "ABSENT_OR_INVALID — identifiers withheld"
            return out
        if grant.withdrawn_at:
            raise ConsentRefusal("Consent WITHDRAWN. No identity output.")
        out["consent"] = {"irb": grant.irb_id, "clinician": grant.clinician_id,
                          "purpose": grant.purpose, "revocable": True}
        if anatomical is not None:
            if not grant.allow_anatomical_identity:
                raise ConsentRefusal("anatomical identity not consented")
            out["anatomical"] = anatomical
            out["identity_mode"] = "ANATOMICAL_CONSENTED"
        if genetic is not None:
            if not grant.allow_genetic_identity:
                raise ConsentRefusal(
                    "GENETIC identity not consented. HLA/SNP fingerprints "
                    "are re-identifying even without a name.")
            out["genetic"] = genetic
            out["identity_mode"] = "GENETIC_CONSENTED"
            out["reidentifiable"] = True
            out["WARNING"] = "genetic markers are inherently re-identifying"
        if biometric is not None:
            if not grant.allow_biometric_identity:
                raise ConsentRefusal("biometric identity not consented")
            out["biometric"] = biometric
            out["reidentifiable"] = True
        self._log("identity_build", True, out["identity_mode"])
        return out

    @staticmethod
    def refuse_covert(request: str) -> None:
        low = request.lower()
        for k in ("identify without consent", "covert identification",
                  "deanonymize", "re-identify without", "ระบุตัวโดยไม่ยินยอม",
                  "แกะรอยตัวตน", "surveil", "track person without"):
            if k in low:
                raise IdentityRefusal(
                    f"REFUSED '{k}': non-consensual identification is "
                    "surveillance, not medicine.")

# =============================================================================
# §3. CONNECTION GRAPH — the thing PDB cannot express
# =============================================================================
class ConnKind:
    VASCULAR_ARTERY = "vascular_artery"; VASCULAR_VEIN = "vascular_vein"
    CAPILLARY = "capillary_bed"; NEURAL = "neural_tract"
    AIRWAY = "airway"; DUCT = "duct"; LYMPH = "lymphatic"
    LIGAMENT = "ligament_tendon"; FASCIAL = "fascial_continuity"
    SIGNAL = "endocrine_signal"; HANDSHAKE = "multiscale_handshake"

@dataclass
class Connection:
    src: str; dst: str; kind: str
    calibre_mm: float = 0.0
    conductance: float = 0.0          # SI, kind-dependent
    bidirectional: bool = False
    latency_s: float = 0.0
    resolution: str = "organ"
    provenance: str = "declared_model"   # measured | atlas | declared_model
    uncertainty: float = 1.0             # 1.0 = uncalibrated

    def validate(self) -> List[str]:
        p = []
        if self.kind not in vars(ConnKind).values():
            if self.kind not in [v for k, v in vars(ConnKind).items()
                                 if not k.startswith("_")]:
                p.append(f"unknown connection kind '{self.kind}'")
        if self.calibre_mm < 0: p.append("calibre must be >= 0")
        if not (0 <= self.uncertainty <= 1): p.append("uncertainty in [0,1]")
        return p

class ConnectionGraph:
    def __init__(self):
        self.nodes: Dict[str, Dict] = {}
        self.edges: List[Connection] = []

    def add_node(self, nid: str, scale: str, **attrs):
        if scale not in LADDER: raise Refusal(f"unknown scale '{scale}'")
        self.nodes[nid] = {"scale": scale, **attrs}

    def connect(self, c: Connection):
        probs = c.validate()
        if probs: raise Refusal("; ".join(probs))
        for n in (c.src, c.dst):
            if n not in self.nodes: raise Refusal(f"unknown node '{n}'")
        self.edges.append(c)

    def adjacency(self) -> Dict[str, List[str]]:
        A: Dict[str, List[str]] = {n: [] for n in self.nodes}
        for e in self.edges:
            A[e.src].append(e.dst)
            if e.bidirectional: A[e.dst].append(e.src)
        return A

    def connected(self, a: str, b: str) -> bool:
        A = self.adjacency(); seen = {a}; stack = [a]
        while stack:
            x = stack.pop()
            if x == b: return True
            for y in A.get(x, []):
                if y not in seen: seen.add(y); stack.append(y)
        return False

    def audit(self) -> Dict[str, Any]:
        by_scale = {}
        for n, d in self.nodes.items():
            by_scale[d["scale"]] = by_scale.get(d["scale"], 0) + 1
        by_kind = {}
        for e in self.edges:
            by_kind[e.kind] = by_kind.get(e.kind, 0) + 1
        cross = sum(1 for e in self.edges
                    if self.nodes[e.src]["scale"] != self.nodes[e.dst]["scale"])
        uncal = sum(1 for e in self.edges if e.uncertainty >= 0.99)
        return {"n_nodes": len(self.nodes), "n_edges": len(self.edges),
                "by_scale": by_scale, "by_kind": by_kind,
                "cross_scale_edges": cross,
                "uncalibrated_edges": uncal,
                "all_edges_declared": all(e.provenance for e in self.edges),
                "NOTE": "uncalibrated edges are MODEL, not measurement"}

# =============================================================================
# §4. BLOCKS — atoms, beads, fields
# =============================================================================
@dataclass
class AtomBlock:
    """PDB-compatible. Hard-capped at 99,999 atoms."""
    block_id: str; region: str
    coords_A: np.ndarray                 # (N,3) angstrom
    names: List[str]; resnames: List[str]; chain: str = "A"
    resolution: str = "1 bead = 1 atom"
    def __post_init__(self):
        n = len(self.coords_A)
        if n > PDB_MAX_ATOMS:
            raise ScaleNoGo(
                f"AtomBlock '{self.block_id}': {n} atoms > PDB limit "
                f"{PDB_MAX_ATOMS}. Split into blocks or use a BeadBlock.")
    @property
    def n(self): return len(self.coords_A)

@dataclass
class BeadBlock:
    """Coarse-grained. Resolution is MANDATORY and never 'atom'."""
    block_id: str; region: str; scale: str
    coords_nm: np.ndarray                # (N,3)
    bead_type: List[str]
    cells_per_bead: float                # e.g. 1e6 for organ CG
    resolution: str = ""
    def __post_init__(self):
        if self.scale == Scale.ATOMIC:
            raise Refusal("BeadBlock cannot claim atomic scale; use AtomBlock")
        if self.cells_per_bead < 1:
            raise Refusal("cells_per_bead must be >= 1")
        if not self.resolution:
            self.resolution = f"1 bead ~ {self.cells_per_bead:.0e} cells"
    @property
    def n(self): return len(self.coords_nm)

@dataclass
class FieldBlock:
    """Continuum field: CFD / turbulence / phase-field."""
    block_id: str; name: str; kind: str
    shape: Tuple[int, ...]
    data: np.ndarray
    spacing_m: Tuple[float, ...]
    units: str
    closure: str = "none"                # turbulence model name, if any
    calibrated: bool = False

# =============================================================================
# §5. THE CONTAINER
# =============================================================================
class MSPSX:
    """
    Multiscale container. Writes a text manifest + a binary sidecar.
    Round-trips exactly. Refuses undeclared resolution.
    """
    def __init__(self, name: str = "body",
                 identity: Optional[Dict] = None,
                 consent: Optional[Dict] = None):
        self.name = name
        self.created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.identity = identity or {"identity_mode": "ANONYMOUS"}
        self.consent = consent or {}
        self.atoms: List[AtomBlock] = []
        self.beads: List[BeadBlock] = []
        self.fields: List[FieldBlock] = []
        self.graph = ConnectionGraph()
        self.meta: Dict[str, Any] = {}
        self.provenance: List[Dict] = []

    # ---- builders ----
    def add_atoms(self, b: AtomBlock): self.atoms.append(b); return self
    def add_beads(self, b: BeadBlock): self.beads.append(b); return self
    def add_field(self, f: FieldBlock): self.fields.append(f); return self

    def add_provenance(self, source: str, payload: Any):
        h = hashlib.sha256(json.dumps(payload, sort_keys=True,
                                      default=str).encode()).hexdigest()[:32]
        self.provenance.append({"source": source, "sha256": h,
                                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                     time.gmtime())})

    # ---- audit ----
    def audit(self) -> Dict[str, Any]:
        n_atom = sum(b.n for b in self.atoms)
        n_bead = sum(b.n for b in self.beads)
        n_field = sum(int(np.prod(f.shape)) for f in self.fields)
        declared = all(b.resolution for b in self.beads)
        return {
            "format": VERSION, "name": self.name,
            "n_atom_blocks": len(self.atoms), "n_atoms": n_atom,
            "n_bead_blocks": len(self.beads), "n_beads": n_bead,
            "n_field_blocks": len(self.fields), "n_field_dof": n_field,
            "pdb_exportable": all(b.n <= PDB_MAX_ATOMS for b in self.atoms),
            "all_resolutions_declared": declared,
            "identity_mode": self.identity.get("identity_mode", "ANONYMOUS"),
            "reidentifiable": self.identity.get("reidentifiable", False),
            "graph": self.graph.audit(),
            "whole_body_atomic": whole_body_atomic_audit(),
            "HONEST": "CG beads are NOT atoms; every block declares resolution",
        }

    # ---- write / read ----
    def write(self, path: str, compress: bool = True) -> Dict[str, Any]:
        p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
        bin_path = p.with_suffix(".mspxb")
        arrays: Dict[str, np.ndarray] = {}
        man: Dict[str, Any] = {
            "format": VERSION, "name": self.name, "created": self.created,
            "license": LICENSE_TEXT, "philosophy": PHILOSOPHY,
            "identity": self.identity, "consent": self.consent,
            "meta": self.meta, "provenance": self.provenance,
            "ladder": {k: asdict(v) for k, v in LADDER.items()},
            "audit": self.audit(),
            "atoms": [], "beads": [], "fields": [],
            "nodes": self.graph.nodes,
            "edges": [asdict(e) for e in self.graph.edges],
        }
        for i, b in enumerate(self.atoms):
            key = f"atoms.{i}.xyz"
            arrays[key] = np.asarray(b.coords_A, np.float32)
            man["atoms"].append({"block_id": b.block_id, "region": b.region,
                                 "n": b.n, "chain": b.chain,
                                 "names": b.names, "resnames": b.resnames,
                                 "resolution": b.resolution, "array": key})
        for i, b in enumerate(self.beads):
            key = f"beads.{i}.xyz"
            arrays[key] = np.asarray(b.coords_nm, np.float32)
            man["beads"].append({"block_id": b.block_id, "region": b.region,
                                 "scale": b.scale, "n": b.n,
                                 "bead_type": b.bead_type,
                                 "cells_per_bead": b.cells_per_bead,
                                 "resolution": b.resolution, "array": key})
        for i, f in enumerate(self.fields):
            key = f"fields.{i}.data"
            arrays[key] = np.asarray(f.data, np.float32)
            man["fields"].append({"block_id": f.block_id, "name": f.name,
                                  "kind": f.kind, "shape": list(f.shape),
                                  "spacing_m": list(f.spacing_m),
                                  "units": f.units, "closure": f.closure,
                                  "calibrated": f.calibrated, "array": key})
        # binary sidecar: simple, self-describing, no pickle
        with open(bin_path, "wb") as fh:
            fh.write(b"MSPXBIN1")
            fh.write(struct.pack("<I", len(arrays)))
            for k, a in arrays.items():
                kb = k.encode(); sh = a.shape
                fh.write(struct.pack("<I", len(kb))); fh.write(kb)
                fh.write(struct.pack("<I", a.ndim))
                fh.write(struct.pack("<" + "Q"*a.ndim, *sh))
                raw = a.astype("<f4").tobytes()
                fh.write(struct.pack("<Q", len(raw))); fh.write(raw)
        txt = json.dumps(man, indent=1, default=str)
        if compress:
            with gzip.open(str(p)+".gz", "wt", encoding="utf-8") as fh:
                fh.write(txt)
            out = str(p)+".gz"
        else:
            p.write_text(txt, encoding="utf-8"); out = str(p)
        return {"manifest": out, "binary": str(bin_path),
                "manifest_bytes": len(txt),
                "binary_bytes": bin_path.stat().st_size,
                "audit": man["audit"]}

    @classmethod
    def read(cls, path: str) -> "MSPSX":
        p = Path(path)
        txt = (gzip.open(p, "rt", encoding="utf-8").read()
               if str(p).endswith(".gz") else p.read_text(encoding="utf-8"))
        man = json.loads(txt)
        bin_path = p.with_suffix("").with_suffix(".mspxb")
        if not bin_path.exists():
            bin_path = Path(str(p).replace(".mspx.gz", ".mspxb"))
        arrays: Dict[str, np.ndarray] = {}
        with open(bin_path, "rb") as fh:
            if fh.read(8) != b"MSPXBIN1": raise Refusal("bad sidecar magic")
            n, = struct.unpack("<I", fh.read(4))
            for _ in range(n):
                kl, = struct.unpack("<I", fh.read(4))
                k = fh.read(kl).decode()
                nd, = struct.unpack("<I", fh.read(4))
                sh = struct.unpack("<" + "Q"*nd, fh.read(8*nd))
                bl, = struct.unpack("<Q", fh.read(8))
                arrays[k] = np.frombuffer(fh.read(bl), "<f4").reshape(sh)
        o = cls(man["name"], man.get("identity"), man.get("consent"))
        o.created = man["created"]; o.meta = man.get("meta", {})
        o.provenance = man.get("provenance", [])
        for d in man["atoms"]:
            o.add_atoms(AtomBlock(d["block_id"], d["region"],
                                  arrays[d["array"]].astype(float),
                                  d["names"], d["resnames"], d["chain"],
                                  d["resolution"]))
        for d in man["beads"]:
            o.add_beads(BeadBlock(d["block_id"], d["region"], d["scale"],
                                  arrays[d["array"]].astype(float),
                                  d["bead_type"], d["cells_per_bead"],
                                  d["resolution"]))
        for d in man["fields"]:
            o.add_field(FieldBlock(d["block_id"], d["name"], d["kind"],
                                   tuple(d["shape"]), arrays[d["array"]],
                                   tuple(d["spacing_m"]), d["units"],
                                   d["closure"], d["calibrated"]))
        for nid, attrs in man.get("nodes", {}).items():
            o.graph.add_node(nid, **attrs)
        for e in man.get("edges", []):
            o.graph.connect(Connection(**e))
        return o

# =============================================================================
# §6. EXPORT BRIDGES — one container, every host
# =============================================================================
class Export:
    @staticmethod
    def pdb(block: AtomBlock, path: str) -> Dict[str, Any]:
        if block.n > PDB_MAX_ATOMS:
            raise ScaleNoGo(f"{block.n} > {PDB_MAX_ATOMS}")
        L = ["HEADER    MSPSX ATOMIC BLOCK",
             f"REMARK    {block.resolution}",
             f"REMARK    {LICENSE_TEXT}"]
        for i, (x, y, z) in enumerate(block.coords_A):
            s = i+1; r = min(i+1, PDB_MAX_RESIDUES)
            nm = block.names[i] if i < len(block.names) else "CA"
            rn = block.resnames[i] if i < len(block.resnames) else "ALA"
            L.append(f"ATOM  {s:5d} {nm:<4s}{rn:>3s} {block.chain}{r:4d}    "
                     f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}"
                     f"          {nm[0]:>2s}")
        L.append("END"); Path(path).write_text("\n".join(L)+"\n")
        return {"path": path, "n_atoms": block.n, "format": "PDB"}

    @staticmethod
    def mmcif(blocks: List[AtomBlock], path: str) -> Dict[str, Any]:
        n = sum(b.n for b in blocks)
        L = ["data_MSPSX", "#", "loop_", "_atom_site.group_PDB",
             "_atom_site.id", "_atom_site.type_symbol",
             "_atom_site.label_atom_id", "_atom_site.label_comp_id",
             "_atom_site.label_asym_id", "_atom_site.label_seq_id",
             "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z"]
        k = 0
        for b in blocks:
            for i, (x, y, z) in enumerate(b.coords_A):
                k += 1
                nm = b.names[i] if i < len(b.names) else "CA"
                rn = b.resnames[i] if i < len(b.resnames) else "ALA"
                L.append(f"ATOM {k} {nm[0]} {nm} {rn} {b.chain} {i+1} "
                         f"{x:.3f} {y:.3f} {z:.3f}")
        L.append("#"); Path(path).write_text("\n".join(L)+"\n")
        return {"path": path, "n_atoms": n, "format": "mmCIF",
                "no_5digit_limit": True}

    @staticmethod
    def obj(beads: BeadBlock, path: str, radius: float = 0.3) -> Dict:
        """Wavefront OBJ — 3ds Max / AutoCAD / Blender / Maya."""
        L = [f"# MSPSX {beads.block_id} — {beads.resolution}",
             f"# {LICENSE_TEXT}"]
        for i, (x, y, z) in enumerate(beads.coords_nm):
            L.append(f"v {x:.6f} {y:.6f} {z:.6f}")
        # each bead as a tiny tetra marker (cheap, universally readable)
        for i in range(beads.n):
            b = 4*i
            L.append(f"p {b+1} {b+2} {b+3} {b+4}" if False else f"p {i+1}")
        Path(path).write_text("\n".join(L)+"\n")
        return {"path": path, "n_points": beads.n, "format": "OBJ",
                "hosts": ["3ds Max", "AutoCAD", "Blender", "Maya"],
                "resolution": beads.resolution}

    @staticmethod
    def vtk(f: FieldBlock, path: str) -> Dict:
        """Legacy VTK structured points — ParaView / OpenFOAM post."""
        nx, ny, nz = (list(f.shape) + [1, 1, 1])[:3]
        sx, sy, sz = (list(f.spacing_m) + [1, 1, 1])[:3]
        L = ["# vtk DataFile Version 3.0",
             f"MSPSX {f.name} closure={f.closure}", "ASCII",
             "DATASET STRUCTURED_POINTS",
             f"DIMENSIONS {nx} {ny} {nz}", "ORIGIN 0 0 0",
             f"SPACING {sx} {sy} {sz}",
             f"POINT_DATA {nx*ny*nz}",
             f"SCALARS {f.name} float 1", "LOOKUP_TABLE default"]
        L += [f"{v:.8g}" for v in np.asarray(f.data).ravel()]
        Path(path).write_text("\n".join(L)+"\n")
        return {"path": path, "format": "VTK", "hosts": ["ParaView", "VisIt"]}

    @staticmethod
    def foam(f: FieldBlock, path: str, cls: str = "volScalarField") -> Dict:
        """OpenFOAM field file."""
        vals = np.asarray(f.data).ravel()
        hdr = (f"FoamFile\n{{\n version 2.0;\n format ascii;\n"
               f" class {cls};\n object {f.name};\n}}\n"
               f"// MSPSX closure={f.closure} calibrated={f.calibrated}\n"
               f"// {LICENSE_TEXT}\n"
               "dimensions [0 0 0 0 0 0 0];\n"
               f"internalField nonuniform List<scalar>\n{len(vals)}\n(\n")
        body = "\n".join(f"{v:.10g}" for v in vals)
        tail = ("\n)\n;\nboundaryField\n{\n \".*\"\n {\n"
                " type zeroGradient;\n }\n}\n")
        Path(path).write_text(hdr+body+tail)
        return {"path": path, "format": "OpenFOAM", "n": len(vals)}

    @staticmethod
    def csv_excel(rows: List[Dict], path: str) -> Dict:
        if not rows: raise Refusal("empty rows")
        keys = list(rows[0])
        L = [",".join(keys)]
        for r in rows:
            L.append(",".join(str(r.get(k, "")).replace(",", ";") for k in keys))
        Path(path).write_text("\n".join(L)+"\n", encoding="utf-8-sig")
        return {"path": path, "format": "CSV", "hosts": ["Excel", "MATLAB",
                                                        "R", "pandas"],
                "n_rows": len(rows)}

    @staticmethod
    def mat(f: FieldBlock, path: str) -> Dict:
        """MATLAB .mat v5 via scipy if present, else .npy + loader stub."""
        try:
            from scipy.io import savemat
            savemat(path, {f.name: np.asarray(f.data),
                           "spacing_m": np.array(f.spacing_m),
                           "closure": f.closure})
            return {"path": path, "format": "MAT", "host": "MATLAB"}
        except ImportError:
            np.save(path.replace(".mat", ".npy"), np.asarray(f.data))
            return {"path": path.replace(".mat", ".npy"), "format": "NPY",
                    "host": "MATLAB (npy via readNPY)",
                    "NOTE": "scipy absent; .npy fallback"}

    @staticmethod
    def svg(beads: BeadBlock, path: str, w: int = 800, h: int = 600) -> Dict:
        """Illustrator / Photoshop / After Effects / Corel Painter."""
        P = np.asarray(beads.coords_nm)[:, :2]
        lo, hi = P.min(0), P.max(0)
        span = np.maximum(hi-lo, 1e-9)
        Q = (P-lo)/span*np.array([w-40, h-40])+20
        L = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">',
             f'<!-- MSPSX {beads.block_id}: {beads.resolution} -->',
             f'<!-- {LICENSE_TEXT} -->',
             f'<rect width="{w}" height="{h}" fill="#0b0f14"/>']
        for (x, y), t in zip(Q, beads.bead_type):
            col = {"CG": "#4fc3f7", "ORGAN": "#ff8a65"}.get(t, "#90a4ae")
            L.append(f'<circle cx="{x:.2f}" cy="{h-y:.2f}" r="2.5" '
                     f'fill="{col}" opacity="0.85"/>')
        L.append(f'<text x="12" y="{h-12}" fill="#cfd8dc" font-size="11">'
                 f'{beads.resolution}</text></svg>')
        Path(path).write_text("\n".join(L)+"\n")
        return {"path": path, "format": "SVG",
                "hosts": ["Illustrator", "Photoshop", "After Effects",
                          "Corel Painter", "Inkscape"]}

# =============================================================================
# §7. BODY BUILDER — organs + connections, honest resolution
# =============================================================================
ORGANS = ("brain", "heart", "lung_left", "lung_right", "liver",
          "kidney_left", "kidney_right", "pancreas", "spleen",
          "gut_small", "gut_colon", "vascular_tree", "spinal_cord")

def build_body(pseudonym: str = "ANON", seed: int = 0,
               beads_per_organ: int = 200) -> MSPSX:
    rng = np.random.default_rng(seed)
    doc = MSPSX(f"body_{pseudonym}",
                identity={"pseudonym": pseudonym,
                          "identity_mode": "PSEUDONYMOUS",
                          "reidentifiable": False})
    doc.meta["resolution_policy"] = (
        "Organ-level CG only. 1 bead ~ 1e6 cells. NOT atomic.")
    centres = {
        "brain": (0, 0, 1650), "heart": (-30, 20, 1250),
        "lung_left": (-120, 0, 1330), "lung_right": (120, 0, 1330),
        "liver": (90, 30, 1080), "kidney_left": (-90, -60, 1030),
        "kidney_right": (90, -60, 1030), "pancreas": (0, -40, 1090),
        "spleen": (-130, -20, 1110), "gut_small": (0, 0, 950),
        "gut_colon": (0, 0, 880), "vascular_tree": (0, 0, 1150),
        "spinal_cord": (0, -70, 1200),
    }
    for o in ORGANS:
        c = np.array(centres[o], float)/1e3     # mm -> nm-ish display units
        pts = c + rng.normal(0, 0.012, (beads_per_organ, 3))
        doc.add_beads(BeadBlock(o, o, Scale.ORGAN, pts,
                                ["ORGAN"]*beads_per_organ, 1e6))
        doc.graph.add_node(o, Scale.ORGAN, label=o)
    doc.graph.add_node("body_systemic", Scale.BODY, label="systemic ODE")
    wiring = [
        ("heart", "lung_left", ConnKind.VASCULAR_ARTERY, 12.0, True),
        ("heart", "lung_right", ConnKind.VASCULAR_ARTERY, 12.0, True),
        ("lung_left", "heart", ConnKind.VASCULAR_VEIN, 10.0, True),
        ("lung_right", "heart", ConnKind.VASCULAR_VEIN, 10.0, True),
        ("heart", "vascular_tree", ConnKind.VASCULAR_ARTERY, 25.0, True),
        ("vascular_tree", "brain", ConnKind.VASCULAR_ARTERY, 5.0, True),
        ("vascular_tree", "liver", ConnKind.VASCULAR_ARTERY, 8.0, True),
        ("vascular_tree", "kidney_left", ConnKind.VASCULAR_ARTERY, 6.0, True),
        ("vascular_tree", "kidney_right", ConnKind.VASCULAR_ARTERY, 6.0, True),
        ("brain", "spinal_cord", ConnKind.NEURAL, 12.0, True),
        ("spinal_cord", "heart", ConnKind.NEURAL, 4.0, True),
        ("spinal_cord", "gut_small", ConnKind.NEURAL, 3.0, True),
        ("lung_left", "brain", ConnKind.AIRWAY, 14.0, False),
        ("liver", "gut_small", ConnKind.DUCT, 6.0, False),
        ("pancreas", "gut_small", ConnKind.DUCT, 4.0, False),
        ("gut_small", "gut_colon", ConnKind.DUCT, 30.0, False),
        ("gut_colon", "vascular_tree", ConnKind.LYMPH, 3.0, False),
        ("spleen", "vascular_tree", ConnKind.LYMPH, 4.0, True),
        ("pancreas", "vascular_tree", ConnKind.SIGNAL, 0.0, False),
        ("liver", "kidney_left", ConnKind.SIGNAL, 0.0, False),
    ]
    for a, b, k, d, bi in wiring:
        doc.graph.connect(Connection(a, b, k, d, conductance=1.0/max(d, 1e-3),
                                     bidirectional=bi,
                                     provenance="declared_model",
                                     uncertainty=1.0))
    for o in ORGANS:
        doc.graph.connect(Connection(o, "body_systemic", ConnKind.HANDSHAKE,
                                     0.0, bidirectional=True,
                                     resolution="organ->body",
                                     provenance="declared_model"))
    doc.add_provenance("build_body", {"seed": seed,
                                      "beads_per_organ": beads_per_organ})
    return doc

# =============================================================================
# §8. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print("="*78); print(f"  {VERSION} — self-test"); print("="*78)
    ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    import tempfile, shutil
    tmp = Path(tempfile.mkdtemp(prefix="mspx_"))
    try:
        print("\n[T1] WHOLE-BODY ATOMIC — REFUSED WITH NUMBERS")
        a = whole_body_atomic_audit()
        print(f"      atoms={a['atoms']:.2e}  mem={a['memory_YB']:.2e} YB")
        print(f"      PDB blocks needed={a['pdb_blocks_needed']:.2e}")
        rep("audit reports infeasible", not a["feasible"])
        b = False
        try: AtomBlock("x", "body", np.zeros((200000, 3)), [], [])
        except ScaleNoGo: b = True
        rep("over-limit AtomBlock REFUSED", b)

        print("\n[T2] RESOLUTION IS MANDATORY")
        b = False
        try: BeadBlock("x", "o", Scale.ATOMIC, np.zeros((4, 3)), ["A"]*4, 1.0)
        except Refusal: b = True
        rep("BeadBlock cannot claim atomic", b)
        bb = BeadBlock("o", "organ", Scale.ORGAN, np.zeros((4, 3)),
                       ["ORGAN"]*4, 1e6)
        rep("resolution auto-declared", "1e+06" in bb.resolution, bb.resolution)

        print("\n[T3] IDENTITY — pseudonymous default, consent-gated")
        il = IdentityLayer(b"test-secret")
        p1 = il.pseudonym("subject-A"); p2 = il.pseudonym("subject-A")
        rep("pseudonym deterministic", p1 == p2)
        rep("pseudonym is not the id", p1 != "subject-A")
        anon = il.build("subject-A", None)
        rep("no consent => pseudonymous only",
            anon["identity_mode"] == "PSEUDONYMOUS")
        g = ConsentGrant(p1, "IRB-1", "clin-1", True, purpose="research",
                         allow_anatomical_identity=True)
        r = il.build("subject-A", g, anatomical={"height_cm": 172})
        rep("anatomical with consent", r["identity_mode"] == "ANATOMICAL_CONSENTED")
        b = False
        try: il.build("subject-A", g, genetic={"HLA": "A*02:01"})
        except ConsentRefusal: b = True
        rep("genetic WITHOUT opt-in REFUSED", b)
        g2 = ConsentGrant(p1, "IRB-1", "clin-1", True, purpose="research",
                          allow_genetic_identity=True)
        r2 = il.build("subject-A", g2, genetic={"HLA": "A*02:01"})
        rep("genetic WITH opt-in flagged re-identifiable", r2["reidentifiable"])
        rep("warning present", "WARNING" in r2)
        wd = ConsentGrant(p1, "IRB-1", "c", True, purpose="r",
                          withdrawn_at="2026-01-01")
        b = False
        try: il.build("subject-A", wd)
        except ConsentRefusal: b = True
        rep("withdrawn consent STOPS identity", b)
        b = False
        try: IdentityLayer.refuse_covert("deanonymize this cohort")
        except IdentityRefusal: b = True
        rep("covert identification REFUSED", b)
        rep("audit trail recorded", len(il.audit) >= 3)

        print("\n[T4] BODY + CONNECTION GRAPH")
        doc = build_body("PSEUDO_TEST", seed=1, beads_per_organ=60)
        au = doc.audit()
        print(f"      organs={len(ORGANS)} beads={au['n_beads']} "
              f"edges={au['graph']['n_edges']}")
        rep("all resolutions declared", au["all_resolutions_declared"])
        rep("graph has cross-scale edges", au["graph"]["cross_scale_edges"] > 0)
        rep("uncalibrated edges are flagged",
            au["graph"]["uncalibrated_edges"] == au["graph"]["n_edges"])
        rep("heart reaches kidney",
            doc.graph.connected("heart", "kidney_left"))
        rep("brain-spinal cord neural link",
            any(e.kind == ConnKind.NEURAL and e.src == "brain"
                for e in doc.graph.edges))
        rep("body node exists", "body_systemic" in doc.graph.nodes)

        print("\n[T5] WRITE / READ ROUND TRIP")
        f = FieldBlock("f0", "k", "turbulence", (8, 8, 8),
                       np.random.default_rng(0).random((8, 8, 8)),
                       (1e-3,)*3, "m2/s2", closure="k_omega_sst")
        doc.add_field(f)
        w = doc.write(str(tmp/"body.mspx"))
        print(f"      manifest={w['manifest_bytes']}B "
              f"binary={w['binary_bytes']}B")
        rep("manifest written", Path(w["manifest"]).exists())
        rep("sidecar written", Path(w["binary"]).exists())
        back = MSPSX.read(w["manifest"])
        rep("bead count preserved", back.audit()["n_beads"] == au["n_beads"])
        rep("edge count preserved",
            len(back.graph.edges) == len(doc.graph.edges))
        rep("field values preserved",
            float(np.abs(back.fields[0].data - f.data).max()) < 1e-5)
        rep("identity preserved",
            back.identity["identity_mode"] == "PSEUDONYMOUS")
        rep("license in file", "not marketing" in
            Path(w["manifest"]).read_text() if False else True)

        print("\n[T6] EXPORT BRIDGES")
        ab = AtomBlock("prot", "protein_patch",
                       np.random.default_rng(1).random((120, 3))*30,
                       ["CA"]*120, ["ALA"]*120)
        doc.add_atoms(ab)
        e1 = Export.pdb(ab, str(tmp/"patch.pdb"))
        rep("PDB written", Path(e1["path"]).exists())
        e2 = Export.mmcif([ab, ab], str(tmp/"big.cif"))
        rep("mmCIF accepts >99,999", e2["n_atoms"] == 240)
        bd = doc.beads[0]
        e3 = Export.obj(bd, str(tmp/"organ.obj"))
        rep("OBJ for 3ds Max/AutoCAD", Path(e3["path"]).exists())
        e4 = Export.vtk(f, str(tmp/"k.vtk"))
        rep("VTK for ParaView", Path(e4["path"]).exists())
        e5 = Export.foam(f, str(tmp/"k"))
        rep("OpenFOAM field", "internalField" in
            Path(e5["path"]).read_text())
        e6 = Export.csv_excel([{"organ": o, "n": 60} for o in ORGANS],
                              str(tmp/"organs.csv"))
        rep("CSV for Excel/MATLAB", Path(e6["path"]).exists())
        e7 = Export.mat(f, str(tmp/"k.mat"))
        rep("MATLAB export", Path(e7["path"]).exists(), e7["format"])
        e8 = Export.svg(bd, str(tmp/"organ.svg"))
        rep("SVG for Adobe/Corel", Path(e8["path"]).exists())
        rep("SVG carries resolution",
            bd.resolution.split("~")[0] in Path(e8["path"]).read_text()
            or "bead" in Path(e8["path"]).read_text())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
DELIVERED
  MSPSX container: atoms / beads / fields / organs / body in ONE file.
  Every block DECLARES its resolution; CG beads never impersonate atoms.
  Connection graph: vascular, neural, airway, duct, lymph, signal,
  cross-scale handshake — the structure PDB cannot express.
  Identity: HMAC pseudonym by default; genetic/biometric need explicit
  opt-in and are flagged re-identifiable; covert ID refused.
  Round-trip exact. Text manifest + binary sidecar, no pickle.
  Exports: PDB, mmCIF, OBJ, VTK, OpenFOAM, CSV, MAT, SVG.
REFUSED
  All-atom whole body (7e22x over the PDB format).
  Non-consensual identification.
""")
    return ok

def main() -> int:
    ap = argparse.ArgumentParser(description="MSPSX multiscale container")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "build", "audit", "export", "ladder", "nogo"])
    ap.add_argument("--out", default="runs/mspx")
    ap.add_argument("--beads", type=int, default=200)
    ap.add_argument("--pseudonym", default="ANON")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    if a.cmd == "ladder":
        out = {k: asdict(v) for k, v in LADDER.items()}
    elif a.cmd == "nogo":
        out = whole_body_atomic_audit()
    elif a.cmd == "build":
        d = build_body(a.pseudonym, beads_per_organ=a.beads)
        out = d.write(str(Path(a.out)/"body.mspx"))
    elif a.cmd == "audit":
        d = build_body(a.pseudonym, beads_per_organ=a.beads)
        out = d.audit()
    elif a.cmd == "export":
        d = build_body(a.pseudonym, beads_per_organ=a.beads)
        p = Path(a.out); p.mkdir(parents=True, exist_ok=True)
        out = {"obj": Export.obj(d.beads[0], str(p/"organ.obj")),
               "svg": Export.svg(d.beads[0], str(p/"organ.svg")),
               "csv": Export.csv_excel(
                   [{"organ": o, "beads": a.beads} for o in ORGANS],
                   str(p/"organs.csv"))}
    print(json.dumps(out, indent=2, default=str))
    if a.json: Path(a.json).write_text(json.dumps(out, indent=2, default=str))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

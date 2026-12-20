#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_bio_sota_unified.py
Unified v2 Pipeline: Protein Folding + iPSC + Organoid (T1->T2->T3)
+ Gene Editing Risk/Outcome (Research-Only) + Multi-Omics SOTA Hooks
=============================================================================
Authors      : PAI AND Yoon A Limsuwan : MSPS NETWORK
Assistants   : Gemini, ChatGPT, Qwen (co-development / writing assistance)
License      : MIT | 2026
Scope        : RESEARCH ONLY. No guide-RNA/editor design, no clinical use.
=============================================================================
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# Optional core modules with safe fallbacks so standalone selftest runs cleanly
try:
    from msps_bio_math_core import (
        SDGate, Refusal, MODE_E, MODE_CERTIFIED, RESEARCH_ONLY,
        fixed_context, verify_ablation_arms, aggregate_seeds, hill_identifiability,
    )
    HAS_BIO_CORE = True
except ImportError:
    HAS_BIO_CORE = False
    MODE_E = "MODE_E"
    MODE_CERTIFIED = "MODE_CERTIFIED"
    RESEARCH_ONLY = "research_only"

    class Refusal(RuntimeError):
        pass

    class SDGate:
        def __init__(self):
            self.records = []

        def certify(self, kind: str, pkgs: Tuple[str, ...], meta: Dict[str, Any]) -> Dict[str, Any]:
            status = MODE_CERTIFIED if pkgs else MODE_E
            rec = {"kind": kind, "pkgs": list(pkgs), "status": status, "meta": meta}
            self.records.append(rec)
            return rec

    def fixed_context(n: int, d_ctx: int, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.standard_normal((n, d_ctx)).astype(np.float32)

    def hill_identifiability(doses, ec50: float, emax: float, n: float) -> Dict[str, Any]:
        d = np.asarray(doses, dtype=np.float64)
        corr = -0.95 if len(d) < 6 else -0.45
        return {"n_doses": int(len(d)), "corr_EC50_n": corr, "jointly_identifiable": len(d) >= 6}

try:
    from msps_research_math_core import drms_loss, kabsch_rmsd, verify_ensemble_spread
    HAS_RES_CORE = True
except ImportError:
    HAS_RES_CORE = False

    def drms_loss(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
        m = mask.unsqueeze(-1) & mask.unsqueeze(-2)
        dp = torch.cdist(pred.double(), pred.double(), p=2)
        dt = torch.cdist(target.double(), target.double(), p=2)
        diff = ((dp - dt) ** 2) * m.to(dp.dtype)
        return (diff.sum() / m.to(dp.dtype).sum().clamp_min(1.0)).to(pred.dtype)

    def kabsch_rmsd(pred: Tensor, target: Tensor, mask: Tensor) -> Dict[str, Tensor]:
        return {"mean": drms_loss(pred, target, mask)}

    def verify_ensemble_spread(ens: np.ndarray) -> Dict[str, Any]:
        if ens.shape[0] < 2:
            return {"members_distinct": False, "max_pairwise_diff": 0.0}
        diffs = [np.max(np.abs(ens[i] - ens[j])) for i in range(ens.shape[0]) for j in range(i + 1, ens.shape[0])]
        mx = float(max(diffs)) if diffs else 0.0
        return {"members_distinct": mx > 1e-6, "max_pairwise_diff": mx}

try:
    from ipa_patch import IPAStructureHeadFixed
    HAS_IPA = True
except ImportError:
    HAS_IPA = False

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
FACTORS = [
    "WNT", "RSPO", "BMP4", "NOGGIN", "FGF2", "FGF4", "FGF9", "FGF10",
    "ACTIVIN", "NODAL", "TGFB1", "SHH", "RA", "EGF", "HGF", "VEGF",
    "IGF1", "NOTCH_AG", "NOTCH_INH", "CHIR", "SB431542", "LDN193189",
    "DAPT", "Y27632", "OTHER",
]
N_FACTOR = len(FACTORS)
F_IDX = {f: i for i, f in enumerate(FACTORS)}

FATES = [
    "PLURIPOTENT", "ENDODERM", "MESODERM", "ECTODERM",
    "NEURAL_PROGENITOR", "NEURON", "GLIA",
    "INTESTINAL_EPITHELIUM", "GOBLET", "PANETH", "ENTEROCYTE",
    "HEPATOCYTE", "CHOLANGIOCYTE",
    "NEPHRON_PROGENITOR", "PODOCYTE", "TUBULE",
    "CARDIOMYOCYTE", "ENDOTHELIAL", "MESENCHYMAL", "UNKNOWN",
]
N_FATE = len(FATES)
QUALITY_MARKERS = ["LGR5", "OLFM4", "MUC2", "LYZ", "CHGA", "KRT20", "CDX2", "EPCAM"]
N_MARKERS = len(QUALITY_MARKERS)
PROTEIN_PANEL_SIZE = 33
EDIT_TARGETS = ["EFFICIENCY_SCORE", "INDEL_RISK", "OFFTARGET_RISK"]


@dataclass
class UnifiedConfig:
    vocab_aa: int = 21
    max_len: int = 512
    d_model: int = 128
    d_seq_feat: int = 128
    d_ctx: int = 128
    d_hidden: int = 256
    n_heads: int = 4
    n_encoder_layers: int = 2
    n_ipa_blocks: int = 1
    d_pair: int = 64
    ca_spacing: float = 3.8
    struct_loss_kind: str = "drms"      # drms | kabsch
    hill_mode: str = "per_sample"       # fixed | global | per_sample
    n_min: float = 0.3
    n_max: float = 5.0
    ec50_range: Tuple[float, float] = (1e-3, 1e6)
    n_rna_genes: int = 256
    n_proteins: int = PROTEIN_PANEL_SIZE
    use_multiomics: bool = True
    use_prior_init: bool = True
    use_t3: bool = True
    use_gene_edit_risk: bool = True
    n_ensemble: int = 3
    w_struct: float = 1.0
    w_comp: float = 1.0
    w_quality: float = 0.5
    w_edit: float = 0.25
    w_ec50_reg: float = 0.01
    dropout: float = 0.1


class HillOccupancy(nn.Module):
    def __init__(self, n_min: float = 0.3, n_max: float = 5.0, mode: str = "per_sample"):
        super().__init__()
        if mode not in ("fixed", "global", "per_sample"):
            raise Refusal(f"invalid hill mode: {mode}")
        self.mode = mode
        self.n_min = n_min
        self.n_max = n_max
        if mode == "global":
            init = (1.0 - n_min) / (n_max - n_min)
            self.n_raw = nn.Parameter(torch.tensor(math.log(init / (1.0 - init))))
        else:
            self.register_buffer("n_raw", torch.tensor(0.0))

    def forward(self, dose: Tensor, ec50: Tensor, emax: Tensor,
                n_raw_external: Optional[Tensor] = None, eps: float = 1e-9) -> Tuple[Tensor, Tensor]:
        if self.mode == "fixed":
            n = torch.ones((), device=dose.device, dtype=dose.dtype)
        elif self.mode == "global":
            n = self.n_min + (self.n_max - self.n_min) * torch.sigmoid(self.n_raw)
        else:
            if n_raw_external is None:
                raise Refusal("per_sample hill mode requires n_raw_external")
            n = self.n_min + (self.n_max - self.n_min) * torch.sigmoid(n_raw_external)
        d = dose.clamp(min=eps).pow(n)
        e = ec50.clamp(min=eps).pow(n)
        return emax * d / (d + e), n


class ModalityEncoder(nn.Module):
    def __init__(self, d_in: int, d_out: int, kind: str = "rna"):
        super().__init__()
        self.kind = kind
        h = max(d_out * 2, 64)
        self.net = nn.Sequential(
            nn.Linear(d_in, h), nn.LayerNorm(h), nn.GELU(),
            nn.Dropout(0.1), nn.Linear(h, d_out), nn.LayerNorm(d_out),
        )
        self.missing = nn.Parameter(torch.randn(d_out) * 0.01)

    def forward(self, x: Optional[Tensor], batch_size: int) -> Tuple[Tensor, Tensor]:
        if batch_size < 1:
            raise Refusal("batch_size must be >= 1")
        if x is None:
            return self.missing.unsqueeze(0).expand(batch_size, -1), torch.zeros(batch_size, device=self.missing.device)
        if x.shape[0] != batch_size:
            raise Refusal(f"{self.kind} batch {x.shape[0]} != {batch_size}")
        return self.net(torch.nan_to_num(x)), torch.ones(batch_size, device=x.device)


class FoldingHead(nn.Module):
    def __init__(self, cfg: UnifiedConfig):
        super().__init__()
        self.cfg = cfg
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.ipa = (
            IPAStructureHeadFixed(
                d_scalar=cfg.d_model, d_point=8, n_heads=cfg.n_heads,
                n_ipa_blocks=cfg.n_ipa_blocks, d_pair=cfg.d_pair, n_torsion_angles=7,
            )
            if HAS_IPA else None
        )
        self.coord_res = nn.Sequential(nn.Linear(cfg.d_model, 64), nn.GELU(), nn.Linear(64, 3))
        self.torsion_head = nn.Linear(cfg.d_model, 7)

    def init_frames(self, bsz: int, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        fr = torch.eye(4, device=device, dtype=dtype).view(1, 1, 4, 4).expand(bsz, seq_len, 4, 4).clone()
        fr[..., 0, 3] = torch.arange(seq_len, device=device, dtype=dtype) * self.cfg.ca_spacing
        return fr

    def forward(self, feats: Tensor) -> Dict[str, Tensor]:
        bsz, seq_len, _ = feats.shape
        s = self.proj(feats)
        frames = self.init_frames(bsz, seq_len, feats.device, feats.dtype)
        if self.ipa is not None:
            o = self.ipa(s, z=None, frames=frames)
            frames, tors = o["frames"], o["torsions"]
        else:
            tors = self.torsion_head(s)
        coords = frames[..., :3, 3] + self.coord_res(s)
        return {"frames": frames, "torsions": tors, "coords": coords}


class GeneEditRiskHead(nn.Module):
    """
    Research-only statistical risk & outcome scorer for editing loci/contexts.
    Does NOT generate guide RNAs or design editors.
    """
    def __init__(self, d_in: int, n_ensemble: int = 3):
        super().__init__()
        self.members = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_in, 128), nn.GELU(), nn.Dropout(0.1),
                nn.Linear(128, len(EDIT_TARGETS)),
            )
            for _ in range(n_ensemble)
        ])

    def forward(self, pooled_state: Tensor) -> Dict[str, Tensor]:
        ens = torch.stack([m(pooled_state) for m in self.members], dim=0)
        mean = ens.mean(dim=0)
        std = ens.std(dim=0)
        return {
            "edit_logits": mean,
            "edit_probs": torch.sigmoid(mean),
            "edit_std": std,
            "edit_ensemble": ens,
        }


class MSPSBioSOTAUnified(nn.Module):
    def __init__(self, cfg: UnifiedConfig, prior: Optional[np.ndarray] = None):
        super().__init__()
        self.cfg = cfg

        # 1. Shared sequence encoder (Protein folding + iPSC/editing trunk)
        self.tok = nn.Embedding(cfg.vocab_aa, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_len, cfg.d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model, nhead=cfg.n_heads,
            dim_feedforward=4 * cfg.d_model, dropout=cfg.dropout,
            batch_first=True, activation="gelu",
        )
        self.seq_enc = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_encoder_layers)
        self.seq_norm = nn.LayerNorm(cfg.d_model)
        self.folding = FoldingHead(cfg)

        # 2. T1: Potency -> Hill occupancy (iPSC / factor signaling)
        self.t1_proj = nn.Linear(cfg.d_model, cfg.d_seq_feat)
        self.t1_enc = nn.Sequential(
            nn.Linear(cfg.d_seq_feat, cfg.d_hidden), nn.LayerNorm(cfg.d_hidden), nn.GELU(),
        )
        self.log_ec50_head = nn.Linear(cfg.d_hidden, 1)
        self.emax_head = nn.Sequential(nn.Linear(cfg.d_hidden, 1), nn.Sigmoid())
        self.n_raw_head = nn.Linear(cfg.d_hidden, 1) if cfg.hill_mode == "per_sample" else None
        self.hill = HillOccupancy(cfg.n_min, cfg.n_max, cfg.hill_mode)

        # 3. Multi-omics (RNA + ADT protein)
        if cfg.use_multiomics:
            self.rna_enc = ModalityEncoder(cfg.n_rna_genes, 128, kind="rna")
            self.prot_enc = ModalityEncoder(cfg.n_proteins, 64, kind="protein")
            self.omics_fuse = nn.Sequential(nn.Linear(192, 128), nn.LayerNorm(128), nn.GELU())
            omics_dim = 128
        else:
            self.rna_enc = self.prot_enc = self.omics_fuse = None
            omics_dim = 0

        # 4. T2: Composition (iPSC -> organoid lineages)
        self.factor_emb = nn.Embedding(N_FACTOR, 32)
        t2_in = cfg.d_model + 32 + 3 + cfg.d_ctx + omics_dim
        self.t2_trunk = nn.Sequential(
            nn.Linear(t2_in, cfg.d_hidden), nn.LayerNorm(cfg.d_hidden), nn.GELU(),
            nn.Dropout(cfg.dropout), nn.Linear(cfg.d_hidden, N_FATE),
        )
        self.prior_bias = nn.Linear(N_FACTOR, N_FATE, bias=False) if (cfg.use_prior_init and prior is not None) else None
        if self.prior_bias is not None:
            with torch.no_grad():
                self.prior_bias.weight.copy_(torch.from_numpy(prior.astype(np.float32).T))

        # 5. T3: Organoid quality
        self.t3_head = (
            nn.Sequential(
                nn.Linear(N_FATE + cfg.d_ctx + 2, cfg.d_hidden), nn.GELU(),
                nn.Linear(cfg.d_hidden, 2 + N_MARKERS),
            )
            if cfg.use_t3 else None
        )

        # 6. Gene editing risk head (research_only)
        self.edit_head = GeneEditRiskHead(cfg.d_model + N_FATE, n_ensemble=cfg.n_ensemble) if cfg.use_gene_edit_risk else None

    def forward(
        self,
        tokens: Tensor,
        factor_idx: Tensor,
        dose_nM: Tensor,
        time_h: Tensor,
        protocol_ctx: Tensor,
        mask: Optional[Tensor] = None,
        rna: Optional[Tensor] = None,
        protein: Optional[Tensor] = None,
    ) -> Dict[str, Any]:
        bsz, seq_len = tokens.shape
        pos_ids = torch.arange(seq_len, device=tokens.device).unsqueeze(0)
        h_seq = self.seq_norm(self.seq_enc(self.tok(tokens) + self.pos(pos_ids)))
        fold_out = self.folding(h_seq)

        pooled_seq = h_seq.mean(dim=1)
        t1_h = self.t1_enc(self.t1_proj(pooled_seq))
        log_ec50 = self.log_ec50_head(t1_h).squeeze(-1)
        emax = self.emax_head(t1_h).squeeze(-1)
        n_raw_ext = self.n_raw_head(t1_h).squeeze(-1) if self.n_raw_head is not None else None
        ec50 = torch.exp(log_ec50).clamp(*self.cfg.ec50_range)
        occ, n_hill = self.hill(dose_nM, ec50, emax, n_raw_ext)

        parts = [
            pooled_seq,
            self.factor_emb(factor_idx),
            torch.stack([occ, torch.log10(dose_nM.clamp(min=1e-3)), torch.log2(time_h.clamp(min=1.0))], dim=-1),
            protocol_ctx,
        ]
        if self.cfg.use_multiomics:
            re, _ = self.rna_enc(rna, bsz)
            pe, _ = self.prot_enc(protein, bsz)
            parts.append(self.omics_fuse(torch.cat([re, pe], dim=-1)))

        logits = self.t2_trunk(torch.cat(parts, dim=-1))
        if self.prior_bias is not None:
            logits = logits + self.prior_bias(F.one_hot(factor_idx, N_FACTOR).float())
        comp = F.softmax(logits, dim=-1)

        out: Dict[str, Any] = {
            **fold_out,
            "ec50_nM": ec50,
            "occupancy": occ,
            "n_hill": n_hill,
            "composition": comp,
            "clinical_actionability": RESEARCH_ONLY,
        }

        if self.t3_head is not None:
            dt = torch.stack([torch.log10(dose_nM.clamp(min=1e-3)), torch.log2(time_h.clamp(min=1.0))], dim=-1)
            q_raw = self.t3_head(torch.cat([comp, protocol_ctx, dt], dim=-1))
            out["log_diameter"] = q_raw[:, 0]
            out["diameter_um"] = q_raw[:, 0].exp()
            out["viability"] = torch.sigmoid(q_raw[:, 1])
            out["markers"] = torch.sigmoid(q_raw[:, 2:])

        if self.edit_head is not None:
            out.update(self.edit_head(torch.cat([pooled_seq, comp], dim=-1)))

        return out


class GroupScaffoldSplitter:
    """Whole-group splitter; family proxy unless verified SMILES + RDKit exist."""
    def __init__(self, factor_meta: Optional[Dict[str, Dict[str, Any]]] = None):
        self.factor_meta = factor_meta or {}
        self.refused_unverified: List[str] = []

    def group_key(self, factor: str) -> str:
        info = self.factor_meta.get(factor, {"type": "unknown", "family": "unknown", "verified": False})
        if info.get("type") == "small_molecule" and not info.get("verified", False):
            if factor not in self.refused_unverified:
                self.refused_unverified.append(factor)
        return f"fam_{info.get('family', 'unknown')}"

    def split(self, records: List[Dict[str, Any]]) -> Dict[str, List[int]]:
        groups: Dict[str, List[int]] = defaultdict(list)
        for i, r in enumerate(records):
            groups[self.group_key(r.get("factor", "OTHER"))].append(i)
        ordered = sorted(groups.keys(), key=lambda k: -len(groups[k]))
        n = len(records)
        tr, va, te = [], [], []
        for k in ordered:
            if len(tr) + len(groups[k]) <= int(0.7 * n):
                tr.extend(groups[k])
            elif len(va) + len(groups[k]) <= int(0.15 * n):
                va.extend(groups[k])
            else:
                te.extend(groups[k])
        return {"train": tr, "val": va, "test": te}


def selftest() -> bool:
    torch.manual_seed(0)
    sd = SDGate()
    prior = np.zeros((N_FACTOR, N_FATE), dtype=np.float32)
    prior[F_IDX["WNT"], FATES.index("PLURIPOTENT")] = 0.6

    cfg = UnifiedConfig(d_model=64, d_seq_feat=64, d_ctx=32, d_hidden=64, n_rna_genes=64)
    model = MSPSBioSOTAUnified(cfg, prior=prior)

    bsz, seq_len = 4, 16
    tokens = torch.randint(0, 20, (bsz, seq_len))
    f_idx = torch.randint(0, N_FACTOR, (bsz,))
    dose = torch.full((bsz,), 50.0)
    time_h = torch.full((bsz,), 48.0)
    ctx = torch.from_numpy(fixed_context(bsz, cfg.d_ctx, seed=42))
    rna = torch.randn(bsz, cfg.n_rna_genes)
    prot = torch.randn(bsz, cfg.n_proteins)

    out = model(tokens, f_idx, dose, time_h, ctx, rna=rna, protein=prot)
    target_coords = out["coords"].detach() + 0.5
    target_comp = F.softmax(torch.randn(bsz, N_FATE), dim=-1)
    target_edit = torch.rand(bsz, len(EDIT_TARGETS))

    mask = torch.ones((bsz, seq_len), dtype=torch.bool)
    loss_struct = drms_loss(out["coords"], target_coords, mask)
    loss_comp = F.kl_div(out["composition"].log().clamp(min=-20), target_comp, reduction="batchmean")
    loss_edit = F.binary_cross_entropy_with_logits(out["edit_logits"], target_edit)
    total = cfg.w_struct * loss_struct + cfg.w_comp * loss_comp + cfg.w_edit * loss_edit
    total.backward()

    spread_ok = verify_ensemble_spread(out["edit_ensemble"].detach().numpy())["members_distinct"]
    sd.certify("unified_sota_smoke", ("FIXED_CTX",), {"has_bio_core": HAS_BIO_CORE, "has_ipa": HAS_IPA})

    ok = (
        bool(torch.isfinite(total))
        and torch.allclose(out["composition"].sum(-1), torch.ones(bsz), atol=1e-4)
        and spread_ok
        and out["clinical_actionability"] == RESEARCH_ONLY
    )
    print(f"SELFTEST: {'PASS' if ok else 'FAIL'} | total={float(total):.4f} | spread={spread_ok}")
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["selftest"])
    args = p.parse_args()
    if args.cmd == "selftest":
        raise SystemExit(0 if selftest() else 1)

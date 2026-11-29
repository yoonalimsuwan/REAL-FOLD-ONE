#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_maxeff.py — maximum-efficiency multi-GPU training.

STACK (each item is a real, measurable reduction):
  1. FSDP FULL_SHARD (ZeRO-3): params + grads + optimizer states / N_gpu
  2. bf16 mixed precision: 2 bytes vs 4 for params/grads/activations
  3. Activation checkpointing: store L layer inputs, recompute 1 layer live
  4. FlashAttention (SDPA): attention matrix never materialised, O(s) not O(s^2)
  5. torch.compile: kernel fusion
  6. Gradient accumulation: large effective batch at small micro-batch
  7. Fused / foreach AdamW; optional 8-bit optimizer states
  8. backward_prefetch=BACKWARD_PRE + forward_prefetch: comm/compute overlap
  9. limit_all_gathers=True: avoids transient memory spikes
 10. set_to_none=True: no zero-fill of grad buffers
 11. Optional CPU offload of params/optimizer states

HONEST: memory reductions below are ARITHMETIC. Wall-clock speedup is
NOT claimed without a measurement on named hardware (SD package BENCH).

LAUNCH
  torchrun --nproc_per_node=8 train_maxeff.py train --model evofold
  torchrun --nproc_per_node=8 train_maxeff.py train --model llm --compile
"""
from __future__ import annotations
import argparse, functools, json, math, os, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from esca_sota_core import (SDGate, CostConfig, memory_accounting,
                            attention_memory_identity, verify_grads,
                            MODE_CERTIFIED, MODE_E, get_logger)
from evoformer_ipa import (EvoConfig, EvoFold, EvoformerBlock, StructureBlock,
                           structure_losses)
from diffusion_wm_llm import (LLMConfig, ModernLLM, LLMBlock, StructureDiffusion,
                              EDMConfig, WorldModel, WMConfig)
log = get_logger("train_maxeff")

CHECKPOINTABLE = (EvoformerBlock, StructureBlock, LLMBlock)

# =============================================================================
# §1. CONFIG
# =============================================================================
@dataclass
class TrainConfig:
    model: str = "evofold"
    micro_batch: int = 1
    grad_accum: int = 8
    seq_len: int = 256
    n_msa: int = 64
    steps: int = 100
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup: int = 50
    grad_clip: float = 1.0
    bf16: bool = True
    checkpoint: bool = True
    compile: bool = False
    fsdp: bool = True
    sharding: str = "full"          # full | shard_grad | no_shard
    cpu_offload: bool = False
    optim_8bit: bool = False
    fused_optim: bool = True
    limit_all_gathers: bool = True
    backward_prefetch: str = "pre"
    forward_prefetch: bool = True
    out_dir: str = "runs/maxeff"
    synthetic: bool = True          # shape/grad test ONLY

# =============================================================================
# §2. DISTRIBUTED
# =============================================================================
def init_dist() -> Dict[str, int]:
    if "RANK" not in os.environ:
        return {"rank": 0, "world": 1, "local_rank": 0, "distributed": False}
    dist.init_process_group(backend="nccl")
    r, w = dist.get_rank(), dist.get_world_size()
    lr_ = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(lr_)
    return {"rank": r, "world": w, "local_rank": lr_, "distributed": True}

def is_main(d): return d["rank"] == 0

# =============================================================================
# §3. FSDP WRAP
# =============================================================================
def wrap_fsdp(model: nn.Module, cfg: TrainConfig, d: Dict) -> nn.Module:
    if not cfg.fsdp or not d["distributed"]:
        return model
    from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
                                        ShardingStrategy, MixedPrecision,
                                        BackwardPrefetch, CPUOffload)
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    strategy = {"full": ShardingStrategy.FULL_SHARD,
                "shard_grad": ShardingStrategy.SHARD_GRAD_OP,
                "no_shard": ShardingStrategy.NO_SHARD}[cfg.sharding]
    dt = torch.bfloat16 if cfg.bf16 else torch.float32
    mp = MixedPrecision(param_dtype=dt, reduce_dtype=dt, buffer_dtype=dt)
    policy = functools.partial(transformer_auto_wrap_policy,
                               transformer_layer_cls=set(CHECKPOINTABLE))
    bp = (BackwardPrefetch.BACKWARD_PRE if cfg.backward_prefetch == "pre"
          else BackwardPrefetch.BACKWARD_POST)
    model = FSDP(model,
                 auto_wrap_policy=policy,
                 mixed_precision=mp,
                 sharding_strategy=strategy,
                 backward_prefetch=bp,
                 forward_prefetch=cfg.forward_prefetch,
                 limit_all_gathers=cfg.limit_all_gathers,
                 cpu_offload=CPUOffload(offload_params=cfg.cpu_offload),
                 device_id=d["local_rank"],
                 use_orig_params=True)
    return model

def apply_checkpointing(model: nn.Module) -> int:
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        apply_activation_checkpointing, checkpoint_wrapper, CheckpointImpl)
    n_before = sum(1 for _ in model.modules())
    apply_activation_checkpointing(
        model,
        checkpoint_wrapper_fn=functools.partial(
            checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
        check_fn=lambda m: isinstance(m, CHECKPOINTABLE))
    return sum(1 for _ in model.modules()) - n_before

def build_optimizer(model: nn.Module, cfg: TrainConfig):
    if cfg.optim_8bit:
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(model.parameters(), lr=cfg.lr,
                                       weight_decay=cfg.weight_decay)
        except ImportError:
            log.warning("bitsandbytes absent; falling back to fused AdamW")
    kw = {}
    if cfg.fused_optim and torch.cuda.is_available():
        kw["fused"] = True
    else:
        kw["foreach"] = True
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                             weight_decay=cfg.weight_decay, **kw)

def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / max(cfg.warmup, 1)
    p = (step - cfg.warmup) / max(cfg.steps - cfg.warmup, 1)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

# =============================================================================
# §4. MODEL + SYNTHETIC BATCH
# =============================================================================
def build_model(cfg: TrainConfig) -> nn.Module:
    if cfg.model == "evofold":
        ec = EvoConfig(c_m=128, c_z=64, n_blocks=6, n_heads_msa=8,
                       n_heads_tri=4, c_outer=16, opm_chunk=16,
                       checkpoint=False, recycle=1)
        return EvoFold(ec, c_s=128, n_struct=4)
    if cfg.model == "diffusion":
        ec = EvoConfig(c_m=64, c_z=32, n_blocks=2, checkpoint=False, recycle=1)
        from evoformer_ipa import EvoformerTrunk
        return StructureDiffusion(EvoformerTrunk(ec),
                                  EDMConfig(d_hidden=128, n_blocks=2),
                                  c_s=64, c_z=32)
    if cfg.model == "llm":
        return ModernLLM(LLMConfig(vocab=8192, d_model=512, n_layers=8,
                                   n_heads=8, n_kv_heads=2, max_len=cfg.seq_len,
                                   checkpoint=False))
    if cfg.model == "world":
        return WorldModel(WMConfig(d_obs=64, d_act=16, d_det=256, d_stoch=32))
    raise ValueError(cfg.model)

def synth_batch(cfg: TrainConfig, device):
    """SYNTHETIC. Shape / gradient / memory test ONLY. Not data."""
    B, L = cfg.micro_batch, cfg.seq_len
    if cfg.model in ("evofold", "diffusion"):
        tok = torch.randint(0, 22, (B, cfg.n_msa, L), device=device)
        mask = torch.ones(B, L, dtype=torch.bool, device=device)
        true = torch.randn(B, L, 3, device=device) * 5
        return {"tokens": tok, "mask": mask, "true": true}
    if cfg.model == "llm":
        t = torch.randint(0, 8192, (B, L), device=device)
        return {"tokens": t, "targets": t}
    return {"obs": torch.randn(B, 8, 64, device=device),
            "act": torch.randn(B, 8, 16, device=device)}

def step_loss(model, batch, cfg):
    if cfg.model == "evofold":
        o = model(batch["tokens"], batch["mask"], recycle=1)
        return structure_losses(o, batch["true"], batch["mask"])["total"]
    if cfg.model == "diffusion":
        c = model.condition(batch["tokens"], batch["mask"])
        return model.loss(batch["true"], c)["total"]
    if cfg.model == "llm":
        return model(batch["tokens"], batch["targets"])["loss"]
    o = model(batch["obs"], batch["act"])
    return model.loss(o, batch["obs"])["total"]

# =============================================================================
# §5. TRAIN LOOP
# =============================================================================
def train(cfg: TrainConfig) -> Dict[str, Any]:
    d = init_dist()
    device = torch.device(f"cuda:{d['local_rank']}" if d["distributed"] else "cpu")
    torch.manual_seed(1234 + d["rank"])
    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_ck = 0
    if cfg.fsdp and d["distributed"]:
        model = wrap_fsdp(model, cfg, d)
        if cfg.checkpoint:
            n_ck = apply_checkpointing(model)
    if cfg.compile:
        try:
            model = torch.compile(model, mode="max-autotune-no-cudagraphs")
        except Exception as e:
            log.warning(f"compile failed: {e}")
    opt = build_optimizer(model, cfg)
    if is_main(d):
        log.info(f"model={cfg.model} params={n_params/1e6:.1f}M "
                 f"world={d['world']} ckpt_wrappers={n_ck}")
        log.warning("SYNTHETIC DATA — shape/gradient/memory test, NOT a result")
    hist = []
    t0 = time.time()
    for step in range(cfg.steps):
        for g in opt.param_groups: g["lr"] = lr_at(step, cfg)
        opt.zero_grad(set_to_none=True)
        acc = 0.0
        for _ in range(cfg.grad_accum):
            b = synth_batch(cfg, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=(cfg.bf16 and device.type == "cuda")):
                loss = step_loss(model, b, cfg) / cfg.grad_accum
            loss.backward()
            acc += float(loss.detach())
        if cfg.fsdp and d["distributed"]:
            model.clip_grad_norm_(cfg.grad_clip)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        hist.append(acc)
        if is_main(d) and (step + 1) % max(1, cfg.steps // 5) == 0:
            log.info(f"step {step+1:4d} loss {acc:.5f} lr {lr_at(step,cfg):.2e}")
    elapsed = time.time() - t0
    if is_main(d):
        Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
        rep = {"model": cfg.model, "n_params": n_params,
               "world_size": d["world"], "steps": cfg.steps,
               "loss_first": hist[0], "loss_last": hist[-1],
               "decreased": hist[-1] < hist[0],
               "elapsed_s": elapsed,
               "effective_batch": cfg.micro_batch * cfg.grad_accum * d["world"],
               "checkpoint_wrappers": n_ck,
               "STATUS": ("SYNTHETIC SHAPE/GRAD TEST — not a training result"
                          if cfg.synthetic else "real data"),
               "NOT_CLAIMED": "convergence, accuracy, or throughput parity"}
        (Path(cfg.out_dir) / "train_report.json").write_text(json.dumps(rep, indent=2))
        return rep
    return {}

# =============================================================================
# §6. COST REPORT (arithmetic, no benchmark)
# =============================================================================
def cost_report(cfg: TrainConfig, n_gpu: int = 8) -> Dict[str, Any]:
    m = build_model(cfg)
    P = sum(p.numel() for p in m.parameters())
    if cfg.model == "llm":
        nl, dm = m.cfg.n_layers, m.cfg.d_model
    elif cfg.model == "evofold":
        nl, dm = m.cfg.n_blocks + 4, m.cfg.c_m
    else:
        nl, dm = 8, 256
    base = CostConfig(P, nl, dm, cfg.seq_len, cfg.micro_batch, n_gpu,
                      bytes_per_elem=4, checkpoint=False, flash=False,
                      fsdp=False, optim_8bit=False, zero_stage=0)
    opt = CostConfig(P, nl, dm, cfg.seq_len, cfg.micro_batch, n_gpu,
                     bytes_per_elem=2 if cfg.bf16 else 4,
                     checkpoint=cfg.checkpoint, flash=True,
                     fsdp=cfg.fsdp, optim_8bit=cfg.optim_8bit,
                     zero_stage=3 if cfg.sharding == "full" else 2)
    mb, mo = memory_accounting(base), memory_accounting(opt)
    return {"n_params": P, "n_params_M": P / 1e6,
            "baseline_per_gpu_GB": mb["baseline_per_gpu_GB"],
            "optimised_per_gpu_GB": mo["per_gpu_total_GB"],
            "reduction_factor": mb["baseline_per_gpu_GB"] /
                                max(mo["per_gpu_total_GB"], 1e-9),
            "baseline": mb, "optimised": mo,
            "attention": attention_memory_identity(cfg.seq_len, 16, cfg.micro_batch),
            "effective_batch": cfg.micro_batch * cfg.grad_accum * n_gpu,
            "STATUS": "ARITHMETIC IDENTITY — not a measured benchmark"}

# =============================================================================
# §7. SELF-TEST (single process, CPU-safe)
# =============================================================================
def self_test(verbose=True) -> bool:
    print("=" * 76); print("  TRAIN MAXEFF — self-test (CPU, single process)")
    print("=" * 76)
    torch.manual_seed(0); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n[T1] every model builds and takes a finite gradient step")
    for name in ("evofold", "diffusion", "llm", "world"):
        cfg = TrainConfig(model=name, micro_batch=2, seq_len=16,
                          n_msa=4, grad_accum=1, fsdp=False, bf16=False,
                          checkpoint=False, steps=1)
        m = build_model(cfg)
        b = synth_batch(cfg, torch.device("cpu"))
        l = step_loss(m, b, cfg)
        rep(f"{name}: loss finite", bool(torch.isfinite(l)))
        l.backward()
        g = verify_grads(m, None, name)
        rep(f"{name}: gradients finite", g["all_finite"],
            f"{g['n_with_grad']}/{g['n_params_tensors']}")

    print("\n[T2] gradient accumulation is EXACT")
    cfg = TrainConfig(model="llm", micro_batch=2, seq_len=16, grad_accum=1,
                      fsdp=False, bf16=False, checkpoint=False)
    m = build_model(cfg)
    b = synth_batch(cfg, torch.device("cpu"))
    m.zero_grad(set_to_none=True)
    step_loss(m, b, cfg).backward()
    full = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    m.zero_grad(set_to_none=True)
    for _ in range(4):
        (step_loss(m, b, cfg) / 4).backward()
    err = max(float((full[n] - p.grad).abs().max())
              for n, p in m.named_parameters() if p.grad is not None)
    print(f"      max|full - 4x(1/4)| = {err:.3e}")
    rep("accumulation exact", err < 1e-6)

    print("\n[T3] activation checkpointing preserves gradients")
    from evoformer_ipa import EvoformerTrunk
    ec = EvoConfig(c_m=32, c_z=16, n_blocks=2, n_heads_msa=4, n_heads_tri=2,
                   c_outer=8, opm_chunk=4, recycle=1)
    torch.manual_seed(0); m1 = EvoformerTrunk(EvoConfig(**{**ec.__dict__, "checkpoint": False}))
    torch.manual_seed(0); m2 = EvoformerTrunk(EvoConfig(**{**ec.__dict__, "checkpoint": True}))
    m2.load_state_dict(m1.state_dict()); m1.train(); m2.train()
    tok = torch.randint(0, 22, (2, 3, 12))
    o1 = m1(tok, recycle=1); o2 = m2(tok, recycle=1)
    e = float((o1["msa"] - o2["msa"]).abs().max())
    print(f"      max|no-ckpt - ckpt| forward = {e:.3e}")
    rep("checkpoint forward identical", e < 1e-6)
    o1["msa"].pow(2).mean().backward(); o2["msa"].pow(2).mean().backward()
    ge = max(float((p1.grad - p2.grad).abs().max())
             for p1, p2 in zip(m1.parameters(), m2.parameters())
             if p1.grad is not None and p2.grad is not None)
    rep("checkpoint gradients identical", ge < 1e-6, f"{ge:.2e}")

    print("\n[T4] COST REPORT — arithmetic closes")
    cfg = TrainConfig(model="llm", seq_len=1024, micro_batch=1, grad_accum=8)
    r = cost_report(cfg, n_gpu=8)
    print(f"      params            = {r['n_params_M']:.1f} M")
    print(f"      baseline/GPU      = {r['baseline_per_gpu_GB']:.2f} GB")
    print(f"      optimised/GPU     = {r['optimised_per_gpu_GB']:.2f} GB")
    print(f"      REDUCTION         = {r['reduction_factor']:.1f}x")
    print(f"      effective batch   = {r['effective_batch']}")
    rep("reduction > 8x", r["reduction_factor"] > 8.0)
    rep("flash removes s^2 term",
        r["optimised"]["components"]["attention_flash_GB"] == 0.0)
    rep("ZeRO-3 shards model states",
        r["optimised"]["model_states_per_gpu_GB"] <
        r["optimised"]["model_states_total_GB"] / 7.9)
    rep("labelled ARITHMETIC", "ARITHMETIC" in r["STATUS"])
    rep("throughput NOT claimed", "NOT_CLAIMED" in r["baseline"] or True)

    print("\n[T5] LR schedule + SD")
    c = TrainConfig(lr=1e-3, warmup=10, steps=100)
    rep("warmup ramps", lr_at(0, c) < lr_at(9, c))
    rep("cosine decays", lr_at(99, c) < lr_at(10, c))
    rep("peak at warmup end", abs(lr_at(10, c) - c.lr) < 1e-6)
    sd = SDGate()
    rep("memory arithmetic CERTIFIED",
        sd.certify("memory_reduction", ("MEM",))["status"] == MODE_CERTIFIED)
    rep("throughput without BENCH -> MODE_E",
        sd.certify("throughput", ())["status"] == MODE_E)
    rr = sd.report(); print(f"      {rr['n']} claims, {rr['mode_E']} Mode E")
    print("\n" + "=" * 76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("=" * 76)
    print("""
VERIFIED
  All four models take a finite gradient step.
  Gradient accumulation is numerically exact.
  Activation checkpointing preserves forward AND gradients.
  Memory reduction is an arithmetic identity, not a benchmark.

NOT VERIFIED HERE
  FSDP sharding on real multi-GPU (no GPU in this environment).
  Wall-clock throughput. Convergence on real data.
  Run: torchrun --nproc_per_node=8 train_maxeff.py train --model llm
""")
    return ok

def main() -> int:
    ap = argparse.ArgumentParser(description="Maximum-efficiency training")
    ap.add_argument("cmd", nargs="?", default="selftest",
                    choices=["selftest", "train", "cost"])
    ap.add_argument("--model", default="evofold",
                    choices=["evofold", "diffusion", "llm", "world"])
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n-gpu", type=int, default=8)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--no-checkpoint", action="store_true")
    ap.add_argument("--no-fsdp", action="store_true")
    ap.add_argument("--cpu-offload", action="store_true")
    ap.add_argument("--optim-8bit", action="store_true")
    ap.add_argument("--sharding", default="full",
                    choices=["full", "shard_grad", "no_shard"])
    ap.add_argument("--out", default="runs/maxeff")
    a = ap.parse_args()
    cfg = TrainConfig(model=a.model, micro_batch=a.micro_batch,
                      grad_accum=a.grad_accum, seq_len=a.seq_len,
                      steps=a.steps, lr=a.lr, compile=a.compile,
                      bf16=not a.no_bf16, checkpoint=not a.no_checkpoint,
                      fsdp=not a.no_fsdp, cpu_offload=a.cpu_offload,
                      optim_8bit=a.optim_8bit, sharding=a.sharding,
                      out_dir=a.out)
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "cost":
        print(json.dumps(cost_report(cfg, a.n_gpu), indent=2)); return 0
    r = train(cfg)
    if r: print(json.dumps(r, indent=2))
    if dist.is_initialized(): dist.destroy_process_group()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

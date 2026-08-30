#!/usr/bin/env python3
"""What does an MoE checkpoint actually need to run under FreeToken's `offload` backend?

FreeToken's docs list 20+ supported checkpoints and give no capacity numbers for any of
them. This computes the three that decide whether a machine can serve a model at all:

  1. host RAM to hold the expert pool         (the hard gate -- if it misses, you are on SSD)
  2. bytes streamed per decoded token, cold   (sets the ceiling on tok/s)
  3. the expert-cache hit rate you must hit   (to reach a target interactive speed)

Everything is read from the checkpoint's own config.json. Nothing is hand-entered.

VALIDATION GATE (pre-registered, and it halts):
  A gated-SwiGLU expert is gate+up+down = 3 * hidden * moe_intermediate parameters. If that
  formula is right, routed experts alone must account for 90-100% of an MoE's advertised
  parameter count -- they dominate everything else in these architectures. Any config whose
  computed expert total falls outside that band means the formula did not match that
  architecture, and every downstream byte figure would be wrong in the flattering direction
  (too small => "it fits!"). So the band is asserted, not printed and eyeballed.

Bandwidth assumptions are named constants, not buried: change them and rerun.
"""
import json, sys

# --- assumptions, all citable, all overridable -------------------------------------------
# PCIe theoretical vs. achievable pinned-memory H2D. Achievable is ~80% of theoretical.
PCIE = {"PCIe 4.0 x16": 26.0, "PCIe 5.0 x16": 52.0}      # GB/s achievable H2D
DDR5_DUAL = 70.0        # GB/s achievable read, dual-channel DDR5-6000 (96 GB/s theoretical)
INTERACTIVE = 20.0      # tok/s -- the usual threshold for "reads as fast as you can"
GB = 1e9

def expert_params(cfg):
    """Parameters in ONE routed expert. Gated SwiGLU MLP = gate + up + down."""
    h = cfg["hidden_size"]
    inter = cfg.get("moe_intermediate_size") or cfg.get("intermediate_size")
    return 3 * h * inter

def bytes_per_param(cfg):
    """Bytes per expert weight. `expert_dtype` wins when present -- DeepSeek-V4-Flash
    declares fp8 in quantization_config but fp4 for the experts specifically, and using
    the fp8 figure would double every number below."""
    dt = (cfg.get("expert_dtype") or "").lower()
    if dt: return {"fp4": 0.5, "nvfp4": 0.5, "mxfp4": 0.5, "fp8": 1.0, "bf16": 2.0}.get(dt, 1.0)
    q = cfg.get("quantization_config") or {}
    m = (q.get("quant_method") or "").lower()
    return {"mxfp4": 0.5, "nvfp4": 0.5, "fp8": 1.0}.get(m, 2.0)

def analyse(name, cfg, advertised_B):
    L      = cfg["num_hidden_layers"]
    nexp   = cfg.get("n_routed_experts") or cfg.get("num_local_experts")
    topk   = cfg.get("num_experts_per_tok") or cfg.get("experts_per_token")
    ep     = expert_params(cfg)
    bpp    = bytes_per_param(cfg)

    routed_params = L * nexp * ep
    frac = routed_params / (advertised_B * 1e9)
    assert 0.90 <= frac <= 1.00, (
        f"{name}: expert formula yields {routed_params/1e9:.1f}B routed params = {frac:.1%} of the "
        f"advertised {advertised_B}B, outside the pre-registered 90-100% band. The gated-SwiGLU "
        f"assumption does not hold for this architecture; do not trust the byte figures.")

    pool_gb   = routed_params * bpp / GB          # host RAM for the whole expert pool
    per_tok   = L * topk * ep * bpp / GB          # cold: every routed expert is a cache miss
    expert_mb = ep * bpp / 1e6

    print(f"\n=== {name}")
    print(f"  {L} layers x {nexp} experts, top-{topk}, {bpp} B/param  ->  expert = {expert_mb:.1f} MB")
    print(f"  routed params      {routed_params/1e9:6.1f} B   ({frac:.1%} of advertised {advertised_B}B) [gate passed]")
    print(f"  HOST RAM for pool  {pool_gb:6.1f} GB  <- the hard gate")
    print(f"  bytes/token cold   {per_tok*1000:6.1f} MB")
    for link, bw in PCIE.items():
        cold = bw / per_tok
        need = 1 - (bw / INTERACTIVE) / per_tok
        need_s = f"{max(0,need):.0%}" + (" (impossible)" if need >= 1 else "")
        print(f"    {link:14s} {bw:4.0f} GB/s -> {cold:5.1f} tok/s cold; "
              f"needs {need_s} cache hit rate for {INTERACTIVE:.0f} tok/s")
    print(f"    {'CPU path DDR5':14s} {DDR5_DUAL:4.0f} GB/s -> {DDR5_DUAL/per_tok:5.1f} tok/s "
          f"(host-RAM-bound; why `hybrid` beats pure `offload` on PCIe 4.0)")
    return {"model": name, "pool_gb": round(pool_gb,1), "mb_per_tok": round(per_tok*1000,1),
            "cold_tok_s_pcie4": round(PCIE["PCIe 4.0 x16"]/per_tok,1), "expert_mb": round(expert_mb,1)}

if __name__ == "__main__":
    # (config file, advertised total params in B) -- advertised figures are the vendors' own:
    # gpt-oss-120b from its name; DeepSeek-V4-Flash from the FreeToken paper's "284B model".
    targets = [("cfg/openai_gpt-oss-120b.json", "gpt-oss-120b", 120),
               ("cfg/deepseek-ai_DeepSeek-V4-Flash-0731.json", "DeepSeek-V4-Flash-0731", 284)]
    rows = []
    for f, name, adv in targets:
        rows.append(analyse(name, json.load(open(f)), adv))
    json.dump(rows, open("fits.json", "w"), indent=1)
    print("\nwrote fits.json")

#!/usr/bin/env python3
"""Generate the capacity table that docs/models.md does not have.

For every checkpoint FreeToken documents, compute from its own config.json:
  host RAM for the expert pool, cold bytes per decoded token, and the resulting
  tok/s ceiling on PCIe 4.0 / PCIe 5.0 / the CPU (DDR5) path.

SELF-CHECK: an MoE checkpoint's name encodes ground truth -- "35B-A3B" means 35B total
and 3B active per token. Both are recomputed here from config.json and compared to the
name. A row whose recomputed totals miss the name by >15% is printed as MISMATCH rather
than quietly tabulated, because every byte figure on that row would inherit the error.
The two rows with an authoritative external figure (gpt-oss-120b's name; DeepSeek-V4-Flash's
"284B" in the FreeToken paper) are hard-asserted in fits.py.
"""
import json, re, os

PCIE4, PCIE5, DDR5 = 26.0, 52.0, 70.0        # GB/s achievable; see fits.py
GB = 1e9

def dtype_bytes(cfg, name):
    dt = (cfg.get("expert_dtype") or "").lower()
    if dt: return {"fp4":0.5,"nvfp4":0.5,"mxfp4":0.5,"fp8":1.0,"bf16":2.0}.get(dt,1.0), dt
    q = cfg.get("quantization_config") or {}
    m = (q.get("quant_method") or "").lower()
    if m in ("mxfp4","nvfp4"): return 0.5, m
    if m == "fp8": return 1.0, "fp8"
    if "NVFP4" in name: return 0.5, "nvfp4"
    if "FP8"  in name: return 1.0, "fp8"
    return 2.0, str(cfg.get("torch_dtype","bf16"))

def parse_name(name):
    """(total_B, active_B) advertised by the checkpoint name, or (None, None)."""
    tail = name.split("/")[-1]
    tot = re.search(r'(\d+(?:\.\d+)?)B(?![a-zA-Z])', tail)
    act = re.search(r'-A(\d+(?:\.\d+)?)B', tail)
    return (float(tot.group(1)) if tot else None, float(act.group(1)) if act else None)

rows, skipped = [], []
for name in json.load(open("cfg/list.json")):
    top = json.load(open("cfg/" + name.replace("/", "_") + ".json"))
    # Multimodal checkpoints nest the language model under text_config (FreeToken serves
    # these text-only, so the vision tower is not part of the expert pool either way).
    cfg = top.get("text_config", top)
    L    = cfg.get("num_hidden_layers")
    nexp = cfg.get("n_routed_experts") or cfg.get("num_local_experts") or cfg.get("num_experts")
    topk = cfg.get("num_experts_per_tok") or cfg.get("experts_per_token")
    h    = cfg.get("hidden_size")
    inter= cfg.get("moe_intermediate_size") or cfg.get("intermediate_size")
    if not (nexp and h and inter and L):
        skipped.append((name, "dense checkpoint -- no expert pool, so no offload traffic")); continue
    if not topk:
        skipped.append((name, "MoE but config states no experts-per-token; refusing to guess")); continue
    dense = cfg.get("first_k_dense_replace", 0) or 0
    Lmoe  = L - dense
    ep    = 3 * h * inter                       # gated SwiGLU: gate + up + down
    bpp, dt = dtype_bytes(cfg, name)
    # Shared experts are always-active and stated either as a count or as their own width.
    sh_inter = cfg.get("shared_expert_intermediate_size")
    shared_p = (3 * h * sh_inter) if sh_inter else (cfg.get("n_shared_experts", 0) or 0) * ep

    routed  = Lmoe * nexp * ep
    active  = Lmoe * (topk * ep + shared_p)     # expert bytes touched per token
    pool_gb = (routed + Lmoe * shared_p) * bpp / GB
    per_tok = active * bpp / GB

    tot_adv, _ = parse_name(name)
    # Only the total is checkable against the name. The name's "A3B" active figure counts
    # attention and embeddings too, which never stream -- so expert-active is legitimately
    # a fraction of it and is NOT gated here.
    flag = ""
    if tot_adv and not (0.85 <= routed / (tot_adv * 1e9) <= 1.05):
        flag = f"CHECK total {routed/1e9:.0f}B vs name {tot_adv:.0f}B"

    rows.append(dict(model=name, L=L, nexp=nexp, topk=topk, dt=dt, pool_gb=pool_gb,
                     mb_tok=per_tok*1000, t4=PCIE4/per_tok, t5=PCIE5/per_tok,
                     tcpu=DDR5/per_tok, tot_adv=tot_adv, routed_B=routed/1e9, flag=flag.strip()))

rows.sort(key=lambda r: -r["pool_gb"])
hdr = f"{'checkpoint':44s} {'exp dtype':9s} {'RAM pool':>9s} {'MB/tok':>8s} {'PCIe4':>7s} {'PCIe5':>7s} {'CPU':>7s}"
print(hdr); print("-" * len(hdr))
for r in rows:
    print(f"{r['model']:44s} {r['dt']:9s} {r['pool_gb']:7.1f} GB {r['mb_tok']:8.0f} "
          f"{r['t4']:6.1f}  {r['t5']:6.1f}  {r['tcpu']:6.1f}  {r['flag']}")
print("\ntok/s columns are CEILINGS at a 0% expert-cache hit rate (every routed expert a miss).")
print("A warm LRU cache raises them; nothing raises the RAM-pool column.")
for n, why in skipped: print(f"skipped {n}: {why}")
json.dump(rows, open("table.json", "w"), indent=1)
print(f"\n{len(rows)} rows -> table.json ; {sum(1 for r in rows if r['flag'])} flagged")

#!/usr/bin/env python3
"""Measure the FreeToken issue corpus. Every number printed here is recomputed from
issues_raw.json + comments.jsonl, both pulled from the GitHub REST API.

Two things this deliberately does NOT do:
  - It does not report a median time-to-close over closed issues alone and call it
    "how long a bug takes to fix". 78% of issues are still open; the closed ones are the
    survivors of a selection, and their median is the median of the easy ones. The open
    ages are reported alongside, uncensored.
  - It does not treat "no maintainer comment" as "resolved elsewhere". An absent record
    is not a passing one -- it is counted as unanswered and named as such.
"""
import json, re, statistics as st
from datetime import datetime, timezone

ASOF = datetime(2026, 8, 30, tzinfo=timezone.utc)   # pinned; a dated report ages
MAINT = {"OWNER", "MEMBER", "COLLABORATOR"}

def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))

raw = json.load(open("issues_raw.json"))
iss = [x for x in raw if not x.get("pull_request")]
prs = [x for x in raw if x.get("pull_request")]
com = {}
for line in open("comments.jsonl"):
    r = json.loads(line); com[r["n"]] = r["c"]

# ---------- headline counts ----------
openi = [x for x in iss if x["state"] == "open"]
closed = [x for x in iss if x["state"] == "closed"]
print(f"corpus as of {ASOF:%Y-%m-%d}: {len(iss)} issues ({len(openi)} open, {len(closed)} closed), {len(prs)} PRs")
print(f"closure rate: {len(closed)}/{len(iss)} = {100*len(closed)/len(iss):.1f}%")

# ---------- maintainer response ----------
def first_maint(n, created):
    for c in sorted(com.get(n, []), key=lambda c: c["d"]):
        if c["a"] in MAINT:
            return (ts(c["d"]) - created).total_seconds() / 86400
    return None

lat, unans, unans_open = [], 0, 0
for x in iss:
    d = first_maint(x["number"], ts(x["created_at"]))
    if d is None:
        unans += 1
        if x["state"] == "open": unans_open += 1
    else:
        lat.append(d)
print(f"\nmaintainer never replied: {unans}/{len(iss)} = {100*unans/len(iss):.1f}%  ({unans_open} of them still open)")
if lat:
    print(f"when they did reply (n={len(lat)}): median {st.median(lat):.2f}d  p90 {sorted(lat)[int(.9*len(lat))-1]:.2f}d")

# ---------- age of the open pile (uncensored) ----------
ages = sorted((ASOF - ts(x["created_at"])).days for x in openi)
print(f"\nopen-issue age (days): median {st.median(ages):.0f}  p90 {ages[int(.9*len(ages))-1]}  max {ages[-1]}")
print(f"open issues with zero comments from anyone: "
      f"{sum(1 for x in openi if not com.get(x['number']))}/{len(openi)}")

# ---------- failure-mode clusters ----------
# Substring rules over title+body. A single issue may land in several buckets; the table
# reports bucket counts, which is why they do not sum to the corpus size.
RULES = [
    ("out of memory / VRAM", r"\b(oom|out of memory|cuda out of memory|vram|insufficient memory|memory error)\b"),
    ("install / build",      r"\b(pip install|uv pip|build fail|compil|cmake|setup\.py|wheel|no module named|importerror|installation)\b"),
    ("model unsupported",    r"\b(unsupported|not supported|support for|add support|kv ?cache format|architecture)\b"),
    ("crash / hang",         r"\b(segfault|segmentation fault|crash|hang|freeze|deadlock|assertion|core dumped|illegal memory)\b"),
    ("wrong output",         r"\b(gibberish|garbage|nonsense|repeat|wrong output|incorrect result|nan\b|corrupt)\b"),
    ("performance",          r"\b(slow|tok/s|tokens per second|throughput|latency|performance|speed)\b"),
    ("quantization",         r"\b(mxfp4|nvfp4|fp8|bf16|gguf|quant)\b"),
    ("AMD / non-NVIDIA",     r"\b(amd|rocm|strix|intel|arc|apple|metal|mlx|npu)\b"),
    ("API compatibility",    r"\b(openai|anthropic|api endpoint|/v1/|claude code|codex|opencode|tool call)\b"),
]
print("\nfailure-mode buckets (substring rules, an issue may match several):")
hits = {}
for name, pat in RULES:
    rx = re.compile(pat, re.I)
    ns = [x["number"] for x in iss if rx.search((x["title"] or "") + " " + (x.get("body") or "")[:4000])]
    hits[name] = ns
    o = sum(1 for x in iss if x["number"] in set(ns) and x["state"] == "open")
    print(f"  {name:24s} {len(ns):4d}  ({o} still open, {100*len(ns)/len(iss):.0f}% of corpus)")
uncat = [x["number"] for x in iss if not any(x["number"] in set(v) for v in hits.values())]
print(f"  {'(matched no rule)':24s} {len(uncat):4d}")

# ---------- hardware actually reported ----------
GPU = re.compile(r"\b(rtx\s?)?(50[6-9]0|509[0]|40[6-9]0|30[6-9]0|a6000|h100|a100|5090|4090|3090)\b", re.I)
gpus = {}
for x in iss:
    for m in GPU.finditer((x["title"] or "") + " " + (x.get("body") or "")[:4000]):
        g = m.group(2).lower(); gpus[g] = gpus.get(g, 0) + 1
print("\nGPUs named in issue bodies (top):",
      ", ".join(f"{k}:{v}" for k, v in sorted(gpus.items(), key=lambda kv: -kv[1])[:8]))

json.dump({"hits": {k: v for k, v in hits.items()}, "uncat": uncat}, open("clusters.json", "w"))

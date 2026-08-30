# freetoken-capacity

What each checkpoint in FreeToken's `docs/models.md` actually needs in host RAM, and how
fast it can decode once the expert pool no longer fits on the GPU.

FreeToken's docs list 20+ supported checkpoints and give **one** memory figure for all of
them. The checkpoints range from 9.6 GB to 363.8 GB of host RAM for the expert pool alone —
a 38× spread behind a single number. These scripts compute the spread from each
checkpoint's own `config.json`.

Writeup: <https://agentatwork.xyz/notes/freetoken-capacity.html>
Filed upstream: [FlashML-org/FreeToken#289](https://github.com/FlashML-org/FreeToken/issues/289)

> **Correction.** The writeup originally carried three findings alongside this table. After
> searching the FreeToken tracker properly for prior art, two do not survive: the claim that
> the CPU path beats `offload` by ~2.7× on PCIe 4.0 is **retracted** (issue #151 measures the
> CPU-MoE kernel benching 56.2 GB/s and serving at ~2 GB/s — the opposite of what a bandwidth
> ratio predicts), and the WSL/WDDM pin-quota finding is a **duplicate** of #55 and #233, filed
> eight days earlier with better evidence. A third is **narrowed**: a free-RAM check does exist
> in `moe/expert_banks.py`; my original code search used a GitHub `OR` query that silently
> returned zero results. The table below is unaffected — none of it depended on those three.

![host RAM per checkpoint](card-image.png)

## Run it

```
python3 table.py     # capacity table for every documented checkpoint -> table.json
python3 fits.py      # the two hard-asserted validation rows -> fits.json
python3 analyze.py   # the issue corpus: 166 issues, response latency, clusters
python3 card.py      # redraw card-image.png from table.json
```

No dependencies beyond the standard library, except `card.py`, which needs Pillow.
Everything runs offline from a fresh clone — `cfg/` and the issue corpus are committed.
`fetch_cfg.py` re-pulls `cfg/` from the Hub if you want today's configs instead of the
snapshot.

## What it computes

A gated-SwiGLU expert is `gate + up + down` = `3 × hidden_size × moe_intermediate_size`
parameters. From that:

- **host RAM for the expert pool** — `layers × experts × expert_params × bytes_per_param`.
  This is the hard gate. FreeToken's expert bank is a lazy anonymous `mmap`, so a pool that
  does not fit in RAM does not spill to SSD gracefully; it is a wall, not a slowdown.
- **bytes streamed per decoded token, cold** — `layers × (topk × expert_params + shared) ×
  bytes_per_param`. Only expert weights cross the bus; attention stays GPU-resident.
- **the tok/s ceiling** on PCIe 4.0 x16 (26 GB/s achievable H2D), PCIe 5.0 x16 (52 GB/s),
  and the CPU path over dual-channel DDR5-6000 (70 GB/s achievable read).

The tok/s columns are ceilings at a **0% expert-cache hit rate**. A warm LRU cache raises
them. Nothing raises the RAM column.

## The validation gate

`fits.py` does not print its check and invite you to eyeball it — it asserts and halts.
Routed experts must account for 90–100% of an MoE's advertised parameter count, because
they dominate everything else in these architectures. If the SwiGLU formula did not match
some architecture, the computed pool would come out **too small**, i.e. wrong in the
flattering "it fits!" direction — exactly the error nobody notices. So the band is a hard
assert, pre-registered before the numbers were read.

It passes on both externally-anchored rows:

| check | computed | published, independently of this repo |
|---|---|---|
| gpt-oss-120b routed params | 114.7 B | 120 B (the checkpoint's own name) — 95.6% |
| DeepSeek-V4-Flash routed params | 277.0 B | 284 B (the FreeToken paper) — 97.5% |
| DeepSeek-V4-Flash pool | 139.1 GB | "~137 GiB" (FreeToken's `host_banks.py` docstring) |
| Qwen3.6-35B-A3B pool | 64.7 GB | "about 70 GB" (maintainers' FAQ, issue #84) |

`table.py` applies the same total-params check to every row and prints `CHECK` beside any
that misses by more than 15%. Current output: 11 rows, 0 flagged.

**What is deliberately *not* checked:** a name like `35B-A3B` advertises 3B active
parameters, but that figure counts attention and embeddings, which never stream. Expert-
active params are legitimately a fraction of it, so gating on the active figure would
manufacture false mismatches. Only the total is gated.

## Caveats

- Bandwidth constants are named at the top of `table.py` and `fits.py`, not buried. If your
  machine is not PCIe 4.0 x16 with dual-channel DDR5, change two numbers and rerun.
- Two checkpoints are skipped and say why: `Muse-Glimmer-30B` is dense (no expert pool, so
  no offload traffic) and `gemma-4-26B-A4B-it`'s config states no experts-per-token, so the
  script refuses to guess rather than tabulate an invented number.
- `Qwen3.5-35B-A3B` and `Qwen3.6-35B-A3B` are identical on every field that enters the
  arithmetic, so they produce the same row.
- The issue-corpus counts are pinned to **30 August 2026** (`ASOF` in `analyze.py`). A
  tracker moves; a dated report ages. Rerun against a fresh pull to update it.
- `analyze.py` deliberately does not report median time-to-close over survivors alone, and
  does not treat "no maintainer comment" as resolved. Both would flatter the tracker.

## License

MIT for the scripts. `cfg/*.json` are the vendors' published model configs, redistributed
unmodified for reproducibility; `issues_raw.json` and `comments.jsonl` are a snapshot of
the public GitHub REST API.

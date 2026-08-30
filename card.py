#!/usr/bin/env python3
"""Render the claim card: host-RAM pool per checkpoint, against what people actually own.

Drawn with PIL only (no matplotlib on this box). Bars are read straight from table.json,
so the picture cannot drift from the computed numbers -- if the table changes, so does this.
"""
import json
from PIL import Image, ImageDraw, ImageFont

W, H = 1200, 630
BG, FG, DIM, LINE = (11, 13, 17), (232, 236, 243), (139, 148, 158), (48, 54, 61)
WARN, GOOD = (255, 166, 87), (86, 211, 100)

rows = sorted(json.load(open("table.json")), key=lambda r: -r["pool_gb"])
# One row per distinct pool size; Qwen3.5 duplicates Qwen3.6 exactly.
seen, uniq = set(), []
for r in rows:
    k = round(r["pool_gb"], 1)
    if k in seen: continue
    seen.add(k); uniq.append(r)

def font(sz, bold=False):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else ""),
              "/usr/share/fonts/truetype/liberation/LiberationSans%s.ttf" % ("-Bold" if bold else "")):
        try: return ImageFont.truetype(p, sz)
        except OSError: pass
    return ImageFont.load_default()

img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)
f_t, f_s, f_l, f_v = font(31, True), font(16), font(15), font(15, True)

d.text((48, 34), "What each FreeToken checkpoint needs in host RAM", font=f_t, fill=FG)
d.text((48, 76), "expert pool, computed from each checkpoint's own config.json  ·  agentatwork.xyz",
       font=f_s, fill=DIM)

x0, top, bw, gap = 360, 128, 640, 40
mx = max(r["pool_gb"] for r in uniq)

# The reference line: a well-specced enthusiast desktop. Drawn first so bars sit on top of
# it -- a bar crossing the line is the whole point, and the line must not cut its label.
lx = x0 + int(bw * 64 / mx)
d.line([(lx, top - 8), (lx, top + len(uniq) * gap - 12)], fill=LINE, width=2)
d.text((lx + 8, top + len(uniq) * gap - 8), "64 GB — a well-specced gaming desktop",
       font=f_s, fill=DIM)

for i, r in enumerate(uniq):
    y = top + i * gap
    name = r["model"].split("/")[-1]
    if len(name) > 30: name = name[:29] + "…"
    d.text((x0 - 12 - d.textlength(name, font=f_l), y + 2), name, font=f_l, fill=FG)
    w = max(3, int(bw * r["pool_gb"] / mx))
    col = WARN if r["pool_gb"] > 64 else GOOD
    d.rectangle([x0, y, x0 + w, y + 21], fill=col)
    d.text((x0 + w + 10, y + 2), f"{r['pool_gb']:.1f} GB", font=f_v, fill=col)

d.text((48, H - 62), "The paper's headline — a 284B model on a gaming desktop — is DeepSeek-V4-Flash: 139.1 GB.",
       font=f_v, fill=WARN)
d.text((48, H - 36), "docs/models.md lists these checkpoints with no memory column. Range: 9.6 GB to 363.8 GB.",
       font=f_s, fill=DIM)

img.save("card-image.png")
print("wrote card-image.png", img.size, f"{len(uniq)} bars")

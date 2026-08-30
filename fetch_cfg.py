#!/usr/bin/env python3
"""Re-fetch every config.json in cfg/ from the Hugging Face Hub.

cfg/ is committed so the rest of the repo runs offline from a fresh clone, but the
committed copies are only a snapshot taken 30 August 2026. Run this to refresh them
against whatever the vendors publish today, then rerun table.py -- if a number in the
writeup has moved, this is what shows it.

The model list is cfg/list.json: every checkpoint named in FreeToken's docs/models.md.
"""
import json, os, urllib.request

os.makedirs("cfg", exist_ok=True)
for name in json.load(open("cfg/list.json")):
    url = f"https://huggingface.co/{name}/resolve/main/config.json"
    out = "cfg/" + name.replace("/", "_") + ".json"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            body = r.read()
        json.loads(body)                      # refuse to write an HTML error page
        open(out, "wb").write(body)
        print(f"ok    {name}  ({len(body)} B)")
    except Exception as e:
        print(f"FAIL  {name}: {e}   (kept the committed snapshot)")

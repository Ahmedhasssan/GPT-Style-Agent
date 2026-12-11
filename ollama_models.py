#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# ///
"""
Pick and download every model in Ollama's "local" category (ollama.com/search?c=local)
that fits this Mac's memory, one tag per model.

Tag choice per model: the default `latest` tag if it fits the budget, otherwise the
largest tag that does (largest = least compressed = best quality). bf16 tags are only
used when nothing else fits.

  uv run ollama_models.py                 # plan only: table + total download size
  uv run ollama_models.py --pull          # download everything in the plan
  uv run ollama_models.py --max-gb 24     # stricter budget
  uv run ollama_models.py --skip embeddinggemma-2 lfm3-audio

Budget default: 75% of RAM (the macOS GPU memory limit) minus 6 GB of headroom for the
KV cache and the OS -> about 30 GB on a 48 GB Mac. Ollama itself must be running.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLLAMA_API = "http://localhost:11434"
SEARCH = "https://ollama.com/search?c=local&page={}"
TAGS = "https://ollama.com/library/{}/tags"

# "qwen3.8:27b-q8_0 MLX 8f5fb6b71ea0 • 30GB • 256K context window • Text, Image input • 2 months ago"
TAG_RE = re.compile(
    r"(?P<name>[\w.\-]+:[\w.\-]+)\s+(?:latest\s+)?(?P<mlx>MLX\s+)?(?P<digest>[0-9a-f]{12})\s+•\s+"
    r"(?P<size>[\d.]+)(?P<unit>[KMGT]B)\s+•\s+(?P<ctx>\S+) context window\s+•\s+(?P<inputs>[^•]+?) input"
)
UNIT = {"KB": 1e-6, "MB": 1e-3, "GB": 1.0, "TB": 1e3}


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "ollama-models-script"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf-8", "replace")


def local_models() -> list[str]:
    names = []
    for page in range(1, 50):  # the page repeats once the list is exhausted
        new = sorted(set(re.findall(r'href="/library/([^"/?#]+)"', fetch(SEARCH.format(page)))))
        if not new or set(new) <= set(names):
            break
        names += [n for n in new if n not in names]
    return names


def model_tags(model: str) -> list[dict]:
    text = re.sub(r"<[^>]+>", " ", fetch(TAGS.format(model)))
    text = re.sub(r"\s+", " ", html.unescape(text))
    tags = {}
    for m in TAG_RE.finditer(text):
        name = m["name"]
        if not name.startswith(model + ":") or name in tags:
            continue
        tags[name] = dict(tag=name, digest=m["digest"], mlx=bool(m["mlx"]),
                          gb=round(float(m["size"]) * UNIT[m["unit"]], 2),
                          context=m["ctx"], inputs=m["inputs"].strip())
    return list(tags.values())


def choose(tags: list[dict], model: str, budget: float) -> dict | None:
    latest = next((t for t in tags if t["tag"] == f"{model}:latest"), None)
    if latest and latest["gb"] <= budget:
        return latest
    fits = [t for t in tags if t["gb"] <= budget]
    non_bf16 = [t for t in fits if "bf16" not in t["tag"] and "fp16" not in t["tag"]]
    pool = non_bf16 or fits
    return max(pool, key=lambda t: (t["gb"], t["tag"] == f"{model}:latest")) if pool else None


def installed() -> dict[str, float]:
    try:
        with urllib.request.urlopen(f"{OLLAMA_API}/api/tags", timeout=5) as r:
            return {m["name"]: m["size"] / 1e9 for m in json.load(r)["models"]}
    except OSError:
        sys.exit(f"Ollama is not reachable at {OLLAMA_API}. Start the Ollama app first.")


def default_budget() -> float:
    mem_gb = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 1e9
    return round(mem_gb * 0.75 - 6, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-gb", type=float, default=default_budget(), help="max model size to download (GB)")
    ap.add_argument("--skip", nargs="*", default=[], help="model names to leave out")
    ap.add_argument("--pull", action="store_true", help="download the plan (otherwise just show it)")
    a = ap.parse_args()

    have = installed()
    print(f"Budget: models up to {a.max_gb:.0f} GB. Reading ollama.com ...", file=sys.stderr)
    names = [n for n in local_models() if n not in a.skip]

    plan, too_big = [], []
    for n in names:
        tags = model_tags(n)
        pick = choose(tags, n, a.max_gb)
        if pick:
            pick["installed"] = pick["tag"] in have or (pick["tag"].endswith(":latest") and n in have)
            plan.append(pick)
        else:
            too_big.append((n, min((t["gb"] for t in tags), default=None)))

    w = max(len(p["tag"]) for p in plan) if plan else 20
    print(f"\n{'model:tag':<{w}}  {'size':>7}  {'ctx':>5}  engine  input                    status")
    for p in sorted(plan, key=lambda p: p["gb"]):
        status = "installed" if p["installed"] else "to download"
        print(f"{p['tag']:<{w}}  {p['gb']:>5.1f}GB  {p['context']:>5}  {'MLX' if p['mlx'] else 'GGUF':<6}  "
              f"{p['inputs'][:23]:<23}  {status}")
    todo = [p for p in plan if not p["installed"]]
    print(f"\n{len(plan)} models fit; {len(todo)} to download, {sum(p['gb'] for p in todo):.0f} GB total.")
    if too_big:
        print("Too big for the budget (smallest tag shown): "
              + ", ".join(f"{n} ({gb:.0f} GB)" if gb else f"{n} (cloud only)" for n, gb in too_big))
    oversized = {k: v for k, v in have.items() if v > a.max_gb}
    if oversized:
        print("Already installed but larger than the budget (will be very slow or fail to load): "
              + ", ".join(f"{k} ({v:.0f} GB)" for k, v in oversized.items())
              + "\n  free the space with: ollama rm <name>")
    (HERE / "models_plan.json").write_text(json.dumps(plan, indent=2))

    if not a.pull:
        print("\nPlan only. Run again with --pull to download.")
        return
    for i, p in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] ollama pull {p['tag']}  ({p['gb']:.1f} GB)", flush=True)
        if subprocess.run(["ollama", "pull", p["tag"]]).returncode != 0:
            print(f"   !! {p['tag']} failed, continuing", file=sys.stderr)
    print("\nDone. The models now appear in Open WebUI's model picker (http://localhost:3000).")


if __name__ == "__main__":
    main()

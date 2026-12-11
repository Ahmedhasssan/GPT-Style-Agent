#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# ///
"""
Test the local models on reasoning, instruction following, coding and agentic tool use,
then rank them so you can keep the best ones for building an agent.

  uv run bench/run.py --list                 # which models can be tested, and why others can't
  uv run bench/run.py --quick                # every chat model, 1 instance per task (27 tasks)
  uv run bench/run.py                        # full run: 2 instances per task (54 tasks)
  uv run bench/run.py --models flint qwen3.8:latest
  uv run bench/run.py --models mlx:mlx-community/Qwen3-14B-4bit   # MLX model (./mlx_server.sh start)
  uv run bench/run.py --report               # leaderboard from saved results only
  uv run bench/tasks.py --selftest           # check the graders against perfect answers

Results are saved per task in bench/results/results.jsonl, so an interrupted run resumes
where it stopped. --seed gives a fresh set of puzzles. Coding answers are executed locally
(in a temp dir, with a 20 s timeout).

Score = 35% agent + 30% reasoning + 20% coding + 15% instructions.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from chart import write_chart
from tasks import GENERATORS, Task, build_tasks

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "results.jsonl"
LEADERBOARD = HERE / "results" / "leaderboard.md"
CHART = HERE / "results" / "leaderboard.html"
OLLAMA = "http://localhost:11434"
MLX = "http://localhost:8081"
WEIGHTS = {"agent": 0.35, "reasoning": 0.30, "coding": 0.20, "instructions": 0.15}
MAX_STEPS = 15
AGENT_SYSTEM = ("You are an autonomous agent with access to tools. Complete the user's task end to end by calling "
                "the tools; do not ask the user for confirmation or more information. When the task is done, reply "
                "with a one-line summary.")


def post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}") from None


def get(url: str, timeout: float = 10) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def visible(text: str | None) -> str:
    """The reply without any <think> section left in the content."""
    text = text or ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.split("<think>")[0].strip()


def args_dict(x) -> dict:
    if isinstance(x, dict):
        return x
    try:
        d = json.loads(x or "{}")
    except (TypeError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


@dataclass
class Reply:
    text: str
    calls: list[tuple[str, str, dict]]  # (call id, tool name, arguments)
    message: dict  # the assistant message to append to the history
    tokens: int
    truncated: bool


class Ollama:
    def __init__(self, model: str, caps: list[str], a):
        self.model, self.a = model, a
        self.think = False if a.no_think and "thinking" in caps else None

    def chat(self, messages, tools=None) -> Reply:
        body = {"model": self.model, "messages": messages, "stream": False, "keep_alive": "15m",
                "options": {"num_ctx": self.a.ctx, "num_predict": self.a.max_tokens, "seed": self.a.seed}}
        if tools:
            body["tools"] = tools
        if self.think is not None:
            body["think"] = self.think
        r = post(f"{OLLAMA}/api/chat", body, self.a.timeout)
        m = r.get("message", {})
        raw = m.get("tool_calls") or []
        calls = [(f"call_{i}", c["function"]["name"], args_dict(c["function"].get("arguments")))
                 for i, c in enumerate(raw)]
        msg = {"role": "assistant", "content": m.get("content", "")}
        if raw:
            msg["tool_calls"] = raw
        return Reply(visible(m.get("content")), calls, msg, r.get("eval_count", 0), r.get("done_reason") == "length")

    def tool_message(self, call_id, name, result):
        return {"role": "tool", "tool_name": name, "content": result}

    def unload(self):
        try:
            post(f"{OLLAMA}/api/generate", {"model": self.model, "keep_alive": 0}, 60)
        except (OSError, RuntimeError):
            pass


class OpenAICompat:
    """The MLX server (mlx_lm.server) speaks the OpenAI chat API."""

    def __init__(self, model: str, a):
        self.model, self.a = model, a

    def chat(self, messages, tools=None) -> Reply:
        body = {"model": self.model, "messages": messages, "max_tokens": self.a.max_tokens, "seed": self.a.seed}
        if tools:
            body["tools"] = tools
        r = post(f"{MLX}/v1/chat/completions", body, self.a.timeout)
        choice = r["choices"][0]
        m = choice["message"]
        content = m.get("content") or ""
        raw = m.get("tool_calls") or []
        calls = [(c.get("id") or f"call_{i}", c["function"]["name"], args_dict(c["function"].get("arguments")))
                 for i, c in enumerate(raw)]
        if tools and not calls:  # chat templates that leave Qwen/Hermes-style tool calls in the text
            found = []
            for blob in re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", visible(content), re.S):
                try:
                    found.append(json.loads(blob))
                except ValueError:
                    pass
            calls = [(f"call_{i}", d.get("name", ""), args_dict(d.get("arguments"))) for i, d in enumerate(found)]
        msg = {"role": "assistant", "content": content}
        if raw:
            msg["tool_calls"] = raw
        return Reply(visible(content), calls, msg, r.get("usage", {}).get("completion_tokens", 0),
                     choice.get("finish_reason") == "length")

    def tool_message(self, call_id, name, result):
        return {"role": "tool", "tool_call_id": call_id, "name": name, "content": result}

    def unload(self):
        pass


def run_task(client, task: Task) -> tuple[float, str, int, bool]:
    if task.env is None:
        r = client.chat([{"role": "user", "content": task.prompt}])
        return task.grade(r.text), r.text, r.tokens, r.truncated
    env = task.env()
    messages = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": task.prompt}]
    tokens, log = 0, []
    for _ in range(MAX_STEPS):
        r = client.chat(messages, env.tools)
        tokens += r.tokens
        messages.append(r.message)
        if not r.calls:
            log.append(f"final: {r.text}")
            return env.score(r.text), "\n".join(log), tokens, r.truncated
        for call_id, name, args in r.calls:
            out = env.call(name, args)
            log.append(f"{name}({json.dumps(args)}) -> {out[:200]}")
            messages.append(client.tool_message(call_id, name, out))
    log.append("stopped: step limit")
    return env.score(""), "\n".join(log), tokens, False


def ollama_models() -> tuple[list, list]:
    try:
        tags = get(f"{OLLAMA}/api/tags")["models"]
    except OSError:
        print("Ollama is not reachable; start the Ollama app.", file=sys.stderr)
        return [], []
    chat, other = [], []
    for m in sorted(tags, key=lambda m: m["size"]):
        caps = post(f"{OLLAMA}/api/show", {"model": m["name"]}, 30).get("capabilities", [])
        (chat if "completion" in caps else other).append((m["name"], m["size"] / 1e9, caps))
    return chat, other


def mlx_models() -> list[str]:
    try:
        return [m["id"] for m in get(f"{MLX}/v1/models", 3)["data"]]
    except OSError:
        return []


def load_results() -> dict:
    done = {}
    if RESULTS.exists():
        for line in RESULTS.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["model"], r["task"], r["seed"])] = r
    return done


def report(tasks: list[Task], a) -> None:
    want = {t.id for t in tasks}
    by_model: dict[str, list] = {}
    for r in load_results().values():
        if r["seed"] == a.seed and r["task"] in want:
            by_model.setdefault(r["model"], []).append(r)
    if not by_model:
        print("No results yet.")
        return
    rows = []
    for model, rs in by_model.items():
        means = {c: sum(x) / len(x) for c in WEIGHTS if (x := [r["score"] for r in rs if r["category"] == c])}
        overall = sum(WEIGHTS[c] * v for c, v in means.items()) / sum(WEIGHTS[c] for c in means)
        secs = sum(r["seconds"] for r in rs)
        keep = len(rs) == len(want) and overall >= a.keep and means.get("agent", 0) >= a.keep_agent
        rows.append(dict(model=model, overall=overall, **means, secs=secs / len(rs),
                         tps=sum(r["tokens"] for r in rs) / max(secs, 1e-9),
                         errors=sum(bool(r["error"]) for r in rs), done=f"{len(rs)}/{len(want)}",
                         verdict="KEEP" if keep else ("partial" if len(rs) < len(want) else "drop")))
    rows.sort(key=lambda r: -r["overall"])
    pct = lambda v: "-" if v is None else f"{100 * v:.0f}"
    head = ["model", "overall", "agent", "reasoning", "coding", "instructions", "s/task", "tok/s", "errors", "tasks", "verdict"]
    table = [[r["model"], pct(r["overall"]), *(pct(r.get(c)) for c in WEIGHTS), f"{r['secs']:.0f}",
              f"{r['tps']:.0f}", str(r["errors"]), r["done"], r["verdict"]] for r in rows]
    widths = [max(len(h), *(len(row[i]) for row in table)) for i, h in enumerate(head)]
    print("\n" + "  ".join(h.ljust(w) for h, w in zip(head, widths)))
    for row in table:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)))
    print(f"\nKEEP = all tasks done, overall >= {a.keep:.0%} and agent >= {a.keep_agent:.0%} (change with --keep / --keep-agent).")
    LEADERBOARD.parent.mkdir(exist_ok=True)
    LEADERBOARD.write_text(f"# Leaderboard (seed {a.seed})\n\nScores in %. Overall = "
                           + " + ".join(f"{w:.0%} {c}" for c, w in WEIGHTS.items()) + ".\n\n"
                           + "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
                           + "".join("| " + " | ".join(row) + " |\n" for row in table))
    print(f"Saved {LEADERBOARD.relative_to(HERE.parent)}")

    names = list(dict.fromkeys(t.id.split("#")[0] for t in tasks))
    per_model = []
    for r in rows:
        cells = {}
        for name in names:
            rs = [x for x in by_model[r["model"]] if x["task"].split("#")[0] == name]
            if rs:
                cells[name] = dict(score=sum(x["score"] for x in rs) / len(rs), secs=sum(x["seconds"] for x in rs) / len(rs),
                                   n=len(rs), errors=sum(bool(x["error"]) for x in rs),
                                   truncated=sum(bool(x["truncated"]) for x in rs))
        per_model.append(dict(model=r["model"], overall=r["overall"], cats={c: r.get(c) for c in WEIGHTS},
                              secs=r["secs"], tps=r["tps"], errors=r["errors"], done=r["done"],
                              ran=len(by_model[r["model"]]), verdict=r["verdict"], tasks=cells))
    category = {t.id.split("#")[0]: t.category for t in tasks}
    write_chart(CHART, per_model, [{"name": n, "category": category[n]} for n in names],
                dict(seed=a.seed, weights=WEIGHTS, keep=a.keep, keep_agent=a.keep_agent, tasks_per_model=len(want),
                     running=any(r["verdict"] == "partial" for r in rows)))
    print(f"Saved {CHART.relative_to(HERE.parent)}  (open it in a browser: open {CHART.relative_to(HERE.parent)})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", help="Ollama names, or mlx:<id> for MLX server models (default: all Ollama chat models)")
    ap.add_argument("--mlx", action="store_true", help="also test every model the MLX server offers")
    ap.add_argument("--list", action="store_true", help="show testable models and exit")
    ap.add_argument("--report", action="store_true", help="only print the leaderboard from saved results")
    ap.add_argument("--quick", action="store_true", help="1 instance per task instead of --instances")
    ap.add_argument("--instances", type=int, default=2, help="generated variants per task (default 2)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--categories", nargs="*", choices=list(GENERATORS))
    ap.add_argument("--ctx", type=int, default=16384, help="context length for Ollama models")
    ap.add_argument("--max-tokens", type=int, default=8192, help="max tokens per reply, thinking included")
    ap.add_argument("--timeout", type=float, default=900, help="seconds per model reply")
    ap.add_argument("--no-think", action="store_true", help="turn thinking off (saved as a separate model entry)")
    ap.add_argument("--rerun", action="store_true", help="ignore saved results for the selected models")
    ap.add_argument("--keep", type=float, default=0.70)
    ap.add_argument("--keep-agent", type=float, default=0.60)
    a = ap.parse_args()

    tasks = build_tasks(a.seed, 1 if a.quick else a.instances, a.categories)
    if a.report:
        report(tasks, a)
        return

    chat, other = ollama_models()
    if a.list:
        print("Testable Ollama models (smallest first):")
        for name, gb, caps in chat:
            print(f"  {name:<34} {gb:5.1f} GB  {', '.join(c for c in caps if c != 'completion')}")
        print("Not chat models, skipped:")
        for name, gb, caps in other:
            print(f"  {name:<34} {gb:5.1f} GB  {', '.join(caps)}")
        mlx = mlx_models()
        print("MLX server models (use --mlx or --models mlx:<id>):" if mlx else "MLX server not running.")
        for m in mlx:
            print(f"  mlx:{m}")
        return

    caps_of = {n: c for n, _, c in chat}
    selected = []
    for name in a.models or [n for n, _, _ in chat]:
        if name.startswith("mlx:"):
            selected.append((name, OpenAICompat(name[4:], a)))
            continue
        full = name if name in caps_of else f"{name}:latest"
        if full in caps_of:
            selected.append((full, Ollama(full, caps_of[full], a)))
        else:
            print(f"skipping {name}: not an installed chat model (see --list)", file=sys.stderr)
    if a.mlx and not a.models:
        selected += [(f"mlx:{m}", OpenAICompat(m, a)) for m in mlx_models()]

    done = load_results()
    RESULTS.parent.mkdir(exist_ok=True)
    for name, client in selected:
        key = name + (" [no-think]" if a.no_think else "")
        todo = [t for t in tasks if a.rerun or (key, t.id, a.seed) not in done]
        print(f"\n=== {key}: {len(todo)} of {len(tasks)} tasks to run", flush=True)
        failures = 0
        for i, t in enumerate(todo, 1):
            t0 = time.time()
            try:
                score, out, tokens, truncated = run_task(client, t)
                err, failures = "", 0
            except Exception as e:  # timeouts, server errors: score 0, keep going
                score, out, tokens, truncated, err = 0.0, "", 0, False, f"{type(e).__name__}: {e}"[:300]
                failures += 1
            rec = dict(model=key, task=t.id, category=t.category, seed=a.seed, score=round(score, 3),
                       seconds=round(time.time() - t0, 1), tokens=tokens, truncated=truncated, error=err,
                       output=out[-3000:])
            with RESULTS.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            note = " (hit max tokens)" if truncated else f" ERROR {err[:80]}" if err else ""
            print(f"  [{i}/{len(todo)}] {t.id:<18} {score:4.2f}  {rec['seconds']:6.1f}s{note}", flush=True)
            if failures >= 3:
                print("  3 errors in a row, moving to the next model", flush=True)
                break
        client.unload()
    report(tasks, a)


if __name__ == "__main__":
    main()

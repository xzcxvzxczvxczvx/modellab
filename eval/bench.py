#!/usr/bin/env python3
"""bench.py — the modellab BLACKBOX TEST. Score any model on coding problems and report quality vs
speed, so we can compare a small/distilled student against the big models on the SAME slice.

Pluggable model RUNNER (OpenRouter API now; local HF / llama.cpp drop in later). Loads problems
(HumanEval via HF datasets-server, or our own held-out JSONL), generates a solution, EXECUTES it
against the tests, and reports pass@1 + tokens/sec.

  # score an open model via OpenRouter (key from the vault as OPENROUTER_API_KEY)
  python bench.py --model qwen/qwen-2.5-coder-32b-instruct --set humaneval --n 20
  python bench.py --model moonshotai/kimi-k2 --set humaneval --n 20
  python bench.py --model deepseek/deepseek-chat --set ours     # our held-out set (ours.jsonl)

Results append to eval/leaderboard.jsonl (one row per run: model, pass@1, tok/s, n).
stdlib + urllib only (no heavy deps) for the API path.
"""
import argparse, json, os, re, subprocess, sys, tempfile, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
LEADER = os.path.join(HERE, "leaderboard.jsonl")
OURS = os.path.join(HERE, "ours.jsonl")     # our own held-out tasks (the slice that matters)


# ---------- model runners (pluggable) ----------
def run_openrouter(model, prompt, max_tokens=1024):
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("set OPENROUTER_API_KEY (via the SOPS vault) to use the API runner")
    body = json.dumps({"model": model, "max_tokens": max_tokens,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body,
                                 headers={"Authorization": f"Bearer {key}",
                                          "Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=120).read())
    return r["choices"][0]["message"]["content"], r.get("usage", {})

# local HF / llama.cpp runners plug in here with the same signature (model, prompt) -> (text, usage)
RUNNERS = {"openrouter": run_openrouter}


# ---------- problem sets ----------
def load_humaneval(n):
    base = "https://datasets-server.huggingface.co/rows?dataset=openai%2Fopenai_humaneval&config=openai_humaneval&split=test"
    out = []
    off = 0
    while len(out) < n:
        u = f"{base}&offset={off}&length=100"
        d = json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "modellab"}), timeout=40).read())
        rows = d.get("rows", [])
        if not rows:
            break
        for r in rows:
            row = r["row"]
            out.append({"id": row["task_id"], "prompt": row["prompt"],
                        "test": row["test"], "entry": row["entry_point"]})
        off += len(rows)
    return out[:n]


def load_ours(n):
    if not os.path.exists(OURS):
        print(f"(no {OURS} — create our held-out set: JSONL of "
              '{"id","prompt","test","entry"})'); return []
    out = [json.loads(l) for l in open(OURS, encoding="utf-8") if l.strip()]
    return out[:n]


SETS = {"humaneval": load_humaneval, "ours": load_ours}


# ---------- execute a generated solution against its tests (HumanEval protocol) ----------
def extract_code(text):
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    return m.group(1) if m else text


def passes(problem, completion):
    code = extract_code(completion)
    # HumanEval: prompt (signature+docstring) + completion + test harness + call check(entry)
    prog = f"{code}\n\n{problem['test']}\n\ncheck({problem['entry']})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(prog); path = f.name
    try:
        r = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=15)
        return r.returncode == 0
    except Exception:
        return False
    finally:
        try: os.remove(path)
        except OSError: pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model id (e.g. qwen/qwen-2.5-coder-32b-instruct)")
    ap.add_argument("--runner", default="openrouter", choices=list(RUNNERS))
    ap.add_argument("--set", default="humaneval", choices=list(SETS))
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    probs = SETS[a.set](a.n)
    if not probs:
        return
    run = RUNNERS[a.runner]
    ok = 0; toks = 0; t0 = time.time()
    for i, p in enumerate(probs, 1):
        prompt = ("Complete this Python function. Return ONLY the full function in a ```python block.\n\n"
                  + p["prompt"])
        try:
            text, usage = run(a.model, prompt)
        except Exception as e:
            print(f"  [{i}/{len(probs)}] {p['id']}: RUN ERROR {e}"); continue
        toks += usage.get("completion_tokens", 0)
        good = passes(p, text)
        ok += good
        print(f"  [{i}/{len(probs)}] {p['id']}: {'PASS' if good else 'fail'}")
    dt = time.time() - t0
    p1 = round(100 * ok / len(probs), 1)
    tps = round(toks / dt, 1) if dt else 0
    row = {"model": a.model, "set": a.set, "n": len(probs), "pass@1": p1,
           "tok_per_s": tps, "completion_tokens": toks}
    with open(LEADER, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(f"\n=== {a.model} on {a.set} (n={len(probs)}) ===")
    print(f"pass@1: {p1}%   ·   {tps} tok/s   ·   logged -> leaderboard.jsonl")


if __name__ == "__main__":
    main()

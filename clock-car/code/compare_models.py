#!/usr/bin/env python3
r"""
Compare LLMs for the clock car, offline on the laptop. The car is not needed.

For each model: start llama-server, run the 14 time questions and 12 skill-routing tests from test_llm.py,
score every answer twice (what the MODEL got right on its own, and what the SYSTEM got right after the
Python checks), then stop it and go to the next model.

Run (PowerShell, in clockcar-laptop, with start.bat / any other llama-server closed):
    python compare_models.py
Takes about 5-15 minutes per model on a laptop. Writes compare_results.csv and compare_chart.png.

Board time is estimated: (this model's laptop time) x (0.8B board time / 0.8B laptop time).
Only the 0.8B was actually measured on the UNO Q (BOARD_08B_S below).
"""
import csv
import os
import statistics
import subprocess
import time

import requests

import clock_main as cm
import test_llm as tl

# ======================= settings =======================
LLAMA_EXE = r"C:\llama\llama-server.exe"
MODELS = [   # (name for the table, path to the .gguf)
    ("Qwen3.5-0.8B Q4_0", r"C:\llama\Qwen3.5-0.8B-Q4_0.gguf"),
    ("Qwen3.5-2B Q4_K_M", r"C:\llama\Qwen3.5-2B-Q4_K_M.gguf"),
    ("Llama-3.2-1B Q4_K_M", r"C:\llama\Llama-3.2-1B-Instruct-Q4_K_M.gguf"),
]
PORT = 9998                    # not 9999, so it can't clash with the clock car's own LLM
BOARD_08B_S = 31.0             # measured on the UNO Q: seconds per answer for the 0.8B (test_llm.py)
# ========================================================

HERE = os.path.dirname(os.path.abspath(__file__))
cm.LLM_URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
cm.DRY_RUN = True


def healthy():
    try:
        return requests.get(f"http://127.0.0.1:{PORT}/health", timeout=2).ok
    except Exception:
        return False


def raw_time(out):
    """The time the MODEL meant, with no Python checks: anchor +/- amount exactly as it wrote them."""
    if out.get("skill") == "turn_to":
        return cm.clock_label(int(out["hour"]), int(out["minute"]))
    if out.get("skill") != "time_question":
        return None
    span = 0 if out["direction"] == "at" else int(out["hours"]) * 60 + int(out["minutes"])
    sign = -1 if out["direction"] == "before" else 1
    total = ((int(out["anchor_hour"]) % 12) * 60 + int(out["anchor_minute"]) + sign * span) % 720
    return cm.clock_label(total // 60 or 12, total % 60)


def run_model(name, path):
    print(f"\n===== {name} =====")
    if not os.path.exists(path):
        print(f"  missing {path}, skipping")
        return None
    log = open(os.path.join(HERE, f"compare_{name.split()[0]}.log"), "w")
    proc = subprocess.Popen([LLAMA_EXE, "-m", path, "--port", str(PORT), "-c", "4096", "-np", "1"],
                            stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        for _ in range(120):
            if healthy():
                break
            time.sleep(1)
        else:
            print("  server didn't start, see the compare_*.log file")
            return None
        t0 = time.time()
        cm.call_llm("When should I wake up for my 9 am meeting?")      # first read of the prompt, not scored
        warm = time.time() - t0
        print(f"  warm-up (reads the whole prompt once): {warm:.0f} s")

        res = {"model": name, "size_mb": round(os.path.getsize(path) / 1e6), "warm_s": round(warm)}
        secs, gen = [], []
        t_raw = t_full = s_raw = s_full = 0
        for q, lo, hi in tl.TESTS:
            t1 = time.time()
            try:
                out = cm.call_llm(q)
                plan = cm.ask_brain(q, out)
                raw = raw_time(out)
                full = cm.clock_label(plan["h"], plan["m"]) if plan["skill"] == "move" else None
            except Exception as e:
                out, raw, full = {}, None, None
                print("  error:", e)
            secs.append(time.time() - t1)
            gen.append(cm.LAST["timings"].get("predicted_per_second", 0))
            r_ok, f_ok = raw is not None and tl.in_range(raw, lo, hi), full is not None and tl.in_range(full, lo, hi)
            t_raw += r_ok
            t_full += f_ok
            print(f"  {'✓' if r_ok else '✗'}{'✓' if f_ok else '✗'} model {raw or '-':>5}  system {full or '-':>5}  {q}")
        for q, want in tl.SKILL_TESTS:
            t1 = time.time()
            try:
                out = cm.call_llm(q)
                raw = {"time_question": "move", "turn_to": "move"}.get(out.get("skill"), out.get("skill"))
                full = cm.ask_brain(q, out)["skill"]
            except Exception as e:
                raw = full = "error"
                print("  error:", e)
            secs.append(time.time() - t1)
            gen.append(cm.LAST["timings"].get("predicted_per_second", 0))
            s_raw += raw == want
            s_full += full == want
            print(f"  {'✓' if raw == want else '✗'}{'✓' if full == want else '✗'} {full:>9} (want {want})  {q}")
        res.update(time_model=t_raw, time_system=t_full, skill_model=s_raw, skill_system=s_full,
                   n_time=len(tl.TESTS), n_skill=len(tl.SKILL_TESTS),
                   laptop_s=round(statistics.median(secs), 1),
                   laptop_tok_s=round(statistics.median([g for g in gen if g] or [0]), 1))
        print(f"  time questions: model {t_raw}/{len(tl.TESTS)}, system {t_full}/{len(tl.TESTS)}   "
              f"skills: model {s_raw}/{len(tl.SKILL_TESTS)}, system {s_full}/{len(tl.SKILL_TESTS)}   "
              f"{res['laptop_s']} s per answer on the laptop")
        return res
    finally:
        proc.terminate()
        proc.wait(timeout=20)
        time.sleep(2)


def chart(rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(pip install matplotlib for compare_chart.png)")
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for r in rows:
        n = r["n_time"] + r["n_skill"]
        acc_sys = 100 * (r["time_system"] + r["skill_system"]) / n
        acc_mod = 100 * (r["time_model"] + r["skill_model"]) / n
        ax.plot([r["board_s"], r["board_s"]], [acc_mod, acc_sys], color="#999", lw=1, zorder=1)
        ax.scatter([r["board_s"]], [acc_mod], s=60, facecolors="white", edgecolors="#2456c8", zorder=2)
        ax.scatter([r["board_s"]], [acc_sys], s=60, color="#2456c8", zorder=3)
        ax.annotate(r["model"], (r["board_s"], acc_sys), xytext=(8, 4), textcoords="offset points", fontsize=9)
    ax.set_xlabel("seconds per answer on the UNO Q (0.8B measured, others estimated)")
    ax.set_ylabel("% of 26 tests right")
    ax.set_title("Hollow = model alone, filled = after the Python checks")
    ax.set_ylim(0, 105)
    xs = [r["board_s"] for r in rows]
    ax.set_xlim(min(xs) * 0.8, max(xs) * 1.35)          # room for the labels on the right
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "compare_chart.png"), dpi=160)


def main():
    rows = [r for r in (run_model(n, p) for n, p in MODELS) if r]
    if not rows:
        return
    base = next((r["laptop_s"] for r in rows if "0.8B" in r["model"]), None)
    for r in rows:
        r["board_s"] = round(r["laptop_s"] * BOARD_08B_S / base) if base else None
    keys = ["model", "size_mb", "time_model", "time_system", "skill_model", "skill_system",
            "laptop_s", "board_s", "laptop_tok_s", "warm_s", "n_time", "n_skill"]
    with open(os.path.join(HERE, "compare_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("\n| Model | Size | Time Qs: model / system | Skills: model / system | s/answer laptop | s/answer board (est.) |")
    print("| --- | --- | --- | --- | --- | --- |")
    for r in rows:
        print(f"| {r['model']} | {r['size_mb']} MB | {r['time_model']}/{r['n_time']} / {r['time_system']}/{r['n_time']} "
              f"| {r['skill_model']}/{r['n_skill']} / {r['skill_system']}/{r['n_skill']} | {r['laptop_s']} | {r['board_s']} |")
    chart(rows)
    print("\nsaved compare_results.csv" + (" and compare_chart.png" if os.path.exists(os.path.join(HERE, "compare_chart.png")) else ""))


if __name__ == "__main__":
    main()

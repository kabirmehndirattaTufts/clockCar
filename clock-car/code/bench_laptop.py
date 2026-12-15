#!/usr/bin/env python3
"""Fill in the laptop column of the "UNO Q vs laptop" table: same LLM, same prompt, same card network.

Run in PowerShell, in clockcar-laptop (close start.bat / any other llama-server first):
    python bench_laptop.py

Needs in this folder: clock_main.py, detect.py, cards.onnx, cards_labels.json
(data\\cards\\card_meta.json is optional; without it the card size comes from cards_labels.json).
Takes about a minute. Prints one table you can paste back.
"""
import os
import statistics
import subprocess
import time

import numpy as np
import requests

import clock_main as cm

LLAMA_EXE = r"C:\llama\llama-server.exe"
MODEL = r"C:\llama\Qwen3.5-0.8B-Q4_0.gguf"          # the same file the UNO Q runs
PORT = 9998
QUESTIONS = ["When should I wake up for my 9 am meeting?",
             "When should I eat dinner?",
             "I have a 2 pm exam and want to study for 3 hours before. When should I start?"]
HERE = os.path.dirname(os.path.abspath(__file__))
cm.LLM_URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
cm.DRY_RUN = True


def healthy():
    try:
        return requests.get(f"http://127.0.0.1:{PORT}/health", timeout=2).ok
    except Exception:
        return False


def bench_llm():
    log = open(os.path.join(HERE, "bench_llama.log"), "w")
    proc = subprocess.Popen([LLAMA_EXE, "-m", MODEL, "--port", str(PORT), "-c", "4096", "-np", "1"],
                            stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        for _ in range(120):
            if healthy():
                break
            time.sleep(1)
        else:
            raise SystemExit("llama-server didn't start, see bench_llama.log")
        # first call reads the whole ~1,900-token prompt: that is the prompt-reading speed
        cm.call_llm(QUESTIONS[0])
        first = dict(cm.LAST["timings"])
        read_tps = first.get("prompt_per_second", float("nan"))
        write_tps, secs = [], []
        for q in QUESTIONS:                         # after that, only the question is new
            t0 = time.time()
            cm.call_llm(q)
            secs.append(time.time() - t0)
            write_tps.append(cm.LAST["timings"].get("predicted_per_second", float("nan")))
        return read_tps, statistics.median(write_tps), statistics.median(secs), first.get("prompt_n")
    finally:
        proc.terminate()


def bench_cards():
    try:
        import detect
    except ImportError:
        return None, None, "detect.py is not in this folder"
    if not detect.load():
        return None, None, detect.dst["err"]
    gray = np.random.default_rng(0).integers(0, 255, (480, 640), dtype=np.uint8)   # search time doesn't
    sizes = detect._sizes()                                                         # depend on the picture
    focus = [(sizes[len(sizes) // 2], 240)]
    detect.detect(gray)                                   # warm-up
    full = [timed(lambda: detect.detect(gray)) for _ in range(5)]
    foc = [timed(lambda: detect.detect(gray, focus=focus)) for _ in range(10)]
    return statistics.median(full), statistics.median(foc), None


def timed(f):
    t0 = time.perf_counter()
    f()
    return time.perf_counter() - t0


if __name__ == "__main__":
    print("LLM (Qwen3.5-0.8B Q4_0, same prompt as the car)...")
    read_tps, write_tps, secs, prompt_n = bench_llm()
    print("\n=== laptop column ===")
    print(f"LLM reading the prompt      {read_tps:.0f} tokens/s   ({prompt_n} prompt tokens)")
    print(f"LLM writing the answer      {write_tps:.0f} tokens/s")
    print(f"One question (after warm-up) {secs:.1f} s")
    print("\ncard detector (cards.onnx, same settings as the car)...")
    full, foc, err = bench_cards()
    if err:
        print(f"card detection: skipped ({err})")
    else:
        print(f"Card detection, full search {full:.3f} s per frame")
        print(f"Card detection, focus mode  {foc:.3f} s per frame")

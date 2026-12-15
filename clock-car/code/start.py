#!/usr/bin/env python3
"""
One-click launcher for the clock car. Runs on the UNO Q (python3 start.py) or on the laptop (start.bat).

  - starts the LLM (llama-server) in the background, or reuses it if it's already running
  - runs the clock brain from clock_main.py (MQTT still works for class commands)
  - opens a web page: ask questions, see where the clock hand should point, Status / Stop / Set 12

Run:  python start.py      (or double-click start.bat)
Stop: close this window or press Ctrl+C (the LLM it started stops too)
On the board, the car server (server.py) runs separately; run_all.sh starts both.
"""
import atexit
import logging
import os
import subprocess
import threading
import time
import webbrowser

import requests
from flask import Flask, jsonify, request

import clock_main as cm

# ======================= settings (change freely) =======================
ON_BOARD = os.name != "nt"          # Linux = running on the UNO Q, Windows = the laptop
if ON_BOARD:
    HOME = os.path.expanduser("~")
    LLAMA_DIR = HOME
    LLAMA_CMD = [os.path.join(HOME, "llama.cpp/build/bin/llama-server"),
                 "-m", os.path.join(HOME, "models/Qwen3.5-0.8B-Q4_0.gguf"),
                 "--host", "127.0.0.1", "--port", "9999", "-c", "4096",
                 "-t", "3", "-tb", "4",          # answer on 3 cores (1 left for the car), read the prompt on all 4
                 "-np", "1",                     # one conversation slot, so its cache can be saved and restored
                 "--slot-save-path", os.path.join(HOME, "cardbot", "data", "llm_cache")]
    os.makedirs(os.path.join(HOME, "cardbot", "data", "llm_cache"), exist_ok=True)
    WEB_HOST = "0.0.0.0"            # reachable from the laptop at http://<board ip>:5050
    OPEN_BROWSER = False
else:
    LLAMA_DIR = r"C:\llama"
    LLAMA_CMD = [r"C:\llama\llama-server.exe", "-m", "Qwen3.5-0.8B-Q4_0.gguf", "--port", "9999", "-c", "4096"]
    WEB_HOST = "127.0.0.1"
    OPEN_BROWSER = True
WEB_PORT = 5050
WARM_UP = True                      # ask one practice question at startup so the first real one is fast
# ========================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
events, ev_lock = [], threading.Lock()
ev_n = [0]                                    # event ids keep counting up, even after a clear
state = {"mqtt": False, "llm": False, "car": None, "target": None, "say": None}
llama_proc = None


def add_event(who, text):
    with ev_lock:
        ev_n[0] += 1
        events.append({"id": ev_n[0], "t": time.strftime("%H:%M:%S"), "who": who, "text": text})
        del events[:-200]


# ---------- hook into clock_main without changing it ----------
_reply, _car_go, _on_message = cm.reply, cm.car_go, cm.on_message


def reply(topic, text):
    add_event("car", text)
    _reply(topic, text)


def car_go(h, m):
    state["target"] = {"hour": h, "minute": m, "label": cm.clock_label(h, m)}
    return _car_go(h, m)


class _Msg:
    def __init__(self, text):
        self.payload = text.encode()


def on_message(c, userdata, msg):
    add_event("mqtt", msg.payload.decode(errors="replace").strip())
    _on_message(c, userdata, msg)


def on_connect(c, *args):
    state["mqtt"] = True
    cm.on_connect(c, *args)
    add_event("info", f"connected to MQTT ({cm.BROKER}), listening on {cm.CMD_TOPIC}")


def on_disconnect(c, *args):
    state["mqtt"] = False


cm.reply, cm.car_go = reply, car_go


# ---------- LLM ----------
def llm_ok():
    try:
        requests.get(cm.LLM_URL.replace("/v1/chat/completions", "/health"), timeout=1).raise_for_status()
        return True
    except Exception:
        return False


def start_llm():
    global llama_proc
    if llm_ok():
        print("LLM already running, using it")
        return
    if not os.path.exists(LLAMA_CMD[0]):
        print(f"can't find {LLAMA_CMD[0]}: fix LLAMA_CMD at the top of start.py")
        return
    log = open(os.path.join(HERE, "llama.log"), "w")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    llama_proc = subprocess.Popen(LLAMA_CMD, cwd=LLAMA_DIR, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    atexit.register(llama_proc.terminate)
    print("starting the LLM", end="", flush=True)
    for _ in range(60):
        if llm_ok():
            print(" ready")
            return
        print(".", end="", flush=True)
        time.sleep(1)
    print("\nLLM didn't start in 60 s, see llama.log in this folder")


def prompt_fingerprint():
    """Changes whenever the instructions or examples change, so an old saved cache is never reused."""
    import hashlib
    import json as _json
    blob = _json.dumps([cm.SYSTEM_PROMPT, cm.EXAMPLES, cm.SKILL_EXAMPLES, cm.SCHEMA], sort_keys=True, default=str)
    return hashlib.md5(blob.encode()).hexdigest()[:10]


def slot_cache(action, name):
    """Save or restore llama-server's memory of the prompt (POST /slots/0?action=save|restore)."""
    try:
        base = cm.LLM_URL.replace("/v1/chat/completions", "")
        r = requests.post(f"{base}/slots/0?action={action}", json={"filename": name}, timeout=120)
        return r.ok
    except Exception:
        return False


def warm_up():
    """The LLM caches the instructions + examples after the first question (2-3 min on the board).
    The first time, do that now and save the cache to disk; after that, load it in seconds.
    It doesn't move the car."""
    if not WARM_UP or not llm_ok():
        return
    name = f"warm_{prompt_fingerprint()}.bin"
    t0 = time.time()
    if ON_BOARD and slot_cache("restore", name):
        add_event("info", f"loaded the LLM's saved memory of the instructions ({time.time() - t0:.0f} s)")
    else:
        add_event("info", "warming up the LLM: reading the instructions for the first time (2-3 min)...")
    t1 = time.time()
    try:
        h, m, _ = cm.ask_llm("When should I wake up for my 9 am meeting?")
        add_event("info", f"LLM warm, ready for questions (practice answer {cm.clock_label(h, m)}, {time.time() - t1:.0f} s)")
        if ON_BOARD and slot_cache("save", name):
            add_event("info", "saved the LLM's memory, so the next start is fast")
    except Exception as e:
        add_event("info", f"LLM warm-up failed: {e}")


def status_loop():
    while True:
        state["llm"] = llm_ok()
        try:
            state["car"] = requests.get(f"{cm.BOARD_URL}/api/clock", timeout=1).json()
        except Exception:
            state["car"] = None
        time.sleep(1.5)


# ---------- web ----------
app = Flask(__name__)
logging.getLogger("werkzeug").setLevel(logging.ERROR)


@app.get("/")
def index():
    return PAGE.replace("%CAM_FPS%", str(CAM_FPS))


# ---------- the car's camera, map and scan, passed through so one page (one port) shows everything ----------
CAM_FPS = 15                       # most frames/s the page asks for


@app.get("/cam.jpg")
def cam_jpg():
    """One fresh frame from the car, fetched only when the browser asks for it. No background stream,
    so nothing can queue up: a busy board means fewer frames per second, never an old picture."""
    from flask import Response
    try:
        r = requests.get(f"{cm.BOARD_URL}/frame.jpg", timeout=3)
        if r.status_code != 200:
            return ("no camera frame yet", 503)
        return Response(r.content, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})
    except Exception:
        return ("car not reachable", 503)


last_map = {}


@app.get("/api/car/map")
def car_map():
    """The car is slow to answer while it scans (detection + LLM share the CPU): wait longer,
    and if it still doesn't answer, show the last map we got instead of an error."""
    try:
        m = requests.get(f"{cm.BOARD_URL}/api/cardmap", timeout=6).json()
        s = requests.get(f"{cm.BOARD_URL}/api/status?since=999999999", timeout=6).json()
        m["task"], m["progress"] = s.get("task"), s.get("progress")
        last_map.clear(); last_map.update(m)
        return jsonify(m)
    except Exception:
        if last_map:
            return jsonify(dict(last_map, stale=True))
        return jsonify(cards={}, t=None, ready=False, task=None, progress=None, err="car busy or not reachable")


@app.post("/api/car/scan")
def car_scan():
    try:
        requests.post(f"{cm.BOARD_URL}/api/cardmap/scan", timeout=3)
        add_event("info", "scanning for cards (about a minute)...")
        return jsonify(ok=True)
    except Exception as e:
        return jsonify(ok=False, err=str(e))


@app.get("/api/state")
def api_state():
    since = int(request.args.get("since", 0))
    with ev_lock:
        new = [e for e in events if e["id"] > since]
    return jsonify(mqtt=state["mqtt"], llm=state["llm"], car=state["car"], target=state["target"],
                   busy=cm.busy["now"], waiting=cm.jobs.qsize(), events=new)


@app.post("/api/clear")
def api_clear():
    """Empty the Timetable (handy before filming). Only the page's log; the car and LLM are untouched."""
    with ev_lock:
        events.clear()
    return jsonify(ok=True)


@app.post("/api/ask")
def api_ask():
    text = str((request.get_json(silent=True) or {}).get("text", "")).strip()
    if text:
        add_event("you", text)
        _on_message(None, None, _Msg(text))      # same path as an MQTT command
    return jsonify(ok=True)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Clock car</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&display=swap" rel="stylesheet">
<style>
  :root {
    --wall: #DDE1E6; --enamel: #F4F6F8; --ink: #151A22; --brass: #A9803A; --brass-dark: #7E5E27;
    --slate: #1E2733; --slate-2: #2A3544; --flap-ink: #EEF1F4; --muted: #5D6673; --red: #C2372E; --ok: #2F6B3E;
    --cond: "Barlow Condensed", "Arial Narrow", system-ui, sans-serif; --text: "Barlow", system-ui, sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--wall); color: var(--ink); font: 16px/1.45 var(--text); }
  button, input { font: inherit; color: inherit; }
  :focus-visible { outline: 3px solid var(--brass); outline-offset: 2px; }

  header { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; padding: 14px 24px; }
  header h1 { font: 700 30px/1 var(--cond); letter-spacing: .01em; margin: 0 14px 0 0; }
  .plaque { font: 500 15px/1 var(--cond); padding: 6px 10px; border-radius: 4px; background: var(--enamel); border: 1px solid #C3C9D1; }
  .plaque.bad { border-color: var(--red); color: var(--red); }
  header a { margin-left: auto; color: var(--slate); font: 600 16px var(--cond); text-decoration: none; border-bottom: 2px solid var(--brass); padding-bottom: 1px; }

  main { display: grid; grid-template-columns: minmax(360px, 440px) minmax(380px, 1fr) minmax(330px, 420px);
         gap: 28px; padding: 6px 24px 24px; align-items: start; }

  /* the clock */
  .dial-wrap { text-align: center; }
  #dial { width: 100%; max-width: 420px; display: block; margin: 0 auto; overflow: visible; }
  #dial .num { font: 600 15px var(--cond); fill: var(--ink); cursor: pointer; }
  #dial .num:hover, #dial .num:focus { fill: var(--brass-dark); }
  #hand { transition: transform 1.2s cubic-bezier(.3,.7,.2,1); }
  #target { transition: transform .6s ease; }

  /* split-flap answer board */
  .board { display: inline-flex; gap: 4px; margin: 6px 0 4px; padding: 8px; background: var(--slate); border-radius: 6px; }
  .flap { position: relative; width: 46px; height: 64px; background: var(--slate-2); border-radius: 3px;
          color: var(--flap-ink); font: 700 50px/64px var(--cond); text-align: center; perspective: 200px; }
  .flap::after { content: ""; position: absolute; left: 0; right: 0; top: 50%; height: 1px; background: var(--slate); }
  .flap.colon { width: 18px; background: none; }
  .flap.colon::after { display: none; }
  .flap.turn { animation: turn .32s ease-in-out both; }
  @keyframes turn { 0% { transform: rotateX(0); } 50% { transform: rotateX(-88deg); } 100% { transform: rotateX(0); } }
  #reason { max-width: 380px; margin: 4px auto 14px; color: var(--muted); min-height: 2.9em; }
  .controls { display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; }
  .btn { padding: 8px 14px; border: 1px solid #AEB6C0; border-radius: 4px; background: var(--enamel); cursor: pointer; }
  .btn:hover { border-color: var(--brass); }
  .btn.stop { border-color: var(--red); color: var(--red); font-weight: 600; }
  #scanline { margin-top: 10px; font-size: 14px; color: var(--muted); }

  /* camera */
  .cam { background: var(--slate); padding: 10px; border-radius: 8px; }
  .cam img { width: 100%; display: block; border-radius: 3px; background: #000; aspect-ratio: 4 / 3; object-fit: cover; }
  .cam p { margin: 8px 2px 0; color: #B9C2CD; font-size: 14px; }

  /* timetable log */
  .timetable { background: var(--enamel); border: 1px solid #C3C9D1; border-radius: 6px; display: flex; flex-direction: column;
               height: calc(100vh - 110px); min-height: 420px; }
  .timetable h2 { font: 700 20px var(--cond); margin: 0; padding: 12px 14px 8px; border-bottom: 2px solid var(--ink);
                  display: flex; justify-content: space-between; align-items: center; }
  .timetable h2 .clear { font: 500 14px var(--cond); padding: 3px 10px; border: 1px solid #AEB6C0; border-radius: 4px;
                         background: var(--enamel); cursor: pointer; }
  .timetable h2 .clear:hover { border-color: var(--brass); }
  #log { flex: 1; overflow-y: auto; padding: 4px 14px; }
  .row { display: grid; grid-template-columns: 58px 48px 1fr; gap: 8px; padding: 7px 0; border-bottom: 1px dotted #C3C9D1; }
  .row .t { font: 500 14px var(--cond); color: var(--muted); font-variant-numeric: tabular-nums; padding-top: 1px; }
  .row .who { font: 600 15px var(--cond); }
  .row.car .who { color: var(--brass-dark); } .row.mqtt .who { color: #5B4A8C; }
  .row.info { color: var(--muted); font-size: 14px; }
  form { display: flex; gap: 8px; padding: 12px 14px 6px; border-top: 2px solid var(--ink); }
  form input { flex: 1; min-width: 0; padding: 10px 12px; border: 1px solid #AEB6C0; border-radius: 4px; background: #fff; }
  form button { padding: 10px 16px; border: 0; border-radius: 4px; background: var(--slate); color: var(--flap-ink); font-weight: 600; cursor: pointer; }
  .try { display: flex; gap: 6px; flex-wrap: wrap; padding: 4px 14px 14px; }
  .try button { font-size: 14px; padding: 5px 10px; border: 1px solid #C3C9D1; border-radius: 14px; background: #fff; cursor: pointer; }

  @media (max-width: 1150px) { main { grid-template-columns: 1fr; } .timetable { height: 70vh; } }
  @media (prefers-reduced-motion: reduce) { #hand, #target { transition: none; } .flap.turn { animation: none; } }
</style></head><body>
<header>
  <h1>Clock car</h1>
  <span id="pCar" class="plaque">car …</span><span id="pLlm" class="plaque">LLM …</span>
  <span id="pMqtt" class="plaque">MQTT …</span><span id="pBusy" class="plaque">idle</span>
  <a href="#" onclick="location.href=location.protocol+'//'+location.hostname+':8000/';return false">Car controls</a>
</header>
<main>
  <section class="dial-wrap" aria-label="Clock">
    <svg id="dial" viewBox="-142 -142 284 284" role="img" aria-label="Clock face. The hour hand is the car.">
      <circle r="112" fill="var(--brass)"/>
      <circle r="106" fill="var(--brass-dark)"/>
      <circle r="103" fill="var(--enamel)"/>
      <g id="ticks"></g>
      <g id="nums"></g>
      <g id="cards"></g>
      <g id="target" opacity="0"><polygon points="0,-101 -5,-91 5,-91" fill="var(--brass)"/>
        <line x1="0" y1="-12" x2="0" y2="-88" stroke="var(--brass)" stroke-width="1.5" stroke-dasharray="3 4"/></g>
      <g id="hand">
        <line x1="0" y1="10" x2="0" y2="-50" stroke="var(--ink)" stroke-width="6" stroke-linecap="round"/>
        <!-- the car at the tip of the hour hand -->
        <g transform="translate(0,-62)">
          <rect x="-11" y="-6" width="5" height="7" rx="1.5" fill="var(--ink)"/><rect x="6" y="-6" width="5" height="7" rx="1.5" fill="var(--ink)"/>
          <rect x="-11" y="5" width="5" height="7" rx="1.5" fill="var(--ink)"/><rect x="6" y="5" width="5" height="7" rx="1.5" fill="var(--ink)"/>
          <rect x="-8" y="-10" width="16" height="24" rx="4" fill="var(--ink)"/>
          <rect x="-5" y="-8" width="10" height="5" rx="1.5" fill="var(--brass)"/>
        </g>
      </g>
      <circle r="5" fill="var(--brass)"/>
    </svg>
    <div class="board" id="board" aria-live="polite"></div>
    <div id="reason">Ask a question and the car turns to the answer.</div>
    <div class="controls">
      <button class="btn" onclick="send('/status')">Status</button>
      <button class="btn stop" onclick="send('/stop')">■ Stop</button>
      <button class="btn" onclick="send('/set12')" title="Use this without a card map: face the car at 12 first">Set 12 here</button>
      <button class="btn" onclick="scan()">⟳ Scan for cards</button>
    </div>
    <div id="scanline">Click a number on the dial to send the car there.</div>
  </section>

  <section class="cam" aria-label="Camera">
    <img id="cam" alt="Live view from the car's camera">
    <p>What the car sees. Card boxes appear while it scans or turns to a time.</p>
  </section>

  <section class="timetable" aria-label="Questions and answers">
    <h2>Timetable <button type="button" class="clear" onclick="clearLog()">Clear</button></h2>
    <div id="log"></div>
    <form onsubmit="ask(event)">
      <input id="q" type="text" placeholder="When should I wake up for my 9 am meeting?" autocomplete="off" aria-label="Question">
      <button>Ask</button>
    </form>
    <div class="try">
      <button onclick="send('what time should I wake up for my 9 am meeting?')">9 am meeting</button>
      <button onclick="send('I have a 2 pm exam and want to study for 3 hours before. When should I start?')">2 pm exam</button>
      <button onclick="send('when should I eat dinner?')">Dinner</button>
      <button onclick="send('when should I go to bed?')">Bedtime</button>
      <button onclick="send('Type &quot;Hi&quot; on the LED matrix and tell me when it is done')">Hi on the matrix</button>
      <button onclick="send('What is your yaw?')">Your yaw?</button>
      <button onclick="send('Order me a pizza')">Out of scope</button>
    </div>
  </section>
</main>
<script>
const $ = id => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const el = (tag, attrs, parent) => { const e = document.createElementNS(SVG, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); parent.appendChild(e); return e; };
// dial: 60 minute ticks, heavier hour bars, clickable numerals
for (let i = 0; i < 60; i++) {
  const hour = i % 5 === 0;
  el("line", {x1: 0, y1: -101, x2: 0, y2: hour ? -91 : -97, stroke: "var(--ink)", "stroke-width": hour ? 2.6 : 0.8,
              transform: `rotate(${i * 6})`}, $("ticks"));
}
for (let n = 1; n <= 12; n++) {
  const a = n * Math.PI / 6;
  const t = el("text", {x: 78 * Math.sin(a), y: -78 * Math.cos(a) + 5.5, "text-anchor": "middle", class: "num", tabindex: 0,
                        role: "button", "aria-label": `Send the car to ${n} o'clock`}, $("nums"));
  t.textContent = n;
  t.onclick = () => send(`turn to ${n}`);
  t.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); send(`turn to ${n}`); } };
}
// split-flap board
let shown = "";
function setBoard(label) {
  const txt = (label || "--:--").padStart(5, " ");
  const b = $("board");
  if (!b.children.length) for (const ch of txt) { const f = document.createElement("div"); f.className = "flap" + (ch === ":" ? " colon" : ""); b.appendChild(f); }
  [...txt].forEach((ch, i) => {
    const f = b.children[i];
    if (f.dataset.v !== ch) {                       // remember the target right away, so a quick second update can't race it
      f.dataset.v = ch;
      f.classList.remove("turn"); void f.offsetWidth;
      setTimeout(() => { f.textContent = f.dataset.v.trim(); }, 160 + i * 60);
      f.style.animationDelay = (i * 60) + "ms"; f.classList.add("turn");
    }
  });
  shown = label;
}
setBoard("");
// cards on the rim, at the angles the scan measured
function drawCards(map) {
  const g = $("cards"); g.innerHTML = "";
  const ideal = {"12": 0, "3": 90, "6": 180, "9": 270};
  for (const k of ["12", "3", "6", "9"]) {
    const c = map && map[k], deg = c ? c.deg : ideal[k];
    const grp = el("g", {transform: `rotate(${deg}) translate(0,-122) rotate(${-deg})`}, g);
    el("rect", {x: -13, y: -9, width: 26, height: 18, rx: 2, fill: c ? "#fff" : "none",
                stroke: c ? "var(--ink)" : "#98A1AC", "stroke-dasharray": c ? "" : "3 2"}, grp);
    const t = el("text", {y: 4.5, "text-anchor": "middle", style: "font: 600 12px var(--cond)", fill: c ? "var(--ink)" : "#98A1AC"}, grp);
    t.textContent = k + (c ? "" : " ✗");
    el("title", {}, grp).textContent = c ? `card ${k} found at ${c.deg.toFixed(0)}°` : `card ${k} not found yet`;
  }
}
drawCards(null);

let since = 0;
function plaque(e, ok, text) { e.className = "plaque" + (ok ? "" : " bad"); e.textContent = (ok ? "✓ " : "✗ ") + text; }
async function send(text) {
  await fetch("/api/ask", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({text})});
}
function ask(e) { e.preventDefault(); const q = $("q").value.trim(); if (q) { send(q); $("q").value = ""; } }
async function scan() { await fetch("/api/car/scan", {method: "POST"}); }

async function clearLog() {
  try { await fetch("/api/clear", {method: "POST"}); } catch (err) {}
  $("log").innerHTML = ""; $("reason").textContent = "";
}
async function poll() {
  try {
    const s = await (await fetch("/api/state?since=" + since)).json();
    plaque($("pCar"), !!s.car, s.car ? (s.car.task === "idle" ? "car ready" : "car: " + s.car.task) : "car not reachable");
    plaque($("pLlm"), s.llm, s.llm ? "LLM" : "LLM not running");
    plaque($("pMqtt"), s.mqtt, s.mqtt ? "MQTT" : "MQTT offline");
    $("pBusy").textContent = s.busy ? "working: " + s.busy + (s.waiting ? ` (+${s.waiting})` : "") : "idle";
    if (s.car && typeof s.car.heading === "number") $("hand").setAttribute("transform", `rotate(${s.car.heading})`);
    if (s.target) {
      const deg = ((s.target.hour % 12) + s.target.minute / 60) * 30;
      $("target").setAttribute("transform", `rotate(${deg})`); $("target").setAttribute("opacity", 1);
      if (s.target.label !== shown) setBoard(s.target.label);
    }
    for (const e of s.events) {
      since = e.id;
      const who = {you: "You", car: "Car", mqtt: "MQTT", info: ""}[e.who];
      const r = document.createElement("div"); r.className = "row " + e.who;
      r.innerHTML = `<span class="t">${e.t.slice(0, 5)}</span><span class="who">${who}</span>`;
      const tx = document.createElement("span"); tx.textContent = e.text; r.appendChild(tx);
      $("log").appendChild(r); $("log").scrollTop = $("log").scrollHeight;
      // "7:30: 1 h 30 min before 9:00. That gives you..." -> show the explanation under the board
      const m = e.who === "car" && e.text.match(/^\d{1,2}:\d{2}: (.+)$/);
      if (m) $("reason").textContent = m[1];
    }
  } catch (err) {}
  setTimeout(poll, 500);
}
async function pollMap() {
  try {
    const m = await (await fetch("/api/car/map")).json();
    drawCards(m.cards && Object.keys(m.cards).length ? m.cards : null);
    const n = m.cards ? Object.keys(m.cards).length : 0;
    $("scanline").textContent = m.progress ? `Scanning for cards, stop ${m.progress.done} of ${m.progress.total}`
      : m.err ? "Car busy or not reachable."
      : n ? `${n} of 4 cards mapped. Click a number on the dial to send the car there.`
      : "No card map yet. Put the car in the middle, cards about 6 in away, then Scan.";
  } catch (err) {}
  setTimeout(pollMap, 1500);
}
// camera: ask for the next frame only after the last one has arrived (no backlog, no lag)
const CAM_FPS = %CAM_FPS%;
function nextFrame() { $("cam").src = "/cam.jpg?" + Date.now(); }
$("cam").onload = () => setTimeout(nextFrame, 1000 / CAM_FPS);
$("cam").onerror = () => setTimeout(nextFrame, 1000);
nextFrame(); poll(); pollMap();
</script></body></html>
"""


if __name__ == "__main__":
    start_llm()
    threading.Thread(target=cm.worker, daemon=True).start()
    threading.Thread(target=status_loop, daemon=True).start()
    cm.client.on_connect = on_connect
    cm.client.on_message = on_message
    cm.client.on_disconnect = on_disconnect
    cm.client.connect_async(cm.BROKER, cm.PORT, keepalive=60)
    cm.client.loop_start()
    url = f"http://127.0.0.1:{WEB_PORT}"
    print(f"web page: {url}   (close this window to stop everything)")
    if OPEN_BROWSER:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    threading.Thread(target=warm_up, daemon=True).start()
    app.run(host=WEB_HOST, port=WEB_PORT, threaded=True)

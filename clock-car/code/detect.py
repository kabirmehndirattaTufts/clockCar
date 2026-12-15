"""
Phase 3: find the number cards anywhere in the camera frame with the trained network.

Needs cards.onnx and cards_labels.json (from train_cards.py on the laptop) in ~/cardbot/.
The network looks at one card-sized square at a time, so we slide a window across the band of the
image where the cards sit, at a few card sizes, and merge nearby hits into one detection per card.

Each detection: label, x/y (card center, px), size (px), p (confidence), and deg (angle of the card
from the image center, + = left of center, using the deg/px measured during collection).
"""
import json
import os
import threading
import time

import cv2
import numpy as np

# ======================== EASY TO CHANGE ========================
P_MIN = 0.85              # a window counts as a card when the network is at least this sure
STRIDE = 0.22             # window step, as a fraction of the card size (smaller = slower, finer)
SIZE_RANGE = (0.9, 1.15)   # search card sizes from 0.8x the smallest to 1.2x the biggest box you collected
SIZE_RATIO = 1.28         # next size = this x the last (the network handles about +-12% on its own)
BAND = 120                # search this many px above/below the usual card height (None = whole image)
MIN_VOTES = 2             # windows that must agree before a card is reported
LIVE_PAUSE = 0.05         # seconds between live detections
FOCUS = True              # after a hit, only search sizes near the cards found (much faster)
FULL_EVERY = 5            # ...but still do a full search every this many frames
THREADS = 4               # CPU cores for the network (the UNO Q has 4)
# ================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "cards.onnx")
LABELS = os.path.join(HERE, "cards_labels.json")

S = {}                                   # server globals
dst = {"net": None, "classes": [], "meta": {}, "err": None, "live": False,
       "dets": [], "ms": 0.0, "t": 0.0, "windows": 0, "n": 0, "mode": "full"}
cv2.setNumThreads(THREADS)
net_lock = threading.Lock()


def load():
    """(Re)load the model. Returns True if it's ready."""
    try:
        with open(LABELS) as f:
            meta = json.load(f)
        net = cv2.dnn.readNetFromONNX(MODEL)
        with net_lock:
            dst.update(net=net, classes=meta["classes"], meta=meta, err=None)
        return True
    except Exception as e:                       # missing file, bad model, ...
        dst.update(net=None, err=f"{type(e).__name__}: {e}")
        return False


def ready():
    return dst["net"] is not None


def _sizes():
    """Card sizes (px) to search: the range seen during collection, a bit wider, in even steps."""
    boxes = []
    try:
        with open(os.path.join(HERE, "data", "cards", "card_meta.json")) as f:
            boxes = [max(s["box"][2], s["box"][3]) for s in json.load(f).get("sweeps", [])]
    except (OSError, ValueError, KeyError):
        pass
    if not boxes:
        m = dst["meta"]
        boxes = [max(m.get("box_w") or 200, m.get("box_h") or 200)]
    lo, hi = min(boxes) * SIZE_RANGE[0], max(boxes) * SIZE_RANGE[1]
    n = max(2, int(np.ceil(np.log(hi / lo) / np.log(SIZE_RATIO))) + 1)
    return list(np.geomspace(lo, hi, n))


def detect(gray, focus=None):
    """All cards in one grayscale frame, best first.
    focus: list of (size, y) of cards seen last frame; only nearby sizes and rows are searched."""
    if not ready():
        return []
    sizes = _sizes()
    if focus:
        sizes = [s for s in sizes if any(fs / 1.25 <= s <= fs * 1.25 for fs, _ in focus)] or sizes
    H, W = gray.shape
    band_y = dst["meta"].get("band_y")
    classes = dst["classes"]
    nothing = classes.index("nothing") if "nothing" in classes else -1
    hits, n_win = [], 0
    for size in sizes:
        f = 64.0 / size
        small = cv2.resize(gray, (max(64, int(W * f)), max(64, int(H * f))), interpolation=cv2.INTER_AREA)
        sh, sw = small.shape
        step = max(4, int(round(STRIDE * 64)))
        if focus:                                  # rows within 40% of a card size of where cards were
            rows = set()
            for fs, fy in focus:
                lo, hi = (fy - 0.4 * fs) * f - 32, (fy + 0.4 * fs) * f - 32
                rows.update(range(max(0, int(lo)), max(1, min(sh - 64, int(hi)) + 1), step))
            ys = sorted(rows)
        elif BAND is not None and band_y is not None:
            cy0 = (band_y - BAND) * f
            cy1 = (band_y + BAND) * f
            ys = range(max(0, int(cy0 - 32)), max(1, min(sh - 64, int(cy1 - 32)) + 1), step)
        else:
            ys = range(0, sh - 64 + 1, step)
        xs = range(0, sw - 64 + 1, step)
        patches, where = [], []
        for y in ys:
            for x in xs:
                patches.append(small[y:y + 64, x:x + 64])
                where.append(((x + 32) / f, (y + 32) / f))
        if not patches:
            continue
        n_win += len(patches)
        blob = np.stack(patches).astype(np.float32)[:, None]
        with net_lock:
            dst["net"].setInput(blob)
            logits = dst["net"].forward()
        e = np.exp(logits - logits.max(1, keepdims=True))
        prob = e / e.sum(1, keepdims=True)
        for (cx, cy), pr in zip(where, prob):
            k = int(pr.argmax())
            if k != nothing and pr[k] >= P_MIN:
                hits.append((float(pr[k]), k, cx, cy, size))
    dst["windows"] = n_win
    return _merge(hits, classes, W)


def _merge(hits, classes, W):
    """Group windows that see the same card; the card center is the confidence-weighted average."""
    hits.sort(reverse=True)
    groups = []
    for p, k, x, y, s in hits:
        for g in groups:
            if abs(x - g["x"]) < 0.5 * g["size"] and abs(y - g["y"]) < 0.5 * g["size"]:
                g["m"].append((p, k, x, y, s))
                break
        else:
            groups.append({"x": x, "y": y, "size": s, "m": [(p, k, x, y, s)]})
    dpp = dst["meta"].get("deg_per_px") or 0.06
    out = []
    for g in groups:
        votes = {}
        for p, k, *_ in g["m"]:
            votes[k] = votes.get(k, 0.0) + p
        k = max(votes, key=votes.get)
        m = [h for h in g["m"] if h[1] == k]
        if len(m) < MIN_VOTES:
            continue
        w = np.array([h[0] for h in m])
        x = float(np.average([h[2] for h in m], weights=w))
        y = float(np.average([h[3] for h in m], weights=w))
        s = float(np.average([h[4] for h in m], weights=w))
        out.append({"label": classes[k], "x": round(x, 1), "y": round(y, 1), "size": round(s),
                    "p": round(float(w.max()), 3), "votes": len(m),
                    "agree": round(votes[k] / sum(votes.values()), 2),
                    "deg": round((W / 2 - x) * dpp, 2)})
    # one detection per label: keep the strongest (there is only one of each card)
    best = {}
    for d in out:
        if d["label"] not in best or d["p"] * d["votes"] > best[d["label"]]["p"] * best[d["label"]]["votes"]:
            best[d["label"]] = d
    return sorted(best.values(), key=lambda d: -d["p"] * d["votes"])


def detect_now(after=None):
    """Detect on a fresh frame from the camera; stores and returns the result."""
    import cards
    g = cards.grab(after if after is not None else time.time())
    if g is None:
        return None
    t0 = time.time()
    dst["n"] += 1
    focus = None
    if FOCUS and dst["dets"] and dst["n"] % FULL_EVERY and time.time() - dst["t"] < 3:
        focus = [(d["size"], d["y"]) for d in dst["dets"]]
    dets = detect(g, focus)
    if focus and not dets:                      # lost it: look everywhere again right away
        dets, focus = detect(g), None
    dst.update(dets=dets, ms=round((time.time() - t0) * 1000), t=time.time(), mode="focus" if focus else "full")
    return dets


def _live_loop():
    while True:
        if dst["live"] and ready() and S["state"]["task"] == "idle":   # don't slow down a running task
            try:
                detect_now(time.time() - 0.2)
            except Exception as e:
                dst["err"] = f"{type(e).__name__}: {e}"
                dst["live"] = False
        time.sleep(LIVE_PAUSE if dst["live"] else 0.3)


def draw(frame):
    """Overlay the latest detections on the camera stream (label text, not color alone)."""
    if not dst["dets"] or time.time() - dst["t"] > 2.0:
        return
    for d in dst["dets"]:
        h = d["size"] / 2
        x0, y0, x1, y1 = int(d["x"] - h), int(d["y"] - h), int(d["x"] + h), int(d["y"] + h)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 200, 255), 2)
        txt = f'{d["label"]}  {d["p"] * 100:.0f}%  {d["deg"]:+.1f} deg'
        cv2.rectangle(frame, (x0, max(0, y0 - 22)), (x0 + 11 * len(txt), y0), (0, 200, 255), -1)
        cv2.putText(frame, txt, (x0 + 3, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    cv2.putText(frame, f'detect {dst["ms"]:.0f} ms', (8, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


DETECT_PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Detect</title>
<style>
 body{font-family:system-ui,sans-serif;margin:0;background:#f4f5f7;color:#222}
 header{padding:12px 20px;background:#fff;border-bottom:1px solid #ddd;display:flex;gap:16px;align-items:center}
 main{display:grid;grid-template-columns:auto 380px;gap:20px;padding:20px}
 .card{background:#fff;border:1px solid #ddd;border-radius:10px;padding:14px}
 #cam{display:block;width:720px;max-width:58vw}
 button{font-size:15px;padding:9px 14px;border:1px solid #bbb;border-radius:8px;background:#fff;cursor:pointer;margin:4px 4px 4px 0}
 button.primary{background:#2456c8;color:#fff;border-color:#2456c8}
 table{border-collapse:collapse;width:100%;font-size:15px;margin-top:8px}
 td,th{border-bottom:1px solid #eee;padding:5px;text-align:left}
 .big{font-size:18px;margin:6px 0}
 .err{color:#b00;font-size:13px;white-space:pre-wrap}
 NAVCSS
</style></head><body>
<header><b>Cardbot</b>NAVHTML<span id="task">task: idle</span></header>
<main>
 <div class="card"><img id="cam" src="/stream"></div>
 <div class="card">
  <div class="big" id="model">model: --</div>
  <button class="primary" id="live" onclick="toggle()">Live: off</button>
  <button onclick="once()">Detect once</button>
  <button onclick="reload()">Reload model</button>
  <div id="info" style="font-size:13px;color:#666;margin-top:6px"></div>
  <table><thead><tr><th>Card</th><th>Sure</th><th>Angle</th><th>Size</th><th>Votes</th></tr></thead><tbody id="rows"></tbody></table>
  <div class="err" id="err"></div>
  <div style="font-size:13px;color:#666;margin-top:10px">Angle: + = left of the image center.
   Move the cards around and check every one is found with the right number.</div>
 </div>
</main>
<script>
const $=id=>document.getElementById(id);
let live=false;
async function toggle(){live=!live;await fetch('/api/detect/live',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({on:live})});}
async function once(){await fetch('/api/detect/once',{method:'POST'});}
async function reload(){await fetch('/api/detect/reload',{method:'POST'});}
async function poll(){try{
 const d=await (await fetch('/api/detect')).json();
 live=d.live; $('live').textContent='Live: '+(live?'ON':'off');
 $('model').textContent=d.loaded?('model: loaded ('+(d.trained||'?')+')'):'model: NOT loaded';
 $('info').textContent=`${d.ms} ms per frame (${d.mode} search), ${d.windows} windows checked`+(d.age!=null?`, result ${d.age.toFixed(1)} s old`:'');
 $('err').textContent=d.err||'';
 $('rows').innerHTML=d.dets.map(x=>`<tr><td><b>${x.label}</b></td><td>${(x.p*100).toFixed(0)}%</td><td>${x.deg>=0?'+':''}${x.deg.toFixed(1)}°</td><td>${x.size}px</td><td>${x.votes}</td></tr>`).join('')||'<tr><td colspan=5>no cards</td></tr>';
 const s=await (await fetch('/api/status?since=999999999')).json(); $('task').textContent='task: '+s.task;
}catch(e){} setTimeout(poll,500);}
poll();
</script></body></html>"""


def install(app, g, page):
    """Called from cards.install."""
    from flask import jsonify, request
    S.update(g)
    if load():
        S["log"](f"detect: model loaded, classes {dst['classes']}")
    else:
        S["log"](f"detect: no model yet ({dst['err']}). Copy cards.onnx and cards_labels.json to ~/cardbot/")
    threading.Thread(target=_live_loop, daemon=True).start()

    @app.get("/detect")
    def detect_page():
        return page(DETECT_PAGE, "/detect")

    @app.get("/api/detect")
    def api_detect():
        return jsonify(loaded=ready(), live=dst["live"], dets=dst["dets"], ms=dst["ms"],
                       windows=dst["windows"], mode=dst["mode"], err=dst["err"], trained=dst["meta"].get("trained"),
                       age=(time.time() - dst["t"]) if dst["t"] else None)

    @app.post("/api/detect/live")
    def api_live():
        dst["live"] = bool((request.get_json(silent=True) or {}).get("on")) and ready()
        return jsonify(ok=True, live=dst["live"])

    @app.post("/api/detect/once")
    def api_once():
        if ready():
            detect_now()
        return jsonify(ok=True, dets=dst["dets"])

    @app.post("/api/detect/reload")
    def api_reload():
        ok = load()
        S["log"]("detect: model reloaded" if ok else f"detect: reload failed ({dst['err']})")
        return jsonify(ok=ok)

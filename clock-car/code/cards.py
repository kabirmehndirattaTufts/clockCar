#!/usr/bin/env python3
"""
Card data collection for the clock car v2 (board side). Put this file next to server.py.

  /collect   draw ONE box around a card, pick its label, click Sweep. The car turns in small steps;
             the gyro predicts where the card moved in the image and template matching finds it exactly,
             so every stop gives labeled crops automatically. Everything away from the card is saved as
             "nothing". Background 360 (no cards out) adds more "nothing" crops.
  /cards     review page: click a crop to delete it, or delete a whole sweep. Download the dataset zip.

Crops are saved to data/cards/<label>/<session>_<stop>_<k>.png (96 x 96 grayscale).
data/cards/card_meta.json keeps the box size, the band where cards sit, and the measured
degrees-per-pixel at the cards' distance (used later by the scan).
"""
import io
import json
import os
import random
import shutil
import threading
import time
import zipfile

import cv2
import clockmap
import detect
import numpy as np
from flask import Response, jsonify, request, send_file

# ======================= settings (change freely) =======================
LABELS = ["12", "3", "6", "9"]
NOTHING = "nothing"
CROP_PX = 96              # saved crop size (training crops 64 out of this, so there's room to shift)
CROP_PAD = 1.15           # crop side = card box side x this
NEAR_SPAN = 14            # fine steps this far each side (where the card is in view at ~6 in)
NEAR_STEP = 2
FAR_SPAN = 38             # coarse steps out to here, for "nothing" crops around the card
FAR_STEP = 6
FRAMES_PER_STOP = 3
EDGE_OK = 0.15            # a card may be this fraction cut off by the image edge and still count
NEG_PER_FRAME = 3         # "nothing" crops per frame during a card sweep
BG_STEP = 15              # background 360: degrees per stop
BG_NEG_PER_FRAME = 8
MATCH_MIN = 0.50
ORIG_MIN = 0.45          # the original box must still match at least this well, or the crop is skipped
ORIG_LEARN = 0.60        # and this well before the tracker updates its idea of what the card looks like
# ========================================================================

S = {}                                     # server.py globals, set by install()
HERE = os.path.dirname(os.path.abspath(__file__))
CARD_DIR = os.path.join(HERE, "data", "cards")
META_PATH = os.path.join(CARD_DIR, "card_meta.json")
DELETED = os.path.join(CARD_DIR, "_deleted")

cst = {"box": None, "gray": None, "t": 0.0, "found": None, "counts": {}}
lock = threading.Lock()


# ---------------- hooks called from server.py's camera loop ----------------
def on_frame(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    with lock:
        cst["gray"], cst["t"] = g, time.time()


def draw(frame):
    b, f = cst["box"], cst["found"]
    collecting = time.time() - cst.get("collect_t", 0) < 5 or S.get("state", {}).get("task", "").startswith("sweep")
    if b and collecting:                       # the collect box only matters on the Collect page
        x, y, w, h = b
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 200, 0), 2)
    if f and time.time() - f[4] < 1.5:
        x, y, w, h = f[:4]
        cv2.rectangle(frame, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)
    detect.draw(frame)


def grab(after):
    """A clean grayscale frame captured after time `after`."""
    t_end = time.time() + 2.0
    while time.time() < t_end:
        with lock:
            if cst["gray"] is not None and cst["t"] > after:
                return cst["gray"].copy()
        time.sleep(0.02)
    return None


# ---------------- storage ----------------
def load_meta():
    try:
        with open(META_PATH) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"sweeps": []}


def save_meta(m):
    os.makedirs(CARD_DIR, exist_ok=True)
    with open(META_PATH, "w") as f:
        json.dump(m, f, indent=1)


def save_crop(gray, cx, cy, side, label, name):
    d = os.path.join(CARD_DIR, label)
    os.makedirs(d, exist_ok=True)
    s = max(8, int(round(side)))
    patch = cv2.getRectSubPix(gray, (s, s), (float(cx), float(cy)))   # replicates the border near edges
    patch = cv2.resize(patch, (CROP_PX, CROP_PX), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(d, name + ".png"), patch)


def count_all():
    out = {}
    for lab in LABELS + [NOTHING]:
        d = os.path.join(CARD_DIR, lab)
        out[lab] = len([f for f in os.listdir(d) if f.endswith(".png")]) if os.path.isdir(d) else 0
    return out


def save_negatives(gray, box_w, box_h, band_y, avoid, n, tag, partial_from=None):
    """Random 'nothing' windows. avoid = (x0, x1) image columns to stay clear of (the card), or None."""
    H, W = gray.shape
    side = CROP_PAD * max(box_w, box_h)
    saved, tries = 0, 0
    while saved < n and tries < n * 20:
        tries += 1
        sc = random.uniform(0.85, 1.2)
        w = box_w * sc
        cx = random.uniform(w / 2, W - w / 2)
        cy = band_y + random.uniform(-0.4, 0.4) * box_h if random.random() < 0.75 else random.uniform(side / 2, H - side / 2)
        if avoid:
            x0, x1 = cx - w / 2, cx + w / 2
            overlap = max(0.0, min(x1, avoid[1]) - max(x0, avoid[0]))
            if overlap > 0.15 * (avoid[1] - avoid[0]):
                continue
        save_crop(gray, cx, cy, side * sc, NOTHING, f"{tag}_n{saved}")
        saved += 1
    if partial_from is not None:                   # a window showing only a slice of the card: still "nothing"
        fx, fw = partial_from
        off = random.choice([-1, 1]) * random.uniform(0.65, 0.8) * fw
        cx = fx + fw / 2 + off
        if fw / 2 < cx < W - fw / 2:
            save_crop(gray, cx, band_y, side, NOTHING, f"{tag}_p")


# ---------------- the sweep ----------------
def match(gray, tmpl, pred_x, y, search):
    """Find tmpl near column pred_x (top-left x). Returns (score, x, y) or None.
    The image is padded at the sides so a card slightly cut off by the edge can still be found."""
    th, tw = tmpl.shape
    pad = int(EDGE_OK * tw) + 1
    gray = cv2.copyMakeBorder(gray, 0, 0, pad, pad, cv2.BORDER_REPLICATE)
    pred_x += pad
    H, W = gray.shape
    y0, y1 = max(0, y - 24), min(H, y + th + 24)
    x0, x1 = max(0, int(pred_x - search)), min(W, int(pred_x + tw + search))
    if x1 - x0 < tw or y1 - y0 < th:
        return None
    res = cv2.matchTemplate(gray[y0:y1, x0:x1], tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    return score, x0 + loc[0] - pad, y0 + loc[1]


def match_any(gray, tmpls, W, y=None, scales=(1.0, 0.92, 1.08, 0.85, 1.15)):
    """Best match of any template, at a few sizes, anywhere across the image (the car may have crept
    closer or farther during the sweep, so the card can look bigger or smaller). Returns (score, x, y, scale).
    x is the left edge the card would have at its original width, so it compares directly with the start box."""
    best = None
    H = gray.shape[0]
    for tm in tmpls:
        th0, w0 = tm.shape
        for sc in scales:
            t2 = tm if sc == 1.0 else cv2.resize(tm, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            th, tw = t2.shape
            if y is not None:                            # only search a band around where the card sits
                cy = y + th0 / 2
                y0, y1 = max(0, int(cy - th / 2 - 50)), min(H, int(cy + th / 2 + 50))
            else:
                y0, y1 = 0, H
            band = gray[y0:y1]
            if th >= band.shape[0] or tw >= band.shape[1]:
                continue
            res = cv2.matchTemplate(band, t2, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            if best is None or score > best[0]:
                best = (score, loc[0] + tw / 2 - w0 / 2, y0 + loc[1], sc)
    return best


RECENTER_MIN = 0.42
SIZE_TOL = 0.04                                          # card size within 4% of the start = same distance
SIZE_SCALES = (0.8, 0.84, 0.88, 0.92, 0.96, 1.0, 1.04, 1.08, 1.12, 1.16, 1.2, 1.25)


def recenter(tmpls, x, y, w, h, ppd, W):
    """Put the car back where it started using the camera, not the gyro:
    turn until the card is at its starting position in the image, and drive back or forward until the card
    is its starting size again (the car creeps during a sweep). Returns (offset_px or None, best score, size)."""
    dx, searched, best_seen, size, drives = None, 0.0, 0.0, 1.0, 0
    for _ in range(16):
        g = grab(time.time() + 0.1)
        r = match_any(g, tmpls, W, y) if g is not None else None
        if r:
            best_seen = max(best_seen, r[0])
        if not r or r[0] < RECENTER_MIN:               # card not in view: look left and right for it
            nxt = {0.0: 10.0, 10.0: -10.0, -10.0: 20.0, 20.0: -20.0, -20.0: 30.0, 30.0: -30.0}.get(searched)
            if nxt is None:
                S["turn_by"](-searched, quiet=True)
                return None, best_seen, size
            S["turn_by"](nxt - searched, quiet=True)
            searched = nxt
            continue
        dx = r[1] - x                                  # card right of where it started = car turned left
        cst["found"] = (r[1], r[2], w, h, time.time())
        if abs(dx) > 6:
            deg = -dx / ppd                            # + = need to turn left
            if abs(deg) > 8:
                S["turn_by"](deg, quiet=True)
            else:
                pd = "L" if deg > 0 else "R"
                S["pulse"](pd, S["model"].nudge_ms(pd, deg, 0.7))
            continue
        # heading is right: now check distance using the ORIGINAL card look (finer sizes)
        rs = match_any(g, tmpls[:1], W, y, SIZE_SCALES)
        size = rs[3] if rs and rs[0] >= RECENTER_MIN else 1.0
        if abs(size - 1) <= SIZE_TOL or drives >= 4:
            break
        way = "B" if size > 1 else "F"                 # card looks bigger = car is too close = back up
        pct = abs(size - 1) * 100
        ms = S["model"].drive_ms(way, pct, 0.8)
        d = S["settings"]["dist_duty"] * (-1 if way == "B" else 1)
        S["drive_for"](d, d, ms / 1000.0)
        S["settle"]()
        drives += 1
    return dx, best_seen, size


def imu_ok():
    """Sketch answering and IMU on the bus. Waits up to 2 s for a short hiccup to clear.
    The server's poll loop pauses while a task runs, so during a scan or turn nothing refreshes the
    'sketch answered' clock. After a slow card search (over 1 s) it looked like the IMU had died.
    So while busy, ask the sketch directly."""
    for _ in range(20):
        if S["state"]["task"] != "idle":
            S["read_yaw"]()
        if S["sketch_ok"]() and S["state"]["bus"] >= 0:
            return True
        time.sleep(0.1)
    return False


def card_sweep(label):
    if cst["box"] is None:
        S["log"]("collect: draw a box around the card first")
        return
    if label not in LABELS:
        S["log"](f"collect: label must be one of {LABELS}")
        return
    x, y, w, h = cst["box"]
    session = f"{label}-{time.strftime('%m%d-%H%M%S')}"
    side = CROP_PAD * max(w, h)
    g0 = grab(time.time() + 0.05)
    if g0 is None:
        S["log"]("collect: no camera frames")
        return
    H, W = g0.shape
    tmpl = g0[y:y + h, x:x + w].copy()
    save_crop(g0, x + w / 2, y + h / 2, side, label, f"{session}_00_0")
    S["log"](f"collect: sweep for card {label} (session {session}), about 60 s")

    scale = (S["model"].side["L"].scale + S["model"].side["R"].scale) / 2
    gyro = S["Gyro"]()
    ppd = 1.0 / S["settings"]["deg_per_px"]            # pixels per degree; refined from the matches below
    track = [(0.0, float(x))]                          # (heading, card x) pairs
    last_x, last_head, last_tmpl = float(x), 0.0, tmpl
    n_pos = n_neg = 0
    near = list(range(NEAR_STEP, NEAR_SPAN + 1, NEAR_STEP))
    far = list(range(NEAR_SPAN + FAR_STEP, FAR_SPAN + 1, FAR_STEP))
    targets = near + far + [n for n in reversed(near[:-1])] + [0] + [-n for n in near] + [-f for f in far]
    mid_done = False
    for stop, target in enumerate(targets, start=1):
        if S["abort"].is_set():
            break
        if not imu_ok():
            S["brake"]()
            S["log"](f"collect: lost the IMU at stop {stop}, sweep stopped. Its crops ({session}) may be "
                     f"mislabeled, delete it on Review crops. Check the IMU wires, then run.sh if the sketch is down")
            return
        if target == 0 and not mid_done:              # halfway: undo the creep so far, then carry on from here
            mid_done = True
            S["turn_by"](-gyro.update() * scale, quiet=True)
            off, _, sz = recenter([tmpl, last_tmpl], x, y, w, h, ppd, W)
            if off is not None:
                S["log"](f"collect: halfway check, card {off:+.0f} px from start, size {sz:.2f}x")
                gyro = S["Gyro"]()                     # the re-centered direction is the new zero
                last_x, last_head = float(x + off), 0.0
            else:
                S["log"]("collect: halfway check couldn't find the card, carrying on with the gyro")
            continue
        S["turn_by"](target - gyro.update() * scale, quiet=True)
        head = gyro.update() * scale                   # + = turned left = card moves right in the image
        for k in range(FRAMES_PER_STOP):
            g = grab(time.time())
            if g is None:
                continue
            pred = last_x + (head - last_head) * ppd
            m = None
            for t in (last_tmpl, tmpl):                # track from the last view, fall back to the original
                r = match(g, t, pred, y, max(50, 0.6 * w))
                if r and (m is None or r[0] > m[0]):
                    m = r
            inside = m and m[0] >= MATCH_MIN and -EDGE_OK * w <= m[1] <= W - w + EDGE_OK * w
            if inside:                                 # the tracked look can slowly slide onto background or
                o = match(g, tmpl, m[1], y, 10)        # half the card; the ORIGINAL card must still match here
                orig = o[0] if o else 0.0
                inside = orig >= ORIG_MIN
            tag = f"{session}_{stop:02d}_{k}"
            if inside:
                mx, my = m[1], m[2]
                cst["found"] = (mx, my, w, h, time.time())
                save_crop(g, mx + w / 2, my + h / 2, side, label, tag)
                n_pos += 1
                if k == 0:
                    track.append((head, float(mx)))
                    last_x, last_head = float(mx), head
                    if 0 <= mx <= W - w and 0 <= my <= H - h and orig >= ORIG_LEARN:  # learn only from a clear, full card
                        last_tmpl = g[my:my + h, mx:mx + w].copy()
                    if len(track) >= 4:
                        hs, xs = zip(*track)
                        fit = np.polyfit(hs, xs, 1)[0]
                        if 5 < fit < 60:
                            ppd = fit
                save_negatives(g, w, h, y + h / 2, (mx, mx + w), NEG_PER_FRAME, tag, partial_from=(mx, w))
                n_neg += NEG_PER_FRAME
            else:
                pred_vis = -w < pred < W                # card might be partly in view: don't risk labeling it "nothing"
                if not pred_vis:
                    save_negatives(g, w, h, y + h / 2, None, NEG_PER_FRAME, tag)
                    n_neg += NEG_PER_FRAME
    back = -gyro.update() * scale
    if abs(back) > 1:
        S["turn_by"](back, quiet=True)
    off, best_seen, size = recenter([tmpl, last_tmpl], x, y, w, h, ppd, W)
    cst["found"] = None

    meta = load_meta()
    entry = {"session": session, "label": label, "box": [x, y, w, h], "positives": n_pos,
             "px_per_deg": round(ppd, 3), "deg_per_px": round(1 / ppd, 5), "views": len(track)}
    meta["sweeps"].append(entry)
    good = [s["deg_per_px"] for s in meta["sweeps"] if s.get("views", 0) >= 6]
    if good:
        meta["deg_per_px"] = float(np.median(good))
    meta["box_w"], meta["box_h"], meta["band_y"] = w, h, y + h / 2
    meta["crop_pad"], meta["crop_px"] = CROP_PAD, CROP_PX
    save_meta(meta)
    S["log"](f"collect: {label} done: {n_pos} card crops, {n_neg} nothing crops, "
             f"{1 / ppd:.4f} deg/px at this distance (tags gave {S['settings']['deg_per_px']:.4f})")
    if off is None:
        S["log"](f"collect: couldn't find the card at the end to re-center (best match {best_seen:.2f}, "
                 f"needs {RECENTER_MIN}). Line the car up by hand before the next sweep")
    else:
        S["log"](f"collect: ended {off:+.0f} px ({off / ppd:+.1f} deg) from where the card started, "
                 f"card size {size:.2f}x the start (1.00 = same distance)")
    if n_pos < 10:
        S["log"]("collect: few card crops. Is the box tight around the card and the card well lit?")


def background_360():
    b = cst["box"] or (240, 140, 160, 200)
    x, y, w, h = b
    session = f"bg-{time.strftime('%m%d-%H%M%S')}"
    S["log"](f"collect: background 360 (session {session}). Make sure NO cards are in view")
    n = 0
    for stop in range(1, 360 // BG_STEP + 1):
        if S["abort"].is_set():
            break
        S["turn_by"](BG_STEP, quiet=True)
        for k in range(FRAMES_PER_STOP):
            g = grab(time.time())
            if g is not None:
                save_negatives(g, w, h, y + h / 2, None, BG_NEG_PER_FRAME, f"{session}_{stop:02d}_{k}")
                n += BG_NEG_PER_FRAME
    S["log"](f"collect: background done, {n} nothing crops")


# ---------------- pages ----------------
NAV_CSS = """
 .nav{display:flex;gap:6px;margin-left:12px}
 .nav a{padding:6px 12px;border:1px solid #ccc;border-radius:8px;text-decoration:none;color:#2456c8;background:#fff;font-size:14px}
 .nav a.on{background:#2456c8;color:#fff;border-color:#2456c8}
"""


def nav(active):
    tabs = [("/", "Drive & tune"), ("/collect", "Collect cards"), ("/cards", "Review crops"), ("/detect", "Detect"), ("/clocktest", "Clock test")]
    return '<nav class="nav">' + "".join(
        f'<a href="{u}" class="{"on" if u == active else ""}">{n}</a>' for u, n in tabs) + CHAT_LINK + "</nav>"


CHAT_LINK = ('''<a href="#" title="the LLM clock page (start.py)" onclick="location.href=location.protocol+'//'+location.hostname+':5050/';return false">Clock chat ↗</a>''')


CLOCK_PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Clock test</title>
<style>
 body{font-family:system-ui,sans-serif;margin:0;background:#f4f5f7;color:#222}
 header{padding:12px 20px;background:#fff;border-bottom:1px solid #ddd;display:flex;gap:16px;align-items:center}
 main{display:grid;grid-template-columns:auto 380px;gap:20px;padding:20px}
 .card{background:#fff;border:1px solid #ddd;border-radius:10px;padding:14px}
 #cam{display:block;width:720px;max-width:58vw}
 button{font-size:15px;padding:9px 14px;border:1px solid #bbb;border-radius:8px;background:#fff;cursor:pointer;margin:4px 4px 4px 0}
 button.primary{background:#2456c8;color:#fff;border-color:#2456c8}
 input{font-size:16px;padding:7px;width:90px}
 #log{height:240px;overflow-y:auto;font:12px monospace;background:#fafafa;border:1px solid #eee;padding:6px;white-space:pre-wrap}
 .big{font-size:22px;margin:6px 0}
 NAVCSS
</style></head><body>
<header><b>Cardbot</b>NAVHTML<span id="task">task: idle</span></header>
<main>
 <div class="card"><img id="cam" src="/stream"></div>
 <div class="card">
  <div class="big" id="state">heading --</div>
  <div style="font-size:13px;color:#666">No map: face the car where 12 should be, then Set 12 here (gyro only).</div>
  <div style="font-size:13px;color:#666">Or let it find the cards: put the car in the middle, cards about 6 in away, then Scan.</div>
  <button class="primary" onclick="post('/api/cardmap/scan')">⟳ Scan for cards</button>
  <button onclick="post('/api/cardmap/clear')">Clear map</button>
  <div id="map" style="font-size:14px;margin:6px 0 10px">map: --</div>
  <button onclick="post('/api/clock/set12')">Set 12 here</button>
  <button onclick="post('/api/stop')">■ Stop</button>
  <div><button onclick="go('12')">12</button><button onclick="go('3')">3</button>
   <button onclick="go('6')">6</button><button onclick="go('9')">9</button></div>
  <div><input id="t" value="7:30"> <button class="primary" onclick="go(document.getElementById('t').value)">Go</button></div>
  <div id="log"></div>
 </div>
</main>
<script>
const $=id=>document.getElementById(id);
async function post(u){await fetch(u,{method:'POST'});}
async function go(t){fetch('/api/clock?t='+encodeURIComponent(t));}
let since=0;
async function poll(){try{
 const s=await (await fetch('/api/status?since='+since)).json(); since=s.last_log;
 $('task').textContent='task: '+s.task;
 const lg=$('log'); s.logs.forEach(m=>{lg.textContent+=m+'\n';}); lg.scrollTop=lg.scrollHeight;
 const c=await (await fetch('/api/clock')).json();
 $('state').textContent=`heading ${c.heading.toFixed(1)} deg from 12   ·   last ${c.last||'--'}   ·   yaw ${s.yaw}`;
 const m=await (await fetch('/api/cardmap')).json();
 const order=['12','3','6','9'];
 $('map').innerHTML = Object.keys(m.cards).length ? ('<b>map ('+(m.ready?'✓ in use':'model not loaded, gyro only')+')</b><br>'+
   order.map(k=>m.cards[k]?`${k}: ${m.cards[k].deg.toFixed(1)}° (${m.cards[k].views} views)`:`${k}: ✗ not found`).join(' · ')+
   `<br><span style="color:#666;font-size:12px">scanned ${m.t}</span>`) : 'map: none yet (gyro only)';
 if(s.progress) $('task').textContent=`task: ${s.task} ${s.progress.done}/${s.progress.total}`;
}catch(e){} setTimeout(poll,1000);}
poll();
</script></body></html>"""

COLLECT_PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Collect cards</title>
<style>
 body{font-family:system-ui,sans-serif;margin:0;background:#f4f5f7;color:#222}
 header{padding:12px 20px;background:#fff;border-bottom:1px solid #ddd;display:flex;gap:16px;align-items:center}
 header a{color:#2456c8}
 main{display:grid;grid-template-columns:auto 380px;gap:20px;padding:20px}
 .card{background:#fff;border:1px solid #ddd;border-radius:10px;padding:14px}
 #wrap{position:relative;display:inline-block;cursor:crosshair}
 #cam{display:block;width:800px;max-width:60vw;user-select:none}
 #sel{position:absolute;border:2px dashed #f80;pointer-events:none;display:none}
 button{font-size:15px;padding:9px 14px;border:1px solid #bbb;border-radius:8px;background:#fff;cursor:pointer;margin:4px 4px 4px 0}
 button.primary{background:#2456c8;color:#fff;border-color:#2456c8}
 select{font-size:16px;padding:6px}
 #log{height:220px;overflow-y:auto;font:12px monospace;background:#fafafa;border:1px solid #eee;padding:6px;white-space:pre-wrap}
 td{padding:2px 10px 2px 0}
 ol{padding-left:18px;margin:6px 0} li{margin:3px 0}
 NAVCSS
</style></head><body>
<header><b>Cardbot</b>NAVHTML<span id="task">task: idle</span></header>
<main>
 <div class="card">
  <div id="wrap"><img id="cam" src="/stream" draggable="false"><div id="sel"></div></div>
  <div style="font-size:13px;color:#666;margin-top:6px">Drag a tight box around the card. Blue = saved box, green = where the sweep found the card.</div>
 </div>
 <div class="card">
  <ol>
   <li>Put out <b>one</b> card only, about 6 in away, on the green center line.</li>
   <li>Pick its label, drag a box around it.</li>
   <li>Click <b>Sweep</b> (about 60 s, turns about ±40°).</li>
   <li>Repeat 4 to 6 times per card: move it a little closer or farther, change the lighting.</li>
   <li>Remove all cards, click <b>Background 360</b> once or twice.</li>
  </ol>
  <div>Label <select id="label"><option>12</option><option>3</option><option>6</option><option>9</option></select>
   <span id="boxtxt" style="font-size:13px;color:#666">no box yet</span></div>
  <button class="primary" onclick="post('/api/cards/sweep',{label:$('label').value})">Sweep</button>
  <button onclick="post('/api/cards/background')">Background 360</button>
  <button onclick="post('/api/stop')">■ Stop</button>
  <table id="counts"></table>
  <div id="log"></div>
 </div>
</main>
<script>
const $=id=>document.getElementById(id);
async function post(u,b){await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})});}
let start=null; const cam=$('cam'), sel=$('sel');
function pos(e){const r=cam.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top,r];}
$('wrap').onmousedown=e=>{const [x,y]=pos(e);start=[x,y];sel.style.display='block';Object.assign(sel.style,{left:x+'px',top:y+'px',width:'0px',height:'0px'});e.preventDefault();};
window.onmousemove=e=>{if(!start)return;const [x,y]=pos(e);Object.assign(sel.style,{left:Math.min(x,start[0])+'px',top:Math.min(y,start[1])+'px',width:Math.abs(x-start[0])+'px',height:Math.abs(y-start[1])+'px'});};
window.onmouseup=e=>{if(!start)return;const [x,y,r]=pos(e);const sx=cam.naturalWidth/r.width, sy=cam.naturalHeight/r.height;
 const b={x:Math.round(Math.min(x,start[0])*sx),y:Math.round(Math.min(y,start[1])*sy),w:Math.round(Math.abs(x-start[0])*sx),h:Math.round(Math.abs(y-start[1])*sy)};
 start=null;sel.style.display='none';if(b.w>15&&b.h>15)post('/api/cards/box',b);};
let since=0;
async function poll(){try{
 const s=await (await fetch('/api/status?since='+since)).json(); since=s.last_log;
 $('task').textContent='task: '+s.task;
 const lg=$('log'); s.logs.forEach(m=>{lg.textContent+=m+'\n';}); lg.scrollTop=lg.scrollHeight;
 const c=await (await fetch('/api/cards/counts')).json();
 $('boxtxt').textContent=c.box?`box ${c.box[2]}x${c.box[3]} px`:'no box yet';
 $('counts').innerHTML='<tr><td><b>label</b></td><td><b>crops</b></td></tr>'+Object.entries(c.counts).map(([k,v])=>`<tr><td>${k}</td><td>${v}</td></tr>`).join('');
}catch(e){} setTimeout(poll,1000);}
poll();
</script></body></html>"""

REVIEW_PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Review card crops</title>
<style>
 body{font-family:system-ui,sans-serif;margin:0;background:#f4f5f7;color:#222}
 header{padding:12px 20px;background:#fff;border-bottom:1px solid #ddd;display:flex;gap:16px;align-items:center;position:sticky;top:0}
 section{background:#fff;border:1px solid #ddd;border-radius:10px;margin:14px 20px;padding:12px}
 img{width:64px;height:64px;margin:2px;cursor:pointer;border:2px solid transparent}
 img:hover{border-color:#c33}
 .gone{opacity:.15;pointer-events:none}
 .sess{font-size:13px;margin:4px 0} .sess button{font-size:12px;padding:2px 8px}
 a.btn{padding:8px 12px;border:1px solid #2456c8;border-radius:8px;background:#2456c8;color:#fff;text-decoration:none}
 NAVCSS
</style></head><body>
<header><b>Cardbot</b>NAVHTML<span>Click a crop to delete it (it moves to data/cards/_deleted).</span>
 <a class="btn" href="/api/cards/zip">⤓ Download dataset zip</a></header>
<div id="root">loading…</div>
<script>
async function del(p,el){await fetch('/api/cards/delete',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:p})});el.classList.add('gone');}
async function delSess(lab,s){if(!confirm('Delete every '+lab+' crop from '+s+'?'))return;
 await fetch('/api/cards/delete_session',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({label:lab,session:s})});load();}
async function load(){
 const d=await (await fetch('/api/cards/list')).json(); const root=document.getElementById('root'); root.innerHTML='';
 for(const [lab,files] of Object.entries(d)){
  const sec=document.createElement('section'); const sessions={};
  files.forEach(f=>{const s=f.split('_')[0]; sessions[s]=(sessions[s]||0)+1;});
  sec.innerHTML=`<h3>${lab} (${files.length})</h3>`+Object.entries(sessions).map(([s,n])=>`<div class="sess">${s}: ${n} <button onclick="delSess('${lab}','${s}')">delete this sweep</button></div>`).join('');
  const grid=document.createElement('div');
  files.slice(0,800).forEach(f=>{const im=document.createElement('img');im.loading='lazy';im.src=`/cards/img/${lab}/${f}`;im.title=f;im.onclick=()=>del(lab+'/'+f,im);grid.appendChild(im);});
  if(files.length>800){const p=document.createElement('div');p.textContent='showing the newest 800';grid.appendChild(p);}
  sec.appendChild(grid); root.appendChild(sec);
 }}
load();
</script></body></html>"""


def install(app, g):
    """Called once from server.py: install(app, globals())."""
    S.update(g)
    os.makedirs(CARD_DIR, exist_ok=True)
    m = load_meta()
    if m.get("sweeps"):
        cst["box"] = tuple(m["sweeps"][-1]["box"])        # reuse the last box after a restart

    def page(html, active):
        return html.replace("NAVCSS", NAV_CSS).replace("NAVHTML", nav(active))

    detect.install(app, g, page)
    clockmap.install(app, g, page)

    @app.get("/collect")
    def collect_page():
        return page(COLLECT_PAGE, "/collect")

    @app.get("/cards")
    def review_page():
        return page(REVIEW_PAGE, "/cards")

    @app.get("/clocktest")
    def clock_page():
        return page(CLOCK_PAGE, "/clocktest")

    @app.post("/api/cards/box")
    def api_box():
        d = request.get_json(silent=True) or {}
        b = tuple(int(d[k]) for k in ("x", "y", "w", "h"))
        cst["box"] = b
        S["log"](f"collect: box set at x={b[0]} y={b[1]}, {b[2]}x{b[3]} px")
        return jsonify(ok=True)

    @app.post("/api/cards/sweep")
    def api_sweep():
        label = str((request.get_json(silent=True) or {}).get("label", ""))
        S["run_task"](f"sweep {label}", lambda: card_sweep(label))
        return jsonify(ok=True)

    @app.post("/api/cards/background")
    def api_background():
        S["run_task"]("background 360", background_360)
        return jsonify(ok=True)

    @app.get("/api/cards/counts")
    def api_counts():
        cst["collect_t"] = time.time()         # the Collect page is open: show the box on the camera
        return jsonify(counts=count_all(), box=cst["box"])

    @app.get("/api/cards/list")
    def api_list():
        out = {}
        for lab in LABELS + [NOTHING]:
            d = os.path.join(CARD_DIR, lab)
            fs = sorted((f for f in os.listdir(d) if f.endswith(".png")), reverse=True) if os.path.isdir(d) else []
            out[lab] = fs
        return jsonify(out)

    @app.get("/cards/img/<label>/<name>")
    def card_img(label, name):
        if label not in LABELS + [NOTHING] or "/" in name or ".." in name:
            return Response(status=404)
        return send_file(os.path.join(CARD_DIR, label, name), mimetype="image/png")

    @app.post("/api/cards/delete")
    def api_delete():
        p = str((request.get_json(silent=True) or {}).get("path", ""))
        lab, _, name = p.partition("/")
        if lab in LABELS + [NOTHING] and name and "/" not in name and ".." not in name:
            src = os.path.join(CARD_DIR, lab, name)
            if os.path.exists(src):
                os.makedirs(os.path.join(DELETED, lab), exist_ok=True)
                shutil.move(src, os.path.join(DELETED, lab, name))
        return jsonify(ok=True)

    @app.post("/api/cards/delete_session")
    def api_delete_session():
        d = request.get_json(silent=True) or {}
        lab, sess = str(d.get("label", "")), str(d.get("session", ""))
        n = 0
        if lab in LABELS + [NOTHING] and sess and "/" not in sess:
            os.makedirs(os.path.join(DELETED, lab), exist_ok=True)
            for f in os.listdir(os.path.join(CARD_DIR, lab)):
                if f.startswith(sess + "_"):
                    shutil.move(os.path.join(CARD_DIR, lab, f), os.path.join(DELETED, lab, f))
                    n += 1
        S["log"](f"collect: deleted {n} {lab} crops from {sess}")
        return jsonify(ok=True, deleted=n)

    @app.get("/api/cards/zip")
    def api_zip():
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
            for lab in LABELS + [NOTHING]:
                d = os.path.join(CARD_DIR, lab)
                if os.path.isdir(d):
                    for f in os.listdir(d):
                        if f.endswith(".png"):
                            z.write(os.path.join(d, f), f"{lab}/{f}")
            if os.path.exists(META_PATH):
                z.write(META_PATH, "card_meta.json")
        buf.seek(0)
        return send_file(buf, mimetype="application/zip", as_attachment=True,
                         download_name=f"cards_{time.strftime('%m%d-%H%M')}.zip")

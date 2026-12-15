"""
Phase 4 + 5: scan the room for the 4 number cards, build a map of where they are, and use the cards
(not just the gyro) to turn to a time.

Scan: the car turns a full circle in stops. At each stop it runs the card detector and records
card angle = gyro heading + where the card is in the image. Views near the image center count more.
The map is saved in "clock degrees": 0 = card 12, increasing clockwise (3 is about 90).

Go to a time: pick the card nearest the target, turn to it with the gyro, look at it to reset the heading
(this throws away any gyro error so far), then do the last short turn with the gyro. If the card is still
in view at the target, check once more. Times between cards are spaced between where the cards really are.

Installs itself by replacing server.clock_turn_to, so /api/clock, the laptop and the LLM all use it.
With no map (or no model) it falls back to the old gyro-only turn.
"""
import json
import math
import os
import time

import numpy as np

import detect

# ======================== EASY TO CHANGE ========================
SCAN_STEP = 15            # degrees between scan stops (a card is findable about +-13 deg from center)
CLOSE_MAX = 6             # extra stops past 360 to re-find a card from the start (loop closure)
LOCK_TOL = 0.8            # deg: good enough when the card is this close to where it should be in the image
LOCK_TRIES = 3            # looks per lock
VIEW_OK = 10              # deg: a card this close to the target direction is still clearly in view there
IDEAL = {"12": 0.0, "3": 90.0, "6": 180.0, "9": 270.0}
# ================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
MAP_PATH = os.path.join(HERE, "data", "cardmap.json")
S, G = {}, {}                 # S: server globals snapshot, G: the live server globals (to swap functions)
cmap = {"cards": {}, "t": None}


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def circ_mean(angles, weights):
    x = sum(w * math.cos(math.radians(a)) for a, w in zip(angles, weights))
    y = sum(w * math.sin(math.radians(a)) for a, w in zip(angles, weights))
    return math.degrees(math.atan2(y, x)) % 360


def save():
    os.makedirs(os.path.dirname(MAP_PATH), exist_ok=True)
    with open(MAP_PATH, "w") as f:
        json.dump(cmap, f, indent=1)


def load():
    try:
        with open(MAP_PATH) as f:
            cmap.update(json.load(f))
    except (OSError, ValueError):
        pass


def have_map():
    return len(cmap["cards"]) >= 1 and detect.ready()


# ---------------- scan ----------------
def scan():
    """Full circle of stop-and-look. Leaves the car facing where it started and sets the clock heading."""
    if not detect.ready():
        S["log"]("scan: no card model loaded")
        return False
    Gyro, turn_by, log = S["Gyro"], S["turn_by"], S["log"]
    model = S["model"]
    scale = (model.side["L"].scale + model.side["R"].scale) / 2
    gyro = Gyro()
    t0 = time.time()
    obs = {}                                    # label -> list of (gyro heading, image angle, weight, size, y)
    n_stops = int(round(360 / SCAN_STEP))
    log(f"scan: {n_stops} stops, about {n_stops * 3} s")
    k, closed = 1.0, None
    for i in range(n_stops + CLOSE_MAX):
        if S["abort"].is_set():
            return False
        target = i * SCAN_STEP                  # degrees turned left from the start
        if i and not imu_wait():
            return False
        if i:
            turn_by(target - gyro.update() * scale, quiet=True)
        S["settle"]()
        head = gyro.update() * scale
        import cards
        g = cards.grab(time.time() + 0.1)
        if g is None:
            continue
        dets = detect.detect(g)
        detect.dst.update(dets=dets, t=time.time())
        S["state"]["progress"] = {"label": "card scan", "done": min(i + 1, n_stops), "total": n_stops, "t0": t0}
        if i < n_stops:
            seen = []
            for d in dets:
                w = d["p"] * max(0.2, 1 - abs(d["deg"]) / 22)   # the image center is the most trustworthy
                obs.setdefault(d["label"], []).append((head, d["deg"], w, d["size"], d["y"]))
                seen.append(f'{d["label"]} at {d["deg"]:+.1f}')
            log(f"scan: stop {i + 1}/{n_stops} heading {head:.0f}: " + (", ".join(seen) or "no cards"))
            continue
        # past 360: find a card we also saw near the start and use it to measure the gyro's total error
        for d in dets:
            first = [o for o in obs.get(d["label"], []) if o[0] < 120]
            if first:
                o = min(first, key=lambda o: abs(o[1] - d["deg"]))
                k = (360 - (d["deg"] - o[1])) / (head - o[0])
                closed = d["label"]
                break
        if closed:
            break
    if closed and abs(k - 1) < 0.12:
        log(f"scan: loop closed on card {closed}, gyro was {100 * (1 / k - 1):+.1f}% off over the circle, corrected")
    else:
        if closed:
            log(f"scan: loop closure said {100 * (1 / k - 1):+.1f}%, too big to trust, using the gyro as is")
        else:
            log("scan: couldn't re-find a card from the start, using the gyro as is")
        k = 1.0
    turn_by(360 / k - gyro.update() * scale, quiet=True)            # back to the start direction
    S["settle"]()
    obs = {lab: [(k * h + a, w, s, y) for h, a, w, s, y in v] for lab, v in obs.items()}

    if not obs:
        log("scan: no cards found. Is the model loaded and are the cards about 6 in away?")
        return False
    cw = {}                                     # card -> deg clockwise from the start direction
    for lab, v in obs.items():
        cw[lab] = (-circ_mean([o[0] for o in v], [o[1] for o in v])) % 360
    if "12" in cw:
        ref = cw["12"]
    else:                                       # no 12: line the others up with where they should be
        ref = circ_mean([cw[k] - IDEAL[k] for k in cw], [1] * len(cw))
    cmap["cards"] = {}
    for lab, v in obs.items():
        cmap["cards"][lab] = {"deg": round((cw[lab] - ref) % 360, 2), "views": len(v),
                              "size": round(float(np.median([o[2] for o in v]))),
                              "y": round(float(np.median([o[3] for o in v])), 1)}
    cmap["t"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    clock = S["clock"]
    clock["heading"], clock["yaw"] = (0 - ref) % 360, S["read_yaw"]()
    txt = ", ".join(f'{k} at {cmap["cards"][k]["deg"]:.1f}' for k in sorted(cmap["cards"], key=lambda k: IDEAL[k]))
    log(f"scan: map (deg clockwise from 12): {txt}")
    missing = [k for k in IDEAL if k not in cmap["cards"]]
    if missing:
        log(f"scan: didn't see card {', '.join(missing)}. Times near it use the other cards.")
    # face 12 (or the start) using the new map
    G["clock_turn_to"](0.0)
    return True


# ---------------- map a time to a direction ----------------
def physical(target_cw):
    """Ideal clock angle (0 = 12, 90 = 3:00 ...) -> the real direction, spaced between where the cards are."""
    found = sorted((IDEAL[k], v["deg"]) for k, v in cmap["cards"].items())
    if not found:
        return target_cw % 360
    if len(found) == 1:
        return (target_cw + wrap(found[0][1] - found[0][0])) % 360
    # unwrap measured angles so they increase with the ideal ones
    pairs = [(i, i + wrap(m - i)) for i, m in found]
    pairs.append((pairs[0][0] + 360, pairs[0][1] + 360))
    t = target_cw % 360
    if t < pairs[0][0]:
        t += 360
    for (i0, m0), (i1, m1) in zip(pairs, pairs[1:]):
        if i0 <= t <= i1:
            return (m0 + (t - i0) * (m1 - m0) / (i1 - i0)) % 360
    return t % 360


def see(label):
    """Where the card is in the image right now (deg, + = left of center), or None."""
    import cards
    c = cmap["cards"].get(label, {})
    g = cards.grab(time.time() + 0.1)
    if g is None:
        return None
    focus = [(c["size"], c["y"])] if c.get("size") else None
    for f in (focus, None) if focus else (None,):
        dets = detect.detect(g, f)
        detect.dst.update(dets=dets, t=time.time())
        for d in dets:
            if d["label"] == label:
                return d["deg"]
    return None


def lock_on(label):
    """Reset the clock heading from what the camera sees of this card. Looks left and right for it
    if it isn't in view. True if it saw it."""
    clock, card = S["clock"], cmap["cards"][label]["deg"]
    a, searched = see(label), 0
    for nxt in (12, -12, 24, -24):
        if a is not None or S["abort"].is_set():
            break
        imu_wait()
        S["turn_by"](nxt - searched, quiet=True)
        searched = nxt
        a = see(label)
    if a is None:
        if searched:
            S["turn_by"](-searched, quiet=True)
        return False
    clock["heading"], clock["yaw"] = (card + a) % 360, S["read_yaw"]()   # card left of center = we point past it
    return True


def imu_wait():
    """Ride out a short IMU dropout (the I2C link sometimes blips) instead of skipping the turn."""
    import cards
    if cards.imu_ok():
        return True
    S["log"]("clock: IMU not answering, waiting...")
    for _ in range(3):
        if cards.imu_ok():
            S["log"]("clock: IMU back")
            return True
    S["log"]("clock: IMU still down. Check the IMU wires, or run.sh if the sketch stopped")
    return False


def map_turn_to(target_cw):
    """Replacement for server.clock_turn_to that uses the cards."""
    _gyro = G["_gyro_clock_turn_to"]

    def gyro_turn(t):
        imu_wait()
        _gyro(t)
    if not have_map():
        return gyro_turn(target_cw)
    log = S["log"]
    P = physical(target_cw)
    near = min(cmap["cards"], key=lambda k: abs(wrap(cmap["cards"][k]["deg"] - P)))
    card = cmap["cards"][near]["deg"]
    if abs(wrap(card - P)) > VIEW_OK:          # card won't be in view at the target: center on it first
        gyro_turn(card)
        for _ in range(LOCK_TRIES):
            if S["abort"].is_set() or not lock_on(near):
                break
            if abs(wrap(S["clock"]["heading"] - card)) <= LOCK_TOL:
                break
            gyro_turn(card)
    gyro_turn(P)
    msg = f"clock: aimed at {P:.1f} using card {near}"
    if abs(wrap(card - P)) <= VIEW_OK:        # card still in view: check and fix the final heading
        for _ in range(LOCK_TRIES):
            if S["abort"].is_set() or not lock_on(near):
                msg += " (card not seen at the end, gyro only)"
                break
            err = wrap(S["clock"]["heading"] - P)
            if abs(err) <= LOCK_TOL:
                msg += f", {err:+.1f} deg off"
                break
            gyro_turn(P)
    log(msg)


# ---------------- install ----------------
def install(app, g, page):
    from flask import jsonify
    S.update(g)
    load()
    # swap the server's turn function so every clock move (web page, laptop, LLM) uses the map
    if "_gyro_clock_turn_to" not in g:
        g["_gyro_clock_turn_to"] = g["clock_turn_to"]
    g["clock_turn_to"] = map_turn_to
    G["_gyro_clock_turn_to"] = g["_gyro_clock_turn_to"]
    G["clock_turn_to"] = map_turn_to
    S["clock"] = g["clock"]
    if cmap["cards"]:
        S["log"](f"clockmap: loaded saved map from {cmap['t']} (rescan if the car or cards moved)")

    @app.post("/api/cardmap/scan")
    def api_scan():
        S["run_task"]("card scan", scan)
        return jsonify(ok=True)

    @app.get("/api/cardmap")
    def api_map():
        return jsonify(cards=cmap["cards"], t=cmap["t"], ready=have_map(),
                       heading=round(S["clock"]["heading"], 1))

    LIVE = g                                          # the server's live globals (latest_jpg is replaced each frame)

    @app.get("/frame.jpg")
    def frame_jpg():
        """Just the newest camera frame. The clock page asks for one at a time, so frames can't pile up."""
        from flask import Response
        with LIVE["frame_lock"]:
            jpg = LIVE["latest_jpg"]
        if jpg is None:
            return ("no frame yet", 503)
        return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/matrix")
    def api_matrix():
        """Write text on the UNO Q's LED matrix (one character per call to the sketch)."""
        from flask import request
        d = request.get_json(silent=True) or {}
        text = "".join(ch for ch in str(d.get("text", "")) if 32 <= ord(ch) <= 126)[:48]
        loops = max(1, min(5, int(d.get("loops", 2))))
        if not S["sketch_ok"]():
            return jsonify(ok=False, msg="sketch not responding")
        rc = S["rcall"]
        rc("matrix_clear")
        for ch in text:
            rc("matrix_add", ord(ch))
        rc("matrix_show", loops)
        fits = len(text) * 6 - 1 <= 13                 # 2 letters fit and stay still; longer text scrolls
        secs = 0.0 if fits else loops * (13 + len(text) * 6) * 0.09
        S["log"](f"matrix: {text!r}" + ("" if fits else f", scrolling {loops}x ({secs:.0f} s)"))
        return jsonify(ok=True, seconds=round(secs, 1), scrolling=not fits)

    @app.post("/api/cardmap/clear")
    def api_clear():
        cmap["cards"], cmap["t"] = {}, None
        save()
        S["log"]("clockmap: map cleared, clock turns are gyro only")
        return jsonify(ok=True)

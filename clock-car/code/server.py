#!/usr/bin/env python3
"""
Cardbot host server (v3: model-based turns). Runs on the UNO Q Linux side over SSH (outside
App Lab) so it can use the USB camera directly.

How a turn works now
  1. Blind turn (what the demo will use, no tags): spin at a constant duty with the learned
     side balance, brake when the learned coast will carry it onto the target, then a few
     gyro nudges sized by the learned pulse model.
  2. The tags measure where it really ended vs where it started:
       yaw  = how far the tags shifted (+ = car rotated left)
       dist = how much bigger the tags look after undoing the rotation (+ = closer)
  3. The model learns from that: per direction gyro scale, coast, side balance (kills creep),
     and how far a nudge / straight pulse actually moves the car.
  4. Tag finish: the tags (not the gyro) drive the car back onto the exact start pose.

The model lives in carmodel.py (same folder) and is saved to data/model.json.

Run:  sg arduino-router -c "python3 ~/cardbot/server.py"
      (optional flags: --cam /dev/video0 --port 8000)
"""
import argparse
import csv
import json
import math
import os
import socket
import statistics
import threading
import time

import cv2
import msgpack
import numpy as np
from flask import Flask, Response, jsonify, request, send_file

from carmodel import TurnModel
import cards

HERE = os.path.dirname(os.path.abspath(__file__))
SOCK_PATH = "/var/run/arduino-router.sock"
WIDTH, HEIGHT, JPEG_Q = 640, 480, 80
DATA_DIR = os.path.join(HERE, "data")
CSV_PATH = os.path.join(DATA_DIR, "turn_trials_v3.csv")
SETTINGS_PATH = os.path.join(DATA_DIR, "settings.json")
MODEL_PATH = os.path.join(DATA_DIR, "model.json")
# ---------------- Clock demo settings (change freely) ----------------
CLOCK_DRIVE_S = 0.5       # seconds to drive out toward the hour
CLOCK_DUTY = 160          # drive duty (0-255)
CLOCK_RETURN = True       # True: back up and turn back to 12 after every move
CLOCK_PAUSE_S = 0.6       # pause at the hour before coming back
CLOCK_HOLD_K = 6.0        # heading hold while driving: duty correction per degree of drift (0 = off)

CSV_FIELDS = ["time", "batch", "phase", "trial", "deg",
              "blind_yaw", "blind_dist", "blind_side", "gyro_err", "final_yaw", "final_dist", "final_side",
              "finish_steps", "finish_s", "scale", "bal", "stag", "lead", "coast", "duration", "peak_rate", "tags", "learned"]


# ---------------- Router client ----------------
class Router:
    def __init__(self, path=SOCK_PATH):
        self.path = path
        self.lock = threading.Lock()
        self.s = None
        self.id = 0

    def _connect(self):
        self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.s.connect(self.path)
        self.s.settimeout(2)
        self.u = msgpack.Unpacker(raw=False)

    def call(self, method, *params):
        with self.lock:
            for attempt in (1, 2):
                try:
                    if self.s is None:
                        self._connect()
                    self.id = (self.id + 1) % 1_000_000
                    self.s.sendall(msgpack.packb([0, self.id, method, list(params)]))
                    while True:
                        data = self.s.recv(4096)
                        if not data:
                            raise ConnectionError("router closed the connection")
                        self.u.feed(data)
                        for msg in self.u:
                            if msg[0] == 1 and msg[1] == self.id:
                                if msg[2] is not None:
                                    raise RuntimeError(msg[2])
                                return msg[3]
                except (OSError, ConnectionError):
                    try:
                        self.s.close()
                    except Exception:
                        pass
                    self.s = None
                    if attempt == 2:
                        raise


router = Router()

# ---------------- Shared state ----------------
state = {
    "yaw": 0.0, "gz": 0.0, "bus": -1, "last_ok": 0.0, "last_err_log": 0.0,
    "task": "idle", "cam": "starting", "cam_ok": False, "fps": 0.0,
    "duty": [0, 0, 0, 0],
    "tags": {},                         # id -> {"corners": [[u, v] x4], "px", "size", "t"}
    "progress": None,                   # {"label", "done", "total", "t0"} while a long task runs
}


def progress(label, done, total):
    p = state["progress"]
    t0 = p["t0"] if p and p["total"] == total else time.time()
    state["progress"] = {"label": label, "done": done, "total": total, "t0": t0}
home = {"set": False, "corners": {}, "yaw": 0.0}
settings = {
    "trim_l": 1.0, "trim_r": 1.0,       # scale each side for straight driving
    "min_duty": 0,                      # lift nonzero commands to at least this
    "rev_boost": 1.0,                   # straight driving only (turns use the learned balance)
    "turn_max": 200,                    # cruise duty for turns
    "nudge_duty": 150,                  # duty for correction pulses (above breakaway)
    "turn_tol": 0.6,                    # blind turn: gyro nudges stop inside this
    "nudge_tries": 4,
    "tag_tol": 0.4,                     # tag finish: heading tolerance (deg)
    "dist_tol": 1.5,                    # tag finish: distance tolerance (%)
    "finish_steps": 20,                 # max pulses in a tag finish
    "side_tol": 4.0,                    # tag finish: sideways tolerance (% of distance) before a side-step
    "side_fix": False,                  # side-step moves (off: the sideways estimate is too noisy so far)
    "dist_duty": 130,                   # straight pulses for distance corrections
    "home_dist": True,                  # also correct distance in the tag finish
    "deg_per_px": 0.0625,               # camera scale; set by FOV calibration
    "tag_on": True,
    "drift_fix": False,                 # server-side drift correction (off: the sketch auto-zeroes the gyro now)
}
SAVED_KEYS = ["trim_l", "trim_r", "min_duty", "rev_boost", "turn_max", "nudge_duty", "turn_tol",
              "nudge_tries", "tag_tol", "dist_duty", "home_dist", "deg_per_px",
              "side_tol"]
EDGE_PX = 40                            # ignore tags this close to the image edge (lens distortion)
abort = threading.Event()

model = TurnModel()


def seed_model():
    """Starting point from the last real data set (left 1.006, right 1.003, coast about 0.04 s)."""
    model.side["L"].scale, model.side["R"].scale = 1.006, 1.003


seed_model()


def save_settings():
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(SETTINGS_PATH, "w") as f:
        json.dump({k: settings[k] for k in SAVED_KEYS}, f, indent=2)


def load_settings():
    try:
        with open(SETTINGS_PATH) as f:
            saved = json.load(f)
        for k, v in saved.items():
            if k in SAVED_KEYS:
                settings[k] = type(settings[k])(v)
        return True
    except (OSError, ValueError):
        return False


def save_model():
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(MODEL_PATH, "w") as f:
        json.dump(model.to_dict(), f, indent=1)


def load_model():
    try:
        with open(MODEL_PATH) as f:
            model.load(json.load(f))
        return True
    except (OSError, ValueError, KeyError):
        return False


logs, log_id, log_lock = [], 0, threading.Lock()


def log(msg):
    global log_id
    print(msg, flush=True)
    with log_lock:
        log_id += 1
        logs.append((log_id, msg))
        del logs[:-300]


def rcall(name, *args):
    try:
        return router.call(name, *args)
    except Exception as e:
        now = time.time()
        if now - state["last_err_log"] > 3:
            state["last_err_log"] = now
            log(f"call {name} failed: {e}")
        return None


def sketch_ok():
    return time.time() - state["last_ok"] < 1.0


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


# ---------------- Motors ----------------
def clamp(v):
    return int(max(-255, min(255, round(v))))


def lift(v):
    m = settings["min_duty"]
    if v != 0 and abs(v) < m:
        v = m if v > 0 else -m
    return clamp(v)


def shape(v, trim):
    v = float(v) * trim
    if v < 0:
        v *= settings["rev_boost"]
    return lift(v)


def drive(l, r):
    """Straight driving and manual control: trims + reverse boost."""
    L, R = shape(l, settings["trim_l"]), shape(r, settings["trim_r"])
    rcall("set_motors", L, R)
    state["duty"] = [L, L, R, R]


def drive_sides(l, r):
    """Turns: duties come straight from the learned model (balance already applied)."""
    L, R = lift(l), lift(r)
    rcall("set_motors", L, R)
    state["duty"] = [L, L, R, R]


def brake():
    rcall("set_motors", 0, 0)           # both inputs LOW = brake
    state["duty"] = [0, 0, 0, 0]


def four(fl, rl, fr, rr):
    d = [clamp(x) for x in (fl, rl, fr, rr)]
    rcall("set_four", *d)
    state["duty"] = d


def stop_all():
    abort.set()
    brake()


def drive_for(l, r, seconds):
    end = time.time() + seconds
    while time.time() < end and not abort.is_set():
        drive(l, r)
        time.sleep(min(0.1, max(0.0, end - time.time())))
    brake()


# ---------------- Sensors ----------------
# Gyro drift correction: whenever the motors have been off for a moment, the car can't be turning,
# so any change in yaw is drift. The server measures that rate and subtracts it from every reading.
drift = {"rate": 0.0, "offset": 0.0, "t": None, "prev": None, "cum": 0.0, "win": [], "quiet": None,
         "logged": 0.0}


def read_yaw():
    y = rcall("get_yaw")
    if y is not None:
        y, now = float(y), time.time()
        state["last_ok"] = now
        if drift["t"] is not None:
            drift["offset"] += drift["rate"] * (now - drift["t"])
        if drift["prev"] is not None:
            drift["cum"] += wrap(y - drift["prev"])           # raw yaw, unwrapped
        drift["t"], drift["prev"] = now, y
        state["yaw"] = wrap(y - drift["offset"])
    return state["yaw"]


def read_gz():
    g = rcall("get_gz")
    if g is not None:
        state["gz"] = float(g) - drift["rate"]
    return state["gz"]


def drift_update():
    """Called from the idle poll loop. Average yaw rate over ~6 s of motors-off time = drift.
    (The sketch ignores rates under 0.4 deg/s, so drift comes in small steps, not a smooth line:
    use the average rate, and only throw a window out if the gyro saw real motion.)"""
    now = time.time()
    if not settings["drift_fix"]:
        drift["rate"] = 0.0
        drift["win"].clear()
        return
    if any(state["duty"]) or drift["prev"] is None:
        drift["win"].clear()
        drift["quiet"] = None
        return
    if drift["quiet"] is None:
        drift["quiet"] = now
    if now - drift["quiet"] < 1.5:                           # let it finish coasting first
        return
    drift["win"].append((now, drift["cum"], abs(state["gz"] + drift["rate"])))
    if now - drift["win"][0][0] < 6.0:
        return
    (t0, y0, _), (t1, y1, _) = drift["win"][0], drift["win"][-1]
    slope = (y1 - y0) / (t1 - t0)
    moved = max(g for _, _, g in drift["win"]) > 8           # someone bumped or moved the car
    drift["win"] = drift["win"][len(drift["win"]) // 2:]     # slide the window
    if moved or abs(slope) > 6:
        return
    w = 1.0 if not drift.get("have") else 0.5             # trust the first clean window fully
    drift["rate"] = (1 - w) * drift["rate"] + w * float(slope)
    drift["have"] = True
    if abs(drift["rate"] - drift["logged"]) > 0.15:
        drift["logged"] = drift["rate"]
        log(f"gyro drift correction: {drift['rate']:+.2f} deg/s")


def settle(timeout=0.8):
    """Wait until the car has actually stopped rotating (or timeout)."""
    t0 = time.time()
    time.sleep(0.12)
    while time.time() - t0 < timeout and abs(read_gz()) > 4:
        time.sleep(0.03)
    time.sleep(0.08)


# ---------------- Tags: relative pose ----------------
def focal():
    return math.degrees(1.0) / settings["deg_per_px"]


def visible_corners(max_age=0.3, since=0.0):
    now = time.time()
    return {i: np.asarray(d["corners"], float) for i, d in list(state["tags"].items())
            if now - d["t"] < max_age and d["t"] >= since}


def read_corners(samples=6, fresh=True):
    """Average each tag's 4 corners over several new frames (only frames after this call)."""
    since = time.time() if fresh else 0.0
    acc, seen = {}, set()
    t_end = time.time() + 1.5
    while time.time() < t_end:
        for i, d in list(state["tags"].items()):
            key = (i, d["t"])
            if d["t"] >= since and key not in seen:
                seen.add(key)
                acc.setdefault(i, []).append(np.asarray(d["corners"], float))
        if acc and min(len(v) for v in acc.values()) >= samples:
            break
        time.sleep(0.03)
    return {i: np.mean(v, axis=0) for i, v in acc.items() if len(v) >= 3}


def corner_stats(c):
    cx = float(c[:, 0].mean()) - WIDTH / 2
    side = float(np.mean([np.linalg.norm(c[k] - c[(k + 1) % 4]) for k in range(4)]))
    return cx, side


def rel_pose(cur, ref, only=None):
    """Pose of the car now vs a reference view, from tag corners. Returns (yaw, dist, ids, side).
    yaw:  + = rotated left (bearing shift of every corner, exact pinhole math)
    dist: + = closer (tag size after undoing the rotation, so turning doesn't fake a distance change)
    side: + = car is to the RIGHT of the reference, in % of the distance to the screen. A sideways
          shift mostly looks like a rotation, so yaw means 'the view lines up'. What gives the
          shift away is perspective: viewed from off to one side, the tags on that side look
          bigger than the far ones. Needs 2+ tags; None otherwise."""
    def inside(c):
        return c[:, 0].min() > EDGE_PX and c[:, 0].max() < WIDTH - EDGE_PX
    ids = sorted(i for i in cur if i in ref and inside(cur[i]) and inside(ref[i])
                 and (only is None or i in only))
    if not ids:
        return None
    f = focal()
    d = []
    for i in ids:
        xr = (ref[i][:, 0] - WIDTH / 2) / f
        xc = (cur[i][:, 0] - WIDTH / 2) / f
        d.extend(np.arctan(xc) - np.arctan(xr))
    yaw = float(np.median(d))
    ratios, bearings = [], []
    for i in ids:
        x = (cur[i][:, 0] - WIDTH / 2) / f
        y = (cur[i][:, 1] - HEIGHT / 2) / f
        th = np.arctan(x) - yaw
        hz = np.sqrt(1 + x * x)
        z2, x2 = hz * np.cos(th), hz * np.sin(th)
        p = np.stack([x2 / z2, y / z2], 1)
        q = np.stack([(ref[i][:, 0] - WIDTH / 2) / f, (ref[i][:, 1] - HEIGHT / 2) / f], 1)
        sp = np.mean([np.linalg.norm(p[k] - p[(k + 1) % 4]) for k in range(4)])
        sq = np.mean([np.linalg.norm(q[k] - q[(k + 1) % 4]) for k in range(4)])
        ratios.append(sp / sq)
        bearings.append(float(np.arctan(q[:, 0]).mean()))
    side = None
    if len(ids) >= 2 and max(bearings) - min(bearings) > 0.05:
        slope = np.polyfit(bearings, np.log(ratios), 1)[0]
        side = float(slope / 1.5 * 100)
        if abs(side) > 15:                  # physically impossible from one turn: bad reading
            side = None
    return math.degrees(yaw), (float(np.mean(ratios)) - 1) * 100, ids, side


def pose_from_home(cur=None):
    """(yaw_deg, dist_pct, ids, side_pct) vs home, or (None, None, [], None)."""
    if not home["set"]:
        return None, None, [], None
    cur = read_corners() if cur is None else cur
    r = rel_pose(cur, home["corners"])
    return r if r else (None, None, [], None)


def set_home():
    c = read_corners(samples=10)
    if not c:
        log("set home: no tags in view. Point the car at the screen first")
        return False
    home.update(set=True, corners=c, yaw=read_yaw())
    log(f"home set using tag(s) {sorted(c)}")
    return True


# ---------------- Turning ----------------
def dir_of(deg):
    return "L" if deg >= 0 else "R"


class Gyro:
    """Cumulative raw gyro rotation (deg), so 360 works."""

    MAX_DPS = 600                           # faster than the car can ever spin

    def __init__(self):
        self.prev = read_yaw()
        self.t = time.time()
        self.raw = 0.0

    def update(self):
        y = read_yaw()
        now = time.time()
        d, dt = wrap(y - self.prev), now - self.t
        limit = 30 + self.MAX_DPS * dt      # readings can be seconds apart (sweep stops), so scale by time
        self.prev, self.t = y, now
        if abs(d) > min(limit, 170):        # impossible in that time: IMU glitch, ignore it
            log(f"gyro jumped {d:+.0f} deg in {dt:.2f} s, ignored")
            return self.raw
        self.raw += d
        return self.raw


def pulse(pd, ms):
    """Short spin pulse in direction pd ('L' or 'R') at the nudge duty, then brake and settle."""
    l, r = model.sides(pd, settings["nudge_duty"], model.side[pd].bal)
    drive_sides(l, r)
    time.sleep(ms / 1000.0)
    brake()
    settle()


def turn_by(deg, learning=False, quiet=False):
    """Blind turn (gyro + learned model only, no tags). Positive = left.
    Returns a dict with the gyro's remaining error and what happened, or None."""
    if not sketch_ok() or state["bus"] < 0:
        log("can't turn: no IMU data")
        return None
    dirn, sgn = dir_of(deg), (1.0 if deg >= 0 else -1.0)
    side = model.side[dirn]
    scale, lead = side.scale, side.lead
    stag = side.stag
    bal = model.bal_cmd(dirn, learning)
    l_cmd, r_cmd = model.sides(dirn, settings["turn_max"], bal)
    # stagger: which side gets a head start. In a left turn the left side is reversing.
    rev_is_left = dirn == "L"
    first_left = (stag > 0) == rev_is_left
    g = Gyro()
    t0, peak, rate = time.time(), 0.0, 0.0

    # 0) staggered start: only one side runs for |stag| ms (the other side brakes)
    while time.time() - t0 < abs(stag) / 1000.0 and not abort.is_set():
        drive_sides(l_cmd, 0) if first_left else drive_sides(0, r_cmd)
        g.update()
        time.sleep(0.005)

    # 1) cruise at a constant duty, brake when the learned coast will carry it the rest of the way
    while not abort.is_set():
        rem = deg - g.update() * scale
        rate = abs(read_gz()) * scale
        peak = max(peak, rate)
        if rem * sgn <= rate * lead:
            break
        if time.time() - t0 > 8.0:
            log("turn timed out")
            break
        drive_sides(l_cmd, r_cmd)
        time.sleep(0.01)
    stop_raw, stop_rate = g.raw, rate
    brake()
    settle()
    coast = max(0.0, (g.update() - stop_raw) * scale * sgn)
    if learning:
        model.learn_lead(dirn, coast, stop_rate)

    # 2) gyro nudges, each sized by the learned pulse model
    for _ in range(int(settings["nudge_tries"])):
        if abort.is_set():
            break
        err = deg - g.update() * scale
        if abs(err) <= settings["turn_tol"]:
            break
        pd = dir_of(err)
        ms = model.nudge_ms(pd, err)
        before = g.raw
        pulse(pd, ms)
        moved = (g.update() - before) * scale * (1 if pd == "L" else -1)
        model.learn_nudge(pd, ms, moved)          # pulse sizes are always worth learning

    err = deg - g.update() * scale
    out = {"gyro_err": err, "raw": g.raw, "coast": coast, "dur": time.time() - t0,
           "peak": peak, "stag": stag, "bal": bal, "scale": scale, "lead": lead}
    if not quiet:
        log(f"turn {deg:+.0f}: gyro says {err:+.1f} deg left over (coast {coast:.1f} deg, "
            f"{out['dur']:.1f} s, balance {bal:+.3f})")
    return out


def drive_pct(way, pct, aim=0.85):
    """Straight pulse sized by the learned drive model. way 'F' or 'B'. Returns ms used."""
    ms = model.drive_ms(way, pct, aim)
    d = settings["dist_duty"] * (-1 if way == "B" else 1)
    drive_for(d, d, ms / 1000.0)
    settle()
    return ms


def side_step(side_pct):
    """Shift sideways using the gyro for two small turns: turn 30, drive, turn back, drive back.
    side_pct > 0 means the car is right of home, so it moves left."""
    ang = 30.0
    sgn = 1 if side_pct > 0 else -1
    run = abs(side_pct) / math.sin(math.radians(ang))
    log(f"side-step: car is {abs(side_pct):.1f}% {'right' if side_pct > 0 else 'left'} of home, correcting")
    turn_by(sgn * ang, quiet=True)
    drive_pct("F", run, aim=1.0)
    turn_by(-sgn * ang, quiet=True)
    drive_pct("B", run * math.cos(math.radians(ang)), aim=1.0)


def align_home(learning=False, quiet=False):
    """Tag finish: put the car back on the home view using the tags (gyro only as a fallback).
    Heading first, then distance, then sideways (side-step) if it has drifted too far.
    Returns {"ok", "yaw", "dist", "side", "steps", "secs"}."""
    s, t0, steps, used_gyro, side_steps = settings, time.time(), 0, False, 0
    aim, last_pd = 0.85, None                 # aim shrinks after each overshoot, so it can't hunt
    daim, last_way = 0.85, None               # same for distance
    yaw, dist, ids, side = pose_from_home()

    def result(ok):
        return {"ok": ok, "yaw": yaw, "dist": dist, "side": side, "steps": steps, "secs": time.time() - t0}

    while steps < int(s["finish_steps"]) and not abort.is_set():
        if yaw is None:
            if used_gyro:
                log("tag finish: can't see a home tag, even after turning back with the gyro")
                break
            off = wrap(read_yaw() - home["yaw"])
            log(f"tag finish: no tag in view, turning back {-off:+.1f} deg by gyro")
            turn_by(-off, quiet=True)
            used_gyro = True
        elif abs(yaw) > s["tag_tol"]:
            if abs(yaw) > 12:
                turn_by(-yaw, quiet=True)
            else:
                pd = dir_of(-yaw)
                if last_pd and pd != last_pd:
                    aim = max(0.25, aim * 0.5)
                last_pd = pd
                ms = model.nudge_ms(pd, yaw, aim)
                before = yaw
                pulse(pd, ms)
                yaw, dist, ids, side = pose_from_home()
                if yaw is not None:
                    model.learn_nudge(pd, ms, (yaw - before) * (1 if pd == "L" else -1))
                steps += 1
                continue
        elif s["home_dist"] and abs(dist) > s["dist_tol"]:
            way = "B" if dist > 0 else "F"
            if last_way and way != last_way:
                daim = max(0.25, daim * 0.5)
            last_way = way
            before = dist
            ms = drive_pct(way, dist, daim)
            yaw, dist, ids, side = pose_from_home()
            if dist is not None:
                model.learn_drive(way, ms, (before - dist) if way == "B" else (dist - before))
            steps += 1
            continue
        elif s["side_fix"] and side is not None and abs(side) > s["side_tol"] and side_steps < 2:
            side_step(side)
            side_steps += 1
            aim, last_pd = 0.85, None
        else:
            home["yaw"] = read_yaw()          # re-anchor the gyro to the true home direction
            if not quiet:
                sd = "--" if side is None else f"{side:+.1f}%"
                log(f"at home: heading {yaw:+.2f} deg, distance {dist:+.2f}%, sideways {sd} ({steps} pulses)")
            return result(True)
        steps += 1
        yaw, dist, ids, side = pose_from_home()
    ok = yaw is not None and abs(yaw) <= 2 * s["tag_tol"]
    if not quiet and yaw is not None:
        log(f"tag finish: ended heading {yaw:+.2f} deg, distance {dist:+.2f}% after {steps} pulses")
    return result(ok)


def calibrate_fov():
    """Turn +-12 deg twice and compare the gyro with how far the tags move in the image."""
    if not read_corners():
        log("calibrate FOV: point the car at the tags first")
        return False
    results = []
    for step in (12, -12, 12, -12):
        if abort.is_set():
            return False
        t0, y0 = read_corners(), read_yaw()
        turn_by(step, quiet=True)
        time.sleep(0.2)
        t1, y1 = read_corners(), read_yaw()
        common = [i for i in t0 if i in t1]
        if not common:
            log("calibrate FOV: lost the tags during a turn, skipping that step")
            continue
        dpx = sum(corner_stats(t1[i])[0] - corner_stats(t0[i])[0] for i in common) / len(common)
        dyaw = wrap(y1 - y0) * model.side[dir_of(step)].scale
        if abs(dpx) < 15 or abs(dyaw) < 4:
            continue
        results.append(abs(dyaw / dpx))
    if len(results) < 2:
        log("calibrate FOV: not enough good steps, keeping the old value")
        return False
    dpp = statistics.median(results)
    spread = (max(results) - min(results)) / dpp * 100
    settings["deg_per_px"] = round(dpp, 4)
    log(f"calibrate FOV: {dpp:.4f} deg/px (FOV about {dpp * WIDTH:.0f} deg, steps agree within {spread:.0f}%)")
    return True


# ---------------- Trials (data collection + learning) ----------------
def write_trial(row):
    os.makedirs(DATA_DIR, exist_ok=True)
    new = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def r2(x, n=2):
    return None if x is None else round(x, n)


def one_trial(deg, learning, batch, phase, k):
    """Home (tags) -> blind turn -> measure (tags) -> learn -> tag finish.
    Returns a result dict, {"skip": True} if it couldn't line up, or None if it can't continue."""
    a = align_home(learning=learning, quiet=True)
    if not a["ok"]:
        log(f"{phase} {k}: didn't line up with home (heading {a['yaw']}, dist {a['dist']}), trying once more")
        a = align_home(learning=learning, quiet=True)
        if not a["ok"]:
            return {"skip": True}
    c0 = read_corners()
    t = turn_by(deg, learning=learning, quiet=True)
    if t is None:
        return None
    c1 = read_corners()
    same = set(c0) & set(c1)            # compare the SAME tags before and after (each tag has its own bias)
    y0, d0, _, s0 = pose_from_home({i: c0[i] for i in same})
    y1, d1, ids, s1 = pose_from_home({i: c1[i] for i in same})
    res = {"deg": deg, "blind_yaw": None, "blind_dist": None, "blind_side": None, "t": t}
    note = ""
    if None not in (y0, y1):
        res["blind_yaw"], res["blind_dist"] = y1 - y0, d1 - d0
        if None not in (s0, s1):
            res["blind_side"] = s1 - s0
        if learning:
            note = model.learn_turn(dir_of(deg), t["raw"], deg + res["blind_yaw"],
                                    res["blind_dist"], t["bal"])
    f = align_home(learning=learning, quiet=True)
    res.update(final_yaw=f["yaw"], final_dist=f["dist"], final_side=f["side"], steps=f["steps"], secs=f["secs"])
    write_trial({
        "time": time.strftime("%Y-%m-%d %H:%M:%S"), "batch": batch, "phase": phase, "trial": k, "deg": deg,
        "blind_yaw": r2(res["blind_yaw"]), "blind_dist": r2(res["blind_dist"]),
        "blind_side": r2(res["blind_side"]), "gyro_err": r2(t["gyro_err"]),
        "final_yaw": r2(f["yaw"]), "final_dist": r2(f["dist"]), "final_side": r2(f["side"]),
        "finish_steps": f["steps"], "finish_s": r2(f["secs"], 1), "scale": r2(t["scale"], 4),
        "bal": r2(t["bal"], 3), "stag": r2(t["stag"], 1), "lead": r2(t["lead"], 3), "coast": r2(t["coast"]),
        "duration": r2(t["dur"]), "peak_rate": r2(t["peak"], 1), "tags": " ".join(map(str, ids)),
        "learned": note})
    if res["blind_yaw"] is None:
        log(f"{phase} {k}: {deg:+.0f} tags not visible after the turn")
    else:
        sd = "" if res["blind_side"] is None else f" side {res['blind_side']:+.1f}%"
        log(f"{phase} {k}: {deg:+.0f}  blind {res['blind_yaw']:+.1f} deg {res['blind_dist']:+.1f}%{sd}  ->  "
            f"tags finish {f['yaw']:+.2f} deg {f['dist']:+.2f}% in {f['steps']} pulses"
            + (f"   [{note}]" if note else ""))
    return res


def report(results, label):
    def rms(v):
        return math.sqrt(sum(x * x for x in v) / len(v)) if v else float("nan")
    for name, dsign in (("left", 1), ("right", -1)):
        rs = [r for r in results if r and r["blind_yaw"] is not None and r["deg"] * dsign > 0]
        if rs:
            yaws, dists = [r["blind_yaw"] for r in rs], [r["blind_dist"] for r in rs]
            sides = [r["blind_side"] for r in rs if r["blind_side"] is not None]
            sd = f", sideways mean {statistics.mean(sides):+.2f}%" if sides else ""
            log(f"   {label} {name}: blind heading mean {statistics.mean(yaws):+.2f} rms {rms(yaws):.2f} deg, "
                f"creep mean {statistics.mean(dists):+.2f}% rms {rms(dists):.2f}%{sd}  (n={len(rs)})")
    fin = [r for r in results if r and r["final_yaw"] is not None]
    if fin:
        log(f"   {label} after tag finish: heading rms {rms([r['final_yaw'] for r in fin]):.2f} deg, "
            f"distance rms {rms([r['final_dist'] for r in fin]):.2f}%, "
            f"{statistics.mean(r['steps'] for r in fin):.1f} pulses avg")
    blind = [r for r in results if r and r["blind_yaw"] is not None]
    return {"yaw_rms": rms([r["blind_yaw"] for r in blind]),
            "dist_rms": rms([r["blind_dist"] for r in blind])} if blind else None


def run_batch(n, deg, alternate, learning, phase="batch", done_before=0, total=None):
    if not home["set"] and not set_home():
        return None
    total = total or n
    batch = time.strftime("%m%d-%H%M%S")
    log(f"=== {phase}: {n} turns of {deg:+.0f}{' alternating' if alternate else ''}, "
        f"learning {'on' if learning else 'off'} ===")
    results, skips, first_peak = [], 0, None
    for k in range(n):
        if abort.is_set():
            log("stopped")
            return None
        progress(f"{phase} turn {k + 1}/{n}", done_before + k, total)
        d = deg * (-1 if alternate and k % 2 else 1)
        r = one_trial(d, learning, batch, phase, k + 1)
        if r is None:
            return None
        if r.get("skip"):
            skips += 1
            log(f"{phase} {k + 1}: skipped (couldn't line up with home)")
            if skips >= 3:
                log("3 turns in a row couldn't line up with home. Check the tags are in view and the "
                    "batteries, then Setup again")
                return None
            continue
        skips = 0
        results.append(r)
        peak = r["t"]["peak"]
        first_peak = first_peak or peak
        if peak < 0.75 * first_peak:
            log(f"   warning: turn speed down to {peak:.0f} deg/s from {first_peak:.0f}. Batteries getting low?")
        if learning:
            save_model()
            if (k + 1) % 4 == 0:
                m = model.summary()
                log(f"   model: L scale {m['L']['scale']} balance {m['L']['bal']:+} lead {m['L']['lead']} | "
                    f"R scale {m['R']['scale']} balance {m['R']['bal']:+} lead {m['R']['lead']}")
    progress(f"{phase} done", done_before + n, total)
    summary = report(results, phase)
    return {"results": results, "summary": summary}


def setup_reference():
    if not read_corners():
        log("setup: no tags in view. Face the car at the screen (tags along the bottom)")
        return False
    calibrate_fov()
    time.sleep(0.3)
    ok = set_home()
    if ok:
        save_settings()
        log("setup done")
    return ok


def run_all(learn_n=24, check_n=8):
    log(f"##### RUN ALL: setup, {learn_n} learning turns, {check_n} check turns (Stop ends it any time) #####")
    total = learn_n + check_n + 1
    progress("setup (camera scale + home)", 0, total)
    if not setup_reference():
        return
    log("step 1/2: learning (every turn updates the model, small balance wiggles are on purpose)")
    a = run_batch(learn_n, 360, True, True, phase="learn", done_before=1, total=total)
    if a is None:
        return
    save_model()
    log("step 2/2: check with the learned model frozen")
    b = run_batch(check_n, 360, True, False, phase="check", done_before=1 + learn_n, total=total)
    if b is None:
        return
    m = model.summary()
    log(f"##### DONE. Model: left scale {m['L']['scale']} balance {m['L']['bal']:+} lead {m['L']['lead']} s, "
        f"right scale {m['R']['scale']} balance {m['R']['bal']:+} lead {m['R']['lead']} s. Saved #####")


def run_task(name, fn):
    if state["task"] != "idle":
        log(f"busy with {state['task']}, ignoring {name}")
        return False

    def runner():
        abort.clear()
        state["task"] = name
        try:
            fn()
        except Exception as e:
            log(f"{name} failed: {e}")
        finally:
            brake()
            state["task"] = "idle"
            state["progress"] = None

    threading.Thread(target=runner, daemon=True).start()
    return True


# ---------------- Background loops ----------------
def poll_loop():
    n = 0
    while True:
        if state["task"] == "idle":
            read_yaw()
            drift_update()
            if sketch_ok():
                if n % 2 == 0:
                    read_gz()
                if n % 10 == 0:
                    b = rcall("get_bus")
                    if b is not None:
                        state["bus"] = int(b)
        n += 1
        time.sleep(0.05)


try:
    TAG_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    TAG_DETECTOR = cv2.aruco.ArucoDetector(TAG_DICT, cv2.aruco.DetectorParameters())
except Exception as e:
    TAG_DICT = TAG_DETECTOR = None
    print("AprilTag detection unavailable:", e, flush=True)

latest_jpg, frame_no, frame_lock = None, 0, threading.Lock()


def camera_loop(dev):
    global latest_jpg, frame_no
    while True:
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            state.update(cam=f"can't open {dev}", cam_ok=False)
            cap.release()
            time.sleep(3)
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        state["cam"] = f"ok ({dev})"
        log(f"camera opened: {dev}")
        t0, n = time.time(), 0
        while True:
            ok, frame = cap.read()
            if not ok:
                state.update(cam="read failed", cam_ok=False)
                break
            state["cam_ok"] = True
            cards.on_frame(frame)
            n += 1
            if time.time() - t0 >= 1.0:
                state["fps"] = n / (time.time() - t0)
                t0, n = time.time(), 0
            h, w = frame.shape[:2]
            frame_tags = {}
            if settings["tag_on"] and TAG_DETECTOR is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                corners, ids, _ = TAG_DETECTOR.detectMarkers(gray)
                if ids is not None:
                    now = time.time()
                    for c4, tid in zip(corners, ids.flatten()):
                        c = c4[0].astype(float)
                        px, side = corner_stats(c)
                        state["tags"][int(tid)] = {"corners": c.tolist(), "px": px, "size": side, "t": now}
                        frame_tags[int(tid)] = c
                        cx, cy = float(c[:, 0].mean()), float(c[:, 1].mean())
                        cv2.polylines(frame, [c.astype(int)], True, (0, 200, 255), 2)
                        cv2.putText(frame, f"tag {int(tid)}", (int(cx) - 30, int(cy) - 15),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
            if home["set"]:
                for c in home["corners"].values():            # faint outline of where home was
                    cv2.polylines(frame, [c.astype(int)], True, (0, 255, 0), 1)
            cv2.line(frame, (w // 2, 0), (w // 2, h), (0, 255, 0), 1)
            cv2.putText(frame, f"{state['fps']:.0f} fps   yaw {state['yaw']:+.1f}",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            if home["set"]:
                r = rel_pose(frame_tags, home["corners"])
                txt = (f"vs home {r[0]:+.2f} deg  dist {r[1]:+.2f}%"
                       + ("" if r[3] is None else f"  side {r[3]:+.1f}%")) if r else "vs home: no tag"
                cv2.putText(frame, txt, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            cards.draw(frame)
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
            if ok:
                with frame_lock:
                    latest_jpg = jpg.tobytes()
                    frame_no += 1
        cap.release()
        time.sleep(1)


# ---------------- Web server ----------------
app = Flask(__name__)


@app.get("/")
def index():
    return send_file(os.path.join(HERE, "index.html"))


@app.get("/stream")
def stream():
    def gen():
        last = -1
        while True:
            with frame_lock:
                jpg, num = latest_jpg, frame_no
            if jpg is not None and num != last:
                last = num
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.03)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.get("/tag.png")
def tag_png():
    if TAG_DICT is None:
        return Response("AprilTag support unavailable in this OpenCV", status=500)
    tid = int(request.args.get("id", 0))
    size = int(request.args.get("size", 600))
    img = cv2.aruco.generateImageMarker(TAG_DICT, tid, size)
    pad = size // 6
    img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    ok, png = cv2.imencode(".png", img)
    return Response(png.tobytes(), mimetype="image/png", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/trials.csv")
def api_trials_csv():
    if not os.path.exists(CSV_PATH):
        return Response("no trials yet", status=404)
    return send_file(CSV_PATH, mimetype="text/csv", as_attachment=True, download_name="turn_trials_v3.csv")


@app.get("/api/status")
def api_status():
    since = int(request.args.get("since", 0))
    with log_lock:
        new_logs = [m for i, m in logs if i > since]
        last = log_id
    ok = sketch_ok()
    vis = visible_corners()
    r = rel_pose(vis, home["corners"]) if home["set"] else None
    return jsonify(
        yaw=round(state["yaw"], 1), gz=round(state["gz"], 1), bus=state["bus"],
        sketch_ok=ok, imu_ok=ok and state["bus"] >= 0,
        cam=state["cam"], cam_ok=state["cam_ok"], fps=round(state["fps"], 1),
        task=state["task"], duty=state["duty"], settings=settings, progress=progress_info(),
        tags=sorted(vis), home_set=home["set"],
        home_head=None if not r else round(r[0], 2),
        home_dist=None if not r else round(r[1], 2),
        home_side=None if not r or r[3] is None else round(r[3], 1),
        drift=round(drift["rate"], 3), yaw_raw=None if drift["prev"] is None else round(drift["prev"], 2),
        model=model.summary(), logs=new_logs, last_log=last,
    )


def progress_info():
    p = state["progress"]
    if not p:
        return None
    el = time.time() - p["t0"]
    eta = el / p["done"] * (p["total"] - p["done"]) if p["done"] else None
    return {"label": p["label"], "done": p["done"], "total": p["total"],
            "elapsed": round(el), "eta": None if eta is None else round(eta)}


def body():
    return request.get_json(silent=True) or {}


@app.post("/api/drive")
def api_drive():
    d = body()
    if state["task"] == "idle":
        drive(d.get("l", 0), d.get("r", 0))
    return jsonify(ok=True)


@app.post("/api/four")
def api_four():
    d = body()
    if state["task"] == "idle":
        four(d.get("fl", 0), d.get("rl", 0), d.get("fr", 0), d.get("rr", 0))
    return jsonify(ok=True)


@app.post("/api/stop")
def api_stop():
    stop_all()
    return jsonify(ok=True)


@app.post("/api/turn")
def api_turn():
    deg = float(body().get("deg", 90))
    run_task(f"turn {deg:+.0f}", lambda: turn_by(deg))
    return jsonify(ok=True)


@app.post("/api/home")
def api_home():
    action = body().get("action")
    if action == "set":
        run_task("set home", set_home)
    elif action == "go":
        run_task("go home", align_home)
    return jsonify(ok=True)


@app.post("/api/fov")
def api_fov():
    run_task("calibrate FOV", calibrate_fov)
    return jsonify(ok=True)


@app.post("/api/setup")
def api_setup():
    run_task("setup", setup_reference)
    return jsonify(ok=True)


@app.post("/api/runall")
def api_runall():
    run_task("run all", run_all)
    return jsonify(ok=True)


@app.post("/api/batch")
def api_batch():
    d = body()
    n = max(1, min(50, int(d.get("n", 6))))
    deg = float(d.get("deg", 360))
    alternate = bool(d.get("alternate", True))
    learning = bool(d.get("learn", False))
    run_task("batch", lambda: run_batch(n, deg, alternate, learning) and save_model())
    return jsonify(ok=True)


@app.post("/api/model/reset")
def api_model_reset():
    global model
    if state["task"] != "idle":
        log("busy, stop first")
        return jsonify(ok=False)
    model = TurnModel()
    seed_model()
    save_model()
    log("model reset to the starting values")
    return jsonify(ok=True)


@app.post("/api/zero")
def api_zero():
    rcall("zero_yaw")
    log("yaw zeroed")
    return jsonify(ok=True)


@app.post("/api/calibrate")
def api_calibrate():
    rcall("calibrate_gyro")
    log("calibrating gyro, keep the car still")
    return jsonify(ok=True)


@app.post("/api/settings")
def api_settings():
    for k, v in body().items():
        if k in settings:
            settings[k] = type(settings[k])(v)
    save_settings()
    return jsonify(ok=True, settings=settings)


# ---------------- Clock demo ----------------
# 12 o'clock = the direction the car faces when it starts (or after "set 12").
# The car points where the HOUR hand would be: angle clockwise = (hour % 12 + minute / 60) * 30.
clock = {"heading": 0.0, "last": None, "yaw": None}
clock_lock = threading.Lock()


def clock_sync():
    """Fold any rotation since the last check (drift while driving etc.) into the clock heading."""
    y = read_yaw()
    if clock["yaw"] is not None:
        d = wrap(y - clock["yaw"])
        scale = (model.side["L"].scale + model.side["R"].scale) / 2
        clock["heading"] = (clock["heading"] - d * scale) % 360       # yaw + = left = counterclockwise
    clock["yaw"] = y


def drive_straight(duty, seconds):
    """Drive with gyro heading hold so it goes where it's pointed. Same formula forward and reverse."""
    y0, end = read_yaw(), time.time() + seconds
    while time.time() < end and not abort.is_set():
        err = wrap(read_yaw() - y0)                                     # + = drifted left
        corr = CLOCK_HOLD_K * err
        drive(duty + corr, duty - corr)
        time.sleep(0.02)
    brake()
    settle()


def hour_angle(hour, minute=0):
    return ((int(hour) % 12) + int(minute) / 60.0) * 30.0       # degrees clockwise from 12


def clock_turn_to(target_cw):
    """Turn the shorter way from the current clock heading to target (deg clockwise from 12)."""
    clock_sync()
    delta_cw = wrap(target_cw - clock["heading"])
    if abs(delta_cw) > 0.5:
        r = turn_by(-delta_cw, quiet=True)                       # turn_by: + = left = counterclockwise
        if r:
            sc = model.side[dir_of(-delta_cw)].scale
            clock["heading"] = (clock["heading"] - r["raw"] * sc) % 360
            clock["yaw"] = read_yaw()
    clock_sync()


def clock_go(hour, minute=0):
    target = hour_angle(hour, minute)
    label = f"{int(hour)}:{int(minute):02d}"
    log(f"clock: going to {label} ({target:.0f} deg clockwise from 12)")
    clock_turn_to(target)
    if abort.is_set():
        return False
    drive_straight(CLOCK_DUTY, CLOCK_DRIVE_S)
    if CLOCK_RETURN and not abort.is_set():
        time.sleep(CLOCK_PAUSE_S)
        drive_straight(-CLOCK_DUTY, CLOCK_DRIVE_S)
        clock_turn_to(0.0)
    clock["last"] = label
    log(f"clock: done ({label})")
    return not abort.is_set()


def parse_clock_arg(s):
    """'6:30', '6.30', '6' -> (6, 30)."""
    s = str(s).strip().replace(".", ":")
    h, _, m = s.partition(":")
    h, m = int(h), int(m or 0)
    if not (0 <= h <= 24 and 0 <= m < 60):
        raise ValueError("bad time")
    return h, m


def run_clock(hour, minute):
    """Blocking clock move for the HTTP API. Returns (ok, message)."""
    if state["task"] != "idle" or not clock_lock.acquire(blocking=False):
        return False, "busy"
    try:
        abort.clear()
        state["task"] = f"clock {hour}:{minute:02d}"
        ok = clock_go(hour, minute)
        return ok, "done" if ok else "stopped"
    except Exception as e:
        log(f"clock failed: {e}")
        return False, str(e)
    finally:
        brake()
        state["task"] = "idle"
        clock_lock.release()


@app.route("/api/clock", methods=["GET", "POST"])
def api_clock():
    """POST {"hour": 6, "minute": 30}  or  GET /api/clock?t=6:30 (handy from a browser).
    Waits until the move is finished, then answers. GET with no t just reports the state."""
    try:
        if request.method == "POST":
            d = body()
            h, m = int(d["hour"]), int(d.get("minute", 0))
        elif request.args.get("t"):
            h, m = parse_clock_arg(request.args["t"])
        else:
            if state["task"] == "idle":
                clock_sync()
            return jsonify(ok=True, heading=round(clock["heading"], 1), last=clock["last"], task=state["task"])
    except (KeyError, ValueError):
        return jsonify(ok=False, msg="give hour (1-12) and minute, e.g. ?t=6:30"), 400
    ok, msg = run_clock(h, m)
    return jsonify(ok=ok, msg=msg, heading=round(clock["heading"], 1), last=clock["last"])


@app.route("/api/clock/set12", methods=["GET", "POST"])
def api_clock_set12():
    """Call this with the car facing the direction you want to be 12 o'clock."""
    clock["heading"], clock["yaw"] = 0.0, read_yaw()
    log("clock: 12 o'clock set to the current direction")
    return jsonify(ok=True)


cards.install(app, globals())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="/dev/video0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    if load_settings():
        log(f"loaded saved settings from {SETTINGS_PATH}")
    if load_model():
        log(f"loaded learned model from {MODEL_PATH}")
    threading.Thread(target=poll_loop, daemon=True).start()
    threading.Thread(target=camera_loop, args=(args.cam,), daemon=True).start()
    log(f"server starting on port {args.port}")
    try:
        app.run(host="0.0.0.0", port=args.port, threaded=True)
    finally:
        rcall("set_motors", 0, 0)

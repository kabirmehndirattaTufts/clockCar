#!/usr/bin/env python3
"""
Cardbot car model.

Two models live here:

1) CarPlant: a physics model of the 4-wheel skid-steer car, used only for testing the
   controller on a laptop (no hardware). Inputs are the four wheel duties (-255..255).
   Each wheel: free speed = gain * (|duty| - deadband), with separate forward/reverse gains,
   a bigger "static" deadband to break away from rest, a motor lag, and a faster lag when braking.
   The two wheels on a side share the ground, so a side moves at the mean of its wheels.
   Body: v = (vL + vR) / 2,  w = (vR - vL) / (slip * track).  The camera sits ahead of center.

   Why a turn creeps: a perfectly steady spin with one side stronger just drives a small circle
   and comes back after exactly 360 deg. The creep comes from the START and STOP: the stronger or
   less sticky side breaks away first, so for a moment the car pivots around the other side and
   moves forward or backward. That's why left and right turns creep in opposite directions.

2) TurnModel: the small model the real controller uses and LEARNS from tag measurements.
   Per turn direction (L = left/positive, R = right/negative):
     scale   true rotation / gyro rotation         (learned from the tags after each 360)
     lead    coast time: brake when remaining <= rate * lead   (learned from the gyro coast)
     bal     side balance: reversing side x (1 + bal), forward side x (1 - bal).
             Learned by fitting  creep% = c + k * bal  (recursive least squares) and solving creep = 0.
             Why balance works after all: real motors accelerate and brake at a limited rate, so the
             faster side takes longer to spin up and to stop, and the car slides during both.
             Matching the side speeds removes that. (v3 data: start stagger had no effect on left creep.)
     stag    start stagger (ms), kept fixed now (default 0)
     nudge   degrees per pulse:  deg = a * ms + c     (learned from tags and gyro)
   Driving straight (F = forward, B = back):  dist% = a * ms + c   (learned from tags)
"""
import math
import random


def clip(x, lo, hi):
    return max(lo, min(hi, x))


# ======================================================================
# Recursive least squares for y = th0 + th1 * x, with forgetting
# ======================================================================
class RLS2:
    def __init__(self, c, k, pc, pk, lam=0.93):
        self.th = [float(c), float(k)]
        self.P = [[float(pc), 0.0], [0.0, float(pk)]]
        self.P0 = (float(pc), float(pk))
        self.lam = lam
        self.n = 0

    def predict(self, x):
        return self.th[0] + self.th[1] * x

    def update(self, x, y):
        P, th, lam = self.P, self.th, self.lam
        Pphi = [P[0][0] + P[0][1] * x, P[1][0] + P[1][1] * x]
        denom = lam + Pphi[0] + Pphi[1] * x
        K = [Pphi[0] / denom, Pphi[1] / denom]
        err = y - (th[0] + th[1] * x)
        th[0] += K[0] * err
        th[1] += K[1] * err
        for i in range(2):
            for j in range(2):
                P[i][j] = (P[i][j] - K[i] * Pphi[j]) / lam
        # don't let forgetting blow the covariance up when the input barely changes
        P[0][0] = min(P[0][0], self.P0[0])
        P[1][1] = min(P[1][1], self.P0[1])
        self.n += 1
        return err

    def to_dict(self):
        return {"th": self.th, "P": self.P, "n": self.n}

    def load(self, d):
        self.th = [float(v) for v in d["th"]]
        self.P = [[float(v) for v in row] for row in d["P"]]
        self.n = int(d.get("n", 0))


# ======================================================================
# The learned model the controller uses
# ======================================================================
class Side:
    """Everything learned for one turn direction."""

    def __init__(self):
        self.scale = 1.0
        self.lead = 0.04
        self.bal = 0.0
        self.stag = 0.0
        # creep% = c + k * bal. Prior: about -20 %/unit (bal 0.1 shifts creep about 2%)
        self.creep = RLS2(0.0, -20.0, 25.0, 400.0)
        # nudge degrees = a * ms + c. Prior: 0.04 deg/ms, nothing below about 20 ms
        self.nudge = RLS2(-0.8, 0.04, 4.0, 0.002)
        self.turns = 0

    def to_dict(self):
        return {"knob": "bal", "scale": self.scale, "lead": self.lead, "bal": self.bal, "stag": self.stag,
                "turns": self.turns,
                "creep": self.creep.to_dict(), "nudge": self.nudge.to_dict()}

    def load(self, d):
        self.scale = float(d.get("scale", 1.0))
        self.lead = float(d.get("lead", 0.04))
        self.bal = float(d.get("bal", 0.0))
        self.stag = float(d.get("stag", 0.0))
        self.turns = int(d.get("turns", 0))
        if d.get("knob") == "bal":                  # older files learned stagger: start balance fresh
            if "creep" in d:
                self.creep.load(d["creep"])
        else:
            self.bal = self.stag = 0.0
            self.turns = 0
        if "nudge" in d:
            self.nudge.load(d["nudge"])


class TurnModel:
    BAL_MAX = 0.25
    BAL_STEP = 0.05       # biggest balance change per turn
    DITHER = 0.03         # small wiggle so the slope stays measurable while learning
    K_WEAK = 5.0          # treat a slope weaker than this (%/unit) as this

    def __init__(self):
        self.side = {"L": Side(), "R": Side()}
        # dist% = a * ms + c at the straight-drive duty. Prior: 0.05 %/ms, nothing below 25 ms
        self.drive = {"F": RLS2(-1.2, 0.05, 4.0, 0.003), "B": RLS2(-1.2, 0.05, 4.0, 0.003)}
        self.flip = 1

    # ---------- commands ----------
    def bal_cmd(self, dirn, learning):
        s = self.side[dirn]
        if not learning:
            return s.bal
        self.flip = -self.flip
        return clip(s.bal + self.flip * self.DITHER, -self.BAL_MAX, self.BAL_MAX)

    @staticmethod
    def sides(dirn, u, bal):
        """Side duties (left, right) for a spin at duty u. dirn L: left back, right forward."""
        rev, fwd = u * (1 + bal), u * (1 - bal)
        return (-rev, fwd) if dirn == "L" else (fwd, -rev)

    def nudge_ms(self, dirn, deg_needed, aim=0.85):
        a, c = self.side[dirn].nudge.th[1], self.side[dirn].nudge.th[0]
        a = max(a, 0.004)
        return clip((abs(deg_needed) * aim - c) / a, 8.0, 300.0)

    def drive_ms(self, way, pct_needed, aim=0.85):
        c, a = self.drive[way].th
        a = max(a, 0.004)
        return clip((abs(pct_needed) * aim - c) / a, 20.0, 600.0)

    # ---------- learning ----------
    def learn_turn(self, dirn, raw_gyro_deg, true_deg, creep_pct, bal_used):
        """After a blind turn: raw gyro rotation, true rotation from the tags, creep from the tags."""
        s = self.side[dirn]
        notes = []
        if abs(raw_gyro_deg) > 30:
            est = true_deg / raw_gyro_deg
            if 0.97 < est < 1.03:                         # beyond 3% is a bad tag reading, not the gyro
                w = 0.5 if s.turns == 0 else 0.3
                s.scale = round((1 - w) * s.scale + w * est, 5)
                notes.append(f"scale {s.scale:.4f}")
        if creep_pct is not None and abs(creep_pct - s.creep.predict(bal_used)) > 8:
            notes.append(f"creep {creep_pct:+.1f}% looks like a bad reading, not learned from")
            creep_pct = None
        if creep_pct is not None:
            s.creep.update(bal_used, creep_pct)
            c, k = s.creep.th
            k_eff = min(k, -self.K_WEAK)
            target = -c / k_eff
            step = clip(target - s.bal, -self.BAL_STEP, self.BAL_STEP)
            s.bal = round(clip(s.bal + step, -self.BAL_MAX, self.BAL_MAX), 4)
            notes.append(f"balance {s.bal:+.3f} (slope {k:+.1f} %/unit)")
        s.turns += 1
        return ", ".join(notes)

    def learn_lead(self, dirn, coast_deg, stop_rate):
        s = self.side[dirn]
        if stop_rate > 40:
            s.lead = round(clip(0.7 * s.lead + 0.3 * coast_deg / stop_rate, 0.0, 0.4), 4)

    def learn_nudge(self, dirn, ms, moved_deg):
        """moved_deg: how far the pulse turned the car in its own direction (can be ~0 or negative)."""
        if -5 < moved_deg < 30:
            self.side[dirn].nudge.update(ms, moved_deg)

    def learn_drive(self, way, ms, moved_pct):
        if -5 < moved_pct < 40:
            self.drive[way].update(ms, moved_pct)

    # ---------- persistence ----------
    def to_dict(self):
        return {"L": self.side["L"].to_dict(), "R": self.side["R"].to_dict(),
                "drive": {k: v.to_dict() for k, v in self.drive.items()}}

    def load(self, d):
        for k in ("L", "R"):
            if k in d:
                self.side[k].load(d[k])
        for k, v in d.get("drive", {}).items():
            if k in self.drive:
                self.drive[k].load(v)

    def summary(self):
        out = {}
        for k, s in self.side.items():
            out[k] = {"scale": round(s.scale, 4), "lead": round(s.lead, 3), "stag": round(s.stag, 1),
                      "bal": round(s.bal, 3),
                      "creep_slope": round(s.creep.th[1], 1), "creep_at_0": round(s.creep.th[0], 2),
                      "nudge_deg_per_100ms": round(s.nudge.predict(100), 2), "turns": s.turns}
        out["drive_pct_per_100ms"] = {k: round(v.predict(100), 2) for k, v in self.drive.items()}
        return out


# ======================================================================
# Physics plant (simulation only)
# ======================================================================
class CarPlant:
    """4-wheel skid-steer car + gyro + camera looking at tags on a screen. Units: cm, s, rad."""
    WHEELS = ("FL", "RL", "FR", "RR")

    def __init__(self, seed=1, **kw):
        self.rng = random.Random(seed)
        p = dict(
            gain_f={"FL": 0.20, "RL": 0.20, "FR": 0.212, "RR": 0.212},   # cm/s per duty above deadband
            rev_factor={"FL": 0.93, "RL": 0.88, "FR": 0.93, "RR": 0.93},  # reverse is weaker
            dead={"FL": 70, "RL": 72, "FR": 66, "RR": 66},                # kinetic deadband (duty)
            static_extra={"L": 32, "R": 22},                              # extra duty to break away
            tau={"L": 0.12, "R": 0.07}, tau_brake=0.035, track=13.0, slip=1.6,   # right side spins up faster
            icr_x=0.8, cam_x=6.0,                                          # cm ahead of body center
            gyro_gain=1 / 1.005, gyro_noise=0.05, gyro_bias=0.0,
            speed_noise=0.03, break_noise=6.0,
            # camera and screen
            f=879.0, W=640, H=480, D=35.0, tag_side=4.0, tag_z=-2.0,
            tags={1: 6.0, 2: 0.0, 0: -14.0},                               # lateral position (+ = left)
            px_noise=0.3, blur_dps=45.0,
            accel=None, brake_accel=None,                                  # cm/s^2: rate-limited motors
        )
        p.update(kw)
        self.p = p
        self.duty = {w: 0 for w in self.WHEELS}
        self.x = self.y = self.th = 0.0
        self.vL = self.vR = 0.0
        self.gyro_yaw = 0.0
        self.w = 0.0
        self.brk = {"L": 0.0, "R": 0.0}
        self.mu = {"L": 1.0, "R": 1.0}
        self.t = 0.0

    def set_four(self, fl, rl, fr, rr):
        for w, v in zip(self.WHEELS, (fl, rl, fr, rr)):
            self.duty[w] = int(clip(v, -255, 255))

    def set_motors(self, l, r):
        self.set_four(l, l, r, r)

    def _wheel_speed(self, w, u, extra):
        p = self.p
        mag = abs(u) - p["dead"][w] - extra
        if mag <= 0:
            return 0.0
        g = p["gain_f"][w] * (1.0 if u > 0 else p["rev_factor"][w])
        return math.copysign(g * mag, u)

    def _side(self, side, v):
        p = self.p
        ws = ("FL", "RL") if side == "L" else ("FR", "RR")
        cmd = [self.duty[w] for w in ws]
        moving = abs(v) > 0.4
        if not moving and all(c != 0 for c in cmd) and abs(self.brk[side]) < 1e-9:
            self.brk[side] = self.rng.gauss(0, p["break_noise"])         # new breakaway jitter
        if all(c == 0 for c in cmd):
            self.brk[side] = 0.0
        extra = 0 if moving else p["static_extra"][side] + self.brk[side]
        tgt = sum(self._wheel_speed(w, c, extra) for w, c in zip(ws, cmd)) / 2 * self.mu[side]
        braking = all(c == 0 for c in cmd)
        return tgt, (p["tau_brake"] if braking else p["tau"][side])

    def step(self, dt):
        p = self.p
        for s in ("L", "R"):                                               # slow floor variation
            self.mu[s] = clip(self.mu[s] + self.rng.gauss(0, p["speed_noise"]) * math.sqrt(dt)
                              - (self.mu[s] - 1) * dt, 0.85, 1.15)
        tL, tauL = self._side("L", self.vL)
        tR, tauR = self._side("R", self.vR)
        if p["accel"]:
            for sd, tgt in (("L", tL), ("R", tR)):
                v = getattr(self, "v" + sd)
                a = p["brake_accel"] if tgt == 0 or abs(tgt) < abs(v) else p["accel"]
                setattr(self, "v" + sd, v + clip(tgt - v, -a * dt, a * dt))
        else:
            self.vL += (tL - self.vL) * min(1.0, dt / tauL)
            self.vR += (tR - self.vR) * min(1.0, dt / tauR)
        if tL == 0 and abs(self.vL) < 0.3:
            self.vL = 0.0
        if tR == 0 and abs(self.vR) < 0.3:
            self.vR = 0.0
        v = (self.vL + self.vR) / 2
        self.w = (self.vR - self.vL) / (p["slip"] * p["track"])
        vy = p["icr_x"] * self.w                                           # sideways (left) slip
        c, s = math.cos(self.th), math.sin(self.th)
        self.x += (v * c - vy * s) * dt
        self.y += (v * s + vy * c) * dt
        self.th += self.w * dt
        self.gyro_yaw += (math.degrees(self.w) * p["gyro_gain"] + p["gyro_bias"]) * dt
        self.t += dt

    # ---- sensors ----
    def get_yaw(self):
        return (self.gyro_yaw + self.rng.gauss(0, self.p["gyro_noise"]) + 180) % 360 - 180

    def get_gz(self):
        return math.degrees(self.w) * self.p["gyro_gain"] + self.rng.gauss(0, 0.3)

    def cam_pose(self):
        p = self.p
        return (self.x + p["cam_x"] * math.cos(self.th), self.y + p["cam_x"] * math.sin(self.th), self.th)

    def true_rel(self):
        """True camera pose vs the start, in the controller's units (yaw deg + left, x% + right, z% + closer)."""
        cx, cy, th = self.cam_pose()
        x0 = self.p["cam_x"]
        D = self.p["D"] - x0
        return (math.degrees(th), -(cy) / D * 100, (cx - x0) / D * 100)

    def tag_corners(self):
        """{id: 4x2 corners in aruco order TL, TR, BR, BL} for the tags the camera can see."""
        p = self.p
        if abs(math.degrees(self.w)) > p["blur_dps"]:
            return {}
        cx, cy, th = self.cam_pose()
        c, s = math.cos(th), math.sin(th)
        out = {}
        h = p["tag_side"] / 2
        for tid, ty in p["tags"].items():
            pts = []
            for dy, dz in ((h, h), (-h, h), (-h, -h), (h, -h)):
                X, Y, Z = p["D"], ty + dy, p["tag_z"] + dz
                df = (X - cx) * c + (Y - cy) * s
                dl = -(X - cx) * s + (Y - cy) * c
                if df < 1:
                    break
                u = p["f"] * (-dl) / df + p["W"] / 2 + self.rng.gauss(0, p["px_noise"])
                v = p["f"] * (-Z) / df + p["H"] / 2 + self.rng.gauss(0, p["px_noise"])
                if not (2 < u < p["W"] - 2 and 2 < v < p["H"] - 2):
                    break
                pts.append((u, v))
            if len(pts) == 4:
                out[tid] = pts
        return out

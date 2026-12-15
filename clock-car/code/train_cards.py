#!/usr/bin/env python3
r"""
Train the card recognizer (laptop). Classes: nothing, 12, 3, 6, 9.

Input:  the dataset zip from the board's review page (http://127.0.0.1:8000/cards -> Download dataset zip)
Output: cards.onnx + cards_labels.json (copy both to ~/cardbot/ on the board), mistakes.png,
        cards.pt (the same weights for PyTorch, used by gradcam_cards.py; stays on the laptop)

Install once:  python -m pip install torch numpy opencv-python onnx
Run:           python train_cards.py                    (uses the newest cards_*.zip in Downloads)
               python train_cards.py --data path\to\cards_1211-1600.zip --epochs 40
               python train_cards.py --all              (after you're happy: train on every sweep, no test split)

Honest testing: whole sweeps are held out for the test set, so the score is on sweeps the network never saw.
"""
import argparse
import glob
import json
import os
import random
import time
import warnings
import zipfile

import cv2
import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore", category=DeprecationWarning)

CLASSES = ["nothing", "12", "3", "6", "9"]
IN = 64                 # network input size
CARD_FRAC = 1 / 1.15    # the card fills this much of each saved crop (matches CROP_PAD on the board)
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------- data ----------------
def find_zip():
    pats = [os.path.join(os.path.expanduser("~"), "Downloads", "cards_*.zip"), os.path.join(HERE, "cards_*.zip")]
    zips = [z for p in pats for z in glob.glob(p)]
    if not zips:
        raise SystemExit("no cards_*.zip found in Downloads or this folder. Use --data path\\to\\file.zip")
    return max(zips, key=os.path.getmtime)


def load(path):
    items, meta = [], {}
    def add(name, data):
        parts = name.replace("\\", "/").split("/")
        if len(parts) < 2 or parts[-2] not in CLASSES or not name.endswith(".png"):
            return
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            items.append((CLASSES.index(parts[-2]), parts[-1].split("_")[0], img))
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if n.endswith("card_meta.json"):
                    meta = json.loads(z.read(n))
                else:
                    add(n, z.read(n))
    else:
        for root, _, files in os.walk(path):
            for f in files:
                p = os.path.join(root, f)
                if f == "card_meta.json":
                    meta = json.load(open(p))
                else:
                    add(os.path.relpath(p, path), open(p, "rb").read())
    return items, meta


def split(items, test_frac=0.2, seed=0):
    """Hold out whole sweeps (sessions) per class. Falls back to random images if a class has one sweep."""
    rng = random.Random(seed)
    train, test = [], []
    for c in range(len(CLASSES)):
        its = [it for it in items if it[0] == c]
        sessions = sorted({it[1] for it in its})
        if len(sessions) >= 2:
            k = max(1, round(len(sessions) * test_frac))
            held = set(rng.sample(sessions, k))
            test += [it for it in its if it[1] in held]
            train += [it for it in its if it[1] not in held]
        else:
            if its:
                print(f"  note: {CLASSES[c]} has only one sweep, so its test images are random (less honest)")
            rng.shuffle(its)
            k = int(len(its) * test_frac)
            test += its[:k]
            train += its[k:]
    return train, test


def view(img, aug, rng):
    """96x96 saved crop -> 64x64 network input. aug=True adds random shift/scale/tilt/lighting/blur/noise."""
    S = img.shape[0]
    side = S * CARD_FRAC
    cx = cy = S / 2
    ang = 0.0
    if aug:
        side *= rng.uniform(0.88, 1.12)
        cx += rng.uniform(-0.08, 0.08) * side
        cy += rng.uniform(-0.08, 0.08) * side
        ang = rng.uniform(-7, 7)                 # small only: big tilts turn 6 into 9
    M = cv2.getRotationMatrix2D((cx, cy), ang, IN / side)
    M[0, 2] += IN / 2 - cx
    M[1, 2] += IN / 2 - cy
    out = cv2.warpAffine(img, M, (IN, IN), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    if aug:
        out = out * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25)
        if rng.random() < 0.3:
            out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 1.3))
        if rng.random() < 0.5:
            out += np.random.normal(0, rng.uniform(2, 6), out.shape).astype(np.float32)
        out = np.clip(out, 0, 255)
    return out


# ---------------- model ----------------
class CardNet(nn.Module):
    """Small CNN. Takes raw 0-255 grayscale 64x64 (normalizes inside, so the board code stays simple)."""

    def __init__(self, n=len(CLASSES)):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 64))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(64, n))

    def forward(self, x):
        return self.head(self.f((x / 255.0 - 0.5) / 0.25))


def batches(data, bs, aug, rng, shuffle=True):
    idx = list(range(len(data)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        chunk = [data[j] for j in idx[i:i + bs]]
        x = np.stack([view(it[2], aug, rng) for it in chunk])[:, None]
        y = np.array([it[0] for it in chunk])
        yield torch.from_numpy(x), torch.from_numpy(y)


def evaluate(net, data, rng):
    net.eval()
    preds, ys = [], []
    with torch.no_grad():
        for x, y in batches(data, 256, False, rng, shuffle=False):
            preds.append(net(x).argmax(1).numpy())
            ys.append(y.numpy())
    return np.concatenate(preds), np.concatenate(ys)


def confusion(p, y):
    n = len(CLASSES)
    cm = np.zeros((n, n), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    w = max(len(c) for c in CLASSES) + 2
    print("  rows = true, columns = predicted")
    print(" " * w + "".join(c.rjust(w) for c in CLASSES) + "   correct")
    for i, c in enumerate(CLASSES):
        tot = cm[i].sum()
        rec = f"{100 * cm[i, i] / tot:5.1f}%" if tot else "   --"
        print(c.rjust(w) + "".join(str(v).rjust(w) for v in cm[i]) + f"   {rec} of {tot}")
    return cm


def mistakes_sheet(data, p, y, path):
    bad = [(data[i][2], y[i], p[i]) for i in range(len(y)) if y[i] != p[i]][:60]
    if not bad:
        if os.path.exists(path):
            os.remove(path)
        return 0
    tiles = []
    for img, t, q in bad:
        tile = cv2.cvtColor(cv2.resize(img, (96, 96)), cv2.COLOR_GRAY2BGR)
        cv2.rectangle(tile, (0, 76), (96, 96), (255, 255, 255), -1)
        cv2.putText(tile, f"{CLASSES[t]}>{CLASSES[q]}", (3, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1)
        tiles.append(tile)
    while len(tiles) % 10:
        tiles.append(np.full((96, 96, 3), 255, np.uint8))
    rows = [np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)]
    cv2.imwrite(path, np.vstack(rows))
    return len(bad)


def export(net, out_dir, test_items, rng):
    net.eval()
    path = os.path.join(out_dir, "cards.onnx")
    dummy = torch.zeros(1, 1, IN, IN)
    try:
        torch.onnx.export(net, dummy, path, input_names=["image"], output_names=["logits"],
                          opset_version=13, dynamo=False)
    except TypeError:
        torch.onnx.export(net, dummy, path, input_names=["image"], output_names=["logits"], opset_version=13)
    # check the board's way of running it (OpenCV dnn) gives the same answers
    cvnet = cv2.dnn.readNetFromONNX(path)
    worst = 0.0
    for it in test_items[:20]:
        x = view(it[2], False, rng)
        cvnet.setInput(x[None, None].astype(np.float32))
        a = cvnet.forward().ravel()
        with torch.no_grad():
            b = net(torch.from_numpy(x[None, None])).numpy().ravel()
        worst = max(worst, float(np.abs(a - b).max()))
    return path, worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="dataset zip (or folder); default = newest cards_*.zip in Downloads")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--all", action="store_true", help="train on every sweep (no test split)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    path = args.data or find_zip()
    print(f"loading {path}")
    items, meta = load(path)
    counts = {c: sum(1 for it in items if it[0] == i) for i, c in enumerate(CLASSES)}
    sweeps = {c: len({it[1] for it in items if it[0] == i}) for i, c in enumerate(CLASSES)}
    print("  crops:  " + ", ".join(f"{c} {counts[c]} ({sweeps[c]} sweeps)" for c in CLASSES))
    missing = [c for c in CLASSES if counts[c] == 0]
    if missing:
        raise SystemExit(f"no crops for {missing}. Collect those first.")

    if args.all:
        train, test = items, []
    else:
        train, test = split(items, seed=args.seed)
    print(f"  train {len(train)}, test {len(test)}")

    freq = np.bincount([it[0] for it in train], minlength=len(CLASSES)).astype(np.float32)
    weights = torch.tensor((freq.sum() / np.maximum(freq, 1)) ** 0.5, dtype=torch.float32)
    weights /= weights.mean()
    net = CardNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    lossf = nn.CrossEntropyLoss(weight=weights)
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        net.train()
        tot, n = 0.0, 0
        for x, y in batches(train, 64, True, rng):
            opt.zero_grad()
            loss = lossf(net(x), y)
            loss.backward()
            opt.step()
            tot += float(loss) * len(y)
            n += len(y)
        sched.step()
        msg = f"epoch {ep:2d}/{args.epochs}  loss {tot / n:.3f}"
        if test and (ep % 5 == 0 or ep == args.epochs):
            p, y = evaluate(net, test, rng)
            msg += f"   test accuracy {100 * (p == y).mean():.1f}%"
        print(msg + f"   ({time.time() - t0:.0f} s)")

    acc = None
    if test:
        p, y = evaluate(net, test, rng)
        acc = float((p == y).mean())
        print(f"\nheld-out sweeps: {100 * acc:.1f}% correct")
        confusion(p, y)
        nbad = mistakes_sheet(test, p, y, os.path.join(HERE, "mistakes.png"))
        if nbad:
            print(f"  {nbad} mistakes saved to mistakes.png (true>predicted). Send it over if anything looks odd.")
    onnx_path, diff = export(net, HERE, test or train, rng)
    torch.save(net.state_dict(), os.path.join(HERE, "cards.pt"))      # PyTorch weights, for gradcam_cards.py
    labels = {"classes": CLASSES, "input": IN, "window_scale": 1.0, "trained": time.strftime("%Y-%m-%d %H:%M"),
              "test_accuracy": acc, "crops": counts, "sweeps": sweeps,
              "deg_per_px": meta.get("deg_per_px"), "box_w": meta.get("box_w"), "box_h": meta.get("box_h"),
              "band_y": meta.get("band_y")}
    with open(os.path.join(HERE, "cards_labels.json"), "w") as f:
        json.dump(labels, f, indent=1)
    print(f"\nsaved {onnx_path} and cards_labels.json (OpenCV check: max difference {diff:.5f}, should be tiny)")
    print("next: copy cards.onnx and cards_labels.json to ~/cardbot/ on the board")


if __name__ == "__main__":
    main()

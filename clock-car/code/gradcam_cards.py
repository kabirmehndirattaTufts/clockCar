#!/usr/bin/env python3
r"""
Grad-CAM for the card network: heat maps of the pixels that pushed it toward its answer.

Run on the laptop, in the clockcar-laptop folder, after train_cards.py (it needs cards.pt):
    python gradcam_cards.py --data .\cards_clean_1213.zip

Makes (all on sweeps the network never trained on):
  gradcam_grid.png    6 examples per class: the crop, then the heat map for the class it chose
  gradcam_6v9.png     the same card scored two ways: "where is the 6?" vs "where is the 9?"
  gradcam_nothing.png "nothing" crops, including half-cards at the frame edge: what made it say nothing
  gradcam_sweep.mp4   one held-out sweep per card, frame by frame: card | half card | background (about 1 min)

How it works (same chain rule as training, used to explain instead of learn):
  1. run a crop forward, keep the last conv layer's feature maps A_k (8x8 each, 64 of them)
  2. backpropagate from the chosen class's score y_c to those maps
  3. average each map's gradient into one importance weight  a_k = mean(dy_c / dA_k)
  4. heat map = ReLU(sum_k a_k * A_k), scaled up to the image size
"""
import argparse
import os
import random

import cv2
import numpy as np
import torch

import train_cards as tc

HERE = os.path.dirname(os.path.abspath(__file__))
SHOW = 160                     # pixels per tile in the output images


FPS = 3                        # video frames per second (slow enough to read the heat maps)


def load_named(path):
    """{(class, session, stop, frame, kind): image} with kind 'card', 'p' (half card) or 'n0'.. (background)."""
    import zipfile
    out = {}
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            parts = n.replace("\\", "/").split("/")
            if len(parts) < 2 or parts[-2] not in tc.CLASSES or not n.endswith(".png"):
                continue
            bits = parts[-1][:-4].split("_")          # session_stop_frame[_n0|_p]
            if len(bits) < 3:
                continue
            kind = bits[3] if len(bits) > 3 else "card"
            img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                out[(tc.CLASSES.index(parts[-2]), bits[0], int(bits[1]), int(bits[2]), kind)] = img
    return out


class GradCAM:
    def __init__(self, net, layer):
        self.net, self.acts, self.grads = net, None, None
        layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0]))

    def __call__(self, x, cls=None):
        """x: 64x64 float32 (0-255). Returns (heat 64x64 in 0..1, chosen class, probabilities)."""
        self.net.zero_grad()
        out = self.net(torch.from_numpy(x)[None, None])
        prob = torch.softmax(out, 1)[0].detach().numpy()
        c = int(prob.argmax()) if cls is None else cls
        out[0, c].backward()
        w = self.grads[0].mean(dim=(1, 2))                       # one importance weight per feature map
        cam = torch.relu((w[:, None, None] * self.acts[0]).sum(0)).detach().numpy()
        cam = cv2.resize(cam, (tc.IN, tc.IN), interpolation=cv2.INTER_CUBIC)
        cam = np.clip(cam, 0, None)
        return cam / (cam.max() + 1e-8), c, prob


def tile(x, cam, text, sub=""):
    """Grayscale input with the heat map on top, plus a label strip."""
    g = cv2.cvtColor(cv2.resize(x.astype(np.uint8), (SHOW, SHOW), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    if cam is not None:
        h = cv2.applyColorMap((cv2.resize(cam, (SHOW, SHOW)) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        g = cv2.addWeighted(g, 0.5, h, 0.5, 0)
    strip = np.full((34, SHOW, 3), 255, np.uint8)
    cv2.putText(strip, text, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)
    if sub:
        cv2.putText(strip, sub, (6, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
    return np.vstack([g, strip])


def grid(rows, gap=6):
    w = max(len(r) for r in rows)
    blank = np.full_like(rows[0][0], 255)
    lines = []
    for r in rows:
        r = r + [blank] * (w - len(r))
        lines.append(np.hstack([np.hstack([t, np.full((t.shape[0], gap, 3), 255, np.uint8)]) for t in r]))
    return np.vstack([np.vstack([ln, np.full((gap, ln.shape[1], 3), 255, np.uint8)]) for ln in lines])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="dataset zip (default: newest cards_*.zip)")
    ap.add_argument("--model", default=os.path.join(HERE, "cards.pt"))
    ap.add_argument("--per-class", type=int, default=6)
    args = ap.parse_args()

    if not os.path.exists(args.model):
        raise SystemExit("no cards.pt yet: run train_cards.py once (it now saves cards.pt too)")
    net = tc.CardNet()
    net.load_state_dict(torch.load(args.model, map_location="cpu"))
    net.eval()
    cam = GradCAM(net, net.f[3][2])                              # last conv block, after ReLU (8x8 maps)

    items, _ = tc.load(args.data or tc.find_zip())
    _, test = tc.split(items)                                    # same held-out sweeps as training used
    rng = random.Random(1)
    print(f"{len(test)} held-out crops")

    def spread(its, n):
        """n crops spread evenly through the held-out sweeps (random picks were often near-duplicates)."""
        its = sorted(its, key=lambda it: it[1])
        if len(its) <= n:
            return its
        step = len(its) / n
        return [its[int(i * step + step / 2)] for i in range(n)]

    def run(img, cls=None):
        x = tc.view(img, False, rng)
        heat, c, prob = cam(x, cls)
        return x, heat, c, prob

    # 1) grid: examples per class
    rows = []
    for ci, name in enumerate(tc.CLASSES):
        its = [it for it in test if it[0] == ci]
        if not its:
            continue
        pick = spread(its, args.per_class)
        row = []
        for it in pick:
            x, heat, c, prob = run(it[2])
            mark = "ok" if c == ci else "WRONG"
            row.append(tile(x, heat, f"true {name}: said {tc.CLASSES[c]}", f"{100 * prob[c]:.0f}% sure  ({mark})"))
        rows.append(row)
    cv2.imwrite(os.path.join(HERE, "gradcam_grid.png"), grid(rows))

    # 2) 6 vs 9: same card, two questions
    rows = []
    for ci in (tc.CLASSES.index("6"), tc.CLASSES.index("9")):
        for it in spread([it for it in test if it[0] == ci], 3):
            x, _, _, prob = run(it[2])
            row = [tile(x, None, f"a {tc.CLASSES[ci]} card", "input")]
            for q in ("6", "9"):
                _, heat, _, p = run(it[2], tc.CLASSES.index(q))
                row.append(tile(x, heat, f'evidence for "{q}"', f"{100 * p[tc.CLASSES.index(q)]:.1f}% {q}"))
            rows.append(row)
    cv2.imwrite(os.path.join(HERE, "gradcam_6v9.png"), grid(rows))

    # 3) "nothing": partial cards and background
    noth = [it for it in test if it[0] == 0]
    pick = spread(noth, 18)
    tiles = []
    for it in pick:
        x, heat, c, prob = run(it[2])
        tiles.append(tile(x, heat, f"said {tc.CLASSES[c]}", f"{100 * prob[c]:.0f}% sure"))
    cv2.imwrite(os.path.join(HERE, "gradcam_nothing.png"), grid([tiles[i:i + 6] for i in range(0, len(tiles), 6)]))

    # 4) video: one held-out sweep per card, frame by frame in capture order.
    #    Each frame: the card crop | the half-card slice at the frame edge | a background patch, each with its heat map.
    named = load_named(args.data or tc.find_zip())
    held = {c: {it[1] for it in test if it[0] == c} for c in range(len(tc.CLASSES))}
    path = os.path.join(HERE, "gradcam_sweep.mp4")
    W, H = SHOW * 3 + 12, SHOW + 34 + 40
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    blank = np.full((SHOW + 34, SHOW, 3), 245, np.uint8)
    total = 0
    for cname in ("12", "3", "6", "9"):
        ci = tc.CLASSES.index(cname)
        sess = sorted(held[ci])
        if not sess:
            continue
        fair = [x for x in sess if x in held[0]]
        s = fair[0] if fair else sess[0]      # prefer a sweep whose background crops were held out too
        both = s in held[0]
        frames = {}
        for (cls, sname, stop, fr, kind), img in named.items():
            if sname == s and kind in ("card", "p", "n0"):
                frames.setdefault((stop, fr), {})[kind] = img
        title = np.full((H, W, 3), 255, np.uint8)
        cv2.putText(title, f"card {cname}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3, cv2.LINE_AA)
        cv2.putText(title, f"held-out sweep {s}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (80, 80, 80), 1, cv2.LINE_AA)
        cv2.putText(title, "card crop  |  half card at the frame edge  |  background", (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 80, 80), 1, cv2.LINE_AA)
        if not both:
            cv2.putText(title, "(the half-card and background crops of this sweep were in training)", (20, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1, cv2.LINE_AA)
        for _ in range(int(FPS * 2.5)):
            vw.write(title)
        keep = [k for k in sorted(frames) if "card" in frames[k] or "p" in frames[k]]   # skip background-only stops
        for key in keep:
            panels = []
            for kind, what in (("card", "card"), ("p", "half card"), ("n0", "background")):
                img = frames[key].get(kind)
                if img is None:
                    panels.append(blank)
                    continue
                x, heat, c, prob = run(img)
                panels.append(tile(x, heat, f"{what}: said {tc.CLASSES[c]}", f"{100 * prob[c]:.0f}% sure"))
            row = np.hstack([np.hstack([p_, np.full((SHOW + 34, 6, 3), 255, np.uint8)]) for p_ in panels])[:, :W]
            head = np.full((40, W, 3), 255, np.uint8)
            cv2.putText(head, f"card {cname}   stop {key[0]}, frame {key[1]}", (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (20, 20, 20), 1, cv2.LINE_AA)
            vw.write(np.vstack([head, row]))
            total += 1
    vw.release()
    try:
        import subprocess
        tmp = path.replace(".mp4", "_h264.mp4")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", path, "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "20", "-pix_fmt", "yuv420p", tmp], check=True)
        os.replace(tmp, path)
    except Exception:
        print("  (no ffmpeg: the video may not play in Notion. Convert it, or open it in VLC.)")
    print(f"gradcam_sweep.mp4: {total} frames over 4 sweeps, about {total / FPS + 10:.0f} s")
    print("saved gradcam_grid.png, gradcam_6v9.png, gradcam_nothing.png")


if __name__ == "__main__":
    main()

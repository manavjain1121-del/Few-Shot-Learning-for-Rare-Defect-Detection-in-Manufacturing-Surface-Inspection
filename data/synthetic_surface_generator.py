"""Procedural manufacturing surface dataset generator with pixel-accurate defect masks.

Generates realistic industrial surface textures (brushed alloy, machined disk, PCB substrate,
woven carbon fiber) along with rare defect morphologies so the pipeline runs end-to-end
even before downloading MVTec AD or NEU-CLS.
"""

import argparse
import json
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def _brushed_metal_base(size: int, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(148, 12, (size, size)).astype(np.float32)
    kernel = np.ones((1, 21), np.float32) / 21.0
    streaks = cv2.filter2D(noise, -1, kernel)
    grad = np.linspace(-10, 10, size, dtype=np.float32)[None, :]
    img = np.clip(streaks + grad, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _pcb_substrate_base(size: int, rng: np.random.Generator) -> np.ndarray:
    canvas = np.full((size, size, 3), (48, 108, 42), dtype=np.uint8)
    # Draw copper traces and SMD pads
    for y in range(24, size - 24, 32):
        cv2.line(canvas, (16, y), (size - 16, y), (58, 138, 52), 2)
    for x in range(44, size - 44, 48):
        cv2.rectangle(canvas, (x - 10, 88), (x + 10, 168), (195, 202, 208), -1)
        cv2.rectangle(canvas, (x - 10, 88), (x + 10, 168), (130, 136, 142), 1)
    jitter = rng.normal(0, 4, canvas.shape).astype(np.int16)
    return np.clip(canvas.astype(np.int16) + jitter, 0, 255).astype(np.uint8)


def _carbon_weave_base(size: int, rng: np.random.Generator) -> np.ndarray:
    canvas = np.zeros((size, size), dtype=np.float32)
    tile = 16
    for y in range(0, size, tile):
        for x in range(0, size, tile):
            parity = ((x // tile) + (y // tile)) % 2
            val = 82.0 if parity == 0 else 56.0
            canvas[y : y + tile, x : x + tile] = val
    noise = rng.normal(0, 6, (size, size)).astype(np.float32)
    img = np.clip(canvas + noise, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def generate_sample(
    defect_class: str, size: int = 256, rng: np.random.Generator = None
) -> Tuple[np.ndarray, np.ndarray]:
    if rng is None:
        rng = np.random.default_rng()

    mask = np.zeros((size, size), dtype=np.uint8)

    if defect_class == "nominal":
        img = _brushed_metal_base(size, rng)
        return img, mask

    if defect_class == "hairline_crack":
        img = _brushed_metal_base(size, rng)
        pts = []
        x = int(rng.integers(30, 60))
        y = int(rng.integers(40, size - 40))
        for _ in range(18):
            pts.append((x, y))
            x += int(rng.integers(8, 14))
            y += int(rng.integers(-9, 10))
            x = int(np.clip(x, 8, size - 8))
            y = int(np.clip(y, 8, size - 8))
        for p1, p2 in zip(pts[:-1], pts[1:]):
            cv2.line(img, p1, p2, (28, 28, 32), 2, lineType=cv2.LINE_AA)
            cv2.line(mask, p1, p2, 255, 5)
        return img, mask

    if defect_class == "micro_pitting":
        img = _brushed_metal_base(size, rng)
        cx, cy = int(rng.integers(72, size - 72)), int(rng.integers(72, size - 72))
        for _ in range(int(rng.integers(14, 24))):
            px = int(np.clip(cx + rng.normal(0, 26), 16, size - 16))
            py = int(np.clip(cy + rng.normal(0, 26), 16, size - 16))
            r = int(rng.integers(2, 6))
            cv2.circle(img, (px, py), r, (24, 26, 30), -1)
            cv2.circle(mask, (px, py), r + 2, 255, -1)
        return img, mask

    if defect_class == "solder_bridge":
        img = _pcb_substrate_base(size, rng)
        x1 = int(rng.choice([44, 92, 140]))
        x2 = x1 + 48
        ym = int(rng.integers(108, 148))
        cv2.line(img, (x1 + 6, ym), (x2 - 6, ym), (218, 224, 232), 14, lineType=cv2.LINE_AA)
        cv2.line(img, (x1 + 6, ym - 2), (x2 - 6, ym - 2), (242, 245, 248), 4)
        cv2.rectangle(mask, (x1, ym - 12), (x2, ym + 12), 255, -1)
        return img, mask

    if defect_class == "weave_delamination":
        img = _carbon_weave_base(size, rng)
        cx, cy = int(rng.integers(76, size - 76)), int(rng.integers(76, size - 76))
        cv2.ellipse(img, (cx, cy), (34, 22), float(rng.integers(0, 180)), 0, 360, (175, 178, 182), -1)
        for _ in range(25):
            ang = rng.uniform(0, 2 * np.pi)
            p1 = (int(cx + np.cos(ang) * 10), int(cy + np.sin(ang) * 10))
            p2 = (int(cx + np.cos(ang) * 38), int(cy + np.sin(ang) * 28))
            cv2.line(img, p1, p2, (215, 218, 220), 1)
        cv2.ellipse(mask, (cx, cy), (36, 24), 0, 0, 360, 255, -1)
        return img, mask

    if defect_class == "oil_inclusion":
        img = _brushed_metal_base(size, rng)
        cx, cy = int(rng.integers(70, size - 70)), int(rng.integers(70, size - 70))
        overlay = img.copy()
        cv2.ellipse(overlay, (cx, cy), (38, 26), float(rng.integers(0, 180)), 0, 360, (68, 86, 108), -1)
        img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)
        cv2.ellipse(mask, (cx, cy), (38, 26), 0, 0, 360, 255, -1)
        return img, mask

    raise ValueError(f"Unknown defect class: {defect_class}")


def build_dataset(out_dir: Path, samples_per_class: int = 30, size: int = 256, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    classes = [
        "nominal",
        "hairline_crack",
        "micro_pitting",
        "solder_bridge",
        "weave_delamination",
        "oil_inclusion",
    ]
    manifest = {"classes": classes, "image_size": size, "samples": []}

    for cls in classes:
        cls_dir = out_dir / "images" / cls
        msk_dir = out_dir / "masks" / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        msk_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(samples_per_class):
            img, msk = generate_sample(cls, size=size, rng=rng)
            img_path = cls_dir / f"{cls}_{idx:04d}.png"
            msk_path = msk_dir / f"{cls}_{idx:04d}.png"
            cv2.imwrite(str(img_path), img)
            cv2.imwrite(str(msk_path), msk)
            manifest["samples"].append(
                {"class": cls, "image": str(img_path), "mask": str(msk_path)}
            )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Generated {len(manifest['samples'])} inspection samples in {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, default=Path("./dataset"))
    parser.add_argument("--samples_per_class", type=int, default=30)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_dataset(args.out_dir, args.samples_per_class, args.size, args.seed)

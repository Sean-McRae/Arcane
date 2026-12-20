#!/usr/bin/env python3
"""Build the animated Arcane banner GIF from scratch with Pillow + NumPy.

Usage: python3 docs/brand/make_banner_gif.py [output.gif]
"""
import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1200, 375
FRAMES = 40
DURATION_MS = 90

ROOT = Path(__file__).resolve().parent
FONT_SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
FONT_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_SANS_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

CYAN = (95, 228, 255)
VIOLET = (140, 115, 255)
MAGENTA = (224, 107, 255)
WHITE = (240, 236, 255)


def lerp(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def arcane_gradient(t):
    """t in [0,1] -> cyan -> violet -> magenta."""
    if t < 0.5:
        return lerp(CYAN, VIOLET, t / 0.5)
    return lerp(VIOLET, MAGENTA, (t - 0.5) / 0.5)


def make_background():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = x / W, y / H
    # base diagonal gradient deep navy -> indigo -> dark teal
    c0 = np.array([5, 3, 20], dtype=np.float32)
    c1 = np.array([18, 9, 52], dtype=np.float32)
    c2 = np.array([8, 20, 56], dtype=np.float32)
    t = np.clip(u * 0.65 + v * 0.55, 0, 1)[..., None]
    a = np.clip(t * 2.0, 0, 1)
    b = np.clip(t * 2.0 - 1.0, 0, 1)
    base = c0 * (1 - a) + c1 * a
    base = base * (1 - b) + c2 * b
    # radial glow helper
    def glow(cx, cy, rx, ry, color, strength):
        d = ((u - cx) / rx) ** 2 + ((v - cy) / ry) ** 2
        g = np.exp(-d * 2.2) * strength
        return color[None, None, :] * g[..., None]
    base += glow(0.80, 0.45, 0.38, 0.55, np.array([110, 70, 240], np.float32), 0.75)
    base += glow(0.18, 0.95, 0.42, 0.40, np.array([30, 140, 210], np.float32), 0.45)
    base += glow(0.96, 0.05, 0.25, 0.30, np.array([190, 80, 220], np.float32), 0.35)
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB")


def text_gradient_mask(mask, colors):
    w, h = mask.size
    grad = np.zeros((h, w, 3), dtype=np.uint8)
    for x in range(w):
        t = x / max(1, w - 1)
        grad[:, x, :] = arcane_gradient(t + 0.02)
    g = Image.fromarray(grad, "RGB")
    out = Image.new("RGB", (w, h), (0, 0, 0))
    out.paste(g, (0, 0), mask)
    return out


def draw_sigil(size, phase, glow_strength=1.0):
    s = size * 2
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = cy = s // 2
    palette = [CYAN, VIOLET, MAGENTA, VIOLET]
    # outer rune ring arcs (rotate with phase)
    for i in range(8):
        a0 = math.degrees(phase) + i * 45 + 8
        a1 = a0 + 27
        r = s * 0.42
        col = palette[i % 4]
        d.arc([cx - r, cy - r, cx + r, cy + r], a0, a1, fill=col + (235,), width=max(2, s // 110))
    # dotted ring rotating opposite
    r = s * 0.365
    for i in range(64):
        a = -math.degrees(phase) * 0.7 + i * (360 / 64)
        px = cx + r * math.cos(math.radians(a))
        py = cy + r * math.sin(math.radians(a))
        rr = max(1, s // 220)
        d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(190, 170, 255, 120))
    # star polygon (8 points), gently breathing
    breathe = 1.0 + 0.04 * math.sin(phase * 2)
    pts = []
    R1 = s * 0.36 * breathe
    R2 = s * 0.15 * breathe
    for i in range(16):
        ang = math.radians(-90 + i * 22.5 + 0)
        rr = R1 if i % 2 == 0 else R2
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    d.polygon(pts, fill=(110, 80, 230, 28))
    d.line(pts + [pts[0]], fill=VIOLET + (220,), width=max(2, s // 90), joint="curve")
    # inner diamond
    R = s * 0.23
    d.polygon([(cx, cy - R), (cx + R, cy), (cx, cy + R), (cx - R, cy)],
              outline=(200, 180, 255, 190), width=max(1, s // 160))
    # core orb (pulse)
    pulse = 1.0 + 0.08 * math.sin(phase * 2.4)
    rc = s * 0.095 * pulse
    for k in range(10, 0, -1):
        rr = rc * k / 6
        alpha = int(14 * glow_strength * (1 - k / 11))
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(130, 100, 255, alpha))
    d.ellipse([cx - rc, cy - rc, cx + rc, cy + rc], fill=(235, 248, 255, 245))
    d.ellipse([cx - rc * 0.55, cy - rc * 0.55, cx + rc * 0.55, cy + rc * 0.55],
              fill=(150, 220, 255, 235))
    # orbit sparks
    for i, rad in enumerate((s * 0.42, s * 0.30, s * 0.47)):
        ang = phase * (1.0 + i * 0.35) + i * 2.1
        rr = rad * (1 + 0.03 * math.sin(phase * 2 + i))
        px = cx + rr * math.cos(ang)
        py = cy + rr * math.sin(ang)
        d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(215, 245, 255, 255))
    glow = img.filter(ImageFilter.GaussianBlur(max(2, s // 90)))
    out = Image.alpha_composite(glow, img)
    return out.resize((size, size), Image.LANCZOS)


def build():
    random.seed(7)
    particles = []
    for _ in range(70):
        particles.append({
            "x": random.uniform(0, W), "y": random.uniform(0, H),
            "r": random.uniform(0.6, 2.1), "speed": random.uniform(0.15, 0.7),
            "phase": random.uniform(0, math.tau), "tw": random.uniform(0.5, 2.0),
            "col": random.choice([(240, 236, 255), (160, 220, 255), (220, 170, 255)]),
        })

    bg = make_background().convert("RGBA")

    # static text layer
    text = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(text)
    f_word = ImageFont.truetype(FONT_SERIF, 104)
    f_eye = ImageFont.truetype(FONT_SANS_B, 13)
    f_sub = ImageFont.truetype(FONT_SANS, 17)
    f_chip = ImageFont.truetype(FONT_SANS_B, 12)

    # logo mark is drawn per frame with pulse; wordmark text static
    # gradient wordmark mask
    mask = Image.new("L", (W, H), 0)
    md = ImageDraw.Draw(mask)
    md.text((236, 108), "ARCANE", font=f_word, fill=255)
    word = text_gradient_mask(mask, None)
    word_rgba = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    word_rgba.putalpha(mask)
    # recolor using gradient: text_gradient_mask gave RGB on black, use as RGB and mask alpha
    glow_mask = mask.filter(ImageFilter.GaussianBlur(9))
    glow_rgba = Image.new("RGBA", (W, H), (120, 90, 255, 0))
    glow_rgba.putalpha(glow_mask.point(lambda p: int(p * 0.55)))
    text.alpha_composite(glow_rgba)
    grad_rgb = text_gradient_mask(mask, None).convert("RGB")
    word_layer = grad_rgb.convert("RGBA")
    word_layer.putalpha(mask)
    text.alpha_composite(word_layer)
    # slightly brighter overlay for legibility
    bright = Image.new("RGBA", (W, H), (255, 255, 255, 0))
    bright.putalpha(mask.point(lambda p: int(p * 0.18)))
    text.alpha_composite(bright)

    d = ImageDraw.Draw(text)
    d.text((238, 230), "ARCANE-NATIVE INFERENCE FOR AMD STRIX HALO",
           font=f_eye, fill=(191, 233, 255, 255))
    # divider line
    for x in range(238, 860):
        t = (x - 238) / 622
        col = arcane_gradient(t)
        alpha = int(255 * math.sin(math.pi * min(1, t * 1.15)))
        d.point((x, 252), fill=col + (alpha,))
    d.text((238, 268), "Lossless speculation  ·  1M context  ·  Tiered state cache",
           font=f_sub, fill=(217, 210, 245, 255))
    d.text((238, 294), "EXL3 & FP8 on Radeon 8060S  ·  OpenAI + Anthropic API",
           font=f_sub, fill=(185, 176, 221, 255))

    chips = [("QWEN4-35B-A3B", 176, (107, 76, 214)), ("EXL3 · FP8", 116, (77, 127, 224)),
             ("GFX1151 · ROCm", 142, (157, 94, 224)), ("OPENAI + ANTHROPIC", 176, (87, 185, 232))]
    x = 238
    for label, w, col in chips:
        d.rounded_rectangle([x, 322, x + w, 350], radius=14, fill=(27, 17, 71, 210),
                            outline=col + (190,), width=1)
        tw = d.textlength(label, font=f_chip)
        d.text((x + (w - tw) / 2, 329), label, font=f_chip, fill=(210, 238, 255, 255))
        x += w + 12

    frames = []
    for frame in range(FRAMES):
        phase = frame / FRAMES * math.tau
        img = bg.copy()

        # floating particles with twinkle + slow drift
        part = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        pd = ImageDraw.Draw(part)
        for pt in particles:
            px = (pt["x"] + phase * pt["speed"] * 8) % W
            py = (pt["y"] + math.sin(phase + pt["phase"]) * 4) % H
            tw = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(phase * pt["tw"] + pt["phase"]))
            r = pt["r"]
            pd.ellipse([px - r, py - r, px + r, py + r],
                       fill=pt["col"] + (int(200 * tw),))
        img.alpha_composite(part)

        # large sigil on the right (rotating arcs, pulsing core)
        sig = draw_sigil(430, phase)
        img.alpha_composite(sig, (1000 - 215, 188 - 215))

        # left logo mark (smaller, pulsing glow)
        mark = draw_sigil(126, -phase * 0.8)
        img.alpha_composite(mark, (84, 112))

        img.alpha_composite(text)

        # corner brackets
        cd = ImageDraw.Draw(img)
        for (bx, by, sx, sy) in [(24, 26, 1, 1), (W - 24, 26, -1, 1),
                                 (24, H - 26, 1, -1), (W - 24, H - 26, -1, -1)]:
            cd.line([(bx, by), (bx + sx * 22, by)], fill=(168, 155, 255, 140), width=2)
            cd.line([(bx, by), (bx, by + sy * 22)], fill=(168, 155, 255, 140), width=2)
        # subtle moving sheen across the wordmark
        sheen_x = int(((frame / FRAMES) * 1.6 - 0.3) * W)
        sheen = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sheen)
        for dx in range(-90, 91):
            a = int(46 * (1 - abs(dx) / 90))
            sd.line([(sheen_x + dx, 96), (sheen_x + dx + 140, 214)], fill=(255, 255, 255, a), width=1)
        sheen.putalpha(Image.composite(sheen.getchannel("A"), Image.new("L", (W, H), 0), mask))
        img.alpha_composite(sheen)

        frames.append(img.convert("RGB"))

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "arcane-banner-animated.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=DURATION_MS,
                   loop=0, optimize=True)
    print("wrote", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    build()

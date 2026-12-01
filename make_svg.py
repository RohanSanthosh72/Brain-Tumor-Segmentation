"""CVPR-style architecture figure as SVG, rendered to PDF/PNG with Chromium.
Photographs: yolov5 bus.jpg (Apache-2.0) and mmsegmentation demo.png (Cityscapes frame),
standing in for VOC images and for generated images."""
import base64, io, math, os
import numpy as np
from PIL import Image, ImageDraw

IMG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "img") + os.sep
W, Hc = 1400, 606
FS = 1.5                      # canvas px (7.0 x 3.2 in at 200 px/in)

# ---------------------------------------------------------------- palette
INK = "#1B1F27"; GREY = "#6B7280"; LINE = "#3A3F4A"
GOLD = "#F5A300"; BLUE = "#2563EB"; RED = "#DC2626"; GREEN = "#059669"
BAND = {"a": "#F3F6FA", "b": "#F4F2FB", "c": "#EFF8F4", "d": "#FBF5EC"}
HUE = {"sd": ("#C7D2FE", "#A5B4FC", "#818CF8"),      # cuboid faces: top, front, side
       "cn": ("#DDD6FE", "#C4B5FD", "#A78BFA"),
       "bb": ("#BFDBFE", "#93C5FD", "#60A5FA"),
       "fpn": ("#A7F3D0", "#6EE7B7", "#34D399")}
FONT = "Helvetica Neue, Helvetica, Arial, 'Liberation Sans', sans-serif"
SYM = "'DejaVu Sans', sans-serif"

out = []
def add(s): out.append(s)

# ---------------------------------------------------------------- images
def b64(img, q=82):
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=q); return base64.b64encode(buf.getvalue()).decode()

bus = Image.open(IMG + "bus.jpg").convert("RGB")
street = Image.open(IMG + "street.png").convert("RGB")
rng = np.random.default_rng(1)

def crop(im, x0, y0, x1, y1):
    w, h = im.size; return im.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))

def noisy(im, t):
    x = np.asarray(im.resize((im.width // 2, im.height // 2))).astype(float) / 255
    a = 1 - t
    y = np.sqrt(a) * x + np.sqrt(1 - a) * rng.normal(0.5, 0.28, x.shape)
    return Image.fromarray((np.clip(y, 0, 1) * 255).astype(np.uint8))

def image(x, y, w, h, im, boxes=(), rx=4, stroke=LINE):
    im = im.copy(); im.thumbnail((max(int(w * 2.2), 240), max(int(h * 2.2), 240)))
    add(f'<clipPath id="c{x}{y}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}"/></clipPath>')
    add(f'<image x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="none" clip-path="url(#c{x}{y})" '
        f'href="data:image/jpeg;base64,{b64(im)}"/>')
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="none" stroke="{stroke}" stroke-width="1"/>')
    for b in boxes:
        bx, by, bw, bh, lab, col = b[:6]; pos = b[6] if len(b) > 6 else "t"
        X, Y, BW, BH = x + bx * w, y + by * h, bw * w, bh * h
        add(f'<rect x="{X:.1f}" y="{Y:.1f}" width="{BW:.1f}" height="{BH:.1f}" fill="none" stroke="{col}" stroke-width="1.8"/>')
        if lab:
            tw = 6.6 * len(lab) + 6
            ly = Y if pos == "t" else Y + BH - 14
            add(f'<rect x="{X:.1f}" y="{ly:.1f}" width="{tw:.1f}" height="14" fill="{col}"/>')
            add(f'<text x="{X + 3:.1f}" y="{ly + 11:.1f}" font-family="{FONT}" font-size="11" fill="#fff">{lab}</text>')

# ---------------------------------------------------------------- primitives
def text(x, y, s, size=11, fill=INK, anchor="middle", weight="normal", family=FONT, italic=False, opacity=1):
    size = round(size * FS, 1)
    st = "italic" if italic else "normal"
    add(f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" font-style="{st}" '
        f'fill="{fill}" text-anchor="{anchor}" opacity="{opacity}">{s}</text>')

def capsule(x, y, w, h, title, sub=None, accent=BLUE, dashed=False, fill="#fff", tsize=11):
    dash = ' stroke-dasharray="4 3"' if dashed else ""
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{accent}" stroke-width="1.2"{dash} filter="url(#sh)"/>')
    add(f'<rect x="{x}" y="{y}" width="5" height="{h}" rx="2.5" fill="{accent}"/>')
    if sub:
        text(x + w / 2 + 2, y + h / 2 - 3, title, tsize, weight="600")
        text(x + w / 2 + 2, y + h / 2 + 10, sub, 8.5, GREY)
    else:
        text(x + w / 2 + 2, y + h / 2 + 4, title, tsize, weight="600")

def cuboid(x, y, w, h, d, hue, label=None, lsize=8):
    """isometric block: front face (x,y,w,h), depth d to upper-right."""
    top, front, side = HUE[hue]
    dx, dy = d * 0.7, d * 0.5
    add(f'<polygon points="{x},{y} {x + dx},{y - dy} {x + w + dx},{y - dy} {x + w},{y}" fill="{top}" stroke="#fff" stroke-width="0.8"/>')
    add(f'<polygon points="{x + w},{y} {x + w + dx},{y - dy} {x + w + dx},{y + h - dy} {x + w},{y + h}" fill="{side}" stroke="#fff" stroke-width="0.8"/>')
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{front}" stroke="#fff" stroke-width="0.8"/>')
    if label: text(x + w / 2, y + h + 11, label, lsize, GREY)

def arrow(pts, color=LINE, width=1.4, dashed=False, head=True, label=None, lpos=None, lsize=9, lcol=GREY):
    d = "M " + " L ".join(f"{p[0]},{p[1]}" for p in pts)
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    mk = f' marker-end="url(#ah-{color.strip("#")})"' if head else ""
    add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{dash}{mk}/>')
    if label:
        lx, ly = lpos if lpos else ((pts[0][0] + pts[-1][0]) / 2, (pts[0][1] + pts[-1][1]) / 2 - 6)
        text(lx, ly, label, lsize, lcol)

def snowflake(x, y, r=7, col="#3B82F6"):
    for a in range(0, 180, 60):
        t = math.radians(a); dx, dy = r * math.cos(t), r * math.sin(t)
        add(f'<line x1="{x - dx:.1f}" y1="{y - dy:.1f}" x2="{x + dx:.1f}" y2="{y + dy:.1f}" stroke="{col}" stroke-width="1.6" stroke-linecap="round"/>')
        for s in (1, -1):
            px, py = x + s * 0.55 * dx, y + s * 0.55 * dy
            for a2 in (a + 50, a - 50):
                t2 = math.radians(a2); ex, ey = 0.38 * r * math.cos(t2), 0.38 * r * math.sin(t2)
                add(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{px + s * ex:.1f}" y2="{py + s * ey:.1f}" stroke="{col}" stroke-width="1.3" stroke-linecap="round"/>')

def flame(x, y, s=9):
    P = [(0, -1), (0.8, -0.5), (0.65, 0.35), (0.2, 1.0), (-0.05, 0.4), (-0.6, 0.7), (-0.8, -0.3)]
    add('<polygon points="' + " ".join(f"{x + px * s:.1f},{y - py * s:.1f}" for px, py in P) + f'" fill="{GOLD}" stroke="{RED}" stroke-width="0.8" stroke-linejoin="round"/>')
    P2 = [(0, -0.85), (0.38, -0.35), (0.12, 0.4), (-0.3, -0.3)]
    add('<polygon points="' + " ".join(f"{x + px * s:.1f},{y - py * s:.1f}" for px, py in P2) + f'" fill="{RED}"/>')

def badge(x, y, ok=True):
    col = GREEN if ok else RED
    add(f'<circle cx="{x}" cy="{y}" r="8" fill="{col}"/>')
    text(x, y + 4, "✓" if ok else "✗", 11, "#fff", family=SYM, weight="bold")

def band(x, y, w, h, key, title):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{BAND[key]}"/>')
    text(x + 16, y + 26, title, 12.5, INK, anchor="start", weight="700")

# ---------------------------------------------------------------- header / defs
add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{Hc}" viewBox="0 0 {W} {Hc}">')
add('<defs><filter id="sh" x="-5%" y="-5%" width="110%" height="120%"><feDropShadow dx="0" dy="1" stdDeviation="1.2" flood-color="#0f172a" flood-opacity="0.16"/></filter>')
for c in (LINE, RED, GREY, BLUE, GREEN):
    add(f'<marker id="ah-{c.strip("#")}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{c}"/></marker>')
add('<pattern id="hatch" patternUnits="userSpaceOnUse" width="7" height="7" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="7" stroke="#94A3B8" stroke-width="2.2"/></pattern>')
add('</defs>')
add(f'<rect width="{W}" height="{Hc}" fill="#fff"/>')

# ---------------------------------------------------------------- bands
band(10, 60, 320, 500, "a", "(a) Layout sampling")
band(340, 60, 430, 500, "b", "(b) Layout-conditioned generation")
band(780, 60, 240, 500, "c", "(c) Verification")
band(1030, 60, 360, 500, "d", "(d) Detector training")

# ---------------------------------------------------------------- (a)
text(105, 118, "Real image, \U0001D49F", 10, GREY); text(150, 118, "R", 7, GREY)  # D_R
add(f'<text x="30" y="118" font-family="{FONT}" font-size="10" fill="{GREY}">annotated image from </text>')
out.pop(); out.pop(); out.pop()
text(30, 122, "annotated image, real set", 10, GREY, anchor="start")
image(30, 132, 160, 214, bus, [(0.01, 0.20, 0.96, 0.42, "bus", GOLD), (0.02, 0.36, 0.28, 0.49, "person", GOLD),
                                (0.27, 0.36, 0.18, 0.44, "person", GOLD, "b"), (0.83, 0.40, 0.17, 0.38, "person", GOLD, "b")])
text(110, 372, "N ∈ {50, 100, 200, 500}", 9, GREY)
# layout canvas
LX, LY, LW, LH = 206, 330, 110, 148
add(f'<rect x="{LX}" y="{LY}" width="{LW}" height="{LH}" rx="4" fill="#fff" stroke="{LINE}" stroke-width="1" filter="url(#sh)"/>')
for (bx, by, bw, bh, lab, anch) in [(0.05, 0.30, 0.90, 0.40, "bus", "br"), (0.08, 0.10, 0.24, 0.62, "person", "tl"),
                                     (0.64, 0.12, 0.26, 0.64, "person", "tl")]:
    X, Y, BW, BH = LX + bx * LW, LY + by * LH, bw * LW, bh * LH
    add(f'<rect x="{X:.1f}" y="{Y:.1f}" width="{BW:.1f}" height="{BH:.1f}" fill="{GOLD}" fill-opacity="0.28" stroke="{GOLD}" stroke-width="1.6"/>')
    if anch == "br": text(X + BW - 3, Y + BH - 4, lab, 8, INK, anchor="end")
    else: text(X + 3, Y + 11, lab, 8, INK, anchor="start")
text(LX + LW / 2, LY + LH + 18, "resampled layout", 10, GREY)
arrow([(192, 236), (206, 236)])
capsule(206, 210, 118, 52, "Layout sampler", "shift and scale jitter", accent=GOLD, tsize=9)
arrow([(265, 262), (265, 328)], width=1.2, label="resample", lpos=(304, 300), lsize=7.5)

# ---------------------------------------------------------------- (b)
# prompt pill and text encoder
add(f'<rect x="356" y="106" width="270" height="30" rx="15" fill="#fff" stroke="{LINE}" stroke-width="1" filter="url(#sh)"/>')
text(491, 126, "“a photograph of a bus and two people”", 9, INK)
capsule(636, 104, 122, 34, "CLIP text encoder", accent="#818CF8", dashed=True, tsize=8.5)
snowflake(752, 100, 5)
arrow([(626, 121), (636, 121)], width=1.2)
arrow([(697, 138), (697, 166), (594, 166), (594, 202)], width=1.2, label="text embedding", lpos=(648, 160), lsize=8)

# U-Net (encoder down-right, decoder up-right) --------------------------------
ux, uy = 372, 206
enc = [(ux, uy, 34, 70), (ux + 46, uy + 26, 28, 50), (ux + 86, uy + 48, 22, 32)]
bot = (ux + 122, uy + 62, 18, 18)
dec = [(ux + 158, uy + 48, 22, 32), (ux + 194, uy + 26, 28, 50), (ux + 236, uy, 34, 70)]
for i, (x, y, w, h) in enumerate(enc): cuboid(x, y, w, h, 12, "sd")
cuboid(*bot, 10, "sd")
for (x, y, w, h) in dec: cuboid(x, y, w, h, 12, "sd")
for (a, b) in zip(enc, dec[::-1]):
    y = a[1] + 8
    add(f'<path d="M {a[0] + a[2] + 8},{y} L {b[0] - 2},{y}" stroke="#818CF8" stroke-width="1" stroke-dasharray="3 3" fill="none" marker-end="url(#ah-2563EB)" opacity="0.9"/>')
text(ux + 140, uy + 94, "skip connections", 8, GREY)
text(ux, uy - 14, "Stable Diffusion 1.5 U-Net", 10, INK, weight="600", anchor="start")
snowflake(ux + 204, uy - 19, 6)

# ControlNet: trainable copy of the encoder, feeding the decoder through zero convolutions
cx, cy = 372, 396
cenc = [(cx, cy, 34, 70), (cx + 46, cy + 26, 28, 50), (cx + 86, cy + 48, 22, 32)]
for (x, y, w, h) in cenc: cuboid(x, y, w, h, 12, "cn")
text(cx, cy + 104, "ControlNet encoder (layout)", 10, INK, weight="600", anchor="start")
snowflake(cx + 220, cy + 100, 6)
# zero convs to the decoder blocks
for (src, dst) in zip(cenc, dec[::-1]):
    sx, sy = src[0] + src[2] + 4, src[1] + src[3] / 2
    dx, dy = dst[0] + dst[2] / 2, dst[1] + dst[3] + 4
    tt = 0.30
    P0, P1, P2, P3 = (sx, sy), (sx + 60, sy), (dx, dy + 50), (dx, dy)
    mx = (1-tt)**3*P0[0] + 3*(1-tt)**2*tt*P1[0] + 3*(1-tt)*tt**2*P2[0] + tt**3*P3[0]
    my = (1-tt)**3*P0[1] + 3*(1-tt)**2*tt*P1[1] + 3*(1-tt)*tt**2*P2[1] + tt**3*P3[1]
    add(f'<path d="M {sx},{sy} C {sx + 60},{sy} {dx},{dy + 50} {dx},{dy}" fill="none" stroke="#A78BFA" stroke-width="1.1" marker-end="url(#ah-2563EB)"/>')
    add(f'<circle cx="{mx:.0f}" cy="{my:.0f}" r="6" fill="#fff" stroke="#7C3AED" stroke-width="1"/>')
    text(mx, my + 3, "0", 7.5, "#7C3AED", weight="700")
text(cx + 160, cy - 8, "zero convolutions", 8, "#7C3AED")
# layout into ControlNet
arrow([(316, 404), (332, 404), (332, 432), (368, 432)], width=1.2, label="layout", lpos=(348, 424), lsize=8)

# denoising strip (vertical) -----------------------------------------------------
gen = crop(bus, 0.0, 0.16, 1.0, 0.92)
sx0, sy0, sw, shh = 666, 200, 96, 72
for i, (t, lab) in enumerate([(0.96, "xₜ = xᵀ"), (0.45, "xₜ"), (0.0, "x₀")]):
    y = sy0 + i * (shh + 26)
    image(sx0, y, sw, shh, noisy(gen, t) if t > 0 else gen,
          [] if t > 0 else [(0.02, 0.10, 0.94, 0.60, None, GOLD), (0.05, 0.28, 0.24, 0.70, None, GOLD), (0.30, 0.28, 0.17, 0.66, None, GOLD)],
          stroke="#CBD5E1" if t > 0 else LINE)
    if i < 2: arrow([(sx0 + sw / 2, y + shh + 3), (sx0 + sw / 2, y + shh + 23)], width=1.2)
text(sx0 + sw / 2, sy0 - 8, "xᵀ (noise)", 9, GREY)
text(sx0 + sw / 2 + 8, sy0 + shh + 17, "denoise", 8, GREY, anchor="start")
text(sx0 - 5, sy0 + 2 * (shh + 26) + shh / 2 + 4, "x₀", 9, GREY, anchor="end")
text(sx0 + sw / 2, sy0 + 3 * shh + 52 + 14, "labels = layout", 9, INK, weight="600")
text(sx0 + sw / 2, sy0 + 3 * shh + 52 + 30, "20 steps, guidance 7.5", 8, GREY)
arrow([(ux + 270 + 8, uy + 35), (sx0 - 4, uy + 35)], width=1.2)

# ---------------------------------------------------------------- (c)
capsule(796, 112, 208, 56, "Grounding DINO", "prompt: layout classes", accent="#10B981", dashed=True, tsize=10)
snowflake(996, 108, 5)
arrow([(sx0 + sw + 2, sy0 + 2 * (shh + 26) + shh / 2), (790, sy0 + 2 * (shh + 26) + shh / 2), (790, 186), (900, 186), (900, 170)],
      width=1.2, head=True)
out[-1] = out[-1]  # keep
# accepted / rejected
gx, gy, gw, gh = 796, 222, 100, 74
image(gx, gy, gw, gh, gen, [(0.02, 0.10, 0.94, 0.60, None, GOLD), (0.05, 0.28, 0.24, 0.70, None, GOLD), (0.30, 0.28, 0.17, 0.66, None, GOLD),
                            (0.04, 0.12, 0.92, 0.60, None, BLUE), (0.07, 0.30, 0.24, 0.68, None, BLUE), (0.31, 0.30, 0.17, 0.64, None, BLUE)])
image(gx + 108, gy, gw, gh, crop(bus, 0.30, 0.12, 1.0, 0.66),
      [(0.02, 0.10, 0.94, 0.60, None, GOLD), (0.05, 0.28, 0.24, 0.70, None, GOLD), (0.30, 0.28, 0.17, 0.66, None, GOLD), (0.0, 0.14, 1.0, 0.62, None, BLUE)])
badge(gx + gw - 4, gy + 4, True); badge(gx + 108 + gw - 4, gy + 4, False)
text(gx + gw / 2, gy + gh + 18, "IoU 0.84  keep", 9, GREEN, weight="700")
text(gx + 108 + gw / 2, gy + gh + 18, "IoU 0.31  drop", 9, RED, weight="700")
arrow([(gx + gw / 2, 170), (gx + gw / 2, 218)], width=1.2); arrow([(gx + 108 + gw / 2, 170), (gx + 108 + gw / 2, 218)], width=1.2)
text(900, 340, "keep only if every layout", 9, GREY); text(900, 356, "box has IoU ≥ τ = 0.5", 9, GREY)
# synthetic set icon
add(f'<rect x="866" y="396" width="64" height="46" rx="4" fill="#fff" stroke="{LINE}" stroke-width="1" filter="url(#sh)"/>')
add(f'<rect x="874" y="390" width="64" height="46" rx="4" fill="#fff" stroke="{LINE}" stroke-width="1"/>')
add(f'<rect x="882" y="384" width="64" height="46" rx="4" fill="#fff" stroke="{LINE}" stroke-width="1"/>')
text(914, 414, "\U0001D49F", 12, INK); text(925, 419, "S", 7, INK)
text(900, 468, "ρN accepted images", 9.5, INK, weight="600")
text(900, 484, "boxes = their layouts", 8.5, GREY)
arrow([(846, 300), (846, 322)], width=1.0, head=False); arrow([(954, 300), (954, 322)], width=1.0, head=False)
arrow([(846, 366), (846, 412), (862, 412)], width=1.2)

# ---------------------------------------------------------------- (d)
# mixing bar
bx, by, bw, bh = 1048, 116, 326, 26
add(f'<rect x="{bx}" y="{by}" width="70" height="{bh}" fill="{GOLD}" stroke="{LINE}" stroke-width="0.8"/>')
add(f'<rect x="{bx + 70}" y="{by}" width="{bw - 70}" height="{bh}" fill="url(#hatch)" stroke="{LINE}" stroke-width="0.8"/>')
text(bx + 35, by + 18, "N real", 8.5, INK, weight="600"); text(bx + 70 + (bw - 70) / 2, by + 18, "ρN synthetic", 8.5, INK, weight="600")
text(bx + bw / 2, by + 44, "ρ ∈ {0, 1, 2, 4, 8, 16}; only N and ρ vary", 8.5, GREY)
arrow([(946, 412), (1010, 412), (1010, 129), (bx + 70 + (bw - 70) / 2, 129)], width=1.2, head=False)
arrow([(bx + 70 + (bw - 70) / 2, 102), (bx + 70 + (bw - 70) / 2, 114)], width=1.2)
# real data dashed path from (a)
arrow([(110, 348), (110, 578), (1024, 578), (1024, 129), (bx + 35, 129)], color=GREY, width=1.1, dashed=True, head=False)
arrow([(bx + 35, 102), (bx + 35, 114)], color=GREY, width=1.1)
text(560, 596, "real images and their boxes join the training set unchanged", 8.5, GREY)

# backbone pyramid C3..C5 as cuboids, FPN column, heads
px, py = 1052, 222
stages = [(px, py + 140, 62, 62, 14), (px + 14, py + 72, 48, 48, 18), (px + 26, py + 16, 34, 34, 22)]
for i, (x, y, w, h, d) in enumerate(stages): cuboid(x, y, w, h, d, "bb", f"C{3 + i}")
fx = 1180
fpn = [(fx, py + 140, 24, 62), (fx, py + 72, 24, 48), (fx, py + 16, 24, 34)]
for i, (x, y, w, h) in enumerate(fpn): cuboid(x, y, w, h, 10, "fpn", "P3" if i == 0 else None)
for (s, f) in zip(stages, fpn):
    arrow([(s[0] + s[2] + s[4] * 0.7 + 2, s[1] + s[3] / 2 - s[4] * 0.25), (f[0] - 2, f[1] + f[3] / 2)], color=GREEN, width=1.0)
for i in range(2):
    a, b = fpn[i + 1], fpn[i]
    arrow([(a[0] + 11, a[1] + a[3] + 2), (b[0] + 11, b[1] - 2)], color=GREEN, width=1.0)
text(1084, py + 232, "ResNet-50 backbone", 8.5, GREY); text(fx + 12, py + 232, "FPN", 8.5, GREY)
capsule(1224, py + 40, 62, 34, "cls head", accent=BLUE, tsize=8.5)
capsule(1224, py + 120, 62, 34, "box head", accent=BLUE, tsize=8.5)
for yy in (py + 57, py + 137):
    arrow([(fx + 26, py + 96), (1222, yy)], color=BLUE, width=1.0)
text(1160, py + 258, "RetinaNet, ResNet-50 + FPN", 10, INK, weight="600")
flame(1296, py + 254, 8)
arrow([(bx + 70 + (bw - 70) / 2 - 90, 142), (bx + 70 + (bw - 70) / 2 - 90, py + 6)], width=1.2, label="mini-batches", lpos=(1118, 196), lsize=8)
# prediction
image(1292, py + 20, 96, 70, crop(street, 0.10, 0.20, 0.85, 0.65),
      [(0.34, 0.22, 0.14, 0.50, "person", BLUE), (0.66, 0.24, 0.12, 0.42, None, BLUE), (0.06, 0.46, 0.18, 0.28, "car", BLUE)])
text(1340, py + 10, "prediction", 8.5, GREY)
arrow([(1287, py + 96), (1290, py + 96)], color=BLUE, width=1.0)
# loss
capsule(1150, 500, 224, 48, "ℒ = ℒ focal + λ ℒ reg", "focal loss, smooth L1 box loss", accent=RED, tsize=10)
arrow([(1340, py + 92), (1340, 498)], width=1.2)
arrow([(1150, 524), (1040, 524), (1040, py + 170), (1050, py + 170)], color=RED, width=1.3, label="∇θ update", lpos=(1086, 518), lsize=8, lcol=RED)

# ---------------------------------------------------------------- legend
lx, ly = 880, 34
snowflake(lx, ly, 7); text(lx + 14, ly + 5, "frozen", 9.5, INK, anchor="start")
flame(lx + 90, ly + 2, 8); text(lx + 104, ly + 5, "trained", 9.5, INK, anchor="start")
add(f'<rect x="{lx + 186}" y="{ly - 7}" width="20" height="14" fill="none" stroke="{GOLD}" stroke-width="1.8"/>')
text(lx + 212, ly + 5, "layout / ground truth", 9.5, INK, anchor="start")
add(f'<rect x="{lx + 376}" y="{ly - 7}" width="20" height="14" fill="none" stroke="{BLUE}" stroke-width="1.8"/>')
text(lx + 402, ly + 5, "detector output", 9.5, INK, anchor="start")

add('</svg>')
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig_arch.svg"), "w").write("\n".join(out))
print("svg written")

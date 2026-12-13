# SPDX-License-Identifier: MIT
"""Render the synthetic corn rollout. No observations or fitted weights required."""

import argparse
import math
from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from kgdasr.demo import example_models, example_readout, synthetic_inputs


W, H, S = 1120, 612, 2
PAPER, INK, SOFT = "#fbfcf6", "#163d42", "#4b686e"
GREEN, BLUE, ORANGE, PURPLE = "#107658", "#2475a6", "#bc4c26", "#75509a"
RULE, SKY, GOLD = "#ccded8", "#c5e9f8", "#ffcb55"


@torch.no_grad()
def season():
    """Recompute every prefix: window pooling and endpoint use no future weather."""
    model, head = example_models(seed=42, stride=3, readout="transformer")
    forcing, static = synthetic_inputs()
    weather, context = forcing[2:3], static[2:3]  # reduced rainfall, corn
    days = list(range(0, weather.size(1), model.config.stride))
    yields = []
    for day in days:
        out = model(weather[:, :day + 1], context)
        yields.append(out["endpoint"].item())
    # Only the last prefix is a complete trajectory.
    correction = example_readout(head, out).item()
    return days, weather[0].tolist(), out, yields, correction


@lru_cache(None)
def font(size, bold):
    suffix = "bd" if bold else ""
    dejavu = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for name in (f"arial{suffix}.ttf", f"/Library/Fonts/Arial{' Bold' if bold else ''}.ttf",
                 dejavu, f"/usr/share/fonts/truetype/dejavu/{dejavu}"):
        try:
            return ImageFont.truetype(name, size * S)
        except OSError:
            pass
    raise RuntimeError("Install Arial or DejaVu Sans to render this animation.")


def scaled(coords):
    return tuple(round(v * S) for v in coords)


class Canvas:
    def __init__(self):
        self.image = Image.new("RGB", (W * S, H * S), PAPER)
        self.draw = ImageDraw.Draw(self.image)

    def label(self, x, y, text, size=18, color=INK, bold=False, anchor="lm", width=None):
        face = font(size, bold)
        while width and face.getlength(text) > width * S:
            size -= 1
            face = font(size, bold)
        self.draw.text(scaled((x, y)), text, font=face, fill=color, anchor=anchor)

    def line(self, points, color=INK, width=2):
        self.draw.line([scaled(p) for p in points], fill=color, width=round(width * S), joint="curve")

    def box(self, bounds, color, radius=0):
        self.draw.rounded_rectangle(scaled(bounds), round(radius * S), fill=color)

    def circle(self, x, y, r, color, edge=None):
        self.draw.ellipse(scaled((x-r, y-r, x+r, y+r)), fill=color, outline=edge, width=2*S)

    def shape(self, points, color):
        self.draw.polygon([scaled(p) for p in points], fill=color)
        self.line(points + points[:1], INK, 1.7)

    def step(self, x, y, n, title):
        self.circle(x+13, y, 13, INK)
        self.label(x+13, y, str(n), 16, PAPER, True, "mm")
        self.label(x+36, y, title, 22, bold=True, width=235)

    def arrow(self, x, y):
        self.line([(x-15, y), (x+12, y)], GREEN, 3)
        self.line([(x+4, y-7), (x+12, y), (x+4, y+7)], GREEN, 3)

    def weather(self, rain, par, day):
        x, y = 188, 180
        for i in range(12):
            a = math.pi * i / 6
            self.line([(x+r*math.cos(a), y+r*math.sin(a))
                       for r in (32, 35 + par*.34)], INK, 2.5)
        self.circle(x, y, 26, GOLD, INK)
        for border, fill in ((2, INK), (0, SKY)):
            for cx, cy, r in ((117, 200, 15), (140, 191, 23), (162, 199, 16)):
                self.circle(cx, cy, r+border, fill)
            self.box((116, 199, 162, 215+border), fill)
        for i in range(round(1.7 * rain)):
            dx = 110 + (i % 5) * 15
            dy = 222 + (i // 5) * 10 + (i+day) % 4
            self.line([(dx, dy), (dx-4, dy+7)], BLUE, 2.5)

    def plant(self, lai, mass, water, dev):
        # The plant is illustrative; the four numbers beside it are model states.
        x, ground = 800, 323
        h = 16 + 138 * math.sqrt(min(mass/22, 1))
        self.box((722, ground, 878, 368), "#eedec4", 7)
        self.box((722, 368-95*water, 878, 368), "#b0d8df", 6)
        self.line([(722, ground), (878, ground)], INK)
        for j in range(-2, 3):
            depth = 8 + 30 * min(mass / 15, 1)
            self.line([(x, ground), (x+10*j, ground+depth*.45),
                       (x+17*j-3, ground+depth*.78), (x+21*j, ground+depth)], "#916039", 1.7)
        self.line([(x, ground-1), (x, ground-h)], INK, 6)
        self.line([(x, ground-1), (x, ground-h)], "#83b96c", 3)
        for i in range(2 + round(5 * min(mass / 15, 1))):
            direction = 1 if i % 2 else -1
            length = (20 + 48*math.sqrt(min(lai / 7.5, 1))) * (1 - .04*i)
            base = ground - h*(.19 + i*.12)
            def point(t, edge):
                arc = (8 + .7*i)*math.sin(t*math.pi) + t*(5 + 2.7*i)
                thickness = (3 + min(lai, 7.5)*.62) * math.sin(t*math.pi)
                return x+direction*t*length, base-arc+edge*thickness
            ts = [j/12 for j in range(13)]
            color = ("#81c580", "#4db180")[i % 2] if dev < .85 else ("#e7c466", "#acce79")[i % 2]
            self.shape([point(t, -1) for t in ts] + [point(t, 1) for t in reversed(ts)], color)
            self.line([point(t, 0) for t in ts[:9]], INK, 1)
        if dev > .55:
            for j in range(-2, 3):
                self.line([(x, ground-h+7), (x+8*j, ground-h-14+4*abs(j))], "#a9661b", 2)
        if dev > .70:
            y = ground-72
            self.shape([(x+1,y), (x+3,y-20), (x+16,y-30), (x+20,y-25),
                        (x+17,y-10), (x+7,y)], GOLD)
            self.line([(x+5,y-7), (x+16,y-22)], "#a86923", 2)
            self.shape([(x,y+3), (x,y-13), (x+7,y-6), (x+22,y-14), (x+12,y+1)], "#8dc477")

    def chart(self, days, values, index):
        self.step(33, 422, 4, "Structured yield")
        self.label(279, 423, "If the season ended today (bu/ac)", 18, SOFT, width=356)
        self.label(64, 459, "200", 15, SOFT, anchor="rm")
        self.label(64, 510, "100", 15, SOFT, anchor="rm")
        self.label(64, 561, "0", 15, SOFT, anchor="rm")
        def xy(d, v):
            return 76 + 4*d, 561 - .51*v
        self.box((256, 455, 496, 561), "#ffecd4")
        for v in [0, 100, 200]:
            self.line([xy(0, v), xy(150, v)], RULE, 1)
        for day in [0, 45, 105, 150]:
            self.label(76+4*day, 584, f"Day {day}", 16, SOFT, anchor="mm")
        pts = [xy(d,v) for d,v in zip(days[:index+1], values)]
        px, py = pts[-1]
        self.line([(px, 455), (px, py)], "#8aac9e", 1.5)
        self.line([(px, 561), (px, 567)], GREEN, 2)
        if index:
            self.line(pts, GREEN, 4)
        self.circle(px, py, 6, GREEN, PAPER)
        self.label(412, 539, "75% less rain", 16, ORANGE, True, "mm")
        self.arrow(713, 510)


def render(data, index):
    days, weather, out, yields, correction = data
    day = days[index]
    final = day == days[-1]
    rain, _, par, temp, vpd, _, _ = weather[day]
    lai, mass, nitrogen, water = out["states"][0, day].tolist()
    ft, fw, fn, fv, dev = out["coupled"][0, day].tolist()
    stress = out["stress"][0, day].item()
    c = Canvas()
    c.box((0, 0, W, 76), INK)
    c.label(32, 29, "KG-DASR  /  A corn season", 25, PAPER, True, width=427)
    c.label(33, 56, "Synthetic weather  /  Untrained parameters", 16, "#c7e9dd")
    event = ("Season complete" if final else "Baseline rainfall" if day < 45 else
             "75% less rain" if day < 105 else "Rainfall restored")
    c.label(635, 37, event, 21, GOLD if 45 <= day < 105 else PAPER, True, "mm")
    c.label(1085, 28, f"Day {day} / 150", 23, PAPER, True, "rm")
    c.box((830, 50, 1085, 56), "#42686a", 3)
    c.box((830, 50, 830+max(5, 255*day/150), 56), "#86dfb3", 3)
    c.line([(0,392), (W,392)], RULE)
    for x in (318, 686):
        c.line([(x,138), (x,368)], RULE, 1.5)
        c.arrow(x, 109)
    c.step(33, 109, 1, "Weather")
    c.step(356, 109, 2, "Factor responses")
    c.step(725, 109, 3, "Crop state")
    c.weather(rain, par, day)
    for i, (name, value) in enumerate((
        ("Rain", f"{rain:.1f} mm/day"), ("Temperature", f"{temp:.1f} °C"),
        ("VPD", f"{vpd:.2f} kPa"), ("PAR", f"{par:.1f} MJ/m²/day"),
    )):
        c.label(33, 260+i*32, name, 18, SOFT, width=117)
        c.label(289, 260+i*32, value, 18, bold=True, anchor="rm", width=138)
    for i, (name, value, color) in enumerate((
        ("Temperature", ft, ORANGE), ("Water", fw, BLUE),
        ("Nitrogen", fn, GREEN), ("VPD", fv, PURPLE),
    )):
        y = 154+i*47
        c.label(357, y, name, 18)
        c.label(648, y, f"{value:.2f}", 18, color, True, "rm")
        c.box((357, y+15, 648, y+24), "#e1ece8", 4)
        c.box((357, y+15, 357+291*value, y+24), color, 4)
    c.label(357, 355, "Stress multiplier", 18, INK, True, width=221)
    c.label(648, 355, f"{stress:.2f}", 21, INK, True, "rm")
    c.plant(lai, mass, water, dev)
    for i, (name, value) in enumerate((
        ("Leaf area index", f"{lai:.2f}"), ("Biomass", f"{mass:.2f} t/ha"),
        ("Mineral nitrogen", f"{nitrogen:.1f} kg/ha"), ("Soil water", f"{water:.3f} m³/m³"),
    )):
        y = 151+i*60
        c.label(906, y, name, 17, SOFT, width=180)
        c.label(906, y+24, value, 20, bold=True, width=180)
    c.chart(days, yields, index)
    c.step(751, 422, 5, "Final prediction")
    c.label(752, 470, "Structured (bu/ac)", 18, SOFT, width=194)
    c.label(1084, 470, f"{yields[index]:.2f}", 21, GREEN, True, "rm")
    c.label(752, 505, "Readout correction", 18, SOFT, width=198)
    c.label(1084, 505, f"{correction:+.2f}" if final else "At day 150", 18, INK, True, "rm")
    c.line([(752, 530), (1085, 530)], RULE)
    if final:
        c.label(918, 563, f"{yields[index]+correction:.2f} bu/ac", 34, GREEN, True, "mm")
    else:
        c.label(918, 562, "Waiting for the full trajectory", 18, SOFT, False, "mm", 322)
    return c.image.resize((W,H), Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("rollout.gif"))
    args = parser.parse_args()
    if args.output.suffix.lower() != ".gif" or args.output.exists():
        parser.error("Choose a new .gif file.")
    torch.set_num_threads(1)
    data = season()
    days = data[0]
    # Share a palette so that the static labels never flicker between frames.
    sample = Image.new("RGB", (W, H*4+60), PAPER)
    for row, i in enumerate((0, 15, 36, 50)):
        sample.paste(render(data, i), (0, row*H))
    colors = [GOLD, SKY, "#81c580", "#4db180", "#e7c466", "#acce79",
              "#a9661b", "#916039", "#83b96c", "#8dc477"]
    for i, color in enumerate(colors):
        sample.paste(color, (i*112, H*4, (i+1)*112, H*4+60))
    palette = sample.quantize(192)
    frames = [render(data, i).quantize(palette=palette, dither=Image.Dither.NONE)
              for i in range(len(days))]
    pauses = {0: 850, 45: 750, 105: 700, 108: 650, 150: 3200}
    with args.output.open("xb") as stream:
        frames[0].save(stream, "GIF", append_images=frames[1:], save_all=True,
                       loop=0, disposal=1, optimize=True,
                       duration=[pauses.get(d, 210) for d in days])
    print(f"{args.output}: {len(days)} frames, {args.output.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()


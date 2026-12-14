#!/usr/bin/env python3
"""Draw the result charts of README.md as SVG, one light and one dark file each. Standard library only.

Usage: python docs/figures/make_charts.py
The numbers are the ones in the tables of README.md (from the ICIIT 2027 paper).
"""
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", ink2="#5f666d", grid="#e7e7e7", axis="#b9bec4", rest="#b4bbc3",
                  s=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]),
    "dark": dict(bg="#0d1117", ink="#efefef", ink2="#9ca3ab", grid="#2a3038", axis="#4b535d", rest="#59626d",
                 s=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]),
}
OURS = "ViEdge-SQL"


class Svg:
    def __init__(self, w, h, theme, title):
        self.w, self.h, self.t, self.title, self.b = w, h, theme, title, []

    def text(self, x, y, s, size=13, color="ink", weight=400, anchor="start"):
        self.b.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{self.t.get(color, color)}" '
                      f'font-weight="{weight}" text-anchor="{anchor}">{s if s.startswith("<tspan") else escape(s)}</text>')

    def line(self, x1, y1, x2, y2, color="grid", w=1):
        self.b.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{self.t[color]}" '
                      f'stroke-width="{w}"/>')

    def bar(self, x, y, w, h, fill, r=4):
        """square at the baseline, rounded at the data end"""
        self.b.append(f'<path d="M{x:.1f} {y:.1f}h{w - r:.1f}a{r} {r} 0 0 1 {r} {r}v{h - 2 * r:.1f}'
                      f'a{r} {r} 0 0 1 -{r} {r}h-{w - r:.1f}z" fill="{fill}"/>')

    def raw(self, s):
        self.b.append(s)

    def save(self, path):
        path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
                        f'height="{self.h}" role="img" font-family="{FONT}"><title>{escape(self.title)}</title>'
                        + "".join(self.b) + "</svg>\n", encoding="utf-8")


def rows_panel(g, x, y, label_w, bar_w, title, note, rows, pitch=29, labels=True):
    """horizontal bars from zero; rows = (name, small note, value); our system in blue, the rest in gray"""
    g.text(x + label_w, y, title, 14, weight=600)
    g.text(x + label_w, y + 18, note, 12, "ink2")
    top, n = y + 32, len(rows)
    for i, (name, small, v) in enumerate(rows):
        cy, ours = top + i * pitch + pitch / 2, name.startswith(OURS)
        if labels:
            s = f'<tspan>{escape(name)}</tspan>'
            if small:
                s += f'<tspan dx="6" font-size="11.5" font-weight="400" fill="{g.t["ink2"]}">{escape(small)}</tspan>'
            g.text(x + label_w - 10, cy + 4.5, s, 13, weight=700 if ours else 400, anchor="end")
        w = bar_w * v / 100
        g.bar(x + label_w, cy - 8, w, 16, g.t["s"][0] if ours else g.t["rest"])
        g.text(x + label_w + w + 7, cy + 4.5, f"{v:.1f}" if (name, v) in ONE_DP
               else f"{v:.2f}", 13, weight=700 if ours else 400)
    g.line(x + label_w, top, x + label_w, top + n * pitch, "axis")
    return top + n * pitch


# values that the cited papers report with one decimal
ONE_DP = {("Qwen2.5-Coder-7B + QLoRA", 79.9), ("Alpha-SQL-7B", 84.0), ("Alpha-SQL-14B", 87.0), ("SQL-R1-7B, SC@8", 87.6)}

VITEXT = [(OURS, "9B", 85.85, 87.42), ("DAIL-SQL + Gemini 3.1 Flash Lite", "API", 88.16, 86.90),
          ("MAC-SQL", "9B", 66.46, 74.16), ("CoT + Maj@7", "9B", 68.45, 72.48), ("OmniSQL-7B", "fine-tuned", 72.12, 72.06),
          ("ViR²", "9B", 66.77, 64.88), ("Zero-shot", "9B", 61.95, 64.47)]
MSPIDER = [("DAIL-SQL + GPT-4o", "API", 82.37), ("COLA + OpenAI-o1", "API", 82.15), (OURS, "9B", 82.11),
           ("COLA + DeepSeek-R1-Distill-Llama", "70B", 82.04), ("Qwen2.5-Coder-7B + QLoRA", "fine-tuned", 79.9),
           ("DeepSeek-R1-Distill-Qwen", "32B", 76.69)]
BIRD = [("Arctic-R1-14B", "SFT+RL", 70.10), ("CSC-SQL-7B", "RL", 69.19), ("Alpha-SQL-14B", "TF", 68.70),
        ("Alpha-SQL-7B", "TF", 66.80), (OURS, "TF", 66.62), ("SQL-R1-7B, SC@8", "SFT+RL", 66.60),
        ("OmniSQL-7B, Maj@8", "SFT", 66.10), ("OmniSQL-7B, greedy", "SFT", 63.90), ("Qwen3.5-9B, Maj@8", "TF", 58.91),
        ("Zero-shot, our prompt", "TF", 57.11), ("Qwen3.5-9B, greedy", "TF", 51.90)]
SPIDER = [(OURS, "TF", 87.81), ("SQL-R1-7B, SC@8", "SFT+RL", 87.6), ("Alpha-SQL-14B", "TF", 87.0),
          ("Alpha-SQL-7B", "TF", 84.0), ("Zero-shot, our prompt", "TF", 80.27)]
STEPS = [("DAIL-SQL 5-shot", "+ value retrieval"), ("+ Adaptive", "M-Schema"), ("+ Strict", "system prompt"),
         ("+ Execution-guided", "self-refine"), ("+ 7 branches", "+ weighted voting")]
ABL = {"Test": [76.73, 75.26, 76.00, 85.12, 87.42], "Dev": [75.79, 77.04, 78.41, 82.70, 85.85]}
NS, COST = [1, 2, 3, 5, 7], ["×1", "×2.4", "×2.6", "×5.9", "×6.5"]
CURVES = [("ViText2SQL test", [85.12, 85.85, 86.74, 87.42, 87.42], [85.12, 88.16, 89.78, 91.14, 92.14]),
          ("ViText2SQL dev", [82.70, 83.65, 84.38, 85.43, 85.85], [82.70, 86.69, 88.57, 89.62, 91.72]),
          ("MultiSpider-VI dev", [79.59, 80.17, 81.33, 81.53, 82.11], [79.59, 83.37, 85.59, 87.23, 89.07])]
OUTCOMES = ["Correct", "Selection", "Data", "Knowledge", "Reasoning"]
DATAMATE = [("Public", "14 shops, 1,000 questions", [65.9, 9.3, 5.7, 6.5, 12.5]),
            ("Private", "17 unseen shops, 500 questions", [38.8, 8.2, 13.4, 17.4, 22.2])]


def vitext(t):
    g = Svg(880, 262, t, "Execution accuracy on ViText2SQL dev and test")
    rows_panel(g, 0, 18, 292, 270, "Test", "EX (%), 1,908 questions", [(a, b, d) for a, b, _, d in VITEXT])
    rows_panel(g, 602, 18, 0, 225, "Dev", "EX (%), 954 questions", [(a, b, c) for a, b, c, _ in VITEXT], labels=False)
    return g


def mspider(t):
    g = Svg(880, 232, t, "Execution accuracy on MultiSpider-VI dev")
    rows_panel(g, 0, 18, 292, 520, "MultiSpider-VI dev", "EX (%), 1,034 questions", MSPIDER)
    return g


def english(t):
    g = Svg(880, 376, t, "Execution accuracy on BIRD dev and Spider dev")
    rows_panel(g, 0, 18, 206, 235, "BIRD dev", "EX (%), 1,534 questions, with evidence", BIRD)
    rows_panel(g, 452, 18, 206, 190, "Spider dev", "EX (%), 1,034 questions", SPIDER)
    return g


def marker(g, x, y, c):
    g.raw(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{c}" stroke="{g.t["bg"]}" stroke-width="2" paint-order="stroke"/>')


def polyline(g, pts, c):
    g.raw(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{c}" '
          'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')


def legend(g, x, y, items):
    for name, c, w in items:
        g.raw(f'<line x1="{x}" y1="{y - 4.5}" x2="{x + 20}" y2="{y - 4.5}" stroke="{c}" stroke-width="2"/>'
              f'<circle cx="{x + 10}" cy="{y - 4.5}" r="4.5" fill="{c}"/>')
        g.text(x + 27, y, name, 13)
        x += w


def ablation(t):
    g = Svg(880, 366, t, "ViText2SQL ablation: execution accuracy as components are added")
    g.text(40, 18, "EX (%) on ViText2SQL as components are added from left to right", 14, weight=600)
    legend(g, 40, 44, [("Test", t["s"][0], 80), ("Dev", t["s"][1], 80)])
    x0, x1, y0, y1, lo, hi = 40, 866, 312, 84, 72, 88
    fy = lambda v: y0 - (v - lo) / (hi - lo) * (y0 - y1)                                                  # noqa: E731
    for v in range(lo, hi + 1, 4):
        g.line(x0, fy(v), x1, fy(v), "axis" if v == lo else "grid")
        g.text(x0 - 8, fy(v) + 4, str(v), 12, "ink2", anchor="end")
    step = (x1 - x0) / len(STEPS)
    xs = [x0 + step * (i + .5) for i in range(len(STEPS))]
    for i, (a, b) in enumerate(STEPS):
        g.text(xs[i], y0 + 22, a, 12.5, anchor="middle")
        g.text(xs[i], y0 + 39, b, 12.5, anchor="middle")
    for k, name in enumerate(("Dev", "Test")):
        c, other = t["s"][1 - k], ABL["Test" if name == "Dev" else "Dev"]
        polyline(g, [(x, fy(v)) for x, v in zip(xs, ABL[name])], c)
        for i, v in enumerate(ABL[name]):
            marker(g, xs[i], fy(v), c)
            g.text(xs[i], fy(v) + (-12 if v > other[i] else 22), f"{v:.2f}", 12.5, anchor="middle",
                   weight=700 if i == len(STEPS) - 1 else 400)
    return g


def curves(t):
    g = Svg(880, 376, t, "EX and Oracle@N against the number of candidates N")
    legend(g, 40, 18, [(n, t["s"][i], 160) for i, (n, _, _) in enumerate(CURVES)])
    y0, y1, lo, hi = 312, 88, 78, 94
    fy = lambda v: y0 - (v - lo) / (hi - lo) * (y0 - y1)                                                  # noqa: E731
    for p, (title, x0) in enumerate((("EX after weighted voting (%)", 40), ("Oracle@N (%)", 486))):
        w = 380
        g.text(x0, 58, title, 14, weight=600)
        for v in range(lo, hi + 1, 4):
            g.line(x0, fy(v), x0 + w, fy(v), "axis" if v == lo else "grid")
            g.text(x0 - 8, fy(v) + 4, str(v), 12, "ink2", anchor="end")
        fx = lambda n: x0 + 56 + (n - 1) / 6 * (w - 112)                                                  # noqa: E731
        for n, c in zip(NS, COST):
            g.text(fx(n), y0 + 21, f"N={n}", 12.5, anchor="middle")
            g.text(fx(n), y0 + 38, c, 12, "ink2", anchor="middle")
        for i in (2, 1, 0):
            vals = CURVES[i][1 + p]
            polyline(g, [(fx(n), fy(v)) for n, v in zip(NS, vals)], t["s"][i])
            for j, (n, v) in enumerate(zip(NS, vals)):
                marker(g, fx(n), fy(v), t["s"][i])
                if j == 0:
                    g.text(fx(n) - 11, fy(v) + 4.5, f"{v:.2f}", 12.5, anchor="end")
                elif j == len(NS) - 1:      # the two ViText2SQL oracle ends are 0.42 points apart: spread the labels
                    g.text(fx(n) + 11, fy(v) + 4.5 + (p == 1) * {0: -5, 1: 5, 2: 0}[i], f"{v:.2f}", 12.5, weight=700)
    g.text(453, y0 + 60, "× = completion tokens relative to one candidate", 12, "ink2", anchor="middle")
    return g


def datamate(t):
    g = Svg(880, 154, t, "DataMate: share of questions by outcome, public and private test")
    x = 206
    for name, c in zip(OUTCOMES, t["s"]):
        g.raw(f'<rect x="{x}" y="8" width="12" height="12" rx="3" fill="{c}"/>')
        g.text(x + 18, 18.5, name, 13)
        x += 112
    for i, (name, note, vals) in enumerate(DATAMATE):
        y, x, full = 40 + i * 58, 206, 660
        g.text(196, y + 14, name, 13.5, weight=600, anchor="end")
        g.text(196, y + 31, note, 11.5, "ink2", anchor="end")
        for k, v in enumerate(vals):
            w = full * v / 100
            g.raw(f'<rect x="{x:.1f}" y="{y}" width="{w - 2:.1f}" height="28" rx="4" fill="{t["s"][k]}"/>')
            g.text(x + 7, y + 18.5, f"{v:.1f}", 12.5, "#0b0b0b" if k == 3 else "#ffffff", 600)
            x += w
    g.text(206, 150, "Share of all questions (%)", 12, "ink2")
    return g


if __name__ == "__main__":
    for name, fn in (("chart_vitext2sql", vitext), ("chart_multispider", mspider), ("chart_english", english),
                     ("chart_ablation", ablation), ("chart_candidates", curves), ("chart_datamate", datamate)):
        for mode, theme in THEMES.items():
            fn(theme).save(OUT / f"{name}_{mode}.svg")
        print(name)

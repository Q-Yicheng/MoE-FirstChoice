"""Draw bilingual README figures from the paper example and the layer table.

Run from the repository root. Fonts used for the release are Lato, DejaVu Sans
Mono and Noto Sans CJK. All glyphs are outlined in the committed SVG files.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".work/mpl"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, patches, pyplot as plt
from matplotlib.path import Path as MPath
import numpy as np

from firstchoice import audit, example
from paper.short.repair import repair_ids

plt.rcParams.update({"svg.fonttype": "path", "svg.hashsalt": "firstchoice-v1",
                     "text.usetex": False, "path.simplify": False})
INK = "#0C242A"
TEAL = "#006E62"
MINT = "#78E9C6"
MIST = "#B2CCC9"
WHITE = "#F8FBF4"
CREAM = "#F7F8F3"
CORAL = "#FFAB80"
RUST = "#A04122"
MUTED = "#426064"
RULE = "#D3E0DC"
W = 1248
CJK = "Noto Sans CJK JP" if any(f.name == "Noto Sans CJK JP" for f in
                               font_manager.fontManager.ttflist) else "WenQuanYi Micro Hei"
LATIN = "Lato" if any(f.name == "Lato" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"


class Plate:
    def __init__(self, height, color):
        self.fig = plt.figure(figsize=(W/72, height/72), dpi=72)
        self.fig.patch.set_alpha(0)
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set(xlim=(0, W), ylim=(height, 0))
        self.ax.set_axis_off()
        self.rect(0, 0, W, height, color, 24)

    def rect(self, x, y, w, h, color, radius=0, edge="none", lw=0):
        self.ax.add_patch(patches.FancyBboxPatch((x,y),w,h,
            boxstyle=f"round,pad=0,rounding_size={radius}", facecolor=color,
            edgecolor=edge, linewidth=lw))

    def text(self, x, y, string, size, color=INK, weight=500, align="left", mono=False):
        face = "DejaVu Sans Mono" if mono else LATIN
        if any("\u3400" <= c <= "\u9fff" for c in string):
            face = CJK
        if mono or face == CJK:
            weight = 700 if weight >= 600 else 400
        elif weight == 650:
            weight = 600
        self.ax.text(x,y,string,fontsize=size,fontfamily=face,fontweight=weight,
                     color=color,ha=align,va="center",zorder=5)

    def line(self, x, y, u, v, color=RULE, lw=1):
        self.ax.plot((x,u),(y,v),color=color,lw=lw,solid_capstyle="round",zorder=1)

    def circle(self, x, y, r, color, edge="none", lw=0):
        self.ax.add_patch(patches.Circle((x,y),r,facecolor=color,edgecolor=edge,lw=lw))

    def path(self, points, color, width):
        curve = MPath(points, [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])
        self.ax.add_patch(patches.PathPatch(curve,fc="none",ec=color,lw=width,capstyle="round"))

    def save(self, name, preview):
        (ROOT/"assets").mkdir(exist_ok=True)
        self.fig.savefig(ROOT/"assets"/(name+".svg"),dpi=72,transparent=True,
                         metadata={"Date":None,"Creator":"EasonQin · MoE First Choice"})
        svg = ROOT/"assets"/(name+".svg")
        svg.write_text("".join(line.rstrip()+"\n" for line in svg.read_text(encoding="utf8").splitlines()),
                       encoding="utf8")
        if preview:
            preview.mkdir(parents=True,exist_ok=True)
            self.fig.savefig(preview/(name+".png"),dpi=72,transparent=True)
        plt.close(self.fig)


def wordmark(p):
    p.path([(54,56),(74,56),(74,86),(94,86)],CORAL,5.5)
    p.path([(54,86),(74,86),(74,56),(94,56)],INK,12)
    p.path([(54,86),(74,86),(74,56),(94,56)],MINT,5.5)
    for x,y,c in [(54,56,CORAL),(94,86,CORAL),(54,86,MINT),(94,56,MINT)]:
        p.circle(x,y,5.5,c)


def hero(zh, preview):
    f, ids, e = example("tiny")
    stats = audit(f, ids, experts=e)
    assert (stats.missed,stats.forced,stats.recoverable)==(210,131,79)
    p = Plate(406,INK)
    wordmark(p)
    p.text(120,71,"SPARSE ROUTING    /    RESEARCH CODE",18,MIST,600,mono=True)
    p.text(50,155,"MoE First Choice",73,WHITE,900)
    if zh:
        p.text(54,232,"每位专家的负载都不变，",32,WHITE,500)
        p.text(54,277,"还能挽回多少个首选？",32,MINT,700)
    else:
        p.text(54,231,"How many first choices can we recover",31,WHITE,500)
        p.text(54,274,"at exactly the same expert loads?",31,MINT,700)
    p.line(55,320,644,320,"#34535A",1.4)
    p.text(54,359,"EasonQin",23,WHITE,800)
    p.circle(176,359,3,MINT)
    p.text(198,359,"上海科技大学" if zh else "ShanghaiTech University",22,MIST,500)
    p.line(696,49,696,359,"#34535A",1.4)
    p.text(750,62,"TinyMoE   /   第 4 层" if zh else "TinyMoE   /   Layer 4",22,MIST,600)
    p.text(1192,62,"2,880 词元" if zh else "2,880 tokens",21,MIST,500,"right")
    p.text(750,108,"210 个未满足的首选" if zh else "210 missed first choices",29,WHITE,800)
    # The original miss count is exactly 21 columns of ten tokens.
    for j in range(stats.missed):
        x,y = 757+21.4*(j//10),153+17.7*(j%10)
        if j < stats.forced:
            p.circle(x,y,5.4,"#362F29",CORAL,1.8)
        else:
            p.circle(x,y,6.25,MINT)
    p.circle(757,360,6,"#362F29",CORAL,2)
    p.text(775,359,"131 个不可避免" if zh else "131 forced",22,CORAL,700)
    p.circle(975,360,6.5,MINT)
    p.text(993,359,"79 个可挽回" if zh else "79 recoverable",22,MINT,700)
    p.save("cover-zh" if zh else "cover",preview)


def swap(zh, preview):
    f, ids, e = example("tiny")
    out, trace = repair_ids(ids, f, e, trace=True)
    a, b, i, j = trace[0]
    assert (a,b,i,j)==(2714,2858,0,2)
    before = (sorted(ids[a].tolist()), sorted(ids[b].tolist()))
    assert before == ([1,2],[0,1]) and (f[a],f[b])==(0,6)
    p = Plate(382,CREAM)
    p.text(48,48,"第 1 次交换" if zh else "The first swap",36,INK,900)
    p.text(1198,50,"TinyMoE   /   1 / 79" if zh else "TinyMoE   /   1 of 79",21,MUTED,600,"right",True)
    p.line(50,88,1198,88,RULE,1.5)
    for x,en,cn in [(50,"Token","词元"),(266,"Before","交换前"),(631,"After","交换后"),(898,"First choice","首选状态")]:
        p.text(x,121,cn if zh else en,22,MUTED,650)
    for y,r in [(188,a),(282,b)]:
        p.text(49,y-9,f"#{r}",31,INK,800)
        p.text(49,y+24,("首选 " if zh else "Prefers ")+str(f[r]),21,MUTED,500)
    p.path([(414,188),(521,188),(523,282),(631,282)],"#B1633F",4)
    p.path([(414,282),(521,282),(523,188),(631,188)],CREAM,15)
    p.path([(414,282),(521,282),(523,188),(631,188)],TEAL,5)
    def chip(x,y,v,fc,fg):
        p.rect(x,y-30,66,60,fc,12)
        p.text(x+33,y,str(v),28,fg,750,"center",True)
    for y in (188,282):
        chip(266,y,1,"#E2EAE7",MUTED)
        chip(715,y,1,"#E2EAE7",MUTED)
    for x,y,v,c in [(350,188,j,RUST),(350,282,i,TEAL),(631,188,i,TEAL),(631,282,j,RUST)]:
        chip(x,y,v,c,WHITE)
    for y,k,description,color in [(188,"+1","恢复首选 0" if zh else "Gets expert 0",TEAL),
                                  (282," 0","仍未选中 6" if zh else "Still misses 6",MUTED)]:
        p.text(897,y,k,26,color,700,mono=True)
        p.text(958,y,description,25,color,700)
    p.line(50,335,1198,335,RULE,1.5)
    p.text(50,358,"两行各保留两位专家。8 位专家的负载仍然都是 720。" if zh else
           "Both rows keep two distinct experts. All eight experts still serve 720 tokens each.",20,MUTED,500)
    p.save("swap-zh" if zh else "swap",preview)
def layers(zh,preview):
    with (ROOT/"paper/short/data/olmoe.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["model"]=="0924-GPU"]
    assert len(rows)==704
    values = []
    for layer in range(1,17):
        group=[int(r["gap"]) for r in rows if int(r["layer"])==layer]
        assert len(group)==44
        values.append(sum(group)/44)
    p=Plate(384,CREAM)
    p.text(48,48,"每批可挽回的首选数" if zh else "Recoverable first choices per batch",34,INK,900)
    p.text(1200,50,"OLMoE-0924    /    44 本书" if zh else "OLMoE-0924    /    44 books",21,MUTED,600,"right")
    baseline=282
    for v in (0,50,100,150):
        y=baseline-1.21*v
        p.text(83,y,str(v),18,MUTED,500,"right",True)
        p.line(103,y,1198,y,RULE,1.4)
    for k,v in enumerate(values,1):
        x=139+(k-1)*68.25
        color=RUST if k==3 else (TEAL if k==14 else "#8FAFAF")
        h=1.21*v
        p.rect(x-20,baseline-h,40,h,color,min(5,h/2))
        if k in (3,14):
            p.rect(x-46,baseline-h-33,92,26,CREAM,3)
            p.text(x,baseline-h-20,f"{v:.2f}",23,color,900,"center")
        p.text(x,306,str(k),20,color if k in (3,14) else INK,800 if k in (3,14) else 500,"center")
    p.text(49,305,"层" if zh else "Layer",19,MUTED,600)
    p.line(50,332,1198,332,RULE,1.4)
    p.text(50,357,"每层独立计算，每批 2,880 个词元，64 位专家各处理 360 个词元。" if zh else
           "Each layer is balanced separately. All 64 experts receive 360 assignments each.",20,MUTED,500)
    p.save("layers-zh" if zh else "layers",preview)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--preview",type=Path,help="optional directory for raster proofs")
    args=cli.parse_args()
    for chinese in (False,True):
        for draw in (hero,swap,layers):
            draw(chinese,args.preview)

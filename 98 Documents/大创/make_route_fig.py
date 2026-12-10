# -*- coding: utf-8 -*-
"""Generate the technical-route diagram for the proposal (PIL only)."""
import math
from PIL import Image, ImageDraw, ImageFont

W, H = 1500, 900
FONT = r"C:\Windows\Fonts\msyh.ttc"
FONTB = r"C:\Windows\Fonts\msyhbd.ttc"

def f(size, bold=False):
    return ImageFont.truetype(FONTB if bold else FONT, size)

img = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(img)

INK = "#1F1F1F"
DARK = "#2F3B4A"
SENSE_H, SENSE_L = "#2F5597", "#DEEAF6"
PLAN_H, PLAN_L = "#1F6F6B", "#D9EEEC"
EXEC_H, EXEC_L = "#8A6100", "#FFF2CC"
GRAY_H, GRAY_L = "#44546A", "#EDEFF3"

def box(x0, y0, x1, y1, fill, outline, width=2, radius=12):
    d.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=fill, outline=outline, width=width)

def center_text(x, y, text, size, color=INK, bold=False, spacing=4):
    d.multiline_text((x, y), text, font=f(size, bold), fill=color,
                     anchor="mm", align="center", spacing=spacing)

def arrow(x0, y0, x1, y1, color=DARK, width=4, head=11):
    d.line([x0, y0, x1, y1], fill=color, width=width)
    ang = math.atan2(y1 - y0, x1 - x0)
    for s in (-1, 1):
        a = ang + s * math.radians(28)
        d.line([x1, y1, x1 - head * math.cos(a), y1 - head * math.sin(a)], fill=color, width=width)

def dashed_line(x0, y0, x1, y1, color="#7F7F7F", width=2, dash=7, gap=6):
    L = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    t = 0
    while t < L:
        e = min(t + dash, L)
        d.line([x0 + ux * t, y0 + uy * t, x0 + ux * e, y0 + uy * e], fill=color, width=width)
        t = e + gap

# ---------- top ----------
box(250, 22, 1250, 108, GRAY_L, GRAY_H, 2, 14)
center_text(750, 52, "场景与任务建模", 27, DARK, True)
center_text(750, 86, "端部上料—初步拼装 · 搜索/采集/装车/运输/卸车/搭建 · 工艺偏序与工位约束", 20, INK)

# ---------- columns ----------
cols = [
    (40, 470, "感知层：主动观测与形状推理", SENSE_H, SENSE_L, [
        ("多源观测融合", "腕部相机 + 双外部相机"),
        ("多假设形状补全", "PCN / PoinTr / ShapeFormer"),
        ("手性判别", "E(3) 不变性缺陷 → 手性特征"),
        ("信息熵主动视角", "信息增益 / 成本 / 停止准则"),
    ]),
    (520, 950, "决策层：抓取规划与协同调度", PLAN_H, PLAN_L, [
        ("抓取位姿求解", "力闭合 / 可达 / 避碰"),
        ("非稳态接触建模", "摩擦锥 / 稳定域 / pivoting"),
        ("工艺约束任务分配", "偏序图 / Operad / ALNS"),
        ("鲁棒重调度", "滚动时域 / 局部修复"),
    ]),
    (1000, 1430, "执行层：误差补偿与柔顺操作", EXEC_H, EXEC_L, [
        ("执行器建模", "背隙 / 迟滞 / 摩擦"),
        ("残差补偿", "逆运动学 + 残差学习"),
        ("柔顺放置", "虚拟力觉 / 阻抗控制"),
        ("多车协同执行", "时空窗 / 工位互锁"),
    ]),
]

for x0, x1, head, hc, lc, items in cols:
    box(x0, 140, x1, 192, hc, hc, 2, 10)
    center_text((x0 + x1) / 2, 166, head, 24, "white", True)
    ys = [(212, 312), (332, 432), (452, 552), (572, 672)]
    for (y0, y1), (t1, t2) in zip(ys, items):
        box(x0, y0, x1, y1, lc, hc, 2, 10)
        center_text((x0 + x1) / 2, (y0 + y1) / 2 - 13, t1, 24, INK, True)
        center_text((x0 + x1) / 2, (y0 + y1) / 2 + 22, t2, 20, "#404040")

for cx in (235, 735, 1215):
    arrow(cx, 110, cx, 137, GRAY_H, 3, 9)

arrow(474, 402, 516, 402, DARK, 4, 11)
arrow(954, 402, 996, 402, DARK, 4, 11)

for cx in (235, 735, 1215):
    dashed_line(cx, 675, cx, 718, "#7F7F7F", 2)
    d.polygon([(cx, 727), (cx - 6, 716), (cx + 6, 716)], fill="#7F7F7F")

# ---------- uncertainty band ----------
box(40, 730, 1430, 785, "#F2F2F2", "#7F7F7F", 2, 10)
center_text(735, 758, "不确定性主线：形状后验熵  →  抓取成功概率  →  执行误差分布  →  任务可靠性", 21, DARK, True)

# ---------- validation chevrons ----------
labels = ["Isaac Sim 仿真", "索玛缩比平台", "真机单站", "双车协同", "混料换型"]
n = len(labels)
gap = 18
bw = (1360 - gap * (n - 1)) / n
x = 40
y0, y1 = 820, 878
for idx, lab in enumerate(labels):
    box(x, y0, x + bw, y1, GRAY_L if idx < 2 else "#E2EFDA", GRAY_H, 2, 8)
    center_text(x + bw / 2, (y0 + y1) / 2, lab, 20, INK, idx == 4)
    if idx < n - 1:
        ax0 = x + bw + 2
        arrow(ax0, (y0 + y1) / 2, ax0 + gap - 4, (y0 + y1) / 2, GRAY_H, 2, 6)
    x += bw + gap

out = r"E:\Soma_coForge\98 Documents\大创\fig_technical_route.png"
img.save(out, dpi=(300, 300))
print("saved", out, img.size)


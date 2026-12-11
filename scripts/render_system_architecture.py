"""Render the FinGraph architecture overview as a presentation-ready PNG."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "FinGraph_System_Architecture.png"
WIDTH, HEIGHT = 1920, 1200

BG = "#F3F7F6"
WHITE = "#FFFFFF"
INK = "#102B36"
MUTED = "#5E737A"
LINE = "#BDD0CF"
GREEN = "#078B74"
GREEN_DARK = "#06715F"
TEAL_LIGHT = "#E5F3F0"
BLUE = "#3283A0"
BLUE_LIGHT = "#EAF3F7"
PURPLE = "#7C5BC7"
PURPLE_LIGHT = "#F0ECFA"
AMBER = "#D68C16"
AMBER_LIGHT = "#FFF4DF"
PINK = "#C3487D"
PINK_LIGHT = "#F9EAF1"

FONT_REG = "C:/Windows/Fonts/segoeui.ttf"
FONT_BOLD = "C:/Windows/Fonts/segoeuib.ttf"
FONT_SEMIBOLD = "C:/Windows/Fonts/seguisb.ttf"


def font(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont:
    path = FONT_BOLD if weight == "bold" else FONT_SEMIBOLD if weight == "semibold" else FONT_REG
    return ImageFont.truetype(path, size)


image = Image.new("RGB", (WIDTH, HEIGHT), BG)
draw = ImageDraw.Draw(image)


def text(x: int, y: int, value: str, size: int, color=INK, weight="regular", anchor=None):
    draw.text((x, y), value, font=font(size, weight), fill=color, anchor=anchor)


def rounded_box(box, fill=WHITE, outline=LINE, radius=22, width=2):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def draw_pill(box, label, fill, color, size=17):
    draw.rounded_rectangle(box, radius=15, fill=fill)
    text(box[0] + 14, box[1] + 6, label, size, color, "semibold")


def draw_card(box, tag, title, body_lines, accent, tint=WHITE, title_size=27):
    x1, y1, x2, y2 = box
    rounded_box(box, tint, LINE, 20, 2)
    draw.rounded_rectangle((x1, y1, x1 + 9, y2), radius=5, fill=accent)
    text(x1 + 28, y1 + 19, tag.upper(), 15, accent, "bold")
    text(x1 + 28, y1 + 48, title, title_size, INK, "bold")
    y = y1 + 91
    for line in body_lines:
        text(x1 + 28, y, line, 18, MUTED)
        y += 27


def arrow_path(points, color=GREEN, width=4, dash=False, head=13):
    for start, end in zip(points, points[1:]):
        if dash:
            x1, y1 = start
            x2, y2 = end
            if x1 == x2:
                low, high = sorted((y1, y2))
                for yy in range(low, high, 18):
                    draw.line((x1, yy, x2, min(yy + 10, high)), fill=color, width=width)
            elif y1 == y2:
                low, high = sorted((x1, x2))
                for xx in range(low, high, 18):
                    draw.line((xx, y1, min(xx + 10, high), y2), fill=color, width=width)
            else:
                draw.line((start, end), fill=color, width=width)
        else:
            draw.line((start, end), fill=color, width=width)
    (x1, y1), (x2, y2) = points[-2], points[-1]
    if abs(x2 - x1) >= abs(y2 - y1):
        direction = 1 if x2 > x1 else -1
        tip = (x2, y2)
        base = (x2 - direction * head, y2)
        draw.polygon([tip, (base[0], base[1] - head * 0.7), (base[0], base[1] + head * 0.7)], fill=color)
    else:
        direction = 1 if y2 > y1 else -1
        tip = (x2, y2)
        base = (x2, y2 - direction * head)
        draw.polygon([tip, (base[0] - head * 0.7, base[1]), (base[0] + head * 0.7, base[1])], fill=color)


def section(y1: int, y2: int, number: str, label: str, description: str, accent: str):
    rounded_box((55, y1, 1865, y2), "#EDF3F2", "#DFE9E7", 26, 2)
    draw.ellipse((82, y1 + 23, 122, y1 + 63), fill=accent)
    text(102, y1 + 43, number, 18, WHITE, "bold", anchor="mm")
    text(140, y1 + 20, label, 21, INK, "bold")
    text(140, y1 + 47, description, 15, MUTED)


# Header
draw.rounded_rectangle((0, 0, WIDTH, 12), radius=0, fill=GREEN)
text(70, 38, "FinGraph", 22, GREEN, "bold")
text(70, 74, "System Architecture", 42, INK, "bold")
text(72, 128, "Fraud intelligence platform · data pipeline, graph models, analyst application", 20, MUTED)
draw_pill((1510, 48, 1845, 88), "FINAL PROJECT OVERVIEW", TEAL_LIGHT, GREEN_DARK, 16)

# Section panels
section(180, 555, "01", "Data & model preparation", "Full ledger retained; graph learning operates on the documented 100K sample.", GREEN)
section(610, 1125, "02", "Analyst application & investigation", "React interface backed by REST services, persistent records, and graph queries.", BLUE)

# Offline pipeline cards
draw_card((90, 285, 345, 465), "Source data", "PaySim CSV", ["6,362,620 transactions", "Simulator transaction history"], GREEN, WHITE, 27)
draw_card((435, 285, 810, 465), "ETL pipeline", "Feature engineering", ["Clean and enrich transaction rows", "Temporal activity and balance features", "Full engineered dataset preserved"], BLUE, WHITE, 25)
draw_card((925, 245, 1275, 375), "Persistent ledger", "Full transaction data", ["6.36M rows → PostgreSQL"], GREEN, TEAL_LIGHT, 25)
draw_card((925, 405, 1275, 530), "Graph scope · seed 42", "Heterogeneous sample", ["100K transactions · 1.57% of source"], PURPLE, PURPLE_LIGHT, 24)
draw_card((1400, 405, 1815, 530), "Model development", "Train & evaluate", ["GraphSAGE scorer · GAT experiment", "Temporal train / validation / test"], AMBER, AMBER_LIGHT, 25)

# Offline arrows and branch
arrow_path([(345, 375), (435, 375)], GREEN, 5)
arrow_path([(810, 375), (870, 375), (870, 310), (925, 310)], GREEN, 4)
arrow_path([(870, 375), (870, 467), (925, 467)], PURPLE, 4)
arrow_path([(1275, 467), (1400, 467)], PURPLE, 5)
draw_pill((831, 285, 914, 319), "FULL", GREEN, WHITE, 13)
draw_pill((831, 446, 914, 480), "SAMPLE", PURPLE, WHITE, 13)

# Runtime cards
draw_pill((80, 710, 237, 746), "ANALYST", BLUE_LIGHT, BLUE, 15)
draw_card((80, 760, 310, 940), "Web client", "React dashboard", ["Transactions & accounts", "Network & Rings", "Alerts · cases · reports"], BLUE, WHITE, 24)
draw_card((405, 760, 730, 940), "Application API", "FastAPI REST", ["Routes and validation", "Account risk aggregation", "Cases, alerts and reports"], GREEN, WHITE, 26)
draw_card((845, 675, 1205, 835), "Model services", "GraphSAGE + GAT", ["Risk scoring and attention explanations", "Supported 100K graph sample"], GREEN, WHITE, 25)
draw_card((845, 875, 1205, 1050), "Graph services", "Neo4j investigations", ["Neighborhoods and money flows", "Heuristic fraud-ring leads"], BLUE, WHITE, 24)
draw_card((1350, 675, 1790, 835), "Operational database", "PostgreSQL", ["Full transaction ledger", "Risk assessments · alerts · cases"], GREEN, TEAL_LIGHT, 27)
draw_card((1350, 875, 1790, 1050), "Relationship database", "Neo4j", ["Account and transaction links", "Device · IP · merchant · session"], BLUE, BLUE_LIGHT, 27)

# Runtime flow arrows
arrow_path([(310, 850), (405, 850)], BLUE, 5)
arrow_path([(730, 850), (845, 755)], GREEN, 5)
arrow_path([(730, 870), (785, 870), (785, 960), (845, 960)], BLUE, 4)
arrow_path([(1205, 755), (1350, 755)], GREEN, 5)
arrow_path([(1205, 962), (1350, 962)], BLUE, 5)

# API direct storage access via the clear routing band above the service cards
arrow_path([(700, 760), (700, 635), (1570, 635), (1570, 675)], GREEN_DARK, 3)
draw_pill((1005, 618, 1297, 650), "LEDGER · CASES · REPORTS", WHITE, GREEN_DARK, 13)

# Offline artifacts into runtime systems; routed through the gap between lanes.
arrow_path([(1610, 530), (1610, 570), (1250, 570), (1250, 650), (1205, 700)], AMBER, 3, dash=True)
draw_pill((1305, 552, 1515, 584), "MODEL CHECKPOINTS", AMBER_LIGHT, AMBER, 13)
arrow_path([(1275, 467), (1315, 467), (1315, 910), (1350, 910)], PURPLE, 3, dash=True)
arrow_path([(1275, 310), (1835, 310), (1835, 755), (1790, 755)], GREEN_DARK, 3, dash=True)
draw_pill((1580, 292, 1780, 324), "FULL LEDGER LOAD", TEAL_LIGHT, GREEN_DARK, 13)

# Model scope notes
draw_pill((85, 1068, 952, 1102), "GNN & GAT COVERAGE: 100K GRAPH SAMPLE · OTHER LEDGER ROWS ARE OUTSIDE CURRENT CHECKPOINTS", AMBER_LIGHT, "#875800", 14)
draw_pill((976, 1068, 1787, 1102), "RING CANDIDATES ARE HEURISTIC LEADS · ENTITY LINKS ARE PROJECT-GENERATED", WHITE, MUTED, 14)

# Footer
text(70, 1150, "FinGraph  |  Data → Graph → Risk → Investigation", 15, MUTED)
text(1850, 1150, "SYSTEM OVERVIEW", 13, GREEN_DARK, "bold", anchor="ra")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
image.save(OUTPUT, format="PNG", optimize=True)
print(OUTPUT)

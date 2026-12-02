"""SA Invest shared kit: dark theme, branded canvas (logo + name on every image), tables, Telegram helpers.
Reuse this file in every SA Invest agent. Logo: assets/logo.png (text mark is used if missing)."""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests
from matplotlib.patches import FancyBboxPatch

BRAND_NAME = "SA Invest"
BRAND_TAGLINE = "INVESTMENT RESEARCH"
LOGO_PATH = Path("assets/logo.png")
OUT = Path("out")

BG, PANEL, FG, MUTED, GRID = "#0b1220", "#111a2e", "#e6edf3", "#8b98b0", "#26324a"
RICH, CHEAP, AMBER, BLUE = "#ff5d73", "#2ee59d", "#ffb454", "#4cc9f0"
PALETTE = ["#4cc9f0", "#ffb454", "#2ee59d", "#ff5d73", "#b48ead", "#f7d070", "#6c8cff",
           "#ff8fab", "#7bdff2", "#c3f584", "#e0aaff", "#ffa07a", "#9aa5b8"]

_footer = ""


def set_footer(text):
    global _footer
    _footer = text

try:                                    # proper Persian shaping/direction in matplotlib
    import arabic_reshaper
    try:
        from bidi import get_display            # python-bidi >= 0.5
    except ImportError:
        from bidi.algorithm import get_display  # older python-bidi

    def fa(t):
        t = str(t)
        return get_display(arabic_reshaper.reshape(t)) if any("\u0600" <= c <= "\u06ff" for c in t) else t
except Exception as _e:                 # libraries missing -> plain text
    print(f"persian shaping disabled: {_e}")

    def fa(t):
        return str(t)


def set_style():
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": FG,
        "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
        "axes.grid": True, "grid.alpha": .55, "grid.linewidth": .6,
        "font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold",
        "axes.titlecolor": FG, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 9, "font.family": "DejaVu Sans",
    })


def add_brand(fig, size):
    fw, fh = size
    h = .56 / fh                         # logo box is .56in tall on every canvas size
    x_right = .975
    y0 = 1 - .70 / fh
    logo = None
    if LOGO_PATH.exists():
        try:
            logo = plt.imread(str(LOGO_PATH))
        except Exception as e:
            print(f"logo unreadable ({e}); using text mark")
    if logo is not None:
        ar = logo.shape[1] / logo.shape[0]
        w = min(h * fh / fw * ar, .16)
        x0 = x_right - w - .006
        fig.add_artist(FancyBboxPatch((x0 - .006, y0 - .004), w + .012, h + .008,
                                      boxstyle="round,pad=0,rounding_size=.006", transform=fig.transFigure,
                                      fc="#f4f6fa", ec="none", alpha=.96))
        ax = fig.add_axes([x0, y0, w, h]); ax.imshow(logo); ax.axis("off"); ax.set_zorder(10)
    else:
        w = h * fh / fw
        x0 = x_right - w
        fig.add_artist(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=.008",
                                      transform=fig.transFigure, fc=BLUE, ec="none"))
        fig.text(x0 + w / 2, y0 + h / 2, "SA", ha="center", va="center", fontsize=17, fontweight="bold", color=BG)
    tx = x0 - .014
    fig.text(tx, y0 + h / 2 + .006, BRAND_NAME.upper(), ha="right", va="center", fontsize=15, fontweight="bold", color=FG)
    fig.text(tx, y0 + h / 2 - .022 * 8 / fh, BRAND_TAGLINE, ha="right", va="center", fontsize=7.5, color=MUTED)


def canvas(title, nr, nc, sub=None, size=(14, 8), ratios=None, hratios=None, left=.055, hspace=.42, wspace=.24):
    fig = plt.figure(figsize=size)
    top_pad = .155 * 8 / size[1]
    gs = fig.add_gridspec(nr, nc, hspace=hspace, wspace=wspace, left=left, right=.975,
                          top=1 - top_pad, bottom=.085 * 8 / size[1] + .01, width_ratios=ratios, height_ratios=hratios)
    ytop = 1 - .045 * 8 / size[1]
    fig.text(.055, ytop, title, fontsize=21, fontweight="bold", color=FG, ha="left", va="top")
    if sub:
        fig.text(.055, ytop - .05 * 8 / size[1], sub, fontsize=11.5, color=MUTED, ha="left", va="top")
    yl = 1 - top_pad + .03 * 8 / size[1]
    fig.add_artist(plt.Line2D([.055, .975], [yl, yl], color=BLUE, lw=1.6, alpha=.8))
    add_brand(fig, size)
    return fig, gs


def save(fig, name):
    fig.text(.975, .012, _footer, fontsize=8, color=MUTED, ha="right")
    OUT.mkdir(exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def draw_table(ax, header, rows, col_x, colors=None, fs=11.5, bold_rows=()):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); ax.grid(False); ax.set_facecolor(BG)
    n = len(rows) + 1
    h = 1 / n
    for hd, x in zip(header, col_x):
        ax.text(x, 1 - h / 2, hd, ha="center", va="center", color=MUTED, fontsize=fs - 1.5, fontweight="bold")
    ax.plot([0, 1], [1 - h] * 2, color=GRID, lw=1.2)
    for i, r in enumerate(rows):
        y = 1 - h * (i + 1.5)
        for j, (v, x) in enumerate(zip(r, col_x)):
            c = colors[i][j] if colors and colors[i][j] else FG
            ax.text(x, y, v, ha="center", va="center", color=c, fontsize=fs,
                    fontweight="bold" if (j == 0 or i in bold_rows) else "normal")
        ax.plot([0, 1], [y - h / 2] * 2, color=GRID, lw=.4)


def tg_text(token, chat, text):
    requests.post(f"https://api.telegram.org/bot{token}/sendMessage", data={"chat_id": chat, "text": text}, timeout=30)


def tg_album(token, chat, paths, caption):
    paths = [str(p) for p in paths if p]
    k = max(1, -(-len(paths) // 10))
    size = -(-len(paths) // k)
    for c in range(0, len(paths), size):
        chunk = paths[c:c + size]
        files, media = {}, []
        for i, p in enumerate(chunk):
            files[f"f{i}"] = open(p, "rb")
            m = {"type": "photo", "media": f"attach://f{i}"}
            if c == 0 and i == 0:
                m["caption"] = caption
            media.append(m)
        for _ in range(3):
            try:
                for f in files.values():
                    f.seek(0)
                r = requests.post(f"https://api.telegram.org/bot{token}/sendMediaGroup",
                                  data={"chat_id": chat, "media": json.dumps(media)}, files=files, timeout=120)
                if r.ok:
                    break
                print("telegram:", r.status_code, r.text[:200])
            except Exception as e:
                print("telegram error:", e)
            time.sleep(4)
        for f in files.values():
            f.close()

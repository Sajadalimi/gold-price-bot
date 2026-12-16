# -*- coding: utf-8 -*-
"""Image pages for Telegram (every page carries the SA Invest logo + name)."""
import os, re
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BRAND = "SA Invest"
FIG_W, FIG_H = 14, 19.2
ASPECT = FIG_H / FIG_W
NAVY, TEAL, GOLD, INK, GREY, LIGHT = "#0B2545", "#13A89E", "#C9A227", "#1B1F27", "#6B7280", "#F3F5F8"
GREEN, RED, AMBER = "#1E8E5A", "#C0392B", "#B7791F"
UP = 61
N = lambda s: f"\u2066{s}\u2069"            # keep numbers left-to-right inside Persian sentences


# ----------------------------------------------------------------- helpers
def norm_fa(s):
    if not isinstance(s, str):
        return s
    s = s.replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ").replace("\u200d", "")
    return re.sub(r"\s+", " ", s).strip()


def _fa(txt):
    import matplotlib
    txt = str(txt)
    try:
        newer = tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 11)
    except Exception:
        newer = False
    if newer:
        return txt
    import arabic_reshaper
    from bidi.algorithm import get_display
    return get_display(arabic_reshaper.reshape(txt))


def ensure_fonts():
    import matplotlib.font_manager as fm
    fdir = os.path.join(HERE, "assets", "fonts")
    os.makedirs(fdir, exist_ok=True)
    base = "https://raw.githubusercontent.com/rastikerdar/vazirmatn/master/fonts/ttf/"
    for fn in ("Vazirmatn-Regular.ttf", "Vazirmatn-Bold.ttf"):
        p = os.path.join(fdir, fn)
        if not os.path.exists(p):
            try:
                import requests
                open(p, "wb").write(requests.get(base + fn, timeout=60).content)
            except Exception as e:
                print("font download failed:", e)
        if os.path.exists(p):
            fm.fontManager.addfont(p)
    return "Vazirmatn"


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": [ensure_fonts(), "DejaVu Sans"], "axes.unicode_minus": False})
    return plt


def draw_logo(ax, x, y, h):
    from matplotlib.patches import FancyBboxPatch
    lp = os.path.join(HERE, "assets", "logo.png")
    if os.path.exists(lp):
        import matplotlib.image as mpimg
        img = mpimg.imread(lp); r = img.shape[1] / img.shape[0]
        ax.imshow(img, extent=(x, x + h * r * ASPECT, y, y + h), aspect="auto", zorder=5)
        ax.text(x + h * r * ASPECT + 0.012, y + h / 2, BRAND, color="white", fontsize=max(13, h * 500),
                fontweight="bold", va="center", ha="left")
        return
    wsq = h * ASPECT
    ax.add_patch(FancyBboxPatch((x, y), wsq, h, boxstyle="round,pad=0,rounding_size=0.006", fc=GOLD, ec="none",
                                zorder=5, transform=ax.transAxes))
    ax.text(x + wsq / 2, y + h / 2, "SA", color=NAVY, fontsize=max(12, h * 440), fontweight="bold", ha="center",
            va="center", zorder=6)
    ax.text(x + wsq + 0.012, y + h / 2, BRAND, color="white", fontsize=max(13, h * 500), fontweight="bold",
            va="center", ha="left")


def new_page(title, subtitle, footer):
    plt = setup_mpl()
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=110, facecolor="white")
    root = fig.add_axes([0, 0, 1, 1]); root.set_xlim(0, 1); root.set_ylim(0, 1); root.axis("off")
    root.add_patch(plt.Rectangle((0, 0.915), 1, 0.085, fc=NAVY, ec="none"))
    root.add_patch(plt.Rectangle((0, 0.912), 1, 0.003, fc=GOLD, ec="none"))
    draw_logo(root, 0.035, 0.930, 0.052)
    root.text(0.965, 0.962, _fa(title), color="white", fontsize=24, fontweight="bold", ha="right", va="center")
    root.text(0.965, 0.932, _fa(subtitle), color="#C8D3E3", fontsize=12, ha="right", va="center")
    root.add_patch(plt.Rectangle((0, 0), 1, 0.038, fc=NAVY, ec="none"))
    draw_logo(root, 0.03, 0.0065, 0.026)
    root.text(0.965, 0.019, _fa(footer), color="#C8D3E3", fontsize=9.5, ha="right", va="center")
    return plt, fig, root


def draw_table(root, top, rowh, cols, rows, fs=9.5, x0=0.03, w=0.94, bold=()):
    plt = setup_mpl()
    root.add_patch(plt.Rectangle((x0, top - 0.003), w, rowh, fc=NAVY, ec="none"))
    for title, x, al in cols:
        root.text(x, top + rowh / 2 - 0.003, _fa(title), color="white", fontsize=fs, fontweight="bold", ha=al, va="center")
    for i, row in enumerate(rows):
        y = top - (i + 1) * rowh
        if i % 2 == 0:
            root.add_patch(plt.Rectangle((x0, y - 0.003), w, rowh, fc=LIGHT, ec="none"))
        for (title, x, al), v in zip(cols, row):
            col = INK
            if isinstance(v, tuple):
                v, col = v
            b = title in bold
            root.text(x, y + rowh / 2 - 0.003, _fa(v), fontsize=fs + (1 if b else 0), fontweight="bold" if b else "normal",
                      color=NAVY if (b and col == INK) else col, ha=al, va="center")
    return top - (len(rows) + 1) * rowh


def section(root, y, text):
    root.text(0.965, y, _fa(text), fontsize=13, fontweight="bold", color=NAVY, ha="right", va="center")
    root.plot([0.03, 0.965], [y - 0.011, y - 0.011], color=GOLD, lw=1.2)


def f0(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:,.0f}"


def f1(x, nd=1, mult=1.0, suf=""):
    return "-" if x is None or not np.isfinite(x) else f"{x * mult:.{nd}f}{suf}"


def capf(x, price, hi=3.0):
    """Price-like number; values at the model cap are shown with a leading >= (model hit its 3x limit)."""
    if x is None or not np.isfinite(x):
        return "-"
    return ("≥" if x >= 0.995 * hi * price else "") + f"{x:,.0f}"


def sgn(x):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:+.0f}%"


def updown(x):
    if x is None or not np.isfinite(x):
        return INK
    return GREEN if x > 0.10 else (RED if x < -0.10 else AMBER)


def verdict(fair_up):
    if not np.isfinite(fair_up):
        return ("-", INK)
    if fair_up > 0.15:
        return ("ارزان", GREEN)
    if fair_up < -0.15:
        return ("گران", RED)
    return ("منصفانه", AMBER)


def robust_cell(conf_row):
    if conf_row is None or len(conf_row) == 0 or not np.isfinite(conf_row.get("r_state", np.nan)):
        return ("-", INK)
    up = conf_row["r_state"] == UP
    wk = conf_row.get("r_week", 0) == UP
    mark = "~" if conf_row.get("r_src") == "excel" else ""
    txt = f"D{'▲' if up else '▼'} W{'▲' if wk else '▼'}{mark}"
    return (txt, GREEN if up else RED)


# ----------------------------------------------------------------- page 1: portfolio
def page_portfolio(ctx, out):
    rep, d, val, conf = ctx["rep"], ctx["d"], ctx["val"], ctx["conf"]
    t = rep["table"]; n = len(t)
    plt, fig, root = new_page("پرتفوی پیشنهادی سهام – هفتگی",
                              f"داده‌های {ctx['date']}  |  افق ۱ ماهه  |  نرخ بدون ریسک ۳٪ ماهانه",
                              "Black-Litterman · Resampled Max-Sharpe · HRP · ERC · Robust · ارزش بنیادی · حداکثر ۱۰ سهم · خروجی مدل، توصیه نیست")
    from matplotlib.patches import FancyBboxPatch
    cards = [("بازده مورد انتظار ماهانه", f"{rep['mu']*100:.1f}%", TEAL), ("نوسان ماهانه پرتفوی", f"{rep['vol']*100:.1f}%", NAVY),
             ("نسبت شارپ (سهام)", f"{rep['sharpe']:.2f}", NAVY), ("بتای پرتفوی", f"{rep['beta']:.2f}", NAVY),
             ("درآمد ثابت (۳٪ ماهانه)", f"{rep['cash']*100:.0f}%", GOLD)]
    cw, gap, y0, ch = 0.172, 0.0125, 0.815, 0.072
    for i, (lab, v, col) in enumerate(cards):
        x = 0.965 - (i + 1) * cw - i * gap
        root.add_patch(FancyBboxPatch((x, y0), cw, ch, boxstyle="round,pad=0,rounding_size=0.008", fc=LIGHT, ec="#E1E6EE", lw=1))
        root.add_patch(plt.Rectangle((x + cw - 0.006, y0 + 0.008), 0.004, ch - 0.016, fc=col, ec="none"))
        root.text(x + cw / 2, y0 + ch * 0.64, v, fontsize=24, fontweight="bold", color=col if col != GOLD else "#8A6D0B", ha="center", va="center")
        root.text(x + cw / 2, y0 + ch * 0.20, _fa(lab), fontsize=10.5, color=GREY, ha="center", va="center")
    cols = [("ردیف", 0.965, "right"), ("نماد", 0.935, "right"), ("شرکت", 0.875, "right"), ("وزن", 0.715, "center"),
            ("قیمت", 0.655, "center"), ("قیمت تعادلی", 0.585, "center"), ("ارزش ذاتی", 0.51, "center"),
            ("حاشیه امنیت", 0.435, "center"), ("Robust", 0.36, "center"), ("بازده مورد انتظار", 0.285, "center"),
            ("نوسان", 0.21, "center"), ("بتا", 0.16, "center"), ("سهم از ریسک", 0.095, "center"), ("قضاوت", 0.045, "center")]
    rows = []
    for i, r in t.iterrows():
        v = val.loc[r["i"]]; sym = r["سهم"]
        crow = conf.loc[sym] if sym in conf.index else None
        up = v["fair_up"]
        rows.append([str(i + 1), sym, norm_fa(r["نام شرکت"])[:15], f"{r['w']*100:.1f}%", f0(r["قیمت"]),
                     f0(v["equilibrium"]), f0(v["intrinsic"]), (sgn(up), updown(up)), robust_cell(crow),
                     f"{r['mu']*100:.1f}%", f"{r['vol']*100:.0f}%", f"{r['beta']:.2f}", f"{r['rc']*100:.0f}%",
                     verdict(up)])
    yb = draw_table(root, 0.790, 0.0325, cols, rows, fs=9.5, bold=("نماد", "وزن"))
    if rep["cash"] > 0.005:
        root.add_patch(plt.Rectangle((0.03, yb - 0.003), 0.94, 0.0325, fc="#FBF6E5", ec="none"))
        root.text(0.935, yb + 0.0325 / 2 - 0.003, _fa("درآمد ثابت – بازده ۳٪ ماهانه، بدون ریسک"), fontsize=10, ha="right", va="center", color="#8A6D0B")
        root.text(0.715, yb + 0.0325 / 2 - 0.003, f"{rep['cash']*100:.1f}%", fontsize=10.5, fontweight="bold", ha="center", va="center", color="#8A6D0B")
        root.text(0.285, yb + 0.0325 / 2 - 0.003, "3.0%", fontsize=9.5, ha="center", va="center", color="#8A6D0B")
        yb -= 0.0325
    root.text(0.965, yb - 0.018, _fa("حاشیه امنیت = ارزش منصفانه (میانگین هندسی قیمت تعادلی و ارزش ذاتی) نسبت به قیمت  |  Robust: D روزانه، W هفتگی، علامت ~ یعنی تخمین از اکسل"),
              fontsize=8.5, color=GREY, ha="right", va="center")
    ax1 = fig.add_axes([0.03, 0.07, 0.42, 0.30])
    labels = list(t["سهم"]) + (["درآمد ثابت"] if rep["cash"] > 0.005 else [])
    sizes = list(t["w"]) + ([rep["cash"]] if rep["cash"] > 0.005 else [])
    pal = ["#0B2545", "#13A89E", "#C9A227", "#3E6FB0", "#7BC6CC", "#8D99AE", "#E07A5F", "#5B8E7D", "#B08968", "#4A4E69", "#D9D9D9"]
    ax1.pie(sizes, colors=pal[:len(sizes)], startangle=90, counterclock=False, wedgeprops=dict(width=0.38, edgecolor="white", linewidth=2))
    ax1.text(0, 0.06, _fa("تخصیص"), ha="center", fontsize=15, fontweight="bold", color=NAVY)
    ax1.text(0, -0.12, _fa(f"{n} سهم"), ha="center", fontsize=11, color=GREY)
    ax1.legend([_fa(f"{l}  {N(f'{s*100:.1f}%')}") for l, s in zip(labels, sizes)], loc="center left", bbox_to_anchor=(0.98, 0.5),
               frameon=False, fontsize=9.5, handlelength=1, handleheight=1)
    ax2 = fig.add_axes([0.60, 0.095, 0.33, 0.23])
    yy = np.arange(n)[::-1]
    ax2.barh(yy + 0.19, t["w_risky"] * 100, height=0.36, color=NAVY, label=_fa("وزن"))
    ax2.barh(yy - 0.19, t["rc"] * 100, height=0.36, color=GOLD, label=_fa("سهم از ریسک"))
    ax2.set_yticks(yy); ax2.set_yticklabels([_fa(s) for s in t["سهم"]], fontsize=10)
    ax2.xaxis.set_major_formatter(lambda v, p: f"{v:.0f}%"); ax2.tick_params(axis="x", labelsize=9, colors=GREY)
    for s in ("top", "right", "left"):
        ax2.spines[s].set_visible(False)
    ax2.spines["bottom"].set_color("#D5DAE3"); ax2.tick_params(axis="y", length=0)
    ax2.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax2.set_title(_fa("وزن در برابر سهم از ریسک"), fontsize=12, color=NAVY, fontweight="bold", pad=10)
    return save(fig, out, "1_portfolio")


def save(fig, out, name):
    import matplotlib.pyplot as plt
    p = os.path.join(out, f"{name}.png")
    fig.savefig(p, dpi=110, facecolor="white")
    plt.close(fig)
    return p


# ----------------------------------------------------------------- page 2: valuation
def page_valuation(ctx, out):
    rep, d, val, meta = ctx["rep"], ctx["d"], ctx["val"], ctx["vmeta"]
    t = rep["table"]
    plt, fig, root = new_page("ارزش‌گذاری بنیادی: قیمت تعادلی و ارزش ذاتی",
                              f"داده‌های {ctx['date']}  |  همه مقادیر به ریال و بر پایه داده‌های اکسل",
                              "قیمت تعادلی: رگرسیون‌های مقطعی بازار · ارزش ذاتی: DDM · FCFE · FCFF · Residual Income")
    section(root, 0.890, "الف) قیمت تعادلی (مدل‌های بازار) و ارزش ذاتی (مدل‌های جریان نقدی)")
    cols = [("نماد", 0.965, "right"), ("قیمت", 0.905, "center"), ("تعادلی", 0.835, "center"), ("P/E", 0.77, "center"),
            ("P/B", 0.71, "center"), ("P/S", 0.65, "center"), ("EV/EBIT", 0.59, "center"), ("ذاتی", 0.52, "center"),
            ("DDM", 0.455, "center"), ("FCFE", 0.395, "center"), ("FCFF", 0.335, "center"), ("RI", 0.275, "center"),
            ("حاشیه تعادلی", 0.205, "center"), ("حاشیه ذاتی", 0.135, "center"), ("قضاوت", 0.06, "center")]
    rows = []
    for _, r in t.iterrows():
        v = val.loc[r["i"]]
        pz = r["قیمت"]
        rows.append([r["سهم"], f0(pz), (capf(v["equilibrium"], pz), NAVY), capf(v["eq_pe"], pz), capf(v["eq_pb"], pz), capf(v["eq_ps"], pz),
                     capf(v["eq_ev"], pz), (capf(v["intrinsic"], pz), NAVY), capf(v["int_ddm"], pz), capf(v["int_fcfe"], pz),
                     capf(v["int_fcff"], pz), capf(v["int_ri"], pz), (sgn(v["eq_up"]), updown(v["eq_up"])), (sgn(v["int_up"]), updown(v["int_up"])),
                     verdict(v["fair_up"])])
    yb = draw_table(root, 0.855, 0.0265, cols, rows, fs=9, bold=("نماد",))
    root.text(0.965, yb - 0.014, _fa("ستون‌های P/E، P/B، P/S و EV/EBIT قیمت تعادلی هر مدل را نشان می‌دهند؛ DDM، FCFE، FCFF و RI ارزش ذاتی هر مدل هستند. «-» یعنی داده کافی نیست."),
              fontsize=8.5, color=GREY, ha="right")
    # ---- fundamentals vs industry
    ytop = yb - 0.050
    section(root, ytop + 0.012, "ب) متغیرهای بنیادی در برابر صنعت")
    pe_ind = d["P/E (ttm)"].where(d["P/E (ttm)"] > 0).groupby(d["صنعت"]).transform("median")
    cols2 = [("نماد", 0.965, "right"), ("P/E", 0.91, "center"), ("P/E صنعت", 0.85, "center"), ("P/B", 0.795, "center"),
             ("P/S", 0.745, "center"), ("EV/EBIT", 0.69, "center"), ("P/FCFF", 0.63, "center"), ("ROE", 0.575, "center"),
             ("حاشیه عملیاتی", 0.515, "center"), ("بدهی/حقوق", 0.45, "center"), ("رشد درآمد ۳س", 0.385, "center"),
             ("رشد سود ۳س", 0.32, "center"), ("رشد g0", 0.265, "center"), ("Ke", 0.215, "center"),
             ("سود تقسیمی", 0.16, "center"), ("امتیاز ارزش", 0.1, "center")]
    rows2 = []
    for _, r in t.iterrows():
        i = r["i"]; x = d.loc[i]; v = val.loc[i]
        rows2.append([r["سهم"], f1(x["P/E (ttm)"]), f1(pe_ind[i]), f1(x["P/B"]), f1(x["P/S"], 2), f1(x["EV/EBIT"]), f1(x["P/FCFF"]),
                      f1(x["ROE"], 0, 100, "%"), f1(x["OP Margin"], 0, 100, "%"), f1(x["Debt/Eq"], 2), f1(x["Revenue 3-Yr GR"], 0, 100, "%"),
                      f1(x["NI 3-Yr GR"], 0, 100, "%"), f1(v["g0"], 0, 100, "%"), f1(v["ke"], 0, 100, "%"),
                      f1(x["Dividend Yield"], 1, 100, "%"), f1(ctx["f"].loc[i, "value"], 1)])
    yb2 = draw_table(root, ytop - 0.020, 0.0265, cols2, rows2, fs=8.5, x0=0.03, w=0.94, bold=("نماد",))
    # ---- assumptions card
    from matplotlib.patches import FancyBboxPatch
    yc = yb2 - 0.008
    h = yc - 0.052
    root.add_patch(FancyBboxPatch((0.03, 0.052), 0.935, h, boxstyle="round,pad=0,rounding_size=0.008", fc=LIGHT, ec="#E1E6EE", lw=1))
    reg = meta["reg"]
    lines = [
        f"فرض‌های مدل: نرخ بدون ریسک ماهانه {N('3%')} ⇐ سالانه {N(f'{meta['rf_ann']*100:.1f}%')} (جانشین تورم)؛ پرمیوم ریسک واقعی {N(f'{meta['erp']*100:.0f}%')}؛ رشد واقعی بلندمدت {N(f'{meta['g_real']*100:.0f}%')}.",
        f"رشد بلندمدت اسمی gT برابر {N(f'{meta['gT']*100:.1f}%')} ؛ هزینه سرمایه Ke از CAPM (rf و بتا و پرمیوم ریسک) با میانه {N(f'{meta['ke_med']*100:.0f}%')} ؛ میانه رشد آغازین {N(f'{meta['g0_med']*100:.0f}%')} که طی ۵ سال به gT می‌رسد.",
        f"قیمت تعادلی: میانگین وزنی ۴ رگرسیون پایدار (R²) — P/E: {N(f'{reg['pe']['r2']:.2f}')} · P/B: {N(f'{reg['pb']['r2']:.2f}')} · P/S: {N(f'{reg['ps']['r2']:.2f}')} · EV/EBIT: {N(f'{reg['ev']['r2']:.2f}')} (متغیرها: ROE، رشد، حاشیه، اهرم، بتا، بخش، اندازه).",
        "ارزش ذاتی: ترکیب وزنی DDM (۱۵٪)، FCFE (۲۵٪)، FCFF با WACC (۲۵٪) و Residual Income با محوشدن ROE (۳۵٪)؛ هر مدل بین ۰٫۱۵ تا ۳ برابر قیمت محدود شده است (بیشتر از آن خطای مدل است).",
        "حاشیه امنیت = ارزش منصفانه ÷ قیمت − ۱ ؛ ارزش منصفانه میانگین هندسی قیمت تعادلی و ارزش ذاتی است. بیش از ۱۵٪ = ارزان، کمتر از ۱۵٪- = گران.",
    ]
    for k, ln in enumerate(lines):
        root.text(0.955, 0.052 + h - 0.016 - k * (h - 0.02) / len(lines), _fa(ln), fontsize=8.4, color=INK, ha="right", va="center")
    return save(fig, out, "2_valuation")


# ----------------------------------------------------------------- page 3: technical
def page_technical(ctx, out):
    rep, d, tm, conf, hist = ctx["rep"], ctx["d"], ctx["tm"], ctx["conf"], ctx["hist"]
    t = rep["table"]
    src_txt = "داده‌های روزانه TSETMC (oxtapus)" if ctx["src"] == "oxtapus" else "تخمین از داده‌های اکسل (تاریخچه قیمت در دسترس نبود)"
    plt, fig, root = new_page("تحلیل تکنیکال و تاییدیه اندیکاتور Robust",
                              f"منبع تاییدیه Robust: {src_txt}",
                              "Robust (KAMA + ATR band + SuperTrend state) · مدل‌های تکنیکال از داده‌های اکسل · SA Invest")
    section(root, 0.897, "الف) وضعیت Robust و مدل‌های تکنیکال")
    cols = [("نماد", 0.965, "right"), ("Robust روزانه", 0.90, "center"), ("هفتگی", 0.835, "center"), ("روز از تغییر", 0.775, "center"),
            ("فاصله تا حد ضرر", 0.71, "center"), ("حد ضرر Robust", 0.64, "center"), ("هشدار شکست", 0.575, "center"),
            ("قیمت تعادل تکنیکال", 0.505, "center"), ("انحراف از تعادل", 0.435, "center"), ("RSI", 0.38, "center"),
            ("MFI", 0.335, "center"), ("چینش MA", 0.285, "center"), ("موقعیت ۵۰روزه", 0.225, "center"),
            ("جریان پول", 0.16, "center"), ("امتیاز تکنیکال", 0.095, "center"), ("تایید", 0.04, "center")]
    rows = []
    for _, r in t.iterrows():
        i, sym = r["i"], r["سهم"]
        c = conf.loc[sym] if sym in conf.index else None
        x = d.loc[i]; m = tm.loc[i]
        up = c is not None and c["r_state"] == UP
        wk = c is not None and c.get("r_week", 0) == UP
        pend = c is not None and bool(c.get("r_pending", False))
        ok = up and not pend
        rows.append([sym, (("صعودی" if up else "نزولی"), GREEN if up else RED), (("صعودی" if wk else "نزولی"), GREEN if wk else RED),
                     f1(c["r_bars"] if c is not None else np.nan, 0), f1(c["r_dist"] if c is not None else np.nan, 1),
                     f0(c["r_stop"] if c is not None else np.nan), (("دارد" if pend else "ندارد"), RED if pend else GREEN),
                     f0(m["eq_tech"]), (sgn(m["dev_eq"]), updown(-m["dev_eq"] + 0.3)), f1(x["RSI"], 0), f1(x["MFI"], 0),
                     f"{int(m['stack'])}/4", f1(m["pos50"], 0, 100, "%"), f1(m["vol_surge"], 1, 1, "x"), f1(m["tech_score"], 1),
                     (("✓" if ok else "✗"), GREEN if ok else RED)])
    yb = draw_table(root, 0.855, 0.031, cols, rows, fs=8.5, bold=("نماد",))
    root.text(0.965, yb - 0.012, _fa("حد ضرر Robust خط محافظ اندیکاتور است؛ فاصله تا آن بر حسب ATR سنجیده می‌شود. «روز از تغییر» تعداد کندل‌های بعد از آخرین تغییر روند است."),
              fontsize=8.5, color=GREY, ha="right")
    ytop = yb - 0.045
    section(root, ytop + 0.012, "ب) نمودار قیمت با خطوط اندیکاتور Robust (۱۵۰ کندل اخیر)" if hist else "ب) امتیاز تکنیکال و انحراف از قیمت تعادل تکنیکال")
    if hist:
        for k, (_, r) in enumerate(t.iterrows()):
            sym = r["سهم"]
            g = hist.get(norm_fa(sym))
            if g is None:
                continue
            from technicals import robust_indicator
            ind = robust_indicator(g["high"], g["low"], g["close"])
            row, col = divmod(k, 5)
            hgt = (ytop - 0.07) / 2 - 0.035
            ax = fig.add_axes([0.04 + col * 0.19, ytop - 0.045 - (row + 1) * (hgt + 0.035), 0.165, hgt])
            sl = slice(-150, None)
            x = np.arange(len(g))[sl]
            ax.plot(x, g["close"].values[sl], color="#374151", lw=1.1)
            ax.plot(x, ind["edge_series"][sl], color="#00BFFF", lw=1.3)
            ax.plot(x, ind["stop_series"][sl], color="#FF6347", lw=1.3)
            ax.set_xticks([]); ax.tick_params(axis="y", labelsize=7, colors=GREY)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_title(_fa(sym) + ("  ▲" if ind["state"] == UP else "  ▼"), fontsize=10, fontweight="bold",
                         color=GREEN if ind["state"] == UP else RED, pad=3)
    else:
        ax = fig.add_axes([0.08, 0.09, 0.40, ytop - 0.14])
        yy = np.arange(len(t))[::-1]
        sc = [tm.loc[i, "tech_score"] for i in t["i"]]
        ax.barh(yy, sc, color=[TEAL if s > 0 else RED for s in sc])
        ax.set_yticks(yy); ax.set_yticklabels([_fa(s) for s in t["سهم"]], fontsize=10)
        ax.set_title(_fa("امتیاز تکنیکال (z)"), fontsize=12, color=NAVY, fontweight="bold")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax2 = fig.add_axes([0.58, 0.09, 0.37, ytop - 0.14])
        dv = [tm.loc[i, "dev_eq"] * 100 for i in t["i"]]
        ax2.barh(yy, dv, color=[AMBER if v > 50 else TEAL for v in dv])
        ax2.set_yticks(yy); ax2.set_yticklabels([_fa(s) for s in t["سهم"]], fontsize=10)
        ax2.set_title(_fa("انحراف قیمت از تعادل تکنیکال (٪)"), fontsize=12, color=NAVY, fontweight="bold")
        for s in ("top", "right"):
            ax2.spines[s].set_visible(False)
    return save(fig, out, "3_technical")


# ----------------------------------------------------------------- page 4: models
def page_models(ctx, out):
    c, fw, vm = ctx["cfg"], ctx["fw"], ctx["vmeta"]
    plt, fig, root = new_page("مدل‌ها و روش‌شناسی", f"داده‌های {ctx['date']}  |  پارامترهای واقعی همین اجرا",
                              "همه محاسبات روی داده‌های دو فایل اکسل و تاریخچه قیمت انجام می‌شود · خروجی مدل، توصیه سرمایه‌گذاری نیست")
    from matplotlib.patches import FancyBboxPatch
    an = ctx["an"]; rep = ctx["rep"]
    items = [
        ("فیلتر و آماده‌سازی داده",
         [f"ادغام ۷ شیت اسکرینر و فایل صنایع؛ {N(ctx['n_all'])} سهم ← {N(ctx['n_univ'])} سهم با داده معتبر.",
          "بدون هیچ محدودیت وزنی، صنعتی، نقدشوندگی و صف خرید؛ تنها قید: حداکثر ۱۰ سهم در پرتفوی."],
         "N → N_valid  |  max 10 stocks"),
        ("امتیاز بنیادی چندعاملی (Rank-Normal z)",
         [f"ارزش {N(str(int(fw['value']*100))+'%')} · شکاف ارزش‌گذاری {N(str(int(fw['gap']*100))+'%')} · کیفیت {N(str(int(fw['quality']*100))+'%')} · رشد {N(str(int(fw['growth']*100))+'%')} · تکنیکال {N(str(int(fw['tech']*100))+'%')} · جریان صنعت {N(str(int(fw['flow']*100))+'%')} · مومنتوم {N(str(int(fw['momentum']*100))+'%')} · نقدشوندگی {N(str(int(fw['liq']*100))+'%')}",
          "ضرایب P/E، P/B، P/S، EV/EBIT، P/FCFF، P/FCFE نسبت به صنعت؛ رشد ۱، ۳ و ۵ ساله و فصلی؛ ROE، حاشیه‌ها، اهرم و نقدینگی."],
         "score = Σ w_k · z_k"),
        ("ارزش‌گذاری: قیمت تعادلی و ارزش ذاتی",
         [f"تعادلی: ۴ رگرسیون مقطعی (P/E،P/B،P/S،EV/EBIT) · ذاتی: DDM، FCFE، FCFF و Residual Income با Ke میانه {N(f'{vm['ke_med']*100:.0f}%')} و gT={N(f'{vm['gT']*100:.0f}%')}.",
          "ارزش منصفانه = میانگین هندسی دو قیمت؛ شکاف آن با قیمت بازار به‌عنوان یک عامل وارد امتیاز می‌شود."],
         "V = Σ CF_t/(1+k)^t + TV"),
        ("تاییدیه تکنیکال Robust + مدل‌های اکسل",
         [f"پورت دقیق اندیکاتور Robust (KAMA سریع/کند، میانگین TR، حالت SuperTrend)؛ فقط سهام با روند صعودی روزانه وارد بهینه‌سازی می‌شوند. منبع: {N(ctx['src'])}",
          "امتیاز تکنیکال: چینش SMA، مومنتوم تعدیل‌شده با نوسان، موقعیت در کانال دانچیان، RSI/MFI، رشد جریان پول و انحراف از قیمت تعادل تکنیکال."],
         "state = UP if close < stop → DOWN"),
        ("مدل ریسک",
         [f"نوسان و بتا از ترکیب ۳۶ماهه (۵۰٪)، ۶۰هفته (۳۰٪)، ۹۰روزه (۲۰٪)؛ تعدیل Blume؛ نوسان بازار σm={N(f'{rep['sig_m']*100:.1f}%')} از رگرسیون مقطعی.",
          f"همبستگی باقی‌مانده درون صنعت {N(str(c['RHO_IND']))} و درون بخش {N(str(c['RHO_GRP']))}."],
         "Σ = σm²·ββ' + D^½ C D^½"),
        ("بازده مورد انتظار: Black-Litterman",
         [f"پیش‌فرض تعادلی CAPM با بازده بازار {N(f'{ctx['mu_m']*100:.1f}%')} ماهانه (ترکیب ۳ و ۱ ساله) و δ={N(f'{ctx['delta']:.1f}')} ؛ دیدگاه‌ها از امتیاز بنیادی با α=IC·σ·z و IC={N(str(c['IC']))}.",
          f"τ={N(str(c['TAU']))} و عدم‌قطعیت دیدگاه Ω=diag(τΣ)×{N(str(c['BL_CONF']))}."],
         "μ = π + τΣ(τΣ+Ω)⁻¹ α"),
        ("بهینه‌سازی پرتفوی (حداکثر ۱۰ سهم)",
         [f"حداکثر شارپ نسبت به ۳٪ ماهانه با QP محدب؛ بازنمونه‌گیری Michaud با {N(str(c['N_RESAMPLE']))} شبیه‌سازی خطای برآورد؛ ۱۰ سهم برتر انتخاب می‌شود.",
          "ترکیب نهایی: ۶۰٪ حداکثر شارپ + ۲۰٪ Hierarchical Risk Parity + ۲۰٪ Equal-Risk-Contribution."],
         "w = 0.6 w_MS + 0.2 w_HRP + 0.2 w_ERC"),
        ("تخصیص بین سهام و درآمد ثابت (۳٪ ماهانه)",
         [f"تابع مطلوبیت U=μ−½λσ² با λ={N(str(c['RISK_AVERSION']))} ؛ سهم بهینه سهام {N(f'{(1-rep['cash'])*100:.0f}%')} و درآمد ثابت {N(f'{rep['cash']*100:.0f}%')}.",
          "درآمد ثابت دارایی بدون ریسک با بازده ۳٪ ماهانه است."],
         "s* = (μp − rf) / (λ·σp²)"),
        ("تحلیل آماری و احتمالی",
         [f"شبیه‌سازی مونت‌کارلو {N('60,000')} مسیر با توزیع t-Student چندمتغیره (df=5) برای بازده ماهانه؛ VaR و CVaR، احتمال زیان و شکست درآمد ثابت.",
          "مرز کارا، همبستگی مدل، تجزیه ریسک سیستماتیک/خاص و فاصله اطمینان بازده مورد انتظار."],
         "r ~ t(df=5), N=60,000"),
    ]
    h, gap, top = 0.0875, 0.0045, 0.895
    for k, (title, lines, formula) in enumerate(items):
        y = top - (k + 1) * (h + gap)
        root.add_patch(FancyBboxPatch((0.03, y), 0.935, h, boxstyle="round,pad=0,rounding_size=0.007", fc=LIGHT, ec="#E1E6EE", lw=1))
        root.add_patch(plt.Rectangle((0.958, y + 0.006), 0.004, h - 0.012, fc=GOLD if k % 2 else TEAL, ec="none"))
        root.text(0.948, y + h - 0.016, _fa(f"{k + 1}) {title}"), fontsize=12, fontweight="bold", color=NAVY, ha="right", va="center")
        for j, ln in enumerate(lines):
            root.text(0.948, y + h - 0.037 - j * 0.0215, _fa(ln), fontsize=9.3, color=INK, ha="right", va="center")
        root.text(0.045, y + 0.012, formula, fontsize=9.5, color=TEAL, ha="left", va="center", family="DejaVu Sans")
    return save(fig, out, "4_models")


# ----------------------------------------------------------------- page 5: statistics
def page_stats(ctx, out):
    an, rep, cfg = ctx["an"], ctx["rep"], ctx["cfg"]
    t = rep["table"]; fi = cfg["FIXED_INCOME"]
    plt, fig, root = new_page("تحلیل آماری و احتمالی پرتفوی", f"داده‌های {ctx['date']}  |  افق ۱ ماهه",
                              "مونت‌کارلو t-Student (df=5) · مرز کارا · تجزیه ریسک · فاصله اطمینان · خروجی مدل، توصیه نیست")
    from matplotlib.patches import FancyBboxPatch
    k = [("احتمال زیان ماهانه", f"{an['p_loss']*100:.0f}%", RED), ("احتمال شکست درآمد ثابت", f"{an['p_below_fi']*100:.0f}%", AMBER),
         ("صدک ۵٪ بازده (VaR)", f"{an['var95']*100:.1f}%", RED), ("میانگین ۵٪ بدترین (CVaR)", f"{an['cvar95']*100:.1f}%", RED),
         ("احتمال μ > rf (خطای برآورد)", f"{an['p_mu_gt_rf']*100:.0f}%", GREEN), ("ضریب تنوع‌بخشی", f"{an['dr']:.2f}", NAVY)]
    cw, gap, y0, ch = 0.148, 0.0092, 0.825, 0.07
    for i, (lab, v, col) in enumerate(k):
        x = 0.965 - (i + 1) * cw - i * gap
        root.add_patch(FancyBboxPatch((x, y0), cw, ch, boxstyle="round,pad=0,rounding_size=0.008", fc=LIGHT, ec="#E1E6EE", lw=1))
        root.add_patch(plt.Rectangle((x + cw - 0.005, y0 + 0.008), 0.003, ch - 0.016, fc=col, ec="none"))
        root.text(x + cw / 2, y0 + ch * 0.63, v, fontsize=20, fontweight="bold", color=col, ha="center", va="center")
        root.text(x + cw / 2, y0 + ch * 0.20, _fa(lab), fontsize=8.8, color=GREY, ha="center", va="center")
    # A) histogram
    root.text(0.965, 0.797, _fa("توزیع بازده ماهانه پرتفوی (مونت‌کارلو)"), fontsize=11.5, fontweight="bold", color=NAVY, ha="right")
    ax = fig.add_axes([0.52, 0.55, 0.44, 0.225]); ax.patch.set_alpha(0)
    r = an["rp"] * 100
    cnts, bins, pats = ax.hist(r, bins=90, range=(np.percentile(r, 0.2), np.percentile(r, 99.8)), color=NAVY, alpha=0.88)
    for b, p in zip(bins[:-1], pats):
        if b < an["var95"] * 100:
            p.set_facecolor(RED)
    ax.axvline(fi * 100, color=GOLD, ls="--", lw=1.8); ax.axvline(an["mean"] * 100, color=TEAL, lw=1.8)
    ax.set_yticks([]); ax.xaxis.set_major_formatter(lambda v, p: f"{v:.0f}%")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.legend([_fa("درآمد ثابت ۳٪"), _fa("میانگین")], frameon=False, fontsize=8.5, loc="upper right")
    # B) frontier
    root.text(0.48, 0.797, _fa("مرز کارا و خط بازار سرمایه (۱۰ سهم منتخب)"), fontsize=11.5, fontweight="bold", color=NAVY, ha="right")
    ax = fig.add_axes([0.06, 0.55, 0.40, 0.225]); ax.patch.set_alpha(0)
    if an.get("front") is not None:
        fr = an["front"]; ax.plot(fr[:, 0] * 100, fr[:, 1] * 100, color=NAVY, lw=2)
        tv, tr = an["tang"]
        xs = np.array([0, max(fr[:, 0].max(), an["stocks_pts"][:, 0].max()) * 1.1])
        ax.plot(xs * 100, (cfg["RF_MONTHLY"] + (tr - cfg["RF_MONTHLY"]) / tv * xs) * 100, color=GOLD, lw=1.4, ls="--")
        ax.scatter([tv * 100], [tr * 100], s=70, color=TEAL, zorder=5)
    sp = an["stocks_pts"]; ax.scatter(sp[:, 0] * 100, sp[:, 1] * 100, s=26, color=GREY, alpha=0.8)
    ax.scatter([an["vol_p"] * 100], [an["mu_p"] * 100], s=90, color=RED, marker="D", zorder=6)
    ax.scatter([rep["vol"] * 100], [rep["mu"] * 100], s=90, color=GOLD, marker="*", zorder=6)
    ax.scatter([0], [cfg["FIXED_INCOME"] * 100], s=60, color=GOLD, zorder=6)
    ax.set_xlabel(_fa("نوسان ماهانه (٪)"), fontsize=9); ax.set_ylabel(_fa("بازده (٪)"), fontsize=9)
    ax.xaxis.set_major_formatter(lambda v, p: f"{v:.0f}"); ax.tick_params(labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend([_fa("مرز کارا"), _fa("CML"), _fa("مماسی"), _fa("سهام منتخب"), _fa("پرتفوی (سهام)"), _fa("پرتفوی کل"), _fa("درآمد ثابت")][:7],
              frameon=False, fontsize=7.5, loc="lower right")
    # C) correlation heatmap
    root.text(0.48, 0.520, _fa("همبستگی ضمنی مدل"), fontsize=11.5, fontweight="bold", color=NAVY, ha="right")
    ax = fig.add_axes([0.075, 0.285, 0.33, 0.21])
    syms = list(ctx["d"].loc[ctx["w"].index, "سهم"])
    im = ax.imshow(an["corr"], cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(syms))); ax.set_yticks(range(len(syms)))
    ax.set_xticklabels([_fa(s) for s in syms], rotation=90, fontsize=7.5); ax.set_yticklabels([_fa(s) for s in syms], fontsize=7.5)
    for a in range(len(syms)):
        for b in range(len(syms)):
            ax.text(b, a, f"{an['corr'][a, b]:.1f}", ha="center", va="center", fontsize=6.3, color="white" if an["corr"][a, b] > 0.55 else INK)
    # D) probability tables
    root.text(0.965, 0.520, _fa("جدول احتمالات و صدک‌ها"), fontsize=11.5, fontweight="bold", color=NAVY, ha="right")
    lab = {">0": "بازده > ۰٪", ">3": "بازده > ۳٪ (درآمد ثابت)", ">10": "بازده > ۱۰٪", ">20": "بازده > ۲۰٪", "<-5": "بازده < −۵٪", "<-10": "بازده < −۱۰٪"}
    rows = [[lab[a], (f"{b*100:.0f}%", GREEN if a.startswith(">") else RED)] for a, b in an["probs"]]
    yb = draw_table(root, 0.490, 0.0195, [("رویداد", 0.955, "right"), ("احتمال", 0.72, "center")], rows, fs=8.8, x0=0.52, w=0.445)
    rows = [[f"صدک {q}", f"{v*100:.1f}%"] for q, v in an["pct"].items()]
    yb2 = draw_table(root, yb - 0.010, 0.0195, [("صدک بازده", 0.955, "right"), ("مقدار", 0.72, "center")], rows, fs=8.8, x0=0.52, w=0.445)
    # E) variance decomposition + stats
    root.text(0.965, 0.222, _fa("تجزیه واریانس هر سهم و آمار پرتفوی"), fontsize=11.5, fontweight="bold", color=NAVY, ha="right")
    ax = fig.add_axes([0.56, 0.075, 0.38, 0.10]); ax.patch.set_alpha(0)
    xs = np.arange(len(syms)); s_ = an["sys_share"] * 100
    ax.bar(xs, s_, color=NAVY, label=_fa("ریسک سیستماتیک")); ax.bar(xs, 100 - s_, bottom=s_, color=GOLD, label=_fa("ریسک خاص"))
    ax.set_xticks(xs); ax.set_xticklabels([_fa(s) for s in syms], rotation=60, fontsize=7.5)
    ax.yaxis.set_major_formatter(lambda v, p: f"{v:.0f}%"); ax.tick_params(axis="y", labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    st = [["بازده مورد انتظار سهام", f"{an['mu_p']*100:.1f}%"], ["نوسان ماهانه سهام", f"{an['vol_p']*100:.1f}%"],
          ["فاصله اطمینان ۹۵٪ بازده", f"{an['ci'][0]*100:.1f}% تا {an['ci'][1]*100:.1f}%"], ["چولگی / کشیدگی", f"{an['skew']:.2f} / {an['kurt']:.2f}"],
          ["تعداد مؤثر سهام (1/HHI)", f"{an['eff_n']:.1f}"], ["سهم ریسک سیستماتیک پرتفوی", f"{an['sys_port']*100:.0f}%"],
          ["نسبت شارپ مماسی (۱۰ سهم)", f"{an['tang_sharpe']:.2f}" if np.isfinite(an['tang_sharpe']) else "-"]]
    draw_table(root, 0.205, 0.0200, [("شاخص", 0.455, "right"), ("مقدار", 0.12, "center")], st, fs=8.6, x0=0.03, w=0.46)
    return save(fig, out, "5_statistics")


# ----------------------------------------------------------------- page 6: best valued universe
def page_top(ctx, out):
    d, val, f, conf, tm, rep = ctx["d"], ctx["val"], ctx["f"], ctx["conf"], ctx["tm"], ctx["rep"]
    score = 0.40 * f["gap"] + 0.20 * f["value"] + 0.20 * f["quality"] + 0.20 * f["growth"]
    top = score.nlargest(20).index
    held = set(rep["table"]["i"])
    plt, fig, root = new_page("۲۰ سهم برتر از نظر ارزندگی بنیادی", f"داده‌های {ctx['date']}  |  کل بازار",
                              "امتیاز = ۴۰٪ شکاف ارزش‌گذاری + ۲۰٪ ارزش + ۲۰٪ کیفیت + ۲۰٪ رشد · خروجی مدل، توصیه نیست")
    cols = [("رتبه", 0.965, "right"), ("نماد", 0.935, "right"), ("صنعت", 0.875, "right"), ("قیمت", 0.745, "center"),
            ("تعادلی", 0.685, "center"), ("ذاتی", 0.625, "center"), ("حاشیه", 0.565, "center"), ("P/E", 0.515, "center"),
            ("P/B", 0.47, "center"), ("ROE", 0.425, "center"), ("رشد سود ۳س", 0.365, "center"), ("z ارزش", 0.305, "center"),
            ("z کیفیت", 0.25, "center"), ("z رشد", 0.20, "center"), ("امتیاز", 0.155, "center"), ("Robust", 0.10, "center"),
            ("پرتفوی", 0.045, "center")]
    rows = []
    for k, i in enumerate(top):
        x, v = d.loc[i], val.loc[i]; sym = x["سهم"]
        rows.append([str(k + 1), sym, norm_fa(x["صنعت"])[:18], f0(x["قیمت"]), f0(v["equilibrium"]), f0(v["intrinsic"]),
                     (sgn(v["fair_up"]), updown(v["fair_up"])), f1(x["P/E (ttm)"]), f1(x["P/B"]), f1(x["ROE"], 0, 100, "%"),
                     f1(x["NI 3-Yr GR"], 0, 100, "%"), f1(f.loc[i, "value"], 1), f1(f.loc[i, "quality"], 1), f1(f.loc[i, "growth"], 1),
                     f1(score[i], 1), robust_cell(conf.loc[sym] if sym in conf.index else None),
                     (("✓" if i in held else ""), GREEN)])
    draw_table(root, 0.872, 0.0375, cols, rows, fs=8.8, bold=("نماد",))
    return save(fig, out, "6_top_valuation")


def build_pages(ctx, out_dir):
    pages = []
    for fn in (page_portfolio, page_valuation, page_technical, page_models, page_stats, page_top):
        try:
            pages.append(fn(ctx, out_dir)); print("page ok:", fn.__name__)
        except Exception as e:
            import traceback; traceback.print_exc()
            print("page failed:", fn.__name__, e)
    return pages
"""Wykresy wydatków we wszystkich sklepach razem. Zapisuje obok tego skryptu:

  * wydatki_roczne_sklepy.png - kolejne lata, sklepy internetowe (Allegro, AliExpress,
    ricardo.ch, Galaxus, Amazon, InPost Buy, Leroy Merlin, Zalando) i zakupy dopisane
    ręcznie w reczne/,
  * wydatki_miesieczne_12m.png i wydatki_tygodniowe_12m.png - ostatnie 12 miesięcy,
    to samo plus Biedronka (e-paragony), z podziałem kolumn na sklepy,
  * wydatki_12m.csv - liczby z obu wykresów (tydzień/miesiąc × sklep),
  * wydatki_wykresy.html - lata, 12 miesięcy i 52 tygodnie w Plotly (interaktywne).

Czyta gotowe zakupy.csv każdego sklepu (Allegro bez pozycji z etykietami) i
biedronka_receipts.csv. Kwoty z dostawą i cłem, po rabatach i zwrotach.
Uruchomienie: uv run --with plotly --project allegro python wydatki_razem.py"""
import csv
from datetime import date, timedelta
from pathlib import Path

import common

HERE = Path(__file__).resolve().parent
SOURCES = [HERE / "allegro/dane/allegro_purchases/zakupy.csv",
           HERE / "aliexpress/dane/aliexpress_purchases/zakupy.csv",
           HERE / "amazon/dane/amazon_purchases/zakupy.csv",
           HERE / "ricardo/dane/ricardo_purchases/zakupy.csv",
           HERE / "galaxus/dane/galaxus_purchases/zakupy.csv",
           HERE / "inpost/dane/inpost_purchases/zakupy.csv",
           HERE / "leroymerlin/dane/leroymerlin_purchases/zakupy.csv",
           HERE / "zalando/dane/zalando_purchases/zakupy.csv",
           HERE / "reczne/dane/zakupy.csv"]
BIEDRONKA = HERE / "biedronka/biedronka_receipts_parsed/biedronka_receipts.csv"
OUT = HERE / "wydatki_roczne_sklepy.png"
OUT_MONTHLY = HERE / "wydatki_miesieczne_12m.png"
OUT_WEEKLY = HERE / "wydatki_tygodniowe_12m.png"
OUT_TABLE = HERE / "wydatki_12m.csv"
OUT_HTML = HERE / "wydatki_wykresy.html"  # te same wykresy w Plotly (interaktywne)

# Stały kolor każdego sklepu (sprawdzona paleta: rozróżnialna także przy daltonizmie),
# niezależny od tego, ile w nim wydano. Najwyżej 7 kolorów + szare „Inne”: sklepy spoza
# listy (ricardo, Galaxus, zakupy dopisane ręcznie) trafiają do „Inne”. Kolejność
# = kolejność warstw w kolumnie, od osi w górę.
SERIES = [("allegro", "Allegro", "#257de0"), ("aliexpress", "AliExpress", "#f47230"),
          ("biedronka", "Biedronka", "#00b894"), ("amazon", "Amazon", "#f2a600"),
          ("zalando", "Zalando", "#ee7fac"), ("leroymerlin", "Leroy Merlin", "#008a17"),
          ("inpost", "InPost Buy", "#6a4ce2")]
OTHER = ("inne", "Inne", "#9a9893")
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def read_rows() -> list[dict]:
    """Wiersze zakupy.csv wszystkich sklepów; zakupy ręczne mają sklep „reczne”."""
    rows = []
    for path in SOURCES:
        if not path.exists():
            print(f"Brak {path} - pomijam")
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if path.parent.parent.name == "reczne":
                    r = {**r, "opis": r.get("sklep", ""), "sklep": "reczne"}
                rows.append(r)
    return rows


def biedronka_rows() -> list[dict]:
    """Pozycje e-paragonów Biedronki w formacie zakupy.csv (cena już po rabatach)."""
    if not BIEDRONKA.exists():
        print(f"Brak {BIEDRONKA} - pomijam Biedronkę")
        return []
    with open(BIEDRONKA, newline="", encoding="utf-8-sig") as f:
        return [{"data": f"{r['data'][6:10]}-{r['data'][3:5]}-{r['data'][:2]}",
                 "cena": r["cena"].replace(",", "."), "dostawa": "0", "cło": "0",
                 "sklep": "biedronka"}
                for r in csv.DictReader(f, delimiter=";") if r["data"] and r["cena"]]


def zl(v: float) -> str:
    return f"{v:,.0f} zł".replace(",", " ")


def stacked_chart(periods: list[tuple[str, str]], sums: dict[str, dict[str, float]],
                  out: Path, title: str, subtitle: str, value_labels: bool,
                  label_every: int = 1) -> None:
    """Kolumny podzielone na sklepy. `periods` = [(klucz, podpis osi)], `sums` =
    {klucz okresu: {seria: kwota}}. Legenda z sumą każdej serii; seria bez wydatków
    w tym okresie nie jest pokazywana."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = [s for s in SERIES + [OTHER]
              if sum(sums.get(k, {}).get(s[0], 0.0) for k, _ in periods) > 0.005]
    totals = [sum(sums.get(k, {}).values()) for k, _ in periods]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    W, H = (11.0 if len(periods) > 20 else 9.0), 5.6
    fig = plt.figure(figsize=(W, H), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax = fig.add_axes((0.75 / W, 0.75 / H, 1 - 2.75 / W, 1 - 1.95 / H))
    ax.set_facecolor(SURFACE)
    x = range(len(periods))
    width = 0.62 if len(periods) <= 20 else 0.72
    bottom = [0.0] * len(periods)
    for key, name, color in series:
        part = [sums.get(k, {}).get(key, 0.0) for k, _ in periods]
        # krawędź w kolorze tła = odstęp między segmentami
        ax.bar(x, part, width=width, bottom=bottom, color=color, edgecolor=SURFACE,
               linewidth=1.0, zorder=2, label=f"{name} · {zl(sum(part))}")
        bottom = [b + p for b, p in zip(bottom, part)]
    if value_labels:
        for i, v in enumerate(totals):
            if v > 0:
                ax.annotate(zl(v), (i, v), xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", color=INK, fontsize=8)
    else:  # tylko najwyższa kolumna
        i = max(range(len(totals)), key=lambda j: totals[j])
        if totals[i] > 0:
            ax.annotate(f"{zl(totals[i])} ({periods[i][1]})", (i, totals[i]), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", color=INK,
                        fontsize=8)
    # legenda w kolejności warstw od góry, jak kolumny
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(1.01, 1.0),
              frameon=False, fontsize=8.5, labelcolor=INK2, handlelength=1.2)
    fig.text(0.75 / W, 1 - 0.22 / H, title, color=INK, fontsize=13, ha="left", va="top")
    fig.text(0.75 / W, 1 - 0.55 / H, subtitle, color=INK2, fontsize=9, ha="left", va="top",
             linespacing=1.4)
    ax.set_xticks([i for i in x if i % label_every == 0 or i == len(periods) - 1])
    ax.set_xticklabels([periods[i][1] for i in x if i % label_every == 0
                        or i == len(periods) - 1], color=INK2, fontsize=8.5)
    ax.set_xlim(-0.6, len(periods) - 0.4)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: zl(v)))
    ax.tick_params(axis="y", colors=INK2, labelsize=8.5, length=0)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def chart_data(rows: list[dict], today: date) -> list[dict]:
    """Dane trzech wykresów zbiorczych: lata (sklepy internetowe i zakupy ręczne, bez
    Biedronki - jak wydatki_roczne_sklepy.png), ostatnie 12 miesięcy i 52 tygodnie
    (wszystko, z Biedronką). Każdy: {name, title, subtitle, periods [(klucz, podpis)],
    sums {klucz: {seria: kwota}}}. Bieżący rok, miesiąc i tydzień są niepełne."""
    known = {s[0] for s in SERIES}
    first_month = (date(today.year - 1, today.month, 1) + timedelta(days=32)).replace(day=1)
    months = []
    d = first_month
    while d <= today:
        months.append((d.strftime("%Y-%m"), f"{common.MONTHS_PL[d.month - 1]}\n{d.year}"))
        d = (d + timedelta(days=32)).replace(day=1)
    monday = today - timedelta(days=today.weekday())
    weeks = [(monday - timedelta(weeks=n)) for n in range(51, -1, -1)]  # 52 tygodnie
    week_keys = [(w.isoformat(), f"{w.day:02d}.{w.month:02d}") for w in weeks]

    y_sums: dict[str, dict[str, float]] = {}
    m_sums: dict[str, dict[str, float]] = {}
    w_sums: dict[str, dict[str, float]] = {}
    other_shops: set[str] = set()
    other_years: set[str] = set()
    first_biedronka = None

    def add(sums: dict, period: str, key: str, amount: float) -> None:
        bucket = sums.setdefault(period, {})
        bucket[key] = bucket.get(key, 0.0) + amount

    for r in rows:
        if not r.get("data") or not r.get("cena"):
            continue
        day = date.fromisoformat(r["data"][:10])
        if day > today:
            continue
        shop = r.get("sklep", "")
        key = shop if shop in known else "inne"
        name = common.SHOP_NAMES.get(shop, shop)
        amount = float(r["cena"]) + common.extra_cost(r)
        if shop != "biedronka":
            add(y_sums, str(day.year), key, amount)
            if key == "inne":
                other_years.add(name)
        else:
            first_biedronka = min(first_biedronka or day, day)
        if day >= first_month:
            add(m_sums, day.strftime("%Y-%m"), key, amount)
        wk = day - timedelta(days=day.weekday())
        if wk >= weeks[0]:
            add(w_sums, wk.isoformat(), key, amount)
        if key == "inne" and min(first_month, weeks[0]) <= day:
            other_shops.add(name)

    years = [str(y) for y in range(int(min(y_sums)), today.year + 1)] if y_sums else []
    total = lambda sums: sum(sum(v.values()) for v in sums.values())  # noqa: E731
    notes = []
    if other_shops:
        notes.append("Inne: " + ", ".join(sorted(other_shops)))
    if first_biedronka and first_biedronka > first_month:
        notes.append(f"Biedronka: e-paragony od {first_biedronka:%d.%m.%Y}")
    tail = (" · " + " · ".join(notes)) if notes else ""
    base = "z dostawą i cłem, po rabatach i zwrotach"
    y_total, m_total, w_total = total(y_sums), total(m_sums), total(w_sums)
    return [
        {"name": "lata", "periods": [(y, y) for y in years], "sums": y_sums,
         "title": "Wydatki w sklepach internetowych i ręcznie dopisane w kolejnych latach",
         "subtitle": f"razem {zl(y_total)} · {today.year} do {today:%d.%m} · bez Biedronki"
                     f"\n{base}" + (" · Inne: " + ", ".join(sorted(other_years))
                                     if other_years else "")},
        {"name": "miesiące", "periods": months, "sums": m_sums,
         "title": "Wydatki we wszystkich sklepach - ostatnie 12 miesięcy",
         "subtitle": f"{first_month:%m.%Y} – {today:%d.%m.%Y} · razem {zl(m_total)} · średnio "
                     f"{zl(m_total / len(months))} / miesiąc · "
                     f"{months[-1][1].split(chr(10))[0]} niepełny\n{base}{tail}"},
        {"name": "tygodnie", "periods": week_keys, "sums": w_sums,
         "title": "Wydatki we wszystkich sklepach - ostatnie 52 tygodnie",
         "subtitle": f"tygodnie od poniedziałku {weeks[0]:%d.%m.%Y} · razem {zl(w_total)} · "
                     f"średnio {zl(w_total / len(weeks))} / tydzień · ostatni tydzień "
                     f"niepełny\n{base}{tail}"},
    ]


def write_table(charts: list[dict]) -> None:
    """wydatki_12m.csv: miesiące i tygodnie × sklepy (to samo co na wykresach)."""
    keys = [s[0] for s in SERIES + [OTHER]]
    names = {s[0]: s[1] for s in SERIES + [OTHER]}
    with open(OUT_TABLE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["okres", "od"] + [names[k] for k in keys] + ["razem"])
        for c, kind in ((charts[1], "miesiąc"), (charts[2], "tydzień")):
            for k, _ in c["periods"]:
                vals = [c["sums"].get(k, {}).get(s, 0.0) for s in keys]
                w.writerow([kind, k] + [f"{v:.2f}" for v in vals] + [f"{sum(vals):.2f}"])


def write_plotly(charts: list[dict], out: Path) -> None:
    """Jeden plik HTML z trzema interaktywnymi wykresami (Plotly, bez internetu:
    biblioteka jest wbudowana w plik). Najechanie na kolumnę pokazuje kwoty
    wszystkich sklepów w tym okresie i sumę; klik w legendzie ukrywa sklep."""
    import plotly.graph_objects as go

    parts = []
    for n, c in enumerate(charts):
        periods = c["periods"]
        labels = [p[1].replace("\n", " ") for p in periods]
        totals = [sum(c["sums"].get(k, {}).values()) for k, _ in periods]
        fig = go.Figure()
        for key, name, color in SERIES + [OTHER]:
            vals = [c["sums"].get(k, {}).get(key, 0.0) for k, _ in periods]
            if sum(vals) < 0.005:
                continue
            fig.add_bar(x=labels, y=vals, name=f"{name} · {zl(sum(vals))}", marker_color=color,
                        marker_line_color=SURFACE, marker_line_width=1.5,
                        hovertemplate=f"{name}: %{{y:,.2f}} zł<extra></extra>")
        # suma nad kolumną (w podpowiedzi zawsze, na wykresie poza tygodniami)
        fig.add_scatter(x=labels, y=totals, mode="text" if len(periods) <= 20 else "none",
                        text=[zl(t) if t > 0 else "" for t in totals], textposition="top center",
                        textfont=dict(color=INK, size=11), name="razem", showlegend=False,
                        hovertemplate="<b>razem: %{y:,.2f} zł</b><extra></extra>")
        title, sub = c["title"], c["subtitle"].replace("\n", "<br>")
        fig.update_layout(
            barmode="stack", bargap=0.3 if len(periods) <= 20 else 0.2, hovermode="x unified",
            separators=", ", paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, height=560,
            font=dict(family="DejaVu Sans, Arial, sans-serif", color=INK2, size=12),
            title=dict(text=f"<span style='color:{INK};font-size:18px'>{title}</span><br>"
                            f"<span style='font-size:12px'>{sub}</span>", x=0.01, y=0.96),
            margin=dict(t=120, l=70, r=20, b=60),
            legend=dict(traceorder="reversed", font=dict(size=12)),
            yaxis=dict(ticksuffix=" zł", tickformat=",.0f", gridcolor=GRID, zeroline=False),
            xaxis=dict(type="category", tickangle=0,
                       nticks=14 if len(periods) > 20 else None))
        parts.append(fig.to_html(full_html=False, include_plotlyjs=(n == 0),
                                 config={"locale": "pl", "displaylogo": False}))
    html = ("<!DOCTYPE html><html lang='pl'><head><meta charset='utf-8'>"
            "<title>Wydatki - wszystkie sklepy</title></head>"
            f"<body style='background:{SURFACE};margin:16px auto;max-width:1200px'>"
            + "".join(f"<section style='margin-bottom:28px'>{p}</section>" for p in parts)
            + "</body></html>")
    out.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    rows = read_rows()
    common.write_yearly_chart(rows, OUT, "", title="Wydatki w sklepach internetowych i ręcznie dopisane w kolejnych latach")
    charts = chart_data(rows + biedronka_rows(), date.today())
    for c, out in ((charts[1], OUT_MONTHLY), (charts[2], OUT_WEEKLY)):
        stacked_chart(c["periods"], c["sums"], out, c["title"], c["subtitle"],
                      value_labels=c is charts[1], label_every=1 if c is charts[1] else 4)
    write_table(charts)
    print(f"Zapisano {OUT}, {OUT_MONTHLY}, {OUT_WEEKLY} i {OUT_TABLE}")
    try:
        write_plotly(charts, OUT_HTML)
        print(f"Zapisano {OUT_HTML}")
    except ImportError:
        print("Brak plotly - pomijam wykresy HTML "
              "(uv run --with plotly --project allegro python wydatki_razem.py)")

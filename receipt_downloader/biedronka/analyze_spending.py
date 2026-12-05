"""
Statystyki zakupów w Biedronce: ile wydajesz tygodniowo, na co, kiedy i gdzie.

Czyta biedronka_receipts_parsed/all_receipts.json (paragony) oraz
biedronka_receipts_parsed/biedronka_receipts.csv (pozycje z czytelnymi nazwami
i kategoriami) i zapisuje raport w Markdown oraz dwa wykresy kolumnowe:

    analiza_wydatkow.md
    wydatki_tygodniowe.png   (tydzień = poniedziałek–niedziela)
    wydatki_miesieczne.png

Średnia tygodniowa = suma wydatków / liczba dni od pierwszego do ostatniego
paragonu * 7.

Użycie:
    uv run analyze_spending.py
    uv run analyze_spending.py --since 2026-10-01 --until 2026-10-31
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PARSED_DIR = BASE_DIR / "biedronka_receipts_parsed"
RECEIPTS_FILE = PARSED_DIR / "all_receipts.json"
ITEMS_FILE = PARSED_DIR / "biedronka_receipts.csv"
REPORT_FILE = BASE_DIR / "analiza_wydatkow.md"
WEEKLY_CHART = BASE_DIR / "wydatki_tygodniowe.png"
MONTHLY_CHART = BASE_DIR / "wydatki_miesieczne.png"
MONTHS_PL = ["sty", "lut", "mar", "kwi", "maj", "cze", "lip", "sie", "wrz", "paź", "lis", "gru"]

WEEKDAYS = ["poniedziałek", "wtorek", "środa", "czwartek", "piątek", "sobota", "niedziela"]
TIME_OF_DAY = [  # (od godziny, do godziny wyłącznie, nazwa)
    (5, 12, "rano (5–12)"),
    (12, 16, "w południe (12–16)"),
    (16, 22, "wieczorem (16–22)"),
    (22, 29, "w nocy (22–5)"),
]
TOP_PRODUCTS = 15


def zl(value: float) -> str:
    return f"{value:,.2f} zł".replace(",", " ").replace(".", ",")


def pct(part: float, whole: float) -> str:
    return f"{part / whole * 100:.0f}%" if whole else "–"


def num(s: str) -> float:
    return float(s.replace(",", ".")) if s else 0.0


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def time_of_day(hour: int) -> str:
    for start, end, name in TIME_OF_DAY:
        if start <= hour < end or start <= hour + 24 < end:
            return name
    return "?"


def load(since: date | None, until: date | None) -> tuple[list[dict], list[dict]]:
    receipts = json.loads(RECEIPTS_FILE.read_text(encoding="utf-8"))
    for r in receipts:
        r["dt"] = datetime.fromisoformat(r["datetime"])
    receipts = [
        r for r in receipts
        if (not since or r["dt"].date() >= since) and (not until or r["dt"].date() <= until)
    ]
    ids = {r["receipt_id"] for r in receipts}
    with ITEMS_FILE.open(encoding="utf-8-sig", newline="") as f:
        items = [row for row in csv.DictReader(f, delimiter=";") if row["id paragonu"] in ids]
    return receipts, items


def report(receipts: list[dict], items: list[dict]) -> str:
    receipts.sort(key=lambda r: r["dt"])
    first, last = receipts[0]["dt"].date(), receipts[-1]["dt"].date()
    days = (last - first).days + 1
    total = sum(r["total"] for r in receipts)
    discount = sum(r["total_discount"] for r in receipts)
    weekly = total / days * 7

    out = [
        "# Analiza wydatków w Biedronce",
        "",
        f"Okres: {first:%d.%m.%Y} – {last:%d.%m.%Y} ({days} dni), "
        f"{len(receipts)} paragonów. Wygenerowano {datetime.now():%d.%m.%Y %H:%M} "
        f"skryptem `analyze_spending.py`.",
        "",
        "Średnia tygodniowa = suma wydatków / liczba dni od pierwszego do ostatniego "
        "paragonu × 7. Przy krótkim okresie traktuj ją jako przybliżenie.",
        "",
        "## Ile wydajesz",
        "",
        table(["", ""], [
            ["Suma", f"**{zl(total)}**"],
            ["Rabaty", f"{zl(discount)}: przed rabatami byłoby {zl(total + discount)}, "
                       f"czyli rabaty obniżyły ceny o {pct(discount, total + discount)}"],
            ["Średnio na tydzień", f"**{zl(weekly)}**"],
            ["Średnio na miesiąc (30 dni)", zl(total / days * 30)],
            ["Średni paragon", zl(total / len(receipts))],
            ["Wizyty w tygodniu (średnio)", f"{len(receipts) / days * 7:.1f}".replace(".", ",")],
        ]),
        "",
        "### Tydzień po tygodniu",
        "",
    ]

    weeks: dict[date, list[dict]] = defaultdict(list)
    for r in receipts:
        monday = r["dt"].date() - timedelta(days=r["dt"].weekday())
        weeks[monday].append(r)
    out.append(table(["Tydzień", "Wydatki", "Wizyty"], [
        [f"{m:%d.%m}–{m + timedelta(days=6):%d.%m.%Y}", zl(sum(r["total"] for r in rs)), len(rs)]
        for m, rs in sorted(weeks.items())
    ]))
    out.append("")
    out.append("Pierwszy i ostatni tydzień mogą być niepełne.")
    out += ["", f"![Wydatki tygodniowe]({WEEKLY_CHART.name})", "",
            f"![Wydatki miesięczne]({MONTHLY_CHART.name})"]

    # --- na co ---
    by_cat: dict[str, float] = defaultdict(float)
    for it in items:
        by_cat[it["kategoria"] or "bez kategorii"] += num(it["cena"])
    items_total = sum(by_cat.values())
    out += [
        "",
        "## Na co",
        "",
        "Kategorie pochodzą z kolumny `kategoria` w `biedronka_product_names.csv`.",
        "",
        table(["Kategoria", "Kwota", "Udział"], [
            [c, zl(v), pct(v, items_total)]
            for c, v in sorted(by_cat.items(), key=lambda kv: -kv[1])
        ]),
    ]

    prod: dict[str, list] = defaultdict(lambda: [0, 0.0, 0.0])
    for it in items:
        p = prod[it["nazwa"]]
        p[0] += 1
        p[1] += num(it["cena"])
        p[2] += num(it["W tym rabat"])
    out += [
        "",
        f"### Produkty: największe wydatki (top {TOP_PRODUCTS})",
        "",
        table(["Produkt", "Ile razy", "Wydatki", "W tym rabaty"], [
            [n, c, zl(s), zl(d) if d else ""]
            for n, (c, s, d) in sorted(prod.items(), key=lambda kv: -kv[1][1])[:TOP_PRODUCTS]
        ]),
        "",
        f"### Produkty: najczęściej kupowane (top {TOP_PRODUCTS})",
        "",
        table(["Produkt", "Ile razy", "Wydatki"], [
            [n, c, zl(s)]
            for n, (c, s, _) in sorted(prod.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))
            [:TOP_PRODUCTS]
        ]),
    ]

    # --- kiedy ---
    wd = Counter(r["dt"].weekday() for r in receipts)
    wd_sum: dict[int, float] = defaultdict(float)
    for r in receipts:
        wd_sum[r["dt"].weekday()] += r["total"]
    tod = Counter(time_of_day(r["dt"].hour) for r in receipts)
    hours = Counter(r["dt"].hour for r in receipts)
    out += [
        "",
        "## Kiedy",
        "",
        "### Dni tygodnia",
        "",
        table(["Dzień", "Wizyty", "Wydatki"], [
            [WEEKDAYS[d], wd.get(d, 0), zl(wd_sum.get(d, 0.0))] for d in range(7)
        ]),
        "",
        "### Pora dnia",
        "",
        table(["Pora", "Wizyty"], [
            [name, tod.get(name, 0)] for _, _, name in TIME_OF_DAY if tod.get(name)
        ]),
        "",
        "Godziny wizyt: " + ", ".join(
            f"{h}:00 ({n}×)" if n > 1 else f"{h}:00" for h, n in sorted(hours.items())
        ) + ".",
        "",
        "### Wszystkie wizyty",
        "",
        table(["Data", "Dzień", "Godzina", "Kwota", "Sklep"], [
            [f"{r['dt']:%d.%m.%Y}", WEEKDAYS[r["dt"].weekday()], f"{r['dt']:%H:%M}",
             zl(r["total"]), r["store"]["number"]]
            for r in receipts
        ]),
    ]

    # --- gdzie ---
    stores: dict[str, list] = defaultdict(lambda: [0, 0.0, ""])
    for r in receipts:
        s = stores[r["store"]["number"]]
        s[0] += 1
        s[1] += r["total"]
        s[2] = f"{r['store']['street']}, {r['store']['city']}"
    out += [
        "",
        "## Gdzie",
        "",
        table(["Sklep", "Adres", "Wizyty", "Wydatki"], [
            [n, addr, c, zl(v)] for n, (c, v, addr) in sorted(stores.items(), key=lambda kv: -kv[1][0])
        ]),
        "",
    ]
    return "\n".join(out)


def period_totals(receipts: list[dict], monthly: bool) -> tuple[list[date], list[float]]:
    """Sumy w kolejnych tygodniach (od poniedziałku) lub miesiącach, także pustych (0 zł)."""
    def start(d: date) -> date:
        return d.replace(day=1) if monthly else d - timedelta(days=d.weekday())

    def step(d: date) -> date:
        if monthly:
            return date(d.year + d.month // 12, d.month % 12 + 1, 1)
        return d + timedelta(days=7)

    sums: dict[date, float] = defaultdict(float)
    for r in receipts:
        sums[start(r["dt"].date())] += r["total"]
    keys, k = [], min(sums)
    while k <= max(sums):
        keys.append(k)
        k = step(k)
    return keys, [sums.get(k, 0.0) for k in keys]


def write_chart(receipts: list[dict], monthly: bool, out_path: Path) -> None:
    """Wykres kolumnowy w stylu wykresów sklepów internetowych (../common.py).
    Niepełny ostatni okres (trwający tydzień lub miesiąc) jest jaśniejszy
    i nie wchodzi do średniej."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (brak matplotlib - pomijam wykresy; uv sync)")
        return
    keys, values = period_totals(receipts, monthly)
    last_day = max(r["dt"].date() for r in receipts)
    end_of_last = (date(keys[-1].year + keys[-1].month // 12, keys[-1].month % 12 + 1, 1)
                   if monthly else keys[-1] + timedelta(days=7)) - timedelta(days=1)
    partial = last_day < end_of_last and date.today() <= end_of_last
    full = values[:-1] if partial and len(values) > 1 else values
    mean = sum(full) / len(full)

    surface, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    bar, bar_partial = "#2a78d6", "#86b6ef"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(max(7.5, 0.55 * len(keys) + 2.5), 4.4), dpi=150)
    fig.patch.set_facecolor(surface)
    ax.set_facecolor(surface)
    colors = [bar] * len(keys)
    if partial:
        colors[-1] = bar_partial
    ax.bar(range(len(keys)), values, color=colors, width=0.7, zorder=2)
    ax.axhline(mean, color=ink2, linestyle=(0, (4, 3)), linewidth=1, zorder=3)
    peak = max(values) or 1
    for i, v in enumerate(values):
        if v:
            ax.text(i, v + peak * 0.015, f"{v:.0f}", color=ink, fontsize=8, ha="center",
                    va="bottom")
    if monthly:
        labels = [f"{MONTHS_PL[k.month - 1]}\n{k.year}" if i == 0 or k.month == 1
                  else MONTHS_PL[k.month - 1] for i, k in enumerate(keys)]
    else:
        labels = [f"{k:%d.%m}" for k in keys]
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(labels, color=ink2, fontsize=8.5,
                       rotation=0 if monthly or len(keys) <= 16 else 90)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f} zł"))
    ax.tick_params(axis="y", colors=ink2, labelsize=8.5, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=grid, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(ink2)
    ax.set_ylim(0, peak * 1.15)
    what = "miesiącach" if monthly else "tygodniach (od poniedziałku)"
    ax.set_title(f"Wydatki w Biedronce w kolejnych {what}", color=ink, fontsize=12,
                 loc="left", pad=34 if partial else 22)
    unit = "miesięcy" if monthly else "tygodni"
    note = (f"Razem {zl(sum(values))}. Linia przerywana: średnio {zl(mean)} "
            f"(z {len(full)} {unit}" + (", bez trwającego" if partial else "") + ").")
    if partial:
        note += f"\nOstatnia, jaśniejsza kolumna jeszcze trwa (dane do {last_day:%d.%m.%Y})."
    ax.text(0, 1.02, note, transform=ax.transAxes, color=ink2, fontsize=8.5, va="bottom")
    fig.tight_layout()
    fig.savefig(out_path, facecolor=surface)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--since", type=date.fromisoformat, help="od daty (RRRR-MM-DD)")
    parser.add_argument("--until", type=date.fromisoformat, help="do daty (RRRR-MM-DD)")
    args = parser.parse_args(argv)

    receipts, items = load(args.since, args.until)
    if not receipts:
        print("Brak paragonów w wybranym okresie.")
        return
    REPORT_FILE.write_text(report(receipts, items), encoding="utf-8")
    print(f"Zapisano analizę wydatków -> {REPORT_FILE.name}")
    write_chart(receipts, False, WEEKLY_CHART)
    write_chart(receipts, True, MONTHLY_CHART)
    print(f"Zapisano wykresy -> {WEEKLY_CHART.name}, {MONTHLY_CHART.name}")


if __name__ == "__main__":
    main()

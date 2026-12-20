"""wydatki_polska.ods - wydatki w Polsce w układzie arkusza „porównanie sklepów.ods”
ze Szwajcarii. Arkusz powstaje od nowa przy każdym uruchomieniu, więc nic w nim nie
poprawiaj ręcznie: poprawki wpisuj do źródeł (niżej).

Zakładki:
  jedzenie                - pozycje e-paragonów Biedronki (nazwa czytelna, kategoria),
  inne                    - sklepy internetowe (zakupy.csv), zakupy dopisane ręcznie
                            (reczne/dane/zakupy.csv) i opłaty stałe, np. czynsz
                            (reczne/dane/oplaty_stale.csv: wpis za każdy miesiąc od-do),
  inne_zagranica          - zakupy za granicą: reczne/dane/zakupy_zagranica.csv (ten sam
                            format) oraz sklepy szwajcarskie (ricardo.ch, Galaxus),
  grupowanie po produkcie - jedzenie: po produkcie i po kategorii,
  grupowanie po sklepie   - inne i inne_zagranica: po sklepie,
  miesięcznie             - jedzenie, inne, inne_zagranica i razem w kolejnych miesiącach,
  porównanie              - ceny za kg/l/szt w Biedronce i w Szwajcarii (mediana z ostatnich
                            12 miesięcy zakupów w szwajcarskim arkuszu, przeliczona po kursie
                            NBP); pary produktów w porownanie_produkty.csv.

Kwoty w złotych, z dostawą i cłem (osobna kolumna), po rabatach i zwrotach.

Uruchomienie (LibreOffice zamienia wynik na .ods):
    uv run --with openpyxl --project allegro python wydatki_polska.py [--od 2026-09-01]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import common

HERE = Path(__file__).resolve().parent
OUT = HERE / "wydatki_polska.ods"
OD = "2026-09-01"  # początek życia w Polsce
BIEDRONKA = HERE / "biedronka/biedronka_receipts_parsed/biedronka_receipts.csv"
SHOPS = ["allegro", "aliexpress", "amazon", "inpost", "leroymerlin", "zalando",
         "ricardo", "galaxus"]
ABROAD_SHOPS = {"ricardo", "galaxus"}  # sklepy szwajcarskie -> inne_zagranica
RECZNE = HERE / "reczne/dane/zakupy.csv"
RECZNE_ZAGRANICA = HERE / "reczne/dane/zakupy_zagranica.csv"
# opłaty stałe (czynsz itp.): nazwa,kwota,od (RRRR-MM),do (RRRR-MM, puste = bez końca),dzień
OPLATY_STALE = HERE / "reczne/dane/oplaty_stale.csv"
PAIRS = HERE / "porownanie_produkty.csv"
# arkusz ze Szwajcarii (można podać inny: zmienna środowiskowa WYDATKI_CH_ODS)
CH_ODS = Path(os.environ.get("WYDATKI_CH_ODS", Path.home() / "MEGAsync/zDropboxa/jan draisma/"
              "Berno przyjazd/życie w Bernie/wydatki/porównanie sklepów.ods"))
MONEY = '#,##0.00 "zł"'
COLUMNS = ["data", "nazwa", "procent/sztuk/kg", "cena", "za kg/l/sztukę", "sklep",
           "W tym rabat"]


def num(text) -> float:
    return float(str(text).replace("\xa0", "").replace(" ", "").replace(",", ".") or 0)


# --------------------------------------------------------------------------- #
# Źródła
# --------------------------------------------------------------------------- #
def food(since: str) -> list[dict]:
    if not BIEDRONKA.exists():
        print(f"Brak {BIEDRONKA} - zakładka jedzenie będzie pusta")
        return []
    out = []
    with open(BIEDRONKA, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter=";"):
            day = f"{r['data'][6:10]}-{r['data'][3:5]}-{r['data'][:2]}"
            if day < since:
                continue
            out.append({"data": dt.date.fromisoformat(day), "nazwa": r["nazwa"],
                        "ilość": num(r["procent/sztuk/kg"]), "cena": num(r["cena"]),
                        "za jedn.": num(r["za kg/l/sztukę"]), "sklep": r["sklep"],
                        "rabat": num(r["W tym rabat"]) if r["W tym rabat"] else None,
                        "kategoria": r["kategoria"], "jednostka": r["jednostka"],
                        "nazwa z kasy": r["nazwa z kasy"]})
    return out


def simple_rows(path: Path, since: str, shop: str | None = None) -> list[dict]:
    """Wiersze zakupy.csv (sklepy i zakupy ręczne) od `since`."""
    if not path.exists():
        return []
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r.get("data") or r["data"] < since or not r.get("cena"):
                continue
            name = shop or r.get("sklep", "")
            out.append({"data": dt.date.fromisoformat(r["data"][:10]), "nazwa": r["produkt"],
                        "ilość": num(r["liczba"] or 1), "cena": num(r["cena"]),
                        "za jedn.": num(r["cena jednostkowa"] or r["cena"]),
                        "sklep": common.SHOP_NAMES.get(name, name), "rabat": None,
                        "dostawa": num(r.get("dostawa") or 0) + num(r.get("cło") or 0)})
    return out


def fixed_costs(since: str, today: dt.date) -> list[dict]:
    """Wpis za każdy miesiąc opłaty stałej z oplaty_stale.csv (do dziś, od `since`)."""
    if not OPLATY_STALE.exists():
        return []
    out = []
    with open(OPLATY_STALE, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m = dt.date.fromisoformat(r["od"] + "-01")
            end = dt.date.fromisoformat(r["do"] + "-01") if r.get("do") else today
            while m <= end:
                day = m.replace(day=min(int(r.get("dzień") or 1), 28))
                if since <= day.isoformat() and day <= today:
                    out.append({"data": day, "nazwa": r["nazwa"], "ilość": 1.0,
                                "cena": num(r["kwota"]), "za jedn.": num(r["kwota"]),
                                "sklep": "opłaty stałe", "rabat": None, "dostawa": 0.0,
                                "stała": True})
                m = (m + dt.timedelta(days=32)).replace(day=1)
    return out


def other(since: str) -> tuple[list[dict], list[dict]]:
    """(inne, inne_zagranica)."""
    home, abroad = [], []
    for s in SHOPS:
        rows = simple_rows(HERE / f"{s}/dane/{s}_purchases/zakupy.csv", since, s)
        (abroad if s in ABROAD_SHOPS else home).extend(rows)
    home += simple_rows(RECZNE, since)
    home += fixed_costs(since, dt.date.today())
    abroad += simple_rows(RECZNE_ZAGRANICA, since)
    key = lambda r: (r["data"], r["sklep"], r["nazwa"])  # noqa: E731
    return sorted(home, key=key), sorted(abroad, key=key)


def swiss_food() -> tuple[list[dict], str]:
    """Pozycje zakładki „jedzenie” ze szwajcarskiego arkusza (LibreOffice -> xlsx)."""
    if not CH_ODS.exists():
        return [], f"brak arkusza {CH_ODS}"
    import openpyxl
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "ch.ods"
        shutil.copyfile(CH_ODS, src)
        libre(src, "xlsx", Path(tmp))
        wb = openpyxl.load_workbook(Path(tmp) / "ch.xlsx", data_only=True, read_only=True)
        out = []
        for r in wb["jedzenie"].iter_rows(min_row=4, values_only=True):
            if not isinstance(r[0], dt.datetime) or not isinstance(r[3], (int, float)):
                continue
            qty = r[2] if isinstance(r[2], (int, float)) else None
            unit = r[4] if isinstance(r[4], (int, float)) else (r[3] / qty if qty else None)
            if unit:
                out.append({"data": r[0].date(), "nazwa": str(r[1]).strip().lower(),
                            "za jedn.": float(unit), "sklep": str(r[5] or "").strip()})
        wb.close()
    return out, f"„jedzenie” z {CH_ODS.name}"


# --------------------------------------------------------------------------- #
# Zakładki
# --------------------------------------------------------------------------- #
def style_sheet(ws, header_row: int, widths: dict[str, int], money_cols: str = "",
                date_cols: str = "", filters: bool = True) -> None:
    from openpyxl.styles import Font
    for cell in ws[header_row]:
        cell.font = Font(bold=True)
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    for col in money_cols:
        for c in ws[col][header_row:]:
            c.number_format = MONEY
    for col in date_cols:
        for c in ws[col][header_row:]:
            c.number_format = "YYYY-MM-DD"
    ws.freeze_panes = ws.cell(row=header_row + 1, column=1)
    if filters and ws.max_row > header_row:
        ws.auto_filter.ref = f"A{header_row}:{ws.cell(row=ws.max_row, column=ws.max_column).coordinate}"


def summary(ws, title: str, rows: list[dict], since: dt.date, today: dt.date) -> None:
    """Dwa wiersze podsumowania nad tabelą, jak w arkuszu szwajcarskim."""
    from openpyxl.styles import Font
    total = sum(r["cena"] + r.get("dostawa", 0.0) for r in rows)
    days = (today - since).days + 1
    ws.append([title, None, "suma", total, "dziennie", total / days, "miesięcznie",
               total / days * 30.44])
    ws.append([f"od {since:%d.%m.%Y} do {today:%d.%m.%Y} ({days} dni)"])
    ws["A1"].font = Font(bold=True, size=12)
    for c in ("D1", "F1", "H1"):
        ws[c].number_format = MONEY


def item_sheet(wb, name: str, title: str, rows: list[dict], extra: list[str],
               since: dt.date, today: dt.date, note: str = "") -> None:
    ws = wb.create_sheet(name)
    summary(ws, title, rows, since, today)
    if note:
        ws["A2"] = f"{ws['A2'].value} · {note}"
    ws.append(COLUMNS + extra)
    for r in rows:
        ws.append([r["data"], r["nazwa"], r["ilość"], r["cena"], r["za jedn."], r["sklep"],
                   r["rabat"]] + [r.get(k) for k in extra])
    style_sheet(ws, 3, {"A": 12, "B": 48, "C": 10, "D": 12, "E": 14, "F": 16, "G": 11,
                        "H": 16, "I": 10, "J": 22},
                money_cols="DEG" + ("H" if extra and extra[0] == "dostawa" else ""),
                date_cols="A")


def group_products(wb, rows: list[dict], since: dt.date, today: dt.date) -> None:
    ws = wb.create_sheet("grupowanie po produkcie")
    weeks = max(((today - since).days + 1) / 7, 1)
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["nazwa"]].append(r)
    ws.append(["nazwa", "kategoria", "jednostka", "Średnia - za kg/l/sztukę", "Suma - cena",
               "Suma - procent/sztuk/kg", "ile razy kupione", "ile tygodniowo", None,
               "kategoria", "Suma - cena", "udział", "tygodniowo zł"])
    prods = sorted(by.items(), key=lambda kv: -sum(r["cena"] for r in kv[1]))
    cats: dict[str, float] = defaultdict(float)
    for r in rows:
        cats[r["kategoria"] or "(bez kategorii)"] += r["cena"]
    total = sum(cats.values()) or 1
    cat_rows = sorted(cats.items(), key=lambda kv: -kv[1])
    for i in range(max(len(prods), len(cat_rows))):
        left = [None] * 9
        if i < len(prods):
            n, rs = prods[i]
            qty = sum(r["ilość"] for r in rs)
            left = [n, rs[0]["kategoria"], rs[0]["jednostka"],
                    statistics.mean(r["za jedn."] for r in rs), sum(r["cena"] for r in rs),
                    qty, len(rs), qty / weeks, None]
        right = []
        if i < len(cat_rows):
            c, v = cat_rows[i]
            right = [c, v, v / total, v / weeks]
        ws.append(left + right)
    style_sheet(ws, 1, {"A": 40, "B": 18, "C": 10, "D": 14, "E": 12, "F": 12, "G": 10,
                        "H": 12, "I": 3, "J": 20, "K": 12, "L": 9, "M": 12},
                money_cols="DEKM", filters=False)
    for c in ws["L"][1:]:
        c.number_format = "0.0%"


def group_shops(wb, home: list[dict], abroad: list[dict], food_rows: list[dict]) -> None:
    ws = wb.create_sheet("grupowanie po sklepie")
    ws.append(["zakładka", "sklep", "Suma - cena", "w tym dostawa i cło", "liczba pozycji",
               "pierwszy zakup", "ostatni zakup"])
    for tab, rows in (("jedzenie", food_rows), ("inne", home), ("inne_zagranica", abroad)):
        by: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by[r["sklep"]].append(r)
        for shop, rs in sorted(by.items(), key=lambda kv: -sum(r["cena"] for r in kv[1])):
            ws.append([tab, shop, sum(r["cena"] + r.get("dostawa", 0.0) for r in rs),
                       sum(r.get("dostawa", 0.0) for r in rs), len(rs),
                       min(r["data"] for r in rs), max(r["data"] for r in rs)])
    style_sheet(ws, 1, {"A": 16, "B": 20, "C": 14, "D": 14, "E": 12, "F": 14, "G": 14},
                money_cols="CD", date_cols="FG")


def monthly(wb, food_rows, home, abroad, since: dt.date, today: dt.date) -> None:
    ws = wb.create_sheet("miesięcznie")
    ws.append(["miesiąc", "jedzenie", "inne", "inne_zagranica", "razem", "dni", "dziennie",
               "w tym opłaty stałe", "razem bez opłat stałych"])
    fixed: dict[tuple[int, int], float] = defaultdict(float)
    for r in home:
        if r.get("stała"):
            fixed[(r["data"].year, r["data"].month)] += r["cena"]
    sums: dict[tuple[int, int], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    for i, rows in enumerate((food_rows, home, abroad)):
        for r in rows:
            sums[(r["data"].year, r["data"].month)][i] += r["cena"] + r.get("dostawa", 0.0)
    m = dt.date(since.year, since.month, 1)
    data_rows = []
    while m <= today:
        start = max(m, since)
        nxt = (m + dt.timedelta(days=32)).replace(day=1)
        days = (min(nxt - dt.timedelta(days=1), today) - start).days + 1
        f, o, a = sums[(m.year, m.month)]
        st = fixed[(m.year, m.month)]
        row = [m, f, o, a, f + o + a, days, (f + o + a) / days, st, f + o + a - st]
        data_rows.append(row)
        ws.append(row)
        m = nxt
    ws.append([])
    for label, fn in (("średnia", statistics.mean), ("mediana", statistics.median),
                      ("suma", sum)):
        ws.append([label] + [fn([r[i] for r in data_rows]) if data_rows else 0
                             for i in (1, 2, 3, 4)] + [None, None]
                  + [fn([r[i] for r in data_rows]) if data_rows else 0 for i in (7, 8)])
    ws.append([f"bieżący miesiąc niepełny (do {today:%d.%m}); jedzenie = e-paragony Biedronki "
               f"(od {since:%d.%m.%Y}, jeśli są)"])
    style_sheet(ws, 1, {"A": 14, "B": 12, "C": 12, "D": 14, "E": 12, "F": 6, "G": 11,
                        "H": 16, "I": 20}, money_cols="BCDEGHI", filters=False)
    for c in ws["A"][1:len(data_rows) + 1]:
        c.number_format = "MM.YYYY"


def comparison(wb, food_rows: list[dict], since: dt.date) -> None:
    ws = wb.create_sheet("porównanie")
    ch, source = swiss_food()
    rate = common.pln_rate("CHF", dt.datetime.now(common.PL_TZ), {}) or 0.0
    # tylko zakupy sprzed przeprowadzki (w arkuszu bywają literówki w roku, np. 2028)
    future = [r for r in ch if r["data"] >= since]
    if future:
        print(f"  uwaga: w szwajcarskim arkuszu {len(future)} pozycji z datą od "
              f"{since:%d.%m.%Y} (literówka w roku?), pomijam: "
              + "; ".join(f"{r['data']:%d.%m.%Y} {r['nazwa']}" for r in future[:6]))
    ch = [r for r in ch if r["data"] < since]
    ch_end = max((r["data"] for r in ch), default=since)
    ch_start = ch_end - dt.timedelta(days=365)
    ch = [r for r in ch if r["data"] >= ch_start]
    ws.append(["Ceny za jednostkę: Biedronka (od września 2026) i Szwajcaria "
               f"(ostatnie 12 miesięcy zakupów: {ch_start:%d.%m.%Y}–{ch_end:%d.%m.%Y})"])
    ws.append([f"mediana cen za kg/l/szt · kurs CHF (NBP) {rate:.4f} zł · źródło CH: {source}"
               " · pary produktów: porownanie_produkty.csv"])
    ws.append(["produkt", "jednostka", "Biedronka zł", "zakupów PL", "Szwajcaria CHF",
               "Szwajcaria w zł", "zakupów CH", "sklepy CH", "CH / PL",
               "nazwy PL", "nazwy CH"])
    with open(PAIRS, newline="", encoding="utf-8") as f:
        pairs = list(csv.reader(f, delimiter=";"))[1:]
    for prod, pl_re, ch_re, unit in pairs:
        pl = [r for r in food_rows if re.search(pl_re, r["nazwa"], re.I)
              and r["jednostka"] == unit]
        sw = [r for r in ch if re.search(ch_re, r["nazwa"], re.I)]
        pl_med = statistics.median(r["za jedn."] for r in pl) if pl else None
        ch_med = statistics.median(r["za jedn."] for r in sw) if sw else None
        ch_pln = ch_med * rate if ch_med is not None and rate else None
        ratio = ch_pln / pl_med if ch_pln and pl_med else None
        shops = ", ".join(sorted({r["sklep"] for r in sw if r["sklep"]}))
        ws.append([prod, unit, pl_med, len(pl), ch_med, ch_pln, len(sw), shops, ratio,
                   ", ".join(sorted({r["nazwa"] for r in pl}))[:120],
                   ", ".join(sorted({r["nazwa"] for r in sw}))[:120]])
    style_sheet(ws, 3, {"A": 22, "B": 9, "C": 12, "D": 10, "E": 13, "F": 14, "G": 10,
                        "H": 26, "I": 9, "J": 40, "K": 40}, money_cols="CF")
    for c in ws["E"][3:]:
        c.number_format = '#,##0.00 "CHF"'
    for c in ws["I"][3:]:
        c.number_format = '0.00"×"'


# --------------------------------------------------------------------------- #
def libre(src: Path, fmt: str, outdir: Path) -> None:
    """Konwersja LibreOffice z osobnym profilem (działa także przy otwartym LibreOffice)."""
    with tempfile.TemporaryDirectory() as prof:
        subprocess.run(["soffice", f"-env:UserInstallation=file://{prof}", "--headless",
                        "--convert-to", fmt, "--outdir", str(outdir), str(src)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=180)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--od", default=OD, help=f"od kiedy (RRRR-MM-DD, domyślnie {OD})")
    args = parser.parse_args()
    if not shutil.which("soffice"):
        sys.exit("Brak LibreOffice (soffice) - potrzebny do zapisu .ods.")
    import openpyxl

    since, today = dt.date.fromisoformat(args.od), dt.date.today()
    food_rows = food(args.od)
    home, abroad = other(args.od)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    item_sheet(wb, "jedzenie", "jedzenie w Polsce", food_rows,
               ["kategoria", "jednostka", "nazwa z kasy"], since, today,
               "e-paragony Biedronki")
    item_sheet(wb, "inne", "dodatkowe wydatki", home, ["dostawa"], since, today,
               "sklepy internetowe, reczne/dane/zakupy.csv i oplaty_stale.csv; cena bez dostawy i cła, "
               "suma z nimi")
    item_sheet(wb, "inne_zagranica", "wydatki za granicą", abroad, ["dostawa"], since, today,
               "reczne/dane/zakupy_zagranica.csv, ricardo.ch i Galaxus (CHF przeliczone na zł)")
    group_products(wb, food_rows, since, today)
    group_shops(wb, home, abroad, food_rows)
    monthly(wb, food_rows, home, abroad, since, today)
    comparison(wb, food_rows, since)
    with tempfile.TemporaryDirectory() as tmp:
        xlsx = Path(tmp) / f"{OUT.stem}.xlsx"
        wb.save(xlsx)
        libre(xlsx, "ods", Path(tmp))
        shutil.move(Path(tmp) / OUT.name, OUT)
    print(f"Zapisano {OUT}: jedzenie {len(food_rows)}, inne {len(home)}, "
          f"inne_zagranica {len(abroad)} pozycji od {since:%d.%m.%Y}")


if __name__ == "__main__":
    main()

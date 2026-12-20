"""
Lista zakupów z zalando.pl z tekstu stron zamówień skopiowanego z przeglądarki.

Zalando (Akamai) odrzuca logowanie w przeglądarkach uruchamianych przez skrypt, także
w zwykłym Thorium i Brave z nowym profilem (grudzień 2026: „Przepraszamy, coś poszło
nie tak. 18.xxxx”), a w Firefoksie z historią działa. Dlatego, tak jak przy ricardo,
tekst kopiujesz sam:

  1. w Firefoksie: Twoje konto → Zamówienia → otwórz zamówienie,
  2. Ctrl+A, Ctrl+C i wklej do pliku tekstowego (kolejne zamówienia możesz wklejać
     do tego samego pliku, jedno pod drugim),
  3. uv run download_purchases.py --import plik.txt

Każde zamówienie trafia do dane/zalando_raw/<nr zamówienia>.txt (nowszy import
zastępuje starszy, więc zwrot wklejony później nadpisze stan zamówienia).

Użycie:
    uv run download_purchases.py --import plik.txt [plik2.txt ...]
    uv run download_purchases.py --rebuild    # tylko przebuduj wyniki z dane/zalando_raw
    uv run download_purchases.py --discover   # próba rozpoznania w przeglądarce (blokowana)
    uv run download_purchases.py --login      # zwykła przeglądarka do logowania (blokowana)
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parent))
import common  # noqa: E402

DATA_DIR = BASE_DIR / "dane"                  # dane osobowe (patrz README)
RAW_DIR = DATA_DIR / "zalando_raw"            # <nr zamówienia>.txt
OUTPUT_DIR = DATA_DIR / "zalando_purchases"   # items.csv, zakupy.csv, wykresy
NBP_CACHE = RAW_DIR / "nbp_rates.json"        # nieużywany (wszystko w PLN), wymagany przez common
PROFILE_DIR = BASE_DIR / ".browser_profile"
DISCOVERY_DIR = BASE_DIR / "discovery"
SHOP_URL = "https://www.zalando.pl"
CDP_PORT = 9236  # Leroy Merlin 9235, Galaxus 9234, ricardo 9233, AliExpress 9232, Amazon 9231
DISCOVER_HELP = """W oknie przeglądarki:
  1. zaloguj się na zalando.pl,
  2. otwórz Moje konto → Zamówienia, przewiń całą listę (także „Pokaż więcej”),
  3. otwórz szczegóły kilku zamówień, najlepiej też zwróconego albo anulowanego."""

ITEM_FIELDS = ["order_id", "date", "brand", "title", "color", "size", "article", "quantity",
               "unit_price", "total", "status", "delivery", "products_value", "order_total",
               "payment"]
# słowa oznaczające, że pozycji nie zatrzymano (zakładamy, bo takiego zamówienia
# jeszcze nie było: sprawdź przy pierwszym zwrocie)
NOT_KEPT_RE = re.compile(r"zwrócon|zwrot przyjęty|zwrot zakończony|anulowan|stornowan", re.I)
MONEY_RE = re.compile(r"^(-?[\d\s]+,\d{2})\s*zł$")


def money(text: str) -> float:
    return float(text.replace("\xa0", "").replace(" ", "").replace("zł", "").replace(",", "."))


# --------------------------------------------------------------------------- #
# Parsowanie tekstu
# --------------------------------------------------------------------------- #
def split_orders(text: str) -> dict[str, str]:
    """Dzieli wklejony tekst na zamówienia (od „Numer zamówienia” do „Koszt całkowity: …”)."""
    lines = [ln.strip() for ln in text.replace("\xa0", " ").splitlines()]
    out: dict[str, str] = {}
    starts = [i for i, ln in enumerate(lines) if ln == "Numer zamówienia"]
    for n, i in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(lines)
        chunk = lines[i:end]
        # koniec zamówienia: linia z kwotą po „Koszt całkowity:”
        for j, ln in enumerate(chunk):
            if ln == "Koszt całkowity:":
                k = next((k for k in range(j + 1, len(chunk)) if chunk[k]), None)
                if k is not None:
                    chunk = chunk[:k + 1]
                break
        nr = next((ln for ln in chunk[1:] if ln), "")
        if re.fullmatch(r"\d{6,}", nr):
            out[nr] = "\n".join(ln for ln in chunk if ln) + "\n"
    return out


def after(lines: list[str], label: str, start: int = 0) -> str:
    """Pierwsza niepusta linia po linii `label` (np. „Kolor:”)."""
    for i in range(start, len(lines) - 1):
        if lines[i].rstrip(":").strip() == label.rstrip(":"):
            return lines[i + 1]
    return ""


def parse_order(text: str) -> dict:
    """Zamówienie z tekstu jednego zamówienia (split_orders). ValueError przy
    nieznanym układzie albo niezgodnych sumach."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    nr = after(lines, "Numer zamówienia")
    dm = re.search(r"(\d{2})\.(\d{2})\.(\d{4})", after(lines, "Data zamówienia"))
    if not nr or not dm:
        raise ValueError("brak numeru albo daty zamówienia")
    day = date(int(dm.group(3)), int(dm.group(2)), int(dm.group(1)))
    items = []
    prev_end = 0
    for i, ln in enumerate(lines):
        if ln.rstrip(":").strip() != "Nr art.":
            continue
        article = lines[i + 1]
        p = next((k for k in range(i + 2, len(lines)) if MONEY_RE.match(lines[k])), None)
        if p is None:
            raise ValueError(f"brak ceny pozycji {article}")
        # nazwa: dwie linie przed pierwszym atrybutem (Kolor/Rozmiar/Ilość) pozycji
        # przed „Nr art.” są pary „atrybut:” / wartość; nad nimi marka i nazwa
        first_attr = i
        while first_attr - 2 >= prev_end and \
                lines[first_attr - 2].rstrip(":").strip() in ("Kolor", "Rozmiar", "Ilość"):
            first_attr -= 2
        if first_attr - 2 < prev_end:
            raise ValueError(f"brak nazwy pozycji {article}")
        brand, title = lines[first_attr - 2], lines[first_attr - 1]
        block = lines[prev_end:p + 1]
        qty_text = after(lines[first_attr:p], "Ilość")
        qty = int(qty_text) if qty_text.isdigit() else 1
        total = money(MONEY_RE.match(lines[p]).group(1))
        status = "zwrot/anulowanie" if any(NOT_KEPT_RE.search(b) for b in block) else ""
        items.append({"brand": brand, "title": title,
                      "color": after(lines[first_attr:i], "Kolor"),
                      "size": after(lines[first_attr:i], "Rozmiar"),
                      "article": article, "quantity": qty, "total": total, "status": status})
        prev_end = p + 1
    if not items:
        raise ValueError("brak pozycji („Nr art.:”)")

    def amount(label: str) -> float | None:
        v = after(lines, label)
        m = MONEY_RE.match(v)
        return money(m.group(1)) if m else None
    value = amount("Wartość produktów:")
    delivery = amount("Dostawa:") or 0.0
    total = amount("Koszt całkowity:")
    items_sum = round(sum(i["total"] for i in items), 2)
    if value is not None and abs(items_sum - value) > 0.011:
        raise ValueError(f"suma pozycji {items_sum:.2f} ≠ wartość produktów {value:.2f}")
    if total is not None and value is not None and abs(value + delivery - total) > 0.011:
        print(f"  uwaga, zamówienie {nr}: produkty {value:.2f} + dostawa {delivery:.2f} "
              f"≠ koszt całkowity {total:.2f} (rabat?)")
    return {"order_id": nr, "date": day.isoformat(), "payment": after(lines, "Metoda płatności"),
            "items": items, "products_value": value if value is not None else items_sum,
            "delivery": delivery, "order_total": total if total is not None else items_sum + delivery}


# --------------------------------------------------------------------------- #
# Import i wyniki
# --------------------------------------------------------------------------- #
def import_text(paths: list[Path]) -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    n = 0
    for path in paths:
        orders = split_orders(path.read_text(encoding="utf-8"))
        if not orders:
            sys.exit(f"W {path} nie ma zamówienia (szukam linii „Numer zamówienia”).")
        for nr, text in orders.items():
            parse_order(text)  # nie zapisujemy tekstu, którego nie umiemy przeczytać
            (RAW_DIR / f"{nr}.txt").write_text(text, encoding="utf-8")
            print(f"  zapisano zamówienie {nr}")
            n += 1
    return n


def write_csv(rows: list[dict], path: Path, fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def rebuild_outputs() -> list[dict]:
    orders = []
    for p in sorted(RAW_DIR.glob("*.txt")):
        try:
            orders.append(parse_order(p.read_text(encoding="utf-8")))
        except ValueError as e:
            print(f"  uwaga, {p.name} pominięty: {e}")
    if not orders:
        sys.exit(f"Brak zamówień w {RAW_DIR}/ - najpierw --import.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, kept = [], []
    for o in orders:
        for i in o["items"]:
            row = {**o, **i, "unit_price": i["total"] / i["quantity"], "currency": "PLN",
                   "title": f"{i['brand']} {i['title']}"}
            rows.append(row)
            if not i["status"]:
                kept.append(row)
    write_csv([r | {"unit_price": f"{r['unit_price']:.2f}", "total": f"{r['total']:.2f}"}
               for r in rows], OUTPUT_DIR / "items.csv", ITEM_FIELDS)
    simple = common.write_simple_csv(
        common.add_delivery(kept, {o["order_id"]: o["delivery"] for o in orders}),
        OUTPUT_DIR / "zakupy.csv", NBP_CACHE, "zalando")
    common.write_monthly_chart(simple, OUTPUT_DIR / "wydatki_miesiecznie.png", "Zalando")
    common.write_yearly_chart(simple, OUTPUT_DIR / "wydatki_roczne.png", "Zalando")
    print(f"Zamówień: {len(orders)}, pozycji: {len(rows)} (zwróconych/anulowanych: "
          f"{len(rows) - len(kept)}), zatrzymane {sum(r['total'] for r in kept):.2f} zł "
          f"+ dostawa {sum(o['delivery'] for o in orders):.2f} zł -> {OUTPUT_DIR}/")
    return orders


# --------------------------------------------------------------------------- #
# Przeglądarka (Zalando ją blokuje, zostawione na przyszłość)
# --------------------------------------------------------------------------- #
def default_browser() -> str:
    """Thorium, jeśli jest zainstalowany, potem Brave, na końcu Chromium z Playwright."""
    for name, exe in (("thorium", "thorium-browser"), ("brave", "brave-browser")):
        if shutil.which(exe):
            return name
    return "chromium"


def plain_login(browser: str) -> None:
    """Zwykła przeglądarka z profilem skryptu, bez portu debugowania i bez Playwrighta."""
    import rozpoznanie_stron
    exe = rozpoznanie_stron.browser_executable(browser)
    if exe is None:
        sys.exit("--login wymaga zainstalowanej przeglądarki (thorium, brave, chrome).")
    profile = PROFILE_DIR.with_name(f"{PROFILE_DIR.name}_{browser}")
    profile.mkdir(exist_ok=True)
    profile.chmod(0o700)
    print("Zaloguj się na zalando.pl w oknie przeglądarki i zamknij okno.")
    subprocess.run([exe, f"--user-data-dir={profile}", "--no-first-run",
                    "--no-default-browser-check", f"{SHOP_URL}/myaccount/orders/"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--import", dest="files", type=Path, nargs="+", metavar="PLIK",
                   help="dodaj tekst stron zamówień skopiowany z przeglądarki i przebuduj wyniki")
    g.add_argument("--rebuild", action="store_true",
                   help="tylko odtwórz pliki wynikowe z ./dane/zalando_raw")
    g.add_argument("--discover", action="store_true",
                   help="zapisz strony i odpowiedzi JSON do ./discovery (Zalando blokuje)")
    g.add_argument("--login", action="store_true",
                   help="zaloguj się w zwykłej przeglądarce (Zalando blokuje)")
    parser.add_argument("--browser", default=default_browser(),
                        choices=["thorium", "brave", "chrome", "chromium"])
    args = parser.parse_args()
    if args.login:
        return plain_login(args.browser)
    if args.discover:
        import rozpoznanie_stron
        return rozpoznanie_stron.run(PROFILE_DIR, CDP_PORT, f"{SHOP_URL}/", "zalando.pl",
                                     DISCOVERY_DIR, DISCOVER_HELP, None, args.browser,
                                     attach_on_url="/myaccount/orders")
    if not (args.files or args.rebuild):
        parser.print_help()
        return
    n = import_text(args.files) if args.files else 0
    orders = rebuild_outputs()
    what = f"import {n} zamówień" if args.files else "przebudowa plików wynikowych"
    common.commit_data(DATA_DIR, "zalando",
                       f"{what} {time.strftime('%Y-%m-%d %H:%M')}: zamówień {len(orders)}")


if __name__ == "__main__":
    main()

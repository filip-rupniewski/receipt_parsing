"""
Pobiera listę zakupów z ricardo.ch (Mein Ricardo → Gekauft / Purchased).

Playwright nie zawsze może się zalogować do ricardo.ch, dlatego podstawowa droga
to tekst strony skopiowany ze zwykłej przeglądarki:
  1. w Firefoksie otwórz Mein Ricardo → Purchased (Gekauft), przewiń całą listę,
  2. zaznacz listę (albo całą stronę, Ctrl+A), skopiuj i wklej do pliku tekstowego,
  3. uv run download_purchases.py --import <plik>
Plik trafia do dane/ricardo_raw/ (kolejne importy się łączą, ten sam zakup liczy
się raz), a z niego powstają pliki wynikowe w dane/ricardo_purchases/:
items.csv, items_kept.csv, zakupy.csv (kwoty w zł po kursie NBP), wykresy.

Tryb --discover otwiera Chromium i zapisuje strony oraz odpowiedzi JSON do
./discovery - przyda się, gdy logowanie w Playwright zacznie działać.

Dane logowania (tylko dla --discover) NIE są trzymane w plikach projektu:
pęk kluczy (`--save-credentials`, potem `--keyring`), terminal (`--ask`) albo
domyślnie logujesz się sam w oknie przeglądarki.

Użycie:
    uv run download_purchases.py --import plik.txt  # dodaj skopiowaną listę zakupów
    uv run download_purchases.py --rebuild          # odtwórz pliki wynikowe z dane/ricardo_raw
    uv run download_purchases.py --discover         # zrzut stron i JSON do ./discovery
    uv run download_purchases.py --save-credentials # zapisz login i hasło w pęku kluczy
    uv run download_purchases.py --forget-credentials
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
import time
from datetime import date
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parent))
import common  # noqa: E402  (../common.py: logowanie, przeglądarka, zakupy.csv, wykres, NBP)
import rozpoznanie_stron  # noqa: E402  (../rozpoznanie_stron.py: tryb --discover)

PROFILE_DIR = BASE_DIR / ".browser_profile"
DATA_DIR = BASE_DIR / "dane"                 # dane osobowe (patrz README)
RAW_DIR = DATA_DIR / "ricardo_raw"           # skopiowany tekst listy zakupów (*.txt)
OUTPUT_DIR = DATA_DIR / "ricardo_purchases"  # wynik: pozycje, zakupy.csv, wykresy
NBP_CACHE = RAW_DIR / "nbp_rates.json"
DISCOVERY_DIR = BASE_DIR / "discovery"
START_URL = "https://www.ricardo.ch/de/"
KEYRING_SERVICE = "receipt_parsing-ricardo"  # login i hasło: common.LazyCredentials

CDP_PORT = 9233  # inny niż AliExpress (9232), Amazon (9231), Allegro (9230), Biedronka (9229)
DISCOVER_HELP = """W oknie przeglądarki:
  1. zaloguj się (jeśli trzeba),
  2. otwórz Mein Ricardo → Gekauft (kupione) i przewiń całą listę,
     przejdź na kolejne strony listy, jeśli są,
  3. otwórz szczegóły 2–3 zakupów (najlepiej jednego z kilkoma sztukami
     i jednego anulowanego lub zwróconego, jeśli taki jest)."""

# --------------------------------------------------------------------------- #
# Lista zakupów z tekstu strony
# --------------------------------------------------------------------------- #
# Każdy zakup na liście „Purchased” po skopiowaniu wygląda tak (wersja angielska):
#   <tytuł>
#   <tytuł>
#   Item: 1234567890
#   Purchase: 12345678
#   [Protection+]          (opcjonalnie: ochrona kupującego)
#   <sprzedawca>
#   9 Aug. 2025
#   Post, Letter B         (sposób dostawy; „Pickup” = odbiór osobisty)
#   CHF 8.50               (koszt dostawy)
#   28.50                  (kwota razem, z dostawą)
#   Completed              (status albo przycisk: Rate seller, Pick up item…)
#   View more
# Kwota „razem” zawiera dostawę: różnica daje okrągłe ceny przedmiotów
# (np. 28.50 - 8.50 = 20), a przy odbiorze osobistym dostawa to 0.
ITEM_RE = re.compile(r"^(?:Item|Artikel|Article|Articolo)\s*:\s*(\d+)$", re.I)
PURCHASE_RE = re.compile(r"^(?:Purchase|Kauf|Achat|Acquisto)\s*:\s*(\d+)$", re.I)
MONTHS = {"jan": 1, "feb": 2, "fév": 2, "fev": 2, "mar": 3, "mär": 3, "mrz": 3,
          "apr": 4, "avr": 4, "may": 5, "mai": 5, "mag": 5, "jun": 6, "juin": 6, "giu": 6,
          "jul": 7, "juil": 7, "lug": 7, "aug": 8, "aoû": 8, "aou": 8, "ago": 8,
          "sep": 9, "set": 9, "oct": 10, "okt": 10, "ott": 10, "nov": 11,
          "dec": 12, "dez": 12, "déc": 12, "dic": 12}
DATE_RE = re.compile(r"^(\d{1,2})\.?\s+([^\W\d_]+)\.?\s+(\d{4})(?:,?\s+(\d{1,2}):(\d{2}))?$")
AMOUNT_RE = re.compile(r"^(?:CHF\s*)?(\d+(?:['’]\d{3})*(?:[.,]\d{1,2})?)$")
END_LINES = {"view more", "mehr anzeigen", "afficher plus", "mostra di più", "details"}
CANCELLED_RE = re.compile(r"cancel|storn|annul|abgebrochen|refund|rückerstatt|rembours", re.I)
PROTECTION_RE = re.compile(r"^protection\+?$", re.I)


def parse_day(text: str) -> str | None:
    m = DATE_RE.match(text.strip())
    if not m:
        return None
    month = MONTHS.get(m.group(2).lower()[:4]) or MONTHS.get(m.group(2).lower()[:3])
    if month is None:
        return None
    day = date(int(m.group(3)), month, int(m.group(1))).isoformat()
    # starsze zakupy mają też godzinę (czas szwajcarski = polski, bez strefy)
    return f"{day}T{int(m.group(4)):02d}:{m.group(5)}" if m.group(4) else day


def amount(text: str) -> float | None:
    m = AMOUNT_RE.match(text.strip())
    return float(re.sub(r"['’]", "", m.group(1)).replace(",", ".")) if m else None


def parse_text(text: str, source: str) -> list[dict]:
    """Zakupy z tekstu listy „Purchased”. Blok zaczyna się od linii „Item: …”."""
    lines = [ln.strip() for ln in text.splitlines()]
    out = []
    for i, line in enumerate(lines):
        m = ITEM_RE.match(line)
        if not m:
            continue
        title = next((t for t in reversed(lines[max(0, i - 3):i]) if t), "")
        p = PURCHASE_RE.match(lines[i + 1]) if i + 1 < len(lines) else None
        rest = []
        for t in lines[i + 2:]:
            if ITEM_RE.match(t) or t.lower() in END_LINES:
                break
            if t:
                rest.append(t)
        day_at = next((k for k, t in enumerate(rest) if parse_day(t)), None)
        if p is None or day_at is None:
            print(f"  ({source}: nie rozpoznano zakupu przy „{line}” - pomijam)")
            continue
        before = [t for t in rest[:day_at] if not PROTECTION_RE.match(t)]
        after = rest[day_at + 1:]
        amounts = [(k, amount(t)) for k, t in enumerate(after) if amount(t) is not None]
        if len(amounts) < 2:
            print(f"  ({source}: brak kwot przy „{line}” - pomijam)")
            continue
        (k_del, delivery), (k_tot, total) = amounts[0], amounts[1]
        status = " / ".join(after[k_tot + 1:])
        out.append({
            "order_id": p.group(1),
            "offer_id": m.group(1),
            "date": parse_day(rest[day_at]),
            "seller": before[-1] if before else "",
            "title": title,
            "quantity": 1,
            "unit_price": f"{total - delivery:.2f}",
            "total": f"{total - delivery:.2f}",
            "order_total": f"{total:.2f}",
            "delivery_name": " ".join(after[:k_del]),
            "delivery_cost": f"{delivery:.2f}",
            "protection": "tak" if any(PROTECTION_RE.match(t) for t in rest[:day_at]) else "",
            "currency": "CHF",
            "status": status,
            "url": f"https://www.ricardo.ch/de/a/{m.group(1)}/",
            "source": source,
        })
    return out


def raw_files() -> list[Path]:
    """Pliki z tekstem listy w dane/ricardo_raw/ (z rozszerzeniem .txt albo bez)."""
    return sorted(p for p in RAW_DIR.iterdir()
                  if p.is_file() and p.suffix in ("", ".txt") and not p.name.startswith("."))


def load_purchases() -> list[dict]:
    """Zakupy ze wszystkich plików w dane/ricardo_raw/. Ten sam zakup (nr zakupu
    i przedmiotu) z kilku plików liczy się raz - wygrywa nowszy plik (status)."""
    found: dict[tuple[str, str], dict] = {}
    for path in raw_files():
        for r in parse_text(path.read_text(encoding="utf-8"), path.name):
            found[(r["order_id"], r["offer_id"])] = r
    return sorted(found.values(), key=lambda r: (r["date"], r["order_id"]), reverse=True)


ITEM_FIELDS = ["order_id", "date", "seller", "offer_id", "title", "quantity", "unit_price",
               "total", "order_total", "currency", "delivery_name", "delivery_cost",
               "protection", "status", "url", "source"]
KEPT_FIELDS = ["order_id", "date", "seller", "offer_id", "title", "quantity", "unit_price",
               "total", "currency", "url"]


def write_csv(rows: list[dict], path: Path, fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def rebuild_outputs() -> list[dict]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_purchases()
    write_csv(rows, OUTPUT_DIR / "items.csv", ITEM_FIELDS)
    kept = [r for r in rows if not CANCELLED_RE.search(r["status"])]
    write_csv(kept, OUTPUT_DIR / "items_kept.csv", KEPT_FIELDS)
    simple = common.write_simple_csv(
        common.add_delivery(kept, {r["order_id"]: float(r["delivery_cost"]) for r in kept}),
        OUTPUT_DIR / "zakupy.csv", NBP_CACHE, "ricardo")
    common.write_monthly_chart(simple, OUTPUT_DIR / "wydatki_miesiecznie.png", "ricardo.ch")
    common.write_yearly_chart(simple, OUTPUT_DIR / "wydatki_roczne.png", "ricardo.ch")
    chf = sum(float(r["total"]) for r in kept)
    deliv = sum(float(r["delivery_cost"]) for r in kept)
    print(f"Zakupów: {len(rows)}, zatrzymanych: {len(kept)}, przedmioty {chf:.2f} CHF "
          f"+ dostawa {deliv:.2f} CHF -> {OUTPUT_DIR}/")
    if not rows:
        print(f"Nie rozpoznano żadnych zakupów w plikach {RAW_DIR}/.")
    return rows


def import_text(path: Path) -> None:
    """Kopiuje skopiowany tekst strony do dane/ricardo_raw/kupione_<data>.txt."""
    if not parse_text(path.read_text(encoding="utf-8"), path.name):
        sys.exit(f"W {path} nie ma rozpoznanych zakupów (szukam linii „Item: …” "
                 "i „Purchase: …”).")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    target = RAW_DIR / f"kupione_{date.today().isoformat()}.txt"
    n = 2
    while target.exists():
        target = RAW_DIR / f"kupione_{date.today().isoformat()}_{n}.txt"
        n += 1
    shutil.copyfile(path, target)
    print(f"Zapisano {target}")


def commit_data(message: str) -> None:
    common.commit_data(DATA_DIR, "ricardo", message)


# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--save-credentials", action="store_true",
                   help="zapisz login i hasło w systemowym pęku kluczy i zakończ")
    g.add_argument("--forget-credentials", action="store_true",
                   help="usuń login i hasło z pęku kluczy i zakończ")
    g.add_argument("--ask", action="store_true",
                   help="zapytaj o login i hasło w terminalu i wpisz je w przeglądarce")
    g.add_argument("--keyring", action="store_true",
                   help="wpisz login i hasło z pęku kluczy (zapisane przez --save-credentials)")
    parser.add_argument("--discover", action="store_true",
                        help="zapisz strony i odpowiedzi JSON do ./discovery")
    parser.add_argument("--browser", choices=sorted(rozpoznanie_stron.BROWSERS),
                        default="chromium",
                        help="przeglądarka dla --discover (domyślnie Chromium z Playwright; "
                             "brave, gdy strona logowania blokuje Playwright)")
    g.add_argument("--import", dest="import_file", type=Path, metavar="PLIK",
                   help="dodaj tekst listy zakupów skopiowany ze strony i przebuduj wyniki")
    g.add_argument("--rebuild", action="store_true",
                   help="odtwórz pliki wynikowe z ./dane/ricardo_raw")
    args = parser.parse_args()

    if args.save_credentials:
        return common.save_credentials(KEYRING_SERVICE, "ricardo.ch", "e-mail")
    if args.forget_credentials:
        return common.forget_credentials(KEYRING_SERVICE)
    if args.import_file or args.rebuild:
        if args.import_file:
            import_text(args.import_file)
        rows = rebuild_outputs()
        what = "import listy zakupów" if args.import_file else "przebudowa plików wynikowych"
        return commit_data(f"{what} {time.strftime('%Y-%m-%d %H:%M')}: zakupów {len(rows)}")
    if not args.discover:
        parser.print_help()
        return

    creds = common.LazyCredentials(KEYRING_SERVICE, "ricardo.ch", ask=args.ask) \
        if (args.ask or args.keyring) else None
    rozpoznanie_stron.run(PROFILE_DIR, CDP_PORT, START_URL, "ricardo.ch", DISCOVERY_DIR,
                          DISCOVER_HELP, creds, args.browser)


if __name__ == "__main__":
    main()

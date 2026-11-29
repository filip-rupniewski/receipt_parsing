"""
Lista zakupów z InPost Buy („Von Halsky” w aplikacji InPost Mobile) z maili.

InPost nie ma strony z listą zakupów, dlatego źródłem są maile „Von Halsky -
Potwierdzenie zamówienia” zapisane jako pliki .eml (np. w Thunderbirdzie):
  1. zapisz maile w tym katalogu (pliki *.eml są w .gitignore),
  2. uv run download_purchases.py --import *.eml

Z maili zapisywane są tylko pola zakupu (dane/inpost_raw/<nr zamówienia>.json):
nr zamówienia, data, sklep, produkty, kwoty i status. Nagłówki z adresem email,
numer paczki i reszta treści nie są nigdzie kopiowane. Kilka maili o tym samym
zamówieniu (potwierdzenie, wysyłka) daje jedno zamówienie, a kolejne importy się
łączą. Wyniki w dane/inpost_purchases/: items.csv, items_kept.csv, zakupy.csv, wykresy.

Użycie:
    uv run download_purchases.py --import *.eml  # dodaj maile i przebuduj wyniki
    uv run download_purchases.py --rebuild       # odtwórz wyniki z dane/inpost_raw
    ... --no-commit                              # bez zapisu w .git-private
"""

from __future__ import annotations

import argparse
import csv
import email
import json
import re
import sys
import time
from email import policy
from html.parser import HTMLParser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parent))
import common  # noqa: E402  (../common.py: zakupy.csv, wykresy, historia danych)

DATA_DIR = BASE_DIR / "dane"                # dane osobowe (patrz README)
RAW_DIR = DATA_DIR / "inpost_raw"           # pola zakupu z maili, plik na zamówienie
OUTPUT_DIR = DATA_DIR / "inpost_purchases"  # wynik: pozycje, zakupy.csv, wykresy
NBP_CACHE = RAW_DIR / "nbp_rates.json"      # nieużywany: ceny są w złotych

SENDER_DOMAIN = "market.inpostpay.pl"
ORDER_RE = re.compile(r"^Numer zamówienia:\s*([A-Z0-9-]+)$")
PRICE_RE = re.compile(r"^(\d[\d\s]*,\d{2})\s*zł$")
SELLER_AFTER_RE = re.compile(r"(złożone w sklepie|wysłane przez)$")
# Status wynika ze zdania na początku maila (przed tabelą produktów).
STATUSES = [  # (wzorzec, status, kolejność: późniejszy etap wygrywa)
    (re.compile(r"anulow|odwołan", re.I), "anulowane", 3),
    (re.compile(r"zwrot|zwróc", re.I), "zwrot", 3),
    (re.compile(r"skompletowane i wysłane", re.I), "wysłane", 2),
    (re.compile(r"zamówienie zostało potwierdzone", re.I), "potwierdzone", 1),
]
STAGE = {status: stage for _, status, stage in STATUSES}
NOT_KEPT = {"anulowane", "zwrot"}


class MailError(ValueError):
    """Mail, którego nie da się odczytać jako potwierdzenia zamówienia."""


class Text(HTMLParser):
    """Niepuste fragmenty tekstu z HTML, w kolejności."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        self.skip += tag in ("style", "script")

    def handle_endtag(self, tag):
        self.skip -= tag in ("style", "script")

    def handle_data(self, data):
        data = " ".join(data.split())
        if data and not self.skip:
            self.parts.append(data)


def price(text: str) -> float | None:
    m = PRICE_RE.match(text)
    return float(re.sub(r"\s", "", m.group(1)).replace(",", ".")) if m else None


def parse_items(lines: list[str]) -> list[dict]:
    """Pozycje z tabeli: <nazwa> [<wariant>…] / Liczba sztuk: / n / Cena za sztukę: /
    cena / wartość."""
    items, start = [], 0
    while "Liczba sztuk:" in lines[start:]:
        i = lines.index("Liczba sztuk:", start)
        name, row = lines[start:i], lines[i:i + 5]
        if (not name or len(row) < 5 or not row[1].isdigit() or row[2] != "Cena za sztukę:"
                or price(row[3]) is None or price(row[4]) is None):
            raise MailError("nieznany układ tabeli produktów")
        items.append({"title": name[0], "variant": " / ".join(name[1:]),
                      "quantity": int(row[1]), "unit_price": price(row[3]),
                      "total": price(row[4])})
        start = i + 5
    if not items or lines[start:]:
        raise MailError("nieznany układ tabeli produktów")
    return items


def parse_mail(raw: bytes) -> dict:
    msg = email.message_from_bytes(raw, policy=policy.default)
    sender = msg["From"].addresses if msg["From"] else ()
    if not sender or sender[0].domain.lower() != SENDER_DOMAIN:
        raise MailError(f"nadawca nie jest z {SENDER_DOMAIN}")
    body = msg.get_body(("html",))
    if body is None or msg["Date"] is None:
        raise MailError("brak treści HTML albo daty")
    p = Text()
    p.feed(body.get_content())
    t = p.parts
    order = next((m.group(1) for m in map(ORDER_RE.match, t) if m), None)
    if order is None or "Produkt" not in t or "Podsumowanie" not in t:
        raise MailError("to nie jest potwierdzenie zamówienia")
    head = t[:t.index("Produkt")]
    table = t[t.index("Produkt") + 1:t.index("Podsumowanie")]
    if table[:1] == ["Suma"]:
        table = table[1:]
    after = t[t.index("Podsumowanie") + 1:]
    intro = " ".join(head)
    status = next((s for rx, s, _ in STATUSES if rx.search(intro)), None)
    if status is None:
        raise MailError("nieznany rodzaj maila (status zamówienia)")

    def amount(label: str, default: float | None = None) -> float:
        value = price(after[after.index(label) + 1]) if label in after[:-1] else default
        if value is None:
            raise MailError(f"brak kwoty „{label}”")
        return value

    return {
        "order_id": order,
        "date": msg["Date"].datetime.astimezone(common.PL_TZ).isoformat(timespec="minutes"),
        "seller": next((head[i + 1] for i, s in enumerate(head[:-1])
                        if SELLER_AFTER_RE.search(s)), ""),
        "status": status,
        "items": parse_items(table),
        "items_total": amount("Zamówione produkty"),
        "delivery_cost": amount("Dostawa"),
        "discounts": -amount("Suma rabatów", 0.0) or 0.0,
        "order_total": amount("Kwota zamówienia"),
    }


def merge(old: dict | None, new: dict) -> dict:
    """Jedno zamówienie z kilku maili: data z najwcześniejszego, reszta z maila
    o najpóźniejszym etapie."""
    if old is None:
        return new
    later = new if (STAGE[new["status"]], new["date"]) >= (STAGE[old["status"]], old["date"]) else old
    earlier = old if later is new else new
    return {**later, "date": min(old["date"], new["date"]),
            "seller": later["seller"] or earlier["seller"]}


def check(o: dict) -> list[str]:
    """Niezgodności kwot w zamówieniu (z dokładnością do grosza)."""
    out = []
    for i in o["items"]:
        if abs(i["quantity"] * i["unit_price"] - i["total"]) > 0.005:
            out.append(f"„{i['title']}”: ilość × cena ≠ wartość")
    if abs(sum(i["total"] for i in o["items"]) - o["items_total"]) > 0.005:
        out.append("suma pozycji ≠ zamówione produkty")
    if abs(o["items_total"] + o["delivery_cost"] + o["discounts"] - o["order_total"]) > 0.005:
        out.append("produkty + dostawa + rabaty ≠ kwota zamówienia")
    return out


def load_orders() -> list[dict]:
    orders = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RAW_DIR.glob("*.json"))
              if p != NBP_CACHE]
    return sorted(orders, key=lambda o: (o["date"], o["order_id"]), reverse=True)


ITEM_FIELDS = ["order_id", "date", "seller", "title", "variant", "quantity", "unit_price",
               "total", "currency", "items_total", "delivery_cost", "discounts",
               "order_total", "status"]
KEPT_FIELDS = ["order_id", "date", "seller", "title", "variant", "quantity", "unit_price",
               "total", "discount", "currency"]


def write_csv(rows: list[dict], path: Path, fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def kept_items(orders: list[dict]) -> list[dict]:
    """Pozycje bez anulowanych i zwróconych zamówień. Rabat zamówienia jest rozdzielony
    na pozycje proporcjonalnie do wartości: unit_price i total są po rabacie, a
    `discount` to część rabatu odjęta od pozycji (w items.csv zostają ceny oryginalne)."""
    out = []
    for o in orders:
        if o["status"] in NOT_KEPT:
            continue
        parts = common.split_amount(o["discounts"], [i["total"] for i in o["items"]])
        for i, part in zip(o["items"], parts):
            total = round(i["total"] + part, 2)
            out.append({**o, **i, "unit_price": f"{total / i['quantity']:.2f}",
                        "total": f"{total:.2f}", "discount": f"{part:.2f}" if part else "",
                        "currency": "PLN"})
    return out


def rebuild_outputs() -> list[dict]:
    """Odtwarza pliki wynikowe z dane/inpost_raw. Zwraca zamówienia."""
    orders = load_orders()
    if not orders:
        sys.exit(f"Brak zamówień w {RAW_DIR}/ - najpierw --import.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for o in orders:
        for problem in check(o):
            print(f"  uwaga, zamówienie {o['order_id']}: {problem}")
        for i in o["items"]:
            row = {**o, **i, "currency": "PLN"}
            for k in ("unit_price", "total", "items_total", "delivery_cost", "discounts",
                      "order_total"):
                row[k] = f"{row[k]:.2f}"
            rows.append(row)
    write_csv(rows, OUTPUT_DIR / "items.csv", ITEM_FIELDS)
    kept = kept_items(orders)
    write_csv(kept, OUTPUT_DIR / "items_kept.csv", KEPT_FIELDS)
    # cena jednostkowa bez zaokrąglenia, żeby liczba × cena dała dokładną wartość po rabacie
    paid = [r | {"unit_price": float(r["total"]) / r["quantity"]} for r in kept]
    simple = common.write_simple_csv(
        common.add_delivery(paid, {o["order_id"]: o["delivery_cost"] for o in orders}),
        OUTPUT_DIR / "zakupy.csv", NBP_CACHE, "inpost")
    common.write_monthly_chart(simple, OUTPUT_DIR / "wydatki_miesiecznie.png", "InPost Buy")
    common.write_yearly_chart(simple, OUTPUT_DIR / "wydatki_roczne.png", "InPost Buy")
    live = [o for o in orders if o["status"] not in NOT_KEPT]
    print(f"Zamówień: {len(orders)}, zatrzymanych: {len(live)}, "
          f"pozycje po rabatach {sum(float(r['total']) for r in kept):.2f} zł, "
          f"rabaty {sum(o['discounts'] for o in live):.2f} zł, "
          f"dostawa {sum(o['delivery_cost'] for o in live):.2f} zł, "
          f"zapłacono {sum(o['order_total'] for o in live):.2f} zł -> {OUTPUT_DIR}/")
    return orders


def import_mails(paths: list[Path]) -> int:
    """Dopisuje zamówienia z maili do dane/inpost_raw/. Zwraca liczbę odczytanych maili."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    n = 0
    for path in paths:
        try:
            new = parse_mail(path.read_bytes())
        except (MailError, OSError) as e:
            print(f"  pominięto {path.name}: {e}")
            continue
        target = RAW_DIR / f"{new['order_id']}.json"
        old = json.loads(target.read_text(encoding="utf-8")) if target.exists() else None
        target.write_text(json.dumps(merge(old, new), ensure_ascii=False, indent=1) + "\n",
                          encoding="utf-8")
        n += 1
    print(f"Odczytano maili: {n} z {len(paths)}")
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--import", dest="mails", type=Path, nargs="+", metavar="PLIK.eml",
                   help="dodaj maile z potwierdzeniami i przebuduj wyniki")
    g.add_argument("--rebuild", action="store_true",
                   help="odtwórz pliki wynikowe z dane/inpost_raw")
    parser.add_argument("--no-commit", action="store_true",
                        help="nie zapisuj zmian danych w .git-private")
    args = parser.parse_args()
    if args.mails and not import_mails(args.mails):
        sys.exit("Żaden plik nie jest rozpoznanym potwierdzeniem zamówienia.")
    orders = rebuild_outputs()
    if not args.no_commit:
        what = "import maili" if args.mails else "przebudowa plików wynikowych"
        common.commit_data(DATA_DIR, "inpost",
                           f"{what} {time.strftime('%Y-%m-%d %H:%M')}: zamówień {len(orders)}")


if __name__ == "__main__":
    main()

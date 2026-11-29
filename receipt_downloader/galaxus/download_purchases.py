"""
Pobiera listę zakupów z galaxus.ch (Konto → Orders), z cenami pozycji i zwrotami.

Dane logowania NIE są trzymane w plikach projektu. Do wyboru:
  * domyślnie logujesz się sam w oknie przeglądarki,
  * `--ask`: login i hasło z terminala (getpass, bez echa), skrypt je wpisuje,
  * `--keyring`: z systemowego pęku kluczy (zapisane raz przez `--save-credentials`).
Sesja zostaje w profilu przeglądarki, więc logowanie jest potrzebne tylko co jakiś czas.

Przeglądarka startuje jako zwykły proces z osobnym profilem, a skrypt podłącza się
do niej przez CDP. Domyślnie to zainstalowany Brave (.browser_profile_brave/),
bo zwykła przeglądarka rzadziej trafia na zabezpieczenia przed botami; `--browser
chromium` używa Chromium z Playwright (.browser_profile/).

Strony zamówień Galaxusa są budowane z odpowiedzi GraphQL
(www.galaxus.ch/graphql/o/<hash>/<nazwa zapytania>):
  * ordersOverviewPageQuery - lista zamówień (data, kwota, status, pozycje bez cen),
  * orderDetailsSimplePageQuery - szczegóły: cena jednostkowa i łączna każdej
    pozycji, sprzedawca, isReturned / isCancelled,
  * paymentBlockQuery - płatności i noty kredytowe (zwroty pieniędzy).
Skrypt otwiera listę i szczegóły zamówień, zapisuje te odpowiedzi (bez adresów,
imion, telefonów i tokenów) w dane/galaxus_raw/, a dopiero z nich powstają pliki
wynikowe, więc poprawka parsera wymaga tylko `--rebuild`.

Zamiast przeglądarki można też zaimportować tekst strony „Orders” skopiowany
ręcznie (`--import`); ten tekst nie ma cen pozycji, więc takie zamówienie trafia
do zakupy.csv jednym wierszem z kwotą całego zamówienia (oznaczone partial=tak,
jeśli coś w nim zwrócono). Szczegóły z przeglądarki mają zawsze pierwszeństwo.

Użycie:
    uv run download_purchases.py                    # pobierz zamówienia (Brave)
    uv run download_purchases.py --browser chromium # j.w. w Chromium z Playwright
    uv run download_purchases.py --full             # odśwież szczegóły wszystkich zamówień
    uv run download_purchases.py --days 120         # odśwież zamówienia z 120 dni (domyślnie 60)
    uv run download_purchases.py --ask              # skrypt wpisze login i hasło z terminala
    uv run download_purchases.py --save-credentials # zapisz login i hasło w pęku kluczy
    uv run download_purchases.py --forget-credentials
    uv run download_purchases.py --rebuild          # odtwórz pliki wynikowe z dane/galaxus_raw
    uv run download_purchases.py --import plik.txt  # dodaj ręcznie skopiowaną listę zamówień
    uv run download_purchases.py --discover         # zrzut stron i JSON do ./discovery
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parent))
import common  # noqa: E402  (../common.py: zakupy.csv, wykresy, kursy NBP, historia danych)

DATA_DIR = BASE_DIR / "dane"                 # dane osobowe (patrz README)
RAW_DIR = DATA_DIR / "galaxus_raw"           # odpowiedzi GraphQL i skopiowany tekst (*.txt)
DETAILS_DIR = RAW_DIR / "orders"             # szczegóły zamówień: <nr_zamówienia>.json
OVERVIEW_FILE = RAW_DIR / "orders_overview.json"  # lista zamówień {nr: węzeł z listy}
OUTPUT_DIR = DATA_DIR / "galaxus_purchases"  # wynik: pozycje, zakupy.csv, wykresy
NBP_CACHE = RAW_DIR / "nbp_rates.json"
PROFILE_DIR = BASE_DIR / ".browser_profile"  # sesja przeglądarki (Brave: _brave)
DISCOVERY_DIR = BASE_DIR / "discovery"
SHOP_URL = "https://www.galaxus.ch"
ORDERS_URL = f"{SHOP_URL}/en/order"
KEYRING_SERVICE = "receipt_parsing-galaxus"  # login i hasło: common.LazyCredentials
CDP_PORT = 9234  # inny niż ricardo (9233), AliExpress (9232), Amazon (9231), Allegro (9230)
LOGIN_TIMEOUT_S = 300    # czas na zalogowanie się w oknie przeglądarki
RESPONSE_TIMEOUT_S = 20  # ile czekamy na odpowiedź GraphQL po otwarciu strony
PAGE_DELAY_MS = 1500     # przerwa między stronami - nie zasypujemy serwera zapytaniami
DISCOVER_HELP = """W oknie przeglądarki:
  1. zaloguj się (konto Digitec Galaxus; jeśli trzeba),
  2. otwórz Konto → Orders (Bestellungen), rozwiń zamówienia („Show more”)
     i przewiń całą listę, także kolejne strony,
  3. otwórz szczegóły („View order details”) kilku zamówień, najlepiej
     ze zwrotem i z anulowaną pozycją,
  4. jeśli jest strona zwrotów albo faktur, otwórz ją też."""


# --------------------------------------------------------------------------- #
# Droga zapasowa: tekst strony „Orders” skopiowany ręcznie
# --------------------------------------------------------------------------- #
# Zamówienie na liście po skopiowaniu (wersja angielska):
#   Order 123456789 from 7.3.2025
#   Status PaidTotal CHF 45.90          („64.–” = 64.00)
#   <tytuł>                             (pozycja: tytuł, liczba, marka + tytuł, status)
#   1×
#   <marka> <tytuł>
#   Return confirmed (returned)         (albo Delivered on …, Dispatched on …, Cancelled)
#   …
#   Show less
#   View order details
# Między zamówieniami bywają bloki „Buy again?” / „Sell products?” - pomijamy je,
# bo pozycje bierzemy tylko od nagłówka zamówienia do „View order details”.
ORDER_RE = re.compile(r"^(?:Order|Bestellung|Commande|Ordine)\s+(\d+)\s+"
                      r"(?:from|vom|du|del)\s+(\d{1,2})\.(\d{1,2})\.(\d{4})$", re.I)
TOTAL_RE = re.compile(r"^Status\s*(.*?)\s*(?:Total|Gesamt|Totale?)\s*(CHF|EUR)\s*"
                      r"([\d'’]+)(?:[.,](\d{1,2}|[–-]))?$", re.I)
QTY_RE = re.compile(r"^(\d+)\s*[×x]$")
END_RE = re.compile(r"^(?:View order details|Bestelldetails anzeigen|"
                    r"Voir les détails de la commande|Visualizza i dettagli)", re.I)
RETURNED_RE = re.compile(r"return|retour|rücksend|zurück|reso", re.I)
CANCELLED_RE = re.compile(r"cancel|storn|annul", re.I)


def chf(whole: str, frac: str | None) -> float:
    cents = 0 if not frac or frac in "–-" else int(frac.ljust(2, "0"))
    return int(re.sub(r"['’]", "", whole)) + cents / 100


def item_state(status: str) -> str:
    if CANCELLED_RE.search(status):
        return "cancelled"
    if RETURNED_RE.search(status):
        return "returned"
    return "kept"


def parse_text(text: str, source: str) -> list[dict]:
    """Zamówienia z tekstu listy: [{order_id, date, status, total, currency, items}]."""
    lines = [ln.strip() for ln in text.splitlines()]
    orders = []
    i = 0
    while i < len(lines):
        m = ORDER_RE.match(lines[i])
        if not m:
            i += 1
            continue
        t = TOTAL_RE.match(lines[i + 1]) if i + 1 < len(lines) else None
        if t is None:
            print(f"  ({source}: brak kwoty przy „{lines[i]}” - pomijam)")
            i += 1
            continue
        order = {"order_id": m.group(1),
                 "date": date(int(m.group(4)), int(m.group(3)), int(m.group(2))).isoformat(),
                 "status": t.group(1), "total": chf(t.group(3), t.group(4)),
                 "currency": t.group(2).upper(), "items": [], "source": source}
        j = i + 2
        while j < len(lines) and not END_RE.match(lines[j]) and not ORDER_RE.match(lines[j]):
            q = QTY_RE.match(lines[j])
            if q and j >= 1 and j + 2 < len(lines):
                title, full, status = lines[j - 1], lines[j + 1], lines[j + 2]
                brand = full[:-len(title)].strip() if full.endswith(title) else ""
                order["items"].append({"title": title, "brand": brand,
                                       "quantity": int(q.group(1)), "item_status": status,
                                       "state": item_state(status)})
                j += 3
                continue
            j += 1
        if not order["items"]:
            print(f"  ({source}: zamówienie {order['order_id']} bez pozycji)")
        orders.append(order)
        i = j
    return orders


def text_orders() -> dict[str, dict]:
    """Zamówienia z plików tekstowych (droga A); nowszy plik wygrywa."""
    found: dict[str, dict] = {}
    for path in sorted(RAW_DIR.glob("*.txt")):
        for o in parse_text(path.read_text(encoding="utf-8"), path.name):
            found[o["order_id"]] = o
    return found


# --------------------------------------------------------------------------- #
# Odpowiedzi GraphQL
# --------------------------------------------------------------------------- #
# Klucze usuwane w całości przed zapisem (adresy dostawy i faktury, telefon);
# reszta danych osobowych znika przez rozpoznanie_stron.scrub.
DROP_KEYS = {"currentDeliveryAddress", "invoiceAddress", "collectionAddress",
             "contactPhoneNumber", "mainNavigationByShopArea", "quickAccessMenu",
             "previewImage"}


def op_name(url: str) -> str:
    """Nazwa zapytania GraphQL z adresu …/graphql/o/<hash>/<nazwa>."""
    path = url.split("?")[0]
    return path.rsplit("/", 1)[-1] if "/graphql/" in path else ""


def clean(node):
    """Kopia odpowiedzi bez DROP_KEYS i danych osobowych."""
    import rozpoznanie_stron

    def drop(n):
        if isinstance(n, dict):
            return {k: drop(v) for k, v in n.items() if k not in DROP_KEYS}
        if isinstance(n, list):
            return [drop(v) for v in n]
        return n
    return rozpoznanie_stron.scrub(drop(node))


def overview_nodes(body: dict) -> tuple[list[dict], dict]:
    """Zamówienia i pageInfo z odpowiedzi, która ma viewer.customerOrders."""
    orders = (((body or {}).get("data") or {}).get("viewer") or {}).get("customerOrders")
    if not orders:
        return [], {}
    # inne zapytania (np. „kup ponownie”) też mają customerOrders, ale bez orderId
    nodes = [e["node"] for e in orders.get("edges") or []
             if isinstance(e.get("node"), dict) and e["node"].get("orderId")]
    return (nodes, orders.get("pageInfo") or {}) if nodes else ([], {})


def details_order(body: dict) -> dict | None:
    """Szczegóły zamówienia (orderDetailsSimplePageQuery). Inne zapytania też
    zwracają customerOrderBySlug (np. dane o zwrotach), ale bez grup pozycji."""
    o = ((body or {}).get("data") or {}).get("customerOrderBySlug")
    return o if isinstance(o, dict) and o.get("orderId") and "productLineItemsGroups" in o \
        else None


def payment_order(body: dict) -> dict | None:
    """Płatności i noty kredytowe zamówienia (paymentBlockQuery)."""
    o = ((body or {}).get("data") or {}).get("customerOrderById")
    return o if isinstance(o, dict) and o.get("orderId") and "creditNotes" in o else None


def load_overview() -> dict[str, dict]:
    if OVERVIEW_FILE.exists():
        return json.loads(OVERVIEW_FILE.read_text(encoding="utf-8"))
    return {}


def save_overview(nodes: list[dict]) -> None:
    saved = load_overview()
    for n in nodes:
        saved[str(n["orderId"])] = clean(n)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OVERVIEW_FILE.write_text(json.dumps(dict(sorted(saved.items(), reverse=True)),
                                        ensure_ascii=False, indent=1), encoding="utf-8")


def save_details(order_id: str, details: dict, payment: dict | None) -> None:
    DETAILS_DIR.mkdir(parents=True, exist_ok=True)
    rec = {"details": clean(details), "payment": clean(payment) if payment else None}
    (DETAILS_DIR / f"{order_id}.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")


def load_details() -> dict[str, dict]:
    if not DETAILS_DIR.exists():
        return {}
    return {p.stem: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(DETAILS_DIR.glob("*.json"))}


# --------------------------------------------------------------------------- #
# Zamówienia: szczegóły > lista > tekst
# --------------------------------------------------------------------------- #
def _amount(money: dict | None) -> float:
    try:
        return float((money or {}).get("amountInclusive", (money or {}).get("amount")) or 0)
    except (TypeError, ValueError):
        return 0.0


def api_order(rec: dict) -> dict:
    """Zamówienie ze szczegółów: pozycje z cenami. Pozycja z isReturned jest
    zwrócona, z isCancelled anulowana (ma cenę 0). Wymiana bywa zapisana jako
    druga linia z ujemną kwotą i isReturned - też nie jest liczona."""
    d = rec["details"]
    pay = rec.get("payment") or {}
    items = []
    for g in d.get("productLineItemsGroups") or []:
        merchant = ((g.get("supplier") or {}).get("merchant") or {}).get("name") or "Galaxus"
        for e in (g.get("productLineItems") or {}).get("edges") or []:
            x = e["node"]
            prod = x.get("product") or {}
            state = ("cancelled" if x.get("isCancelled") else
                     "returned" if x.get("isReturned") else "kept")
            items.append({
                "title": prod.get("name") or "",
                "brand": (prod.get("brand") or {}).get("name") or "",
                "product_id": str(prod.get("databaseId") or ""),
                "quantity": int(x.get("quantity") or 1),
                "unit_price": _amount(x.get("unitPrice")),
                "total": _amount(x.get("totalPrice")),
                "item_status": x.get("deliveryStatusTextShort") or "",
                "state": state, "seller": merchant,
                "url": SHOP_URL + prod["relativeUrl"] if prod.get("relativeUrl") else "",
            })
    refunds = sum(-_amount(c.get("amount")) for c in pay.get("creditNotes") or [])
    # opłaty poza pozycjami (np. „Minimum order surcharge”) - jak dostawa:
    # w items.csv, ale nie w zakupy.csv
    fees = [(a.get("title") or "", _amount(a.get("price"))) for a in d.get("accountingItems") or []]
    return {"fees": fees, "order_id": str(d["orderId"]), "date": d.get("createdAt") or "",
            "status": d.get("paymentStatusText") or "", "total": _amount(d.get("totalPrice")),
            "currency": (d.get("totalPrice") or {}).get("currency") or "CHF",
            "refunds": refunds, "items": items, "source": "szczegóły", "priced": True}


def overview_order(n: dict) -> dict:
    """Zamówienie z listy (bez cen pozycji)."""
    items = []
    for e in (n.get("productLineItems") or {}).get("edges") or []:
        x = e["node"]
        status = x.get("deliveryStatusText") or ""
        items.append({"title": (x.get("product") or {}).get("name") or "",
                      "brand": ((x.get("product") or {}).get("brand") or {}).get("name") or "",
                      "quantity": int(x.get("quantity") or 1), "item_status": status,
                      "state": item_state(status)})
    return {"order_id": str(n["orderId"]), "date": n.get("createdAt") or "",
            "status": n.get("paymentStatusText") or "", "total": _amount(n.get("totalPrice")),
            "currency": (n.get("totalPrice") or {}).get("currency") or "CHF",
            "items": items, "source": "lista", "priced": False}


def all_orders() -> list[dict]:
    found = text_orders()
    for oid, n in load_overview().items():
        found[oid] = overview_order(n)
    for oid, rec in load_details().items():
        found[oid] = api_order(rec)
    return sorted(found.values(), key=lambda o: (o["date"][:10], o["order_id"]), reverse=True)


# --------------------------------------------------------------------------- #
# Pliki wynikowe
# --------------------------------------------------------------------------- #
ITEM_FIELDS = ["order_id", "date", "order_status", "order_total", "order_fees", "currency",
               "seller",
               "brand", "title", "product_id", "quantity", "unit_price", "total",
               "item_status", "state", "source", "url"]
KEPT_FIELDS = ["order_id", "date", "seller", "product_id", "title", "quantity", "unit_price",
               "total", "currency", "partial", "url"]


def write_csv(rows: list[dict], path: Path, fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def full_name(it: dict) -> str:
    title, brand = it["title"], it.get("brand") or ""
    return title if not brand or title.startswith(brand) else f"{brand} {title}"


def money(v) -> str:
    return f"{v:.2f}" if isinstance(v, (int, float)) else ""


def rebuild_outputs() -> list[dict]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    orders = all_orders()
    rows, kept, partial = [], [], []
    for o in orders:
        base = {"order_id": o["order_id"], "date": o["date"], "order_status": o["status"],
                "order_total": money(o["total"]), "currency": o["currency"],
                "order_fees": "; ".join(f"{t} {v:.2f}" for t, v in o.get("fees", [])),
                "source": o["source"]}
        for it in o["items"]:
            rows.append({**base, "seller": it.get("seller", ""), "brand": it.get("brand", ""),
                         "title": it["title"], "product_id": it.get("product_id", ""),
                         "quantity": it["quantity"], "unit_price": money(it.get("unit_price")),
                         "total": money(it.get("total")), "item_status": it["item_status"],
                         "state": it["state"], "url": it.get("url", "")})
        if o["priced"]:
            for it in o["items"]:
                if it["state"] == "kept" and it["total"] > 0:
                    kept.append({"order_id": o["order_id"], "date": o["date"],
                                 "seller": it["seller"], "product_id": it["product_id"],
                                 "title": full_name(it), "quantity": it["quantity"],
                                 "unit_price": money(it["unit_price"]),
                                 "total": money(it["total"]), "currency": o["currency"],
                                 "partial": "", "url": it["url"]})
            continue
        # bez cen pozycji: jeden wiersz z kwotą całego zamówienia
        names = [full_name(it) + (f" ×{it['quantity']}" if it["quantity"] > 1 else "")
                 for it in o["items"] if it["state"] == "kept"]
        if not names:
            continue  # wszystko zwrócone albo anulowane
        has_returns = any(it["state"] != "kept" for it in o["items"])
        if has_returns:
            partial.append(o)
        kept.append({"order_id": o["order_id"], "date": o["date"], "seller": "Galaxus",
                     "product_id": "", "title": " + ".join(names), "quantity": 1,
                     "unit_price": money(o["total"]), "total": money(o["total"]),
                     "currency": o["currency"], "partial": "tak" if has_returns else "",
                     "url": f"{ORDERS_URL}/{o['order_id']}"})
    write_csv(rows, OUTPUT_DIR / "items.csv", ITEM_FIELDS)
    write_csv(kept, OUTPUT_DIR / "items_kept.csv", KEPT_FIELDS)
    simple = common.write_simple_csv(  # opłaty poza pozycjami jak dostawa
        common.add_delivery(kept, {o["order_id"]: sum(v for _, v in o.get("fees", []))
                                   for o in orders if o["priced"]}),
        OUTPUT_DIR / "zakupy.csv", NBP_CACHE, "galaxus")
    common.write_monthly_chart(simple, OUTPUT_DIR / "wydatki_miesiecznie.png", "Galaxus")
    common.write_yearly_chart(simple, OUTPUT_DIR / "wydatki_roczne.png", "Galaxus")
    total = sum(float(k["total"]) for k in kept)
    n_ret = sum(1 for r in rows if r["state"] == "returned")
    n_can = sum(1 for r in rows if r["state"] == "cancelled")
    n_priced = sum(1 for o in orders if o["priced"])
    fees = sum(v for o in orders for _, v in o.get("fees", []))
    print(f"Zamówień: {len(orders)} (z cenami pozycji: {n_priced}), pozycji: {len(rows)} "
          f"(zwróconych: {n_ret}, anulowanych: {n_can}), zatrzymane: {total:.2f} CHF "
          f"+ opłaty poza pozycjami {fees:.2f} CHF -> {OUTPUT_DIR}/")
    if partial:
        print(f"Uwaga: {len(partial)} zamówień bez szczegółów ma zwroty lub anulowania - ich "
              "kwota może być zawyżona (uruchom pobieranie, żeby pobrać szczegóły): "
              + ", ".join(o["order_id"] for o in partial))
    if not orders:
        print(f"Nie rozpoznano żadnych zamówień w {RAW_DIR}/.")
    return orders


def commit_data(message: str) -> None:
    common.commit_data(DATA_DIR, "galaxus", message,
                       {"galaxus_raw/orders/": "zmienione szczegóły zamówień"})


def import_text(path: Path) -> None:
    """Kopiuje skopiowany tekst strony do dane/galaxus_raw/zamowienia_<data>.txt."""
    if not parse_text(path.read_text(encoding="utf-8"), path.name):
        sys.exit(f"W {path} nie ma rozpoznanych zamówień (szukam linii „Order … from …”).")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"zamowienia_{date.today().isoformat()}"
    target, n = RAW_DIR / f"{stem}.txt", 2
    while target.exists():
        target, n = RAW_DIR / f"{stem}_{n}.txt", n + 1
    shutil.copyfile(path, target)
    print(f"Zapisano {target}")


# --------------------------------------------------------------------------- #
# Pobieranie przez przeglądarkę
# --------------------------------------------------------------------------- #
NEXT_DATA_JS = "() => { const s = document.querySelector('#__NEXT_DATA__'); " \
               "return s ? s.textContent : null; }"


class Collector:
    """Zbiera odpowiedzi GraphQL Galaxusa: lista [(nazwa zapytania, treść)].

    Przy przejściu między stronami kliknięciem dane przychodzą zapytaniami
    GraphQL (on_response). Przy bezpośrednim otwarciu adresu (page.goto) serwer
    wstawia wynik zapytania strony do kodu HTML: __NEXT_DATA__ →
    props.pageProps.preloadedQuery = {params: {name}, rawResponse: {data}}.
    Te dane dokłada add_ssr."""

    def __init__(self) -> None:
        self.items: list[tuple[str, dict]] = []
        self._ssr_seen: set[str] = set()

    def add_ssr(self, page) -> None:
        try:
            text = page.evaluate(NEXT_DATA_JS)
        except Exception:
            return  # strona jeszcze się ładuje albo przekierowuje
        if not text or text in self._ssr_seen:
            return
        self._ssr_seen.add(text)
        try:
            props = json.loads(text).get("props") or {}
        except ValueError:
            return
        for pq in ((props.get("pageProps") or {}).get("preloadedQuery"),
                   props.get("preloadedLayoutQuery")):
            if isinstance(pq, dict) and isinstance(pq.get("rawResponse"), dict):
                self.items.append(((pq.get("params") or {}).get("name") or "",
                                   pq["rawResponse"]))

    def on_response(self, resp) -> None:
        name = op_name(resp.url)
        if not name or "galaxus.ch" not in resp.url:
            return
        try:
            self.items.append((name, resp.json()))
        except Exception:
            pass

    def find(self, start: int, pred) -> dict | None:
        for name, body in self.items[start:]:
            hit = pred(name, body)
            if hit is not None:
                return hit
        return None


def wait_for(page, collector: Collector, start: int, pred, timeout_s: float):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        collector.add_ssr(page)
        hit = collector.find(start, pred)
        if hit is not None:
            return hit
        page.wait_for_timeout(500)
    return None


def is_login_url(url: str) -> bool:
    return "id.digitecgalaxus.ch" in url or "/login" in url


def open_orders(page, collector: Collector, creds) -> list[dict]:
    """Otwiera listę zamówień; jeśli trzeba, czeka na zalogowanie (i wpisuje dane).
    Zwraca wszystkie zamówienia z listy (doładowując kolejne strony)."""
    import rozpoznanie_stron
    from collections import Counter
    start = len(collector.items)
    page.goto(ORDERS_URL, wait_until="domcontentloaded")
    deadline = time.time() + LOGIN_TIMEOUT_S
    announced, counts = False, Counter()

    def overview(name, body):
        nodes, info = overview_nodes(body)
        return (nodes, info) if (nodes or info) else None
    found = None
    while time.time() < deadline:
        collector.add_ssr(page)
        found = collector.find(start, overview)
        if found:
            break
        if is_login_url(page.url):
            if not announced:
                print("Zaloguj się w oknie przeglądarki (Galaxus prosi o e-mail, potem hasło "
                      "albo kod).")
                announced = True
            if creds is not None:
                for f in rozpoznanie_stron.fill_login(page, creds, counts):
                    print(f"  wpisano {f} - kliknij przycisk")
        elif announced and "/en/order" not in page.url and page.url.startswith(SHOP_URL):
            # po zalogowaniu Galaxus wraca na stronę główną - otwieramy listę jeszcze raz
            start = len(collector.items)
            page.goto(ORDERS_URL, wait_until="domcontentloaded")
        page.wait_for_timeout(1500)
    if not found:
        seen = sorted({name for name, _ in collector.items if name})
        sys.exit("Nie udało się odczytać listy zamówień (logowanie nie zakończone?). "
                 f"Strona: {page.url.split('?')[0]}. Odebrane zapytania: "
                 + (", ".join(seen) or "brak") + ". Uruchom --discover i otwórz listę.")
    print("Zalogowano." if announced else "Sesja aktywna.")
    nodes, info = found
    seen = {n["orderId"] for n in nodes}
    for _ in range(50):  # kolejne strony listy: przewiń i kliknij „więcej”
        if not info.get("hasNextPage"):
            break
        start = len(collector.items)
        page.mouse.wheel(0, 20000)
        for label in ("Show more", "Load more", "More orders", "Mehr anzeigen", "Weitere"):
            btn = page.get_by_role("button", name=re.compile(label, re.I))
            if btn.count():
                btn.first.click()
                break
        more = wait_for(page, collector, start, overview, RESPONSE_TIMEOUT_S)
        if not more:
            print("  Uwaga: lista ma kolejne strony, ale nie udało się ich doładować - "
                  "uruchom --discover i przewiń listę do końca.")
            break
        new, info = more
        nodes += [n for n in new if n["orderId"] not in seen]
        seen |= {n["orderId"] for n in new}
    print(f"Zamówień na liście: {len(nodes)}")
    return nodes


def fetch_details(page, collector: Collector, order_ids: list[str]) -> int:
    """Otwiera szczegóły zamówień i zapisuje odpowiedzi. Zwraca liczbę zapisanych."""
    saved = 0
    for i, oid in enumerate(order_ids, 1):
        start = len(collector.items)
        page.goto(f"{ORDERS_URL}/{oid}", wait_until="domcontentloaded")

        def det(name, body, oid=oid):
            o = details_order(body)
            return o if o and str(o.get("orderId")) == oid else None

        def pay(name, body, oid=oid):
            o = payment_order(body)
            return o if o and str(o.get("orderId")) == oid else None
        details = wait_for(page, collector, start, det, RESPONSE_TIMEOUT_S)
        if details is None:
            print(f"  [{i}/{len(order_ids)}] {oid}: brak szczegółów - pomijam")
            continue
        payment = wait_for(page, collector, start, pay, 8)
        save_details(oid, details, payment)
        saved += 1
        print(f"  [{i}/{len(order_ids)}] {oid}: zapisano"
              + ("" if payment else " (bez płatności)"))
        page.wait_for_timeout(PAGE_DELAY_MS)
    return saved


def to_refresh(nodes: list[dict], full: bool, days: int) -> list[str]:
    """Zamówienia, których szczegóły trzeba pobrać: nowe, niezakończone, z ostatnich
    `days` dni (zwroty i anulowania) albo wszystkie przy --full."""
    have = set(load_details())
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    out = []
    for n in nodes:
        oid = str(n["orderId"])
        created = common.parse_date(n.get("createdAt") or "")
        if (full or oid not in have or n.get("orderState") != "COMPLETED"
                or (created and created >= cutoff)):
            out.append(oid)
    return out


def download(args, creds) -> None:
    import rozpoznanie_stron
    from playwright.sync_api import sync_playwright
    profile = PROFILE_DIR if args.browser == "chromium" else \
        PROFILE_DIR.with_name(f"{PROFILE_DIR.name}_{args.browser}")
    proc = common.start_browser(profile, CDP_PORT, "about:blank",
                                rozpoznanie_stron.browser_executable(args.browser))
    try:
        with sync_playwright() as p:
            browser = p.chromium.connect_over_cdp(f"http://127.0.0.1:{CDP_PORT}")
            context = browser.contexts[0]
            page = context.pages[0] if context.pages else context.new_page()
            collector = Collector()
            context.on("response", collector.on_response)
            known_before = set(load_details())
            nodes = open_orders(page, collector, creds)
            save_overview(nodes)
            ids = to_refresh(nodes, args.full, args.days)
            print(f"Pobieram szczegóły {len(ids)} zamówień...")
            fetch_details(page, collector, ids)
    finally:
        proc.terminate()
    orders = rebuild_outputs()
    new = len(set(load_details()) - known_before)
    commit_data(f"pobranie {time.strftime('%Y-%m-%d %H:%M')}: zamówień {len(orders)}, "
                f"nowych szczegółów {new}")


# --------------------------------------------------------------------------- #
def default_browser() -> str:
    return "brave" if shutil.which("brave-browser") else "chromium"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--discover", action="store_true",
                   help="otwórz przeglądarkę i zapisz strony oraz odpowiedzi JSON do ./discovery")
    g.add_argument("--save-credentials", action="store_true",
                   help="zapisz login i hasło w systemowym pęku kluczy i zakończ")
    g.add_argument("--forget-credentials", action="store_true",
                   help="usuń login i hasło z pęku kluczy i zakończ")
    g.add_argument("--import", dest="import_file", type=Path, metavar="PLIK",
                   help="dodaj tekst listy zamówień skopiowany ze strony i przebuduj wyniki")
    g.add_argument("--rebuild", action="store_true",
                   help="tylko odtwórz pliki wynikowe z ./dane/galaxus_raw (bez przeglądarki)")
    parser.add_argument("--browser", default=default_browser(),
                        choices=["brave", "chrome", "chromium"],
                        help="przeglądarka (domyślnie Brave, jeśli jest zainstalowany)")
    parser.add_argument("--days", type=int, default=60,
                        help="odśwież szczegóły zamówień z ostatnich N dni (domyślnie 60), "
                             "żeby złapać zwroty i anulowania")
    parser.add_argument("--full", action="store_true",
                        help="odśwież szczegóły wszystkich zamówień")
    creds_mode = parser.add_mutually_exclusive_group()
    creds_mode.add_argument("--ask", action="store_true",
                            help="zapytaj o login i hasło w terminalu i wpisz je")
    creds_mode.add_argument("--keyring", action="store_true",
                            help="wpisz login i hasło z pęku kluczy")
    args = parser.parse_args()

    if args.save_credentials:
        return common.save_credentials(KEYRING_SERVICE, "Galaxus", "e-mail")
    if args.forget_credentials:
        return common.forget_credentials(KEYRING_SERVICE)
    if args.import_file or args.rebuild:
        if args.import_file:
            import_text(args.import_file)
        orders = rebuild_outputs()
        what = "import listy zamówień" if args.import_file else "przebudowa plików wynikowych"
        return commit_data(f"{what} {time.strftime('%Y-%m-%d %H:%M')}: zamówień {len(orders)}")
    creds = common.LazyCredentials(KEYRING_SERVICE, "Galaxus", ask=args.ask) \
        if (args.ask or args.keyring) else None
    if args.discover:
        import rozpoznanie_stron  # Playwright potrzebny tylko przy przeglądarce
        return rozpoznanie_stron.run(PROFILE_DIR, CDP_PORT, f"{SHOP_URL}/en/", "galaxus.ch",
                                     DISCOVERY_DIR, DISCOVER_HELP, creds, args.browser)
    download(args, creds)


if __name__ == "__main__":
    main()

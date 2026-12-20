"""
Pobiera listę zakupów z leroymerlin.pl (Strefa klienta).

Dwa źródła:
  * Historia transakcji → Paragony (/strefa-klienta/moje-zakupy/historia-zakupow.html):
    zakupy w sklepach stacjonarnych na kartę klubu albo konto. Każdy paragon ma stronę
    szczegol.html?transactionid=<id> z produktami (nr artykułu, nazwa, ilość, wartość
    pozycji), rabatem i formą płatności. Strona jest renderowana jako HTML, więc skrypt
    czyta jej tekst i zapisuje go w dane/leroymerlin_raw/paragony/<id>.json.
  * Zamówienia internetowe (/strefa-klienta/zamowienia.html): strona pobiera je z
    /order-followup/backend/v2/orders?minDate=RRRR-01-01&maxDate=RRRR-12-31 (osobno
    dla każdego roku). Skrypt zapisuje te odpowiedzi w dane/leroymerlin_raw/zamowienia_<rok>.json.
    Do grudnia 2026 konto nie miało ani jednego zamówienia internetowego, więc układu
    odpowiedzi z zamówieniem jeszcze nie znamy: skrypt je zapisuje i ostrzega, ale nie
    wlicza ich do zakupy.csv (parser do dopisania, gdy pojawi się pierwsze).

Przeglądarka: domyślnie Thorium (potem Brave, potem Chromium z Playwright), zawsze
z osobnym profilem .browser_profile_<przeglądarka>/. Logujesz się sam w jej oknie
(kod weryfikacyjny z maila/SMS), sesja zostaje w profilu.

Użycie:
    uv run download_purchases.py              # nowe paragony i zamówienia
    uv run download_purchases.py --full       # pobierz ponownie wszystkie paragony
    uv run download_purchases.py --rebuild    # tylko przebuduj wyniki z dane/leroymerlin_raw
    uv run download_purchases.py --discover   # zrzut stron i JSON do ./discovery
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
import time
from datetime import date
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parent))
import common  # noqa: E402

DATA_DIR = BASE_DIR / "dane"                      # dane osobowe (patrz README)
RAW_DIR = DATA_DIR / "leroymerlin_raw"
RECEIPTS_DIR = RAW_DIR / "paragony"               # <transactionid>.json
OUTPUT_DIR = DATA_DIR / "leroymerlin_purchases"   # items.csv, zakupy.csv, wykresy
NBP_CACHE = RAW_DIR / "nbp_rates.json"            # nieużywany (wszystko w PLN), wymagany przez common
PROFILE_DIR = BASE_DIR / ".browser_profile"       # sesja przeglądarki (+ _thorium, _brave)
DISCOVERY_DIR = BASE_DIR / "discovery"
SHOP_URL = "https://www.leroymerlin.pl"
RECEIPTS_URL = f"{SHOP_URL}/strefa-klienta/moje-zakupy/historia-zakupow.html"
ORDERS_URL = f"{SHOP_URL}/strefa-klienta/zamowienia.html"
ORDERS_API = "/order-followup/backend/v2/orders?minDate={y}-01-01&maxDate={y}-12-31"
FIRST_YEAR = 2015        # od którego roku pytamy o zamówienia internetowe
CDP_PORT = 9235  # Galaxus 9234, ricardo 9233, AliExpress 9232, Amazon 9231, Allegro 9230
LOGIN_TIMEOUT_S = 300    # czas na zalogowanie się w oknie przeglądarki
PAGE_DELAY_MS = 1500     # przerwa między stronami
DISCOVER_HELP = """W oknie przeglądarki:
  1. zaloguj się na leroymerlin.pl,
  2. otwórz Moje konto → Zamówienia i Historia transakcji (paragony, faktury),
     przewiń całą listę, także kolejne strony,
  3. otwórz szczegóły kilku zakupów, najlepiej też zwrotu."""

MONTHS = {"stycznia": 1, "lutego": 2, "marca": 3, "kwietnia": 4, "maja": 5, "czerwca": 6,
          "lipca": 7, "sierpnia": 8, "września": 9, "października": 10, "listopada": 11,
          "grudnia": 12}
ITEM_FIELDS = ["order_id", "date", "store", "article", "title", "quantity", "unit_price",
               "total", "discount", "receipt_total", "payment"]


# --------------------------------------------------------------------------- #
# Parsowanie tekstu strony paragonu
# --------------------------------------------------------------------------- #
def money(text: str) -> float:
    """'1 409,22 zł' / '-43,29 zł' -> float."""
    t = text.replace("\xa0", " ").replace("zł", "").replace(" ", "").replace(",", ".")
    t = t.replace("−", "-")
    return float(t)


MONEY = r"(-?−?[\d\s\xa0]+,\d{2})\s*zł"


def parse_receipt(text: str) -> dict:
    """Paragon z tekstu strony szczegol.html (inner_text). Wyjątek ValueError, gdy
    układ jest nieznany albo suma pozycji nie zgadza się z kwotą paragonu."""
    lines = [ln.strip() for ln in text.replace("\xa0", " ").splitlines() if ln.strip()]
    joined = "\n".join(lines)
    m = re.search(r"(?:Zakup|Zwrot|Transakcja)\w* z (\d{1,2}) (\w+) (\d{4})", joined)
    if not m or m.group(2) not in MONTHS:
        raise ValueError("brak daty „Zakup z …”")
    day = date(int(m.group(3)), MONTHS[m.group(2)], int(m.group(1)))
    kind = joined[m.start():].split(" ", 1)[0]
    store = re.search(r"\n(Sklep [^\n]+)", joined[m.start():])
    items = []
    for im in re.finditer(r"Numer artykułu\s*:\s*(\d+)\n(.+?)\nIlość\s*:\s*(-?\d+(?:[,.]\d+)?)\n"
                          + MONEY, joined):
        qty = float(im.group(3).replace(",", "."))
        items.append({"article": im.group(1), "title": im.group(2),
                      "quantity": int(qty) if qty == int(qty) else qty,
                      "total": money(im.group(4))})
    if not items:
        raise ValueError("brak pozycji „Numer artykułu”")

    def summary(label: str) -> float | None:
        sm = re.search(re.escape(label) + r"\n" + MONEY, joined)
        return money(sm.group(1)) if sm else None
    gross = summary("Wartość brutto (bez rabatu)")
    discount = summary("Rabat") or 0.0
    total = summary("Razem z rabatem")
    pay = re.search(r"Forma płatności\n([^\n]+)", joined)
    receipt_no = re.search(r"Numer paragonu\s*:\s*\n?(\d+)", joined)
    items_sum = round(sum(i["total"] for i in items), 2)
    if gross is not None and abs(items_sum - gross) > 0.011:
        raise ValueError(f"suma pozycji {items_sum:.2f} ≠ wartość brutto {gross:.2f}")
    return {"date": day.isoformat(), "kind": kind,
            "store": store.group(1).removeprefix("Sklep ").strip() if store else "",
            "receipt_no": receipt_no.group(1) if receipt_no else "",
            "items": items, "gross": gross if gross is not None else items_sum,
            "discount": abs(discount), "total": total if total is not None else items_sum,
            "payment": pay.group(1).strip() if pay else ""}


# --------------------------------------------------------------------------- #
# Wyniki
# --------------------------------------------------------------------------- #
def load_receipts() -> dict[str, dict]:
    out = {}
    for p in sorted(RECEIPTS_DIR.glob("*.json")):
        out[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    return out


def write_csv(rows: list[dict], path: Path, fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def rebuild_outputs() -> list[dict]:
    """items.csv (wszystkie pozycje) i zakupy.csv + wykresy z dane/leroymerlin_raw.
    Rabat paragonu jest rozdzielony na pozycje proporcjonalnie do ich wartości. Zwrot
    (ujemna kwota paragonu) daje pozycje z ujemną ceną, które odejmują się od wydatków."""
    receipts = load_receipts()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for rid, r in receipts.items():
        try:
            p = parse_receipt(r["text"])
        except ValueError as e:
            print(f"  uwaga, paragon {rid} pominięty: {e}")
            continue
        sign = -1 if p["total"] < 0 or p["kind"].startswith("Zwrot") else 1
        parts = common.split_amount(p["discount"], [abs(i["total"]) for i in p["items"]])
        for i, part in zip(p["items"], parts):
            total = sign * round(abs(i["total"]) - part, 2)
            rows.append({"order_id": rid, "date": p["date"], "store": p["store"],
                         "article": i["article"], "title": i["title"],
                         "quantity": abs(i["quantity"]),
                         "unit_price": total / abs(i["quantity"]), "total": f"{total:.2f}",
                         "discount": f"{part:.2f}" if part else "",
                         "receipt_total": f"{p['total']:.2f}", "payment": p["payment"],
                         "currency": "PLN"})
    write_csv([r | {"unit_price": f"{r['unit_price']:.2f}"} for r in rows],
              OUTPUT_DIR / "items.csv", ITEM_FIELDS)
    simple = common.write_simple_csv(rows, OUTPUT_DIR / "zakupy.csv", NBP_CACHE, "leroymerlin")
    if simple:
        common.write_monthly_chart(simple, OUTPUT_DIR / "wydatki_miesiecznie.png", "Leroy Merlin")
        common.write_yearly_chart(simple, OUTPUT_DIR / "wydatki_roczne.png", "Leroy Merlin")
    n_orders = sum(len(o) for o in load_online_orders().values())
    print(f"Paragonów: {len(receipts)}, pozycji: {len(rows)}, razem "
          f"{sum(float(r['total']) for r in rows):.2f} zł -> {OUTPUT_DIR}/")
    if n_orders:
        print(f"UWAGA: zamówień internetowych: {n_orders} - nie są jeszcze wliczane "
              f"(nieznany układ odpowiedzi, patrz {RAW_DIR}/zamowienia_*.json).")
    return rows


def load_online_orders() -> dict[str, list]:
    out = {}
    for p in sorted(RAW_DIR.glob("zamowienia_*.json")):
        body = json.loads(p.read_text(encoding="utf-8"))
        out[p.stem] = body if isinstance(body, list) else (body.get("orders") or body.get("content")
                                                           or ([body] if body else []))
    return out


# --------------------------------------------------------------------------- #
# Przeglądarka
# --------------------------------------------------------------------------- #
RECEIPT_LINKS_JS = """() => [...document.querySelectorAll('a[data-receipt-id]')]
  .map(a => [a.dataset.receiptId, a.href])"""


def wait_for_login(page, url: str) -> None:
    """Otwiera `url`; jeśli strona przekierowała na logowanie, czeka, aż się zalogujesz."""
    page.goto(url, wait_until="domcontentloaded", timeout=60000)
    deadline = time.time() + LOGIN_TIMEOUT_S
    told = False
    while "/strefa-klienta/" not in page.url:
        if time.time() > deadline:
            sys.exit("Nie zalogowano w ciągu 5 minut.")
        if not told:
            print("Zaloguj się w oknie przeglądarki (masz 5 minut)...")
            told = True
        page.wait_for_timeout(2000)
    if page.url.split("?")[0] != url:
        page.goto(url, wait_until="domcontentloaded", timeout=60000)


def receipt_links(page) -> dict[str, str]:
    """Wszystkie paragony z listy; doładowuje kolejne („Pokaż więcej”), dopóki są."""
    wait_for_login(page, RECEIPTS_URL)
    page.wait_for_timeout(5000)
    links: dict[str, str] = {}
    for _ in range(100):
        links.update(dict(page.evaluate(RECEIPT_LINKS_JS)))
        more = page.query_selector("button:has-text('Pokaż więcej'), button:has-text('Załaduj więcej')")
        if not more or not more.is_visible():
            break
        more.click()
        page.wait_for_timeout(PAGE_DELAY_MS + 1500)
    total = re.search(r"(\d+) dokument\w* z (\d+)", page.inner_text("body"))
    if total and int(total.group(2)) != len(links):
        print(f"  uwaga: strona podaje {total.group(2)} dokumentów, znaleziono {len(links)}")
    return links


def fetch_receipt(page, url: str) -> str:
    page.goto(url, wait_until="domcontentloaded", timeout=60000)
    page.wait_for_selector("text=Numer artykułu", timeout=30000)
    page.wait_for_timeout(1000)
    main = page.query_selector("main")
    text = main.inner_text() if main else page.inner_text("body")
    # tylko część o zakupie (bez menu, stopki i okna zgód z danymi konta)
    start = re.search(r"(?:Zakup|Zwrot|Transakcja)\w* z \d", text)
    end = text.find("Potrzebujesz pomocy?", start.start() if start else 0)
    return text[start.start() if start else 0: end if end > 0 else None].strip()


def fetch_online_orders(page) -> None:
    wait_for_login(page, ORDERS_URL)
    page.wait_for_timeout(3000)
    for y in range(date.today().year, FIRST_YEAR - 1, -1):
        res = page.evaluate("""async (u) => { const r = await fetch(u, {credentials: 'include',
              headers: {accept: 'application/json'}}); return [r.status, await r.text()]; }""",
                            ORDERS_API.format(y=y))
        status, body = res
        if status != 200:
            print(f"  zamówienia {y}: HTTP {status} - pomijam")
            continue
        import rozpoznanie_stron  # scrub: bez imion, adresów, telefonów, e-maili, tokenów
        data = rozpoznanie_stron.scrub(json.loads(body))
        (RAW_DIR / f"zamowienia_{y}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        n = len(data) if isinstance(data, list) else "?"
        print(f"  zamówienia internetowe {y}: {n}")
        page.wait_for_timeout(300)


def download(args) -> None:
    import rozpoznanie_stron
    from playwright.sync_api import sync_playwright
    profile = PROFILE_DIR if args.browser == "chromium" else \
        PROFILE_DIR.with_name(f"{PROFILE_DIR.name}_{args.browser}")
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    known = set(load_receipts())
    proc = common.start_browser(profile, CDP_PORT, "about:blank",
                                rozpoznanie_stron.browser_executable(args.browser))
    new = 0
    try:
        with sync_playwright() as p:
            browser = p.chromium.connect_over_cdp(f"http://127.0.0.1:{CDP_PORT}")
            context = browser.contexts[0]
            page = context.pages[0] if context.pages else context.new_page()
            links = receipt_links(page)
            todo = {k: v for k, v in links.items() if args.full or k not in known}
            print(f"Paragonów na liście: {len(links)}, do pobrania: {len(todo)}")
            for rid, url in todo.items():
                text = fetch_receipt(page, url)
                try:
                    p_ = parse_receipt(text)
                    print(f"  {rid}: {p_['date']} {p_['store']} {p_['total']:.2f} zł, "
                          f"pozycji {len(p_['items'])}")
                except ValueError as e:
                    print(f"  {rid}: zapisano, ale nie rozpoznano ({e})")
                (RECEIPTS_DIR / f"{rid}.json").write_text(json.dumps(
                    {"transactionid": rid, "url": url.split("#")[0], "text": text},
                    ensure_ascii=False, indent=1), encoding="utf-8")
                new += rid not in known
                page.wait_for_timeout(PAGE_DELAY_MS)
            fetch_online_orders(page)
    finally:
        proc.terminate()
    rebuild_outputs()
    common.commit_data(DATA_DIR, "leroymerlin",
                       f"pobranie {time.strftime('%Y-%m-%d %H:%M')}: nowych paragonów {new}")


# --------------------------------------------------------------------------- #
def default_browser() -> str:
    """Thorium, jeśli jest zainstalowany, potem Brave, na końcu Chromium z Playwright."""
    for name, exe in (("thorium", "thorium-browser"), ("brave", "brave-browser")):
        if shutil.which(exe):
            return name
    return "chromium"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--discover", action="store_true",
                   help="zapisz strony i odpowiedzi JSON do ./discovery")
    g.add_argument("--rebuild", action="store_true",
                   help="tylko odtwórz pliki wynikowe z ./dane/leroymerlin_raw")
    parser.add_argument("--full", action="store_true",
                        help="pobierz ponownie szczegóły wszystkich paragonów")
    parser.add_argument("--browser", default=default_browser(),
                        choices=["thorium", "brave", "chrome", "chromium"],
                        help="przeglądarka (domyślnie Thorium, jeśli jest zainstalowany)")
    args = parser.parse_args()
    if args.discover:
        import rozpoznanie_stron
        return rozpoznanie_stron.run(PROFILE_DIR, CDP_PORT, f"{SHOP_URL}/", "leroymerlin.pl",
                                     DISCOVERY_DIR, DISCOVER_HELP, None, args.browser)
    if args.rebuild:
        rebuild_outputs()
        return common.commit_data(DATA_DIR, "leroymerlin",
                                  f"przebudowa plików wynikowych {time.strftime('%Y-%m-%d %H:%M')}")
    download(args)


if __name__ == "__main__":
    main()

"""
Odtwarza zakupy na Allegro z zanonimizowanego eksportu maili z Gmaila
(dane/gmail/allegro_gmail.mbox, tworzy go anonimizuj_gmail.py).

Strona „Kupione” pokazuje zamówienia dopiero od maja 2024, a maile od Allegro
sięgają 2008 roku. Skrypt czyta potwierdzenia zakupu, wygranych licytacji
i płatności, łączy je w zamówienia, a potem oznacza anulowania i zwroty.

Obsługiwane szablony (tematy maili, od najstarszych):
  * „Kupiłeś (przedmiot|parę|komplet) przez Kup Teraz - nr: N - <tytuł>”  2008-2017,
  * „Wygrałeś aukcję: N - …”, „Wygrałeś licytację: N - …”  2009-2017,
  * „Formularz opcji dostawy dla transakcji nr N”        2009-2010 (bez ceny),
  * „Wybrałeś sposób zapłaty i dostawy w aukcji … / Twoich zakupów”  2010-2017
    (sprzedawca, pozycje, „Kwota za zakupy”, dostawa; dla licytacji jedyny mail
    o zakupie - przy kilku pozycjach bez ich cen),
  * płatności: „Płacę z Allegro. Sprzedający otrzymał…” (2010), „Sprzedający X
    otrzymał Twoją wpłatę” w starym układzie (2010-2018), „Twoja wpłata została
    przekazana” (2017-2018),
  * „Sprzedający wystąpił o zwrot prowizji od serwisu”   2008-2012 (zakup
    nieopłacony = anulowany, przedmiot odesłany = zwrot),
  * „Kupiłeś <tytuł> (<nr oferty>) od <sprzedawca>”      2018-2021, jedna pozycja
    (do 2019 bez numeru zamówienia i dostawy - uzupełniają je kolejne maile),
  * „Kupiłeś przedmioty od <sprzedawca>”                 2018-2020,
  * „Wybrałeś sposób dostawy i płatności do zakupów od”  2018-2020,
  * „Kupiłeś N przedmioty od <sprzedawca>”               2020-2021,
  * „Kupiłeś i zapłaciłeś: <tytuł> [+ N innych]”          2021-2024,
  * „Kupiłeś <tytuł> [+ N innych] od <sprzedawca>”       2022-2024 (płatność później),
  * „Wygrałeś licytację [przedmiotu] …”                  2017-2024,
  * płatności: „Sprzedający X otrzymał Twoją wpłatę”, „Sprzedający otrzymali
    Twoją wpłatę”, „Zapłaciłeś X zł za …”,
  * anulowania: „Twój zakup od X został anulowany”,
  * zwroty: „Odstąpiłeś od umowy”, „Zgłosiłeś zwrot towaru”, „Zwrot X zł za …”,
    „…, zwrot Twojej wpłaty od X”.
Pomijane: Allegro Smart! (abonament to nie zakup), maile o niedoręczeniu
(kopie innych maili), sprzedaż, oceny, reklamy.

Wynik w dane/gmail/, w formacie plików z dane/allegro_purchases/:
  items.csv       wszystkie pozycje (+ kolumna source = email),
  items_kept.csv  pozycje, które zostały (bez anulowanych i zwróconych),
  zakupy.csv      wersja do czytania (common.write_simple_csv).

Użycie:
    uv run parsuj_gmail.py               # parsuj i zapisz wynik
    uv run parsuj_gmail.py --porownaj    # + porównaj z danymi z API (okres wspólny)
    uv run parsuj_gmail.py plik.mbox
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import mailbox
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.header import decode_header, make_header
from email.message import Message
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parent))
import common  # noqa: E402  (../common.py: zakupy.csv)
from download_purchases import KEPT_FIELDS, kept_items  # noqa: E402

DATA_DIR = BASE_DIR / "dane"
MBOX = DATA_DIR / "gmail" / "allegro_gmail.mbox"
OUT_DIR = DATA_DIR / "gmail"
API_ITEMS = DATA_DIR / "allegro_purchases" / "items.csv"
NBP_CACHE = DATA_DIR / "allegro_raw" / "nbp_rates.json"  # ten sam co w download_purchases

ITEM_FIELDS = ["order_id", "date", "seller", "order_status", "order_total",
               "offer_id", "title", "quantity", "unit_price", "currency",
               "delivery_name", "delivery_cost",
               "returned_quantity", "return_reason", "return_status", "return_date",
               "refunded_quantity", "refund_amount", "refund_status", "url", "source"]


# --------------------------------------------------------------------------- #
# Mail -> linie tekstu
# --------------------------------------------------------------------------- #
OFFER_HREF = re.compile(r"/oferta/(?:[^/?#\"]*-)?(\d{6,})(?:[/?#]|$)")
ORDER_HREF = re.compile(r"/zakupy/kupione/([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})")


class _HtmlText(HTMLParser):
    """HTML -> tekst, każdy blok w osobnej linii. Linki do ofert i zamówień
    zostawiają znaczniki <<OFERTA nr>> i <<ZAM uuid>> (numer oferty bywa tylko
    w linku, a numer zamówienia tylko w adresie „Szczegóły zakupu”)."""
    BLOCK = {"br", "p", "div", "tr", "td", "th", "li", "h1", "h2", "h3", "h4", "table"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("style", "script", "head"):
            self.skip += 1
        if tag in self.BLOCK:
            self.out.append("\n")
        if tag == "a":
            href = dict(attrs).get("href") or ""
            if m := OFFER_HREF.search(href):
                self.out.append(f"\n<<OFERTA {m[1]}>>")
            elif m := ORDER_HREF.search(href):
                self.out.append(f"\n<<ZAM {m[1]}>>")

    def handle_endtag(self, tag):
        if tag in ("style", "script", "head"):
            self.skip -= 1
        if tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def text_parts(msg: Message):
    """Części tekstowe maila bez wchodzenia w załączone wiadomości (message/*)."""
    if msg.get_content_maintype() == "message":
        return
    if msg.is_multipart():
        for p in msg.get_payload():
            yield from text_parts(p)
    elif msg.get_content_maintype() == "text":
        yield msg


def mail_lines(msg: Message) -> list[str]:
    parts = list(text_parts(msg))
    html_parts = [p for p in parts if p.get_content_subtype() == "html"]
    part = (html_parts or parts or [None])[0]
    if part is None:
        return []
    raw = part.get_payload(decode=True) or b""
    try:  # stare maile: windows-1250, iso-8859-2, czasem nieznana nazwa kodowania
        s = raw.decode(part.get_content_charset() or "utf-8", errors="replace")
    except LookupError:
        s = raw.decode("utf-8", errors="replace")
    if part.get_content_subtype() == "html":
        p = _HtmlText()
        p.feed(s)
        s = "".join(p.out)
    # maile z 2008-2010 mają w Gmailu polskie znaki zamienione na znak zastępczy (U+FFFD),
    # zapisany jeszcze raz w złym kodowaniu („ďż˝”); „zďż˝” to „zł”
    s = s.replace("ďż˝", "\ufffd")
    s = re.sub(r"(\d) ?z\ufffd", r"\1 zł", s)
    lines = (" ".join(x.replace("‌", "").split()) for x in s.split("\n"))
    return [x for x in lines if x and x != "|"]


def subject_of(msg: Message) -> str:
    s = msg["subject"] or ""
    try:
        s = str(make_header(decode_header(s)))
    except Exception:
        pass
    return " ".join(s.split())


# --------------------------------------------------------------------------- #
# Liczby i daty
# --------------------------------------------------------------------------- #
PRICE = r"(-?\d[\d ]*,\d\d) zł"
PRICE_RE = re.compile(rf"^{PRICE}$")
UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
MONTHS = {m: i for i, m in enumerate(
    ["sty", "lut", "mar", "kwi", "maj", "cze", "lip", "sie", "wrz", "paź", "lis", "gru"], 1)}
PL_DATE_RE = re.compile(
    r"(\d{1,2})[ .](\d{2}|[a-ząćęłńóśźż]{3,}\.?)[ .](\d{4})(?:,? (\d{1,2}):(\d{2})(?::(\d{2}))?)?")


def money(s: str) -> float:
    return float(s.replace(" ", "").replace(",", "."))


def parse_pl_date(s: str) -> datetime | None:
    """'12 maja 2024, 19:05', '3 sty. 2020, 21:58:53', '08.11.2018' -> czas polski."""
    m = PL_DATE_RE.search(s)
    if not m:
        return None
    day, mon, year, hh, mm, ss = m.groups()
    month = int(mon) if mon.isdigit() else MONTHS.get(mon[:3])
    if not month:
        return None
    try:
        return datetime(int(year), month, int(day), int(hh or 0), int(mm or 0), int(ss or 0),
                        tzinfo=common.PL_TZ)
    except ValueError:
        return None


DATE_KEYS = re.compile(r"(?i)z dnia|data zakupu|data utworzenia|z zamówienia")


def body_date(lines: list[str]) -> datetime | None:
    """Data zakupu z treści („z dnia …”, „Data zakupu: …”) - także w kolejnej linii."""
    for i, line in enumerate(lines):
        if DATE_KEYS.search(line):
            for cand in (line[DATE_KEYS.search(line).end():], *lines[i + 1:i + 3]):
                if d := parse_pl_date(cand):
                    return d
    return None


def iso_utc(d: datetime) -> str:
    return d.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------- #
# Rodzaje maili
# --------------------------------------------------------------------------- #
KINDS = [  # (rodzaj, wzorzec tematu); kolejność ma znaczenie
    ("bounce", r"^(Delivery Status Notification|Failure Notice)"),
    ("smart", r"Allegro Smart"),
    ("cancel", r"^Twój zakup od .* anulowany"),
    ("purchase", r"^Kupiłeś "),
    ("purchase", r"^Wybrałeś sposób dostawy i płatności"),
    ("purchase", r"^Wygrałeś licytację"),
    ("purchase", r"^Wygrałeś aukcję"),                       # 2009-2012
    ("purchase", r"^Wybrałeś sposób zapłaty i dostawy"),     # 2010-2017
    ("purchase", r"^Formularz opcji dostawy"),               # 2009-2010
    ("payment", r"^Twoja wpłata została przekazana"),        # 2017-2018
    ("payment", r"^Płacę z Allegro\. Sprzedający"),          # 2010
    ("payment", r"^Zapłaciłeś [\d ,]+ zł za"),
    ("payment", r"^Sprzedający (\S+ otrzymał|otrzymali) Twoją wpłatę"),
    ("return", r"^Odstąpiłeś od umowy|^Zgłosiłeś zwrot towaru"),
    ("refund", r"^Zwrot [\d ,]+ zł za|zwrot Twojej wpłaty"),
    # 2008-2012: sprzedający zgłasza niesfinalizowaną transakcję (brak wpłaty albo zwrot)
    ("commission", r"o zwrot prowizji od serwisu"),
]


def kind_of(subject: str) -> str | None:
    for kind, rx in KINDS:
        if re.search(rx, subject):
            return kind
    return None


def subject_seller(subject: str) -> str | None:
    for rx in (r"^Sprzedający (\S+) otrzymał", r"^Twój zakup od (\S+) ",
               r"zwrot Twojej wpłaty od (\S+)$", r" od (\S+?)\.?$"):
        if m := re.search(rx, subject):
            return m[1]
    return None


# --------------------------------------------------------------------------- #
# Pozycje i bloki sprzedawców
# --------------------------------------------------------------------------- #
@dataclass
class Item:
    offer_id: str
    title: str
    quantity: int = 1
    unit_price: float | None = None
    value: float | None = None


@dataclass
class Block:
    """Część maila dotycząca jednego sprzedawcy (jednego zamówienia)."""
    seller: str | None
    order_id: str | None = None
    items: list[Item] = field(default_factory=list)
    delivery_name: str | None = None
    delivery_cost: float | None = None
    goods_total: float | None = None   # „Kwota za zakupy” (stare maile bez cen pozycji)


SELLER_LINE = re.compile(r"^(?:od|Sprzedający:?|Zwracający) (\S+)$")
ANCHOR_SKIP = re.compile(r"(?i)kupiłeś|wygrałeś|licytacj|zwrot|\[imię\]|dotyczy oferty")
QTY_UNIT_RE = re.compile(
    r"^(\d+) (?:z \d+ )?(?:szt\w*\.?|sztuk\w*|par\w*|komplet\w*|zestaw\w*|opak\w*|kpl\.?"
    r"|kg|m|op\.?|przedmiot\w*)$")
QTY_TIMES_RE = re.compile(rf"^(\d+) (?:szt\. )?[×x](?: {PRICE})?$")
PER_UNIT_RE = re.compile(rf"^za sztukę {PRICE}")
ANCHOR_ONLY_RE = re.compile(r"^(?:<<OFERTA \d+>>)?(?:\(?\d{6,}\)|\()?$")
DELIVERY_HEADERS = ("Sposób dostawy", "Metoda dostawy", "Dostawa", "Sposób wysyłki")
DELIVERY_COST_HEADERS = ("W tym koszt dostawy", "Koszt dostawy")
STOP_WORDS = re.compile(r"^(RAZEM|Razem|Kwota|Do zapłaty|DO ZWROTU|Powód|Wartość|Nr |Numer|"
                        r"Metoda|Data|Dane|Szczegół|Przejdź|Przewidywany|Masz|Pozdrawiamy|"
                        r"Przydatne|Śledź|Bądź|Trzymaj|Płatność|Czekasz|Sposób|Dostawa|"
                        r"Adres|Punkt|Wiadomoś|Twój zakup|Kupione|Zwracane|Produkty)")


def anchors(lines: list[str]) -> list[tuple[int, int, str, str]]:
    """Pozycje w tekście: (pierwsza linia, ostatnia linia, nr oferty, tytuł).
    Numer oferty jest w znaczniku linku albo w nawiasie na końcu linii;
    kolejne linie z tym samym numerem to jedna pozycja."""
    out: list[list] = []
    for i, line in enumerate(lines):
        if ANCHOR_SKIP.search(line):
            continue
        m = re.match(r"^<<OFERTA (\d+)>>(.*)$", line)
        offer, rest = (m[1], m[2].strip()) if m else (None, line)
        if rest == "(":  # „(” i numer w następnej linii
            continue
        m2 = re.search(r"\((\d{6,})\)$", rest) or (re.match(r"^(\d{6,})\)$", rest) if offer else None)
        if m2:
            offer = offer or m2[1]
            rest = rest[:m2.start()].strip()
        if offer is None:
            continue
        rest = re.sub(r"<<OFERTA \d+>>", "", rest).strip()
        # ten sam numer w kilku liniach blisko siebie (tytuł, cena, „(nr)”) to jedna pozycja
        if out and out[-1][2] == offer and i - out[-1][1] <= 4:
            out[-1][1] = i
            out[-1][3] = out[-1][3] or rest
            continue
        out.append([i, i, offer, rest])
    for a in out:
        if not a[3] and a[0] > 0:  # sam „(nr)” - tytuł w poprzedniej linii
            prev = re.sub(r"<<\w+ [^>]*>>", "", lines[a[0] - 1]).strip()
            if prev and not PRICE_RE.match(prev):
                a[3] = prev
    return [tuple(a) for a in out]


def read_item(lines: list[str], start: int, end: int) -> tuple[int, int | None, float | None, float | None]:
    """Ilość i ceny po tytule pozycji. Zwraca (indeks pierwszej niezużytej linii,
    ilość, cena jednostkowa, wartość pozycji). Cena przy „N sztuk” to wartość
    pozycji, a „N × X zł” podaje cenę jednostkową."""
    qty = unit = value = None
    want_unit = False
    j = start
    while j < end:
        line = lines[j]
        if ANCHOR_ONLY_RE.match(line):  # „(nr)” albo pusty link tej samej pozycji
            pass
        elif m := QTY_TIMES_RE.match(line):
            qty = int(m[1])
            if m[2]:
                unit = money(m[2])
            else:
                want_unit = True
        elif m := QTY_UNIT_RE.match(line):
            qty = int(m[1])
        elif m := PER_UNIT_RE.match(line):
            unit = money(m[1])
        elif m := PRICE_RE.match(line):
            if want_unit:
                unit, want_unit = money(m[1]), False
            elif value is None:
                value = money(m[1])
        elif re.match(rf"^z {PRICE}$", line) or line == "z pakietem":
            pass
        else:
            break
        j += 1
    return j, qty, unit, value


def read_delivery(lines: list[str], start: int, end: int) -> tuple[str | None, float | None]:
    """Sposób i koszt dostawy w bloku po ostatniej pozycji. Przy Allegro Smart!
    pierwsza kwota to koszt faktyczny (zwykle 0,00), a druga - cena bez pakietu."""
    for j in range(start, end):
        line = lines[j]
        if line in DELIVERY_COST_HEADERS:
            for k in range(j + 1, min(j + 3, end)):
                if m := PRICE_RE.match(lines[k]):
                    return None, money(m[1])
        if line in DELIVERY_HEADERS and j + 2 < end + 1:
            name = lines[j + 1] if j + 1 < end else None
            if name and PRICE_RE.match(name):  # „Dostawa” bez nazwy
                return None, money(PRICE_RE.match(name)[1])
            if j + 2 < end and (m := PRICE_RE.match(lines[j + 2])):
                return clean_delivery(name), money(m[1])
            continue
        if (j + 1 < end and not STOP_WORDS.match(line) and not line.startswith("<<")
                and not PRICE_RE.match(line) and (m := PRICE_RE.match(lines[j + 1]))
                and (j == start or re.search(r"(?i)allegro|inpost|paczk|kurier|poczt|przesyłk|list|odbiór|"
                              r"dpd|dhl|ups|gls|orlen|ruch|żabk|punkt|one ?box|fedex|pocztex",
                              line))):
            # linia tuż po ostatniej pozycji to dostawa, także punkt odbioru
            # o dowolnej nazwie (np. sklep z adresem); dalej - tylko znane nazwy
            return clean_delivery(line), money(m[1])
    return None, None


def clean_delivery(name: str | None) -> str | None:
    if not name:
        return None
    name = re.sub(r"<<\w+ [^>]*>>", "", name)
    return name.split(",")[0].removesuffix(" ze").strip() or None


def order_ids(lines: list[str]) -> list[str]:
    """Numery zamówień: znaczniki linków i linie po „Zamówienie” / „Numer zamówienia”."""
    found = []
    for i, line in enumerate(lines):
        for m in re.finditer(rf"<<ZAM ({UUID})>>", line):
            found.append(m[1])
        if m := re.match(rf"^(?:nr )?({UUID})$", line):
            prev = lines[i - 1] if i else ""
            if re.match(r"(?i)^(zamówienie|numer zamówienia)$", prev):
                found.append(m[1])
    return list(dict.fromkeys(found))


def split_blocks(lines: list[str], default_seller: str | None) -> list[Block]:
    """Dzieli mail na bloki sprzedawców („od X”, „Sprzedający X”) i czyta pozycje."""
    cuts = [(0, default_seller)]
    for i, line in enumerate(lines):
        if m := SELLER_LINE.match(line):
            cuts.append((i, m[1]))
    blocks = []
    for n, (start, seller) in enumerate(cuts):
        end = cuts[n + 1][0] if n + 1 < len(cuts) else len(lines)
        part = lines[start:end]
        b = Block(seller=seller or default_seller)
        anc = anchors(part)
        pos = 0
        for k, (a0, a1, offer, title) in enumerate(anc):
            # read_item kończy na pierwszej linii, która nie jest ilością ani ceną,
            # więc tytuł następnej pozycji (także bez znacznika linku) go zatrzyma
            nxt = anc[k + 1][0] if k + 1 < len(anc) else len(part)
            j, qty, unit, value = read_item(part, a0 + 1, nxt)
            qty = qty or 1
            if unit is None and value is not None:
                unit = round(value / qty, 2)
            if value is None and unit is not None:
                value = round(unit * qty, 2)
            pos = max(pos, j)
            prev = next((it for it in b.items if it.offer_id == offer), None)
            if prev is not None:  # pozycja powtórzona w mailu (np. drugi raz bez ceny)
                if prev.unit_price is None:
                    prev.quantity, prev.unit_price, prev.value = qty, unit, value
                continue
            b.items.append(Item(offer, title, qty, unit, value))
        if anc:
            b.delivery_name, b.delivery_cost = read_delivery(part, pos, len(part))
        ids = order_ids(part)
        b.order_id = ids[0] if ids else None
        blocks.append(b)
    # Pozycja bez ceny, która ma cenę w innym bloku, to powtórzenie z nagłówka
    # („kupiłeś <tytuł> (<nr>)” przed linią „od X”) - usuwamy ją.
    priced = {it.offer_id for b in blocks for it in b.items if it.unit_price is not None}
    for b in blocks:
        b.items = [it for it in b.items if it.unit_price is not None or it.offer_id not in priced]
    # blok przed pierwszym „od X” bywa pusty (nagłówek maila)
    useful = [b for b in blocks if b.items]
    if len(useful) == 1 and useful[0].order_id is None:
        ids = order_ids(lines)
        if len(ids) == 1:
            useful[0].order_id = ids[0]
    if len(useful) == 1 and useful[0].delivery_cost is None:
        _, cost = read_delivery(lines, 0, len(lines))
        useful[0].delivery_cost = cost
    return useful


def check_total(lines: list[str], b: Block, smart: list[float]) -> str | None:
    """Kontrola: suma pozycji (+ dostawa) ma się zgadzać z „RAZEM” z maila.
    Do RAZEM bywa doliczony abonament Allegro Smart! kupiony razem z zakupem
    („Zakup pakietu” - raz wliczony do RAZEM, raz nie - albo osobny mail o Smart!
    wysłany w tej samej chwili, `smart`)
    - to nie jest zakup, więc nie trafia do pozycji."""
    package = sum(money(m[1]) for i, x in enumerate(lines[:-1]) if x == "Zakup pakietu"
                  and (m := PRICE_RE.match(lines[i + 1])))
    for i, line in enumerate(lines[:-1]):
        if line in ("RAZEM", "RAZEM BEZ DOSTAWY") and (m := PRICE_RE.match(lines[i + 1])):
            total = sum(it.value or 0 for it in b.items)
            if line == "RAZEM":
                total += b.delivery_cost or 0
            diff = money(m[1]) - total
            if not any(abs(diff - x) < 0.005 for x in (0, package, *smart)):
                return f"suma pozycji i dostawy {total:.2f} zł, a w mailu RAZEM {m[1]} zł"
            return None
    return None


# --------------------------------------------------------------------------- #
# Stare szablony (2008-2018): inny układ, bez numerów zamówień
# --------------------------------------------------------------------------- #
# „Kupiłeś (przedmiot|parę|komplet) przez Kup Teraz - nr: N - <tytuł>” (2008-2017):
#     Nazwa / <tytuł> (numer: N) / Cena kup teraz / X zł za sztukę /
#     Liczba kupionych sztuk / 1 / Kwota za kupione przedmioty / X zł / …
#     Dane (kontaktowe) Sprzedającego <login> (ocena):
#   od 2017 bez ceny jednostkowej i liczby sztuk (tylko „Kwota za kupione przedmioty”).
# „Wygrałeś aukcję: N - <tytuł>” (2009-2012), „Wygrałeś licytację: N - <tytuł>” (2013-2017):
#     jak wyżej, cena w „Cena końcowa”.
# „Formularz opcji dostawy dla transakcji nr N” (2009-2010): Nazwa / <tytuł> (numer: N) /
#     … / Sposób dostawy / <nazwa>: X zł - bez ceny przedmiotu.
# „Wybrałeś sposób zapłaty i dostawy Twoich zakupów” (2011-2017) i „… w aukcji
#     Sprzedającego <login>” (2010-2011): bloki Sprzedający / <login> / Transakcja (Aukcja) /
#     <tytuł> (N)… / Kwota za zakupy / X zł / … / Sposób i koszt dostawy / <nazwa> / X zł.
#     Przy kilku pozycjach brak ich cen - biorą się z maili Kup Teraz albo z różnicy kwot.
# „Twoja wpłata została przekazana” (2017-2018): bloki jak wyżej, „Aukcje”, a po
#     „Kwota za zakupy / W tym koszt dostawy” dwie kwoty: razem z dostawą i sama dostawa.
# „Płacę z Allegro. Sprzedający otrzymał Twoją wpłatę” (2010): <tytuł> / (N) / Kwota: X zł.
OLD_SUBJECT_RE = re.compile(
    r"^(Kupiłeś (\w+ )?przez Kup Teraz|Wygrałeś aukcję|Wygrałeś licytację:|Formularz opcji dostawy|"
    r"Wybrałeś sposób zapłaty i dostawy|Twoja wpłata została przekazana|Płacę z Allegro)")
OLD_SELLER_RE = re.compile(r"Sprzedaj\S*cego (\S+) \(-?\d+\):")
OLD_OFFER_RE = re.compile(r"\(numer:? (\d{6,})\)")
OLD_PRICE_RE = re.compile(r"(-?\d[\d ]*[,.]\d\d) zł")


def old_price(s: str | None) -> float | None:
    m = OLD_PRICE_RE.search(s or "")
    return money(m[1]) if m else None


def after(lines: list[str], i: int, rx: str, span: int = 3) -> str | None:
    """Pierwsza linia pasująca do `rx` w `span` liniach po linii i."""
    return next((x for x in lines[i + 1:i + 1 + span] if re.search(rx, x)), None)


def old_item_block(lines: list[str], subject: str) -> list[Block]:
    """Kup Teraz, wygrana aukcja i formularz dostawy: jedna pozycja."""
    i = next((k for k, x in enumerate(lines) if x == "Nazwa"), None)
    if i is None:
        return []
    offer = title = None
    for k in range(i + 1, min(i + 4, len(lines))):
        if m := OLD_OFFER_RE.search(lines[k]):
            offer = m[1]
            title = lines[k][:m.start()].strip() or (lines[k - 1] if k - 1 > i else None)
            break
    m = re.search(r"nr:? ?(\d{6,})(?: - (.+))?", subject)
    offer = offer or (m[1] if m else None)
    if not offer:
        return []
    title = title or (m[2] if m and m[2] else None)
    qty = unit = value = None
    delivery_name = delivery_cost = None
    for k, x in enumerate(lines[:-1]):
        if x.startswith("Cena") and unit is None and re.search(r"(?i)kup teraz", x):
            unit = old_price(lines[k + 1])
        elif x.startswith("Liczba kupionych") or x.startswith("Liczba wygranych"):
            if re.fullmatch(r"\d+", lines[k + 1]):
                qty = int(lines[k + 1])
        elif x.startswith("Kwota za kupione") or x == "Cena końcowa":
            value = value if value is not None else old_price(lines[k + 1])
        elif x.startswith("Spos") and x.endswith("dostawy") and "zapłaty" not in x:
            # formularz: „List ekonomiczny: 6,00 zł”
            if m2 := re.match(r"^(.+?): (-?\d[\d ]*[,.]\d\d) zł$", lines[k + 1]):
                delivery_name, delivery_cost = m2[1], money(m2[2])
    qty = qty or 1
    if unit is None and value is not None:
        unit = round(value / qty, 2)
    if value is None and unit is not None:
        value = round(unit * qty, 2)
    seller = next((m3[1] for x in lines if (m3 := OLD_SELLER_RE.search(x))), None)
    b = Block(seller, items=[Item(offer, title or "", qty, unit, value)],
              delivery_name=delivery_name, delivery_cost=delivery_cost)
    return [b]


def old_seller_blocks(lines: list[str], subject: str) -> list[Block]:
    """Wybór dostawy i płatności (2010-2017), przekazanie wpłaty (2017-2018)."""
    blocks: list[Block] = []
    # „… w aukcji Sprzedającego <login>”, „Sprzedający <login> otrzymał…”: jeden sprzedawca
    m = re.search(r"Sprzedającego (\S+)$|^Sprzedający (\S+) otrzymał", subject)
    cur = Block(m[1] or m[2]) if m else None
    if cur:
        blocks.append(cur)
    items_mode = False
    for k, x in enumerate(lines):
        nxt = lines[k + 1] if k + 1 < len(lines) else ""
        if x == "Sprzedający" and nxt:
            cur = Block(nxt)
            blocks.append(cur)
            items_mode = False
        elif cur is None:
            continue
        elif x in ("Transakcja", "Transakcje", "Aukcja", "Aukcje"):
            items_mode = True
        elif items_mode and (m := re.search(r"\((\d{6,})\)$", x)):
            cur.items.append(Item(m[1], x[:m.start()].strip()))
        elif x == "Kwota za zakupy" or (x in ("Do zapłaty", "Kwota")
                                         and nxt.rstrip(":") == "W tym koszt dostawy"):
            # „Do zapłaty”/„Kwota” bez „W tym koszt dostawy” to suma razem z dostawą - pomijamy
            items_mode = False
            if nxt.rstrip(":") == "W tym koszt dostawy":  # wpłata: razem z dostawą i sama dostawa
                total, cost = old_price(after(lines, k + 1, "zł")), None
                prices = [old_price(y) for y in lines[k + 2:k + 4]]
                if len(prices) == 2 and None not in prices:
                    total, cost = prices
                    cur.delivery_cost = cost
                    cur.goods_total = round(total - cost, 2)
            else:
                cur.goods_total = old_price(after(lines, k, "zł"))
        elif x == "Sposób i koszt dostawy":
            items_mode = False
            cur.delivery_name = nxt or None
            cur.delivery_cost = old_price(after(lines, k + 1, "zł", 1))
        elif x in ("Karta płatności", "Metoda płatności", "Metoda Płatności", "Twoje dane:"):
            items_mode = False
    for b in blocks:
        if len(b.items) == 1 and b.goods_total is not None:
            it = b.items[0]
            it.value = it.unit_price = b.goods_total
    return [b for b in blocks if b.items]


def old_payment_block(lines: list[str]) -> list[Block]:
    """„Płacę z Allegro. Sprzedający otrzymał Twoją wpłatę” (2010)."""
    seller = next((m[1] for x in lines if (m := re.search(r"Sprzedającego (\S+?) w Płacę", x))), None)
    items = []
    for k, x in enumerate(lines):
        if m := re.fullmatch(r"\((\d{6,})\)", x):
            items.append(Item(m[1], lines[k - 1] if k else ""))
    return [Block(seller, items=items)] if items else []


def is_old(mail: "Mail") -> bool:
    """Stary układ maila. „Sprzedający X otrzymał Twoją wpłatę” ma ten sam temat od 2010
    do 2021, ale do 2018 pozycje są pod „Aukcja/Transakcja”, a kwoty pod „Do zapłaty”."""
    if OLD_SUBJECT_RE.match(mail.subject):
        return True
    return mail.subject.startswith("Sprzedający") and "Kupione oferty" not in mail.lines \
        and any(x in ("Do zapłaty", "Kwota") and y.rstrip(":") == "W tym koszt dostawy"
                for x, y in zip(mail.lines, mail.lines[1:]))


def old_blocks(mail: "Mail") -> list[Block]:
    s = mail.subject
    if s.startswith(("Wybrałeś sposób zapłaty", "Twoja wpłata została przekazana", "Sprzedający")):
        return old_seller_blocks(mail.lines, s)
    if s.startswith("Płacę z Allegro"):
        return old_payment_block(mail.lines)
    return old_item_block(mail.lines, s)


# --------------------------------------------------------------------------- #
# Obserwacje z maili i łączenie w zamówienia
# --------------------------------------------------------------------------- #
@dataclass
class Mail:
    kind: str
    subject: str
    date: datetime          # data wysłania maila
    lines: list[str]

    @property
    def label(self) -> str:
        return f"{self.date.astimezone(common.PL_TZ):%Y-%m-%d %H:%M} „{self.subject[:90]}”"


@dataclass
class Order:
    order_id: str | None
    seller: str | None
    date: datetime
    date_rank: int                      # 0 = data z maila o zakupie, 1 = z płatności
    items: dict[str, Item] = field(default_factory=dict)
    delivery_name: str | None = None
    delivery_cost: float | None = None
    paid: bool = False
    cancelled: bool = False
    returns: dict[str, dict] = field(default_factory=dict)
    mails: list[str] = field(default_factory=list)
    aliases: set[str] = field(default_factory=set)  # numery zamówień połączonych w to jedno
    goods_total: float | None = None    # „Kwota za zakupy” ze starych maili

    def key(self) -> str:
        if self.order_id:
            return self.order_id
        base = f"{self.seller}|{self.date.date()}|{','.join(sorted(self.items))}"
        return "email-" + hashlib.sha1(base.encode()).hexdigest()[:16]


PAID_HINTS = re.compile(r"(?i)zapłaciłeś|opłacone|otrzymali twoją wpłatę|otrzymał twoją wpłatę")


class Builder:
    def __init__(self, smart: list[tuple[datetime, float]]):
        self.smart = smart                 # płatności za Allegro Smart!: (data, kwota)
        self.orders: list[Order] = []
        self.problems: list[str] = []      # maile zakupowe, których nie udało się sparsować
        self.unmatched: list[str] = []     # anulowania/zwroty bez pasującego zamówienia

    # -- wyszukiwanie ------------------------------------------------------- #
    def by_id(self, oid: str | None) -> Order | None:
        return next((o for o in self.orders if oid and (o.order_id == oid or oid in o.aliases)),
                    None)

    def candidates(self, seller: str | None, offers: set[str], when: datetime,
                   oid: str | None, before: timedelta, after: timedelta) -> list[Order]:
        """Zamówienia tego sprzedawcy z tą samą ofertą, z daty [when-after, when+before]
        i bez sprzecznego numeru zamówienia."""
        out = []
        for o in self.orders:
            if seller and o.seller and o.seller.lower() != seller.lower():
                continue
            if not offers & o.items.keys():
                continue
            if oid and o.order_id and o.order_id != oid:
                continue
            if not (when - after <= o.date <= when + before):
                continue
            out.append(o)
        return sorted(out, key=lambda o: abs((o.date - when).total_seconds()))

    # -- zakupy i płatności ------------------------------------------------- #
    def add_purchase(self, mail: Mail) -> None:
        seller = subject_seller(mail.subject)
        old = is_old(mail)
        blocks = old_blocks(mail) if old else split_blocks(mail.lines, seller)
        if not blocks:
            self.problems.append(f"{mail.label}: nie znaleziono pozycji")
            return
        # w starych mailach data zakupu to data maila (w treści bywają inne daty,
        # np. w wiadomości od sprzedającego)
        when = mail.date if old else (body_date(mail.lines) or mail.date)
        rank = 0 if mail.kind == "purchase" else 1
        consolidating = rank == 1 or mail.subject.startswith(
            ("Wybrałeś sposób dostawy", "Wybrałeś sposób zapłaty", "Formularz opcji dostawy"))
        paid = mail.kind == "payment" or bool(PAID_HINTS.search(mail.subject)) \
            or any(PAID_HINTS.search(x) for x in mail.lines[:12])
        smart = [x for d, x in self.smart if abs((d - mail.date).total_seconds()) < 900]
        for i, x in enumerate(mail.lines[:-1] if not old else []):  # „Kwota za zakupy” = suma
            if x == "Kwota za zakupy" and (m := PRICE_RE.match(mail.lines[i + 1])):
                total = sum(it.value or 0 for b in blocks for it in b.items)
                if abs(total - money(m[1])) > 0.005:
                    self.problems.append(f"{mail.label}: suma pozycji {total:.2f} zł, "
                                         f"a w mailu „Kwota za zakupy” {m[1]} zł")
                break
        if len(blocks) == 1 and (msg := check_total(mail.lines, blocks[0], smart)):
            self.problems.append(f"{mail.label}: {msg}")
        for b in blocks:
            if not old and any(it.unit_price is None for it in b.items):
                self.problems.append(f"{mail.label}: brak ceny pozycji "
                                     f"{[it.offer_id for it in b.items if it.unit_price is None]}")
            offers = {it.offer_id for it in b.items}
            found = self.by_id(b.order_id)
            matches = [found] if found else []
            if consolidating:
                # Allegro łączy nieopłacone zakupy u jednego sprzedawcy (np. Kup Teraz
                # i wygraną licytację) w jedno zamówienie z nowym numerem przy wyborze
                # dostawy albo przy płatności - stare numery zostają jako aliasy.
                matches += [o for o in self.candidates(b.seller, offers, when, None,
                                                       before=timedelta(days=2),
                                                       after=timedelta(days=30))
                            if (not o.paid or (old and o.order_id is None)) and o not in matches]
                # (stare maile: wygrane licytacje bywają oznaczone jako opłacone,
                #  a nie mają numeru zamówienia, z którym mogłyby się kłócić)
            if not matches:
                matches = self.candidates(b.seller, offers, when, b.order_id,
                                          before=timedelta(days=2), after=timedelta(days=60))
                if rank == 1:  # płatność: najpierw zamówienia jeszcze nieopłacone
                    matches.sort(key=lambda o: o.paid)
                # np. „Kupiłeś <tytuł>” (bez numeru) + „Wybrałeś sposób dostawy” (z numerem)
                matches = matches[:1] + [o for o in matches[1:]
                                         if o.order_id is None or matches[0].order_id is None]
            if matches:
                o = matches[0]
                for other in matches[1:]:
                    self.merge(o, other)
                if b.order_id and o.order_id != b.order_id:
                    if o.order_id:
                        o.aliases.add(o.order_id)
                    o.order_id = b.order_id  # najnowszy numer - ten widać w „Moich zakupach”
            else:
                o = Order(b.order_id, b.seller, when, rank)
                self.orders.append(o)
            self.update(o, b, when, rank, paid, mail)

    def merge(self, into: Order, other: Order) -> None:
        into.aliases |= other.aliases | ({other.order_id} if other.order_id else set())
        into.order_id = into.order_id or other.order_id
        into.aliases.discard(into.order_id)
        for k, it in other.items.items():
            into.items.setdefault(k, it)
        if other.date_rank < into.date_rank or (other.date_rank == into.date_rank
                                                and other.date < into.date):
            into.date, into.date_rank = other.date, other.date_rank
        into.delivery_name = into.delivery_name or other.delivery_name
        if into.delivery_cost is None:
            into.delivery_cost = other.delivery_cost
        into.paid |= other.paid
        into.mails += other.mails
        self.orders.remove(other)

    def update(self, o: Order, b: Block, when: datetime, rank: int, paid: bool,
               mail: Mail) -> None:
        o.order_id = o.order_id or b.order_id
        o.seller = o.seller or b.seller
        if rank < o.date_rank:
            o.date, o.date_rank = when, rank
        for it in b.items:
            cur = o.items.get(it.offer_id)
            if cur is None or (rank == 0 and cur.unit_price is None and it.unit_price is not None):
                o.items[it.offer_id] = it
            elif not cur.title and it.title:
                cur.title = it.title
        if b.delivery_name and not o.delivery_name:
            o.delivery_name = b.delivery_name
        if b.goods_total is not None:
            o.goods_total = b.goods_total
        if b.delivery_cost is not None and (o.delivery_cost is None or rank == 1):
            # płatność podaje koszt dostawy faktycznie zapłacony (także po licytacji)
            o.delivery_cost = b.delivery_cost
        o.paid |= paid
        o.mails.append(mail.label)

    # -- anulowania i zwroty ------------------------------------------------ #
    def add_commission(self, mail: Mail) -> None:
        """„Sprzedający wystąpił o zwrot prowizji od serwisu (oferta nr N)”: kupujący nie
        zapłacił (zakup się nie odbył) albo odesłał przedmiot (zwrot)."""
        m = re.search(r"nr (\d{6,})", mail.subject)
        seller = next((m2[1] for x in mail.lines if (m2 := re.match(r"^Sprzedaj\S*cy: (\S+)$", x))), None)
        o = self.find_for(mail, None, seller, {m[1]} if m else set())
        if o is None or m[1] not in o.items:
            self.unmatched.append(f"{mail.label}: brak zamówienia dla zwrotu prowizji")
            return
        reason = next((x for x in mail.lines if re.search(r"(?i)nie uiścił|odesłan|odes\S*an", x)), "")
        if re.search(r"(?i)nie uiścił", reason):
            o.cancelled = True
        else:
            it = o.items[m[1]]
            o.returns.setdefault(m[1], {}).update(
                returned_quantity=it.quantity, return_reason=reason or None,
                return_status="zwrot (zgłoszony przez sprzedającego)", return_date=iso_utc(mail.date))
        o.mails.append(mail.label)

    def find_for(self, mail: Mail, oid: str | None, seller: str | None,
                 offers: set[str]) -> Order | None:
        o = self.by_id(oid)
        if o is None and offers:
            when = body_date(mail.lines) or mail.date
            c = self.candidates(seller, offers, when, oid, before=timedelta(days=3),
                                after=timedelta(days=200))
            if not c:  # data zakupu z treści bywa niedokładna - szukaj przed mailem
                c = self.candidates(seller, offers, mail.date, oid,
                                    before=timedelta(0), after=timedelta(days=200))
            o = c[0] if c else None
        return o

    def add_cancel(self, mail: Mail) -> None:
        ids = order_ids(mail.lines)
        offers = {a[2] for a in anchors(mail.lines)}
        o = self.find_for(mail, ids[0] if ids else None, subject_seller(mail.subject), offers)
        if o is None:
            self.unmatched.append(f"{mail.label}: brak zamówienia do anulowania")
            return
        o.cancelled = True
        o.mails.append(mail.label)

    def add_return(self, mail: Mail) -> None:
        refund = mail.kind == "refund"
        seller = subject_seller(mail.subject) if "od" in mail.subject else None
        for line in mail.lines:
            if m := re.match(r"^(?:Sprzedający:?|Zwracający) (\S+)$", line):
                seller = m[1]
            elif m := re.search(r"(?:sprzedającego|sprzedającemu|Sprzedający) (\S+?)[,.]?(?: |$)", line):
                seller = seller or m[1]
        blocks = split_blocks(mail.lines, seller)
        items = [it for b in blocks for it in b.items]
        ids = order_ids(mail.lines)
        if not items:
            self.unmatched.append(f"{mail.label}: brak pozycji w mailu o zwrocie")
            return
        o = self.find_for(mail, ids[0] if ids else None, seller, {it.offer_id for it in items})
        if o is None:
            self.unmatched.append(f"{mail.label}: brak zamówienia dla zwrotu")
            return
        reason = next((x.split(":", 1)[1].strip() for x in mail.lines
                       if x.startswith("Powód:")), None)
        status = "zwrot pieniędzy" if refund else "zgłoszony zwrot"
        nr = re.search(r"Zwrot nr: (\S+)", mail.subject)
        for it in items:
            if it.offer_id not in o.items:
                self.unmatched.append(f"{mail.label}: oferta {it.offer_id} spoza zamówienia")
                continue
            r = o.returns.setdefault(it.offer_id, {})
            if refund:
                r["refunded_quantity"] = r.get("refunded_quantity", 0) + it.quantity
                r["refund_amount"] = round(r.get("refund_amount", 0) + (it.value or 0), 2)
                r["refund_status"] = status
            else:
                r["returned_quantity"] = r.get("returned_quantity", 0) + it.quantity
                r["return_reason"] = reason or r.get("return_reason")
                r["return_status"] = status + (f" {nr[1]}" if nr else "")
                r["return_date"] = iso_utc(mail.date)
        o.mails.append(mail.label)


# --------------------------------------------------------------------------- #
# tytuły ofert z tematów innych maili (licytacje, oferty) - dla starych maili
# o wyborze dostawy, które podają sam numer oferty
SUBJECT_TITLE_RE = re.compile(
    r"(?:Potwierdzenie złożenia oferty (\d{6,}), |(?:nr|aukcj\w+):? ?(\d{6,}) (?:\(\w+\) )?- )(.+)$")


def read_mails(path: Path) -> tuple[list[Mail], Counter, dict[str, str]]:
    mails, skipped, seen = [], Counter(), set()
    titles: dict[str, str] = {}
    for msg in mailbox.mbox(str(path), create=False):
        subject = subject_of(msg)
        if m := SUBJECT_TITLE_RE.search(subject):
            titles.setdefault(m[1] or m[2], m[3].strip())
        kind = kind_of(subject)
        if kind in (None, "bounce") or (kind == "smart" and "Potwierdzenie zakupu" not in subject):
            skipped[kind or "inne"] += 1
            continue
        try:
            date = parsedate_to_datetime(msg["date"])
        except Exception:
            skipped["bez daty"] += 1
            continue
        if (subject, date) in seen:  # ten sam mail dwa razy w eksporcie
            skipped["duplikat"] += 1
            continue
        seen.add((subject, date))
        mails.append(Mail(kind, subject, date, mail_lines(msg)))
    mails.sort(key=lambda m: m.date)
    return mails, skipped, titles


def smart_payments(mails: list[Mail]) -> list[tuple[datetime, float]]:
    """Kwoty z „Potwierdzenie zakupu Allegro Smart!” - tylko do kontroli sum."""
    out = []
    for m in mails:
        for i, x in enumerate(m.lines[:-1]):
            if x == "Kwota płatności" and (a := re.match(r"^(\d+[.,]\d\d) PLN$", m.lines[i + 1])):
                out.append((m.date, money(a[1])))
    return out


def fill_old_gaps(b: Builder, titles: dict[str, str]) -> None:
    """Stare maile: brakujące tytuły z tematów innych maili, brakujące ceny z „Kwoty za
    zakupy” (gdy brakuje jednej ceny - różnica; kilku - po równo, z ostrzeżeniem)."""
    for o in b.orders:
        for it in o.items.values():
            if not it.title:
                it.title = titles.get(it.offer_id, "")
        missing = [it for it in o.items.values() if it.unit_price is None]
        if not missing or o.goods_total is None:
            continue
        rest = round(o.goods_total - sum(it.value or 0 for it in o.items.values()), 2)
        if rest <= 0:
            continue
        for it in missing:
            it.value = round(rest / len(missing), 2)
            it.unit_price = round(it.value / it.quantity, 2)
        if len(missing) > 1:
            b.problems.append(f"{o.date.astimezone(common.PL_TZ):%Y-%m-%d} {o.seller}: ceny "
                              f"{len(missing)} pozycji oszacowane po równo z „Kwoty za zakupy”")


def build(mails: list[Mail], titles: dict[str, str] | None = None) -> Builder:
    b = Builder(smart_payments([m for m in mails if m.kind == "smart"]))
    for m in mails:  # najpierw wszystkie zakupy i płatności, potem anulowania i zwroty
        if m.kind in ("purchase", "payment"):
            b.add_purchase(m)
    for m in mails:
        if m.kind == "cancel":
            b.add_cancel(m)
        elif m.kind in ("return", "refund"):
            b.add_return(m)
        elif m.kind == "commission":
            b.add_commission(m)
    fill_old_gaps(b, titles or {})
    for o in b.orders:  # pozycje, których ceny nie dało się ustalić
        if bad := [it.offer_id for it in o.items.values() if it.unit_price is None]:
            b.problems.append(f"{o.date.astimezone(common.PL_TZ):%Y-%m-%d} {o.seller}: "
                              f"brak ceny pozycji {bad}")
    return b


def fmt(v: float | None) -> str:
    return "" if v is None else f"{v:.2f}"


def to_rows(orders: list[Order]) -> list[dict]:
    rows = []
    for o in orders:
        total = sum(it.value or 0 for it in o.items.values()) + (o.delivery_cost or 0)
        returned = sum(1 for k in o.items if o.returns.get(k))
        status = ("ORDER_CANCELLED" if o.cancelled else
                  "RETURNED" if returned and returned == len(o.items) else
                  "PARTIALLY_RETURNED" if returned else
                  "PAID" if o.paid else "BOUGHT")
        for it in o.items.values():
            r = o.returns.get(it.offer_id, {})
            rows.append({
                "order_id": o.key(), "date": iso_utc(o.date), "seller": o.seller,
                "order_status": status, "order_total": f"{total:.2f}",
                "offer_id": it.offer_id, "title": it.title, "quantity": it.quantity,
                "unit_price": fmt(it.unit_price), "currency": "PLN",
                "delivery_name": o.delivery_name, "delivery_cost": fmt(o.delivery_cost),
                "returned_quantity": r.get("returned_quantity"),
                "return_reason": r.get("return_reason"),
                "return_status": r.get("return_status"), "return_date": r.get("return_date"),
                "refunded_quantity": r.get("refunded_quantity"),
                "refund_amount": fmt(r.get("refund_amount")),
                "refund_status": r.get("refund_status"),
                "url": f"https://allegro.pl/oferta/{it.offer_id}", "source": "email",
            })
    rows.sort(key=lambda r: (r["date"], r["order_id"]), reverse=True)
    return rows


def write_outputs(rows: list[dict], out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "items.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ITEM_FIELDS)
        w.writeheader()
        w.writerows(rows)
    kept = [k | {"source": "email"} for k in kept_items(rows)]
    with open(out_dir / "items_kept.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=KEPT_FIELDS + ["source"])
        w.writeheader()
        w.writerows(kept)
    costs = {r["order_id"]: float(r["delivery_cost"] or 0) for r in rows}
    common.write_simple_csv(common.add_delivery(kept, costs), out_dir / "zakupy.csv",
                            NBP_CACHE, "allegro")
    return kept


# --------------------------------------------------------------------------- #
# Porównanie z danymi z API (okres, w którym są oba źródła)
# --------------------------------------------------------------------------- #
def compare(rows: list[dict], api_path: Path) -> None:
    api = list(csv.DictReader(open(api_path, encoding="utf-8")))
    if not api:
        print("Brak danych z API do porównania.")
        return
    start = min(r["date"] for r in api)
    mail_rows = [r for r in rows if r["date"] >= start[:10]]
    end = max((r["date"] for r in mail_rows), default=start)[:10] + "T23:59:59Z"
    api_rows = [r for r in api if r["date"] <= end]
    by_api = {(r["order_id"], r["offer_id"]): r for r in api_rows}
    by_mail = {(r["order_id"], r["offer_id"]): r for r in mail_rows}
    print(f"\nPorównanie z API, {start[:10]} - {end[:10]}: pozycji w API {len(by_api)}, "
          f"w mailach {len(by_mail)}")
    same, diffs = 0, []
    for key in sorted(by_api.keys() | by_mail.keys(), key=lambda k: (by_api.get(k) or by_mail[k])["date"]):
        a, m = by_api.get(key), by_mail.get(key)
        ref = a or m
        tag = f"{ref['date'][:10]} {ref['title'][:45]!r}"
        if a is None:
            diffs.append(f"  tylko w mailach: {tag} ({m['order_status']})")
            continue
        if m is None:
            diffs.append(f"  tylko w API:     {tag} ({a['order_status']})")
            continue
        d = []
        if a["date"][:10] != m["date"][:10]:
            d.append(f"data {a['date'][:16]} / {m['date'][:16]}")
        if common.normalize_name(a["title"]) != common.normalize_name(m["title"]):
            d.append(f"tytuł {m['title'][:40]!r}")
        if int(a["quantity"]) != int(m["quantity"]):
            d.append(f"ilość {a['quantity']} / {m['quantity']}")
        if abs(float(a["unit_price"] or 0) - float(m["unit_price"] or 0)) > 0.005:
            d.append(f"cena {a['unit_price']} / {m['unit_price']}")
        if abs(float(a["delivery_cost"] or 0) - float(m["delivery_cost"] or 0)) > 0.005:
            d.append(f"dostawa {a['delivery_cost']} / {m['delivery_cost']}")
        a_ret = bool(a["returned_quantity"] or a["refund_amount"])
        m_ret = bool(m["returned_quantity"] or m["refund_amount"])
        if a_ret != m_ret or (a["order_status"] == "ORDER_CANCELLED") != (m["order_status"] == "ORDER_CANCELLED"):
            d.append(f"status {a['order_status']} zwrot={a_ret} / {m['order_status']} zwrot={m_ret}")
        if d:
            diffs.append(f"  różnica: {tag}: " + "; ".join(d) + "  (API / mail)")
        else:
            same += 1
    print(f"Zgodnych pozycji: {same}, różnic: {len(diffs)}")
    for x in diffs:
        print(x)


# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mbox", nargs="?", type=Path, default=MBOX,
                        help=f"plik .mbox (domyślnie {MBOX.relative_to(BASE_DIR)})")
    parser.add_argument("-o", "--out", type=Path, default=OUT_DIR, help="katalog wyniku")
    parser.add_argument("--porownaj", action="store_true",
                        help="porównaj z dane/allegro_purchases/items.csv w okresie wspólnym")
    args = parser.parse_args()

    if not args.mbox.exists():
        sys.exit(f"Brak pliku {args.mbox} - najpierw uruchom anonimizuj_gmail.py.")
    mails, skipped, titles = read_mails(args.mbox)
    skipped["smart"] += sum(m.kind == "smart" for m in mails)
    print(f"Maili o zakupach, płatnościach, anulowaniach i zwrotach: "
          f"{sum(m.kind != 'smart' for m in mails)} "
          f"({', '.join(f'{k} {v}' for k, v in Counter(m.kind for m in mails if m.kind != 'smart').items())}); "
          f"pominięte: {', '.join(f'{k} {v}' for k, v in skipped.most_common())}")
    b = build(mails, titles)
    rows = to_rows(b.orders)
    kept = write_outputs(rows, args.out)
    years = Counter(r["date"][:4] for r in rows)
    print(f"Zamówień: {len(b.orders)}, pozycji: {len(rows)}, zatrzymanych: {len(kept)} -> {args.out}/")
    print("Pozycje w latach: " + ", ".join(f"{y}: {n}" for y, n in sorted(years.items())))
    if b.problems:
        print(f"\nMaile wyglądające na zakupy, których nie udało się w pełni sparsować ({len(b.problems)}):")
        for p in b.problems:
            print("  " + p)
    if b.unmatched:
        print(f"\nAnulowania i zwroty bez pasującego zamówienia ({len(b.unmatched)}):")
        for p in b.unmatched:
            print("  " + p)
    if args.porownaj:
        compare(rows, API_ITEMS)


if __name__ == "__main__":
    main()

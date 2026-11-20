#!/usr/bin/env python3
"""Anonimizuje eksport maili od Allegro z Gmaila (Google Takeout, plik .mbox).

Z każdego maila usuwa dane osobowe i wstawia w ich miejsce znaczniki:
  imię -> [imię], nazwisko -> [nazwisko], adresy email -> [email],
  telefon -> [telefon], ulica z numerem -> [ulica], kod pocztowy -> [kod pocztowy],
  miasto -> [miasto], login Allegro -> [login], numer konta -> [konto],
  inne podane frazy -> [ukryte].
Treść sekcji adresowych (dane odbiorcy przesyłki, dane do faktury, punkt odbioru,
adres paczkomatu, dane kupujących od Ciebie) jest zastępowana przez [ukryte] w całości,
bo bywają w niej dane, których skrypt nie zna (np. imię innego odbiorcy paczki).
Imię, nazwisko, ulica i miasto są rozpoznawane także w odmianie (Kowalskiego,
Warszawie) i bez polskich znaków (Lodz). Z linków usuwane są parametry
(?token=...), bo bywają w nich jednorazowe tokeny logowania.

Zostają tylko części tekstowe (text/plain, text/html) i nagłówki Date, From,
Subject, Message-ID. Załączniki, obrazki i osadzone wiadomości (message/*) są usuwane
(np. faktury PDF z adresem nie dałyby się zanonimizować). Zawiadomienia o niedoręczeniu
(Delivery Status Notification, Failure Notice) są pomijane w całości: to kopie innych
maili z nieanonimizowanymi nagłówkami (adresy, IP).

Twoje dane są pobierane z pytań (bez echa na ekranie). Z --zapisz-dane trafiają
do systemowego pęku kluczy (GNOME Keyring / KWallet), a nie do pliku, i kolejne
uruchomienia biorą je stamtąd bez pytań. Skrypt nigdy nie wypisuje tych wartości.
Imię, nazwisko i email skrypt sam proponuje na podstawie nagłówków To/Delivered-To.
Na końcu sprawdza, czy w wyniku nie zostały żadne fragmenty danych, i wypisuje
same liczby (bez treści), więc wynik można bezpiecznie komuś pokazać.

  uv run anonimizuj_gmail.py --zapisz-dane       # pytania + zapis w pęku kluczy
  uv run anonimizuj_gmail.py                     # dane z pęku kluczy (albo pytania)
  uv run anonimizuj_gmail.py --zapomnij-dane     # usuń dane z pęku kluczy
  uv run anonimizuj_gmail.py plik.mbox
  uv run anonimizuj_gmail.py --pokaz-resztki     # pokaż kontekst pozostałości
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import html
import json
import mailbox
import quopri
import re
import shutil
import sys
import zipfile
from collections import Counter
from email import policy
from email.generator import BytesGenerator
from email.header import decode_header, make_header
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import formataddr, getaddresses, parseaddr
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402  (../common.py: dostęp do pęku kluczy)

KEYRING_SERVICE = "receipt_parsing-anonimizacja"
KEYRING_KEY = "dane_osobowe"
FIELDS = ("imie", "nazwisko", "email", "telefon", "ulica", "kod", "miasto", "login", "ukryj")
RAW_DIR = HERE / "gmail_surowe"            # surowy eksport: tylko lokalnie, nigdy w git
OUT_FILE = HERE / "dane" / "gmail" / "allegro_gmail.mbox"

KEEP_HEADERS = ("Date", "From", "Subject", "Message-ID")
OUT_POLICY = policy.default.clone(linesep="\n")

FOLD_GROUPS = ("aą", "cć", "eę", "lł", "nń", "oó", "sś", "zźż")
FOLD = {c: g[0] for g in FOLD_GROUPS for c in g}
VOWELS = "aeiouyąęó"


def fold(s: str) -> str:
    """Małe litery bez polskich znaków - do porównań."""
    return "".join(FOLD.get(c, c) for c in s.lower())


def flex(s: str, exact: bool = False) -> str:
    """Wzorzec regex dla tekstu, odporny na brak polskich znaków i różne odstępy.
    exact=True: kropki i myślniki muszą być dokładnie takie (loginy)."""
    out = []
    for ch in s:
        group = next((g for g in FOLD_GROUPS if ch.lower() in g), None)
        if group:
            out.append(f"[{group}]")
        elif ch.isspace():
            out.append(r"\s+")
        elif exact and not ch.isalnum():
            out.append(re.escape(ch))
        elif ch == "-":
            out.append(r"\s*-\s*")
        elif ch == ".":
            out.append(r"\.?\s*")
        else:
            out.append(re.escape(ch))
    return "".join(out)


def stem(s: str) -> str:
    """Rdzeń do odmiany: Kowalski -> Kowalsk (pasuje Kowalskiego, Kowalska)."""
    s = " ".join(s.split())
    if len(s) >= 4 and s[-1].lower() in VOWELS:
        return s[:-1]
    return s


def word_re(s: str, inflect: bool, exact: bool = False) -> str:
    inflect = inflect and len(s.strip()) >= 3  # inicjałów nie odmieniamy
    core = flex(stem(s) if inflect else " ".join(s.split()), exact)
    return r"(?<!\w)" + core + (r"\w{0,4}" if inflect else "") + r"(?!\w)"


def digits_re(digits: str) -> str:
    return r"(?<!\d)" + r"[\s-]?".join(digits) + r"(?!\d)"


# --- dane osobowe -----------------------------------------------------------

class Secrets:
    def __init__(self):
        self.first: str | None = None
        self.last: str | None = None
        self.emails: list[str] = []
        self.phone: str | None = None
        self.street: str | None = None
        self.postal: str | None = None
        self.city: str | None = None
        self.logins: list[str] = []
        self.extra: list[str] = []

    def probes(self) -> dict[str, list[str]]:
        """Fragmenty do sprawdzenia, czy coś nie zostało (porównanie po fold())."""
        p: dict[str, list[str]] = {}
        for label, val in (("imię", self.first), ("nazwisko", self.last),
                           ("ulica", self.street), ("miasto", self.city)):
            if val:
                p[label] = [fold(stem(val))]
        p["email"] = [fold(e.split("@")[0]) for e in self.emails if len(e.split("@")[0]) >= 4]
        p["login"] = [fold(x) for x in self.logins if len(x) >= 4]
        p["ukryte"] = [fold(x) for x in self.extra]
        return {k: v for k, v in p.items() if v}

    def digit_probes(self) -> dict[str, re.Pattern]:
        """Telefon i kod pocztowy: te same cyfry z dowolnymi separatorami,
        ale nie jako fragment dłuższej liczby."""
        p = {}
        if self.phone:
            p["telefon"] = re.compile(r"(?<!\d)" + r"\W{0,2}".join(self.phone) + r"(?!\d)")
        if self.postal:
            p["kod pocztowy"] = re.compile(r"(?<!\d)" + r"\W{0,2}".join(self.postal) + r"(?!\d)")
        return p


# "=" w części lokalnej: adresy zwrotne/przekierowań (bounce+login=gmail.com@...)
EMAIL_RE = r"[\w.+\-=]+(?:@|%40)[\w\-]+(?:\.[\w\-]+)+"
URL_QUERY_RE = r"""(https?://[^\s"'<>?#]+)[?#][^\s"'<>]*"""
PHONE_RE = (r"(?<![\d+])(?:\+48[\s-]?)?(?:\d{3}[\s-]\d{3}[\s-]\d{3}"
            r"|\d{2}[\s-]\d{3}[\s-]\d{2}[\s-]\d{2})(?!\d)")
PHONE_AFTER_TEL_RE = r"(?i)(\btel(?:efon)?\w*\.?\s*:?\s*)(?:\+?48)?\d{9}(?!\d)"
PHONE_COMPACT_RE = r"(?<![\w+])\+48\d{9}(?!\d)"  # +48XXXXXXXXX bez spacji
# numer konta (NRB/IBAN): 26 cyfr, zwykle w grupach po 4, np. przy zwrocie wpłaty
ACCOUNT_RE = r"(?<![\w])(?:PL\s?)?\d{2}(?:[\s-]?\d{4}){6}(?!\d)"
HOUSE_NO = (r"(?:\s+\d+[a-zA-Z]?(?:\s*/\s*\d+[a-zA-Z]?)?"
            r"(?:\s*,?\s*(?:m|lok|mieszk)\.?\s*\d+[a-zA-Z]?)?(?!\w))?")


class Redactor:
    def __init__(self, s: Secrets):
        self.counts: Counter[str] = Counter()
        rules: list[tuple[str, str, str]] = [
            (URL_QUERY_RE, r"\1", "parametry linków"),
            (EMAIL_RE, "[email]", "email"),
            (PHONE_AFTER_TEL_RE, r"\1[telefon]", "telefon"),
            (PHONE_RE, "[telefon]", "telefon"),
            (PHONE_COMPACT_RE, "[telefon]", "telefon"),
            (ACCOUNT_RE, "[konto]", "numer konta"),
        ]
        if s.phone:
            rules.append((r"(?:\+?\s*48[\s-]?)?" + digits_re(s.phone), "[telefon]", "telefon"))
        if s.street:
            rules.append((word_re(s.street, True) + HOUSE_NO, "[ulica]", "ulica"))
        if s.postal:
            postal = (r"(?<!\d)" + r"\s?".join(s.postal[:2]) + r"\s*-?\s*"
                      + r"\s?".join(s.postal[2:]) + r"(?!\d)")
            rules.append((postal, "[kod pocztowy]", "kod pocztowy"))
        if s.city:
            rules.append((word_re(s.city, True), "[miasto]", "miasto"))
        # dłuższe frazy najpierw
        for login in sorted(s.logins, key=len, reverse=True):
            # także z cyframi na końcu (login1, login2023)
            rules.append((word_re(login, False, exact=True).removesuffix(r"(?!\w)") + r"\d{0,4}(?!\w)",
                          "[login]", "login"))
        for phrase in sorted(s.extra, key=len, reverse=True):
            rules.append((word_re(phrase, False), "[ukryte]", "ukryte"))
        # sklejone bez spacji, np. „(JanKowalski)”, „jan.kowalski” poza adresem email
        if s.first and s.last and len(s.first) >= 3 and len(s.last) >= 3:
            for a, b in ((s.first, s.last), (s.last, s.first)):
                rules.append((flex(stem(a)) + r"\w{0,4}[\s._-]?" + flex(stem(b)) + r"\w{0,4}",
                              "[imię] [nazwisko]", "imię i nazwisko"))
        if s.last:
            rules.append((word_re(s.last, True), "[nazwisko]", "nazwisko"))
        if s.first:
            rules.append((word_re(s.first, True), "[imię]", "imię"))
            if len(s.first) >= 3:  # imię doklejone do poprzedniego słowa, tuż przed nazwiskiem
                rules.append((flex(s.first) + r"\w{0,4}(?=\W{0,3}\[nazwisko\])", "[imię]", "imię"))
        if s.city and len(s.city) >= 3:
            # miasto doklejone do numeru domu („5Warszawa”) albo w dłuższej odmianie
            rules.append((r"(?<![^\W\d_])" + flex(stem(s.city)) + r"\w{0,6}(?!\w)", "[miasto]", "miasto"))
            rules.append((r"(?<=\[kod pocztowy\]\s)" + flex(stem(s.city)) + r"\w*", "[miasto]", "miasto"))
        for login in sorted(s.logins, key=len, reverse=True):
            if len(login) >= 5:  # login doklejony do powitania („witajlogin”)
                rules.append((r"(?<=witaj)" + flex(login, exact=True) + r"\w{0,4}", "[login]", "login"))
        # resztka loginu lub imienia doklejona przed znacznikiem: „witaj xyz[imię] [nazwisko]”
        rules.append((r"(?<=witaj )[\w.-]+(?=\[imię\])", "[login]", "login"))
        flags = re.IGNORECASE
        self.rules = [(re.compile(p, flags), r, label) for p, r, label in rules]

    def text(self, s: str) -> str:
        s = decode_safe_entities(decode_stray_qp(decode_encoded_words(s)))
        s = mask_sections(s, self.counts)
        for rx, repl, label in self.rules:
            s, n = rx.subn(repl, s)
            if n:
                self.counts[label] += n
        return s


# --- sekcje z danymi adresowymi ----------------------------------------------
# Dane, których skrypt nie zna (imię innego odbiorcy paczki, dane do faktury,
# adres paczkomatu, dane kupujących od Ciebie), Allegro podaje w stałych sekcjach.
# Ukrywamy całą treść takiej sekcji, od nagłówka do nagłówka następnej sekcji.
SECTION_START_RE = re.compile(
    r"(?i)^(dane odbiorcy( przesyłki)?|dane do faktury|adres punktu odbioru|punkt odbioru"
    r"|adres dostawy|adres do wysyłki|dane kupującego\b.*|odbiorca|odbiór w punkcie|kupujący"
    r"|wiadomość od kupującego|.{0,40}\bna adres)\W*$")
SECTION_END_RE = re.compile(
    r"(?i)^(numer telefonu( odbiorcy)?|adres punktu odbioru|dane odbiorcy( przesyłki)?"
    r"|dane sprzedając\w*|dane do faktury|dane kupującego\b.*|przydatne informacje"
    r"|przewidywany czas dostawy|kod odbioru|przewoźnik i numer przesyłki"
    r"|twoja wiadomość dla sprzedającego|wiadomości dla sprzedających|metoda płatności"
    r"|numer zamówienia|zamówienie|sposób dostawy|razem|kupione .*|masz pytania.*|pozdrawiamy"
    r"|od kogo|tytuł wpłaty"
    # stare szablony (2008-2018): nagłówki kolejnych części maila - sekcja adresowa
    # nie może przejść na blok następnego sprzedawcy
    r"|sprzedający|transakcj[ae]|aukcj[ae]|kwota.*|karta płatności|sposób i koszt dostawy"
    r"|twoje dane|dane transakcji|razem do zapłaty.*|wiadomość dla sprzedającego"
    r"|dane (kontaktowe )?sprzedaj\S*.*|poniżej znajdziesz.*|zapłać .*|płać wygodniej.*"
    r"|faktura vat|data wypełnienia|płacący|odbiorca|metoda płatności)\W*$")
SECTION_MAX_NODES = 14  # zabezpieczenie: sekcja adresowa nigdy nie jest dłuższa
# „Paczkomat InPost, Polna 5” -> „Paczkomat InPost, [ukryte]”, a kilka węzłów
# dalej opis miejsca („Przy budynku…”)
PICKUP_INLINE_RE = re.compile(
    r"(?i)^((?:allegro )?(?:paczkomat|punkt|one box|one punkt|orlen|automat)[^,]{0,30}),\s*(\S.*)?$")
PICKUP_HINT_RE = re.compile(
    r"(?i)^(przy|obok|naprzeciw|wejście|stacja|sklep|budynek|w budynku|teren|na terenie"
    r"|parking|wewnątrz)\b")
POSTAL_RE = re.compile(r"(?<![\w-])\d{2}-\d{3}(?![\w-])")  # adres punktu w kolejnym węźle
NODE_SPLIT_RE = re.compile(r"(<[^>]*>|\n)")
# nowsze szablony oznaczają adres atrybutem, np. data-cy="generalDelivery.address.street"
ADDRESS_TAG_RE = re.compile(r"""(?i)<[^>]*\bdata-cy\s*=\s*["'][^"']*address""")


def mask_sections(s: str, counts: Counter | None = None) -> str:
    """Ukrywa treść sekcji adresowych. Działa na HTML i na zwykłym tekście:
    węzłem jest tekst między znacznikami HTML albo jedna linia."""
    parts = NODE_SPLIT_RE.split(s)
    left = 0        # ile węzłów sekcji jeszcze ukryć
    hint_left = 0   # w ilu węzłach po paczkomacie szukać opisu miejsca
    hidden = 0
    prev_node = ""
    mask_next = False  # następny węzeł to adres (po znaczniku z data-cy=…address…
    #                    albo po „Paczkomat InPost,” z adresem w osobnym znaczniku)
    for i in range(0, len(parts), 2):  # parzyste indeksy: tekst, nieparzyste: separatory
        if i and ADDRESS_TAG_RE.match(parts[i - 1]):
            mask_next = True
        node = parts[i].strip(" \t\r\xa0|")
        if not node:
            continue
        if mask_next:
            mask_next = False
            parts[i] = "[ukryte]"
            hint_left = 6
            hidden += 1
            continue
        if left and SECTION_END_RE.match(node):
            left = 0
        if SECTION_START_RE.match(node) and not (
                node.lower() == "kupujący" and prev_node.lower().startswith("koszt przesyłki")):
            # „Koszt przesyłki pokrywa / Kupujący” (stare maile) to nie sekcja z danymi
            left = SECTION_MAX_NODES
            prev_node = node
            continue
        prev_node = node
        if left:
            parts[i] = "[ukryte]"
            left -= 1
            hidden += 1
            continue
        m = PICKUP_INLINE_RE.match(node)
        if m:
            if m.group(2):
                parts[i] = m.group(1) + ", [ukryte]"
                hidden += 1
            else:
                mask_next = True
            hint_left = 6
            continue
        if hint_left:
            hint_left -= 1
            if PICKUP_HINT_RE.match(node) or POSTAL_RE.search(node):
                parts[i] = "[ukryte]"  # adres i opis miejsca bywają w osobnych węzłach
                hidden += 1
    if counts is not None and hidden:
        counts["sekcje adresowe"] += hidden
    return mask_addresses(parts, counts)


# Adresy poza sekcjami, np. w wiadomościach od kupujących albo w starszych szablonach:
# wiersz z kodem pocztowym („00-950 Miasto” albo „Ulica 5, 00-950 Miasto”), wiersz
# z ulicą nad nim i imię z nazwiskiem nad ulicą (poza danymi sprzedającego).
POSTAL_LINE_RE = re.compile(r"(?:^|,\s*)\d{2}-\d{3}(?:\s+\S.*)?$")
STREET_LINE_RE = re.compile(r"^(?:(?:ul|al|os|pl)\.\s*)?\S.{0,50}\s\d+[a-zA-Z]?(?:\s*/\s*\d+[a-zA-Z]?)?"
                            r"(?:\s*(?:m|lok)\.?\s*\d+)?,?$")
PERSON_LINE_RE = re.compile(r"^[A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]+(?:[ -][A-ZĄĆĘŁŃÓŚŹŻ][\wąćęłńóśźż-]+){1,2}$")
SELLER_SECTION_RE = re.compile(r"(?i)^dane sprzedając|sprzedający\b")
QUOTE_RE = re.compile(r"^(?:\s|>|&gt;|\|)*(?:>|&gt;)\s*")
KEEP_ADDRESS_RE = re.compile(r"60-166|61-569|Grunwaldzk|Wierzbięcice|KRS")  # stopka Allegro


def mask_addresses(parts: list[str], counts: Counter | None = None) -> str:
    # cytaty w odpowiedziach („> > ul. …”): dopasowujemy tekst bez znaków cytowania
    nodes = [i for i in range(0, len(parts), 2) if QUOTE_RE.sub("", parts[i]).strip(" \t\r\xa0|")]
    text = {i: QUOTE_RE.sub("", parts[i]).strip(" \t\r\xa0|") for i in nodes}

    def hide(i: int) -> None:
        q = QUOTE_RE.match(parts[i])
        parts[i] = (q[0] if q else "") + "[ukryte]"

    hidden = 0
    for k, i in enumerate(nodes):
        node = text[i]
        if not POSTAL_LINE_RE.search(node) or not POSTAL_RE.search(node) \
                or KEEP_ADDRESS_RE.search(node) or len(node) > 80:
            continue
        hide(i)
        hidden += 1
        street = k > 0 and STREET_LINE_RE.match(text[nodes[k - 1]]) \
            and not POSTAL_RE.search(text[nodes[k - 1]])
        if street:
            hide(nodes[k - 1])
            hidden += 1
        # imię i nazwisko nad adresem, chyba że to dane sprzedającego (firma, publiczne)
        p = k - (2 if street else 1)
        seller = any(SELLER_SECTION_RE.search(text[nodes[j]]) for j in range(max(0, p - 4), p))
        if p >= 0 and not seller and PERSON_LINE_RE.match(text[nodes[p]]):
            hide(nodes[p])
            hidden += 1
    if counts is not None and hidden:
        counts["adresy"] += hidden
    return "".join(parts)


ENCODED_WORD_RE = re.compile(r"=\?[\w-]+\?[QqBb]\?[^?\s]*\?=")
QP_HINT_RE = re.compile(r"=\r?\n|=[0-9A-F]{2}")


def decode_encoded_words(s: str) -> str:
    """Nagłówki zakodowane wg RFC 2047 (=?utf-8?q?...?=) w treści, np. w cytowanych mailach."""
    def rep(m):
        try:
            return str(make_header(decode_header(m.group(0))))
        except Exception:
            return m.group(0)
    return ENCODED_WORD_RE.sub(rep, s)


def decode_stray_qp(s: str) -> str:
    """Tekst nadal zakodowany quoted-printable (=3D, =C5=82, łamanie '=' na końcu linii),
    choć mail tego nie deklaruje, np. cytowane lub przekazane wiadomości. Bez dekodowania
    dane osobowe są rozerwane i reguły ich nie widzą."""
    if len(QP_HINT_RE.findall(s)) < 3:
        return s
    raw = quopri.decodestring(s.encode("utf-8"))
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("iso-8859-2") if s.isascii() else s


ENTITY_RE = re.compile(r"&(#\d+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);")


def decode_safe_entities(s: str) -> str:
    """&#322; -> ł, &nbsp; -> spacja nierozdzielająca itd., żeby dane zapisane
    encjami HTML też zostały znalezione. Znaki składni HTML (<>&"') zostają encjami."""
    def rep(m):
        ch = html.unescape(m.group(0))
        return ch if len(ch) == 1 and ch not in "<>&\"'" else m.group(0)
    return ENTITY_RE.sub(rep, s)


# --- maile -------------------------------------------------------------------

def read_mbox(path: Path):
    box = mailbox.mbox(str(path), factory=lambda f: BytesParser(policy=policy.default).parse(f),
                       create=False)
    for key in box.iterkeys():
        yield box[key]


def header_str(msg: EmailMessage, name: str) -> str:
    try:
        return str(msg.get(name, "") or "")
    except Exception:  # uszkodzony nagłówek
        return str(msg.get_all(name, [""])[0])


def detect_identity(path: Path) -> tuple[str | None, str | None, list[str], int]:
    names: Counter[str] = Counter()
    addrs: Counter[str] = Counter()
    n = 0
    for msg in read_mbox(path):
        n += 1
        for h in ("Delivered-To", "X-Original-To"):
            for _, a in getaddresses([header_str(msg, h)]):
                if a:
                    addrs[a.lower()] += 3
        for name, a in getaddresses([header_str(msg, "To")]):
            if a and "allegro" not in a.lower():
                addrs[a.lower()] += 1
            if name and "@" not in name and len(name.split()) >= 2:
                names[" ".join(name.split())] += 1
    first = last = None
    if names:
        parts = [w.strip(".,") for w in names.most_common(1)[0][0].split()]
        # inicjał ("Jan K.") to nie nazwisko - pasowałby do każdego słowa na tę literę
        first = parts[0] if len(parts[0]) >= 3 else None
        last = parts[-1] if len(parts[-1]) >= 3 else None
    top = addrs.most_common(1)[0][1] if addrs else 0
    emails = [a for a, c in addrs.items() if c >= max(2, top // 10)]
    return first, last, emails, n


def mask(s: str) -> str:
    if "@" in s:
        local, domain = s.split("@", 1)
        return local[:1] + "*" * (len(local) - 1) + "@" + domain
    return s[:1] + "*" * (len(s) - 1)


def ask(label: str, detected: str | None = None) -> str | None:
    if detected:
        hint = f" [wykryto: {mask(detected)}; Enter = przyjmij, '-' = pomiń]"
    else:
        hint = " [Enter = pomiń]"
    val = getpass.getpass(f"{label}{hint}: ").strip()
    if val == "-":
        return None
    return val or detected


def split_list(s: str | None) -> list[str]:
    return [x.strip() for x in (s or "").split(",") if x.strip()]


def only_digits(s: str | None) -> str | None:
    d = re.sub(r"\D", "", s or "")
    if len(d) == 11 and d.startswith("48"):
        d = d[2:]
    return d or None


def keep_part(part: EmailMessage) -> bool:
    # message/rfc822, message/delivery-status: osadzone wiadomości mają własne,
    # nieanonimizowane nagłówki (adresaci, temat z imieniem, adresy IP)
    if part.get_content_maintype() == "message":
        return False
    if part.is_multipart():
        return True
    if part.get_content_maintype() != "text" or part.get_content_subtype() not in ("plain", "html"):
        return False
    return part.get_content_disposition() != "attachment"


def prune(msg: EmailMessage) -> None:
    """Usuwa z drzewa MIME wszystko poza tekstem."""
    if not msg.is_multipart():
        return
    kept = [p for p in msg.get_payload() if keep_part(p)]
    for p in kept:
        prune(p)
    msg.set_payload(kept)


BOUNCE_SUBJECT_RE = re.compile(
    r"(?i)^(delivery status notification|failure notice|undeliver|mail delivery|"
    r"returned mail|niedostarcz|nie dostarczono)")


def is_bounce(msg: EmailMessage) -> bool:
    """Zawiadomienie o niedoręczeniu (np. przekazania maila na nieistniejący adres).
    To tylko kopia maila, który i tak jest w eksporcie, plus adresy z serwerów pocztowych."""
    return (msg.get_content_type() == "multipart/report"
            or bool(BOUNCE_SUBJECT_RE.match(header_str(msg, "Subject").strip())))


def part_text(part: EmailMessage) -> str:
    try:
        return part.get_content()
    except Exception:
        raw = part.get_payload(decode=True) or b""
        try:
            return raw.decode(part.get_content_charset() or "utf-8", errors="replace")
        except LookupError:  # nieznana nazwa kodowania w starych mailach
            return raw.decode("utf-8", errors="replace")


def redact_message(msg: EmailMessage, r: Redactor) -> tuple[EmailMessage, list[tuple[str, str]]]:
    """Zwraca zanonimizowaną kopię i jej teksty [(nagłówek lub typ części, tekst)]
    do sprawdzenia pozostałości."""
    texts = []
    out = EmailMessage(policy=OUT_POLICY)
    for h in KEEP_HEADERS:
        val = header_str(msg, h)
        if not val:
            continue
        # błędne bajty w nagłówku (surrogateescape) -> znak zastępczy, inaczej zapis pada
        val = val.encode("utf-8", "surrogateescape").decode("utf-8", "replace")
        if h == "From":
            name, addr = parseaddr(val)
            if "allegro" not in addr.lower():
                addr = "ukryty@example.invalid"
            val = formataddr((r.text(name), addr))
        elif h == "Subject":
            # spacje nierozdzielające i długie ciągi spacji psują zawijanie nagłówka
            # w bibliotece email (UnicodeEncodeError przy zapisie)
            val = " ".join(r.text(val).split())
            # resztki rozbitych słów RFC 2047 (np. „PODR=?utf-8?q?...?=”) parser nagłówków
            # dekodowałby ponownie do błędnych bajtów
            val = val.replace("=?", "=")
        elif h == "Message-ID":
            # identyfikator bywa zbudowany z adresu odbiorcy - zostaje tylko skrót
            val = "<" + hashlib.sha256(val.strip().encode()).hexdigest()[:32] + "@anon>"
        out[h] = val
        texts.append((h, val))

    if not keep_part(msg) and not msg.is_multipart():
        out.set_content("[treść nietekstowa usunięta]\n")
        return out, texts

    prune(msg)
    for part in msg.walk():
        if part.is_multipart():
            continue
        new = r.text(part_text(part))
        texts.append((part.get_content_type(), new))
        part.set_content(new, subtype=part.get_content_subtype(), charset="utf-8",
                         cte="quoted-printable")
    # przenieś strukturę MIME do nowej wiadomości (bez reszty nagłówków)
    out["MIME-Version"] = "1.0"
    out["Content-Type"] = str(msg["Content-Type"])
    if msg["Content-Transfer-Encoding"]:
        out["Content-Transfer-Encoding"] = str(msg["Content-Transfer-Encoding"])
    out.set_payload(msg.get_payload())
    return out, texts


def leftovers(segments: list[tuple[str, str]], probes: dict[str, list[str]],
              digit_probes: dict[str, re.Pattern]):
    """Znalezione pozostałości: [(etykieta, miejsce, tekst po fold(), początek, koniec)]."""
    hits = []
    for where, text in segments:
        folded = fold(text)  # ta sama długość co text
        for label, vals in probes.items():
            for v in vals:
                i = folded.find(v)
                if i >= 0:
                    hits.append((label, where, folded, i, i + len(v)))
        for label, rx in digit_probes.items():
            m = rx.search(folded)
            if m:
                hits.append((label, where, folded, m.start(), m.end()))
    return hits


SAFE_WORDS = {"http", "https", "www", "allegro", "allegromail", "pl", "com", "net", "mailto",
              "gmail", "href", "src", "img", "alt", "title", "span", "div", "td", "tr", "br", "p",
              "a", "b", "strong", "style", "class", "id", "user", "uzytkownik", "login", "email",
              "mail", "nick", "kupujacy", "sprzedajacy", "adres", "dostawy", "dla", "pan", "pani",
              "witaj", "czesc", "dzien", "dobry", "ul", "tel", "telefon", "kod", "anon"}


def shape(folded: str, start: int, end: int, width: int = 30) -> str:
    """Kształt otoczenia pozostałości bez treści: litery -> a, cyfry -> 9.
    Zostają tylko znaczniki [..], interpunkcja i słowa techniczne z SAFE_WORDS."""
    def mask_run(t: str) -> str:
        out = []
        for tok in re.findall(r"\[[^\]\s]{1,16}\]|[^\W\d_]+|\d+|.", t, re.S):
            if tok.startswith("[") and tok.endswith("]") and len(tok) > 2:
                out.append(tok)
            elif tok.isalpha():
                out.append(tok if tok in SAFE_WORDS else "a" * min(len(tok), 3))
            elif tok.isdigit():
                out.append("9")
            else:
                out.append({"\n": "⏎", "\r": "", "\t": " "}.get(tok, tok))
        return "".join(out)
    return (mask_run(folded[max(0, start - width):start]) + "«X»"
            + mask_run(folded[end:end + width]))


# --- pęk kluczy --------------------------------------------------------------

def load_stored() -> dict | None:
    kr = common._keyring()
    raw = kr.get_password(KEYRING_SERVICE, KEYRING_KEY) if kr else None
    return json.loads(raw) if raw else None


def save_stored(vals: dict) -> None:
    kr = common._keyring()
    if kr is None:
        print("Brak systemowego pęku kluczy - dane nie zostały zapisane.", file=sys.stderr)
        return
    kr.set_password(KEYRING_SERVICE, KEYRING_KEY,
                    json.dumps({k: v for k, v in vals.items() if v}, ensure_ascii=False))
    print(f"Zapisano w pęku kluczy (usługa '{KEYRING_SERVICE}').")


def forget_stored() -> None:
    kr = common._keyring()
    try:
        if kr:
            kr.delete_password(KEYRING_SERVICE, KEYRING_KEY)
        print("Usunięto dane z pęku kluczy.")
    except Exception:
        print("W pęku kluczy nie było zapisanych danych.")


def ask_all(first: str | None, last: str | None, emails: list[str]) -> dict:
    return {
        "imie": ask("Imię", first),
        "nazwisko": ask("Nazwisko", last),
        "email": ask("Twoje adresy email, po przecinku", ", ".join(emails) or None),
        "telefon": ask("Telefon"),
        "ulica": ask("Ulica, bez numeru i bez 'ul.' (np. Jana Pawła II)"),
        "kod": ask("Kod pocztowy"),
        "miasto": ask("Miasto"),
        "login": ask("Login Allegro (może być kilka, po przecinku)"),
        "ukryj": ask("Inne frazy do ukrycia, po przecinku (np. drugi adres)"),
    }


def mbox_from_zips(zips: list[Path]) -> Path:
    """Wypakowuje pliki .mbox z archiwów Takeout do gmail_surowe/ (katalog poza
    wszystkimi repozytoriami). Takeout dzieli duże eksporty na kilka archiwów
    (…-1-001.zip, …-1-002.zip), a etykieta może dać kilka plików .mbox: wtedy
    są sklejane w jeden plik."""
    RAW_DIR.mkdir(exist_ok=True)
    out = RAW_DIR / (zips[0].stem + ".mbox")
    members = 0
    with open(out, "wb") as f:
        for z in zips:
            with zipfile.ZipFile(z) as zf:
                for name in zf.namelist():
                    if name.lower().endswith(".mbox"):
                        with zf.open(name) as src:
                            shutil.copyfileobj(src, f, 1 << 20)
                        f.write(b"\n")
                        members += 1
    if not members:
        sys.exit("W archiwum nie ma pliku .mbox (Takeout/Poczta/*.mbox).")
    out.chmod(0o600)
    print(f"Wypakowano {members} plik(ów) .mbox z {len(zips)} archiwum(ów) do "
          f"{out.relative_to(HERE)}. Po anonimizacji usuń archiwa .zip i katalog {RAW_DIR.name}/.")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mbox", nargs="*", type=Path,
                    help=f"plik .mbox albo archiwum (archiwa) .zip z Takeout "
                         f"(domyślnie najnowszy .mbox w {RAW_DIR.name}/)")
    ap.add_argument("-o", "--out", type=Path, default=OUT_FILE)
    ap.add_argument("--pokaz-resztki", action="store_true",
                    help="wypisz kontekst znalezionych pozostałości (zawiera Twoje dane!)")
    ap.add_argument("--diagnoza", action="store_true",
                    help="pokaż kształt otoczenia pozostałości bez Twoich danych (można komuś wkleić)")
    ap.add_argument("--zapisz-dane", action="store_true",
                    help="zapytaj o dane i zapisz je w pęku kluczy (nadpisuje poprzednie)")
    ap.add_argument("--zapomnij-dane", action="store_true", help="usuń dane z pęku kluczy i zakończ")
    ap.add_argument("--bez-pytan", action="store_true",
                    help="nie pytaj, użyj tylko wykrytych danych i podanych opcji")
    for opt in FIELDS:
        ap.add_argument(f"--{opt}", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.zapomnij_dane:
        forget_stored()
        return 0

    if args.mbox and all(p.suffix.lower() == ".zip" for p in args.mbox):
        src = mbox_from_zips(args.mbox)
    elif len(args.mbox) == 1:
        src = args.mbox[0]
    elif args.mbox:
        print("Podaj jeden plik .mbox albo same archiwa .zip.", file=sys.stderr)
        return 1
    else:
        found = sorted(RAW_DIR.glob("**/*.mbox"), key=lambda p: p.stat().st_mtime)
        if not found:
            print(f"Brak pliku .mbox w {RAW_DIR}/ - podaj ścieżkę.", file=sys.stderr)
            return 1
        src = found[-1]
    print(f"Plik: {src.name}")

    first, last, emails, n = detect_identity(src)
    print(f"Maili: {n}")

    stored = None if args.zapisz_dane else load_stored()
    if stored is not None:
        print("Dane z pęku kluczy:", ", ".join(k for k in FIELDS if stored.get(k)) or "brak")
        vals = stored
    elif args.bez_pytan:
        vals = {"imie": first, "nazwisko": last, "email": ", ".join(emails) or None}
    else:
        vals = ask_all(first, last, emails)
        if args.zapisz_dane:
            save_stored(vals)
    for k in FIELDS:  # opcje z linii poleceń mają pierwszeństwo
        if getattr(args, k):
            vals[k] = getattr(args, k)

    s = Secrets()
    s.first = vals.get("imie")
    s.last = vals.get("nazwisko")
    s.emails = split_list(vals.get("email"))
    s.phone = only_digits(vals.get("telefon"))
    s.street = vals.get("ulica")
    s.postal = only_digits(vals.get("kod"))
    s.city = vals.get("miasto")
    s.logins = split_list(vals.get("login"))
    s.logins += [e.split("@")[0] for e in s.emails if len(e.split("@")[0]) >= 5]
    s.extra = split_list(vals.get("ukryj"))
    if s.postal and len(s.postal) != 5:
        print("Kod pocztowy powinien mieć 5 cyfr - pomijam.", file=sys.stderr)
        s.postal = None

    r = Redactor(s)
    probes = s.probes()
    digit_probes = s.digit_probes()
    left: Counter[str] = Counter()
    shapes: Counter[tuple[str, str, str]] = Counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".mbox.part")
    written = bounces = 0
    years: Counter[str] = Counter()
    with open(tmp, "wb") as f:
        gen = BytesGenerator(f, mangle_from_=True, policy=OUT_POLICY)
        for i, msg in enumerate(read_mbox(src), 1):
            if is_bounce(msg):
                bounces += 1
                continue
            out, segments = redact_message(msg, r)
            m = re.search(r"\b(19|20)\d\d\b", header_str(msg, "Date"))
            years[m[0] if m else "bez daty"] += 1
            hits = leftovers(segments, probes, digit_probes)
            for label in {h[0] for h in hits}:
                left[label] += 1
            for label, where, folded, a, b in hits:
                if args.pokaz_resztki:
                    print(f"  mail {i}, {label}, {where}: …{folded[max(0, a - 40):b + 40]!r}…")
                if args.diagnoza:
                    shapes[(label, where, shape(folded, a, b))] += 1
            f.write(b"From MAILER-DAEMON Thu Jan  1 00:00:00 1970\n")
            gen.flatten(out)
            f.write(b"\n")
            written += 1
    tmp.replace(args.out)
    args.out.chmod(0o600)

    print(f"\nZapisano {written} maili: {args.out.relative_to(HERE) if args.out.is_relative_to(HERE) else args.out}")
    if bounces:
        print(f"Pominięto {bounces} zawiadomień o niedoręczeniu (kopie innych maili).")
    print("W latach: " + ", ".join(f"{y}: {c}" for y, c in sorted(years.items())))
    print("Podmiany:", ", ".join(f"{k} {v}" for k, v in r.counts.most_common()) or "brak")
    if left:
        print("UWAGA - maile, w których zostały fragmenty danych (porównanie bez wielkości liter"
              " i polskich znaków, także wewnątrz innych słów, więc mogą być fałszywe alarmy):")
        for k, v in left.most_common():
            print(f"  {k}: {v}")
        if args.diagnoza:
            print("\nDiagnoza (bez Twoich danych: «X» = pozostałość, a = litery, 9 = cyfry):")
            for label in left:
                rows = [(k, c) for k, c in shapes.items() if k[0] == label]
                rows.sort(key=lambda kc: -kc[1])
                print(f"  {label}: {len(rows)} różnych kształtów")
                for (_, where, sh), c in rows[:8]:
                    print(f"    {c:5d}× {where}: {sh!r}")
        else:
            print("Kształt otoczenia bez Twoich danych: --diagnoza;"
                  " pełny kontekst (z danymi, tylko na ekran): --pokaz-resztki")
        return 2
    print("Sprawdzenie: w wyniku nie zostały żadne fragmenty podanych danych.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

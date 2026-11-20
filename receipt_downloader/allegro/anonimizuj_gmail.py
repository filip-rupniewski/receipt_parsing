#!/usr/bin/env python3
"""Anonimizuje eksport maili od Allegro z Gmaila (Google Takeout, plik .mbox).

Z każdego maila usuwa dane osobowe i wstawia w ich miejsce znaczniki:
  imię -> [imię], nazwisko -> [nazwisko], adresy email -> [email],
  telefon -> [telefon], ulica z numerem -> [ulica], kod pocztowy -> [kod pocztowy],
  miasto -> [miasto], login Allegro -> [login], inne podane frazy -> [ukryte].
Imię, nazwisko, ulica i miasto są rozpoznawane także w odmianie (Kowalskiego,
Warszawie) i bez polskich znaków (Lodz). Z linków usuwane są parametry
(?token=...), bo bywają w nich jednorazowe tokeny logowania.

Zostają tylko części tekstowe (text/plain, text/html) i nagłówki Date, From,
Subject, Message-ID. Załączniki i obrazki są usuwane (np. faktury PDF
z adresem nie dałyby się zanonimizować).

Twoje dane są pobierane z pytań (bez echa na ekranie) i nigdzie nie zapisywane.
Imię, nazwisko i email skrypt sam proponuje na podstawie nagłówków To/Delivered-To.
Na końcu sprawdza, czy w wyniku nie zostały żadne fragmenty danych, i wypisuje
same liczby (bez treści), więc wynik można bezpiecznie komuś pokazać.

  uv run anonimizuj_gmail.py                     # najnowszy .mbox z gmail_surowe/
  uv run anonimizuj_gmail.py plik.mbox
  uv run anonimizuj_gmail.py --pokaz-resztki     # pokaż kontekst pozostałości
"""
from __future__ import annotations

import argparse
import getpass
import html
import mailbox
import re
import sys
from collections import Counter
from email import policy
from email.generator import BytesGenerator
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import formataddr, getaddresses, parseaddr
from pathlib import Path

HERE = Path(__file__).resolve().parent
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
        if self.phone:
            p["telefon (cyfry)"] = [self.phone]
        if self.postal:
            p["kod pocztowy (cyfry)"] = [self.postal]
        return {k: v for k, v in p.items() if v}


EMAIL_RE = r"[\w.+\-]+(?:@|%40)[\w\-]+(?:\.[\w\-]+)+"
URL_QUERY_RE = r"""(https?://[^\s"'<>?#]+)[?#][^\s"'<>]*"""
PHONE_RE = (r"(?<![\d+])(?:\+48[\s-]?)?(?:\d{3}[\s-]\d{3}[\s-]\d{3}"
            r"|\d{2}[\s-]\d{3}[\s-]\d{2}[\s-]\d{2})(?!\d)")
PHONE_AFTER_TEL_RE = r"(?i)(\btel(?:efon)?\w*\.?\s*:?\s*)(?:\+?48)?\d{9}(?!\d)"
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
            rules.append((word_re(login, False, exact=True), "[login]", "login"))
        for phrase in sorted(s.extra, key=len, reverse=True):
            rules.append((word_re(phrase, False), "[ukryte]", "ukryte"))
        if s.last:
            rules.append((word_re(s.last, True), "[nazwisko]", "nazwisko"))
        if s.first:
            rules.append((word_re(s.first, True), "[imię]", "imię"))
        flags = re.IGNORECASE
        self.rules = [(re.compile(p, flags), r, label) for p, r, label in rules]

    def text(self, s: str) -> str:
        s = decode_safe_entities(s)
        for rx, repl, label in self.rules:
            s, n = rx.subn(repl, s)
            if n:
                self.counts[label] += n
        return s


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
        parts = names.most_common(1)[0][0].split()
        first, last = parts[0], parts[-1]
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


def part_text(part: EmailMessage) -> str:
    try:
        return part.get_content()
    except Exception:
        raw = part.get_payload(decode=True) or b""
        return raw.decode(part.get_content_charset() or "utf-8", errors="replace")


def redact_message(msg: EmailMessage, r: Redactor) -> tuple[EmailMessage, str]:
    """Zwraca zanonimizowaną kopię i jej tekst (do sprawdzenia pozostałości)."""
    texts = []
    out = EmailMessage(policy=OUT_POLICY)
    for h in KEEP_HEADERS:
        val = header_str(msg, h)
        if not val:
            continue
        if h == "From":
            name, addr = parseaddr(val)
            if "allegro" not in addr.lower():
                addr = "ukryty@example.invalid"
            val = formataddr((r.text(name), addr))
        elif h == "Subject":
            val = r.text(val)
        out[h] = val
        texts.append(val)

    if not keep_part(msg) and not msg.is_multipart():
        out.set_content("[treść nietekstowa usunięta]\n")
        return out, "\n".join(texts)

    prune(msg)
    for part in msg.walk():
        if part.is_multipart():
            continue
        new = r.text(part_text(part))
        texts.append(new)
        part.set_content(new, subtype=part.get_content_subtype(), charset="utf-8",
                         cte="quoted-printable")
    # przenieś strukturę MIME do nowej wiadomości (bez reszty nagłówków)
    out["MIME-Version"] = "1.0"
    out["Content-Type"] = str(msg["Content-Type"])
    if msg["Content-Transfer-Encoding"]:
        out["Content-Transfer-Encoding"] = str(msg["Content-Transfer-Encoding"])
    out.set_payload(msg.get_payload())
    return out, "\n".join(texts)


def leftovers(text: str, probes: dict[str, list[str]]) -> list[tuple[str, int]]:
    folded = fold(text)
    digits = re.sub(r"\D", "", text)
    hits = []
    for label, vals in probes.items():
        hay = digits if "cyfry" in label else folded
        for v in vals:
            i = hay.find(v)
            if i >= 0:
                hits.append((label, i if hay is folded else -1))
    return hits


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mbox", nargs="?", type=Path, help=f"plik .mbox (domyślnie najnowszy w {RAW_DIR.name}/)")
    ap.add_argument("-o", "--out", type=Path, default=OUT_FILE)
    ap.add_argument("--pokaz-resztki", action="store_true",
                    help="wypisz kontekst znalezionych pozostałości (zawiera Twoje dane!)")
    ap.add_argument("--bez-pytan", action="store_true",
                    help="nie pytaj, użyj tylko wykrytych danych i podanych opcji")
    for opt in ("imie", "nazwisko", "email", "telefon", "ulica", "kod", "miasto", "login", "ukryj"):
        ap.add_argument(f"--{opt}", help=argparse.SUPPRESS)
    args = ap.parse_args()

    src = args.mbox
    if src is None:
        found = sorted(RAW_DIR.glob("**/*.mbox"), key=lambda p: p.stat().st_mtime)
        if not found:
            print(f"Brak pliku .mbox w {RAW_DIR}/ - podaj ścieżkę.", file=sys.stderr)
            return 1
        src = found[-1]
    print(f"Plik: {src.name}")

    first, last, emails, n = detect_identity(src)
    print(f"Maili: {n}")

    s = Secrets()
    interactive = not args.bez_pytan
    s.first = args.imie or (ask("Imię", first) if interactive else first)
    s.last = args.nazwisko or (ask("Nazwisko", last) if interactive else last)
    det_emails = ", ".join(emails) or None
    s.emails = split_list(args.email or (ask("Twoje adresy email, po przecinku", det_emails)
                                         if interactive else det_emails))
    s.phone = only_digits(args.telefon or (ask("Telefon") if interactive else None))
    s.street = args.ulica or (ask("Ulica, bez numeru i bez 'ul.' (np. Jana Pawła II)") if interactive else None)
    s.postal = only_digits(args.kod or (ask("Kod pocztowy") if interactive else None))
    s.city = args.miasto or (ask("Miasto") if interactive else None)
    s.logins = split_list(args.login or (ask("Login Allegro (może być kilka, po przecinku)") if interactive else None))
    s.logins += [e.split("@")[0] for e in s.emails if len(e.split("@")[0]) >= 5]
    s.extra = split_list(args.ukryj or (ask("Inne frazy do ukrycia, po przecinku (np. drugi adres)")
                                        if interactive else None))
    if s.postal and len(s.postal) != 5:
        print("Kod pocztowy powinien mieć 5 cyfr - pomijam.", file=sys.stderr)
        s.postal = None

    r = Redactor(s)
    probes = s.probes()
    left: Counter[str] = Counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".mbox.part")
    written = 0
    with open(tmp, "wb") as f:
        gen = BytesGenerator(f, mangle_from_=True, policy=OUT_POLICY)
        for i, msg in enumerate(read_mbox(src), 1):
            out, text = redact_message(msg, r)
            for label, pos in leftovers(text, probes):
                left[label] += 1
                if args.pokaz_resztki:
                    ctx = fold(text)[max(0, pos - 40):pos + 40] if pos >= 0 else "(ciąg cyfr)"
                    print(f"  mail {i}, {label}: …{ctx!r}…")
            f.write(b"From MAILER-DAEMON Thu Jan  1 00:00:00 1970\n")
            gen.flatten(out)
            f.write(b"\n")
            written += 1
    tmp.replace(args.out)
    args.out.chmod(0o600)

    print(f"\nZapisano {written} maili: {args.out.relative_to(HERE) if args.out.is_relative_to(HERE) else args.out}")
    print("Podmiany:", ", ".join(f"{k} {v}" for k, v in r.counts.most_common()) or "brak")
    if left:
        print("UWAGA - maile, w których zostały fragmenty danych (porównanie bez wielkości liter"
              " i polskich znaków, także wewnątrz innych słów, więc mogą być fałszywe alarmy):")
        for k, v in left.most_common():
            print(f"  {k}: {v}")
        print("Szczegóły (z Twoimi danymi, tylko na ekran): --pokaz-resztki")
        return 2
    print("Sprawdzenie: w wyniku nie zostały żadne fragmenty podanych danych.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

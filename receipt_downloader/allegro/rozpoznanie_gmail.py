#!/usr/bin/env python3
"""Rozpoznanie zanonimizowanego eksportu maili od Allegro, przed pisaniem
lub poprawianiem parsera (parsuj_gmail.py).

Wypisuje:
  * liczbę maili w kolejnych latach,
  * szablony tematów (liczby -> #, tytuły produktów i loginy skrócone do <…>)
    z liczbą maili, datą pierwszego i ostatniego oraz rodzajem, który nadaje im
    parsuj_gmail.py; szablony, które wyglądają na zakupy, płatności lub zwroty,
    a parser ich nie rozpoznaje, są oznaczone „??”,
  * miejsca, w których po anonimizacji zostały kody pocztowe, z nagłówkiem
    sekcji, w której stoją (żeby znaleźć sekcje adresowe, których
    anonimizuj_gmail.py jeszcze nie ukrywa). Zamiast danych wypisuje ich kształt:
    a = litera, 9 = cyfra.

Czyta tylko zanonimizowany plik, nie surowy eksport.

  uv run rozpoznanie_gmail.py                  # dane/gmail/allegro_gmail.mbox
  uv run rozpoznanie_gmail.py --od 2007 --do 2018
  uv run rozpoznanie_gmail.py --wszystkie      # także szablony, które wystąpiły raz
"""
from __future__ import annotations

import argparse
import mailbox
import re
from collections import Counter, defaultdict
from email.utils import parsedate_to_datetime
from pathlib import Path

from parsuj_gmail import MBOX, kind_of, mail_lines, subject_of

# temat wygląda na coś związanego z zakupem (a parser go nie rozpoznaje -> „??”)
PURCHASE_HINT = re.compile(
    r"(?i)kupi|wygra|zakup|zamówieni|aukcj|licytac|transakcj|wpłat|płatnoś|zapłac|"
    r"zwrot|odstąpi|anulow|przesyłk|wysył|dostaw|faktur|rachun")
# tematy z Twojej sprzedaży (Sprzedałeś, Twoja oferta…) to nie zakupy
SELLER_HINT = re.compile(
    r"(?i)^(sprzedałeś|nowa wpłata od|(re: )?allegro finanse|wystawiłeś|wznowiłeś|ponowne wystawienie|"
    r"twoja oferta|zakończenie (kup teraz|licytacji|aukcji)|wypłata środków|"
    r"oferta w twojej transakcji|komentarz do transakcji|(re: )?kupujący \S+ wybrał|"
    r"dziękujemy za wpłatę na konto allegro|.*poleca zakupy u ciebie)|, twoja oferta"
    r"|rachunku do rozliczeń|regulamin|inpost")
# powiązane z zakupami, ale parser ich nie potrzebuje: licytacje w toku, przesyłki,
# pytania, oceny, odpowiedzi sprzedawców (Re:)
INFO_HINT = re.compile(
    r"(?i)^re: |złożyłeś ofertę|zalicytowałeś|przebi|nie wygrałeś|przesyłk|pytanie o|"
    r"ocen|zadowolony|wyjaśnienie|informację odnośnie|zamówienie od \S+ - zmiana statusu|"
    r"wiadomość dotycząca wysyłki")
POSTAL = re.compile(r"(?<![\w-])\d{2}-\d{3}(?![\w-])")  # nie fragment UUID
ALLEGRO_HQ = re.compile(r"60-166|61-569|Grunwaldzk|Wierzbięcice|KRS")
# nagłówek sekcji: „Dane …”, „Adres …”, „Punkt odbioru” albo krótki wiersz zakończony „:”
LABEL = re.compile(r"(?i)^((dane|adres|punkt|odbior|wysyłk|faktur|kupując|sprzedając|nadawc|miejsce)"
                   r"\w*\b[^:]{0,35}|[^:]{2,40}:)$")


def template(subject: str) -> str:
    """Temat bez zmiennych części: liczby, tytuły, loginy."""
    t = subject
    t = re.sub(r"(?i)^((re|odp|fwd?|pd|aw): ?)+", "Re: ", t)  # odpowiedzi sprzedawców
    t = re.sub(r"\[imię\]|\[nazwisko\]|\[login\]", "<ja>", t)
    t = re.sub(r"„[^”]*”|\"[^\"]*\"", "<…>", t)
    # loginy: „od X” na końcu, „Sprzedający X otrzymał”, „Kupujący X wybrał”
    t = re.sub(r" od \S+?\.?$", " od <login>", t)
    t = re.sub(r"\b(Sprzedający|Kupujący|sprzedającym|kupującym) (?!otrzymali)\S+", r"\1 <login>", t)
    # tytuły produktów: po tych słowach do końca tematu albo do „od <login>”, „(nr)”, „+ N”
    t = re.sub(r"(?i)\b(kupiłeś|wygrałeś licytację przedmiotu|wygrałeś licytację|wygrałeś aukcję"
               r"|wygrałeś|za:|w tym:|przedmiotu|przedmiot|ofercie|oferty|zawiera produkt|licytacji"
               r"|aukcji|aukcję|zakup:|o przedmiot"
               r"|zakończenie (?:kup teraz|licytacji|aukcji) - [\d#]+ -) (?!<)(?!\d+ przedmiot)"
               r"(.+?)(?= \(\d{6,}\)| od <login>| \+ \d| - [\d#]+$|$)",
               lambda m: f"{m[1]} <tytuł>", t)
    t = re.sub(r"\(\d{6,}\)", "(<nr>)", t)
    t = re.sub(r"(?i)(zwrot nr:?) \S+", r"\1 <nr>", t)
    t = re.sub(r"\d[\d ,.]*", "#", t)
    return " ".join(t.split())[:110]


def shape(s: str) -> str:
    return re.sub(r"\d", "9", re.sub(r"[^\W\d_]", "a", s))[:40]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mbox", nargs="?", type=Path, default=MBOX)
    ap.add_argument("--od", type=int, default=0, help="tylko maile od tego roku")
    ap.add_argument("--do", type=int, default=9999, help="tylko maile do tego roku")
    ap.add_argument("--wszystkie", action="store_true", help="pokaż też szablony z 1 mailem")
    ap.add_argument("--bez-adresow", action="store_true", help="pomiń szukanie kodów pocztowych")
    args = ap.parse_args()

    years: Counter[str] = Counter()
    tmpl: dict[tuple[str, str], list[str]] = defaultdict(list)
    postal: Counter[tuple[str, str]] = Counter()
    n = 0
    for msg in mailbox.mbox(str(args.mbox), create=False):
        try:
            day = parsedate_to_datetime(msg["date"]).date().isoformat()
        except Exception:
            day = "????"
        if day[:4].isdigit() and not args.od <= int(day[:4]) <= args.do:
            continue
        n += 1
        years[day[:4]] += 1
        subject = subject_of(msg)
        kind = kind_of(subject)
        if kind is None:
            if SELLER_HINT.search(subject) or not PURCHASE_HINT.search(subject):
                kind = "-"
            else:
                kind = "~" if INFO_HINT.search(subject) else "??"
        t = template(subject)
        tmpl[(t, kind)].append(day)
        if args.bez_adresow:
            continue
        lines = mail_lines(msg)
        for i, line in enumerate(lines):
            if POSTAL.search(line) and not ALLEGRO_HQ.search(line):
                # najbliższy wcześniejszy wiersz wyglądający na nagłówek sekcji
                head = next((x for x in reversed(lines[max(0, i - 6):i]) if LABEL.match(x)), "?")
                postal[(t[:45], head[:40])] += 1

    print(f"Plik: {args.mbox.name}, maili: {n}")
    print("W latach: " + ", ".join(f"{y}: {c}" for y, c in sorted(years.items())))
    print("\nRodzaj: purchase/payment/return/refund/cancel/smart = rozpoznaje parser, "
          "?? = wygląda na zakup, parser nie zna, ~ = licytacje w toku, przesyłki, pytania, "
          "oceny, odpowiedzi (Re:), - = nieistotne")
    print(f"{'liczba':>6} {'pierwszy':10} {'ostatni':10} {'rodzaj':8} szablon tematu")
    order = {"??": 1, "~": 2, "-": 3}
    rows = sorted(tmpl.items(), key=lambda kv: (order.get(kv[0][1], 0), min(kv[1])))
    hidden = 0
    for (t, kind), days in rows:
        if not args.wszystkie and (kind == "-" or (kind == "~" and len(days) < 3)):
            hidden += 1
            continue
        print(f"{len(days):6} {min(days):10} {max(days):10} {kind:8} {t}")
    if hidden:
        print(f"(pominięto {hidden} szablonów „-” i rzadkich „~”; --wszystkie je pokaże)")
    unknown = sum(len(d) for (t, k), d in tmpl.items() if k == "??")
    print(f"\nMaili z szablonami „??”: {unknown}")

    if postal:
        print("\nKody pocztowe po anonimizacji (szablon tematu | nagłówek sekcji nad nimi):")
        print("Adresy sprzedawców są w porządku; inne sekcje mogą wymagać dopisania "
              "do SECTION_START_RE w anonimizuj_gmail.py.")
        heads: Counter[str] = Counter()
        for (t, head), c in postal.items():
            heads[head] += c
        for head, c in heads.most_common(30):
            print(f"  {c:5}  {head}")


if __name__ == "__main__":
    main()

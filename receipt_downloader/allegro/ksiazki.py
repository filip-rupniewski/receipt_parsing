#!/usr/bin/env python3
"""Książki kupione na Allegro: wybiera je z pozycji, które zostały u Ciebie (dane z API
i, jeśli są, starsze zakupy odtworzone z maili przez parsuj_gmail.py), i zapisuje:

  dane/allegro_purchases/ksiazki.csv              format zakupy.csv (+ sprzedawca, etykieta),
  dane/allegro_purchases/ksiazki_miesiecznie.png  wykres wydatków w kolejnych miesiącach
                                                  (bez książek z etykietami),
  dane/allegro_purchases/ksiazki_<etykieta>*.      osobny spis i wykres dla każdej etykiety,
  dane/allegro_purchases/etykieta_<etykieta>_inne.csv  inne zakupy z etykietą (nie książki),
  dane/allegro_purchases/etykiety.csv             pozycje z etykietami (pomija je
                                                  download_purchases.rebuild_outputs).
Etykiety nadają reguły z prywatnego pliku dane/etykiety_ksiazek.json (patrz niżej).

Książka to pozycja, której tytuł wygląda na książkę (słowa takie jak „tom”, „wydanie”,
„powieść”, rok wydania, zapis „Autor - Tytuł”) albo kupiona od księgarni lub
antykwariatu, chyba że tytuł wskazuje na coś innego (gra, figurka, medalik, płyta…).
Podział jest automatyczny, więc przybliżony: --lista wypisuje pozycje z oceną,
żeby łatwo znaleźć pomyłki, a KSIAZKI_TAK / KSIAZKI_NIE pozwalają je poprawić ręcznie
(numery ofert).

  uv run ksiazki.py            # zapisz ksiazki.csv i wykres
  uv run ksiazki.py --lista    # + wypisz decyzje (książka / nie) z powodem
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import download_purchases as dp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

OUT_CSV = dp.OUTPUT_DIR / "ksiazki.csv"
OUT_CHART = dp.OUTPUT_DIR / "ksiazki_miesiecznie.png"

# sprzedawcy, którzy sprzedają głównie książki (fragmenty loginów)
BOOK_SELLER = re.compile(
    r"(?i)ksi[aą][żz]k|ksieg|book|antykw|biblio|libr|czytel|zaczytan|wydaw|literow|matras"
    r"|empik|akademick")
BOOK_TITLE = re.compile(
    r"(?i)ksi[aą][żz](?:k|ek)|księg|powieść|powiesc|\btom\b|\btomy\b|tomów|karty pracy|\bt\.\s?[ivx\d]|\bcz\.\s?[ivx\d]|wydanie|\bwyd\.|"
    r"isbn|oprawa|antykwar|starodruk|reprint|"
    r"biblia|pismo święte|nowy testament|stary testament|apokryf|brewiarz|breviarium|mszał|"
    r"modlitewnik|katechizm|żywot|kazania|orędzi|objawien|proroctw|przepowied|nabożeństw|"
    r"rekolekcj|encyklik|ojc[oó]w kościoła|pisma\b|dzieła|wspomnienia|pamiętnik|dziennik\b|"
    r"listy\b|autobiograf|biografia|słownik|encyklopedi|leksykon|atlas|podręcznik|poradnik|"
    r"przewodnik|album\b|komiks|manga|guide\b|repetytorium|zbiór zadań|matematyka|wykład|"
    r"filozofi|teologi|historia\b|wiersze|poezj|opowiadania|baśnie|bajki|reportaż|esej|"
    r"wydawnictw|tytuł|autor|\bks\.\s|\bśw\.\s|\bo\.\s[a-ząćęłńóśźż]")
YEAR_RE = re.compile(r"(?<![\w-])1[789]\d\d\s?r?\.?(?!\w)")  # rok wydania (stare wydania)
# „Nazwisko Imię - Tytuł”, „Nazwisko - Tytuł”, „Tytuł - Nazwisko” (bez cyfr i kodów)
AUTHOR_TITLE = re.compile(
    r"^[A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]+(?: [A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż.]+)?\s?[-–]\s?\S|"
    r"\s[-–]\s[A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]+ [A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]+$")
# przedmioty, które bywają u tych samych sprzedawców, ale nie są książkami
NOT_BOOK = re.compile(
    r"(?i)medal|medalik|figur|relikwi|różaniec|szkaplerz|krzyż(?:yk|ak)?\b|obrazek|obraz\b|ikona|"
    r"rzeźb|biskwit|świec[aey]?\b|świeczk|kropielnic|różyczk|gra\b|gry\b|planszow|karty do gry|puzzl|"
    r"łamigłówk|kostka|klocki|zabawk|\bcd\b|\bdvd\b|płyta|winyl|kaset|pióro|długopis|"
    r"zakładk|etui|okładka na|pokrowiec|lampk|torba|plecak|kubek|koszulk|naklejk|pocztówk|"
    r"kalendarz|zeszyt|notes\b|segregator|teczka|łącznik|woda toaletow|perfum|piłka|"
    r"dr eureka|wspomożycielk|cristo regni")
# zwykłe produkty: jeśli tytuł zawiera taką nazwę, to nie książka
PRODUCT = re.compile(
    r"(?i)koszul|spodn|spodenk|szorty|\bbut\b|buty|półbut|polbut|trzewik|trapery|sandał|kapcie|"
    r"pantofl|skarpet|stopki|bokserk|majtk|bielizn|kalesony|getry|bluz|swet|kurtk|płaszcz|"
    r"marynark|czapk|czapecz|kaszkiet|kapelusz|szalik|chusta|rękawic|t-shirt|\bpolo\b|piżam|"
    r"kigurumi|strój|pasek|portfel|okulary|zegar|budzik|bransolet|krawat|sznurowad|wkładki|"
    r"prawidła|wpinka|jeans|\bw\d\dl\d\d|"
    r"dysk|\bssd\b|\bhdd\b|laptop|monitor|klawiat|klawisz|mysz|\bddr|\bram\b|zasilacz|bateri|"
    r"akumul|ładowar|kabel|przewód|przedłuż|adapter|przejściówk|\busb\b|hdmi|router|tuner|"
    r"dekoder|radio|głośnik|słuchawk|kamer|aparat|lumix|drukark|tusz\b|toner|atrament|naboj|"
    r"pendrive|karta pamięci|microsd|czytnik|\bled\b|żarówk|lampa|latark|pilot|smartfon|"
    r"telefon|szkło|folia|obudow|mikrokontroler|attiny|lutown|\btv\b|telewizor|stalówk|ołówek|"
    r"szczotk|miotł|zmiotk|\bmop\b|ścier|płyn|proszek|kapsułk|pojemnik|\bkosz\b|deska|talerz|"
    r"garnek|patelni|\bforma\b|blacha|\bnóż\b|nożyk|obierac|zaparzacz|dzbanek|kawiark|czajnik|"
    r"ręcznik|pościel|\bkoc\b|dywan|zasłon|rolet|fotel|krzesł|biurko|szafk|półk|wieszak|uchwyt|"
    r"gałk|zawias|klamk|śrub|wiert|klucz nasad|\bbit\b|taśm|klej|żywic|silikon|filtr|odkurzacz|pralk|"
    r"hydrostat|pompa|dysza|kołpak|kuchenk|syfon|suszark|lupa|papier ksero|gilotyna|parasol|"
    r"walizk|toreb|plecak|\bmata\b|prusak|karaluch|odświeżacz|dezodorant|szampon|mydł|\bkrem\b|"
    r"ałun|magnezja|rzepy|command|magnes|kółka|amortyzator|odbojnik|skóra naturalna|portret|"
    r"\bolej\b|puzderko|sekretnik|zawieszk|orteza|stabilizator|maska|"
    r"rower|łańcuch|korbow|siodełk|bagażnik|błotnik|dętk|opon[ay]|pancerz|linka|klock|expander|"
    r"zapięcie|jungle speed|fisher|scyzoryk|wełna owcza|"
    r"czujnik|\bwaga\b|kapturek|wentyl|retainer|szyn|opaska|kalkulator|żyroskop|robot|lusterk|"
    r"lustro|dozownik|atomizer|końcówk|saphir|tłuszcz|pasta\b|naszywk|emblemat|poduszk|skakank|"
    r"t shirt|termometr|klapki|lotki|szybkozamykacz|zacisk|sztyc|centymetr|miara|kijki|"
    r"kąpielówk|fartuch|spustu|nakrętk|układank|bezr[eę]kawnik|kamizelk|zatyczk|stoper|pianka|"
    r"łyżeczk|oral-?\s?b|szczoteczk|flos-lek")

# ręczne poprawki: numery ofert
KSIAZKI_TAK: set[str] = set()
KSIAZKI_NIE: set[str] = set()


# „wygląda na tytuł”: bez cyfr poza rokiem wydania, numerem tomu/części i dopiskami
# antykwariatów („WAWA opis”, „BDB”)
TITLE_DIGITS_OK = re.compile(r"(?i)\b1[789]\d\d\b|\b20[0-2]\d\b|(?:tom|cz\.?|część|t\.)\s?\d+|\[t\d+\]"
                             r"|\s-\s\d{4,6}$")  # na końcu: numer katalogowy księgarni


# słowa, które przesądzają o książce mimo słów z NOT_BOOK („Modlitewnik i szkaplerz”,
# „Natanek - Tajemnica Różańca”, autorka „Bożena Pióro”)
BOOK_OVERRIDE = re.compile(
    r"(?i)modlitewnik|żywot|rozważania|tajemnica różańca|krucjata różańcowa|tobie panie zaufałam")


def signals(title: str, seller: str) -> tuple[bool | None, str]:
    """Ocena samej pozycji: True/False albo None (brak pewnych sygnałów)."""
    if m := BOOK_OVERRIDE.search(title):
        return True, f"tytuł: {m[0]}"
    if m := NOT_BOOK.search(title):
        return False, f"nie-książka: {m[0]}"
    if m := BOOK_TITLE.search(title):
        return True, f"tytuł: {m[0]}"
    if m := PRODUCT.search(title):
        return False, f"produkt: {m[0]}"
    if m := YEAR_RE.search(title):
        return True, f"rok: {m[0]}"
    if BOOK_SELLER.search(seller or ""):
        return True, "sprzedawca"
    if AUTHOR_TITLE.search(title):
        return True, "autor - tytuł"
    return None, ""


def decide(title: str, seller: str, offer_id: str,
           book_sellers: set[str] = frozenset()) -> tuple[bool, str]:
    """(czy książka, powód). `book_sellers`: sprzedawcy, od których kupiłeś inne książki."""
    if offer_id in KSIAZKI_TAK:
        return True, "ręcznie"
    if offer_id in KSIAZKI_NIE:
        return False, "ręcznie"
    ok, why = signals(title, seller)
    if ok is not None:
        return ok, why
    if seller in book_sellers:
        return True, "ten sam sprzedawca"
    if not re.search(r"\d", TITLE_DIGITS_OK.sub("", title)) and len(title.split()) >= 2:
        return True, "wygląda na tytuł"
    return False, ""


def all_kept() -> list[dict]:
    """Pozycje, które zostały u Ciebie: z API i starsze z maili (jak w zakupy.csv)."""
    with open(dp.OUTPUT_DIR / "items.csv", newline="", encoding="utf-8") as f:
        api = list(csv.DictReader(f))
    with open(dp.OUTPUT_DIR / "items_kept.csv", newline="", encoding="utf-8") as f:
        kept = list(csv.DictReader(f))
    return dp.with_delivery(kept + dp.older_email_items(api), api)


# --------------------------------------------------------------------------- #
# Etykiety (np. książki kupione dla kogoś innego). Reguły są w prywatnym pliku
# dane/etykiety_ksiazek.json, żeby nazwy etykiet nie trafiały do kodu:
#   {"etykiety": [{"etykieta": "...", "od_roku": 2011, "do_roku": 2019,
#                  "bez_tematow": "<regex>", "bez_autorow": "<regex>",
#                  "takze_tytuly": "<regex>",     (książki mimo wykluczeń)
#                  "takze_produkty": "<regex>"}]}  (inne zakupy, nie książki)
# Pierwsza pasująca reguła wygrywa. Pozycje z etykietą mają własny spis i wykres
# i nie trafiają do ksiazki_miesiecznie.png, zakupy.csv ani wykresu wydatków.
# --------------------------------------------------------------------------- #
RULES_JSON = dp.DATA_DIR / "etykiety_ksiazek.json"
LABELS_CSV = dp.OUTPUT_DIR / "etykiety.csv"
SLUG = str.maketrans("ąćęłńóśźż", "acelnoszz")


def load_rules() -> list[dict]:
    if not RULES_JSON.exists():
        return []
    return json.loads(RULES_JSON.read_text(encoding="utf-8")).get("etykiety", [])


def label_of(r: dict, rules: list[dict]) -> str:
    year = int(str(r["date"])[:4])
    for rule in rules:
        if not rule.get("od_roku", 0) <= year <= rule.get("do_roku", 9999):
            continue
        # „takze_tytuly”: tytuły z etykietą mimo wykluczonych tematów lub autorów
        if rule.get("takze_tytuly") and re.search(rule["takze_tytuly"], r["title"]):
            return rule["etykieta"]
        if any(rule.get(k) and re.search(rule[k], r["title"]) for k in ("bez_tematow", "bez_autorow")):
            continue
        return rule["etykieta"]
    return ""


def product_label(r: dict, rules: list[dict]) -> str:
    """Etykieta dla zakupu, który nie jest książką („takze_produkty”)."""
    year = int(str(r["date"])[:4])
    for rule in rules:
        if (rule.get("takze_produkty") and rule.get("od_roku", 0) <= year <= rule.get("do_roku", 9999)
                and re.search(rule["takze_produkty"], r["title"])):
            return rule["etykieta"]
    return ""


def value(r: dict) -> float:
    return float(r["unit_price"] or 0) * int(r["quantity"])


def write_books(books: list[dict], labels: dict[int, str], path: Path) -> None:
    """Format zakupy.csv (common.write_simple_csv) z dodatkowymi kolumnami
    sprzedawca i etykieta."""
    simple = common.write_simple_csv(books, path, dp.NBP_CACHE, "allegro")
    # write_simple_csv sortuje po (data, order_id) i odwraca kolejność - ta sama kolejność
    order = sorted(books, key=lambda r: (str(r["date"]), r["order_id"]))[::-1]
    lines = path.read_text(encoding="utf-8").splitlines()
    out = [lines[0] + ",sprzedawca,etykieta"]
    for line, r in zip(lines[1:], order):
        out.append(f"{line},{r['seller']},{labels.get(id(r), '')}")
    assert len(out) == len(simple) + 1
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def chart(books: list[dict], path: Path, title: str) -> None:
    rows = common.write_simple_csv(books, path.with_suffix(".tmp.csv"), dp.NBP_CACHE, "allegro")
    path.with_suffix(".tmp.csv").unlink()
    # wydatki na książki są skupione w kilku miesiącach; przy domyślnym progu (10%
    # najwyższego miesiąca) lista pod wykresem pomijałaby wszystkie inne lata
    common.write_monthly_chart(rows, path, "książki", title=title, min_share=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lista", action="store_true", help="wypisz decyzje dla wszystkich pozycji")
    args = ap.parse_args()

    rows = all_kept()
    # sprzedawcy z co najmniej dwiema pewnymi książkami
    counts: dict[str, int] = {}
    for r in rows:
        if signals(r["title"], r["seller"])[0]:
            counts[r["seller"]] = counts.get(r["seller"], 0) + 1
    book_sellers = {s for s, n in counts.items() if n >= 2 and s}
    books = []
    for r in rows:
        ok, why = decide(r["title"], r["seller"], str(r["offer_id"]), book_sellers)
        if args.lista:
            print(f"{'K' if ok else '-'} {str(r['date'])[:10]} {r['seller'][:18]:18} "
                  f"{why[:22]:22} {r['title'][:80]}")
        if ok:
            books.append(r)
    rules = load_rules()
    labels = {id(r): label_of(r, rules) for r in books}
    own = [r for r in books if not labels[id(r)]]
    # wszystkie książki z kolumną etykieta; wykres - tylko te bez etykiety
    write_books(books, labels, OUT_CSV)
    chart(own, OUT_CHART, "Wydatki na książki z Allegro w kolejnych miesiącach")
    total = sum(value(r) for r in own)
    print(f"Książek: {len(books)} pozycji -> {OUT_CSV.name}; bez etykiety {len(own)} "
          f"pozycji, {total:.2f} zł -> {OUT_CHART.name}")
    # zakupy, które nie są książkami, ale mają etykietę („takze_produkty”)
    book_ids = {id(r) for r in books}
    others = [r for r in rows if id(r) not in book_ids and product_label(r, rules)]
    for r in others:
        labels[id(r)] = product_label(r, rules)
    # osobny spis i wykres dla każdej etykiety
    for name in dict.fromkeys(x for x in labels.values() if x):
        part = [r for r in books if labels[id(r)] == name]
        slug = re.sub(r"\W+", "_", name.lower().translate(SLUG))
        write_books(part, labels, dp.OUTPUT_DIR / f"ksiazki_{slug}.csv")
        chart(part, dp.OUTPUT_DIR / f"ksiazki_{slug}_miesiecznie.png",
              f"Książki z etykietą „{name}” w kolejnych miesiącach")
        print(f"  etykieta „{name}”: {len(part)} pozycji, "
              f"{sum(value(r) for r in part):.2f} zł -> ksiazki_{slug}.csv")
        rest = [r for r in others if labels[id(r)] == name]
        if rest:
            write_books(rest, labels, dp.OUTPUT_DIR / f"etykieta_{slug}_inne.csv")
            print(f"  etykieta „{name}”, inne zakupy: {len(rest)} pozycji, "
                  f"{sum(value(r) for r in rest):.2f} zł -> etykieta_{slug}_inne.csv")
    # lista pozycji z etykietami: download_purchases.rebuild_outputs() pomija je
    # w zakupy.csv i na wykresie wydatków
    with open(LABELS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["order_id", "offer_id", "etykieta", "title"])
        for r in books + others:
            if labels[id(r)]:
                w.writerow([r["order_id"], r["offer_id"], labels[id(r)], r["title"]])

if __name__ == "__main__":
    main()

# inpost: lista zakupów z InPost Buy

Zakupy zrobione w aplikacji InPost Mobile (InPost Buy, asystent „Von Halsky”).
Aplikacja pokazuje je w *Zakupy → Zamówienia*. Strony z listą zakupów ani eksportu
nie znaleziono (listopad 2026), dlatego źródłem są maile z potwierdzeniami.

```
maile (*.eml) ──download_purchases.py --import──▶ dane/inpost_raw/<nr zamówienia>.json
                                              └──▶ dane/inpost_purchases/ (items.csv, items_kept.csv,
                                                   zakupy.csv, wydatki_miesiecznie.png, wydatki_roczne.png)
```

## Import

1. Zapisz maile „Von Halsky - Potwierdzenie zamówienia” (nadawca z domeny
   `market.inpostpay.pl`) jako pliki `.eml` w tym katalogu.
2. Uruchom:

```
cd receipt_downloader/inpost
uv sync                                      # tylko za pierwszym razem
uv run download_purchases.py --import *.eml  # dodaj maile i przebuduj wyniki
uv run download_purchases.py --rebuild       # tylko przebuduj wyniki
```

Import można powtarzać, także z tymi samymi plikami. Maile o tym samym zamówieniu
(potwierdzenie i wysyłka) łączą się w jedno: data z pierwszego maila, status z maila
o najpóźniejszym etapie. Po zakończeniu skrypt zapisuje dane w `.git-private`
(`--no-commit` to wyłącza).

## Prywatność

Surowe maile mają w nagłówkach Twój adres. Pliki `*.eml` są w `.gitignore` i poza
`zapisz_dane_prywatne.sh`, więc nie trafiają do żadnego repozytorium. Do `dane/`
skrypt zapisuje tylko: nr zamówienia, datę, sklep, produkty, kwoty i status.
Anonimizacja jak w Allegro nie jest więc potrzebna. Po imporcie maile można usunąć.

## Co jest liczone

- **Cena pozycji** w `items_kept.csv`, `zakupy.csv` i na wykresach jest po rabacie. Rabat
  zamówienia jest rozdzielony na pozycje proporcjonalnie do wartości (`discount`).
  W `items.csv` zostają ceny oryginalne, rabat, dostawa i kwota zapłacona.
- **Dostawa** ma w `zakupy.csv` osobną kolumnę i jest na wykresach. Dotąd zawsze 0 zł
  (według właściciela konta dostawa jest darmowa od 60 zł).
- **Data** to data pierwszego maila o zamówieniu, czas polski.
- **Anulowania i zwroty**: skrypt rozpoznaje je po słowach „anulow…”, „odwołan…”,
  „zwrot”, „zwróc…” na początku maila i pomija całe zamówienie w `items_kept.csv`
  i `zakupy.csv`. To założenie, bo takiego maila jeszcze nie było. Częściowego zwrotu
  skrypt nie rozpozna.
- Mail o nieznanym układzie jest pomijany z komunikatem. Skrypt sprawdza, czy
  ilość × cena, suma pozycji oraz produkty + dostawa + rabaty zgadzają się z kwotami.

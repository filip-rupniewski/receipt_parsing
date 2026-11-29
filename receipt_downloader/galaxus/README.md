# galaxus: pobieranie listy zakupów

Pobiera zamówienia z galaxus.ch (Konto → Orders) razem z cenami pozycji, zwrotami
i anulowaniami. Kwoty są w CHF i do `zakupy.csv` trafiają przeliczone na złote po
średnim kursie NBP z dnia roboczego przed zamówieniem.

```
galaxus.ch ──download_purchases.py──▶ dane/galaxus_raw/orders_overview.json  (lista zamówień)
                                  └──▶ dane/galaxus_raw/orders/<nr>.json       (szczegóły i płatności)
                                  └──▶ dane/galaxus_purchases/                 (items.csv, items_kept.csv,
                                                                               zakupy.csv, wykresy)
```

## Pierwsza konfiguracja

```
cd receipt_downloader/galaxus
uv sync
uv run playwright install chromium   # tylko dla --browser chromium
```

## Pobieranie

```
uv run download_purchases.py              # nowe zamówienia i zmiany z ostatnich 60 dni
uv run download_purchases.py --full       # odśwież szczegóły wszystkich zamówień
uv run download_purchases.py --rebuild    # tylko przebuduj wyniki z dane/galaxus_raw
```

Skrypt otwiera przeglądarkę na liście zamówień. Jeśli sesja wygasła, zaloguj się
w oknie (masz 5 minut). Potem skrypt sam doładowuje listę i otwiera szczegóły:

- zamówień, których szczegółów jeszcze nie ma,
- niezakończonych,
- z ostatnich `--days` dni (domyślnie 60), żeby złapać zwroty i anulowania.

Po zakończeniu przebudowuje wyniki i robi commit danych w `.git-private`
(np. „galaxus: pobranie 2026-11-21 10:00: zamówień 9, nowych szczegółów 5”).

**Przeglądarka:** domyślnie zainstalowany Brave z osobnym profilem
`.browser_profile_brave/`. Twój zwykły profil Brave zostaje nietknięty.
`--browser chromium` używa Chromium z Playwright (`.browser_profile/`), ale
strony logowania częściej je blokują (tak było na ricardo.ch). Port CDP 9234
(ricardo 9233, AliExpress 9232, Amazon 9231, Allegro 9230, Biedronka 9229).

**Dane logowania:** domyślnie wpisujesz je sam. `--ask` pyta w terminalu,
`--save-credentials` zapisuje je w systemowym pęku kluczy, a potem `--keyring`
je wpisuje. Nic nie trafia do plików projektu.

## Skąd są dane

Strony zamówień są budowane z odpowiedzi GraphQL (`www.galaxus.ch/graphql/o/<hash>/<zapytanie>`):

| Zapytanie | Co zawiera |
|---|---|
| `ordersOverviewPageQuery` | lista: nr, data, kwota, stan, pozycje bez cen |
| `orderDetailsSimplePageQuery` | szczegóły: cena jednostkowa i łączna pozycji, sprzedawca, `isReturned`, `isCancelled` |
| `paymentBlockQuery` | płatności i noty kredytowe (zwroty pieniędzy) |

Przed zapisem skrypt usuwa adresy dostawy i faktury, imiona, telefony i tokeny.

- **Zatrzymane pozycje** to te bez `isReturned` i `isCancelled`. Anulowane mają
  cenę 0. Wymiana bywa zapisana jako druga linia z ujemną kwotą i `isReturned`,
  więc też nie jest liczona.
- **Suma zatrzymanych pozycji zgadza się z płatnościami minus zwroty.** Lista
  zamówień pokazuje natomiast kwotę bez odliczonych zwrotów.
- **Opłaty poza pozycjami** (`accountingItems`, np. „Minimum order surcharge” 4,90 CHF
  przy małym zamówieniu) są w kolumnie `order_fees` w `items.csv`, ale jak dostawa
  w innych sklepach mają w `zakupy.csv` kolumnę `dostawa` i są na wykresach. Osobnej linii z dostawą nie było.

## Droga zapasowa: tekst strony

Bez przeglądarki: na galaxus.ch otwórz Orders, rozwiń zamówienia, skopiuj całą
stronę (Ctrl+A) do pliku i uruchom `uv run download_purchases.py --import plik.txt`.
Ten tekst nie ma cen pozycji, więc takie zamówienie trafia do `zakupy.csv` jednym
wierszem z kwotą całego zamówienia. Jeśli coś w nim zwrócono, ma `partial=tak` i
kwota może być zawyżona. Szczegóły z przeglądarki zawsze mają pierwszeństwo.

## Rozpoznanie (`--discover`)

`uv run download_purchases.py --discover` zapisuje każdą otwartą stronę Galaxusa
i wszystkie odpowiedzi JSON do `discovery/`. Przydaje się, gdy Galaxus zmieni
strony i pobieranie przestanie działać. Kod jest wspólny z ricardo:
`receipt_downloader/rozpoznanie_stron.py`.

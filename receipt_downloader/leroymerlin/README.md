# leroymerlin: pobieranie listy zakupów

Pobiera zakupy z [Strefy klienta leroymerlin.pl](https://www.leroymerlin.pl/strefa-klienta/konto):
paragony ze sklepów stacjonarnych (Historia transakcji → Paragony) i zamówienia internetowe.

```
leroymerlin.pl ──download_purchases.py──▶ dane/leroymerlin_raw/paragony/<transactionid>.json  (tekst paragonu)
                                     └──▶ dane/leroymerlin_raw/zamowienia_<rok>.json           (odpowiedzi API zamówień)
                                     └──▶ dane/leroymerlin_purchases/                          (items.csv, zakupy.csv,
                                                                                              wydatki_miesiecznie.png,
                                                                                              wydatki_roczne.png)
```

## Pierwsza konfiguracja i pobieranie

```
cd receipt_downloader/leroymerlin
uv sync
uv run download_purchases.py              # nowe paragony i zamówienia
uv run download_purchases.py --full       # pobierz ponownie wszystkie paragony
uv run download_purchases.py --rebuild    # tylko przebuduj wyniki z dane/leroymerlin_raw
uv run download_purchases.py --discover   # zrzut stron i JSON do ./discovery
```

**Przeglądarka:** domyślnie zainstalowany Thorium z osobnym profilem `.browser_profile_thorium/`
(potem Brave, potem Chromium z Playwright; `--browser` zmienia wybór). Port CDP 9235.
Jeśli sesja wygasła, zaloguj się w oknie sam (e-mail i kod weryfikacyjny), masz 5 minut.
Danych logowania skrypt nie wpisuje ani nie zapisuje.

## Skąd są dane

| Źródło | Adres | Postać |
|---|---|---|
| lista paragonów | `/strefa-klienta/moje-zakupy/historia-zakupow.html` | HTML, linki `a[data-receipt-id]` |
| paragon | `/strefa-klienta/moje-zakupy/szczegol.html?transactionid=<id>` | HTML: nr artykułu, nazwa, ilość, **wartość pozycji** (nie cena jednostkowa), rabat, forma płatności |
| zamówienia internetowe | `/order-followup/backend/v2/orders?minDate=RRRR-01-01&maxDate=RRRR-12-31` | JSON, osobno dla każdego roku od 2015 |

Ze strony paragonu zapisywany jest tylko fragment od „Zakup z …” do podsumowania (bez
menu z imieniem). Skrypt sprawdza, czy suma pozycji równa się „Wartość brutto”. Rabat
paragonu dzieli proporcjonalnie na pozycje. Zwrot (ujemna kwota) daje ujemne ceny.

**Zamówienia internetowe:** w grudniu 2026 konto nie miało żadnego, więc układu odpowiedzi
z zamówieniem nie znamy. Skrypt je zapisuje, ale nie wlicza ich do `zakupy.csv` i wypisuje
ostrzeżenie z liczbą zamówień. Wtedy trzeba dopisać parser.

**Paragony** są na koncie tylko wtedy, gdy przy kasie pokazano kartę klubu albo aplikację.

## Dane osobowe

`dane/`, `discovery/` i profil przeglądarki są w `.gitignore`. Historię `dane/` skrypt sam
zapisuje w `.git-private` (opis w głównym README).

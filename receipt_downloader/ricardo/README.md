# ricardo: pobieranie listy zakupów

Pobiera zakupy z ricardo.ch (Mein Ricardo → Gekauft). Tylko ze strony, bez maili.
Kwoty są w CHF i do `zakupy.csv` trafią przeliczone na złote po średnim kursie NBP
z dnia roboczego przed zakupem (tak jak zakupy w EUR na Amazonie).

```
tekst strony „Purchased” ──download_purchases.py --import──▶ dane/ricardo_raw/kupione_<data>.txt
                                                         └──▶ dane/ricardo_purchases/ (items.csv,
                                                              items_kept.csv, zakupy.csv,
                                                              wydatki_miesiecznie.png, wydatki_roczne.png)
```

## Import listy zakupów (podstawowa droga)

Playwright nie zawsze może się zalogować do ricardo.ch, więc listę kopiujesz ze
zwykłej przeglądarki:

1. w Firefoksie otwórz Mein Ricardo → Purchased (Gekauft) i przewiń całą listę,
2. zaznacz ją (albo całą stronę, Ctrl+A), skopiuj i wklej do pliku tekstowego,
3. `uv run download_purchases.py --import plik.txt`.

Skrypt kopiuje plik do `dane/ricardo_raw/` (zawiera loginy sprzedawców, więc
skasuj oryginał) i przebudowuje wyniki. Kolejne importy się łączą: ten sam zakup
(nr zakupu i przedmiotu) liczy się raz, a status bierze się z nowszego pliku.
`--rebuild` odtwarza wyniki z już zapisanych plików.

Z każdego zakupu skrypt bierze: tytuł, nr przedmiotu i zakupu, sprzedawcę, datę,
sposób i koszt dostawy, kwotę i status. **Kwota na liście zawiera dostawę**, więc
cena przedmiotu to kwota minus dostawa (np. 28,50 − 8,50 = 20 CHF).
Pozycje ze statusem anulowania lub zwrotu (cancel, storn, annul, refund…) nie
trafiają do `items_kept.csv` ani do `zakupy.csv`. Każdy zakup to 1 sztuka (lista
nie pokazuje liczby sztuk).

## Rozpoznanie (Playwright, na później)

```
uv run download_purchases.py --discover
uv run download_purchases.py --discover --browser brave   # gdy Playwright nie może się zalogować
```

Poprzednia próba w Chromium z Playwright zatrzymała się na zabezpieczeniu strony
logowania („Sicherheitsabfrage konnte nicht geladen werden”) i kodzie SMS.
Zainstalowany Brave zwykle przechodzi takie zabezpieczenia. Dostaje własny profil
`.browser_profile_brave/`, Twój zwykły profil Brave zostaje nietknięty. Kod
rozpoznania jest wspólny z Galaxusem: `receipt_downloader/rozpoznanie_stron.py`.

W oknie przeglądarki:

1. zaloguj się,
2. otwórz Mein Ricardo → Gekauft i przewiń całą listę (także kolejne strony),
3. otwórz szczegóły 2–3 zakupów, najlepiej jednego z kilkoma sztukami i jednego
   anulowanego albo zwróconego.

Potem naciśnij Enter w terminalu.

`discovery/` ma uprawnienia 700 i jest w `.gitignore`. Z odpowiedzi JSON skrypt
usuwa imiona i nazwiska, adresy, telefony, e-maile, numery kont i tokeny, ale
zrzuty ekranu i strony mogą nadal zawierać Twoje dane.

## Dane logowania

Domyślnie logujesz się sam w oknie przeglądarki. Login i hasło nie są zapisywane
w żadnym pliku projektu. Skrypt może je wpisać za Ciebie:

| Sposób | Polecenie |
|---|---|
| Systemowy pęk kluczy | `--save-credentials` raz, potem `--discover --keyring` |
| Wpisywanie w terminalu (bez echa, nic nie jest zapisywane) | `--discover --ask` |
| Usunięcie danych z pęku kluczy | `--forget-credentials` |

Sesja jest w `.browser_profile/` (uprawnienia 700, w `.gitignore`), więc logowanie
jest potrzebne tylko co jakiś czas. Chromium używa portu CDP 9233 (AliExpress 9232,
Amazon 9231, Allegro 9230, Biedronka 9229).

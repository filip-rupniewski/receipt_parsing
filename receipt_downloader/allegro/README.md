# allegro: pobieranie listy zakupów

Pobiera zakupy z [Moje Allegro → Kupione](https://allegro.pl/moje-allegro/zakupy/kupione).

```
allegro.pl ──download_purchases.py──▶ dane/allegro_raw/responses_<data>.json  (surowe odpowiedzi JSON)
                                  └──▶ dane/allegro_raw/details/*.json        (szczegóły zwrotów)
                                  └──▶ dane/allegro_purchases/                (orders.json, items.csv,
                                                                              items_kept.csv, zakupy.csv,
                                                                              wydatki_miesiecznie.png)
```

## Pierwsza konfiguracja

```
cd receipt_downloader/allegro
uv sync
uv run playwright install chromium
uv run download_purchases.py --save-credentials   # opcjonalnie, patrz niżej
```

## Dane osobowe i ich historia

Wszystkie pobrane dane są w `dane/`. Repozytorium z kodem ignoruje ten katalog
(`.gitignore`), a historia danych jest zapisywana we wspólnym, prywatnym repozytorium
projektu `.git-private` w katalogu głównym. To repozytorium nie ma remote, więc nic nie
trafia na GitHub (opis w głównym README). Po każdym pobraniu i po `--rebuild`, jeśli
coś się zmieniło, skrypt sam robi tam commit, np. „allegro: pobranie 2026-11-20 12:00:
zamówień 128, nowych 1, zmienione szczegóły zwrotów: 2”. Historię oglądasz tak
(z katalogu głównego projektu):

```
git --git-dir=.git-private log --stat -- receipt_downloader/allegro/dane
git --git-dir=.git-private diff HEAD~1 -- receipt_downloader/allegro/dane/allegro_purchases/zakupy.csv
```

Jeśli `.git-private` nie istnieje, skrypt pomija commit.

## Dane logowania

Login i hasło nie są zapisywane w żadnym pliku projektu. Do wyboru:

| Sposób | Polecenie |
|---|---|
| Systemowy pęk kluczy (GNOME Keyring / KWallet, zaszyfrowany, odblokowywany z sesją) | `--save-credentials` raz, potem zwykłe `uv run download_purchases.py` |
| Wpisywanie w terminalu przy każdym logowaniu (bez echa, nic nie jest zapisywane) | `--ask` (albo domyślnie, gdy pęk kluczy jest pusty) |
| Logowanie ręczne w oknie przeglądarki | `--manual-login` |
| Usunięcie danych z pęku kluczy | `--forget-credentials` |

O dane skrypt pyta tylko wtedy, gdy sesja w `.browser_profile/` wygasła. Ten katalog
zawiera ciasteczka sesji, więc ma uprawnienia 700 i jest w `.gitignore`.

## Logowanie

Allegro blokuje boty (DataDome), więc Chromium startuje jako zwykły proces. Skrypt
podłącza się do niego tylko na chwilę, żeby wpisać login i hasło i wysłać je Enterem
(„Zaloguj się”). Captchę i kod 2FA, jeśli się pojawią, obsługujesz sam. Masz na to 5 minut.

Paski „Chrome do testowania…” i „nieobsługiwana flaga --no-sandbox” są niegroźne.
Skrypt używa Chromium dostarczanego z Playwright, a Ubuntu (AppArmor) nie pozwala
mu działać z sandboxem.

## Wynik

`dane/allegro_purchases/items.csv`: jedna pozycja na wiersz, kolumny `order_id`, `date`,
`seller`, `order_status` (DELIVERED, RETURNED, PARTIALLY_RETURNED, ORDER_CANCELLED…),
`order_total`, `offer_id`, `title`, `quantity`, `unit_price`, `currency`,
`delivery_name`, `delivery_cost`, `url`. Pełne dane zamówień są w `orders.json`.

`dane/allegro_purchases/items_kept.csv` zawiera tylko to, co zostało u Ciebie. Pomija
anulowane zamówienia i zwrócone sztuki, także zwroty jeszcze w trakcie weryfikacji.
Pozycja zwrócona częściowo zostaje z pomniejszoną ilością. Kolumny: `order_id`, `date`,
`seller`, `offer_id`, `title`, `quantity`, `unit_price`, `total` (= ilość × cena),
`currency`, `url`. Koszt dostawy nie jest wliczony (w `zakupy.csv`
ma osobną kolumnę `dostawa`, rozdzieloną na zatrzymane pozycje, a wykresy go zawierają).

`dane/allegro_purchases/zakupy.csv` to uproszczona wersja `items_kept.csv` do czytania.
Nazwa produktu jest zapisana małymi literami, z pojedynczymi spacjami i zawsze
w cudzysłowie, bo bywają w niej przecinki. Cudzysłów w nazwie, np. `1/2"`, jest
zapisany zgodnie z CSV jako `""`.
Ma kolumny `nr`, `data`, `produkt`, `liczba`, `cena` (= liczba × cena jednostkowa),
`cena jednostkowa` i `sklep` (zawsze `allegro`). Kwoty są w PLN, a najnowszy zakup jest
na górze. `nr` to numer zakupu: 1 to najstarszy, a numery
idą kolejno bez luk. Pozycje z jednego zamówienia mają ten sam numer. Numery są liczone
tylko z zachowanych zakupów, więc mogą się przesunąć, jeśli później zwrócisz całe
zamówienie. Data jest w czasie polskim. Kwoty w innych walutach są przeliczane na PLN
po średnim kursie NBP z dnia roboczego przed zakupem. Kursy są zapisywane w
`dane/allegro_raw/nbp_rates.json`.

`dane/allegro_purchases/wydatki_miesiecznie.png` to wykres kolumnowy wydatków
w kolejnych miesiącach, policzony z `zakupy.csv` (z uwzględnieniem zwrotów, bez anulowanych zamówień
i dostawy). Miesiące bez zakupów mają 0 zł. W kolumnach, które mają co najmniej 10%
wysokości najwyższej, trzy najdroższe pozycje (liczba × cena jednostkowa) są zaznaczone
odcieniami niebieskiego, od najciemniejszego dla najdroższej. Reszta zakupów z miesiąca
jest szara. Pod wykresem jest lista pogrupowana po miesiącach. Zawiera
wyróżnione pozycje oraz, w każdym miesiącu, wszystkie pozostałe pozycje droższe niż
100 zł, oznaczone szarym kwadratem. Progi ustawiają `TOP_N`, `TOP_MIN_SHARE`
i `LIST_MIN_PRICE` w skrypcie. Wykres odświeża się
przy każdym pobraniu.

Jeśli istnieje `dane/gmail/items_kept.csv` (zakupy odtworzone z maili, patrz
„Zakupy sprzed 2024 z maili”), `zakupy.csv` i wykres obejmują też te starsze zakupy.
Dane z API mają pierwszeństwo: z maili brane są tylko pozycje sprzed pierwszego
zamówienia z API i tylko z zamówień, których numeru API nie zna. `items.csv`,
`items_kept.csv` i `orders.json` zawsze pochodzą wyłącznie z API, a bez pliku z maili
wszystkie pliki wynikowe są takie same jak wcześniej.

`uv run download_purchases.py --rebuild` odtwarza pliki wynikowe z `dane/allegro_raw/` bez
logowania, np. po zmianie kolumn.

### Książki

`uv run ksiazki.py` wybiera książki z pozycji, które zostały u Ciebie (API i zakupy z maili),
i zapisuje `dane/allegro_purchases/ksiazki.csv` (format `zakupy.csv` plus kolumna
`sprzedawca`) oraz wykres `dane/allegro_purchases/ksiazki_miesiecznie.png`. Rozpoznanie
jest automatyczne (tytuł, rok wydania, księgarnia lub antykwariat jako sprzedawca,
wykluczenie nazw zwykłych produktów). `--lista` wypisuje decyzję i jej powód dla każdej
pozycji, a pomyłki poprawia się numerami ofert w `KSIAZKI_TAK` / `KSIAZKI_NIE`.

## Jak działa pobieranie

Wewnętrzne API strony „Kupione” nie jest publiczne. Dlatego skrypt nie woła go
bezpośrednio, tylko przewija stronę i klika „pokaż więcej” / „następna”. W tym czasie
zapisuje odpowiedzi JSON, które wyglądają na listę zamówień (obiekty z listą
`offers`/`lineItems`/`items` i polami takimi jak `seller` czy `orderDate`). Wyniki są
łączone ze wszystkimi wcześniejszymi pobraniami z `dane/allegro_raw/`.

Pierwsze uruchomienie przegląda całą listę. Znacznik `dane/allegro_raw/.history_complete`
zapisuje, że historia jest kompletna. Kolejne uruchomienia przeglądają listę tylko do
30 dni przed najnowszym zapisanym zakupem (`--days N` zmienia ten okres). Dzięki temu
łapią nowe zakupy oraz zwroty i zmiany statusów w ostatnich zamówieniach. `--full`
przegląda całą listę i odświeża szczegóły wszystkich zwrotów.

## Zwroty

Lista zakupów podaje tylko status całego zamówienia (`RETURNED`, `PARTIALLY_RETURNED`).
Dlatego dla zamówień ze zwrotem skrypt otwiera stronę „Szczegóły zakupu” i odczytuje
z osadzonego w niej JSON-a:

- zgłoszone zwroty (`rescissions`): produkt, ilość, powód, etap,
- zwroty pieniędzy (`refunds`): produkt, zwrócona ilość i kwota, status.

Wynik trafia do `dane/allegro_raw/details/<id_zamówienia>.json`. Szczegóły są pobierane dla
nowych zamówień ze zwrotem i dla tych z przeglądanego okresu, bo zwrot mógł się w tym
czasie zmienić. W `items.csv` są kolumny `returned_quantity`, `return_reason`,
`return_status` (np. „Decyzja o zwrocie: Pełen zwrot pieniędzy.”), `return_date`,
`refunded_quantity`, `refund_amount` i `refund_status`. Gdy Allegro podaje tylko kwotę
zwrotu, `refunded_quantity` jest puste. Liczy się `refund_amount`.

## Zakupy sprzed 2024 z maili (Gmail)

Co zrobić po otrzymaniu eksportu, krok po kroku, razem z promptem dla Claude:
[GMAIL_INSTRUKCJA.md](GMAIL_INSTRUKCJA.md).

Allegro pokazuje zamówienia tylko z ostatnich kilku lat. Starsze zakupy można
odtworzyć z maili, które Allegro wysyłało na Gmaila.

1. W Gmailu wyszukaj `from:allegro before:2024/07/01`, zaznacz wszystkie pasujące
   wątki i nadaj im etykietę, np. `allegro-eksport`.
2. W https://takeout.google.com wybierz tylko **Pocztę**, a w niej tylko tę etykietę.
   Pobierz archiwum.
3. Wypakuj plik `.mbox` do `gmail_surowe/`. Ten katalog jest w `.gitignore` i nie ma go
   w `zapisz_dane_prywatne.sh`, więc surowy eksport nie trafia do żadnego repozytorium.
4. Zanonimizuj maile:

   ```bash
   uv run anonimizuj_gmail.py --zapisz-dane   # kolejne razy bez --zapisz-dane
   ```

   Skrypt pyta o imię, nazwisko, emaile, telefon, adres, login Allegro i inne frazy.
   Pytania są bez echa na ekranie, a imię, nazwisko i email proponuje sam na
   podstawie nagłówków To. Każde z tych danych zamienia na znacznik (`[imię]`,
   `[nazwisko]`, `[email]`, `[ulica]`, …), także w odmianie i bez polskich znaków.
   Usuwa też parametry z linków (tokeny), załączniki, osadzone wiadomości
   i wszystkie nagłówki poza Date, From, Subject i Message-ID. Numery kont zamienia na
   `[konto]`, a całą treść sekcji adresowych (dane odbiorcy przesyłki, dane do faktury,
   punkt odbioru, adres paczkomatu, dane kupujących od Ciebie) na `[ukryte]`, bo bywają
   w nich dane, których skrypt nie zna, np. imię innego odbiorcy paczki. Zawiadomienia
   o niedoręczeniu (Delivery Status Notification, Failure Notice) pomija w całości: to
   kopie innych maili z jawnymi nagłówkami.
   Wynik zapisuje w `dane/gmail/allegro_gmail.mbox`.

   Po zmianie reguł nie trzeba nowego eksportu: wynik można przepuścić przez skrypt
   jeszcze raz (`uv run anonimizuj_gmail.py dane/gmail/allegro_gmail.mbox`).

   Na końcu skrypt sprawdza, czy w wyniku nie zostały fragmenty danych, i wypisuje
   same liczby. Jeśli coś zostało, np. nazwisko sklejone z imieniem w linku,
   `--pokaz-resztki` pokaże kontekst. Brakującą frazę wpisz wtedy przy pytaniu
   o inne frazy i uruchom skrypt ponownie.

5. Po sprawdzeniu wyniku usuń surowy eksport (`gmail_surowe/` i archiwum z Takeout).

   Zamiast pliku `.mbox` można podać od razu archiwa z Takeout
   (`uv run anonimizuj_gmail.py gmail_surowe/takeout-*.zip`): skrypt wypakuje je do `gmail_surowe/`.
   `uv run rozpoznanie_gmail.py` pokazuje potem szablony tematów w latach, oznacza te, które
   wyglądają na zakupy, a parser ich nie zna („??”), i miejsca, gdzie po anonimizacji zostały
   kody pocztowe.

6. Odtwórz zakupy z maili:

   ```bash
   uv run parsuj_gmail.py              # wynik do dane/gmail/
   uv run parsuj_gmail.py --porownaj   # i porównanie z danymi z API
   ```

   Parser czyta potwierdzenia zakupu, wygranych licytacji i płatności (szablony z lat
   2008–2024 są wypisane w `--help`) i łączy je w zamówienia po numerze zamówienia,
   a w najstarszych mailach bez numeru po sprzedawcy, numerze oferty i dacie. Anulowania
   oznacza statusem `ORDER_CANCELLED`, a zwroty wypełniają kolumny zwrotów jak w API.
   Maile o Allegro Smart! są pomijane: abonament nie jest liczony jako zakup.
   W starych mailach (2008–2017) nie ma numerów zamówień ani, przy kilku pozycjach,
   ich cen: parser bierze ceny z maili „Kup Teraz”, a brakujące wylicza z „Kwoty za
   zakupy” (przy kilku brakujących - po równo, z ostrzeżeniem). Brakujące tytuły
   bierze z tematów innych maili o tej samej ofercie.
   Sumy pozycji i dostawy są sprawdzane z „RAZEM” i „Kwota za zakupy” z maili, a maile
   wyglądające na zakupy, których nie udało się sparsować, są wypisywane.

   W `dane/gmail/` powstają `items.csv` (kolumny jak w API plus `source` = `email`;
   status `BOUGHT` = brak maila o płatności, np. za pobraniem), `items_kept.csv`
   (z kolumną `source`) i `zakupy.csv`. Zamówienia bez numeru (2018–2019) mają
   identyfikator `email-<skrót>`.

   `--porownaj` zestawia pozycje z okresu, w którym są oba źródła (od maja 2024),
   z `dane/allegro_purchases/items.csv`: datę, produkt, ilość, cenę, dostawę i zwroty.

7. Dołącz starsze zakupy do `zakupy.csv` i wykresu:

   ```bash
   uv run download_purchases.py --rebuild
   ```

   Szczegóły w sekcji „Wynik”. Dane zapisuje `./zapisz_dane_prywatne.sh` z katalogu
   głównego repozytorium.

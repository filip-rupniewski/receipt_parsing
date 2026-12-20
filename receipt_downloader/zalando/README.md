# zalando: lista zakupów z tekstu stron zamówień

Zalando (ochrona Akamai) nie wpuszcza przeglądarek uruchamianych przez skrypt. W grudniu
2026 blokowało logowanie w Thorium i Brave, także bez portu debugowania i bez Playwrighta
(„Przepraszamy, coś poszło nie tak. Spróbuj ponownie. 18.xxxx”). W Firefoksie z historią
logowanie działa. Dlatego tekst zamówień kopiujesz sam, tak jak przy ricardo.

```
tekst stron zamówień ──download_purchases.py --import──▶ dane/zalando_raw/<nr zamówienia>.txt
                                                    └──▶ dane/zalando_purchases/ (items.csv, zakupy.csv,
                                                         wydatki_miesiecznie.png, wydatki_roczne.png)
```

## Import

1. W Firefoksie: Twoje konto → Zamówienia → otwórz zamówienie.
2. Ctrl+A, Ctrl+C i wklej do pliku tekstowego. Kilka zamówień możesz wkleić do jednego
   pliku, jedno pod drugim.
3. Uruchom:

```
cd receipt_downloader/zalando
uv sync                                       # tylko za pierwszym razem
uv run download_purchases.py --import plik.txt
uv run download_purchases.py --rebuild        # tylko przebuduj wyniki
```

Skrypt dzieli tekst na zamówienia po linii „Numer zamówienia” i zapisuje każde w
`dane/zalando_raw/<nr>.txt`. Menu konta pomija. Zamówienie wklejone ponownie (np. po zwrocie)
zastępuje poprzednie. Po imporcie zrób commit danych w `.git-private`. Plik, z którego
importowałeś, możesz usunąć.

## Co jest liczone

- Pozycja: marka i nazwa, kolor, rozmiar, nr art., ilość („Ilość:”, domyślnie 1) i cena.
  Cena na stronie to wartość pozycji, więc cena jednostkowa = cena / ilość.
- Skrypt sprawdza, czy suma pozycji równa się „Wartość produktów”. Dostawę dzieli na pozycje
  (kolumna `dostawa` w `zakupy.csv`).
- **Zwroty i anulowania:** pozycja, nad którą (od poprzedniej pozycji) stoi „zwrócon…”,
  „zwrot przyjęty/zakończony”, „anulowan…” albo „stornowan…”, nie trafia do `zakupy.csv`.
  To założenie, bo takiego zamówienia jeszcze nie było. Sprawdź je przy pierwszym zwrocie.
- Rabaty (kody, karty podarunkowe) nie są jeszcze obsługiwane. Gdy produkty + dostawa
  ≠ koszt całkowity, skrypt wypisze uwagę.

## Przeglądarka (na przyszłość)

`--login` otwiera zwykłą przeglądarkę z profilem skryptu, a `--discover` zapisuje strony
(Thorium, port CDP 9236, podłącza się dopiero na `/myaccount/orders`). Obie opcje są
zostawione na wypadek, gdyby Zalando przestało blokować.

# reczne: zakupy dopisywane ręcznie

Wydatki, których nie da się pobrać z żadnej strony (usługi, zakupy za gotówkę itp.).
Dopisz wiersz na końcu `dane/zakupy.csv`. Format jest taki sam jak `zakupy.csv` sklepów:

```
nr,data,produkt,liczba,cena,cena jednostkowa,dostawa,cło,sklep
1,2026-12-19,"fryzjer dantego",1,40.00,40.00,0.00,0.00,fryzjer
```

- `nr` to kolejny numer, `data` w formacie RRRR-MM-DD, kwoty w złotych z kropką,
- `cena` = `liczba` × `cena jednostkowa`,
- `sklep` to miejsce albo rodzaj wydatku (np. `fryzjer`, `targ`).

## Opłaty stałe (czynsz itp.)

`dane/oplaty_stale.csv` zawiera jedną linię na opłatę. Arkusz `../wydatki_polska.ods` sam
tworzy z niej wpis za każdy miesiąc (zakładka „inne”, sklep „opłaty stałe”, kolumna
„w tym opłaty stałe” w „miesięcznie”):

```
nazwa,kwota,od,do,dzień
czynsz,1000.00,2026-10,2026-12,1
```

`od` i `do` to miesiące (RRRR-MM). Puste `do` oznacza co miesiąc do dziś, a `dzień` to dzień
płatności. Opłat stałych nie ma na wykresach sklepów.

Wydatki za granicą (wyjazdy) dopisuj tak samo do `dane/zakupy_zagranica.csv`: trafiają do
zakładki „inne_zagranica” arkusza `../wydatki_polska.ods`.

`dane/` jest w `.gitignore`, a jego historię zapisuje `../../zapisz_dane_prywatne.sh`
w prywatnym repozytorium `.git-private`. Wiersze trafiają na wykres wszystkich
wydatków (`../wydatki_razem.py`).

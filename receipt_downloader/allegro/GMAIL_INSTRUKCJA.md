# Zakupy Allegro sprzed 2024 z Gmaila: co zrobić po otrzymaniu eksportu

Ta instrukcja zaczyna się w momencie, gdy Google Takeout przysłał maila z linkiem
do pobrania. Wcześniejsze kroki (etykieta `allegro-eksport` w Gmailu i zlecenie
eksportu) są opisane w README, w sekcji „Zakupy sprzed 2024 z maili (Gmail)”.

## 1. Pobierz eksport

1. Otwórz link z maila od Google („Twoje dane Google są gotowe do pobrania”) i pobierz archiwum `.zip`
   (przy dużym eksporcie kilka: `…-1-001.zip`, `…-1-002.zip`). Link jest ważny około tygodnia.
2. Przenieś archiwa do katalogu:

   ```
   receipt_downloader/allegro/gmail_surowe/
   ```

   Katalog jest w `.gitignore` i nie ma go w `zapisz_dane_prywatne.sh`, więc surowe dane nie trafią
   do żadnego repozytorium. **Nie kładź ich w `dane/`**: ten katalog `zapisz_dane_prywatne.sh` zapisuje
   w całości.

## 2. Zanonimizuj maile

W zwykłym terminalu, nie przez `!` w Claude Code, bo skrypt pyta o dane w ukrytych polach:

```bash
cd receipt_downloader/allegro   # z katalogu głównego repozytorium
uv run anonimizuj_gmail.py --zapisz-dane gmail_surowe/takeout-*.zip   # pytania + zapis w pęku kluczy
uv run anonimizuj_gmail.py gmail_surowe/takeout-*.zip                 # kolejne razy: dane z pęku kluczy
```

- Skrypt sam wypakuje pliki `.mbox` z archiwów do `gmail_surowe/` (kilka archiwów skleja w jeden plik).
- **Eksport sięga wielu lat wstecz, więc odpowiedz na pytania od nowa (`--zapisz-dane`)** i podaj także
  dane z dawnych lat: stare adresy email, stare numery telefonów, poprzednie loginy Allegro
  (po przecinku), a poprzednie adresy (ulica, kod, miasto) przy pytaniu „Inne frazy do ukrycia”.
  Skrypt zna tylko to, co mu podasz. Adresy w typowych sekcjach (dane odbiorcy, dane do faktury,
  punkt odbioru, dane kupujących) ukrywa też bez tego, ale reszty nie.
- Imię, nazwisko i email skrypt proponuje sam (widzisz je częściowo zakryte, np. `J***`). Enter przyjmuje propozycję, a `-` ją pomija.
- Potem podaj telefon, ulicę (bez `ul.` i bez numeru), kod pocztowy, miasto i login Allegro.
  Jeśli mieszkałeś pod kilkoma adresami, drugi adres wpisz przy pytaniu „Inne frazy do ukrycia”, np. `Kwiatowa, 31-123, Kraków`.
- Na końcu skrypt wypisze liczbę maili w kolejnych latach, liczbę podmian i wynik sprawdzenia.
  Sprawdź, czy liczba maili i najstarszy rok zgadzają się z tym, co widać w Gmailu.

**Jeśli skrypt zgłosi pozostałości** (kod wyjścia 2, komunikat „UWAGA”):

```bash
uv run anonimizuj_gmail.py --pokaz-resztki
```

Zobaczysz kontekst, np. nazwisko sklejone z imieniem w linku (`jankowalski`).
Taką frazę wpisz przy pytaniu „Inne frazy do ukrycia” i uruchom skrypt ponownie.
Pozostałości, które są fałszywym alarmem (np. słowo zaczynające się jak Twoje imię), możesz zignorować.

Wynik: `dane/gmail/allegro_gmail.mbox`.

Rozpoznanie (szablony maili w latach, maile, których parser nie zna, adresy, które zostały):

```bash
uv run rozpoznanie_gmail.py
```

Jeśli parser już istnieje, a nowy eksport sięga dalej wstecz, poproś Claude o obsługę szablonów
oznaczonych „??” i o sprawdzenie sekcji z kodami pocztowymi z końca raportu.

## 3. Posprzątaj

Po czystym raporcie usuń surowy eksport:

```bash
rm -r gmail_surowe/
```

Usuń też archiwum `.zip` z Takeout (np. z `~/Pobrane`) i etykietę `allegro-eksport` w Gmailu.
Usunięcie samej etykiety nie usuwa maili.

## 4. Poproś Claude o parser

Uruchom Claude Code w katalogu `receipt_parsing` i wklej poniższy prompt.

---

```text
W receipt_downloader/allegro/dane/gmail/allegro_gmail.mbox jest zanonimizowany eksport
maili od Allegro z Gmaila (z lat sprzed maja 2024 i z maja–czerwca 2024 jako zakładka).
Dane osobowe są w nim zastąpione znacznikami [imię], [nazwisko], [email], [telefon],
[ulica], [kod pocztowy], [miasto], [login], [ukryte] (skrypt anonimizuj_gmail.py).
Chcę odtworzyć z tych maili zakupy na Allegro sprzed maja 2024, bo strona Allegro
starszych zamówień już nie pokazuje.

Zasady:
- Czytaj tylko dane/gmail/allegro_gmail.mbox. Nigdy nie otwieraj gmail_surowe/ ani innych
  plików z surowym eksportem. Jeśli w mboxie zauważysz niezakryte dane osobowe (imię,
  nazwisko, adres, telefon, email), nie cytuj ich. Powiedz mi tylko, w którym mailu
  i jakiego rodzaju, żebym poprawił anonimizację.
- Komentarze, komunikaty i README po polsku, jak w download_purchases.py.
- Nie commituj kodu, dopóki o to nie poproszę. Dane w dane/ zapisuję sam przez
  ./zapisz_dane_prywatne.sh.

Kroki:
1. Rozpoznanie: policz maile według tematu i nadawcy (szablony tematów, z datami
   pierwszego i ostatniego wystąpienia). Ustal, które typy maili to potwierdzenia
   zakupu, które dotyczą płatności, wysyłki, zwrotów i anulowania, a które są
   nieistotne (prośby o ocenę, reklamy). Format maili Allegro zmieniał się przez lata,
   więc pokaż mi listę wariantów szablonów, zanim napiszesz parser.
2. Parser: napisz receipt_downloader/allegro/parsuj_gmail.py. Dla każdego zakupu ma
   wyciągnąć datę, numer zamówienia lub transakcji (jeśli jest), sprzedawcę, nazwę
   produktu, numer oferty, ilość, cenę jednostkową, wartość i koszt dostawy. Zwroty
   i anulowania z maili mają oznaczać odpowiednie pozycje.
   Wynik zapisz w dane/gmail/ w takim samym formacie kolumn jak
   dane/allegro_purchases/items.csv, items_kept.csv i zakupy.csv, z dodatkową kolumną
   źródła (email).
3. Weryfikacja na zakładce: zamówienia z maja–czerwca 2024 są i w mailach, i w danych
   z API (dane/allegro_purchases/). Porównaj je pozycja po pozycji (data, produkt, cena,
   ilość) i pokaż różnice. Popraw parser, zanim przejdziesz dalej.
   Wypisz też maile, których nie udało się sparsować, a wyglądają na zakupy.
4. Połączenie: zaproponuj, jak dołączyć starsze zakupy do wyników Allegro
   (zakupy.csv i wykres wydatki_miesiecznie.png) bez dublowania zakładki. Dane z API
   mają pierwszeństwo, maile uzupełniają tylko okres przed pierwszym zamówieniem z API.
   Zrób to tak, żeby rebuild_outputs() w download_purchases.py dalej działał bez maili,
   a pliki generowane bez danych z Gmaila zostały bajt w bajt takie same (sprawdź to,
   wołając rebuild_outputs() bezpośrednio przez uv run python -c, a nie --rebuild,
   żeby nie robić commitów w .git-private).
5. Dopisz do README Allegro, jak uruchomić parser, i zaktualizuj
   receipt_downloader/analiza_zakupow.md o pełną historię Allegro: tabelę lat,
   powtarzające się zakupy i wnioski, które się zmieniły.
```

#!/usr/bin/env bash
# Pobiera zakupy ze sklepów internetowych, potem rysuje wspólny wykres i zapisuje
# dane w prywatnym repozytorium .git-private.
#
#   ./run_receipts_downloader.sh                  # Allegro, AliExpress, InPost, Amazon, Biedronka
#                                                 # + pytania o pozostałe sklepy
#   ./run_receipts_downloader.sh --wszystkie      # wszystkie sklepy, bez pytań
#   ./run_receipts_downloader.sh galaxus allegro  # tylko wymienione, bez pytań
#
# Na końcu: wykresy wszystkich sklepów (PNG i wydatki_wykresy.html), arkusz
# wydatki_polska.ods i zapis danych w .git-private.
#
# Kolejność: najpierw sklepy, w których logujesz się sam (Leroy Merlin, Galaxus,
# Biedronka, a także sklepy bez danych w systemowym pęku kluczy), potem te, w których
# login i hasło wpisuje skrypt (pęk kluczy), na końcu te bez logowania (InPost,
# ricardo, Zalando: przebudowa z zaimportowanych plików). Dzięki temu logujesz się na
# początku, a resztę skrypt robi bez Ciebie. Logowanie jest potrzebne tylko wtedy,
# gdy sesja w profilu przeglądarki wygasła (każdy skrypt czeka na nie 5 minut).
# Błąd jednego sklepu nie przerywa pozostałych, na końcu jest podsumowanie.
set -uo pipefail
cd "$(dirname "$0")/receipt_downloader"
HERE=$(pwd)

DOMYSLNE=(allegro aliexpress inpost amazon biedronka)
POZOSTALE=(galaxus leroymerlin ricardo zalando)
declare -A NAZWA=(
  [allegro]="Allegro" [aliexpress]="AliExpress" [inpost]="InPost Buy (maile *.eml)"
  [amazon]="Amazon" [biedronka]="Biedronka (e-paragony)" [galaxus]="Galaxus / Digitec"
  [leroymerlin]="Leroy Merlin" [ricardo]="ricardo.ch (przebudowa z importu)"
  [zalando]="Zalando (przebudowa z importu)"
)

# --- które sklepy --------------------------------------------------------------
if [ $# -eq 0 ]; then
  SKLEPY=("${DOMYSLNE[@]}")
  echo "Pobieram: ${DOMYSLNE[*]}"
  for s in "${POZOSTALE[@]}"; do
    odp=""
    [ -t 0 ] && read -r -p "Pobrać też ${NAZWA[$s]}? [t/N] " odp
    case ${odp,,} in t|tak|y|yes) SKLEPY+=("$s") ;; esac
  done
elif [ "$1" = "--wszystkie" ]; then
  SKLEPY=("${DOMYSLNE[@]}" "${POZOSTALE[@]}")
else
  SKLEPY=()
  for s in "$@"; do
    if [ -n "${NAZWA[$s]:-}" ]; then SKLEPY+=("$s")
    else echo "Nieznany sklep: $s (znane: ${DOMYSLNE[*]} ${POZOSTALE[*]})"; exit 2; fi
  done
fi

# --- kolejność: najpierw logowanie ręczne ----------------------------------------
w_peku_kluczy() {  # czy login sklepu jest w systemowym pęku kluczy
  uv run -q --project "$HERE/allegro" python -c "
import sys, keyring
sys.exit(0 if keyring.get_password('receipt_parsing-$1', '__login__') else 1)" 2>/dev/null
}
grupa() {  # 1 = logujesz się sam, 2 = dane z pęku kluczy, 3 = bez logowania
  case $1 in
    leroymerlin|biedronka) echo 1 ;;  # kod z maila / weryfikacja Cloudflare
    allegro|aliexpress|amazon|galaxus) w_peku_kluczy "$1" && echo 2 || echo 1 ;;
    *) echo 3 ;;
  esac
}
declare -A GRUPA
for s in "${SKLEPY[@]}"; do GRUPA[$s]=$(grupa "$s"); done
KOLEJNOSC=()
for g in 1 2 3; do
  for s in "${SKLEPY[@]}"; do [ "${GRUPA[$s]}" = $g ] && KOLEJNOSC+=("$s"); done
done
echo
echo "Kolejność (najpierw sklepy, w których logujesz się sam, jeśli sesja wygasła):"
for s in "${KOLEJNOSC[@]}"; do
  case ${GRUPA[$s]} in
    1) opis="logujesz się sam" ;; 2) opis="dane z pęku kluczy" ;; *) opis="bez logowania" ;;
  esac
  printf '  %-12s %s\n' "$s" "$opis"
done

# --- pobieranie ----------------------------------------------------------------
declare -A WYNIK
uruchom() {  # uruchom <sklep> <polecenie...>
  local sklep=$1; shift
  echo
  echo "=================== $sklep ==================="
  if (cd "$HERE/$sklep" && uv sync -q && "$@"); then
    WYNIK[$sklep]="OK"
  else
    WYNIK[$sklep]="BŁĄD (kod $?)"
  fi
}

for s in "${KOLEJNOSC[@]}"; do
  case $s in
    biedronka)   uruchom biedronka uv run download_receipts.py ;;
    galaxus)     if [ "${GRUPA[$s]}" = 2 ]; then uruchom galaxus uv run download_purchases.py --keyring
                 else uruchom galaxus uv run download_purchases.py; fi ;;
    allegro|amazon|aliexpress|leroymerlin)
                 uruchom "$s" uv run download_purchases.py ;;
    ricardo|zalando)  # tylko import tekstu skopiowanego z przeglądarki
                 uruchom "$s" uv run download_purchases.py --rebuild ;;
    inpost)
      shopt -s nullglob
      maile=(inpost/*.eml)
      shopt -u nullglob
      if [ ${#maile[@]} -gt 0 ]; then
        uruchom inpost uv run download_purchases.py --import "${maile[@]#inpost/}"
      else
        uruchom inpost uv run download_purchases.py --rebuild
      fi ;;
  esac
done

echo
echo "=================== wykresy i arkusz wszystkich sklepów ==================="
uv run -q --with plotly --project allegro python wydatki_razem.py   # PNG i HTML (Plotly)
uv run -q --with openpyxl --project allegro python wydatki_polska.py  # wydatki_polska.ods
"$HERE/../zapisz_dane_prywatne.sh" "run_receipts_downloader $(date '+%Y-%m-%d %H:%M')"

echo
echo "Podsumowanie:"
for s in "${KOLEJNOSC[@]}"; do printf '  %-12s %s\n' "$s" "${WYNIK[$s]}"; done

#!/usr/bin/env bash
# Zapisuje (commituje) dane osobowe projektu w prywatnym, lokalnym repo .git-private
# (bez remote - nic nie wychodzi poza ten komputer). Kod jest w zwykłym .git.
#
#   ./zapisz_dane_prywatne.sh ["opis zmian"]
#
# Podgląd historii:  git --git-dir=.git-private log --stat
set -euo pipefail
cd "$(dirname "$0")"
G=(git --git-dir=.git-private --work-tree=.)

# katalogi i pliki z danymi osobowymi (zdjęcia paragonów, pobrane zakupy, wyniki)
DANE=(
  "paragony"
  "paragony stare"
  "archives"
  "denner" "lidl" "lidl_wyrazne" "migros"
  "output_data"
  "receipt_downloader/biedronka/biedronka_receipts_jsons"
  "receipt_downloader/biedronka/biedronka_receipts_parsed"
  "receipt_downloader/biedronka/analiza_wydatkow.md"
  receipt_downloader/biedronka/wydatki_*.png   # wykresy tygodniowy i miesięczny
  "receipt_downloader/allegro/dane"
  "receipt_downloader/amazon/dane"
  "receipt_downloader/aliexpress/dane"
  "receipt_downloader/ricardo/dane"
  "receipt_downloader/galaxus/dane"
  "receipt_downloader/inpost/dane"
  "receipt_downloader/leroymerlin/dane"
  "receipt_downloader/zalando/dane"
  "receipt_downloader/reczne/dane"   # zakupy dopisywane ręcznie
  receipt_downloader/analiza_*.md   # wszystkie analizy (bez cudzysłowu: wzorzec)
  receipt_downloader/wydatki_*.png   # wykresy wszystkich sklepów razem
  receipt_downloader/wydatki_*.csv   # tabela do wykresów z 12 miesięcy
  receipt_downloader/wydatki_*.html  # te same wykresy w Plotly
  receipt_downloader/wydatki_*.ods   # arkusz wydatków w Polsce
)
# nigdy: hasła, sesje przeglądarek, pliki tymczasowe
POMIN=(
  ':(exclude,glob)**/credentials.json'
  ':(exclude,glob)**/.browser_profile/**'
  ':(exclude,glob)**/__pycache__/**'
  ':(exclude,glob)**/*.pyc'
  ':(exclude,glob)**/*.part'
  ':(exclude,glob)**/takeout-*.zip'   # surowy eksport z Google Takeout
)

ISTNIEJACE=()
for p in "${DANE[@]}"; do [ -e "$p" ] && ISTNIEJACE+=("$p"); done
"${G[@]}" add -f -A -- "${ISTNIEJACE[@]}" "${POMIN[@]}"
if "${G[@]}" diff --cached --quiet; then
  echo "Dane bez zmian."
  exit 0
fi
"${G[@]}" diff --cached --shortstat
"${G[@]}" commit -q -m "${1:-dane $(date '+%Y-%m-%d %H:%M')}"
"${G[@]}" log --oneline -1

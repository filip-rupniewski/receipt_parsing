"""Wykres rocznych wydatków we wszystkich sklepach razem (Allegro, AliExpress, ricardo.ch,
Galaxus, Amazon, InPost Buy), z podziałem kolumn na sklepy. Czyta gotowe zakupy.csv każdego sklepu
(Allegro bez pozycji z etykietami) i zapisuje wydatki_roczne_sklepy.png obok
tego skryptu. Uruchomienie: uv run --project allegro python wydatki_razem.py"""
import csv
from pathlib import Path

import common

HERE = Path(__file__).resolve().parent
SOURCES = [HERE / "allegro/dane/allegro_purchases/zakupy.csv",
           HERE / "aliexpress/dane/aliexpress_purchases/zakupy.csv",
           HERE / "amazon/dane/amazon_purchases/zakupy.csv",
           HERE / "ricardo/dane/ricardo_purchases/zakupy.csv",
           HERE / "galaxus/dane/galaxus_purchases/zakupy.csv",
           HERE / "inpost/dane/inpost_purchases/zakupy.csv"]
OUT = HERE / "wydatki_roczne_sklepy.png"

if __name__ == "__main__":
    rows = []
    for path in SOURCES:
        if path.exists():
            with open(path, newline="", encoding="utf-8") as f:
                rows += list(csv.DictReader(f))
        else:
            print(f"Brak {path} - pomijam")
    common.write_yearly_chart(rows, OUT, "", title="Wydatki w sklepach internetowych w kolejnych latach")
    print(f"Zapisano {OUT}")

# Receipt OCR Processor

## Wszystkie zakupy z internetu za jednym zamachem

```
./run_receipts_downloader.sh                   # Allegro, AliExpress, InPost, Amazon, Biedronka + pytania o resztę
./run_receipts_downloader.sh --wszystkie       # wszystkie sklepy, bez pytań
./run_receipts_downloader.sh galaxus allegro   # tylko wymienione, bez pytań
```

Domyślnie skrypt pobiera Allegro, AliExpress, InPost Buy, Amazon i Biedronkę (e-paragony),
a potem pyta o każdy z pozostałych sklepów (Galaxus/Digitec, Leroy Merlin, ricardo.ch, Zalando). Odpowiedź
„t” dodaje sklep, Enter go pomija. Na koniec rysuje wykresy wszystkich sklepów razem (`receipt_downloader/wydatki_roczne_sklepy.png`,
`wydatki_miesieczne_12m.png` i `wydatki_tygodniowe_12m.png` za ostatnie 12 miesięcy, z Biedronką,
liczby w `wydatki_12m.csv`, te same wykresy interaktywnie w Plotly: `wydatki_wykresy.html`)
oraz arkusz `receipt_downloader/wydatki_polska.ods`,
zapisuje dane w `.git-private` i wypisuje, który sklep się udał.

**Kolejność:** najpierw sklepy, w których logujesz się sam, potem te, w których dane wpisuje
skrypt, na końcu te bez logowania. Logujesz się więc na początku, a resztę skrypt robi bez Ciebie.
Przed startem skrypt wypisuje tę kolejność.

| Grupa | Sklepy |
|---|---|
| logujesz się sam (jeśli sesja wygasła) | Leroy Merlin (kod z maila), Biedronka (Cloudflare) oraz Allegro, AliExpress, Amazon i Galaxus, jeśli nie mają danych w pęku kluczy |
| dane z pęku kluczy (`--save-credentials` w danym sklepie) | Allegro, AliExpress, Amazon, Galaxus; skrypt sam wpisuje login i hasło i wysyła formularz, Ciebie woła tylko przy captchy albo kodzie |
| bez logowania | InPost Buy (sam importuje maile `*.eml` z `receipt_downloader/inpost/`), ricardo.ch i Zalando (przebudowa z zaimportowanego tekstu) |

- Przy każdym sklepie z przeglądarką otwiera się jej okno. Każdy skrypt czeka na logowanie 5 minut.
- Błąd jednego sklepu nie przerywa pozostałych.
- Pierwsza konfiguracja każdego sklepu i jego opcje (np. `--full`) są w
  `receipt_downloader/<sklep>/README.md`.

Czego skrypt nie zrobi sam:

| Źródło | Co zrobić ręcznie |
|---|---|
| ricardo.ch | skopiuj listę „Purchased” z przeglądarki, `uv run download_purchases.py --import plik.txt` (`receipt_downloader/ricardo/README.md`) |
| Zalando | skopiuj stronę zamówienia z Firefoksa (Ctrl+A, Ctrl+C) do pliku, `uv run download_purchases.py --import plik.txt` (`receipt_downloader/zalando/README.md`) |
| InPost Buy | zapisz maile z potwierdzeniami jako `*.eml` w `receipt_downloader/inpost/` |
| Allegro sprzed 2024 | eksport maili z Gmaila, `receipt_downloader/allegro/GMAIL_INSTRUKCJA.md` |
| zakupy bez strony (fryzjer, gotówka) | dopisz wiersz w `receipt_downloader/reczne/dane/zakupy.csv` (`receipt_downloader/reczne/README.md`) |
| wydatki za granicą | dopisz wiersz w `receipt_downloader/reczne/dane/zakupy_zagranica.csv` (zakładka „inne_zagranica”) |

### Arkusz `wydatki_polska.ods`

Wydatki w Polsce od 1.09.2026 w układzie arkusza „porównanie sklepów.ods” ze Szwajcarii
(`uv run --with openpyxl --project allegro python receipt_downloader/wydatki_polska.py`,
inny początek: `--od RRRR-MM-DD`). Powstaje od nowa przy każdym pobraniu, więc poprawki
wpisuj do źródeł, nie do arkusza. Potrzebny LibreOffice (`soffice`).

| Zakładka | Zawartość |
|---|---|
| jedzenie | e-paragony Biedronki (nazwa czytelna, kategoria, cena za kg/l/szt) |
| inne | sklepy internetowe i `reczne/dane/zakupy.csv` (dostawa i cło w osobnej kolumnie) |
| inne_zagranica | `reczne/dane/zakupy_zagranica.csv`, ricardo.ch i Galaxus |
| grupowanie po produkcie | jedzenie po produkcie i po kategorii, ile tygodniowo |
| grupowanie po sklepie | suma, dostawa, liczba pozycji, pierwszy i ostatni zakup |
| miesięcznie | jedzenie, inne, inne_zagranica, razem, dziennie; średnia, mediana, suma |
| porównanie | mediana ceny za kg/l/szt w Biedronce i w Szwajcarii (ostatnie 12 miesięcy przed przeprowadzką, z zakładki „jedzenie” szwajcarskiego arkusza, po kursie NBP); pary produktów w `receipt_downloader/porownanie_produkty.csv` (wyrażenia regularne, można dopisywać) |

Szwajcarski arkusz jest czytany z MEGAsync, inną ścieżkę podaje zmienna `WYDATKI_CH_ODS`.

A Python script to automatically extract itemized data from shopping receipt images using Optical Character Recognition (OCR). It processes images from different shops (Denner, Lidl), parses the text for products and prices, applies a multi-layered correction system, and outputs the structured data into a single CSV file.

Diagram showing the flow: 

Image files -> Preprocessing -> OCR (with caching) -> Text Parsing -> Data Correction -> Final CSV Output

## Key Features

- **Multi-Shop Support:** Includes dedicated parsing logic for different supermarket receipt formats (currently **Denner** and **Lidl**).
- **Image Pre-processing:** Automatically enhances receipt images for better OCR accuracy (grayscale, inversion for dark backgrounds, Otsu's binarization).
- **OCR with Caching:** Uses the Tesseract engine to extract text and saves the result in an `ocr_cache` directory. Subsequent runs on the same image are instantaneous, avoiding re-processing.
- **Intelligent Parsing:** Uses shop-specific regular expressions to identify individual items, prices, sizes, and discounts from raw text.
- **Advanced Data Correction:**
  - **Product Corrections (`product_name_corrections.csv`):** Fixes common OCR errors in product names and fills in missing sizes.
  - **Standard Sizes (`standard_sizes.csv`):** Defines default sizes for products, enabling the script to calculate total volume for multi-buy items (e.g., `3 x Milk`).
  - **Manual Overrides (`manual_dates.csv`, `manual_input.csv`):** Allows for manual entry of entire items or overriding incorrect dates for specific receipts.
- **Heuristic Data Enrichment:** "Naively" fills in missing price or size data for an item by looking up the price-per-unit from historical purchases of the same item.
- **Structured CSV Output:** Saves all extracted data into a clean, timestamped CSV file, sorted chronologically. An optional translated version can also be generated.
- **Correction Template Generation:** Automatically creates a CSV template (`product_name_correction_template.csv`) with all unique product names to make adding correction rules easy.
- **Debug Mode:** An optional `--debug` flag saves the pre-processed images and raw OCR text for troubleshooting.

## Technologies Used

- **Python 3**
- **OpenCV (`opencv-python`):** For all image processing tasks.
- **Tesseract OCR Engine:** The core OCR engine.
- **Pytesseract (`pytesseract`):** A Python wrapper for Tesseract.
- **NumPy:** For numerical operations and image data handling.

## Setup and Installation

### 1. Prerequisites

You must have the Tesseract OCR engine installed on your system. It is a separate program that `pytesseract` calls.

- **Windows:** Download and run the installer from [Tesseract at UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki). Make sure to add the Tesseract installation directory to your system's `PATH` environment variable.
- **macOS:** Install via Homebrew: `brew install tesseract`
- **Linux (Debian/Ubuntu):** The script uses German and English language packs. Install them with Tesseract:
  `sudo apt update && sudo apt install tesseract-ocr tesseract-ocr-deu tesseract-ocr-eng`

### 2. Installation Steps

1. **Clone the repository:**
   
   ```bash
   git clone https://github.com/your-username/your-repo-name.git
   cd your-repo-name
   ```

2. **Create and activate a virtual environment (recommended):**
   
   ```bash
   # For Linux/macOS/Windows
   uv init
   ```

3. **Install the required Python packages:**
   *(Assuming you have a `requirements.txt` file)*
   
   ```bash
   uv add opencv-python pytesseract numpy
   ```

## How to Use

### 1. Directory Structure

The script is designed to work with a specific directory structure. It will create these directories automatically if they don't exist.

```
your_project_folder/
├── your_receipts/          <-- Put your receipt images here
│   ├── receipt1.jpg
│   └── receipt2.png
├── correction_files/       <-- All manual data and correction CSV files
│   ├── product_name_corrections.csv
│   ├── standard_sizes.csv
│   ├── manual_dates.csv
│   ├── manual_input.csv
│   └── polish_translations.csv
├── ocr_cache/              <-- Cached raw text from OCR is stored here
├── output_data/            <-- The final CSV outputs will be saved here
├── preprocessed_images/    <-- Saved here if you use --debug mode
└── process_receipts.py     <-- The main script
```

### 2. Running the Script

Execute the script from your terminal. You must specify the input path (a single image or a directory) and the shop it's from.

**To process a single image from Denner:**

```bash
uv run main.py path/to/your_receipts/receipt1.jpg --shop denner
```

**To process an entire directory of Lidl receipts:**

```bash
uv run main.py path/to/your_receipts/ --shop lidl
```

**To run in debug mode:**

```bash
uv run main.py path/to/your_receipts/ --shop denner --debug
```

### 3. The Correction & Data Workflow

The script's power comes from its ability to learn from corrections via several CSV files in the `correction_files/` directory.

1. **First Run:** Run the script on your images. It may have errors in product names or fail to find dates.
2. **Generate Template:** The script will create `correction_files/product_name_correction_template.csv`. This file contains every unique product name it found.
3. **Add Your Corrections:**
   - **`product_name_corrections.csv`**: Rename the template to this. Open it and fill in the `correct product name` and `correct size` columns for any misidentified items. A `-` in the `correct product name` column will cause the item to be deleted from the output.
   - **`standard_sizes.csv`**: To help parse multi-buy items (e.g., `3 x 2.50`), add the product's correct name and its standard size (in kg or L) here.
   - **`manual_dates.csv`**: If the script can't find a date for an image, add an entry here mapping the filename to the correct date (e.g., `receipt1.jpg;24.12.2023`).
   - **`manual_input.csv`**: If an item was missed entirely, you can add it manually to this file, and it will be merged into the final output.
4. **Re-run the Script:** Run the script again. It will now load all your rules and overrides, resulting in much cleaner and more complete data.

## Output

- **Primary CSV File:** A file named `receipt_data_YYYY-MM-DD_HH-MM-SS.csv` will be created in the `output_data` directory. It contains all the processed items, sorted by date.
- **Translated CSV File (Optional):** If you provide a `polish_translations.csv` file, a second output `polish_receipt_data_... .csv` will be created with product names translated.
- **Console Output:** You will see a progress log, a preview of the first 20 processed items, a final summary of product counts, and performance metrics.

## Receipt Extraction & Preprocessing

For images containing multiple receipts or receipts with complex rotations, a dedicated extraction script is provided. This script handles:

- **Automatic Multi-Receipt Detection**: Finds all receipt regions in a single high-resolution image.
- **Perspective Unwarping**: Uses 4-vertex detection to square up each receipt into a clean, level rectangle.
- **Reading Order Sorting**: Automatically sorts extracted receipts from top-to-bottom and left-to-right.

### How to Use the Extractor

Run `extracting_receipts.py` before the main OCR process if you have photos with multiple receipts:

```bash
python3 extracting_receipts.py --input "path/to/multiple_receipts.jpg" --output "extracted_receipts_folder"
```

The script will:

1. Save individual unwarped crops as `receipt_001.jpg`, `receipt_002.jpg`, etc. in the output folder.
2. Generate a `debug_boxes.jpg` file showing the detected boundaries and their processing order.

---

## Future Improvements (TODO)

- [x] Add a mechanism for purely manual entries (`manual_input.csv`).
- [x] Implement robust multi-receipt extraction and unwarping (`extracting_receipts.py`).
- [ ] Expand support for additional supermarket receipt formats (e.g., Coop, Migros).
- [ ] correct detection of: Cashew Peanut Mix Hot-Ch    0,2    2,79    13,95    lidl
- [ ] correct weight. Now it is in grams

## Dane osobowe: prywatne repozytorium `.git-private`

Zdjęcia paragonów, pobrane zakupy i wyniki są w `.gitignore`, więc nie trafiają na
GitHub. Ich historia jest zapisywana w osobnym, lokalnym repozytorium `.git-private`
w katalogu głównym projektu. To repozytorium nie ma remote. Śledzi tylko katalogi
z danymi wymienione w `zapisz_dane_prywatne.sh`: `paragony/`, `paragony stare/`,
`archives/`, `denner/`, `lidl/`, `lidl_wyrazne/`, `migros/`, `output_data/`, pobrane
paragony Biedronki i katalogi `receipt_downloader/<sklep>/dane/` (Allegro, Amazon,
AliExpress, ricardo, Galaxus, InPost, Leroy Merlin, Zalando i zakupy dopisane ręcznie w `reczne/`).
Nigdy nie zapisuje haseł (`credentials.json`), sesji przeglądarek ani cache.

```
./zapisz_dane_prywatne.sh "opis zmian"   # zapisz bieżący stan danych
git --git-dir=.git-private log --stat     # historia
git --git-dir=.git-private status         # zmiany w już śledzonych plikach
```

Skrypty Allegro, Amazona i AliExpress same robią commit swoich danych po każdym pobraniu. Pozostałe dane zapisujesz
skryptem powyżej. Nowy katalog z danymi trzeba dopisać do listy `DANE` w skrypcie.
Repozytorium jest na tym samym dysku, więc to historia, a nie kopia zapasowa. Kopię
zrobisz np. przez `git clone --bare .git-private /inny/dysk/receipt_dane.git`.


"""
Tryb rozpoznania (--discover) dla sklepów, których strony jeszcze nie znamy
(ricardo.ch, galaxus.ch). Skrypt otwiera przeglądarkę z osobnym profilem,
a Ty logujesz się i przeglądasz listę zamówień. Każda strona sklepu zapisuje się
do katalogu `discovery/` (uproszczony HTML, dane startowe Next.js, zrzut ekranu),
a wszystkie odpowiedzi JSON sklepu trafiają do network_log.json. Na tej
podstawie pisze się parser właściwego pobierania.

Z odpowiedzi JSON usuwamy telemetrię i dane osobowe (imiona, adresy, telefony,
e-maile, numery kont, tokeny). Zrzuty ekranu mogą je nadal zawierać, dlatego
katalog ma uprawnienia 700 i jest w .gitignore sklepu.

Przeglądarka: Chromium z Playwright albo zainstalowana przeglądarka oparta na
Chromium (BROWSERS, np. Brave). Strony logowania z zabezpieczeniem przed botami
(np. ricardo.ch: „Sicherheitsabfrage konnte nicht geladen werden”) częściej
przepuszczają zwykłą przeglądarkę niż „Chrome for Testing” z Playwright.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import BrowserContext, Page, Response, sync_playwright

import common

# nazwa dla --browser -> plik wykonywalny (None = Chromium z Playwright)
BROWSERS = {"chromium": None, "brave": "brave-browser", "chrome": "google-chrome",
            "thorium": "thorium-browser"}


def browser_executable(name: str) -> str | None:
    if BROWSERS.get(name) is None:
        return None
    exe = shutil.which(BROWSERS[name])
    if exe is None:
        sys.exit(f"Nie znaleziono przeglądarki {name} ({BROWSERS[name]}).")
    return exe


# --------------------------------------------------------------------------- #
# Odpowiedzi JSON: bez telemetrii i danych osobowych
# --------------------------------------------------------------------------- #
TELEMETRY_RE = re.compile(r"analytics|tracking|telemetry|beacon|monitor|metrics|log(?:ger|s)?\b|"
                          r"doubleclick|google|facebook|hotjar|optimizely|datadog|sentry|"
                          r"didomi|consent|adserver|/ads?/", re.I)
# klucze z danymi osobowymi: wartość zastępujemy znacznikiem (klucz zostaje,
# żeby było widać strukturę odpowiedzi)
PERSONAL_KEY_RE = re.compile(
    r"^(?:first_?name|last_?name|full_?name|name_?(?:first|last)|surname|given_?name|"
    r"family_?name|street|street_?(?:name|number)|address(?:_?line\d?)?|house_?number|zip|"
    r"zip_?code|postal_?code|post_?code|city|town|phone|phone_?number|mobile|e_?mail|"
    r"email_?address|iban|account_?number|card_?number|birth_?date|date_?of_?birth|"
    r"access_?token|refresh_?token|id_?token|token|password|session_?id)$", re.I)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
# numer telefonu: +41 79 123 45 67 albo zamaskowany przez stronę XXXXXXXX1234
PHONE_RE = re.compile(r"\+\d[\d \-]{7,}\d|X{4,}\d{2,4}")


def mask_text(text: str) -> str:
    return PHONE_RE.sub("[tel]", EMAIL_RE.sub("[e-mail]", text))


def scrub(node):
    """Kopia JSON bez danych osobowych (klucze z PERSONAL_KEY_RE, e-maile, telefony)."""
    if isinstance(node, dict):
        return {k: ("[ukryte]" if PERSONAL_KEY_RE.match(k) and v not in (None, "", [], {})
                    and not isinstance(v, (dict, list)) else scrub(v))
                for k, v in node.items()}
    if isinstance(node, list):
        return [scrub(v) for v in node]
    if isinstance(node, str):
        return mask_text(node)
    return node


def on_host(url: str, host: str) -> bool:
    return (urlparse(url).hostname or "").endswith(host)


def response_json(resp: Response, host: str):
    """Treść odpowiedzi JSON z domeny `host` albo None (inne domeny, telemetria)."""
    try:
        if not on_host(resp.url, host) or TELEMETRY_RE.search(resp.url):
            return None
        if "json" not in (resp.headers.get("content-type") or ""):
            return None
        return scrub(resp.json())
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Logowanie
# --------------------------------------------------------------------------- #
EMAIL_SELECTORS = ["input[type=email]", "input[name=email]", "input[name=username]",
                   "input[autocomplete=username]", "input[autocomplete=email]", "input#email",
                   "input#username"]
PASSWORD_SELECTORS = ["input[type=password]", "input[name=password]"]
MAX_FILLS = 3  # ile razy najwyżej wpisujemy to samo pole


def fill_login(page: Page, creds: common.LazyCredentials, counts: Counter) -> list[str]:
    """Wpisuje e-mail i hasło w widoczne pola (także w ramkach), jeśli trzeba."""
    filled = []
    for frame in page.frames:
        try:
            pwd = common.visible_field(frame, PASSWORD_SELECTORS)
            mail = common.visible_field(frame, EMAIL_SELECTORS)
        except Exception:
            continue
        if pwd is None and mail is None:
            continue
        user, password = creds.get()
        for name, field, value in (("e-mail", mail, user), ("hasło", pwd, password)):
            try:
                if field is None or counts[name] >= MAX_FILLS or field.input_value() == value:
                    continue
                counts[name] += 1
                if common.type_checked(frame, field, value):
                    filled.append(name)
            except Exception:
                continue
    return filled


# --------------------------------------------------------------------------- #
# Zapis stron
# --------------------------------------------------------------------------- #
# Ze strony zostaje tylko jej treść: bez skryptów, stylów, obrazków (z obrazków
# zostaje `alt`), z linków znika część po „?”. Osobno zapisujemy dane startowe
# strony (Next.js: <script id="__NEXT_DATA__">), bo w nich często jest cała lista.
SIMPLIFY_JS = r"""
() => {
  const root = document.body.cloneNode(true);
  root.querySelectorAll('script,style,noscript,svg,iframe,link,meta,template,canvas,video,' +
    'input[type=hidden],footer').forEach(e => e.remove());
  const keep = new Set(['class', 'href', 'alt', 'title', 'aria-label', 'role', 'data-testid']);
  for (const el of [root, ...root.querySelectorAll('*')]) {
    for (const a of [...el.attributes]) {
      if (!keep.has(a.name)) { el.removeAttribute(a.name); continue; }
      if (a.name === 'href') {
        try { const u = new URL(a.value, location.href); el.setAttribute('href', u.host + u.pathname); }
        catch (e) { el.removeAttribute('href'); }
      }
    }
  }
  return root.outerHTML;
}
"""
NEXT_DATA_JS = "() => { const s = document.querySelector('#__NEXT_DATA__'); " \
               "return s ? s.textContent : null; }"


def _slug(text: str) -> str:
    return re.sub(r"[^\w-]+", "_", text).strip("_")[:60] or "start"


class Snapshots:
    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.urls: dict[str, str] = {}

    def save(self, page: Page, label: str) -> None:
        n = len(self.urls) + 1
        name = f"{n:02d}_{_slug(label)}"
        html = page.evaluate(SIMPLIFY_JS)
        html = mask_text(re.sub(r">\s+<", "><", re.sub(r"\s+", " ", html)))
        (self.out_dir / f"{name}.simple.html").write_text(html, encoding="utf-8")
        data = page.evaluate(NEXT_DATA_JS)
        if data:
            try:
                data = json.dumps(scrub(json.loads(data)), ensure_ascii=False, indent=1)
            except ValueError:
                data = mask_text(data)
            (self.out_dir / f"{name}.next_data.json").write_text(data, encoding="utf-8")
        page.screenshot(path=str(self.out_dir / f"{name}.png"), full_page=True)
        self.urls[name] = page.url.split("?")[0]
        print(f"  zapisano {name} ({urlparse(page.url).path})")


def discover(context: BrowserContext, host: str, out_dir: Path, instructions: str,
             creds: common.LazyCredentials | None, max_s: int = 1800) -> None:
    """Zapisuje każdą otwartą stronę z domeny `host` i wszystkie jej odpowiedzi JSON
    do `out_dir`, dopóki nie naciśniesz Enter (najwyżej `max_s` sekund)."""
    out_dir.mkdir(exist_ok=True)
    out_dir.chmod(0o700)
    bodies: list[dict] = []

    def on_response(resp: Response) -> None:
        body = response_json(resp, host)
        if body is not None:
            req = resp.request
            entry = {"url": resp.url.split("?")[0], "query": urlparse(resp.url).query,
                     "method": req.method, "status": resp.status, "body": body}
            if req.method == "POST":  # np. GraphQL: nazwa zapytania jest w treści
                try:
                    entry["request"] = scrub(req.post_data_json)
                except Exception:
                    pass
            bodies.append(entry)
    context.on("response", on_response)
    snaps = Snapshots(out_dir)

    def save_log() -> None:
        (out_dir / "network_log.json").write_text(
            json.dumps(bodies, ensure_ascii=False, indent=1), encoding="utf-8")
        (out_dir / "urls.json").write_text(
            json.dumps(snaps.urls, ensure_ascii=False, indent=1), encoding="utf-8")

    finished = threading.Event()
    threading.Thread(target=lambda: (input(), finished.set()), daemon=True).start()
    print(instructions + "\nKażda strona zapisuje się sama po załadowaniu. "
          "Naciśnij Enter w terminalu, żeby zakończyć.")
    known: dict[str, int] = {}  # url -> liczba odpowiedzi JSON przy ostatnim zapisie
    counts: Counter = Counter()
    deadline = time.time() + max_s
    try:
        while time.time() < deadline and not finished.is_set():
            for pg in [p for p in context.pages if not p.is_closed()]:
                try:
                    if creds is not None:
                        for f in fill_login(pg, creds, counts):
                            print(f"  wpisano {f} - kliknij przycisk logowania")
                    url = pg.url
                    if not on_host(url, host) or common.visible_field(pg, PASSWORD_SELECTORS):
                        continue
                    pg.wait_for_load_state("load", timeout=3000)
                    # ponowny zapis tej samej strony, gdy doszły nowe odpowiedzi
                    # (przewijanie listy doładowuje kolejne pozycje)
                    if url in known and len(bodies) - known[url] < 3:
                        continue
                    pg.wait_for_timeout(2500)
                    known[url] = len(bodies)
                    snaps.save(pg, urlparse(url).path)
                except Exception as e:
                    print(f"  (nie zapisano strony: {e.__class__.__name__})")
            save_log()
            time.sleep(1.5)
    finally:
        save_log()
    print(f"\nZapisano {len(snaps.urls)} stron i {len(bodies)} odpowiedzi JSON do "
          f"{out_dir}/. Odpowiedzi według adresu:")
    for url, n in Counter(b["url"] for b in bodies).most_common(25):
        print(f"  {n:4d}  {url}")


def wait_for_tab(port: int, url_part: str, message: str, max_s: int = 900) -> None:
    """Czeka (bez podłączania Playwrighta, tylko HTTP DevTools), aż któraś karta
    będzie miała w adresie `url_part`. Strony z ochroną przed botami (np. Akamai na
    zalando.pl) odrzucają logowanie, gdy do przeglądarki jest podłączony Playwright."""
    print(message)
    deadline = time.time() + max_s
    while time.time() < deadline:
        tab = common.current_tab(port)
        if tab is None:
            sys.exit("Przeglądarka została zamknięta.")
        if url_part in tab.get("url", ""):
            print("  jesteś na właściwej stronie - podłączam się")
            return
        time.sleep(2)
    sys.exit("Nie doczekano się zalogowania.")


def run(profile_dir: Path, port: int, start_url: str, host: str, out_dir: Path,
        instructions: str, creds: common.LazyCredentials | None, browser: str,
        attach_on_url: str | None = None) -> None:
    """Uruchamia przeglądarkę, podłącza się przez CDP i zbiera strony (discover).
    Inna przeglądarka niż Chromium z Playwright dostaje osobny profil
    (np. .browser_profile_brave), bo profile różnych wersji Chromium się gryzą.
    `attach_on_url`: podłącz się dopiero, gdy adres karty zawiera ten fragment
    (logujesz się w przeglądarce, do której nic nie jest podłączone)."""
    if BROWSERS.get(browser) is not None:
        profile_dir = profile_dir.with_name(f"{profile_dir.name}_{browser}")
    proc = common.start_browser(profile_dir, port, start_url, browser_executable(browser))
    try:
        if attach_on_url:
            wait_for_tab(port, attach_on_url,
                         f"Zaloguj się w oknie przeglądarki i otwórz stronę z „{attach_on_url}” "
                         "w adresie. Do tego czasu skrypt nie jest podłączony do przeglądarki.")
        with sync_playwright() as p:
            b = p.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
            discover(b.contexts[0], host, out_dir, instructions, creds)
    finally:
        proc.terminate()

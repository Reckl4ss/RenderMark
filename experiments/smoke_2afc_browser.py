"""Play the participant ZIP over localhost and validate a blinded download."""

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

import json
import mimetypes
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zipfile import ZipFile

from playwright.sync_api import sync_playwright
from analyze_2afc_study import DEFAULT_KEY, decode

ZIP = DEFAULT_KEY.parent.parent / "participants.zip"
FORBIDDEN = re.compile(r"rendermark|videoseal|pixelseal|trustmark|answer_key|unified", re.I)


def run():
    expected = {"index.html", "app.js", "study.js", "style.css"}
    expected.update(f"clips/trial_{i:02d}_{s}.mp4" for i in range(1, 25) for s in "xy")
    with ZipFile(ZIP) as z:
        assert set(z.namelist()) == expected and len(z.namelist()) == len(expected)
        files = {name: z.read(name) for name in expected}
    for name, data in files.items():
        if not name.endswith(".mp4"):
            assert not FORBIDDEN.search(data.decode())
        assert data == (DEFAULT_KEY.parent / name).read_bytes(), f"Stale ZIP entry: {name}"
    requests, errors = set(), []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            name = self.path.lstrip("/") or "index.html"
            requests.add(name)
            if name not in files:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-type", mimetypes.guess_type(name)[0])
            self.send_header("Content-length", str(len(files[name])))
            self.end_headers()
            self.wfile.write(files[name])

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, sync_playwright() as pw:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        browser = pw.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 1366, "height": 768})
            page.set_default_timeout(8000)
            page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.goto(f"http://127.0.0.1:{server.server_port}")
            page.fill("#pid", "browser_demo")
            page.select_option("#display", "Laptop")
            page.click("#start button")
            for i in range(24):
                if i == 12:
                    page.click("#resume")
                page.wait_for_function("ready && playing && last >= 2")
                assert not FORBIDDEN.search(page.content())
                assert page.is_disabled("#next")
                if i == 0:
                    page.keyboard.press("Space")
                    assert page.evaluate("videos.every(v => v.paused)")
                    for zoom in [2, 4]:
                        page.click(f'[data-zoom="{zoom}"]')
                        assert page.evaluate("zoom") == zoom
                    page.mouse.move(200, 230)
                    page.mouse.down()
                    page.mouse.move(250, 270)
                    page.mouse.up()
                    assert page.evaluate("x < 0.5 && y < 0.5")
                    page.click("#loop")
                    page.click("#restart")
                    page.wait_for_function("playing && last > 4")
                    page.wait_for_function("!playing && videos.every(v => v.ended)", timeout=11500)
                    page.click("#loop")
                    page.keyboard.press("Space")
                    page.wait_for_function("playing && last > 3 && last < 60")
                    page.wait_for_function("last > 130")
                    page.wait_for_function("playing && last > 3 && last < 60")
                page.keyboard.press(["a", "2", "1", "b"][i % 4])
                if i < 12:
                    assert page.is_disabled("#next")
                    page.click(f'[data-level="{i%3+1}"]')
                else:
                    assert page.is_hidden("#certainty")
                if i == 0:
                    page.keyboard.press("Enter")
                    page.wait_for_function("result.responses.length === 1")
                elif i < 23:
                    page.click("#next")
            with page.expect_download() as dl:
                page.click("#next")
            assert page.is_visible("#thanks") and dl.value.suggested_filename.startswith("response_browser_demo_")
            raw = dl.value.path().read_text()
            assert not FORBIDDEN.search(raw)
            response = json.loads(raw)
            rows = list(decode(response, json.loads(DEFAULT_KEY.read_text())))
            assert len(rows) == 24 and response["responses"][0]["max_zoom"] == 4
            assert [r["choice"] for r in response["responses"]] == ["A", "B"] * 12
            assert requests == expected and not errors, (requests ^ expected, errors)
            print("PASS: 52 public files, 24 trials, synchronized playback, controls, download, "
                  "seed replay and private scoring. No console or page errors.")
        finally:
            browser.close()
            server.shutdown()


if __name__ == "__main__":
    run()


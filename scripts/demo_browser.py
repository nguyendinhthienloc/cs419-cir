"""Drive the Simage app in a headless Chromium over the DevTools protocol (needs only websocket-client).

    python scripts/demo_browser.py --url http://127.0.0.1:7861       end-to-end check of every UI action

Browser is also what film_demo.py uses to record the demo video.
"""
from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import websocket

CHROME = (glob.glob(os.path.expandvars(r"%LOCALAPPDATA%\ms-playwright\chromium-*\chrome-win64\chrome.exe"))
          + [r"C:\Program Files\Google\Chrome\Application\chrome.exe"])


class Browser:
    """One page. Real mouse and keyboard events; on_frame(png_or_jpeg_bytes, time) receives screencast frames."""

    def __init__(self, width=1600, height=900, port=9333, dark=False):
        self.w, self.h = width, height
        self.dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.proc = subprocess.Popen([CHROME[0], "--headless=new", f"--remote-debugging-port={port}",
                                      f"--user-data-dir={self.dir.name}", "--no-first-run", "--hide-scrollbars",
                                      "--remote-allow-origins=*", f"--window-size={width},{height}", "about:blank"],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=2))
                page = next(t for t in tabs if t["type"] == "page")
                break
            except (OSError, StopIteration):
                time.sleep(0.25)
        else:
            raise RuntimeError("browser did not start")
        self.ws = websocket.create_connection(page["webSocketDebuggerUrl"], max_size=None)
        self.n, self.replies, self.errors, self.on_frame = 0, {}, [], None
        self.cv = threading.Condition()
        self.lock = threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()
        for m in ("Page.enable", "Runtime.enable"):
            self.cmd(m)
        self.size(width, height)
        self.cmd("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme",
                                                          "value": "dark" if dark else "light"}])

    def _read(self):
        while True:
            try:
                m = json.loads(self.ws.recv())
            except Exception:  # socket closed
                return
            if "id" in m:
                with self.cv:
                    self.replies[m["id"]] = m
                    self.cv.notify_all()
            elif m["method"] == "Page.screencastFrame":
                p = m["params"]
                self._send("Page.screencastFrameAck", {"sessionId": p["sessionId"]})
                if self.on_frame:
                    self.on_frame(base64.b64decode(p["data"]), time.time())
            elif m["method"] == "Runtime.exceptionThrown":
                self.errors.append(m["params"]["exceptionDetails"].get("text", "") + " "
                                   + m["params"]["exceptionDetails"].get("exception", {}).get("description", "")[:300])

    def _send(self, method, params):
        with self.lock:
            self.n += 1
            i = self.n
            self.ws.send(json.dumps({"id": i, "method": method, "params": params}))
        return i

    def cmd(self, method, **params):
        i = self._send(method, params)
        with self.cv:
            if not self.cv.wait_for(lambda: i in self.replies, timeout=60):
                raise TimeoutError(method)
            r = self.replies.pop(i)
        if "error" in r:
            raise RuntimeError(f"{method}: {r['error']}")
        return r["result"]

    def size(self, w, h):
        self.w, self.h = w, h
        self.cmd("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)

    def js(self, code):
        r = self.cmd("Runtime.evaluate", expression=code, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"])
        return r["result"].get("value")

    def wait(self, code, timeout=60, why=""):
        t = time.time()
        while time.time() - t < timeout:
            v = self.js(code)
            if v:
                return v
            time.sleep(0.1)
        raise TimeoutError(why or code)

    def goto(self, url):
        self.cmd("Page.navigate", url=url)

    def box(self, expr, scroll=True):
        """Centre and size of the element that a JS expression returns."""
        b = self.js(f"(() => {{ const e = {expr}; if (!e) return null; "
                    + ("e.scrollIntoView({block: 'nearest'}); " if scroll else "")
                    + "const r = e.getBoundingClientRect(); return [r.x + r.width/2, r.y + r.height/2, r.width, r.height]; })()")
        if not b:
            raise LookupError(expr)
        return b

    def click_at(self, x, y):
        self.cmd("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)
        for t in ("mousePressed", "mouseReleased"):
            self.cmd("Input.dispatchMouseEvent", type=t, x=x, y=y, button="left", clickCount=1)

    def click(self, expr):
        x, y, *_ = self.box(expr)
        self.click_at(x, y)

    def type(self, text, delay=0.0):
        for ch in text:
            if delay:                   # steady speed on camera: do not wait for the page to repaint
                self._send("Input.insertText", {"text": ch})
                time.sleep(delay)
            else:
                self.cmd("Input.insertText", text=ch)

    def key(self, key, code):
        for t in ("keyDown", "keyUp"):
            self.cmd("Input.dispatchKeyEvent", type=t, key=key, code=key, windowsVirtualKeyCode=code,
                     **({"text": "\r"} if key == "Enter" and t == "keyDown" else {}))

    def shot(self, path):
        Path(path).write_bytes(base64.b64decode(self.cmd("Page.captureScreenshot", format="png")["data"]))

    def close(self):
        try:
            self.cmd("Browser.close")
        except Exception:  # already gone
            pass
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


# ---- the app's elements, as JS expressions
def button(text):
    return f"[...document.querySelectorAll('button')].find(b => b.innerText.trim() === {json.dumps(text)})"


def field(label):
    return (f"[...document.querySelectorAll('label')].find(l => l.innerText.trim().startsWith({json.dumps(label)}))"
            "?.querySelector('input,textarea')")


def radio(text):
    return f"[...document.querySelectorAll('label')].find(l => l.innerText.trim() === {json.dumps(text)})"


def item(gallery, n):
    return f"document.querySelectorAll('#{gallery} .grid-container button')[{n}]"


STATUS = "document.querySelector('#status').innerText"
RESULTS = "[...document.querySelectorAll('#results .grid-container img')].map(i => i.src)"


class App:
    def __init__(self, b: Browser, url: str):
        self.b, self.url = b, url
        b.goto(url)
        b.wait(f"!!({button('Search')}) && document.querySelectorAll('#browse .grid-container img').length > 0",
               why="app did not load")
        time.sleep(1)

    def value(self, label):
        return self.b.js(f"{field(label)}.value")

    def turn(self, act):
        """Do act() and wait for the next 'Turn n' result; returns the shown image URLs."""
        before = self.b.js(STATUS)
        act()
        self.b.wait(f"/^Turn \\d+|^No unseen/.test({STATUS}) && {STATUS} !== {json.dumps(before)}", why="no new results")
        time.sleep(0.5)
        return self.b.js(RESULTS)


def check(url: str, shots: Path):
    shots.mkdir(parents=True, exist_ok=True)
    b = Browser()
    ok = []

    def expect(cond, what):
        ok.append(bool(cond))
        print(("PASS  " if cond else "FAIL  ") + what, flush=True)
    try:
        app = App(b, url)
        b.shot(shots / "1_start.png")
        b.click(button("Search"))
        b.wait("document.body.innerText.includes('pick one from the gallery first')", 10, "no error message")
        expect(True, "searching without a reference image explains what to do")
        ex = "the dog sits in front of a fence, no people"
        r1 = app.turn(lambda: b.click(button(ex)))
        expect(len(r1) == 12, "an example runs and shows 12 results")
        expect(app.value("Avoid (read") == "people", "'no people' is read as a constraint")
        b.shot(shots / "2_example.png")
        b.click(radio("More like this"))
        r2 = app.turn(lambda: b.click(item("results", 1)))
        expect(len(r2) == 12 and not set(r1) & set(r2), "'More like this' shows 12 images not seen before")
        expect("1 more like this" in b.js("document.body.innerText"), "the feedback note counts the mark")
        r2b = app.turn(lambda: b.click(item("results", 1)))
        expect(len(r2b) == 12 and not (set(r1) | set(r2)) & set(r2b), "clicking the same position again works")
        b.click(radio("Less like this"))
        r3 = app.turn(lambda: b.click(item("results", 11)))
        expect(len(r3) == 12 and not (set(r1) | set(r2) | set(r2b)) & set(r3), "'Less like this' also shows only new images")
        expect("2 more like this, 1 less like this" in b.js("document.body.innerText"), "both marks are kept")
        b.shot(shots / "3_feedback.png")
        b.click(radio("Refine from it"))
        b.click(item("results", 0))
        b.wait(f"{STATUS}.startsWith('Now refining')", 15, "refine did not start")
        expect(app.value("Always avoid") == "people", "constraints carry over when refining")
        expect(app.value("What should") == "", "the edit box is cleared for the next change")
        b.click(field("What should"))
        b.type("the dog is lying down, without a leash")
        r4 = app.turn(lambda: b.key("Enter", 13))
        expect(len(r4) == 12, "typing an edit and pressing Enter at once searches")
        expect("Avoiding: people, leash" in b.js("document.body.innerText")
               or "Avoiding: leash, people" in b.js("document.body.innerText"), "new and earlier constraints both apply")
        expect(b.js("document.querySelectorAll('#history .grid-container img').length") == 5, "history lists all 5 turns")
        b.shot(shots / "4_refined.png")
        b.click(item("history", 0))
        b.wait(f"{STATUS}.startsWith('Back to turn 1')", 15, "history click failed")
        expect(app.value("What should") == ex, "clicking a history image restores that turn's edit")
        again = app.turn(lambda: b.click(button("Search")))
        expect(len(again) == 12, "the restored turn can be searched again")
        b.click(button("New session"))
        b.wait(f"{STATUS}.startsWith('New session')", 15)
        time.sleep(0.5)
        expect(b.js(RESULTS) == [] and app.value("What should") == "" and app.value("Always avoid") == "",
               "New session clears everything")
        b.click(item("browse", 3))
        b.wait("!!document.querySelector('#ref1 img')", 15, "browse pick failed")
        b.click(field("What should"))
        b.type("at night")
        expect(len(app.turn(lambda: b.click(button("Search")))) == 12, "a picked gallery image works as the reference")
        expect("Turn 1:" in b.js(STATUS), "turn numbering restarts")
        b.size(390, 844)
        time.sleep(1)
        expect(b.js("document.documentElement.scrollWidth") <= 391, "no sideways scrolling on a phone-sized screen")
        b.shot(shots / "5_phone.png")
        expect(not b.errors, f"no JavaScript errors {b.errors[:2] or ''}")
    finally:
        b.close()
    print(f"{sum(ok)}/{len(ok)} checks passed")
    return all(ok)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:7860")
    ap.add_argument("--shots", type=Path, default=Path("outputs/demo_check"))
    a = ap.parse_args()
    raise SystemExit(0 if check(a.url, a.shots) else 1)

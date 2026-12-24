"""Film and edit the demo video from the running app -> demo/video/simage.mp4 (1920x1080) and .srt.

    .venv/Scripts/python scripts/film_demo.py --narrate windows           offline voice, free, good for timing
    python scripts/film_demo.py --url http://127.0.0.1:7861 --record      drive the app and save the takes
    .venv/Scripts/python scripts/film_demo.py --narrate elevenlabs --edit  natural voice, then cut the video

Every search on screen is a real one, at its real speed. --record needs websocket-client. The ElevenLabs key is read from
ELEVENLABS_API_KEY or asked for without showing it, and is never saved. Lines that did not change are not sent again. The
edit adds the cards, cursor, zooms, captions and narration; if a line is longer than its scene, the picture waits for it.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
import wave
from bisect import bisect_right
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAKE = ROOT / "outputs" / "film"
VOICE = ROOT / "outputs" / "voice"         # narration: one wav and one json (text, voice, model) per line
OUT = ROOT / "demo" / "video"
W, H, BAR = 1920, 1080, 120             # the app fills W x (H - BAR); captions go in the bar, never over the app
SCALE = 1.2                             # page zoom, so text stays readable in a small player
FPS = 30


# ------------------------------------------------------------------ recording

def windows_voice(lines: list[str]):
    """One wav per narration line, with the offline Windows voice."""
    VOICE.mkdir(parents=True, exist_ok=True)
    say = VOICE / "say.txt"
    say.write_text(json.dumps(lines), encoding="utf-8")
    ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          "$s.SelectVoice('Microsoft Zira Desktop'); $s.Rate = 0; "
          "$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(44100, 'Sixteen', 'Mono'); $i = 0; "
          f"foreach ($t in (Get-Content -Raw -Encoding UTF8 '{say}' | ConvertFrom-Json)) "
          f"{{ $s.SetOutputToWaveFile('{VOICE}\\' + $i + '.wav', $f); $s.Speak($t); $i++ }}; $s.Dispose()")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    for n, text in enumerate(lines):
        (VOICE / f"{n}.json").write_text(json.dumps(dict(text=text, source="windows")), encoding="utf-8")


def mp3_to_wav(data: bytes, path: Path):
    """Decode to 44.1 kHz mono and cut the silence at both ends, so the pauses are ours."""
    import io

    import av
    import numpy as np
    rs = av.AudioResampler(format="s16", layout="mono", rate=44100)
    with av.open(io.BytesIO(data)) as box:
        parts = [g.to_ndarray()[0] for f in box.decode(audio=0) for g in rs.resample(f)]
    parts += [g.to_ndarray()[0] for g in rs.resample(None)]
    x = np.concatenate(parts)
    loud = np.flatnonzero(np.abs(x.astype(np.int32)) > 330)          # about -40 dB
    if not len(loud):
        raise SystemExit("ElevenLabs returned silence")
    x = x[max(0, loud[0] - 2205):loud[-1] + 6615]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(x.tobytes())


def clean_key(text: str) -> str:
    """Keep only what a key can hold: a hidden prompt can turn Ctrl+V into an invisible character."""
    return "".join(c for c in text if c.isascii() and (c.isalnum() or c in "_-"))


def ask_key() -> str:
    from getpass import getpass
    while True:
        key = clean_key(getpass("ElevenLabs API key (RIGHT-CLICK to paste, stays hidden, then Enter): "))
        print(f"  got {len(key)} characters")
        if len(key) >= 20:
            return key
        print("  That is too short for a key, so the paste did not work. Try again (Ctrl+C to stop).")


def elevenlabs_voice(lines: list[str], voice: str, model: str):
    """One wav per narration line from ElevenLabs. Sends only the narration text."""
    VOICE.mkdir(parents=True, exist_ok=True)
    want = [dict(text=t, source="elevenlabs", voice=voice, model=model) for t in lines]
    todo = [n for n in range(len(lines)) if not (VOICE / f"{n}.wav").exists() or info(n) != want[n]]
    if not todo:
        return print("narration is up to date")
    key = clean_key(os.environ.get("ELEVENLABS_API_KEY", "")) or ask_key()
    print(f"{len(todo)} lines, {sum(len(lines[n]) for n in todo)} characters")
    for n in todo:
        i = ORDER.index(n)                                           # neighbours in the film keep the tone continuous
        body = dict(text=lines[n], model_id=model, voice_settings=dict(stability=0.45, similarity_boost=0.75, speed=1.0))
        if i:
            body["previous_text"] = lines[ORDER[i - 1]]
        if i + 1 < len(ORDER):
            body["next_text"] = lines[ORDER[i + 1]]
        req = urllib.request.Request(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice}?output_format=mp3_44100_128",
            json.dumps(body).encode(), {"xi-api-key": key, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
        except urllib.error.HTTPError as e:
            raise SystemExit(f"ElevenLabs refused line {n} ({e.code}): {e.read().decode(errors='replace')[:400]}\n"
                             "Finished lines are kept; run the same command again to go on.") from None
        except urllib.error.URLError as e:
            raise SystemExit(f"Could not reach ElevenLabs: {e.reason}") from None
        mp3_to_wav(data, VOICE / f"{n}.wav")
        (VOICE / f"{n}.json").write_text(json.dumps(want[n]), encoding="utf-8")
        print(f"  {n}: {seconds(n):.1f} s")


def info(n: int) -> dict:
    p = VOICE / f"{n}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def check_voice(need=None):
    need = range(len(LINES)) if need is None else need
    old = [n for n in need if info(n).get("text") != LINES[n]]
    kinds = {info(n).get("source") for n in need}
    if old or len(kinds) != 1:
        raise SystemExit(f"narration is missing, old or mixed (lines {old}, voices {kinds}): run --narrate first")
    return kinds.pop()


def seconds(n: int) -> float:
    with wave.open(str(VOICE / f"{n}.wav")) as w:
        return w.getnframes() / w.getframerate()


CARD_CSS = """<style>*{margin:0;box-sizing:border-box}body{width:1920px;height:960px;font-family:'Segoe UI',sans-serif;
color:#191919;background:#fff;display:flex;flex-direction:column;justify-content:center;padding:0 170px}
h1{font-size:92px;font-weight:650}h2{font-size:54px;font-weight:650;margin-bottom:44px}p{font-size:36px;color:#555;
line-height:1.45}.row{display:flex;align-items:center;gap:26px}.box{border:3px solid #ddd;border-radius:16px;
padding:26px 30px;font-size:31px;line-height:1.35;flex:1;align-self:stretch}.box b{display:block;font-size:34px;
margin-bottom:8px}.hot{border-color:#f47230}.arrow{font-size:44px;color:#999}.big{font-size:84px;font-weight:650}
.cell{flex:1}</style>"""


def cards() -> dict[str, str]:
    plot = base64.b64encode((ROOT / "report/figures/feedback.png").read_bytes()).decode()
    m = json.loads((ROOT / "outputs/feedback/feedback.json").read_text())
    base, best = (m["methods"][k]["success"][3] for k in ("next page", "more + less"))
    return {
        "title": "<h1>Simage</h1><p style='margin-top:26px'>Show a picture that is close.<br>"
                 "Say what should change.</p><p style='margin-top:90px;font-size:28px'>CS419 Introduction to "
                 "Information Retrieval &middot; December 2026</p>",
        "how": "<h2>How it works</h2><div class=row>"
               "<div class=box><b>Your picture and words</b>become one search query in each of three models</div>"
               "<div class=arrow>&rarr;</div><div class=box><b>Three scores</b>put on one scale and added up for every "
               "image</div><div class=arrow>&rarr;</div>"
               "<div class='box hot'><b>Your limits and marks</b>avoided words lower a score; &ldquo;more&rdquo; and "
               "&ldquo;less like this&rdquo; move similar images</div>"
               "<div class=arrow>&rarr;</div><div class=box><b>New results</b>without images you have already seen"
               "</div></div><p style='margin-top:50px'>Limits and marks use the same models: no extra parameters.</p>",
        "test": "<div class=row style='gap:70px'><div style='flex:1.05'><h2>Do the marks help?</h2>"
                f"<p>Target found within four pages of ten results</p><div class=row style='margin:34px 0'><div class=cell>"
                f"<div class=big style='color:#777'>{base:.1f}%</div><p>next page</p></div><div class=cell>"
                f"<div class=big>{best:.1f}%</div><p>one &ldquo;more&rdquo; and one &ldquo;less&rdquo; per page</p></div>"
                f"</div><p style='font-size:28px'>Simulated users who know the target. {m['n_test']:,} CIRR queries not used "
                f"to set the weights.</p></div><img style='flex:1;width:800px' src='data:image/png;base64,{plot}'></div>",
        "end": "<h2>The full system behind it</h2><div class=row><div class=cell><div class=big>0.7558</div>"
               "<p>CIRR, public phase</p></div><div class=cell><div class=big>0.2258</div><p>PinPoint, private phase</p>"
               "</div><div class=cell><div class=big>under 4B</div><p>parameters in each submission</p></div></div>"
               "<p style='margin-top:70px;font-size:28px'>Scores from Codabench. This video shows the small version of the "
               "app: 0.78B parameters, on a laptop GPU, with 2,297 CIRR images.</p>",
    }


class Film:
    def __init__(self, b, lines):
        self.b, self.lines, self.n = b, lines, 0
        self.frames, self.moves, self.clicks, self.zooms, self.says = [], [], [], [], []
        self.pos, self.busy = (W * 0.62, 520.0), 0.0
        b.on_frame = self._frame

    def _frame(self, data, t):
        p = TAKE / f"f{len(self.frames):05d}.jpg"
        p.write_bytes(data)
        self.frames.append((t, p.name))

    def say(self):
        """Start the next narration line, after the previous one has ended."""
        time.sleep(max(0.0, self.busy + 0.35 - time.time()))
        t = time.time()
        self.says.append((t, self.n))
        self.busy = t + seconds(self.n)
        self.n += 1

    def rest(self, extra=0.6):
        time.sleep(max(0.0, self.busy - time.time()) + extra)

    def glide(self, x, y, dur=0.9):
        t = time.time()
        self.moves.append((t, t + dur, *self.pos, x, y))
        self.pos = (x, y)
        time.sleep(dur + 0.15)

    def to(self, expr):
        self.b.js(f"({expr}).scrollIntoView({{block: 'nearest', behavior: 'smooth'}})")
        time.sleep(0.6)
        x, y, *_ = self.b.box(expr, scroll=False)
        self.glide(x, y)
        return x, y

    def click(self, expr):
        x, y = self.to(expr)
        self.clicks.append(time.time())
        self.b.click_at(x, y)

    def zoom(self, expr=None, z=1.6):
        """Zoom the edit in on an element (None = back to the full page)."""
        if expr is None:
            self.zooms.append((time.time(), W / 2, (H - BAR) / 2, 1.0))
        else:
            x, y, *_ = self.b.box(expr, scroll=False)
            self.zooms.append((time.time(), x, y, z))

    def top(self):
        self.b.js("window.scrollTo({top: 0, behavior: 'smooth'})")
        time.sleep(0.7)


# The caption shows the narration text. Lines 0-1 and 12-17 are over cards, 2-11 over the app.
LINES = [
    "Sometimes you know the image you want, but words alone can't find it. And the picture you do have isn't quite right.",
    "Simage lets you use both.",
    "Here's a dog with its owner. Let's ask for a dog in front of a fence, with no people.",
    "The app picks up \"no people\" as something to avoid, and shows us what it understood.",
    "I like this Doberman. So I choose \"More like this\", and click it.",
    "The next page brings similar dogs, and hides the images we've already seen.",
    "To change something else, we refine. The image we click becomes the new reference.",
    "Now, how about a beach? The app still remembers to avoid people.",
    "And the history can take us back to any earlier step.",
    "It works for rooms, too. Let's add an armchair and a lamp.",
    "We'll take the first result, and ask for a white sofa and more daylight.",
    "You can even combine two pictures: this dog, in this room.",
    "So, how does it work? Three models score every image, and we add up their scores.",
    "The words you avoid and the images you mark adjust those scores. No extra model needed.",
    "But do the marks really help? We tested them with simulated users, on queries we hadn't used for tuning.",
    "After four pages, they'd found the target for 98 percent of queries. Without the marks, it was 95.",
    "The full system behind the app scored 0.76 in the public phase, and 0.23 in the private phase.",
    "Thanks for watching.",
    "And there we go: bright rooms, with white sofas.",
    "And the top results are dogs, indoors.",
]
AFTER = {10: (18, 2), 11: (19, 3)}      # line: (line said once its results show, which click of that scene was Search)
ORDER = [n for k in range(18) for n in ([k, AFTER[k][0]] if k in AFTER else [k])]


def record(url: str):
    import demo_browser as db
    check_voice(range(2, 12))               # filming only waits for the lines spoken over the app
    TAKE.mkdir(parents=True, exist_ok=True)
    for f in TAKE.glob("*"):
        f.unlink()
    b = db.Browser(1600, 800, port=9334)
    try:
        b.cmd("Emulation.setDeviceMetricsOverride", width=W, height=H - BAR, deviceScaleFactor=1, mobile=False)
        for name, body in cards().items():
            frame = b.cmd("Page.getFrameTree")["frameTree"]["frame"]["id"]
            b.cmd("Page.setDocumentContent", frameId=frame, html=f"<html><body>{CARD_CSS}{body}</body></html>")
            time.sleep(0.8)
            b.shot(TAKE / f"card_{name}.png")
        app = db.App(b, url)
        # one search first, so the first take has no model warm-up in it
        app.turn(lambda: b.click(db.button("put an orange pillow on the couch")))
        b.click(db.button("New session"))
        time.sleep(1.5)
        b.js(f"document.documentElement.style.zoom = {SCALE}; window.scrollTo(0, 0)")
        # keep the page repainting: the screencast can otherwise drop the last change of a quiet page
        b.js("(() => { const d = document.createElement('div'); d.style.cssText = 'position:fixed;left:0;top:0;width:2px;"
             "height:2px;z-index:9999;background:#fff'; document.body.append(d); let k = 0; "
             "setInterval(() => { d.style.background = (k ^= 1) ? '#fefefe' : '#fff'; }, 200); })()")
        time.sleep(0.5)
        f = Film(b, LINES)
        f.n = 2
        b.cmd("Page.startScreencast", format="jpeg", quality=92, maxWidth=W, maxHeight=H - BAR, everyNthFrame=1)
        start = time.time()
        f.zoom()
        time.sleep(0.6)

        def turn(act):
            r = app.turn(act)
            time.sleep(0.5)
            return r

        f.say()                                                     # dog in front of a fence
        turn(lambda: f.click(db.button("the dog sits in front of a fence, no people")))
        f.rest()
        f.say()                                                     # "no people"
        f.to(db.field("Avoid (read"))
        f.zoom(db.field("Avoid (read"), 1.7)
        f.rest(0.5)
        f.zoom()
        time.sleep(0.8)
        f.say()                                                     # more like this
        f.click(db.radio("More like this"))
        turn(lambda: f.click(db.item("results", 3)))
        f.top()
        f.say()
        f.rest(1.2)
        f.say()                                                     # refine
        f.click(db.radio("Refine from it"))
        f.click(db.item("results", 0))
        b.wait(f"{db.STATUS}.startsWith('Now refining')", 15)
        f.top()
        f.say()
        f.click(db.field("What should"))
        b.type("the dog is running on a beach", 0.07)
        time.sleep(0.4)
        turn(lambda: f.click(db.button("Search")))
        f.rest(1.5)
        f.say()                                                     # history
        f.click(db.item("history", 0))
        b.wait(f"{db.STATUS}.startsWith('Back to turn 1')", 15)
        f.rest(0.6)
        f.top()
        f.click(db.button("New session"))
        f.say()                                                     # room
        turn(lambda: f.click(db.button("add a single armchair and a lamp")))
        f.rest(1.0)
        f.say()
        f.click(db.item("results", 0))
        b.wait(f"{db.STATUS}.startsWith('Now refining')", 15)
        f.top()
        f.click(db.field("What should"))
        b.type("a white sofa instead, more daylight", 0.07)
        time.sleep(0.4)
        turn(lambda: f.click(db.button("Search")))
        f.rest(1.5)
        f.click(db.button("New session"))
        time.sleep(1.2)
        f.say()                                                     # two images
        b.cmd("DOM.enable")
        for i, slot in enumerate(("ref1", "ref2")):
            f.to(f"document.querySelector('#{slot}')")
            f.clicks.append(time.time())
            doc = b.cmd("DOM.getDocument")["root"]["nodeId"]
            node = b.cmd("DOM.querySelector", nodeId=doc, selector=f"#{slot} input[type=file]")["nodeId"]
            b.cmd("DOM.setFileInputFiles", files=[str(TAKE.parent / f"film_ref{i + 1}.jpg")], nodeId=node)
            b.wait(f"document.querySelector('#{slot} img')?.naturalWidth > 0", 15, f"{slot} image did not show")
            time.sleep(0.4)
        f.click(db.field("What should"))
        b.type("the dog in this room", 0.07)
        time.sleep(0.4)
        turn(lambda: f.click(db.button("Search")))
        f.rest(2.0)
        end = time.time()
        b.cmd("Page.stopScreencast")
        time.sleep(0.5)
        (TAKE / "take.json").write_text(json.dumps(dict(
            start=start, end=end, frames=f.frames, moves=f.moves, clicks=f.clicks, zooms=f.zooms, says=f.says)), encoding="utf-8")
        print(f"recorded {end - start:.1f} s, {len(f.frames)} frames, page errors: {b.errors}")
    finally:
        b.close()


# ------------------------------------------------------------------ editing

def ease(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def edit(voice=True, out=OUT):
    import av
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    source = check_voice()
    t = json.loads((TAKE / "take.json").read_text(encoding="utf-8"))
    font = ImageFont.truetype("segoeui.ttf", 36)
    lines, says = LINES, []                 # says: (video second, line, duration)
    clips = []                              # (video start, seconds, card name or None)
    clock = 0.0

    def add_card(name, ns):
        nonlocal clock
        s, at = clock, clock + 0.7
        for n in ns:
            says.append((at, n, seconds(n)))
            at += seconds(n) + 0.4
        clock = max(at + 0.6, s + 3)
        clips.append((s, clock - s, name))

    add_card("title", [0, 1])
    app0 = clock
    said = list(t["says"])
    for n, (extra, k) in AFTER.items():
        i = next(i for i, (_, m) in enumerate(t["says"]) if m == n)
        until = t["says"][i + 1][0] if i + 1 < len(t["says"]) else t["end"]
        said.append(([c for c in t["clicks"] if t["says"][i][0] <= c < until][k] + 1.2, extra))
    holds, free = [], 0.0                   # holds: (take second, how long the picture waits there)
    for s, n in sorted(map(tuple, said)):
        at = app0 + s - t["start"] + sum(h for _, h in holds)
        if at < free:
            holds.append((s, free - at))
            at = free
        says.append((at, n, seconds(n)))
        free = at + seconds(n) + 0.3
    tail = max(0.0, free + 0.4 - (app0 + t["end"] - t["start"] + sum(h for _, h in holds)))
    if tail:
        holds.append((t["end"], tail))
    clips.append((app0, t["end"] - t["start"] + sum(h for _, h in holds), None))
    clock += clips[-1][1]

    def take_time(x):
        """Seconds into the app clip -> time in the recording, with the holds taken out."""
        now = t["start"] + x
        for s, h in holds:
            if now <= s:
                break
            now = max(s, now - h)
        return now

    add_card("how", [12, 13])
    add_card("test", [14, 15])
    add_card("end", [16, 17])
    total = clock
    says.sort()
    for a, b_ in zip(says, says[1:]):
        assert a[0] + a[2] <= b_[0] + 0.05, f"narration overlaps: {lines[a[1]]!r}"

    ftimes = [x[0] for x in t["frames"]]
    cached = {}

    def image(path):
        if path not in cached:
            if len(cached) > 8:
                cached.clear()
            im = Image.open(TAKE / path).convert("RGB")
            cached[path] = im if im.size == (W, H - BAR) else im.resize((W, H - BAR), Image.LANCZOS)
        return cached[path]

    def cursor_at(now):
        x, y = t["moves"][0][2:4]
        for a, b_, x0, y0, x1, y1 in t["moves"]:
            if now >= a:
                u = ease((now - a) / (b_ - a))
                x, y = x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
        return x, y

    def view_at(now):
        cx, cy, z = W / 2, (H - BAR) / 2, 1.0
        for at, x, y, zz in t["zooms"]:
            if now >= at:
                u = ease((now - at) / 0.8)
                cx, cy, z = cx + (x - cx) * u, cy + (y - cy) * u, z + (zz - z) * u
        return cx, cy, z

    if source == "elevenlabs" and voice:
        im = image("card_end.png").copy()
        ImageDraw.Draw(im).text((170, 880), "Narration: AI voice from elevenlabs.io", fill="#777777",
                                font=ImageFont.truetype("segoeui.ttf", 26))
        end_card = im
    else:
        end_card = image("card_end.png").copy()

    arrow = [(0, 0), (0, 30), (7, 24), (12, 36), (18, 33), (13, 22), (22, 22)]

    def app_frame(now):
        im = image(t["frames"][max(0, bisect_right(ftimes, now) - 1)][1]).copy()
        d = ImageDraw.Draw(im, "RGBA")
        x, y = cursor_at(now)
        for c in t["clicks"]:
            if 0 <= now - c < 0.45:
                u = (now - c) / 0.45
                r = 12 + 34 * u
                d.ellipse((x - r, y - r, x + r, y + r), outline=(244, 114, 48, int(255 * (1 - u))), width=6)
        d.polygon([(x + a, y + b_) for a, b_ in arrow], fill=(20, 20, 20, 255), outline=(255, 255, 255, 255), width=2)
        cx, cy, z = view_at(now)
        if z > 1.001:
            w, h = W / z, (H - BAR) / z
            x0, y0 = min(max(cx - w / 2, 0), W - w), min(max(cy - h / 2, 0), H - BAR - h)
            im = im.resize((W, H - BAR), Image.BICUBIC, box=(x0, y0, x0 + w, y0 + h))
        return im

    def caption(now):
        bar = Image.new("RGB", (W, BAR), "#191919")
        for s, n, dur in says:
            if s - 0.1 <= now < s + dur + 0.35:
                d = ImageDraw.Draw(bar)
                words, rows = lines[n].split(), [""]
                for w_ in words:
                    if d.textlength(f"{rows[-1]} {w_}", font=font) > W - 240:
                        rows.append("")
                    rows[-1] = f"{rows[-1]} {w_}".strip()
                for i, r in enumerate(rows):
                    d.text((W / 2, BAR / 2 + (i - (len(rows) - 1) / 2) * 46), r, font=font, fill="white", anchor="mm")
        return bar

    out.mkdir(parents=True, exist_ok=True)
    path = out / ("simage.mp4" if voice else "simage_silent.mp4")
    with av.open(str(path), "w", options={"movflags": "+faststart"}) as box:
        v = box.add_stream("libx264", rate=FPS)
        v.width, v.height, v.pix_fmt = W, H, "yuv420p"
        v.options = {"crf": "20", "preset": "medium"}
        a = box.add_stream("aac", rate=44100, layout="mono") if voice else None
        prev = None
        for i in range(int(total * FPS)):
            now = i / FPS
            s, dur, name = next(c for c in reversed(clips) if now >= c[0])
            im = end_card if name == "end" else image(f"card_{name}.png").copy() if name else app_frame(take_time(now - s))
            if prev is not None and now - s < 0.4 and s > 0:        # short cross-fade at each cut
                im = Image.blend(prev, im, ease((now - s) / 0.4))
            elif s + dur - now <= 1.5 / FPS:
                prev = im
            full = Image.new("RGB", (W, H))
            full.paste(im, (0, 0))
            full.paste(caption(now), (0, H - BAR))
            if now < 0.5 or total - now < 0.6:
                full = Image.blend(Image.new("RGB", (W, H)), full, ease(min(now / 0.5, (total - now) / 0.6)))
            for p in v.encode(av.VideoFrame.from_image(full)):
                box.mux(p)
        for p in v.encode():
            box.mux(p)
        if voice:
            sound = np.zeros(int(total * 44100) + 1, np.float32)
            for s, n, _ in says:
                with wave.open(str(VOICE / f"{n}.wav")) as w:
                    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
                k = int(s * 44100)
                sound[k:k + len(x)] += x[:len(sound) - k]
            sound *= 0.9 / max(1e-6, np.abs(sound).max())
            for k in range(0, len(sound), 1024):
                f = av.AudioFrame.from_ndarray(sound[None, k:k + 1024], format="fltp", layout="mono")
                f.sample_rate, f.pts = 44100, k
                for p in a.encode(f):
                    box.mux(p)
            for p in a.encode():
                box.mux(p)

    def stamp(x):
        return f"{int(x // 3600):02d}:{int(x // 60) % 60:02d}:{int(x) % 60:02d},{int(x * 1000) % 1000:03d}"
    (out / (path.stem + ".srt")).write_text("\n".join(
        f"{i}\n{stamp(s)} --> {stamp(s + d + 0.3)}\n{lines[n]}\n" for i, (s, n, d) in enumerate(says, 1)), encoding="utf-8")
    print(f"{path}: picture waits {sum(h for _, h in holds):.1f} s for the voice")
    print(f"{path}: {total:.1f} s, {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:7860")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--edit", action="store_true")
    ap.add_argument("--narrate", choices=["elevenlabs", "windows"], help="make the narration")
    ap.add_argument("--voice-id", default="JBFqnCBsd6RMkjVDRZzb", help="ElevenLabs voice (default: the one in its docs)")
    ap.add_argument("--model", default="eleven_multilingual_v2")
    ap.add_argument("--no-voice", action="store_true", help="captions only, for your own voice-over")
    ap.add_argument("--out", type=Path, default=OUT)
    a_ = ap.parse_args()
    if a_.narrate == "windows":
        windows_voice(LINES)
    if a_.narrate == "elevenlabs":
        elevenlabs_voice(LINES, a_.voice_id, a_.model)
    if a_.record:
        record(a_.url)
    if a_.edit:
        edit(not a_.no_voice, a_.out)

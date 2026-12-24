"""The narration step of scripts/film_demo.py, with ElevenLabs replaced by a local tone."""
import io
import json
import sys
import urllib.error
from pathlib import Path

import numpy as np
import pytest

av = pytest.importorskip("av")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import film_demo as fd


def tone(sec=1.0, quiet=0.5):
    x = np.concatenate([np.zeros(int(quiet * 44100)), 0.5 * np.sin(np.arange(int(sec * 44100)) / 20),
                        np.zeros(int(quiet * 44100))]).astype(np.float32)
    buf = io.BytesIO()
    with av.open(buf, "w", format="mp3") as box:
        st = box.add_stream("libmp3lame", rate=44100, layout="mono")
        f = av.AudioFrame.from_ndarray(x[None], format="fltp", layout="mono")
        f.sample_rate = 44100
        for p in [*st.encode(f), *st.encode()]:
            box.mux(p)
    return buf.getvalue()


@pytest.fixture
def api(tmp_path, monkeypatch):
    calls = []

    def urlopen(req, timeout):
        calls.append(json.loads(req.data))
        assert "SECRET" not in req.full_url and req.get_header("Xi-api-key") == "SECRET"
        return io.BytesIO(tone())
    monkeypatch.setattr(fd, "VOICE", tmp_path)
    monkeypatch.setattr(fd.urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "SECRET")
    return calls


def test_order_has_every_line_once():
    assert sorted(fd.ORDER) == list(range(len(fd.LINES)))
    assert fd.ORDER[fd.ORDER.index(10) + 1] == 18 and fd.ORDER[fd.ORDER.index(11) + 1] == 19


def test_narration_trims_silence_and_resends_only_changes(api, tmp_path):
    fd.elevenlabs_voice(fd.LINES, "v", "m")
    assert len(api) == len(fd.LINES) and "previous_text" not in api[0]
    assert api[18]["previous_text"] == fd.LINES[10] and api[18]["next_text"] == fd.LINES[11]
    assert 1.0 <= fd.seconds(0) < 1.4
    assert fd.check_voice() == "elevenlabs"
    assert not any("SECRET" in p.read_text() for p in tmp_path.glob("*.json"))
    fd.elevenlabs_voice(fd.LINES, "v", "m")
    assert len(api) == len(fd.LINES)
    fd.elevenlabs_voice([*fd.LINES[:-1], "changed"], "v", "m")
    assert len(api) == len(fd.LINES) + 1
    with pytest.raises(SystemExit, match="run --narrate"):
        fd.check_voice()


def test_refusal_is_explained(api, monkeypatch):
    def refuse(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 401, "no", {}, io.BytesIO(b"invalid_api_key"))
    monkeypatch.setattr(fd.urllib.request, "urlopen", refuse)
    with pytest.raises(SystemExit, match="invalid_api_key"):
        fd.elevenlabs_voice(fd.LINES, "v", "m")


def test_key_prompt_asks_again_after_a_failed_paste(monkeypatch):
    typed = iter(["\x16", "\x16 sk_" + "a1" * 20 + "\r\n"])
    monkeypatch.setattr("getpass.getpass", lambda _: next(typed))
    assert fd.ask_key() == "sk_" + "a1" * 20

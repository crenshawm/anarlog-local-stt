"""End-to-end checks against a running server, sending what Anarlog sends.

Each test plays a clip in real time, so the whole file takes about a minute and a half.
"""
import json
import re
import urllib.request

import pytest

from anarlog_client import simulate

pytestmark = pytest.mark.integration

JFK = "ask not what your country can do for you ask what you can do for your country"


def plain(text):
    return " ".join(re.sub(r"[^a-z' ]", " ", text.lower()).split())


def check_protocol(result):
    stats = result["stats"]
    assert stats["bad"] == 0, "a reply was missing a field Anarlog requires"
    assert stats["from_finalize"] >= 1, "Finalize was not answered"
    assert stats["finalize_seconds"] < 5, "Anarlog stops waiting for Finalize after 5 seconds"


def test_mono_stream(base_url, clip):
    result = simulate(clip("jfk.wav"), base_url, channels=1)
    check_protocol(result)
    assert JFK in plain(result["text"][0])
    assert result["stats"]["interim"] > 0
    assert all(speakers in ([], [None]) for _ch, _text, speakers, _start in result["finals"])


def test_two_channels_are_transcribed_separately(base_url, clip):
    result = simulate(clip("jfk.wav"), base_url, channels=2)
    check_protocol(result)
    assert JFK in plain(result["text"][0])
    assert JFK in plain(result["text"][1])


def test_microphone_channel_is_never_given_speaker_labels(base_url, clip):
    result = simulate(clip("jfk.wav"), base_url, channels=2)
    mic = [speakers for ch, text, speakers, _start in result["finals"] if ch == 0 and text]
    remote = [speakers for ch, text, speakers, _start in result["finals"] if ch == 1 and text]
    assert mic and all(s == [None] for s in mic)
    assert remote and all(None not in s for s in remote)


def test_two_people_on_a_call_get_different_alternating_labels(base_url, clip):
    result = simulate(clip("twospeakers.wav"), base_url, channels=2, remote_only=True)
    check_protocol(result)
    order = [speakers[0] for ch, text, speakers, _start in result["finals"] if ch == 1 and text]
    assert len(set(order)) == 2, "expected exactly two voices, got %s" % order
    changes = sum(1 for a, b in zip(order, order[1:]) if a != b)
    assert changes >= 4, "the reference has seven changes of speaker; found %d in %s" % (changes, order)
    said = plain(result["text"][1])
    assert "new jersey" in said and "chicago" in said


def test_very_quiet_speech_is_still_heard(base_url, clip):
    result = simulate(clip("jfk_quiet.wav"), base_url, channels=1)
    check_protocol(result)
    assert JFK in plain(result["text"][0])


def test_uploaded_file_returns_deepgram_batch_shape_without_speakers(base_url, clip):
    with open(clip("jfk.wav"), "rb") as f:
        body = f.read()
    request = urllib.request.Request(
        base_url + "/listen?model=nova-3&diarize=true&multichannel=false&language=en", data=body,
        headers={"Authorization": "Token local", "Content-Type": "audio/wav"}, method="POST")
    reply = json.load(urllib.request.urlopen(request, timeout=120))
    alternative = reply["results"]["channels"][0]["alternatives"][0]
    assert JFK in plain(alternative["transcript"])
    assert {"word", "start", "end", "confidence"} <= alternative["words"][0].keys()
    # Left unlabelled so Anarlog runs its own diarizer over the file.
    assert all("speaker" not in w for w in alternative["words"])


def test_unsupported_audio_format_is_refused_with_a_readable_error(base_url):
    import asyncio

    import websockets

    async def attempt():
        url = base_url.replace("http://", "ws://") + "/listen?encoding=opus&channels=1"
        async with websockets.connect(url) as ws:
            return json.loads(await ws.recv())

    message = asyncio.run(attempt())
    assert message["type"] == "Error" and "error_message" in message and "provider" in message

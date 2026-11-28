"""Downloads the public audio clips the tests and benchmarks use into tests\\clips (about 2.5 MB).

The clips are fetched from where their owners publish them and are not part of this
repository. See THIRD_PARTY.md for what each one is.
"""
import os
import urllib.request
import wave

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIPS = os.path.join(ROOT, "tests", "clips")

SOURCES = {
    "jfk.wav": "https://github.com/ggerganov/whisper.cpp/raw/master/samples/jfk.wav",
    "mlk.flac": "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac",
    "libri1.flac": "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/1.flac",
    "libri2.flac": "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/2.flac",
    "libri3.flac": "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/3.flac",
    "libri4.flac": "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/4.flac",
    # A two-person phone call with a reference of who spoke when.
    "twospeakers.wav": "https://github.com/pyannote/pyannote-audio/raw/develop/tutorials/assets/sample.wav",
    "twospeakers.rttm": "https://github.com/pyannote/pyannote-audio/raw/develop/tutorials/assets/sample.rttm",
}


def make_quiet_copy():
    """jfk.wav at 2% volume under faint noise, for the soft-speech test."""
    with wave.open(os.path.join(CLIPS, "jfk.wav"), "rb") as w:
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
    noise = np.random.default_rng(5).normal(0, 12, len(audio))
    with wave.open(os.path.join(CLIPS, "jfk_quiet.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((audio * 0.02 + noise).astype(np.int16).tobytes())


def main():
    os.makedirs(CLIPS, exist_ok=True)
    for name, url in SOURCES.items():
        path = os.path.join(CLIPS, name)
        if os.path.exists(path):
            continue
        print(name)
        with urllib.request.urlopen(url) as response, open(path, "wb") as f:
            f.write(response.read())
    make_quiet_copy()
    print("Done. Clips are in", CLIPS)


if __name__ == "__main__":
    main()

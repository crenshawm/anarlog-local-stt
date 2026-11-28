"""Compares OpenVINO Whisper models on the Intel GPU: speed, and accuracy on quiet noisy speech.

Usage: python bench_models.py <hf repo> [<hf repo> ...]
Word error rate is measured on clips with known text, played quietly under noise,
with and without the loudness normalisation the server applies.
"""
import os
import re
import sys
import time

import numpy as np
import openvino_genai as og
from faster_whisper import decode_audio
from huggingface_hub import snapshot_download

HERE = os.path.dirname(os.path.abspath(__file__))
V = os.path.join(HERE, "..", "tests", "clips")
CACHE = os.path.join(HERE, "..", "models", "ov-cache")

REFS = {
    "jfk": ("jfk.wav", "and so my fellow americans ask not what your country can do for you "
                       "ask what you can do for your country"),
    "mlk": ("mlk.flac", "i have a dream that one day this nation will rise up and live out "
                               "the true meaning of its creed"),
    "libri1": ("libri1.flac", "he hoped there would be stew for dinner turnips and carrots and bruised "
                                     "potatoes and fat mutton pieces to be ladled out in thick peppered "
                                     "flour fattened sauce"),
    "libri3": ("libri3.flac", "after early nightfall the yellow lamps would light up here and there "
                                     "the squalid quarter of the brothels"),
}


def words(text):
    return re.sub(r"[^a-z0-9' ]", " ", text.lower().replace("-", " ")).split()


def wer(ref, hyp):
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)], len(r)


def normalise(audio, target_rms=0.1, max_gain=30.0):
    rms = float(np.sqrt(np.mean(audio ** 2))) or 1e-9
    gain = min(target_rms / rms, max_gain, 0.97 / (float(np.max(np.abs(audio))) or 1e-9))
    return (audio * max(gain, 1.0)).astype(np.float32)


clean = {k: decode_audio(os.path.join(V, f)) for k, (f, _t) in REFS.items()}
rng = np.random.default_rng(7)
# Soft speech far from the mic: 5% level under steady room noise (about 12 dB above the noise).
quiet = {k: (a * 0.05 + rng.normal(0, 0.05 * float(np.sqrt(np.mean(a ** 2))) * 0.25, len(a))).astype(np.float32)
         for k, a in clean.items()}
call = decode_audio(os.path.join(V, "twospeakers.wav"))[int(7.4 * 16000):int(17.9 * 16000)]

for repo in sys.argv[1:]:
    name = repo.split("/")[-1]
    try:
        path = snapshot_download(repo)
    except Exception as e:
        print("%-36s DOWNLOAD FAILED %s" % (name, type(e).__name__), flush=True)
        continue
    try:
        t = time.time()
        pipe = og.WhisperPipeline(path, "GPU", CACHE_DIR=CACHE)
        load = time.time() - t
        kw = {"return_timestamps": True}
        if "en" not in name.split("-")[1].split(".")[1:] and "distil" not in name:
            kw.update(language="<|en|>", task="transcribe")
        pipe.generate(clean["jfk"][:32000], **kw)
        t = time.time(); pipe = og.WhisperPipeline(path, "GPU", CACHE_DIR=CACHE); reload_s = time.time() - t
        pipe.generate(clean["jfk"][:32000], **kw)
        times = {}
        for label, clip in (("4s", clean["jfk"][:64000]), ("10s", clean["libri1"][:160000])):
            best = 99
            for _ in range(3):
                t = time.time(); pipe.generate(clip, **kw); best = min(best, time.time() - t)
            times[label] = best
        res = {}
        for label, clips, fn in (("clean", clean, None), ("quiet raw", quiet, None), ("quiet normalised", quiet, normalise)):
            errs = tot = 0
            for k, a in clips.items():
                e, n = wer(REFS[k][1], str(pipe.generate(fn(a) if fn else a, **kw)))
                errs += e; tot += n
            res[label] = 100.0 * errs / tot
        print("%-36s first load %5.1fs, reload %4.1fs | 4s clip %.2fs, 10s clip %.2fs | word errors: clean %.0f%%, "
              "quiet raw %.0f%%, quiet normalised %.0f%%" % (name, load, reload_s, times["4s"], times["10s"],
                                                           res["clean"], res["quiet raw"], res["quiet normalised"]),
              flush=True)
        print("     phone call: %s" % str(pipe.generate(call, **kw)).strip()[:230], flush=True)
        del pipe
    except Exception as e:
        print("%-36s FAILED %s: %s" % (name, type(e).__name__, str(e)[:160].replace("\n", " ")), flush=True)

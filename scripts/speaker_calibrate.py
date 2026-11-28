"""Measures how well the speaker model separates voices at different clip lengths.

Prints same-speaker and different-speaker cosine similarity so the matching
threshold in config.json is based on data. Uses public clips in tests\\voices.
"""
import itertools
import os
import sys
import time

import numpy as np
import sherpa_onnx
from faster_whisper import decode_audio

HERE = os.path.dirname(os.path.abspath(__file__))
VOICES = os.path.join(HERE, "..", "tests", "clips")
MODEL = os.path.join(HERE, "..", "models", "speaker", sys.argv[1] if len(sys.argv) > 1
                     else "nemo_en_titanet_small.onnx")

extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
    sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=MODEL, num_threads=2, provider="cpu"))


def embed(audio):
    stream = extractor.create_stream()
    stream.accept_waveform(16000, audio)
    stream.input_finished()
    e = np.array(extractor.compute(stream), dtype=np.float32)
    return e / np.linalg.norm(e)


# speaker name -> one long stretch of that speaker's audio
sources = {}
sources["jfk"] = decode_audio(os.path.join(VOICES, "jfk.wav"))
sources["mlk"] = decode_audio(os.path.join(VOICES, "mlk.flac"))
libri = [decode_audio(os.path.join(VOICES, "libri%d.flac" % i)) for i in (1, 2, 3, 4)]
print("libri files vs each other (near 1 means one reader):",
      [round(float(embed(a) @ embed(b)), 2) for a, b in itertools.combinations(libri, 2)])
sources["libriA"] = np.concatenate(libri[:3])   # files 1-3 are one reader, file 4 another
sources["libriB"] = libri[3]
two = decode_audio(os.path.join(VOICES, "twospeakers.wav"))
turns = {}
for line in open(os.path.join(VOICES, "twospeakers.rttm")):
    f = line.split()
    start, dur, who = float(f[3]), float(f[4]), f[7]
    if dur >= 1.0:
        turns.setdefault(who, []).append(two[int(start * 16000):int((start + dur) * 16000)])
for who, clips in turns.items():
    sources["call-" + who] = np.concatenate(clips)

print("speakers:", {k: "%.1fs" % (len(v) / 16000) for k, v in sources.items()})
t = time.time()
embed(sources["jfk"][:32000])
print("one 2 s embedding takes %.0f ms" % ((time.time() - t) * 1000))

for seconds in (1.0, 1.5, 2.5, 4.0):
    n = int(seconds * 16000)
    pieces = []   # (speaker, embedding)
    for who, audio in sources.items():
        for start in range(0, len(audio) - n + 1, n):
            if len([p for p in pieces if p[0] == who]) < 5:
                pieces.append((who, embed(audio[start:start + n])))
    same, diff = [], []
    for (a, ea), (b, eb) in itertools.combinations(pieces, 2):
        (same if a == b else diff).append(float(ea @ eb))
    same, diff = np.array(same), np.array(diff)
    call = [float(ea @ eb) for (a, ea), (b, eb) in itertools.combinations(pieces, 2)
            if a != b and a.startswith("call") and b.startswith("call")]
    print("   the two people on the same call, vs each other: mean %.2f max %.2f" % (np.mean(call), max(call)))
    best = max(np.arange(0.2, 0.8, 0.02),
               key=lambda th: (same >= th).mean() + (diff < th).mean())
    print("%.1fs clips: same mean %.2f (5th pct %.2f)  different mean %.2f (95th pct %.2f)  "
          "best threshold %.2f -> same kept %.0f%%, different split %.0f%%" % (
              seconds, same.mean(), np.percentile(same, 5), diff.mean(), np.percentile(diff, 95),
              best, 100 * (same >= best).mean(), 100 * (diff < best).mean()))

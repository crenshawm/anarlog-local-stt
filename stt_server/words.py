"""Turns engine output into the word lists Deepgram clients expect. Needs no models."""
import string
import zlib

EDGE_PUNCT = string.punctuation + "‘’“”…"
JUNK = {"you", "thanks for watching", "thank you for watching"}   # what Whisper invents from noise


def looks_wrong(text, seconds):
    """Greedy decoding can loop or run away; catch that so another model can redo it."""
    if len(text.split()) / max(seconds, 0.5) > 7:
        return True
    raw = text.encode("utf-8")
    return len(raw) > 60 and len(raw) / len(zlib.compress(raw)) > 2.4


def make_word(text, start, end, confidence):
    punctuated = text.strip()
    plain = punctuated.strip(EDGE_PUNCT).lower() or punctuated
    return {"word": plain, "start": round(start, 3), "end": round(end, 3),
            "confidence": round(float(confidence), 3), "punctuated_word": punctuated}


def transcript_of(words):
    return " ".join(w["punctuated_word"] for w in words)


def words_spread_evenly(text, start, end):
    """Used where the engine gives no per-word timing: spread the words over the span."""
    parts = text.split()
    if not parts:
        return []
    step = max(end - start, 0.01) / len(parts)
    return [make_word(p, start + i * step, start + (i + 1) * step, 0.5) for i, p in enumerate(parts)]


def words_from_segments(segments, offset):
    """Segments are (text, start, end, words or None), times relative to the clip."""
    words = []
    for text, start, end, seg_words in segments:
        if seg_words:
            words += [make_word(w.word, offset + w.start, offset + w.end, w.probability)
                      for w in seg_words if w.word.strip()]
        else:
            words += words_spread_evenly(text, offset + start, offset + end)
    if len(words) <= 4 and transcript_of(words).strip(EDGE_PUNCT + " ").lower() in JUNK:
        return []
    return words

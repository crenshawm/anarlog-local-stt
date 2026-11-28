from types import SimpleNamespace

from stt_server.words import looks_wrong, make_word, transcript_of, words_from_segments, words_spread_evenly


def test_make_word_keeps_punctuation_separately():
    w = make_word(" Americans,", 1.0, 1.5, 0.9)
    assert w["word"] == "americans"
    assert w["punctuated_word"] == "Americans,"
    assert (w["start"], w["end"]) == (1.0, 1.5)


def test_make_word_of_only_punctuation_is_not_empty():
    assert make_word("...", 0, 1, 0.5)["word"] == "..."


def test_words_have_every_field_anarlog_requires():
    w = make_word("hello", 0, 1, 0.5)
    assert {"word", "start", "end", "confidence"} <= w.keys()


def test_words_spread_evenly_cover_the_span_in_order():
    words = words_spread_evenly("one two three four", 10.0, 12.0)
    assert [w["word"] for w in words] == ["one", "two", "three", "four"]
    assert words[0]["start"] == 10.0 and words[-1]["end"] == 12.0
    assert all(a["end"] <= b["start"] + 1e-9 for a, b in zip(words, words[1:]))


def test_segments_without_word_timing_are_spread_and_offset():
    words = words_from_segments([("Hello there.", 0.0, 1.0, None), ("General Kenobi.", 1.0, 3.0, None)], 5.0)
    assert transcript_of(words) == "Hello there. General Kenobi."
    assert words[0]["start"] == 5.0 and words[-1]["end"] == 8.0


def test_segments_with_word_timing_use_it():
    timed = [SimpleNamespace(word=" Hi", start=0.2, end=0.4, probability=0.8),
             SimpleNamespace(word=" ", start=0.4, end=0.4, probability=0.1)]
    words = words_from_segments([(" Hi", 0.0, 1.0, timed)], 2.0)
    assert len(words) == 1
    assert words[0]["start"] == 2.2 and words[0]["confidence"] == 0.8


def test_noise_hallucinations_are_dropped():
    assert words_from_segments([(" you", 0.0, 0.5, None)], 0.0) == []
    assert words_from_segments([(" Thanks for watching!", 0.0, 1.0, None)], 0.0) == []


def test_real_speech_containing_you_is_kept():
    assert len(words_from_segments([(" Thank you all for coming today.", 0.0, 2.0, None)], 0.0)) == 6


def test_looks_wrong_catches_loops_and_runaways():
    assert looks_wrong("the same thing " * 30, 20.0)          # repetition loop
    assert looks_wrong(" ".join(["word"] * 40), 2.0)          # far too many words for 2 seconds
    assert not looks_wrong("And so, my fellow Americans, ask not what your country can do for you.", 8.0)

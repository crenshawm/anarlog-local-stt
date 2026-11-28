import numpy as np

from stt_server.settings import RATE
from stt_server.speakers import SpeakerBook, timeline_from_turns


def voice(seed, toward=None, mix=0.0):
    """A random unit vector standing in for a voice fingerprint, optionally blended with another."""
    v = np.random.default_rng(seed).normal(size=192).astype(np.float32)
    v /= np.linalg.norm(v)
    if toward is not None:
        v = (1 - mix) * v + mix * toward
        v /= np.linalg.norm(v)
    return v


def test_first_voice_becomes_speaker_zero():
    book = SpeakerBook()
    assert book.assign(voice(1), True) == (0, True)


def test_same_voice_keeps_its_number_and_new_voice_gets_the_next():
    book = SpeakerBook()
    a, b = voice(1), voice(2)
    book.assign(a, True)
    assert book.assign(b, True)[0] == 1
    assert book.assign(voice(3, toward=a, mix=0.9), True)[0] == 0
    assert book.assign(voice(4, toward=b, mix=0.9), True)[0] == 1


def test_clip_too_short_to_judge_carries_the_previous_speaker():
    book = SpeakerBook()
    book.assign(voice(1), True)
    assert book.assign(None, False) == (0, False)


def test_short_unmatched_clip_does_not_create_a_speaker():
    book = SpeakerBook()
    book.assign(voice(1), True)
    assert book.assign(voice(2), False) == (0, False)   # cannot enroll, so nothing is learned
    assert len(book.sums) == 1


def test_ambiguous_score_uses_closest_voice_without_learning():
    book = SpeakerBook()
    a = voice(1)
    book.assign(a, True)
    before = book.sums[0].copy()
    halfway = voice(2, toward=a, mix=0.25)   # scores about 0.32, between "new" and "match"
    speaker, decided = book.assign(halfway, True)
    assert 0.30 <= book.last_score < 0.38
    assert (speaker, decided) == (0, True)
    assert np.array_equal(book.sums[0], before)


def test_timeline_alternates_and_covers_each_turn():
    runs = timeline_from_turns([(0.0, 2.0, 0), (2.0, 5.0, 1), (5.0, 6.0, 0)], 6 * RATE)
    assert [r[2] for r in runs] == [0, 1, 0]
    assert runs[0][0] == 0 and runs[-1][1] == 6 * RATE


def test_timeline_interjection_wins_then_first_speaker_resumes():
    # Speaker 1 talks from 0 to 6 s; speaker 0 cuts in from 2 to 3 s.
    runs = timeline_from_turns([(0.0, 6.0, 1), (2.0, 3.0, 0)], 6 * RATE)
    assert [r[2] for r in runs] == [1, 0, 1]


def test_timeline_absorbs_blips_under_half_a_second():
    runs = timeline_from_turns([(0.0, 3.0, 0), (3.0, 3.2, 1), (3.2, 6.0, 0)], 6 * RATE)
    assert [r[2] for r in runs] == [0]


def test_timeline_of_nothing_is_empty():
    assert timeline_from_turns([], 3 * RATE) == []

import numpy as np

from stt_server.audio import bring_up_quiet_speech, quietest_point
from stt_server.settings import CFG, RATE


def tone(seconds, level):
    t = np.arange(int(seconds * RATE)) / RATE
    return (level * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def rms(a):
    return float(np.sqrt(np.mean(a ** 2)))


def test_quiet_audio_is_raised_but_not_past_the_gain_cap():
    quiet = tone(1.0, 0.001)
    boosted = bring_up_quiet_speech(quiet)
    assert rms(boosted) > rms(quiet)
    assert rms(boosted) <= rms(quiet) * float(CFG["quiet_speech_max_gain"]) * 1.001


def test_normal_audio_is_left_alone():
    loud = tone(1.0, 0.5)
    assert bring_up_quiet_speech(loud) is loud


def test_boost_never_clips():
    spiky = tone(1.0, 0.01)
    spiky[100] = 0.9
    assert float(np.max(np.abs(bring_up_quiet_speech(spiky)))) <= 0.97 + 1e-6


def test_empty_audio_is_safe():
    assert len(bring_up_quiet_speech(np.zeros(0, dtype=np.float32))) == 0


def test_quietest_point_finds_the_gap():
    audio = np.concatenate([tone(1.0, 0.3), np.zeros(int(0.1 * RATE), dtype=np.float32), tone(1.0, 0.3)])
    cut = quietest_point(audio, RATE - 2000, int(0.4 * RATE))
    assert RATE <= cut <= int(1.1 * RATE)


def test_quietest_point_at_the_edges_does_not_fail():
    audio = tone(0.5, 0.3)
    assert 0 <= quietest_point(audio, 0, RATE) <= len(audio)
    assert quietest_point(np.zeros(10, dtype=np.float32), 5, 100) == 5

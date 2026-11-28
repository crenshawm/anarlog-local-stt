"""Voice activity detection and small signal helpers."""
import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

from .settings import CFG, RATE

VAD_OPTS = VadOptions(threshold=0.5, min_silence_duration_ms=300, speech_pad_ms=100,
                      min_speech_duration_ms=200)
VAD_PAD = int(VAD_OPTS.speech_pad_ms * RATE / 1000)


def bring_up_quiet_speech(audio):
    """Raises soft audio toward a normal speaking level. Never turns anything down, never clips."""
    target = float(CFG["quiet_speech_boost_to_rms"])
    if target <= 0 or not len(audio):
        return audio
    rms = float(np.sqrt(np.mean(audio ** 2))) or 1e-9
    peak = float(np.max(np.abs(audio))) or 1e-9
    gain = min(target / rms, float(CFG["quiet_speech_max_gain"]), 0.97 / peak)
    return audio if gain <= 1.0 else (audio * gain).astype(np.float32)


def detect_speech(audio):
    """Stretches of speech as [{"start": sample, "end": sample}]."""
    # The voice detector misses very soft speech (Whisper itself does not care about
    # volume), so the boost is applied here. The gain is capped so room noise stays noise.
    return get_speech_timestamps(bring_up_quiet_speech(audio), VAD_OPTS)


def quietest_point(audio, around, reach):
    """Sample index of the quietest 30 ms within `reach` samples of `around`."""
    frame = int(0.03 * RATE)
    lo, hi = max(0, around - reach), min(len(audio) - frame, around + reach)
    if hi <= lo:
        return around
    starts = range(lo, hi, frame // 2)
    energy = [float(np.mean(audio[p:p + frame] ** 2)) for p in starts]
    return starts[int(np.argmin(energy))] + frame // 2

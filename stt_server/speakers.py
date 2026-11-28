"""Telling remote speakers apart.

Two jobs. Inside one utterance, sherpa-onnx's diarization pipeline finds where the
speaker changes. Across a meeting, a SpeakerBook of voice fingerprints keeps each
person on the same number.
"""
import os
import threading

import numpy as np

from .settings import CFG, MODELS_DIR, RATE, log

SPEAKER_DIR = os.path.join(MODELS_DIR, "speaker")
_lock = threading.Lock()
_extractor = None
_diarizer = None
_broken = False


def speaker_embedding(audio):
    """Voice fingerprint of a clip as a unit vector, or None if the model is unavailable."""
    global _extractor, _broken
    with _lock:
        if _broken:
            return None
        try:
            if _extractor is None:
                import sherpa_onnx
                path = os.path.join(SPEAKER_DIR, CFG["speaker_model"])
                _extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
                    sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=path, num_threads=1, provider="cpu"))
                log.info("speaker model %s loaded", CFG["speaker_model"])
            stream = _extractor.create_stream()
            stream.accept_waveform(RATE, audio)
            stream.input_finished()
            vector = np.array(_extractor.compute(stream), dtype=np.float32)
            return vector / np.linalg.norm(vector)
        except Exception:
            log.exception("speaker model failed, speaker labels are off until restart")
            _broken = True
            return None


def speaker_turns(audio):
    """Who spoke when inside one clip: [(start_seconds, end_seconds, local_speaker)].

    This is sherpa-onnx's standard pipeline (pyannote segmentation, then clustering).
    The speaker numbers are only meaningful within this clip. Returns None if unavailable.
    """
    global _diarizer, _broken
    with _lock:
        if _broken:
            return None
        try:
            if _diarizer is None:
                import sherpa_onnx
                threads = int(CFG["speaker_threads"])
                config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
                    segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                        pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                            model=os.path.join(SPEAKER_DIR, CFG["speaker_segmentation_model"])),
                        num_threads=threads),
                    embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                        model=os.path.join(SPEAKER_DIR, CFG["speaker_model"]), num_threads=threads),
                    clustering=sherpa_onnx.FastClusteringConfig(
                        num_clusters=-1, threshold=float(CFG["speaker_turn_threshold"])),
                    min_duration_on=0.3, min_duration_off=0.5)
                if not config.validate():
                    raise RuntimeError("speaker diarization models missing or invalid")
                _diarizer = sherpa_onnx.OfflineSpeakerDiarization(config)
                log.info("speaker turn detection loaded")
            found = _diarizer.process(audio).sort_by_start_time()
            return [(r.start, r.end, r.speaker) for r in found]
        except Exception:
            log.exception("speaker turn detection failed, speaker labels are off until restart")
            _broken = True
            return None


def timeline_from_turns(found, total_samples):
    """Flattens possibly overlapping turns into [start_sample, end_sample, local_speaker] runs.

    Where two people overlap, the one who started most recently wins (an interjection).
    Runs under half a second are absorbed into the run before them.
    """
    step = int(0.05 * RATE)
    frames = max(1, total_samples // step)
    owner = [None] * frames
    for start, end, speaker in found:     # sorted by start, so later starters overwrite
        for f in range(max(0, int(start * RATE) // step), min(frames, int(end * RATE) // step + 1)):
            owner[f] = speaker
    runs = []
    for f, speaker in enumerate(owner):
        if speaker is None:
            continue
        if runs and runs[-1][2] == speaker:
            runs[-1][1] = (f + 1) * step
        else:
            runs.append([f * step, (f + 1) * step, speaker])
    merged = []
    for run in runs:
        if merged and (run[1] - run[0] < RATE // 2 or merged[-1][2] == run[2]):
            merged[-1][1] = run[1]
        else:
            merged.append(run)
    return merged


class SpeakerBook:
    """The voices heard so far on one channel. Numbers them in order of first appearance."""

    def __init__(self):
        self.sums = []      # per speaker, the running sum of their fingerprints
        self.last = None
        self.last_score = None   # best match score of the latest clip, for the log

    def assign(self, vector, can_enroll):
        """Returns (speaker, decided). Not decided means the previous speaker was carried over."""
        if vector is None:
            return self.last, False
        scores = [float(vector @ (total / np.linalg.norm(total))) for total in self.sums]
        best = int(np.argmax(scores)) if scores else None
        self.last_score = round(scores[best], 2) if scores else None
        if best is not None and scores[best] >= float(CFG["speaker_match_threshold"]):
            if can_enroll:
                self.sums[best] = self.sums[best] + vector
            self.last = best
            return best, True
        clearly_new = best is None or scores[best] < float(CFG["speaker_new_below"])
        if can_enroll and clearly_new and len(self.sums) < int(CFG["max_speakers_per_channel"]):
            self.sums.append(vector.copy())
            self.last = len(self.sums) - 1
            return self.last, True
        if can_enroll and best is not None:
            # In between: probably a known voice on a bad stretch. Use the closest, learn nothing.
            self.last = best
            return best, True
        return self.last, False


# Anarlog reconnects mid-meeting now and then; a quick reconnect keeps the same speaker numbers.
previous_books = {"ended": 0.0, "books": {}}

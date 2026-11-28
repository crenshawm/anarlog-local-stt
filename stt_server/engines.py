"""Loads the Whisper models and runs one transcription at a time."""
import asyncio
import gc
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from faster_whisper import WhisperModel

from .settings import CFG, MODELS_DIR, RATE, log
from .words import looks_wrong

MODEL_UUID = str(uuid.uuid4())


def is_missing_from_cache(error):
    name = type(error).__name__
    return "LocalEntryNotFound" in name or "OfflineMode" in name


def load_allowing_first_download(loader, what):
    """Models load from disk only; a model that is not there yet is downloaded once."""
    try:
        return loader()
    except Exception as e:
        if os.environ.get("HF_HUB_OFFLINE") != "1" or not is_missing_from_cache(e):
            raise
        log.info("%s not on disk, downloading once", what)
        os.environ["HF_HUB_OFFLINE"] = "0"
        import huggingface_hub.constants as hf_constants
        hf_constants.HF_HUB_OFFLINE = False
        return loader()


class Engines:
    """Loads models on first use and drops them after a quiet period to free RAM.

    Live audio goes to OpenVINO on the Intel GPU when that backend is enabled and
    working: a small model for instant interim text, a larger one for the final text
    of each utterance. faster-whisper on the CPU is the fallback and handles batch files.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.cpu_model = None
        self.ov_pipes = {}          # loaded OpenVINO pipelines by model name
        self.ov_bad = set()         # models that failed to load or run
        self.ov_load_locks = {}
        self.ov_broken = False      # the main live model failed, so everything goes to the CPU
        self.last_used = time.time()
        self.users = 0

    def whisper(self):
        with self.lock:
            if self.cpu_model is None:
                t = time.time()
                self.cpu_model = load_allowing_first_download(
                    lambda: WhisperModel(CFG["model"], device="cpu", compute_type=CFG["compute_type"],
                                         cpu_threads=int(CFG["cpu_threads"])), CFG["model"])
                log.info("cpu model %s (%s, %d threads) loaded in %.1fs",
                         CFG["model"], CFG["compute_type"], CFG["cpu_threads"], time.time() - t)
            self.last_used = time.time()
            return self.cpu_model

    def openvino(self, repo=None, only_if_loaded=False):
        repo = repo or CFG["openvino_model"]
        if CFG["backend"] != "openvino" or self.ov_broken or repo in self.ov_bad:
            return None
        pipe = self.ov_pipes.get(repo)
        if pipe is None and not only_if_loaded:
            with self.ov_load_locks.setdefault(repo, threading.Lock()):
                pipe = self.ov_pipes.get(repo)
                if pipe is None:
                    t = time.time()
                    try:
                        import openvino_genai
                        from huggingface_hub import snapshot_download
                        path = load_allowing_first_download(lambda: snapshot_download(repo), repo)
                        pipe = openvino_genai.WhisperPipeline(
                            path, CFG["openvino_device"], CACHE_DIR=os.path.join(MODELS_DIR, "ov-cache"))
                        self.ov_pipes[repo] = pipe
                        log.info("openvino model %s on %s loaded in %.1fs", repo, CFG["openvino_device"],
                                 time.time() - t)
                    except Exception:
                        log.exception("openvino model %s unavailable", repo)
                        self.mark_bad(repo)
                        return None
        if pipe is not None:
            self.last_used = time.time()
        return pipe

    def mark_bad(self, repo):
        self.ov_bad.add(repo)
        if repo == CFG["openvino_model"]:
            self.ov_broken = True

    def warm(self):
        if self.openvino() is None:
            self.whisper()
        final = CFG["openvino_final_model"]
        if final and final != CFG["openvino_model"]:
            # Loaded on the side so the first utterances are not held up; until it is
            # ready, final text comes from the small model.
            threading.Thread(target=self.openvino, args=(final,), daemon=True).start()

    def live_backend(self):
        if CFG["backend"] != "openvino" or self.ov_broken:
            return "cpu"
        return "openvino-" + CFG["openvino_device"]

    def models_loaded(self):
        return self.cpu_model is not None or bool(self.ov_pipes)

    def unload_if_idle(self):
        idle_minutes = float(CFG["unload_model_after_idle_minutes"])
        if idle_minutes <= 0:
            return
        with self.lock:
            if self.models_loaded() and self.users == 0 and time.time() - self.last_used > idle_minutes * 60:
                self.cpu_model = None
                self.ov_pipes.clear()
                gc.collect()
                log.info("models unloaded after %.0f idle minutes", idle_minutes)


HOLDER = Engines()
LIVE_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live")  # one inference at a time
BATCH_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="batch")
_live_queue_depth = 0


def live_engine_busy():
    """True while a live transcription is queued or running. Interim results wait for idle."""
    return _live_queue_depth > 0


def run_whisper(audio, beam, want_words, prompt, hotwords, best=False):
    """Returns segments as (text, start, end, words or None), times relative to the clip.

    `best` asks for the larger final-text model when it is loaded. Anything it gets
    wrong falls through to the small model, then to the CPU.
    """
    seconds = len(audio) / RATE
    repos = [CFG["openvino_model"]]
    if best and CFG["openvino_final_model"] and CFG["openvino_final_model"] != CFG["openvino_model"]:
        repos.insert(0, CFG["openvino_final_model"])
    for repo in repos:
        is_final_model = repo != CFG["openvino_model"]
        pipe = HOLDER.openvino(repo, only_if_loaded=is_final_model)
        if pipe is None:
            continue
        try:
            result = pipe.generate(audio, return_timestamps=True)
            segments = [(c.text, max(0.0, c.start_ts), c.end_ts if 0 < c.end_ts <= seconds else seconds, None)
                        for c in (result.chunks or [])]
            if not segments and str(result).strip():
                segments = [(str(result), 0.0, seconds, None)]
            if not looks_wrong(" ".join(s[0] for s in segments), seconds):
                return segments
            log.info("openvino %s output rejected for a %.1fs clip, redoing",
                     "final" if is_final_model else "live", seconds)
        except Exception:
            log.exception("openvino model %s failed, not using it again", repo)
            HOLDER.mark_bad(repo)
    model = HOLDER.whisper()
    segments, _info = model.transcribe(
        audio,
        language=CFG["language"],
        beam_size=beam,
        word_timestamps=want_words,
        without_timestamps=not want_words,
        condition_on_previous_text=False,
        initial_prompt=prompt or None,
        hotwords=hotwords or None,
        temperature=(0.0, 0.4),
        vad_filter=False,
    )
    return [(s.text, s.start, s.end, s.words) for s in segments]


async def transcribe_live(audio, beam, want_words, prompt=None, hotwords=None, best=False):
    global _live_queue_depth
    _live_queue_depth += 1
    try:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(LIVE_POOL, run_whisper, audio, beam, want_words, prompt, hotwords, best)
    finally:
        _live_queue_depth -= 1

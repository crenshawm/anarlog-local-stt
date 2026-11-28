"""Configuration, logging and constants shared by every module."""
import json
import logging
import logging.handlers
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
LOG_DIR = os.path.join(ROOT, "logs")

# Must be set before huggingface_hub is imported anywhere.
os.environ.setdefault("HF_HOME", os.path.join(MODELS_DIR, "hf"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

DEFAULTS = {
    "host": "127.0.0.1",
    "port": 8178,
    "backend": "openvino",
    "openvino_model": "OpenVINO/whisper-small.en-fp16-ov",
    "openvino_final_model": "OpenVINO/whisper-medium.en-fp16-ov",
    "openvino_device": "GPU",
    "model": "small.en",
    "compute_type": "int8",
    "cpu_threads": 6,
    "language": "en",
    "final_beam_size": 5,
    "interim_beam_size": 1,
    "interim_results": True,
    "interim_every_seconds": 1.0,
    "pause_seconds": 0.7,
    "short_utterance_seconds": 5.0,
    "short_utterance_pause_seconds": 1.3,
    "max_utterance_seconds": 18.0,
    "max_utterance_seconds_with_speakers": 10.0,
    "use_previous_text_as_context": True,
    "diarization": "remote",
    "speaker_model": "nemo_en_titanet_small.onnx",
    "speaker_match_threshold": 0.38,
    "speaker_new_below": 0.30,
    "speaker_segmentation_model": "sherpa-onnx-pyannote-segmentation-3-0/model.onnx",
    "speaker_turn_threshold": 0.6,
    "speaker_threads": 4,
    "speaker_min_seconds_to_match": 1.0,
    "speaker_min_seconds_to_enroll": 2.0,
    "max_speakers_per_channel": 8,
    "unload_model_after_idle_minutes": 10,
    "below_normal_priority": True,
    "quiet_speech_boost_to_rms": 0.1,
    "quiet_speech_max_gain": 10.0,
    "offline": True,
}


def load_config():
    cfg = dict(DEFAULTS)
    path = os.path.join(ROOT, "config.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            cfg.update(json.load(f))
    return cfg


CFG = load_config()
if CFG["offline"]:
    # Once the models are on disk, never contact Hugging Face again.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

os.makedirs(LOG_DIR, exist_ok=True)
log = logging.getLogger("stt")
if not log.handlers:
    log.setLevel(logging.INFO)
    _handler = logging.handlers.RotatingFileHandler(
        os.path.join(LOG_DIR, "server.log"), maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(_handler)
    if sys.stderr is not None:  # pythonw has no console
        log.addHandler(logging.StreamHandler())

RATE = 16000                 # every model here works at 16 kHz
PAD = int(0.2 * RATE)        # audio kept either side of detected speech
PROVIDER = "local-whisper"

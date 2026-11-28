# Third-party software, models and audio

Nothing below is included in this repository. The packages are installed from PyPI and the
models and clips are downloaded by the scripts in `scripts\`. Each remains under its own
licence. The licences listed are as published by their authors when this was written;
check the linked source before relying on them.

This project is not affiliated with Anarlog, Deepgram, OpenAI, Intel or NVIDIA. "Deepgram-compatible"
describes the wire format only.

## Software

| Package | Used for | Licence |
| --- | --- | --- |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and CTranslate2 | CPU transcription, audio decoding, Silero voice activity detection | MIT |
| [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai) | GPU transcription | Apache-2.0 |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Speaker diarization pipeline and voice fingerprints | Apache-2.0 |
| [FastAPI](https://github.com/fastapi/fastapi), [Uvicorn](https://github.com/encode/uvicorn), [websockets](https://github.com/python-websockets/websockets) | HTTP and WebSocket server | MIT, BSD-3-Clause, BSD-3-Clause |
| [NumPy](https://numpy.org), [huggingface_hub](https://github.com/huggingface/huggingface_hub) | Arrays, model downloads | BSD-3-Clause, Apache-2.0 |

## Models

| Model | Source | Licence |
| --- | --- | --- |
| Whisper small.en, CTranslate2 conversion | [Systran/faster-whisper-small.en](https://huggingface.co/Systran/faster-whisper-small.en) | MIT |
| Whisper small.en and medium.en, OpenVINO conversions | [OpenVINO on Hugging Face](https://huggingface.co/OpenVINO) | See each model card (Whisper itself is MIT) |
| pyannote segmentation 3.0, ONNX export | [sherpa-onnx releases](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-segmentation-models), from [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) | MIT |
| NeMo TitaNet-small, ONNX export | [sherpa-onnx releases](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models), from NVIDIA NeMo | See NVIDIA's model card |

## Test audio

| Clip | What it is | Source |
| --- | --- | --- |
| `jfk.wav` | John F. Kennedy, 1961 inaugural address excerpt (US government work) | whisper.cpp samples |
| `libri1-4.flac` | Audiobook readings from LibriSpeech (CC BY 4.0) | `Narsil/asr_dummy` on Hugging Face |
| `mlk.flac` | Martin Luther King Jr., "I Have a Dream" excerpt. This speech is under copyright; it is fetched for local testing only | `Narsil/asr_dummy` on Hugging Face |
| `twospeakers.wav`, `.rttm` | A short two-person phone call with reference speaker turns | pyannote-audio tutorial assets |

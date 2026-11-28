# Local speech-to-text server for Anarlog

A small Windows server that gives [Anarlog](https://github.com/fastrepl/anarlog) free, private, real-time
transcription with speaker labels. It runs Whisper on an Intel integrated GPU and speaks the
Deepgram wire format that Anarlog's **Custom** transcription provider expects. Audio never
leaves the machine.

## Why this exists

Anarlog's documentation says you can point its Custom provider at "a Deepgram-compatible
server on this computer", but it does not document the protocol, and its on-device models
are for Apple Silicon. On Windows the obvious candidate, WhisperLiveKit, advertises a
Deepgram-compatible endpoint, yet it fails with Anarlog in two ways:

- Anarlog sends microphone and system audio as two interleaved channels. WhisperLiveKit
  accepts one channel only and closes the connection.
- Anarlog sends Deepgram's `Finalize` message when you stop recording. WhisperLiveKit
  rejects it and drops the end of the audio.

So this server implements exactly the part of Deepgram's API that Anarlog uses, worked out
by reading Anarlog's open-source client:

- `WS /v1/listen`: 16 kHz `linear16`, one or two channels, `KeepAlive`, `Finalize`, `CloseStream`.
- `POST /v1/listen`: a raw audio file, for imported recordings.
- Every `Results` message carries every field Anarlog's parser requires. One missing field
  and the app silently discards the message.
- `Finalize` is answered within Anarlog's 5 second wait, with the `from_finalize` flag on the
  last message only, because Anarlog stops reading at the first one.

## What was measured

Every design choice here came from a measurement on the target machine (Intel Core Ultra 7
155U, integrated graphics, no discrete GPU). `scripts\bench_models.py` reruns the model comparison.

| Engine | 4 s utterance | 10 to 11 s utterance | Verdict |
| --- | --- | --- | --- |
| faster-whisper Small INT8, CPU | about 2.5 s | 2.1 to 3.0 s | Falls behind when both sides talk. Kept as fallback |
| OpenVINO Small, NPU | 0.34 s | 0.59 s | Fastest, but silently dropped everything after the first 11 seconds of an utterance. Rejected |
| OpenVINO Small, integrated GPU | 0.44 s | 0.9 s | Used for instant interim text |
| OpenVINO Medium, integrated GPU | 1.24 s | 2.3 s | Used for final text |
| OpenVINO Large-v3-Turbo, integrated GPU | 1.81 s | 2.4 s | Same accuracy as Medium, slower on short utterances |

Other findings that shaped the design:

- **Volume matters to the voice detector, not to Whisper.** Whisper transcribed clips at 5%
  volume as well as at full volume. The voice activity detector started clipping speech at
  3% and missed nearly all of it at 1%. So soft audio is boosted in front of the detector only.
- **Speaker changes cannot be found from pauses.** On a real phone call the two speakers
  overlap with no gaps. Three hand-built approaches failed on it before the standard pipeline
  in sherpa-onnx (pyannote segmentation plus clustering) matched the reference turn for turn.
- **A two-channel soak test** used about 6% of total CPU with text 1 to 2 seconds behind speech.

## How it works

```
Anarlog  --ws-->  session.py   buffer each channel, watch it with a voice activity detector
                      |
                      |  speaker pauses (or 10 to 18 s pass with no pause)
                      v
                  speakers.py  system-audio channel only: split the utterance into speaker
                      |        turns, match each voice to those heard earlier in the meeting
                      v
                  engines.py   Whisper Medium on the GPU for final text
                      |        Whisper Small on the GPU for interim text and the flush at stop
                      |        Whisper Small INT8 on the CPU if the GPU fails or loops
                      v
                  words.py     Deepgram "Results" message  --ws-->  Anarlog
```

- **Interim text** about once a second while someone is talking, computed in the background
  so pause detection never waits on it.
- **Speaker labels** on the system-audio channel only. The microphone is always you. Anarlog
  shows the numbers as "Speaker 1", "Speaker 2" and lets you assign a person to each.
- **Imported recordings** go to the CPU model with beam search and real word timings, and are
  returned without speaker labels on purpose: for a server on a loopback address Anarlog then
  runs its own diarizer over the whole file.
- **Models load when a recording starts** and unload after 10 idle minutes. Memory is about
  3.8 GB while transcribing and drops back once they unload.
- **Privacy.** The server binds to `127.0.0.1`, blocks Hugging Face access once models are on
  disk, and logs timings only, never transcript text.

## Install

Requires Windows 10 or 11 and [uv](https://docs.astral.sh/uv/). The GPU path needs an Intel
integrated or Arc GPU with a current driver. Without one, set `"backend": "faster-whisper"` in
`config.json` to run on the CPU.

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
uv pip uninstall --python .venv\Scripts\python.exe openvino-telemetry
.venv\Scripts\python.exe scripts\download_models.py
```

The last step downloads about 2.5 GB of models into `models\`. The first recording then
takes up to a minute to produce text while OpenVINO compiles them for your GPU; after that
they load in seconds.

## Run

Double-click one of these, or call `service.ps1` with `start`, `stop`, `restart` or `status`:

- `Start STT Server.cmd`
- `Stop STT Server.cmd`
- `Restart STT Server.cmd` (needed after editing `config.json`)
- `Status STT Server.cmd`

The server runs hidden. To start it at sign-in, or stop doing so:

```powershell
powershell -ExecutionPolicy Bypass -File service.ps1 enable-autostart
powershell -ExecutionPolicy Bypass -File service.ps1 disable-autostart
```

Health check: <http://127.0.0.1:8178/health>. Log: `logs\server.log`.

## Anarlog settings

Settings > Transcription > Configure Providers > **Custom**

| Field | Value |
| --- | --- |
| Base URL | `http://127.0.0.1:8178/v1` |
| API key | `local` (any text; the server ignores it, but Anarlog will not accept an empty key) |
| Model | `nova-3` (only a label; the server always uses its own models) |

Language: English.

## Settings (`config.json`)

| Key | Meaning |
| --- | --- |
| `backend` | `openvino` (GPU) or `faster-whisper` (CPU INT8 only) |
| `openvino_model` | GPU model for interim text and the flush at stop |
| `openvino_final_model` | GPU model for final text. `""` uses the interim model for everything |
| `openvino_device` | `GPU`. Do not use `NPU` (see the measurements above) |
| `model` | CPU model: `small.en`, or `base.en` for speed, `medium.en` for accuracy |
| `pause_seconds`, `short_utterance_pause_seconds` | How long a silence ends an utterance. Raise them if sentences get split |
| `diarization` | `remote` (label the system-audio channel of a call), `all` (also label a lone microphone, for in-person meetings), `off` |
| `speaker_match_threshold` | How alike a voice must be to count as someone already heard. Raise it if two people share a number; lower it if one person gets two |
| `speaker_turn_threshold` | The same idea inside one utterance. Lower finds more speaker changes |
| `max_utterance_seconds_with_speakers` | Longest stretch held before labelled text is sent when nobody pauses |
| `quiet_speech_max_gain` | How far soft speech is boosted for the voice detector. Lower it if silence produces stray words |
| `unload_model_after_idle_minutes` | `0` keeps models loaded |
| `offline` | `true` blocks all contact with Hugging Face once models are on disk |

## Tests

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements-dev.txt
.venv\Scripts\python.exe scripts\download_test_clips.py
.venv\Scripts\python.exe -m pytest tests -m "not integration"   # unit tests, about a second
.venv\Scripts\python.exe -m pytest tests                        # plus end to end, about 100 seconds
```

The end-to-end tests need the server running. They use `tests\anarlog_client.py`, which
sends what Anarlog sends (same query string, headers, interleaved stereo, `KeepAlive` and
`Finalize`) and checks every reply against the fields Anarlog's parser requires. They cover
one and two channels, the microphone staying unlabelled, two people on a real phone call
getting alternating labels, speech at 2% volume, and file upload.

To watch a session by hand:

```powershell
.venv\Scripts\python.exe tests\anarlog_client.py tests\clips\twospeakers.wav --channels 2 --remote-only --verbose
```

## Known limits

- English only as configured.
- Speaker labels are best effort. A phrase under about two seconds from someone not yet heard
  is credited to the previous speaker. Labels are numbers, not names.
- When people talk without pausing, labelled text arrives up to 10 seconds behind (interim
  text is still immediate), and a sentence that straddles a forced cut can be split or
  mislabelled.
- Word timings from the GPU models are spread evenly inside each phrase, not aligned per word.
- CPU-only mode is correct but falls behind when both sides of a call talk at once.
- The test audio is a handful of short public clips. It has had light use in real meetings.
- It depends on Anarlog's client behaviour as of version 2.0.3 (November 2026), which is not
  a documented interface and may change.

## How this was built

This project was built with an AI coding assistant (Claude Code). I set the requirements,
tested it against the real application, and directed the work; the assistant read the Anarlog
and WhisperLiveKit sources, ran the benchmarks and wrote the code.

The useful part of that process was deciding what to believe. The first plan (WhisperLiveKit)
was dropped once a test client proved it incompatible. The fastest hardware (the NPU) was
dropped once a longer clip showed it losing text. Speaker detection went through three
hand-written attempts that each failed on a real phone call, until I asked whether this
already existed somewhere; it did, in a package that was already installed.

## Third-party components

See [THIRD_PARTY.md](THIRD_PARTY.md). No models or audio are included in this repository.
This project is not affiliated with Anarlog or Deepgram.

## Licence

MIT. See [LICENSE](LICENSE).

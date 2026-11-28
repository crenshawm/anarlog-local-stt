"""Local speech-to-text server for Anarlog's "Custom (Deepgram-compatible)" provider.

Speaks the subset of Deepgram's API that Anarlog actually uses, checked against
Anarlog's owhisper-client source:

  WS   /v1/listen   live: 16 kHz linear16, 1 or 2 interleaved channels, KeepAlive / Finalize / CloseStream
  POST /v1/listen   batch: raw audio file body (imported recordings)
  GET  /health

Modules:
  settings   config.json, logging, shared constants
  words      turning engine output into Deepgram word lists (no models needed)
  audio      voice activity detection and small signal helpers
  engines    loading the Whisper models and running one transcription
  speakers   telling remote speakers apart
  session    one live WebSocket connection: buffering, utterance cutting, results
  app        the HTTP and WebSocket endpoints

All audio stays on this machine. The log records timings only, never transcript text.
"""

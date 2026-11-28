"""The HTTP and WebSocket endpoints, and the process entry point."""
import asyncio
import ctypes
import datetime
import json
import os
import tempfile
import time
import uuid

import numpy as np
import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from faster_whisper import decode_audio

from .engines import BATCH_POOL, HOLDER, LIVE_POOL, MODEL_UUID
from .session import Session
from .settings import CFG, LOG_DIR, PROVIDER, RATE, log
from .words import transcript_of, words_from_segments

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/health")
async def health():
    return {"status": "ok", "live_backend": HOLDER.live_backend(), "cpu_model": CFG["model"],
            "compute_type": CFG["compute_type"],
            "final_text_model": CFG["openvino_final_model"] or CFG["openvino_model"],
            "final_text_model_ready": CFG["openvino_final_model"] in HOLDER.ov_pipes,
            "models_loaded": HOLDER.models_loaded(),
            "active_sessions": HOLDER.users}


def error_message(text):
    return {"type": "Error", "error_code": None, "error_message": text, "provider": PROVIDER}


def keywords_from(query):
    # Deepgram keywords may carry a boost ("word:2"); Whisper only takes the word.
    found = [k.split(":")[0] for k in query.getlist("keyterm") + query.getlist("keywords")]
    return " ".join(found[:40]), len(found)


@app.websocket("/v1/listen")
async def listen_ws(ws: WebSocket):
    q = ws.query_params
    await ws.accept()
    try:
        n_channels = int(q.get("channels", "1"))
        in_rate = int(q.get("sample_rate", str(RATE)))
        encoding = q.get("encoding", "linear16")
        if n_channels not in (1, 2) or encoding != "linear16" or not 8000 <= in_rate <= 48000:
            raise ValueError("need encoding=linear16, channels 1 or 2, sample_rate 8000-48000")
    except ValueError as e:
        await ws.send_text(json.dumps(error_message(str(e))))
        await ws.close(code=1008)
        return

    hotwords, keyword_count = keywords_from(q)
    want_interim = CFG["interim_results"] and q.get("interim_results", "false") == "true"
    sess = Session(ws, n_channels, in_rate, want_interim, hotwords)
    HOLDER.users += 1
    started = time.time()
    log.info("live session start channels=%d rate=%d interim=%s keywords=%d",
             n_channels, in_rate, want_interim, keyword_count)
    asyncio.get_running_loop().run_in_executor(LIVE_POOL, HOLDER.warm)
    tasks = [asyncio.create_task(sess.channel_loop(ch)) for ch in sess.channels]
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                sess.feed(msg["bytes"])
            elif msg.get("text"):
                try:
                    kind = json.loads(msg["text"]).get("type")
                except ValueError:
                    continue
                if kind == "Finalize":
                    await sess.flush(True)
                elif kind == "CloseStream":
                    await sess.flush(False)
                    await sess.send({
                        "type": "Metadata", "request_id": sess.request_id,
                        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        "duration": round(sess.total_samples / sess.in_rate, 3), "channels": n_channels,
                    })
                    break
                # KeepAlive needs no reply.
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("live session failed")
    finally:
        sess.close()
        for t in tasks:
            t.cancel()
        HOLDER.users -= 1
        HOLDER.last_used = time.time()
        log.info("live session end wall=%.0fs speech=%.0fs infer=%.0fs",
                 time.time() - started, sess.audio_secs_done, sess.infer_secs)
        try:
            await ws.close()
        except Exception:
            pass


def batch_transcribe(path, multichannel, hotwords):
    """Whole-file transcription on the CPU model, with beam search and real word timings.

    Words carry no speaker labels on purpose: for a server on a loopback address
    Anarlog then runs its own diarizer over the file.
    """
    HOLDER.users += 1
    try:
        tracks = [decode_audio(path, sampling_rate=RATE)]
        if multichannel:
            left, right = decode_audio(path, sampling_rate=RATE, split_stereo=True)
            if len(left) and float(np.mean(np.abs(left - right))) > 1e-4:   # really stereo
                tracks = [left, right]
        model = HOLDER.whisper()
        channels = []
        for audio in tracks:
            segments, _info = model.transcribe(
                audio, language=CFG["language"], beam_size=int(CFG["final_beam_size"]),
                word_timestamps=True, vad_filter=True, hotwords=hotwords or None,
                condition_on_previous_text=False, temperature=(0.0, 0.4))
            words = words_from_segments([(s.text, s.start, s.end, s.words) for s in segments], 0.0)
            confidence = float(np.mean([w["confidence"] for w in words])) if words else 0.0
            channels.append({"alternatives": [{
                "transcript": transcript_of(words), "confidence": round(confidence, 3), "words": words}]})
        return channels, len(tracks[0]) / RATE
    finally:
        HOLDER.users -= 1
        HOLDER.last_used = time.time()


@app.post("/v1/listen")
async def listen_batch(request: Request):
    q = request.query_params
    hotwords, _count = keywords_from(q)
    fd, path = tempfile.mkstemp(prefix="stt-", suffix=".audio")
    t = time.time()
    try:
        with os.fdopen(fd, "wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
        loop = asyncio.get_running_loop()
        channels, duration = await loop.run_in_executor(
            BATCH_POOL, batch_transcribe, path, q.get("multichannel") == "true", hotwords)
    except Exception as e:
        log.exception("batch failed")
        return JSONResponse({"err_code": "TRANSCRIPTION_FAILED", "err_msg": str(e)}, status_code=400)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    log.info("batch audio=%.0fs channels=%d took=%.0fs", duration, len(channels), time.time() - t)
    return {
        "metadata": {
            "request_id": str(uuid.uuid4()),
            "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "duration": round(duration, 3), "channels": len(channels), "models": [MODEL_UUID],
            "model_info": {MODEL_UUID: {"name": CFG["model"], "version": "faster-whisper", "arch": "whisper"}},
        },
        "results": {"channels": channels},
    }


@app.on_event("startup")
async def on_startup():
    async def idle_watch():
        while True:
            await asyncio.sleep(30)
            HOLDER.unload_if_idle()
    asyncio.create_task(idle_watch())


def main():
    if CFG["below_normal_priority"] and os.name == "nt":
        # Keep meeting apps responsive when a transcription burst hits the CPU.
        kernel32 = ctypes.windll.kernel32
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)
    with open(os.path.join(LOG_DIR, "server.pid"), "w") as f:
        f.write(str(os.getpid()))
    log.info("starting on %s:%s live=%s cpu_model=%s pid=%d", CFG["host"], CFG["port"],
             HOLDER.live_backend(), CFG["model"], os.getpid())
    uvicorn.run(app, host=CFG["host"], port=int(CFG["port"]), log_config=None, access_log=False)

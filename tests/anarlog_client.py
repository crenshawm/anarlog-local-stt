"""Test client that talks to a server the way Anarlog's Custom (Deepgram-compatible) provider does.

Query string, auth header, stereo interleaving, KeepAlive and Finalize are copied from
Anarlog's owhisper-client crate. Every reply is checked against the strict field list
Anarlog deserialises; a reply that fails this check would be silently dropped by the app.

Usage: python anarlog_client.py <wav 16k mono> [--channels 1|2] [--remote-only] [--verbose]
"""
import argparse
import asyncio
import json
import time
import wave

import numpy as np
import websockets

WORD_KEYS = {"word", "start", "end", "confidence"}
ALT_KEYS = {"transcript", "words", "confidence"}
RESULT_KEYS = {"start", "duration", "is_final", "speech_final", "from_finalize",
               "channel", "metadata", "channel_index"}
META_KEYS = {"request_id", "model_info", "model_uuid"}
MODEL_INFO_KEYS = {"name", "version", "arch"}


def schema_problems(msg):
    """Return a list of reasons Anarlog's serde parser would reject this message."""
    kind = msg.get("type")
    if kind == "Results":
        missing = RESULT_KEYS - msg.keys()
        if missing:
            return ["Results missing %s" % sorted(missing)]
        out = []
        if META_KEYS - msg["metadata"].keys():
            out.append("metadata missing %s" % sorted(META_KEYS - msg["metadata"].keys()))
        elif MODEL_INFO_KEYS - msg["metadata"]["model_info"].keys():
            out.append("model_info missing keys")
        for alt in msg["channel"].get("alternatives", []):
            if ALT_KEYS - alt.keys():
                out.append("alternative missing %s" % sorted(ALT_KEYS - alt.keys()))
            for w in alt.get("words", []):
                if WORD_KEYS - w.keys():
                    out.append("word missing %s" % sorted(WORD_KEYS - w.keys()))
                    break
        return out
    if kind == "Metadata":
        need = {"request_id", "created", "duration", "channels"}
        return ["Metadata missing %s" % sorted(need - msg.keys())] if need - msg.keys() else []
    if kind == "SpeechStarted":
        need = {"channel", "timestamp"}
        return ["SpeechStarted missing keys"] if need - msg.keys() else []
    if kind == "UtteranceEnd":
        need = {"channel", "last_word_end"}
        return ["UtteranceEnd missing keys"] if need - msg.keys() else []
    if kind == "Error":
        need = {"error_message", "provider"}
        return ["Error missing keys"] if need - msg.keys() else []
    return ["unknown type %r" % kind]


async def run(args):
    with wave.open(args.wav, "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, \
            "need 16 kHz mono 16-bit wav"
        mono = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    audio_secs = len(mono) / 16000.0

    if args.channels == 2:
        # Mic on channel 0, the same speech delayed on channel 1, like a two-sided call.
        delay = np.zeros(int(16000 * args.stagger), dtype=np.int16)
        mic = np.concatenate([mono, np.zeros(len(delay), dtype=np.int16)])
        spk = np.concatenate([delay, mono])
        if args.remote_only:
            # Silent mic, everything on the system-audio channel: several remote people.
            mic, spk = np.zeros(len(mono), dtype=np.int16), mono
        pcm = np.stack([mic, spk], axis=1).reshape(-1)
        total_secs = len(mic) / 16000.0
    else:
        pcm = mono
        total_secs = audio_secs

    base = args.base.rstrip("/").replace("http://", "ws://").replace("https://", "wss://")
    multi = "true" if args.channels > 1 else "false"
    url = (base + "/listen?model=%s&channels=%d&sample_rate=16000&encoding=linear16"
           "&diarize=true&punctuate=true&smart_format=true&numerals=true&filler_words=false"
           "&mip_opt_out=true&interim_results=true&multichannel=%s&vad_events=false"
           "&redemption_time_ms=400&language=en") % (args.model, args.channels, multi)
    print("connect", url)

    stats = {"interim": 0, "final": 0, "bad": 0, "first_text_at": None, "from_finalize": 0,
             "finalize_seconds": None}
    finals = {}
    final_messages = []   # (channel, text, speakers of its words in order, start seconds)
    t0 = time.time()

    async with websockets.connect(
        url, additional_headers={"Authorization": "Token " + args.key}, max_size=None
    ) as ws:
        async def reader():
            try:
                async for raw in ws:
                    now = time.time() - t0
                    msg = json.loads(raw)
                    problems = schema_problems(msg)
                    if problems:
                        stats["bad"] += 1
                        print("  SCHEMA FAIL %s: %s" % (problems, raw[:200]))
                        continue
                    if msg["type"] != "Results":
                        print("  [%6.2fs] %s" % (now, msg["type"]))
                        continue
                    alts = msg["channel"]["alternatives"]
                    text = alts[0]["transcript"] if alts else ""
                    if msg["from_finalize"]:
                        stats["from_finalize"] += 1
                    if text and stats["first_text_at"] is None:
                        stats["first_text_at"] = now
                    if msg["is_final"]:
                        stats["final"] += 1
                        ch = msg["channel_index"][0] if msg["channel_index"] else 0
                        if text:
                            finals.setdefault(ch, []).append(text)
                        lag = now - (msg["start"] + msg["duration"])
                        who = []   # runs of consecutive words by one speaker, as speaker@start
                        for w in (alts[0]["words"] if alts else []):
                            if not who or who[-1][0] != w.get("speaker"):
                                who.append((w.get("speaker"), "%.1f" % w["start"]))
                        final_messages.append((ch, text, [x[0] for x in who], msg["start"]))
                        who = " ".join("%s@%s" % x for x in who)
                        print("  [%6.2fs] FINAL ch=%s lag=%.1fs ff=%s speaker=%s at %.1fs %r" % (
                            now, msg["channel_index"], lag, msg["from_finalize"], who, msg["start"],
                            text if args.verbose else text[:50]))
                    else:
                        stats["interim"] += 1
                        if args.verbose:
                            print("  [%6.2fs] interim ch=%s %r" % (now, msg["channel_index"], text))
            except websockets.ConnectionClosed as e:
                print("  closed by server: code=%s reason=%r" % (e.code, e.reason))

        async def keepalive():
            while True:
                await asyncio.sleep(5)
                await ws.send(json.dumps({"type": "KeepAlive"}))

        rtask = asyncio.create_task(reader())
        ktask = asyncio.create_task(keepalive())

        step = 1600 * args.channels  # 100 ms
        sent = 0
        try:
            for i in range(0, len(pcm), step):
                await ws.send(pcm[i:i + step].tobytes())
                sent += 1
                wait = t0 + sent * 0.1 / args.speed - time.time()
                if wait > 0:
                    await asyncio.sleep(wait)
            print("audio sent (%.1fs of audio in %.1fs), sending Finalize" % (total_secs, time.time() - t0))
            tf = time.time()
            await ws.send(json.dumps({"type": "Finalize"}))
            # Anarlog waits at most 5 s after Finalize for a from_finalize result.
            while time.time() - tf < 5 and stats["from_finalize"] < 1 and not rtask.done():
                await asyncio.sleep(0.05)
            stats["finalize_seconds"] = time.time() - tf
            print("from_finalize results within %.1fs: %d" % (stats["finalize_seconds"], stats["from_finalize"]))
            await ws.send(json.dumps({"type": "CloseStream"}))
            await asyncio.wait([rtask], timeout=5)
        except websockets.ConnectionClosed as e:
            print("send failed, closed: code=%s reason=%r" % (e.code, e.reason))
        ktask.cancel()

    print()
    for ch in sorted(finals):
        print("channel %s: %s" % (ch, " ".join(finals[ch])))
    print("interim=%d final=%d schema_fail=%d first_text_at=%s from_finalize=%d" % (
        stats["interim"], stats["final"], stats["bad"],
        ("%.1fs" % stats["first_text_at"]) if stats["first_text_at"] else None, stats["from_finalize"]))
    return {"stats": stats, "text": {ch: " ".join(parts) for ch, parts in finals.items()},
            "finals": final_messages}


def simulate(wav, base, channels=1, remote_only=False, stagger=4.0):
    """Runs one session the way Anarlog would and returns what came back. Used by the tests."""
    args = argparse.Namespace(wav=wav, base=base, channels=channels, model="nova-3", key="local",
                              speed=1.0, stagger=stagger, verbose=False, remote_only=remote_only)
    return asyncio.run(run(args))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--base", default="http://127.0.0.1:8178/v1")
    ap.add_argument("--channels", type=int, default=1)
    ap.add_argument("--model", default="whisper-small")
    ap.add_argument("--key", default="local")
    ap.add_argument("--speed", type=float, default=1.0, help="1.0 = real time")
    ap.add_argument("--stagger", type=float, default=4.0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--remote-only", action="store_true", help="with --channels 2: silent mic, wav on channel 1")
    asyncio.run(run(ap.parse_args()))

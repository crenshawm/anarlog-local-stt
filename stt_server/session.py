"""One live WebSocket connection: buffering audio, cutting utterances, sending results.

Each channel is buffered and watched with a voice activity detector. When the speaker
pauses, that utterance is transcribed and sent as a final result. While they are still
talking, the growing utterance is re-transcribed for an interim result whenever the
engine is otherwise idle.
"""
import asyncio
import json
import time
import uuid

import numpy as np

from .audio import VAD_PAD, detect_speech, quietest_point
from .engines import MODEL_UUID, live_engine_busy, transcribe_live
from .settings import CFG, PAD, RATE, log
from .speakers import SpeakerBook, previous_books, speaker_embedding, speaker_turns, timeline_from_turns
from .words import transcript_of, words_from_segments


class Channel:
    def __init__(self, index):
        self.index = index
        self.buf = np.zeros(0, dtype=np.float32)
        self.buf_start = 0          # absolute sample position of buf[0]
        self.checked_len = 0        # buffer length at the last VAD pass
        self.interim_len = 0        # buffer length at the last interim
        self.interim_shown = False
        self.last_audio_at = time.time()
        self.context = ""
        self.book = None            # SpeakerBook when this channel gets speaker labels
        self.interim_task = None
        self.last_tick = 0.0
        self.lock = asyncio.Lock()


class Session:
    def __init__(self, ws, n_channels, in_rate, want_interim, hotwords):
        self.ws = ws
        self.n = n_channels
        self.in_rate = in_rate
        self.want_interim = want_interim
        self.hotwords = hotwords
        self.request_id = str(uuid.uuid4())
        self.channels = [Channel(i) for i in range(n_channels)]
        mode = CFG["diarization"]
        resumed = time.time() - previous_books["ended"] < 180
        for ch in self.channels:
            # "remote" labels only the system-audio channel of a call; the mic stays "you".
            if mode == "all" or (mode == "remote" and n_channels == 2 and ch.index == 1):
                carried = previous_books["books"].get((n_channels, ch.index)) if resumed else None
                ch.book = carried or SpeakerBook()
        self.leftover = b""
        self.total_samples = 0
        self.closed = False
        self.send_lock = asyncio.Lock()
        self.audio_secs_done = 0.0
        self.infer_secs = 0.0

    async def send(self, message):
        if self.closed:
            return
        try:
            async with self.send_lock:
                await self.ws.send_text(json.dumps(message))
        except Exception:
            self.closed = True

    async def send_results(self, ch, words, start, duration, is_final, speech_final, from_finalize):
        # Anarlog drops any Results message that is missing one of these fields.
        confidence = float(np.mean([w["confidence"] for w in words])) if words else 0.0
        await self.send({
            "type": "Results",
            "channel_index": [ch.index, self.n],
            "duration": round(duration, 3),
            "start": round(start, 3),
            "is_final": is_final,
            "speech_final": speech_final,
            "from_finalize": from_finalize,
            "channel": {"alternatives": [{
                "transcript": transcript_of(words),
                "confidence": round(confidence, 3),
                "words": words,
                "languages": [CFG["language"]],
            }]},
            "metadata": {
                "request_id": self.request_id,
                "model_info": {"name": CFG["model"], "version": "faster-whisper", "arch": "whisper"},
                "model_uuid": MODEL_UUID,
            },
        })

    def feed(self, data):
        data = self.leftover + data
        frame = 2 * self.n
        usable = len(data) - (len(data) % frame)
        self.leftover = data[usable:]
        if not usable:
            return
        pcm = np.frombuffer(data[:usable], dtype="<i2").astype(np.float32) / 32768.0
        pcm = pcm.reshape(-1, self.n)
        now = time.time()
        for ch in self.channels:
            mono = pcm[:, ch.index]
            if self.in_rate != RATE:
                n_out = int(len(mono) * RATE / self.in_rate)
                mono = np.interp(np.linspace(0, len(mono), n_out, endpoint=False),
                                 np.arange(len(mono)), mono).astype(np.float32)
            ch.buf = np.concatenate([ch.buf, mono])
            ch.last_audio_at = now
        self.total_samples += pcm.shape[0]

    def drop_front(self, ch, count):
        count = max(0, min(count, len(ch.buf)))
        ch.buf = ch.buf[count:]
        ch.buf_start += count
        ch.checked_len = 0
        ch.interim_len = 0

    async def split_by_speaker(self, ch, audio):
        """Cuts a clip into turns: [(start_sample, end_sample, speaker)], covering the clip."""
        match_len = int(float(CFG["speaker_min_seconds_to_match"]) * RATE)
        enroll_len = int(float(CFG["speaker_min_seconds_to_enroll"]) * RATE)

        async def identify(clip):
            # Match a stretch of one voice against the voices heard so far in the meeting.
            vector = await asyncio.to_thread(speaker_embedding, clip) if len(clip) >= match_len else None
            return ch.book.assign(vector, len(clip) >= enroll_len)[0]

        runs = []
        if len(audio) >= int(2.5 * RATE):
            found = await asyncio.to_thread(speaker_turns, audio)
            runs = timeline_from_turns(found, len(audio)) if found else []
        if len({run[2] for run in runs}) < 2:
            return [(0, len(audio), await identify(audio))]   # one voice throughout

        # Several voices: give each local voice its meeting-wide number, judged on all of its audio.
        number = {}
        for local in sorted({run[2] for run in runs}, key=lambda x: min(r[0] for r in runs if r[2] == x)):
            number[local] = await identify(np.concatenate([audio[r[0]:r[1]] for r in runs if r[2] == local]))
        turns = []
        for start, end, local in runs:
            if turns and turns[-1][2] == number[local]:
                turns[-1][1] = end
            else:
                turns.append([start, end, number[local]])
        # Make the turns meet and cover the whole clip. Across a gap they meet in the middle
        # of it; inside continuous speech, at the quietest instant nearby so a word is not cut.
        for i in range(len(turns) - 1):
            if turns[i][1] < turns[i + 1][0]:
                meet = (turns[i][1] + turns[i + 1][0]) // 2
            else:
                meet = quietest_point(audio, turns[i][1], int(0.3 * RATE))
            turns[i][1] = turns[i + 1][0] = meet
        turns[0][0], turns[-1][1] = 0, len(audio)
        turns = [tuple(x) for x in turns if x[1] > x[0]]
        log.info("speakers ch=%d %.1fs clip -> %d turn(s): %s", ch.index, len(audio) / RATE, len(turns),
                 " ".join("%s:%.1fs" % (x[2], (x[1] - x[0]) / RATE) for x in turns))
        return turns

    async def finalize_span(self, ch, a, cut, speech_final, from_finalize, beam=None):
        """Transcribe buf[a:cut] as final results and remove it from the buffer."""
        audio = ch.buf[a:cut].copy()
        start = (ch.buf_start + a) / RATE
        self.drop_front(ch, cut)   # cut before awaiting so audio arriving meanwhile is kept
        had_interim, ch.interim_shown = ch.interim_shown, False
        turns = [(0, len(audio), None)]
        if ch.book is not None:
            turns = await self.split_by_speaker(ch, audio)
        sent_any = False
        for i, (t0, t1, speaker) in enumerate(turns):
            is_last = i == len(turns) - 1
            clip = audio[t0:t1]
            clip_start = start + t0 / RATE
            t = time.time()
            prompt = ch.context if CFG["use_previous_text_as_context"] else None
            # The flush at stop (beam given) has a deadline, so it stays on the fast model.
            segments = await transcribe_live(clip, beam or int(CFG["final_beam_size"]), True,
                                             prompt, self.hotwords, best=beam is None)
            took = time.time() - t
            words = words_from_segments(segments, clip_start)
            if speaker is not None:
                for w in words:
                    w["speaker"] = speaker
            self.audio_secs_done += len(clip) / RATE
            self.infer_secs += took
            log.info("final ch=%d audio=%.1fs infer=%.2fs words=%d speaker=%s",
                     ch.index, len(clip) / RATE, took, len(words), speaker)
            if words:
                ch.context = (ch.context + " " + transcript_of(words))[-200:]
            # An empty final still goes out when it has to clear an interim or answer Finalize.
            owed = is_last and ((had_interim and not sent_any) or from_finalize)
            if words or owed:
                sent_any = True
                await self.send_results(ch, words, clip_start, len(clip) / RATE, True,
                                        speech_final and is_last, from_finalize and is_last)

    async def step(self, ch):
        """One look at a channel's buffer: finalize, trim, start an interim, or do nothing."""
        n = len(ch.buf)
        now = time.time()
        # The client stopped sending audio. Only trusted when this loop itself has been
        # ticking on time; while a model loads, late ticks would look like a stall.
        stalled = now - ch.last_audio_at > 1.0 and now - ch.last_tick < 0.6
        ch.last_tick = now
        if n < int(0.3 * RATE) or (n == ch.checked_len and not stalled):
            return
        ch.checked_len = n
        speech = await asyncio.to_thread(detect_speech, ch.buf[:n])
        if n > len(ch.buf):
            return  # buffer was cut while VAD ran

        if not speech:
            if ch.interim_shown:
                ch.interim_shown = False
                await self.send_results(ch, [], ch.buf_start / RATE, 0.0, True, True, False)
            self.drop_front(ch, n - int(0.5 * RATE))
            return

        first, last = speech[0]["start"], speech[-1]["end"]
        a = max(0, first - PAD)

        def pause_needed(end):
            # A short fragment waits for a longer pause so sentences are not chopped mid-thought.
            is_short = end - first < int(CFG["short_utterance_seconds"] * RATE)
            return int((CFG["short_utterance_pause_seconds"] if is_short else CFG["pause_seconds"]) * RATE)

        # A pause that came and went while the server was busy still ends the utterance,
        # so two people talking close together are not merged into one.
        for seg, following in zip(speech, speech[1:]):
            if following["start"] - seg["end"] + VAD_PAD >= pause_needed(seg["end"]):
                await self.finalize_span(ch, a, min(following["start"], seg["end"] + PAD), True, False)
                return

        if n - last >= pause_needed(last) or stalled:
            await self.finalize_span(ch, a, min(n, last + PAD), True, False)
            return

        # With speaker labels the cap is shorter, so labelled text is not held back as long
        # when people talk without pausing.
        cap = CFG["max_utterance_seconds_with_speakers"] if ch.book is not None else CFG["max_utterance_seconds"]
        if n - first >= int(cap * RATE):
            # No pause for a long time: cut at the last short gap if there is one, else at
            # the quietest instant in the last second.
            cut = quietest_point(ch.buf, n - RATE // 2, RATE // 2)
            if len(speech) > 1:
                cut = (speech[-2]["end"] + speech[-1]["start"]) // 2
            await self.finalize_span(ch, a, cut, False, False)
            return

        if a > RATE:
            # Trim leading silence so the buffer only holds the current utterance.
            self.drop_front(ch, a)
            return

        due = n - ch.interim_len >= int(CFG["interim_every_seconds"] * RATE)
        if self.want_interim and due and not live_engine_busy() and last - first >= int(0.6 * RATE):
            ch.interim_len = n
            # Runs on its own so pause detection keeps ticking while the interim is computed.
            ch.interim_task = asyncio.create_task(
                self.send_interim(ch, ch.buf[a:n].copy(), ch.buf_start, a, n))

    async def send_interim(self, ch, audio, base, a, n):
        try:
            t = time.time()
            segments = await transcribe_live(audio, int(CFG["interim_beam_size"]), False)
            self.infer_secs += time.time() - t
            if ch.buf_start != base or self.closed:
                return  # the utterance was finalized while this ran
            start = (base + a) / RATE
            words = words_from_segments(segments, start)
            if words:
                ch.interim_shown = True
                await self.send_results(ch, words, start, (n - a) / RATE, False, False, False)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("interim failed on channel %d", ch.index)

    async def channel_loop(self, ch):
        while not self.closed:
            await asyncio.sleep(0.25)
            try:
                async with ch.lock:
                    await self.step(ch)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("channel %d step failed", ch.index)

    async def flush(self, from_finalize):
        """Transcribe whatever is pending on every channel.

        Anarlog stops reading at the first from_finalize result, so only the last
        message of the flush carries that flag.
        """
        for i, ch in enumerate(self.channels):
            is_last = i == len(self.channels) - 1
            async with ch.lock:
                n = len(ch.buf)
                speech = detect_speech(ch.buf) if n >= int(0.3 * RATE) else []
                flag = from_finalize and is_last
                if speech:
                    a = max(0, speech[0]["start"] - PAD)
                    await self.finalize_span(ch, a, n, True, flag, beam=int(CFG["interim_beam_size"]))
                else:
                    ch.interim_shown = False
                    self.drop_front(ch, n)
                    if flag:
                        await self.send_results(ch, [], ch.buf_start / RATE, 0.0, True, True, True)

    def close(self):
        """Marks the session over and remembers its speakers for a quick reconnect."""
        self.closed = True
        previous_books["ended"] = time.time()
        previous_books["books"] = {(self.n, ch.index): ch.book for ch in self.channels if ch.book}

"""Live (streaming) emotion recognition: a continuous audio stream in, the emotion of *this moment* out.

How it works
  * Audio arrives in small chunks (e.g. 100 ms from a microphone) at any sample rate.
  * Every `hop_s` seconds the recogniser classifies the audio that ends *now*, with the same model used
    for files. By default (utterance mode) that is the current utterance from its first word up to now (at
    most the last 4 s), which matches the whole-utterance clips the model was trained on: on held-out test
    speakers this scores 0.64 UAR per live output against 0.50 for a fixed 2 s window and 0.70 for offline
    whole-utterance prediction (scripts/eval_live.py). `utterance=False` uses a fixed `window_s` window.
  * An energy-based voice-activity detector with an adaptive noise floor decides whether the person
    is speaking. Pauses are reported as "silence" instead of forcing an emotion onto background noise.
  * Optional exponential smoothing steadies the output across consecutive windows; it is reset after
    a long pause, so a new utterance starts fresh.
  * If inference is slower than the hop, the recogniser skips to the latest audio: the output never
    lags behind the speaker by more than one window + one inference.

Two ways to use it
  * `StreamingEmotionRecognizer`: pure Python, push samples in and get events out (CLI, tests).
  * `LiveServer`: a WebSocket server on 127.0.0.1 used by the web UI. The browser captures the
    microphone and sends 16-bit PCM; the server answers with one JSON event per hop.
"""
from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from collections import deque
from math import gcd
from urllib.parse import urlparse

import numpy as np
from scipy.signal import resample_poly

from .config import NEGATIVE_EMOTIONS, SAMPLE_RATE

DEFAULT_WINDOW_S = 2.0      # context the model sees for each instant
DEFAULT_HOP_S = 0.25        # how often a new emotion is produced
DEFAULT_SMOOTHING = 0.0     # 0 = raw output of every window, 0.9 = very steady (did not help: eval_live.py)
FRAME_S = 0.02              # VAD frame
MIN_SPEECH_DBFS = -55.0     # frames quieter than this are never speech
SPEECH_ABOVE_FLOOR_DB = 8.0
RESET_AFTER_SILENCE_S = 2.0
HANGOVER_S = 0.6           # short pauses between words still count as speaking
# Utterance mode (default): the model hears the current utterance from its first word up to now, like the
# whole-utterance clips it was trained on, instead of a fixed window that mixes in the previous sentence.
PAUSE_S = 0.4              # a pause at least this long ends an utterance; the next word starts a new one
MIN_UTTERANCE_S = 0.8      # no emotion before this much of the utterance has been heard (too little evidence)
MAX_UTTERANCE_S = 4.0      # longer utterances: the most recent 4 s (training clips are 1-5 s)
PRE_ROLL_S = 0.1


class StreamingEmotionRecognizer:
    """Sliding-window emotion recogniser for a continuous audio stream.

    push(samples) is cheap and thread-safe; step() runs the model on the latest window.
    """

    def __init__(self, predictor, input_sr: int = SAMPLE_RATE, window_s: float = DEFAULT_WINDOW_S,
                 hop_s: float = DEFAULT_HOP_S, smoothing: float = DEFAULT_SMOOTHING, utterance: bool = True,
                 max_utterance_s: float = MAX_UTTERANCE_S, min_utterance_s: float = MIN_UTTERANCE_S,
                 pause_s: float = PAUSE_S):
        if not 0.5 <= window_s <= 8.0:
            raise ValueError("window_s must be between 0.5 and 8 s")
        if not 0.05 <= hop_s <= window_s:
            raise ValueError("hop_s must be between 0.05 s and window_s")
        self.predictor, self.emotions = predictor, list(predictor.emotions)
        self.sr, self.window_s, self.hop_s = int(input_sr), float(window_s), float(hop_s)
        self.smoothing = float(np.clip(smoothing, 0.0, 0.95))
        self.utterance, self.max_utt_s, self.min_utt_s, self.pause_s = bool(utterance), max_utterance_s, min_utterance_s, pause_s
        self.win_n, self.hop_n = int(round(window_s * self.sr)), int(round(hop_s * self.sr))
        self._seg_n = int(round(max_utterance_s * self.sr)) if self.utterance else self.win_n
        self._keep_n = max(self.win_n, self._seg_n)      # samples kept in the buffer
        g = gcd(self.sr, SAMPLE_RATE)
        self._up, self._down = SAMPLE_RATE // g, self.sr // g
        self._buf = np.zeros(0, dtype=np.float32)       # last `win_n` samples at the input rate
        self._total = 0                                  # samples received since the start
        self._last_end = 0                               # stream position of the last analysed window end
        self._lock = threading.Lock()
        # frame energies of the last ~10 s -> adaptive noise floor. Seeded with 0.3 s of near-silence so
        # that a stream starting mid-sentence is not taken as "all noise"; real audio outweighs it in ~3 s.
        self._floor = deque([MIN_SPEECH_DBFS - 5] * int(0.3 / FRAME_S), maxlen=int(10 / FRAME_S))
        self._smoothed = None
        self._silence_s = 0.0
        self._pause_run = float("inf")                   # seconds of non-speech since the last speech frame
        self._utt_start = 0                              # stream position where the current utterance began

    # ------------------------------------------------------------------ input
    def push(self, samples: np.ndarray) -> None:
        x = np.asarray(samples, dtype=np.float32).ravel()
        if not x.size:
            return
        with self._lock:
            self._buf = np.concatenate([self._buf, x])[-self._keep_n:]
            self._total += x.size

    def pending(self) -> bool:
        """True when at least one hop of new audio has arrived since the last analysis."""
        return self._total - self._last_end >= self.hop_n

    @property
    def elapsed_s(self) -> float:
        return self._total / self.sr

    # ------------------------------------------------------------------ analysis
    def _frame_db(self, y16: np.ndarray) -> np.ndarray:
        n = int(FRAME_S * SAMPLE_RATE)
        k = len(y16) // n
        if k == 0:
            return np.array([10 * np.log10(np.mean(y16 ** 2) + 1e-12)]) if len(y16) else np.array([-120.0])
        f = y16[:k * n].reshape(k, n)
        return 10 * np.log10(np.mean(f ** 2, axis=1) + 1e-12)

    def step(self) -> dict | None:
        """Classify the most recent window. Returns an event dict, or None if nothing new arrived."""
        with self._lock:
            if self._total - self._last_end < self.hop_n:
                return None
            end, window = self._total, self._buf.copy()
            new_n = min(end - self._last_end, self._keep_n)
            self._last_end = end
        t0 = time.perf_counter()
        y16 = resample_poly(window, self._up, self._down).astype(np.float32) if self._up != self._down else window
        new16 = max(1, int(round(new_n * SAMPLE_RATE / self.sr)))

        db = self._frame_db(y16)
        new_db = db[-max(1, int(round(new16 / (FRAME_S * SAMPLE_RATE)))):]
        recent_db = db[-max(len(new_db), int(round(HANGOVER_S / FRAME_S))):]
        self._floor.extend(new_db.tolist())
        floor = float(np.percentile(self._floor, 10))
        thr = max(MIN_SPEECH_DBFS, floor + SPEECH_ABOVE_FLOOR_DB)
        speech_now = float(np.mean(recent_db > thr))    # speech in the last HANGOVER_S seconds

        # utterance tracking: a speech frame after a long enough pause starts a new utterance
        new_utterance = False
        n_new = len(new_db)
        for k, is_speech in enumerate(new_db > thr):
            if is_speech:
                if self._pause_run >= self.pause_s:
                    self._utt_start = end - int((n_new - k) * FRAME_S * self.sr)
                    new_utterance = True
                self._pause_run = 0.0
            else:
                self._pause_run += FRAME_S
        if new_utterance:
            self._smoothed = None                        # a new sentence starts fresh: no carry-over
        if self.utterance:                               # analyse the current utterance only (max MAX_UTTERANCE_S)
            seg_n = min(len(window), end - self._utt_start + int(PRE_ROLL_S * self.sr), self._seg_n)
        else:                                            # fixed sliding window
            seg_n = min(len(window), self.win_n)
        seg16 = y16[-max(1, int(round(seg_n * SAMPLE_RATE / self.sr))):]
        seg_db = db[-max(1, int(round(len(seg16) / (FRAME_S * SAMPLE_RATE)))):]
        speech_win = float(np.mean(seg_db > thr))       # speech in the analysed segment
        utt_s = (end - self._utt_start) / self.sr
        level = float(new_db.max())
        t_end = end / self.sr
        base = {"t": round(t_end, 3), "window_start": round(max(0.0, t_end - seg_n / self.sr), 3),
                "level_db": round(level, 1), "noise_floor_db": round(floor, 1), "speech_ratio": round(speech_win, 2)}

        if self.utterance:
            enough = utt_s >= self.min_utt_s
        else:
            enough = len(window) >= min(self.win_n, int(0.5 * self.sr))
        if speech_now < 0.15 or speech_win < 0.2 or not enough:
            onset = speech_now >= 0.15 and not enough
            if not onset:
                self._silence_s += (new_n / self.sr)
                if self._silence_s >= RESET_AFTER_SILENCE_S:
                    self._smoothed = None
            return {"type": "silence", **base, "onset": onset,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}

        self._silence_s = 0.0
        raw = self.predictor.predict_segments([seg16])[0]
        a = self.smoothing
        self._smoothed = raw if self._smoothed is None or a == 0 else a * self._smoothed + (1 - a) * raw
        p = self._smoothed / self._smoothed.sum()
        i = int(p.argmax())
        return {"type": "emotion", **base,
                "emotion": self.emotions[i], "confidence": round(float(p[i]), 4),
                "raw_emotion": self.emotions[int(raw.argmax())],
                "negative_affect": round(float(sum(v for e, v in zip(self.emotions, p) if e in NEGATIVE_EMOTIONS)), 4),
                "probs": {e: round(float(v), 4) for e, v in zip(self.emotions, p)},
                "raw_probs": {e: round(float(v), 4) for e, v in zip(self.emotions, raw)},
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}

    def feed(self, samples: np.ndarray) -> list[dict]:
        """push + run every hop that became due (synchronous use: CLI, tests)."""
        self.push(samples)
        out = []
        while self.pending():
            ev = self.step()
            if ev:
                out.append(ev)
        return out


def simulate_stream(predictor, y: np.ndarray, sr: int, chunk_s: float = 0.1, realtime: bool = False, **kw):
    """Play a recording through the recogniser chunk by chunk, as if it came from a microphone."""
    rec = StreamingEmotionRecognizer(predictor, input_sr=sr, **kw)
    n = max(1, int(chunk_s * sr))
    for s in range(0, len(y), n):
        t0 = time.perf_counter()
        yield from rec.feed(y[s:s + n])
        if realtime:
            time.sleep(max(0.0, chunk_s - (time.perf_counter() - t0)))


# ====================================================================== WebSocket server
def _log(msg: str) -> None:
    print(f"[live] {time.strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)


def _local_origin(origin: str | None) -> bool:
    """Accept only pages served from this computer (the Streamlit UI), or no Origin (non-browser clients)."""
    if not origin:
        return True
    return urlparse(origin).hostname in ("localhost", "127.0.0.1", "::1")


class LiveServer:
    """WebSocket server, in a background thread, that turns streamed PCM into live emotion events.

    Protocol (one connection = one live session):
      client -> {"type": "start", "sample_rate": 48000, "model": "wavlm", "mode": "utterance" | "window",
                 "max_utterance_s": 4, "window_s": 2, "hop_s": 0.25, "smoothing": 0}
      server -> {"type": "ready", "emotions": [...], ...}
      client -> binary frames: mono 16-bit little-endian PCM at `sample_rate`
      server -> {"type": "emotion" | "silence", "t": seconds since start, ...}   (one per hop)
      client -> {"type": "stop"}  (or just closes)
    """

    def __init__(self, get_predictor=None, host: str = "127.0.0.1", port: int = 0):
        self.host, self.port = host, port
        self._get_predictor = get_predictor
        self._predictors: dict = {}
        self._plock = threading.Lock()
        self._ready = threading.Event()
        self._thread = None
        self.error = None

    def register(self, name, predictor):
        """Share a predictor that is already loaded (e.g. by the UI) instead of loading a second copy."""
        with self._plock:
            self._predictors[name] = predictor

    def predictor(self, name):
        with self._plock:
            if name not in self._predictors:
                if self._get_predictor is not None:
                    self._predictors[name] = self._get_predictor(name)
                else:
                    from .predict import EmotionPredictor
                    self._predictors[name] = EmotionPredictor(name)
            return self._predictors[name]

    # ------------------------------------------------------------------ lifecycle
    def start(self, timeout: float = 10.0):
        if self._thread and self._thread.is_alive():
            return self
        self._thread = threading.Thread(target=self._run, name="ser-live-server", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout):
            raise RuntimeError("live server did not start")
        if self.error:
            raise RuntimeError(f"live server failed: {self.error}")
        return self

    @property
    def url(self):
        return f"ws://{self.host}:{self.port}"

    def _run(self):
        try:
            asyncio.run(self._main())
        except Exception as e:      # pragma: no cover - reported through start()
            self.error = e
            self._ready.set()

    async def _main(self):
        from websockets.asyncio.server import serve
        async with serve(self._handle, self.host, self.port, max_size=2 ** 20) as server:
            self.port = server.sockets[0].getsockname()[1]
            self._ready.set()
            await asyncio.Future()  # run forever (daemon thread ends with the process)

    # ------------------------------------------------------------------ one session
    async def _handle(self, ws):
        from websockets.exceptions import ConnectionClosed
        origin = ws.request.headers.get("Origin")
        if not _local_origin(origin):
            _log(f"refused connection from origin {origin!r}")
            await ws.close(1008, "origin not allowed")
            return
        _log(f"session opened (origin {origin})")
        try:
            cfg = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
            assert cfg.get("type") == "start"
            await ws.send(json.dumps({"type": "status", "message": "loading model"}))
            predictor = await asyncio.to_thread(self.predictor, cfg.get("model") or "wavlm")
            rec = StreamingEmotionRecognizer(
                predictor, input_sr=int(cfg.get("sample_rate", SAMPLE_RATE)),
                window_s=float(cfg.get("window_s", DEFAULT_WINDOW_S)), hop_s=float(cfg.get("hop_s", DEFAULT_HOP_S)),
                smoothing=float(cfg.get("smoothing", DEFAULT_SMOOTHING)),
                utterance=cfg.get("mode", "utterance") != "window",
                max_utterance_s=float(cfg.get("max_utterance_s", MAX_UTTERANCE_S)))
        except ConnectionClosed:
            return
        except Exception as e:
            _log(f"session failed to start: {type(e).__name__}: {e}")
            await ws.send(json.dumps({"type": "error", "message": f"{type(e).__name__}: {e}"}))
            await ws.close(1011, "bad start message")
            return
        _log(f"session ready: model {cfg.get('model') or 'wavlm'}, {rec.sr} Hz, "
             + (f"per utterance (max {rec.max_utt_s} s)" if rec.utterance else f"window {rec.window_s} s")
             + f", hop {rec.hop_s} s, smoothing {rec.smoothing}")
        await ws.send(json.dumps({"type": "ready", "emotions": rec.emotions, "model": cfg.get("model") or "wavlm",
                                  "window_s": rec.window_s, "hop_s": rec.hop_s, "smoothing": rec.smoothing,
                                  "sample_rate": rec.sr}))
        wake = asyncio.Event()

        async def infer_loop():
            while True:
                await wake.wait()
                wake.clear()
                while rec.pending():                     # skips to the latest audio if inference is slow
                    ev = await asyncio.to_thread(rec.step)
                    if ev:
                        await ws.send(json.dumps(ev))

        task = asyncio.create_task(infer_loop())
        try:
            async for msg in ws:
                if isinstance(msg, bytes):
                    if len(msg) % 2:
                        msg = msg[:-1]
                    rec.push(np.frombuffer(msg, dtype="<i2").astype(np.float32) / 32768.0)
                    wake.set()
                elif json.loads(msg).get("type") == "stop":
                    break
        except ConnectionClosed:
            pass
        finally:
            _log(f"session closed after {rec.elapsed_s:.1f} s of audio")
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, ConnectionClosed):
                pass

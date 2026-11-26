"""Local Chinese dictation: microphone → Silero VAD → SenseVoice (sherpa-onnx).

The microphone is open only between ``Listener.start()`` and the ``stopped``
event. Audio stays in memory and is never written to disk or sent anywhere.
Each VAD segment (a phrase ending in ~0.5 s of silence) is recognized as a whole
and returned as one ``text`` event, already punctuated by SenseVoice's ITN.

Threads: the PortAudio callback only queues samples; one worker per session
opens the stream, runs VAD and recognition, and reports ``SpeechEvent``s that
the engine thread drains with ``poll()``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import queue
import threading
import time
from typing import Any, Mapping, Optional

import numpy as np

SAMPLE_RATE = 16000
MODEL_FILES = ("model.int8.onnx", "tokens.txt", "silero_vad.onnx")
LANGUAGES = ("zh", "auto", "en", "yue")
# Silence after which a phrase is cut and recognized.
PHRASE_SILENCE_S = 0.5
# Hard cap for one phrase; SenseVoice handles up to ~30 s well.
PHRASE_MAX_S = 20.0
# CoreAudio delivers silence (not an error) when microphone access is denied.
SILENT_MIC_S = 1.5


@dataclass(frozen=True)
class SpeechEvent:
    """``kind``: audio_ready, speech_start, speech_end, text, stopped, or error.

    ``info`` carries timing diagnostics (never audio or text): for
    ``audio_ready`` ``open_s`` (opening the input stream) and ``first_audio_s``
    (session start to the first audio block); for ``text`` ``segment_s`` (the
    phrase's audio length) and ``asr_s`` (recognition time). A phrase recognized
    as nothing still produces a ``text`` event, with empty ``text``.
    """
    kind: str
    time: float
    text: str = ""
    detail: str = ""
    info: Optional[Mapping[str, Any]] = None


def missing_model_files(model_dir: Path) -> list[str]:
    return [name for name in MODEL_FILES if not (Path(model_dir) / name).is_file()]


class Recognizer:
    """SenseVoice + Silero VAD model holder. Loading takes about half a second."""

    def __init__(self, model_dir: Path, language: str = "zh", threads: int = 2) -> None:
        if language not in LANGUAGES:
            raise ValueError(f"language 必须是 {', '.join(LANGUAGES)} 之一。")
        missing = missing_model_files(model_dir)
        if missing:
            raise RuntimeError(f"缺少语音模型文件 {', '.join(missing)}。请运行：pdm run speech-model")
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise ImportError("缺少 sherpa-onnx。请运行：pdm install") from exc
        self._sherpa = sherpa_onnx
        model_dir = Path(model_dir)
        self._asr = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_dir / "model.int8.onnx"), tokens=str(model_dir / "tokens.txt"),
            num_threads=threads, language=language, use_itn=True,
        )
        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = str(model_dir / "silero_vad.onnx")
        config.silero_vad.min_silence_duration = PHRASE_SILENCE_S
        config.silero_vad.max_speech_duration = PHRASE_MAX_S
        config.sample_rate = SAMPLE_RATE
        self._vad_config = config
        self.window = config.silero_vad.window_size

    def new_vad(self):
        return self._sherpa.VoiceActivityDetector(self._vad_config, buffer_size_in_seconds=60)

    def transcribe(self, samples: np.ndarray) -> str:
        stream = self._asr.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        self._asr.decode_stream(stream)
        return stream.result.text.strip()


def _open_microphone(callback):
    import sounddevice
    return sounddevice.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                   blocksize=1024, callback=callback)


class Listener:
    """One microphone session at a time.

    ``start()`` returns immediately; the worker opens the stream. ``stop()`` closes
    the microphone, recognizes what is still buffered, then emits ``stopped``.
    ``discard()`` stops without recognizing the remainder. ``_open_stream`` is a
    test seam that receives the audio callback and returns a context-manager stream.
    """

    def __init__(self, recognizer, *, _open_stream=_open_microphone, clock=time.monotonic) -> None:
        self._recognizer = recognizer
        self._open_stream = _open_stream
        self._clock = clock
        self._events: queue.SimpleQueue = queue.SimpleQueue()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._discard = threading.Event()
        self._level = 0.0

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def level(self) -> float:
        """Recent input loudness mapped to 0–1 (for display only)."""
        return self._level

    def start(self) -> None:
        if self.running:
            raise RuntimeError("语音输入已在进行中。")
        self._stop.clear()
        self._discard.clear()
        self._level = 0.0
        self._thread = threading.Thread(target=self._session, name="dictation", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def discard(self) -> None:
        self._discard.set()
        self._stop.set()

    def poll(self) -> list[SpeechEvent]:
        out = []
        while True:
            try:
                out.append(self._events.get_nowait())
            except queue.Empty:
                return out

    def _emit(self, kind: str, text: str = "", detail: str = "", info=None) -> None:
        self._events.put(SpeechEvent(kind, self._clock(), text, detail, info))

    def _session(self) -> None:
        audio: queue.SimpleQueue = queue.SimpleQueue()

        def callback(indata, frames, time_info, status):  # PortAudio thread
            audio.put(indata[:, 0].copy())

        speaking = False
        try:
            vad = self._recognizer.new_vad()
            window = self._recognizer.window
            pending = np.zeros(0, dtype=np.float32)
            started = self._clock()
            peak = 0.0
            first_audio = False
            with self._open_stream(callback):
                opened = self._clock()
                while not self._stop.is_set():
                    if peak == 0.0 and self._clock() - started >= SILENT_MIC_S:
                        self._emit("error", detail="microphone_silent")
                        self._discard.set()
                        break
                    try:
                        block = audio.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if not first_audio:
                        first_audio = True
                        now = self._clock()
                        self._emit("audio_ready", info={"open_s": round(opened - started, 3),
                                                        "first_audio_s": round(now - started, 3)})
                    if block.size:
                        peak = max(peak, float(np.max(np.abs(block))))
                        rms = float(np.sqrt(np.mean(block * block)))
                        self._level = min(1.0, rms / 0.08)
                    pending = np.concatenate([pending, block])
                    while pending.size >= window:
                        vad.accept_waveform(pending[:window])
                        pending = pending[window:]
                    detected = bool(vad.is_speech_detected())
                    if detected != speaking:
                        speaking = detected
                        self._emit("speech_start" if detected else "speech_end")
                    self._drain(vad)
            self._level = 0.0
            if not self._discard.is_set():
                if pending.size:
                    vad.accept_waveform(pending)
                vad.flush()
                self._drain(vad)
        except Exception as exc:
            self._emit("error", detail=f"{type(exc).__name__}: {exc}")
        finally:
            self._level = 0.0
            if speaking:
                self._emit("speech_end")
            self._emit("stopped")

    def _drain(self, vad) -> None:
        while not vad.empty():
            samples = np.asarray(vad.front.samples, dtype=np.float32)
            vad.pop()
            if self._discard.is_set():
                continue
            began = self._clock()
            text = self._recognizer.transcribe(samples)
            self._emit("text", text, info={"segment_s": round(samples.size / SAMPLE_RATE, 3),
                                           "asr_s": round(self._clock() - began, 3)})

    def close(self) -> None:
        self.discard()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

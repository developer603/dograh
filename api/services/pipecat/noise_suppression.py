"""Shared live-audio noise suppression.

This module keeps the live audio path transport-agnostic:

`transport PCM -> AudioNormalizer -> NoiseSuppressionProcessor -> transport PCM`

The processor is intentionally fail-open. If the RNNoise native bindings are not
available, or any step raises, it returns the original audio unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from typing import Any, Callable, Iterable

import numpy as np
from loguru import logger
from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.frames.frames import FilterControlFrame, FilterEnableFrame

try:  # pragma: no cover - the runtime image may or may not ship soxr
    import soxr
except Exception:  # pragma: no cover
    soxr = None

try:  # pragma: no cover - the runtime image may or may not ship scipy
    from scipy.signal import resample_poly
except Exception:  # pragma: no cover
    resample_poly = None

RNNOISE_FRAME_SAMPLES = 480
RNNOISE_TARGET_SAMPLE_RATE = 48000


@dataclass(frozen=True)
class NormalizedAudio:
    """Mono int16 PCM with the original source sample rate."""

    pcm: np.ndarray
    sample_rate: int


class AudioNormalizer:
    """Normalize live audio to mono int16 PCM without changing sample rate."""

    @staticmethod
    def normalize(audio: Any, sample_rate: int) -> NormalizedAudio:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")

        pcm = AudioNormalizer._to_int16_pcm(audio)
        if pcm.ndim == 2:
            if pcm.shape[0] <= 8 and pcm.shape[1] > pcm.shape[0]:
                pcm = pcm.mean(axis=0)
            elif pcm.shape[1] <= 8:
                pcm = pcm.mean(axis=1)
            else:
                pcm = pcm.reshape(-1)

        pcm = np.asarray(np.rint(pcm), dtype=np.int16).reshape(-1)
        return NormalizedAudio(pcm=pcm, sample_rate=sample_rate)

    @staticmethod
    def _to_int16_pcm(audio: Any) -> np.ndarray:
        if isinstance(audio, (bytes, bytearray, memoryview)):
            raw = bytes(audio)
            if len(raw) % 2 != 0:
                raise ValueError("PCM byte stream must have an even length")
            return np.frombuffer(raw, dtype=np.int16)

        array = np.asarray(audio)
        if array.size == 0:
            return np.asarray(array, dtype=np.int16)

        if array.dtype == np.int16:
            return array

        if np.issubdtype(array.dtype, np.floating):
            peak = float(np.max(np.abs(array))) if array.size else 0.0
            scale = 32768.0 if peak <= 1.5 else 1.0
            return np.clip(np.rint(array * scale), -32768, 32767).astype(np.int16)

        if np.issubdtype(array.dtype, np.integer):
            return np.clip(array, -32768, 32767).astype(np.int16)

        raise ValueError(f"Unsupported audio type: {type(audio)!r}")


class _NativeRNNoiseBackend:
    """Best-effort loader for the low-level RNNoise bindings.

    The exact module/function names vary between packaging layouts, so this
    adapter looks for the native entry points directly instead of the higher
    level `pyrnnoise.RNNoise` wrapper.
    """

    _CANDIDATE_MODULES = (
        "pyrnnoise._rnnoise",
        "pyrnnoise.rnnoise",
        "pyrnnoise._lib",
        "rnnoise",
        "rnnoise._rnnoise",
    )

    _PROCESS_NAMES = (
        "rnnoise_process_frame",
        "process_frame",
        "process",
    )
    _CREATE_NAMES = ("rnnoise_create", "create", "create_state")
    _DESTROY_NAMES = ("rnnoise_destroy", "destroy", "delete", "free")

    def __init__(self) -> None:
        self._module = None
        self._state = None
        self._process: Callable[..., Any] | None = None
        self._destroy: Callable[..., Any] | None = None
        self._load()

    @property
    def available(self) -> bool:
        return self._module is not None and self._process is not None

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        if not self.available:
            raise RuntimeError("RNNoise native backend is not available")

        assert self._process is not None
        result = self._invoke_process(self._process, frame)
        if result is None:
            return np.asarray(frame, dtype=np.float32)

        if isinstance(result, tuple):
            result = result[0]

        out = np.asarray(result)
        if np.issubdtype(out.dtype, np.integer):
            out = out.astype(np.float32) / 32768.0
        else:
            out = out.astype(np.float32)
        return out.reshape(-1)

    def close(self) -> None:
        if self._destroy is not None and self._state is not None:
            try:
                self._destroy(self._state)
            except Exception:  # pragma: no cover - cleanup must stay silent
                pass
        self._state = None

    def _load(self) -> None:
        for module_name in self._CANDIDATE_MODULES:
            try:
                module = __import__(module_name, fromlist=["*"])
            except Exception:
                continue

            process = self._find_attr(module, self._PROCESS_NAMES)
            if process is None:
                continue

            self._module = module
            self._process = process

            creator = self._find_attr(module, self._CREATE_NAMES)
            if creator is not None:
                try:
                    self._state = creator()
                except TypeError:
                    self._state = creator(RNNOISE_TARGET_SAMPLE_RATE)
                except Exception:
                    self._state = None

            self._destroy = self._find_attr(module, self._DESTROY_NAMES)
            logger.info("RNNoise native backend loaded from {}", module_name)
            return

        logger.info("RNNoise native backend unavailable; noise suppression will fail open")

    @staticmethod
    def _find_attr(module: Any, names: Iterable[str]) -> Callable[..., Any] | None:
        for name in names:
            attr = getattr(module, name, None)
            if callable(attr):
                return attr
        return None

    def _invoke_process(self, fn: Callable[..., Any], frame: np.ndarray) -> Any:
        if self._state is not None:
            for args in ((self._state, frame), (self._state, frame, len(frame))):
                try:
                    return fn(*args)
                except TypeError:
                    continue
                except Exception:
                    raise

        for args in ((frame,), (frame, len(frame))):
            try:
                return fn(*args)
            except TypeError:
                continue
            except Exception:
                raise

        raise TypeError("RNNoise native backend did not accept any known call signature")


class NoiseSuppressionProcessor:
    """Transport-independent RNNoise processor for live PCM audio."""

    def __init__(
        self,
        *,
        source_sample_rate: int | None = None,
        backend: Any | None = None,
        target_sample_rate: int = RNNOISE_TARGET_SAMPLE_RATE,
    ) -> None:
        self.source_sample_rate = source_sample_rate
        self.target_sample_rate = target_sample_rate
        self._backend = backend if backend is not None else _NativeRNNoiseBackend()

    @property
    def available(self) -> bool:
        return bool(getattr(self._backend, "available", self._backend is not None))

    async def start(self, sample_rate: int):
        self.source_sample_rate = sample_rate
        self.processor.source_sample_rate = sample_rate

    async def stop(self):
        backend = getattr(self.processor, "_backend", None)
        close = getattr(backend, "close", None)
        if callable(close):
            close()

    async def process_frame(self, frame: FilterControlFrame):
        if isinstance(frame, FilterEnableFrame):
            self._filtering = frame.enable

    async def filter(self, audio: bytes) -> bytes:
        if not self._filtering:
            return audio
        result = self.processor.process(audio, sample_rate=self.source_sample_rate)
        return result if isinstance(result, bytes) else bytes(result)

    def process(self, audio: Any, sample_rate: int | None = None) -> Any:
        """Denoise audio and preserve the original type on success."""

        resolved_rate = sample_rate or self.source_sample_rate
        if not resolved_rate:
            return audio

        try:
            normalized = AudioNormalizer.normalize(audio, resolved_rate)
            processed = self._process_normalized(normalized)
            return self._restore_type(audio, processed)
        except Exception:
            return audio

    def denoise(self, audio: Any, sample_rate: int | None = None) -> Any:
        return self.process(audio, sample_rate=sample_rate)

    def filter_audio(self, audio: Any, sample_rate: int | None = None) -> Any:
        return self.process(audio, sample_rate=sample_rate)

    def __call__(self, audio: Any, sample_rate: int | None = None) -> Any:
        return self.process(audio, sample_rate=sample_rate)

    def _process_normalized(self, normalized: NormalizedAudio) -> np.ndarray:
        if not self.available:
            return normalized.pcm

        pcm_48k = self._resample(normalized.pcm, normalized.sample_rate, self.target_sample_rate)
        if pcm_48k.size == 0:
            return normalized.pcm

        frame_count = int(np.ceil(pcm_48k.size / RNNOISE_FRAME_SAMPLES))
        padded = np.pad(
            pcm_48k,
            (0, frame_count * RNNOISE_FRAME_SAMPLES - pcm_48k.size),
            mode="constant",
        )
        frames = padded.reshape(frame_count, RNNOISE_FRAME_SAMPLES)

        denoised_frames = []
        for frame in frames:
            float_frame = frame.astype(np.float32) / 32768.0
            backend_frame = self._backend.process_frame(float_frame)
            backend_frame = np.asarray(backend_frame)
            if np.issubdtype(backend_frame.dtype, np.integer):
                backend_frame = backend_frame.astype(np.float32) / 32768.0
            else:
                backend_frame = backend_frame.astype(np.float32)
            backend_frame = backend_frame.reshape(-1)
            if backend_frame.size != RNNOISE_FRAME_SAMPLES:
                raise ValueError(
                    f"RNNoise frame size mismatch: expected {RNNOISE_FRAME_SAMPLES}, got {backend_frame.size}"
                )
            denoised_frames.append(backend_frame)

        # Frames come back as float in [-1, 1]; _resample expects int16-scale
        # input, so rescale here or every sample rounds to zero.
        denoised_48k = np.clip(
            np.rint(np.concatenate(denoised_frames) * 32768.0), -32768, 32767
        ).astype(np.int16)
        denoised_source = self._resample(denoised_48k, self.target_sample_rate, normalized.sample_rate)
        return self._match_length(denoised_source, normalized.pcm.size)

    @staticmethod
    def _restore_type(original: Any, pcm: np.ndarray) -> Any:
        if isinstance(original, np.ndarray):
            return pcm
        return pcm.tobytes()

    @staticmethod
    def _match_length(pcm: np.ndarray, length: int) -> np.ndarray:
        if pcm.size > length:
            return pcm[:length]
        if pcm.size < length:
            return np.pad(pcm, (0, length - pcm.size), mode="constant")
        return pcm

    @staticmethod
    def _resample(pcm: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
        if source_rate == target_rate or pcm.size == 0:
            return np.asarray(pcm, dtype=np.int16)

        audio = pcm.astype(np.float32) / 32768.0
        if soxr is not None:
            resampled = soxr.resample(audio, source_rate, target_rate)
        elif resample_poly is not None:
            factor = gcd(source_rate, target_rate)
            resampled = resample_poly(audio, target_rate // factor, source_rate // factor)
        else:  # pragma: no cover - our test environment always has a resampler
            raise RuntimeError("No resampling backend available")

        return np.clip(np.rint(resampled * 32768.0), -32768, 32767).astype(np.int16)


class TransportNoiseFilter(BaseAudioFilter):
    """Adapter used by the transport factories.

    The adapter keeps the transport wiring simple and allows the processor to
    stay transport-independent.
    """

    def __init__(
        self,
        *,
        source_sample_rate: int | None = None,
        processor: NoiseSuppressionProcessor | None = None,
    ) -> None:
        self.source_sample_rate = source_sample_rate
        self.processor = processor or NoiseSuppressionProcessor(
            source_sample_rate=source_sample_rate
        )
        self._filtering = True

    async def start(self, sample_rate: int):
        self.source_sample_rate = sample_rate
        self.processor.source_sample_rate = sample_rate

    async def stop(self):
        backend = getattr(self.processor, "_backend", None)
        close = getattr(backend, "close", None)
        if callable(close):
            close()

    async def process_frame(self, frame: FilterControlFrame):
        if isinstance(frame, FilterEnableFrame):
            self._filtering = frame.enable

    async def filter(self, audio: bytes) -> bytes:
        if not self._filtering:
            return audio
        result = self.processor.process(audio, sample_rate=self.source_sample_rate)
        return result if isinstance(result, bytes) else bytes(result)

    def process(self, audio: Any, sample_rate: int | None = None) -> Any:
        return self.processor.process(audio, sample_rate=sample_rate or self.source_sample_rate)

    def filter_audio(self, audio: Any, sample_rate: int | None = None) -> Any:
        return self.process(audio, sample_rate=sample_rate)

    def denoise(self, audio: Any, sample_rate: int | None = None) -> Any:
        return self.process(audio, sample_rate=sample_rate)

    def __call__(self, audio: Any, sample_rate: int | None = None) -> Any:
        return self.process(audio, sample_rate=sample_rate)

"""Pipecat TTS adapter for Brioworkx's canonical ``POST /v1/tts`` route."""
from collections.abc import AsyncGenerator
import aiohttp
from loguru import logger
from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.services.speaches.tts import SpeachesTTSService
from pipecat.utils.tracing.service_decorators import traced_tts

class BrioworkxTTSService(SpeachesTTSService):
    """Use Brioworkx OmniVoice without assuming OpenAI's /audio/speech path."""
    def __init__(self, *, gateway_url: str, api_key: str, **kwargs):
        super().__init__(api_key=api_key, base_url=gateway_url, **kwargs)
        self._brioworkx_tts_url = f"{gateway_url.rstrip('/').removesuffix('/v1')}/v1/tts"
        self._brioworkx_api_key = api_key

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        logger.debug(f"{self}: Generating Brioworkx TTS [{text}]")
        payload = {"input": text,
                   "voice": self._settings.voice, "response_format": "pcm"}
        if self._settings.speed:
            payload["speed"] = self._settings.speed
        if self._settings.instructions:
            payload["instructions"] = self._settings.instructions
        # Without this the backend falls back to its container-level TTS_LANGUAGE
        # env default (english on this deploy) regardless of the text's script -
        # see tts/main.py _resolve_language(): explicit request wins, then env,
        # then a Tamil-script auto-detect that the env default was silently
        # overriding.
        language = getattr(self._settings, "language", None)
        if language:
            payload["language"] = str(language)
        try:
            headers = {"Authorization": f"Bearer {self._brioworkx_api_key}"}
            timeout = aiohttp.ClientTimeout(total=60.0)
            async with aiohttp.ClientSession(timeout=timeout) as client:
                async with client.post(self._brioworkx_tts_url,
                                       headers=headers, json=payload) as response:
                    if response.status != 200:
                        body = (await response.text())[:500]
                        logger.error(f"{self} Brioworkx TTS error (status: {response.status}, body: {body})")
                        yield ErrorFrame(error=f"Brioworkx TTS returned HTTP {response.status}")
                        return
                    await self.start_tts_usage_metrics(text)
                    sample_rate = self.sample_rate or 24000
                    chunk_size = self.chunk_size or 9600
                    remainder = b""
                    async for chunk in response.content.iter_chunked(chunk_size):
                        if chunk:
                            await self.stop_ttfb_metrics()
                            chunk = remainder + chunk
                            aligned_len = len(chunk) - (len(chunk) % 2)
                            if aligned_len:
                                yield TTSAudioRawFrame(chunk[:aligned_len], sample_rate, 1, context_id=context_id)
                            remainder = chunk[aligned_len:]
                    if remainder:
                        logger.warning(f"{self} dropped {len(remainder)} trailing byte(s) from unaligned PCM stream")
        except aiohttp.ClientError as exc:
            logger.exception(f"{self} Brioworkx TTS connection error: {exc}")
            yield ErrorFrame(error=f"Brioworkx TTS connection error: {exc}")

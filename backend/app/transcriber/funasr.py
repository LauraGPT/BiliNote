import math
import os

import httpx

from app.models.transcriber_model import TranscriptResult, TranscriptSegment
from app.transcriber.base import Transcriber


class FunASRTranscriber(Transcriber):
    """Use a local SenseVoice server without sharing LLM credentials or proxies."""

    def transcript(self, file_path: str) -> TranscriptResult:
        port = os.getenv("FUNASR_PORT", "8000").strip()
        if not port.isascii() or not port.isdecimal() or len(port) > 5 or not 1 <= int(port) <= 65535:
            raise ValueError("FUNASR_PORT 必须是 1 至 65535 之间的端口号")

        url = f"http://127.0.0.1:{int(port)}/v1/audio/transcriptions"
        try:
            with open(file_path, "rb") as audio, httpx.Client(
                trust_env=False, follow_redirects=False, timeout=httpx.Timeout(600, connect=5)
            ) as client:
                response = client.post(
                    url,
                    files={"file": audio},
                    data={"model": "sensevoice", "response_format": "verbose_json"},
                )
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"FunASR 转写失败，请检查本机 {port} 端口的 SenseVoice 服务") from exc

        try:
            data = response.json()
            full_text = data["text"].strip()
            segments = []
            for item in data["segments"]:
                start, end = float(item["start"]), float(item["end"])
                if not 0 <= start < end or not math.isfinite(end):
                    raise ValueError("invalid timestamps")
                text = item["text"].strip()
                if text:
                    segments.append(TranscriptSegment(start=start, end=end, text=text))
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise RuntimeError("FunASR 未返回有效的带时间戳转写结果") from exc
        if not full_text or not segments:
            raise RuntimeError("FunASR 未识别到语音，请检查音轨")

        return TranscriptResult(
            language=data.get("language"), full_text=full_text, segments=segments, raw=data
        )

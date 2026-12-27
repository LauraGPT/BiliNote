"""Exercise the local adapter without launching a model or the full web app."""
import sys
import types
from pathlib import Path

import httpx
import pytest


@pytest.fixture
def transcriber(monkeypatch):
    app = types.ModuleType("app")
    app.__path__ = [str(Path(__file__).resolve().parents[1] / "app")]
    monkeypatch.setitem(sys.modules, "app", app)
    from app.transcriber.funasr import FunASRTranscriber

    return FunASRTranscriber()


def mock_server(monkeypatch, handler):
    client = httpx.Client

    def create(**kwargs):
        assert kwargs["trust_env"] is False
        return client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "Client", create)


def test_local_transcription_keeps_seconds_and_uses_no_key(monkeypatch, transcriber, tmp_path):
    monkeypatch.delenv("FUNASR_PORT", raising=False)
    audio = tmp_path / "video.mp3"
    audio.write_bytes(b"audio-data")

    def handle(request):
        assert request.method == "POST"
        assert str(request.url) == "http://127.0.0.1:8000/v1/audio/transcriptions"
        assert "authorization" not in request.headers
        assert b"audio-data" in request.content
        assert b"verbose_json" in request.content and b"sensevoice" in request.content
        return httpx.Response(200, json={
            "language": "yue", "text": "早晨",
            "segments": [{"start": 0.25, "end": 1.5, "text": "早晨"}],
        })

    mock_server(monkeypatch, handle)
    result = transcriber.transcript(str(audio))
    assert result.full_text == "早晨" and result.language == "yue"
    assert [(s.start, s.end, s.text) for s in result.segments] == [(0.25, 1.5, "早晨")]


@pytest.mark.parametrize("port", ["0", "65536", "8000/path", "example.com"])
def test_invalid_port_stops_before_opening_audio(monkeypatch, transcriber, port):
    monkeypatch.setenv("FUNASR_PORT", port)
    with pytest.raises(ValueError, match="FUNASR_PORT"):
        transcriber.transcript("missing.mp3")


@pytest.mark.parametrize("status", [200, 307, 503])
def test_bad_timing_or_http_error_never_retries_elsewhere(monkeypatch, transcriber, tmp_path, status):
    monkeypatch.setenv("FUNASR_PORT", "9123")
    audio = tmp_path / "video.mp3"
    audio.write_bytes(b"audio-data")
    calls = []

    def handle(request):
        calls.append(str(request.url))
        return httpx.Response(status, headers={"Location": "https://example.org/"}, json={
            "text": "test", "segments": [{"start": 0, "end": 0, "text": "test"}],
        })

    mock_server(monkeypatch, handle)
    with pytest.raises(RuntimeError, match="FunASR"):
        transcriber.transcript(str(audio))
    assert calls == ["http://127.0.0.1:9123/v1/audio/transcriptions"]

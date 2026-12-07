<p align="center">
  <img src="https://img.shields.io/badge/voxcube--stt-v0.1.0-0045AD?style=flat-square" alt="voxcube-stt v0.1.0" />
  <img src="https://img.shields.io/badge/ONNX-PyTorch--Free-009B48?style=flat-square" alt="PyTorch-Free ONNX" />
  <img src="https://img.shields.io/badge/VAD-Silero%20Anti--Hallucination-FFD500?style=flat-square" alt="Silero VAD" />
  <img src="https://img.shields.io/badge/FastAPI-Docker%20Ready-B90000?style=flat-square" alt="FastAPI Docker Ready" />
  <img src="https://img.shields.io/badge/license-MIT-FF5900?style=flat-square" alt="MIT License" />
</p>

# voxcube-stt

**Production-ready, PyTorch-free Speech-to-Text microservice built on ONNX Parakeet + Silero VAD anti-hallucination gating, pluggable Faster-Whisper fallback, async CPU concurrency control, and zero-disk in-memory `ffmpeg` PCM normalization.**

---

## Architecture

```mermaid
flowchart LR
    Client["Client Upload<br/>OGG / MP3 / M4A / WAV"] --> API["FastAPI Layer<br/>Content-Length Guard<br/>+ Chunked Upload Cap"]
    API --> Sem["Async CPU Semaphore<br/>VOXCUBE_CONCURRENCY<br/>503 Backpressure"]
    Sem --> Dec["In-Memory ffmpeg Pipe<br/>16 kHz Mono Float32 PCM<br/>Hard -t Duration Clip"]
    Dec --> Engine["Pluggable STTEngine<br/>(asyncio.to_thread)"]
    Engine --> Parakeet["ParakeetOnnxEngine<br/>ONNX int8 + Silero VAD Gate"]
    Engine -.-> Whisper["FasterWhisperEngine<br/>CTranslate2 Optional Extra"]
    Parakeet --> Out["Structured JSON<br/>text / empty / duration_s / latency_ms"]
    Whisper -.-> Out
```

## Key Engineering Features

- **PyTorch-free CPU inference**: Runs NVIDIA Parakeet TDT 0.6B v3 (`int8`) via `onnx-asr` + `onnxruntime` (~670 MB weights, ~2 GB RAM) with `enable_cpu_mem_arena=False` to prevent long-running RSS memory drift.
- **Silero VAD anti-hallucination gating**: Routes decoded PCM through Silero Voice Activity Detection (`with_vad`) so silent or noise-only clips deterministically yield `{"text": "", "empty": true}` instead of hallucinated phrases.
- **Zero-disk in-memory audio normalization**: Streams arbitrary containers (`OGG/Opus`, `MP3`, `M4A`, `WAV`, `WebM`) through `ffmpeg` stdin/stdout pipes directly into `16 kHz` mono `float32` NumPy arrays with hard `-t` duration clipping and authoritative PCM sample-count validation.
- **Deterministic CPU concurrency budget**: Enforces `VOXCUBE_THREADS * VOXCUBE_CONCURRENCY` via an `asyncio.Semaphore` with fast-fail HTTP `503` (`engine_busy`) backpressure while offloading blocking inference to worker threads so `/health` and `/metrics` remain responsive.
- **Pluggable engine protocol**: Swap `VOXCUBE_ENGINE=parakeet_onnx` or `VOXCUBE_ENGINE=faster_whisper` without changing API callers.
- **SSRF-safe URL ingestion & optional MCP diagnostics**: Remote URL fetching is disabled by default unless `VOXCUBE_URL_ALLOWLIST` is set; an optional read-only MCP diagnostics server mounts cleanly at `/mcp` when `mcp` is installed.
- **Privacy-preserving logs**: Records timing, size, and status codes only — never logs spoken transcript text.

---

## Quickstart

### Docker Compose

```bash
docker compose up --build
```

Check service readiness:

```bash
curl http://localhost:8900/health
```

Transcribe a voice note or audio clip:

```bash
curl -X POST http://localhost:8900/v1/transcribe \
  -F "file=@sample.ogg" \
  -F "language=en"
```

Example response:

```json
{
  "text": "Deterministic voice pipelines should never hallucinate on silence.",
  "empty": false,
  "language": "en",
  "duration_s": 3.42,
  "engine": "parakeet_onnx",
  "model": "nemo-parakeet-tdt-0.6b-v3",
  "latency_ms": 214
}
```

### Local Development & Tests

```bash
pip install -e ".[dev]"
pytest -v
```

All unit and API integration tests mock model weights and `ffmpeg` subprocesses so the full suite runs locally in under one second without downloading weights.

---

## Configuration (`VOXCUBE_*`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `VOXCUBE_ENGINE` | `parakeet_onnx` | Active driver (`parakeet_onnx` or `faster_whisper`). |
| `VOXCUBE_MODEL` | `nemo-parakeet-tdt-0.6b-v3` | Model identifier loaded by the selected engine. |
| `VOXCUBE_QUANTIZATION` | `int8` | Quantization / compute precision (`int8`, `fp32`, etc.). |
| `VOXCUBE_THREADS` | `4` | ONNX Runtime / CTranslate2 intra-op CPU threads per job. |
| `VOXCUBE_CONCURRENCY` | `1` | Max simultaneous inference jobs (`THREADS * CONCURRENCY <= CPUs`). |
| `VOXCUBE_QUEUE_TIMEOUT_S` | `20` | Seconds a request waits for a slot before returning HTTP `503`. |
| `VOXCUBE_TIMEOUT_S` | `60` | Hard decode + inference timeout per request. |
| `VOXCUBE_MAX_SIZE_MB` | `25` | Hard upload byte cap enforced at middleware and chunk reader. |
| `VOXCUBE_MAX_DURATION_S` | `120` | Hard audio duration cap enforced via `ffmpeg -t` and PCM sample count. |
| `VOXCUBE_URL_ALLOWLIST` | `""` | Comma-separated hostnames permitted for `POST /v1/transcribe/url` (disabled when empty). |
| `VOXCUBE_WARMUP_ENABLED` | `1` | Preloads weights in a background task at startup without blocking `/health`. |
| `VOXCUBE_MCP_ENABLED` | `1` | Mounts optional read-only diagnostic MCP tools at `/mcp` if `mcp` is installed. |

---

## HTTP Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/`, `/health` | Liveness and engine readiness probe (`ready: true/false`). |
| `GET` | `/metrics` | Zero-dependency Prometheus RED metrics (`voxcube_http_requests_total`). |
| `POST` | `/v1/transcribe` | Multipart audio upload (`file`, optional `language`, `max_duration_s`). |
| `POST` | `/v1/transcribe/url` | Allowlist-gated remote URL transcription (disabled by default). |
| `POST` | `/mcp` | Optional MCP read-only diagnostics (`voxcube_describe`, `voxcube_readiness`). |

## License

MIT — see [LICENSE](LICENSE).

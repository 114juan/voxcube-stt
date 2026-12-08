# voxcube-stt

`v0.1.0` · `Python 3.10+` · `FastAPI + Docker` · `ONNX Runtime` · `MIT`

CPU Speech-to-Text service running ONNX Parakeet and Silero VAD without PyTorch. Built so small containers do not need multi-gigabyte PyTorch images or spit out phantom text on silent audio.

## Pipeline

```mermaid
flowchart LR
    Client["Audio Upload<br/>OGG / MP3 / M4A / WAV"] --> API["FastAPI Layer<br/>Content-Length Guard<br/>+ Chunked Read Cap"]
    API --> Sem["Async CPU Semaphore<br/>VOXCUBE_CONCURRENCY<br/>503 Backpressure"]
    Sem --> Dec["In-Memory ffmpeg Pipe<br/>16 kHz Mono Float32 PCM<br/>Hard -t Duration Clip"]
    Dec --> Engine["Pluggable STTEngine<br/>(asyncio.to_thread)"]
    Engine --> Parakeet["ParakeetOnnxEngine<br/>ONNX int8 + Silero VAD"]
    Engine -.-> Whisper["FasterWhisperEngine<br/>CTranslate2 Optional Extra"]
    Parakeet --> Out["JSON Output<br/>text / empty / duration_s / latency_ms"]
    Whisper -.-> Out
```

## How it works

| Layer | Behavior |
| --- | --- |
| CPU ONNX Engine | Runs NVIDIA Parakeet TDT 0.6B v3 (`int8`) via `onnx-asr` and `onnxruntime` (~670 MB weights, ~2 GB RAM) with `enable_cpu_mem_arena=False` so container RSS does not creep up over time. |
| Silero VAD Gate | Passes decoded PCM through Silero VAD (`with_vad`) before ASR so silent or noise-only clips return `{"text": "", "empty": true}` instead of made-up phrases. |
| In-Memory `ffmpeg` Pipe | Streams `OGG/Opus`, `MP3`, `M4A`, `WAV`, or `WebM` over stdin/stdout directly into `16 kHz` mono `float32` NumPy arrays with `-t` clipping and PCM sample-count checks. Nothing touches disk. |
| CPU Concurrency Cap | Enforces `VOXCUBE_THREADS * VOXCUBE_CONCURRENCY` via `asyncio.Semaphore` (failing fast with HTTP `503` when full) while running blocking inference in worker threads so `/health` and `/metrics` stay responsive. |
| Optional Extras & Logs | Swap `VOXCUBE_ENGINE=faster_whisper` if needed, keep URL ingestion off unless `VOXCUBE_URL_ALLOWLIST` is set, and mount optional read-only MCP diagnostics at `/mcp`. Logs store timing and byte size only, never transcripts. |

## Quickstart

### Docker Compose

```bash
docker compose up --build
```

Check readiness:

```bash
curl http://localhost:8900/health
```

Transcribe an audio clip:

```bash
curl -X POST http://localhost:8900/v1/transcribe \
  -F "file=@sample.ogg" \
  -F "language=en"
```

Example response:

```json
{
  "text": "Quick voice note checking the Tuesday deployment schedule.",
  "empty": false,
  "language": "en",
  "duration_s": 3.42,
  "engine": "parakeet_onnx",
  "model": "nemo-parakeet-tdt-0.6b-v3",
  "latency_ms": 214
}
```

### Local Development and Tests

```bash
pip install -e ".[dev]"
pytest -v
```

Tests mock model weights and `ffmpeg` subprocesses so the suite runs locally in under one second with zero downloads.

## Configuration (`VOXCUBE_*`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `VOXCUBE_ENGINE` | `parakeet_onnx` | Active driver (`parakeet_onnx` or `faster_whisper`). |
| `VOXCUBE_MODEL` | `nemo-parakeet-tdt-0.6b-v3` | Model ID loaded by the active engine. |
| `VOXCUBE_QUANTIZATION` | `int8` | Quantization or compute type (`int8`, `fp32`). |
| `VOXCUBE_THREADS` | `4` | Intra-op CPU threads per inference job. |
| `VOXCUBE_CONCURRENCY` | `1` | Max simultaneous jobs (`THREADS * CONCURRENCY <= CPUs`). |
| `VOXCUBE_QUEUE_TIMEOUT_S` | `20` | Queue wait seconds before returning HTTP `503`. |
| `VOXCUBE_TIMEOUT_S` | `60` | Hard decode + inference timeout per request. |
| `VOXCUBE_MAX_SIZE_MB` | `25` | Upload byte cap enforced at middleware and chunk reader. |
| `VOXCUBE_MAX_DURATION_S` | `120` | Duration cap enforced via `ffmpeg -t` and PCM length. |
| `VOXCUBE_URL_ALLOWLIST` | `""` | Allowed hostnames for `POST /v1/transcribe/url` (off when empty). |
| `VOXCUBE_WARMUP_ENABLED` | `1` | Loads weights in a background task at startup without blocking `/health`. |
| `VOXCUBE_MCP_ENABLED` | `1` | Mounts optional read-only MCP tools at `/mcp` if `mcp` is installed. |

## HTTP Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/`, `/health` | Liveness and engine readiness probe (`ready: true/false`). |
| `GET` | `/metrics` | Built-in Prometheus RED metrics (`voxcube_http_requests_total`). |
| `POST` | `/v1/transcribe` | Multipart audio upload (`file`, optional `language`, `max_duration_s`). |
| `POST` | `/v1/transcribe/url` | Allowlist-gated remote URL transcription (off by default). |
| `POST` | `/mcp` | Optional MCP read-only diagnostics (`voxcube_describe`, `voxcube_readiness`). |

## Trade-offs & Notes

- Tuned for short voice notes and clips on CPU containers; hour-long files will be much faster on a GPU box.
- First startup downloads ~670 MB of ONNX weights into `/models` unless you pre-populate that volume.
- `POST /v1/transcribe/url` stays disabled by default to avoid SSRF; set `VOXCUBE_URL_ALLOWLIST` explicitly if you need URL ingestion.

## License

MIT. See [LICENSE](LICENSE).

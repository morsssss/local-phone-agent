# On-device automated healthcare phone agent

A voice-driven customer service agent POC showing how one could build a fully automatic phone agent that runs locally, eliminating latency from network calls. The user speaks, their words are transcribed, an LLM formulates a response, and that response is spoken back, all in real time.

By using small open models, and in particular 4-bit quantizations of those models, widely available on [HuggingFace](https://huggingface.co/), we can fit the models we need into 9.3 GB, suitable for many modern devices.

This demo uses [MLX](https://mlx-framework.org/) to run entirely on Apple Silicon, suitable for any MacBook with an M1/M2/M3/etc processor. HuggingFace hosts versions of these models that work on other systems as well.

We also use basic RAG to feed the conversation agent relevant to an Aetna healthcare plan.

## Architecture

```
Browser mic → AudioWorklet → WebSocket → STT model
                                              ↓
                                         LLM (SSE stream)
                                              ↓
                                         TTS model → audio chunks → browser playback
```

Three MLX models run locally in a FastAPI server:

| Role | Model |
|------|-------|
| Speech-to-text | Voxtral-Mini-4B-Realtime (4-bit) |
| Language model | Ministral-3-8B-Instruct (4-bit) |
| Text-to-speech | Voxtral-4B-TTS (4-bit) |

A fourth model — `all-MiniLM-L6-v2` (8-bit) — powers RAG retrieval against a healthcare plan document, so the agent can answer questions grounded in real policy text.

## How streaming works

**Transcription** — The browser captures audio via an `AudioWorklet` at 16 kHz, producing raw `Float32` PCM. During recording, 1-second chunks are sent over a WebSocket; the STT model transcribes each chunk and streams tokens back immediately (`stream=True`). When the user stops speaking, the full accumulated audio (plus a short silence pad) is re-transcribed for accuracy and replaces the live preview.

**LLM response** — Sent as Server-Sent Events. Tokens stream into the agent bubble as they're generated.

**Text-to-speech** — Audio is generated in small chunks (`stream=True`, 0.1s intervals) and sent as length-prefixed WAV blobs over HTTP. The browser schedules each chunk on a Web Audio API timeline so playback is seamless and starts before generation is complete.

**RAG** — On each chat call, the user's query is embedded and compared (cosine similarity) against pre-computed embeddings of a health plan document. The top 3 matching passages are injected into the system prompt.

## Project structure

```
setup.sh                  # one-time setup script
generate-embeddings.py    # chunks the plan document and builds the vector index
info/                     # source documents for RAG
server/
  api.py                  # FastAPI server
  chunks.json             # chunked document text (generated)
  embeddings.npy          # chunk embeddings (generated)
  models/                 # downloaded model weights (gitignored)
web/
  src/App.jsx             # React frontend
  public/audio-processor.js  # AudioWorklet processor
```

## Requirements

- macOS with Apple Silicon (M1 or later)
- Python 3.11+ with [uv](https://docs.astral.sh/uv/)
- Node.js 18+
- [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli): `pip install huggingface_hub[cli]`

## Setup

```bash
bash setup.sh
```

This will:
1. Install Python dependencies via `uv`
2. Download the three MLX models from Hugging Face (~8 GB total)
3. Run `generate-embeddings.py` — chunks the plan document, embeds each chunk with `all-MiniLM-L6-v2`, and saves `server/chunks.json` and `server/embeddings.npy`
4. Install frontend dependencies via `npm`

## Running

```bash
# Terminal 1 — Python server (port 8001)
cd server && uv run api

# Terminal 2 — React frontend (port 3001)
cd web && npm run dev
```

Then open [http://localhost:3001](http://localhost:3001).

## Future development
Transcription streaming could be much, much better, with lower latency!

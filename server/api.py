import asyncio, io, json
import numpy as np
# import uvicorn
from fastapi import FastAPI, Request, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from mlx_audio.stt import load as load_stt
from mlx_audio.tts import load as load_tts
from mlx_lm import load as load_llm, stream_generate
from mlx_embeddings.utils import load as load_embed
import soundfile as sf

stt_model = load_stt("models/Voxtral-Mini-4B-Realtime-2602-4bit")
tts_model = load_tts("models/Voxtral-4B-TTS-2603-mlx-4bit")
# tts_model = load_tts("models/Voxtral-4B-TTS-2603-RotorQuant-MLX-8bit")
llm_model, tokenizer = load_llm("models/Ministral-3-8B-Instruct-2512-4bit")
embed_model, embed_tokenizer = load_embed("mlx-community/all-MiniLM-L6-v2-8bit")
rag_chunks = json.load(open("chunks.json"))
rag_embeddings = np.load("embeddings.npy")   # shape: (n_chunks, 384), L2-normalized

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SYSTEM_PROMPT = (
    "You are a helpful customer service agent for a healthcare company on a phone call. "
    "Keep responses brief and conversational — your words will be spoken aloud."
    "Don't include any markdown."
    "Responses should be shorter than twenty words unless more is truly necessary to answer the user's question."
)

# HTTP SSE version of transcription, kept for reference. Receives 16-bit PCM
# in the request body and streams back JSON tokens as Server-Sent Events.
@app.post("/transcribe")
async def transcribe(request: Request):
    audio_numpy = np.frombuffer(await request.body(), dtype=np.int16).astype(np.float32) / 32768.0
    def tokens():
        for chunk in stt_model.generate(audio_numpy, stream=True, transcription_delay_ms=0):
            print(f"sending chunk: {chunk}")
            yield f"data: {json.dumps({'text': chunk})}\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(tokens(), media_type="text/event-stream")

# WebSocket endpoint for streaming transcription. During recording, the client sends
# 1-second 16-bit PCM chunks; each is transcribed immediately and tokens are streamed
# back. On 'done', the full accumulated audio (with silence padding) is re-transcribed
# for accuracy and the corrected text is sent before closing.
@app.websocket("/ws/transcribe")
async def transcribe_ws(websocket: WebSocket):
    await websocket.accept()
    all_chunks = []
    
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            # Transcribe each incoming PCM chunk and stream tokens back immediately.
            if "bytes" in message:
                chunk = np.frombuffer(message["bytes"], dtype=np.int16).astype(np.float32) / 32768.0
                all_chunks.append(chunk)

                for token in stt_model.generate(chunk, stream=True, transcription_delay_ms=100):
                    print(f"Streaming transcription text: {token}")
                    await websocket.send_json({"text": token})
                    await asyncio.sleep(0)

# pad the end with a half-second of zeros so we don't lose final text.
# for this, we don't need a transcription delay.
            elif message.get("text") == "done":
                audio = np.concatenate(all_chunks) if all_chunks else np.array([], dtype=np.float32)
                silence = np.zeros(8000, dtype=np.float32)  # 0.5s at 16kHz lookahead
                full_audio = np.concatenate([audio, silence])
                for token in stt_model.generate(full_audio, stream=True, transcription_delay_ms=0):
                    await websocket.send_json({"final_text": token})
                    await asyncio.sleep(0)
                await websocket.send_json({"done": True})
                break

    except WebSocketDisconnect:
        pass

class ChatRequest(BaseModel):
    messages: list[dict]

# Embeds the query and returns the top-k most similar chunks from the health plan
# document, using cosine similarity over pre-computed L2-normalized embeddings.
def retrieve(query, k=3):
    inputs = embed_tokenizer.batch_encode_plus(
        [query], return_tensors="mlx", padding=True, truncation=True, max_length=256
    )
    out = embed_model(inputs["input_ids"], attention_mask=inputs["attention_mask"])
    q_emb = np.array(out.text_embeds[0])
    scores = rag_embeddings @ q_emb
    top_k = np.argsort(scores)[-k:][::-1]
    return [rag_chunks[i] for i in top_k]

# Retrieve relevant plan document passages via RAG, builds the prompt with a system
# message containing that context, and streams the LLM response as Server-Sent Events.
@app.post("/chat")
async def chat(request: ChatRequest):
    user_query = next((m["content"] for m in reversed(request.messages) if m["role"] == "user"), "")
    context = "\n\n---\n\n".join(retrieve(user_query))
    system = f"Relevant information from the plan document:\n\n{context}\n\n{SYSTEM_PROMPT}"
    messages = [{"role": "system", "content": system}] + request.messages
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def tokens():
        for response in stream_generate(llm_model, tokenizer, prompt, max_tokens=512):
            yield f"data: {json.dumps({'text': response.text})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(tokens(), media_type="text/event-stream")

class TTSRequest(BaseModel):
    text: str

# Generates speech for the given text and streams it back as length-prefixed WAV
# chunks (4-byte big-endian size + WAV bytes), so the browser can begin playback
# before generation is complete.
@app.post("/generate")
async def generate(request: TTSRequest):
    async def stream_audio():
        for result in tts_model.generate(request.text, stream=True, streaming_interval=0.1, voice="casual_female"):
            audio = np.array(result.audio)
            if not len(audio):
                continue
            buf = io.BytesIO()
            sf.write(buf, audio, result.sample_rate, format="WAV")
            chunk = buf.getvalue()
            yield len(chunk).to_bytes(4, 'big') + chunk

    return StreamingResponse(stream_audio(), media_type="application/octet-stream")

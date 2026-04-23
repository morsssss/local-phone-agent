import { useState, useRef, useEffect } from 'react';
import './App.css';

const API_BASE = 'http://localhost:8001';

/*
 * Reads length-prefixed binary chunks from a ReadableStream reader. The server
 * sends each audio chunk as a 4-byte big-endian length followed by that many bytes
 * of WAV data; this generator reassembles them correctly across network packet boundaries.
 */
async function* readChunks(reader) {
  let buf = new Uint8Array(0);

  while (true) {
    const { done, value } = await reader.read();
    if (value) {
      const merged = new Uint8Array(buf.length + value.length);
      merged.set(buf);
      merged.set(value, buf.length);
      buf = merged;
    }

    while (buf.length >= 4) {
      const size = new DataView(buf.buffer).getUint32(0, false);
      if (buf.length < 4 + size) break;
      yield buf.slice(4, 4 + size);
      buf = buf.slice(4 + size);
    }
    
    if (done) break;
  }
}

export default function App() {
  const [messages, setMessages] = useState([]);   // { role, text } for display
  const [status, setStatus] = useState('');
  const [recording, setRecording] = useState(false);
  const [busy, setBusy] = useState(false);

  const streamRef = useRef(null);
  const analyserRef = useRef(null);
  const silenceTimerRef = useRef(null);
  const pcmRef = useRef([]);                      // pending Float32Arrays (spliced on send)
  const wsRef = useRef(null);
  const chunkTimerRef = useRef(null);
  const accTextRef = useRef('');                  // transcript accumulated from ws tokens
  const inFinalPhaseRef = useRef(false);
  const resolveTranscriptionRef = useRef(null);
  const historyRef = useRef([]);                  // { role, content } for API
  const conversationRef = useRef(null);

  useEffect(() => {
    if (conversationRef.current) {
      conversationRef.current.scrollTop = conversationRef.current.scrollHeight;
    }
  }, [messages]);

  /*
   * Drains all accumulated PCM chunks from pcmRef, converts them to 16-bit PCM
   * (the format Voxtral expects), and sends as a single Int16Array buffer over
   * the WebSocket. Called on a 1-second interval during recording, and once more
   * before sending the 'done' signal.
   */
  function sendPending() {
    const arrays = pcmRef.current.splice(0);
    if (!arrays.length || wsRef.current?.readyState !== WebSocket.OPEN) return;
    const total = arrays.reduce((s, a) => s + a.length, 0);
    const samples = new Float32Array(total);
    let offset = 0;
    for (const a of arrays) { samples.set(a, offset); offset += a.length; }
    const int16 = Int16Array.from(samples, v => Math.max(-32768, Math.min(32767, v * 32768)));
    wsRef.current.send(int16.buffer);
  }

  /*
   * Sets up the full audio capture pipeline: opens the mic, creates an AudioContext
   * at 16 kHz, attaches an AudioWorklet to collect raw Float32 PCM, and opens a
   * WebSocket to /ws/transcribe. Partial transcription tokens update the UI in real
   * time; the final accurate transcription resolves a Promise in processAudio().
   */
  async function startRecording() {
    // Set up AudioContext, analyser, and AudioWorklet for 16 kHz PCM capture.
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    streamRef.current = stream;

    const audioCtx = new AudioContext({ sampleRate: 16000 });
    analyserRef.current = audioCtx.createAnalyser();
    analyserRef.current.fftSize = 512;

    await audioCtx.audioWorklet.addModule('/audio-processor.js');
    const worklet = new AudioWorkletNode(audioCtx, 'audio-processor');
    worklet.port.onmessage = e => pcmRef.current.push(new Float32Array(e.data));

    const source = audioCtx.createMediaStreamSource(stream);
    source.connect(analyserRef.current);
    source.connect(worklet);

    pcmRef.current = [];
    accTextRef.current = '';
    inFinalPhaseRef.current = false;

    // Open WebSocket and handle streaming transcription tokens from the server.
    const ws = new WebSocket('ws://localhost:8001/ws/transcribe');
    ws.onmessage = e => {
      const msg = JSON.parse(e.data);
      if (msg.text) {
        console.log(`Received text from /transcribe: ${msg.text}`);
        accTextRef.current += msg.text;
        const t = accTextRef.current;

        setMessages(prev => {
          const last = prev[prev.length - 1];
          const bubble = { role: 'user', text: t, partial: true };
          if (last?.role === 'user') return [...prev.slice(0, -1), bubble];
          return [...prev, bubble];
        });
      }

      if (msg.final_text !== undefined) {
        if (!inFinalPhaseRef.current) { inFinalPhaseRef.current = true; accTextRef.current = ''; }
        accTextRef.current += msg.final_text;
        const t = accTextRef.current;
        setMessages(prev => {
          const last = prev[prev.length - 1];
          const bubble = { role: 'user', text: t };
          if (last?.role === 'user') return [...prev.slice(0, -1), bubble];
          return [...prev, bubble];
        });
      }

      if (msg.done) {
        setMessages(prev => {
          const last = prev[prev.length - 1];
          if (last?.role === 'user') return [...prev.slice(0, -1), { ...last, flash: true }];
          return prev;
        });

        setTimeout(() => {
          setMessages(prev => {
            const last = prev[prev.length - 1];
            if (last?.role === 'user') return [...prev.slice(0, -1), { ...last, flash: false }];
            return prev;
          });

          if (resolveTranscriptionRef.current) {
            resolveTranscriptionRef.current(accTextRef.current);
            resolveTranscriptionRef.current = null;
          }

        }, 200);
      }
    };

    wsRef.current = ws;

    // Start the 1-second chunk-send timer and silence detection loop.
    chunkTimerRef.current = setInterval(sendPending, 1000);
    setRecording(true);
    detectSilence(false);
  }

  /*
   * Runs on every animation frame to measure mic volume via the AnalyserNode. Once
   * speech is detected (RMS above threshold), a 1-second silence timer is armed;
   * if silence persists, stopRecording() is triggered automatically.
   */
  function detectSilence(hasSpeech) {
    if (!streamRef.current?.active) return;

    const data = new Uint8Array(analyserRef.current.fftSize);
    analyserRef.current.getByteTimeDomainData(data);
    const rms = Math.sqrt(data.reduce((sum, v) => sum + (v - 128) ** 2, 0) / data.length);

    if (rms > 8) {
      hasSpeech = true;
      clearTimeout(silenceTimerRef.current);
      silenceTimerRef.current = null;
    } else if (hasSpeech && !silenceTimerRef.current) {
      silenceTimerRef.current = setTimeout(stopRecording, 1500);
    }

    requestAnimationFrame(() => detectSilence(hasSpeech));
  }

  /*
   * Tears down the recording pipeline: cancels timers, stops mic tracks, and
   * hands off to processAudio() for transcription finalization and LLM/TTS.
   */
  function stopRecording() {
    clearTimeout(silenceTimerRef.current);
    silenceTimerRef.current = null;
    clearInterval(chunkTimerRef.current);
    chunkTimerRef.current = null;
    streamRef.current?.getTracks().forEach(t => t.stop());
    setRecording(false);
    processAudio();
  }

  /*
   * Finalizes transcription via the WebSocket, then sequentially calls the LLM
   * for a streamed response and the TTS endpoint for audio. Each stage streams
   * into the UI as data arrives; TTS chunks are scheduled on a Web Audio timeline
   * so playback begins before generation is complete.
   */
  async function processAudio() {
    setBusy(true);

    // Send remaining audio, signal done, await final text from ws
    sendPending();
    const text = await new Promise(resolve => {
      resolveTranscriptionRef.current = resolve;
      wsRef.current.send('done');
    });

    wsRef.current.close();
    wsRef.current = null;

    if (!text?.trim()) {
      setMessages(prev => prev[prev.length - 1]?.role === 'user' ? prev.slice(0, -1) : prev);
      setBusy(false);
      return;
    }

    historyRef.current = [...historyRef.current, { role: 'user', content: text }];

    // Stream LLM response
    setStatus('Agent thinking...');
    setMessages(prev => [...prev, { role: 'agent', text: '' }]);

    const res = await fetch(`${API_BASE}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: historyRef.current }),
    });

    let fullResponse = '';
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      for (const line of decoder.decode(value).split('\n')) {
        if (line.startsWith('data: ') && !line.includes('[DONE]')) {
          fullResponse += JSON.parse(line.slice(6)).text;
          setMessages(prev => [...prev.slice(0, -1), { role: 'agent', text: fullResponse }]);
        }
      }
    }

    historyRef.current = [...historyRef.current, { role: 'assistant', content: fullResponse }];

    // Text-to-speech: play each chunk as it arrives
    setStatus('Agent speaking...');
    const ttsRes = await fetch(`${API_BASE}/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: fullResponse }),
    });

    const audioCtx = new AudioContext();
    await audioCtx.resume();
    let scheduledEndTime = audioCtx.currentTime;

    for await (const chunk of readChunks(ttsRes.body.getReader())) {
      const audioBuffer = await audioCtx.decodeAudioData(chunk.buffer);
      const source = audioCtx.createBufferSource();
      source.buffer = audioBuffer;
      source.connect(audioCtx.destination);
      const startTime = Math.max(scheduledEndTime, audioCtx.currentTime + 0.05);
      source.start(startTime);
      scheduledEndTime = startTime + audioBuffer.duration;
    }

    // Wait for all scheduled audio to finish before re-enabling the button.
    const remaining = scheduledEndTime - audioCtx.currentTime;
    if (remaining > 0) await new Promise(r => setTimeout(r, remaining * 1000));

    setStatus('');
    setBusy(false);
  }

  return (
    <div className="app">
      <header>On-device automated phone agent</header>

      <div className="controls">
        <button
          className={`mic-btn${recording ? ' recording' : ''}`}
          disabled={busy}
          onClick={recording ? stopRecording : startRecording}
        >
          {recording ? <><span className="pulse" /> 🦻 Listening</> : <>🎤 Click to speak</>}
        </button>
        <span className="status">{status}</span>
      </div>

      <div className="conversation" ref={conversationRef}>
        <h2>Transcript</h2>
        {messages.map((msg, i) => (
          <div key={i} className={`bubble ${msg.role}${msg.partial ? ' partial' : ''}${msg.flash ? ' flash' : ''}`}>
            <span className="icon">{msg.role === 'user' ? '👤' : '👩‍💼'}</span>
            <span className="text">{msg.text}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

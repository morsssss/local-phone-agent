import { useState, useRef, useEffect } from 'react';
import './App.css';

const API_BASE = 'http://localhost:8001';

// Read length-prefixed binary chunks from a stream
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

  function sendPending() {
    const arrays = pcmRef.current.splice(0);
    if (!arrays.length || wsRef.current?.readyState !== WebSocket.OPEN) return;
    const total = arrays.reduce((s, a) => s + a.length, 0);
    const samples = new Float32Array(total);
    let offset = 0;
    for (const a of arrays) { samples.set(a, offset); offset += a.length; }
    wsRef.current.send(samples.buffer);
  }

  async function startRecording() {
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

    chunkTimerRef.current = setInterval(sendPending, 1000);
    setRecording(true);
    detectSilence(false);
  }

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
      silenceTimerRef.current = setTimeout(stopRecording, 1000);
    }

    requestAnimationFrame(() => detectSilence(hasSpeech));
  }

  function stopRecording() {
    clearTimeout(silenceTimerRef.current);
    silenceTimerRef.current = null;
    clearInterval(chunkTimerRef.current);
    chunkTimerRef.current = null;
    streamRef.current?.getTracks().forEach(t => t.stop());
    setRecording(false);
    processAudio();
  }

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
          {recording ? <><span className="pulse" /> I'm listening...</> : <>🎤 Speak</>}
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

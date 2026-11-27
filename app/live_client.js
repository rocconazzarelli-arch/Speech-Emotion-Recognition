// Shared browser client for live emotion recognition, used by app/live_component.html (Live tab) and
// app/live_widget.html (compact widget). Inlined into both pages by app/streamlit_app.py (__LIVE_CLIENT__).
//
// Captures the microphone (no echo cancellation / noise suppression / auto-gain, to keep the prosody),
// streams mono 16-bit PCM in 100 ms chunks to the local WebSocket server (ser/streaming.py) and hands every
// event back through callbacks:
//   onLevel(db, samples)    every captured audio block (for meters / waveforms), also before the model is ready
//   onStatus(text, live)    human-readable state
//   onReady(emotions)       the model is loaded and audio is flowing
//   onEvent(ev)             {type: "emotion" | "silence", t, ...} one per hop
//   onError(message)        fatal: the session is stopped
//   onStop()                the session ended (by stop() or because the connection closed)
//   onNeedGesture()         the browser keeps audio suspended until the user clicks; call resume() then
class SERLiveClient {
  constructor(cfg, handlers, opts = {}) {
    this.cfg = cfg; this.h = handlers || {};
    this.record = !!opts.record; this.maxRecS = opts.maxRecS || 30 * 60; this.chunkS = 0.1;
    this.running = false; this.ready = false; this.sr = 48000; this.sent = 0;
    this.ctx = this.stream = this.node = this.ws = null;
    this._pending = []; this._pendingN = 0; this.recChunks = []; this.recN = 0;
  }
  _cb(name, ...a) { try { this.h[name] && this.h[name](...a); } catch (e) { console.error(e); } }
  streamTime() { return this.sent / this.sr; }

  async start() {
    if (this.running) return;
    this.running = true; this.ready = false; this.sent = 0; this.recChunks = []; this.recN = 0;
    try { await this._start(); }
    catch (e) { console.error(e); this._fail("Could not start the live session: " + (e && (e.message || e.name) || e)); }
  }

  async _start() {
    // Safari (and Chrome) only let audio run if the AudioContext is created during the click itself, i.e.
    // before the first `await`. Created after getUserMedia it would stay "suspended" and nothing would stream.
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia)
      return this._fail("This browser cannot capture the microphone here (open the page at http://localhost:8501).");
    const ctx = this.ctx = new AC();
    if (ctx.state === "suspended") ctx.resume();
    this._cb("onStatus", "Asking for the microphone…", false);
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false,
        noiseSuppression: false, autoGainControl: false } });
    } catch (e) {
      return this._fail("Microphone not available: " + (e.message || e.name) +
                        ". Allow microphone access for this page in the browser and try again.");
    }
    if (!this.running) { this.stream.getTracks().forEach(t => t.stop()); return; }
    this.sr = ctx.sampleRate;
    const src = ctx.createMediaStreamSource(this.stream);
    const sink = ctx.createGain(); sink.gain.value = 0; sink.connect(ctx.destination);   // keeps the graph running, silent
    this.node = null;
    if (ctx.audioWorklet && window.AudioWorkletNode) {
      try {        // some browsers refuse worklet modules from blob: URLs inside embedded pages -> fallback below
        const code = `class Tap extends AudioWorkletProcessor {
          process(inputs) { const c = inputs[0] && inputs[0][0]; if (c) this.port.postMessage(c.slice(0)); return true; } }
          registerProcessor("ser-tap", Tap);`;
        await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([code], { type: "application/javascript" })));
        this.node = new AudioWorkletNode(ctx, "ser-tap"); this.node.port.onmessage = m => this._onAudio(m.data);
      } catch (e) { console.warn("AudioWorklet unavailable, using ScriptProcessor", e); this.node = null; }
    }
    if (!this.node) {
      this.node = ctx.createScriptProcessor(4096, 1, 1);
      this.node.onaudioprocess = ev => this._onAudio(new Float32Array(ev.inputBuffer.getChannelData(0)));
    }
    src.connect(this.node); this.node.connect(sink);
    if (ctx.state === "suspended") { ctx.resume(); setTimeout(() => { if (this.ctx && this.ctx.state === "suspended") this._cb("onNeedGesture"); }, 400); }

    this._cb("onStatus", "Connecting to the model…", false);
    const ws = this.ws = new WebSocket(this.cfg.ws_url); ws.binaryType = "arraybuffer";
    ws.onopen = () => ws.send(JSON.stringify({ type: "start", sample_rate: this.sr, model: this.cfg.model,
      mode: this.cfg.mode, max_utterance_s: this.cfg.max_utterance_s,
      window_s: this.cfg.window_s, hop_s: this.cfg.hop_s, smoothing: this.cfg.smoothing }));
    ws.onmessage = m => {
      const ev = JSON.parse(m.data);
      if (ev.type === "status") this._cb("onStatus", ev.message[0].toUpperCase() + ev.message.slice(1) + "…", false);
      else if (ev.type === "ready") { this.ready = true; this._cb("onReady", ev.emotions); this._cb("onStatus", "Live · listening", true); }
      else if (ev.type === "emotion" || ev.type === "silence") this._cb("onEvent", ev);
      else if (ev.type === "error") this._fail(ev.message);
    };
    ws.onerror = () => { if (!this.ready) this._fail("Could not reach the live model server (" + this.cfg.ws_url + "). Reload the page."); };
    setTimeout(() => {                         // never hang silently on "Connecting…"
      if (this.running && !this.ready && this.ws === ws)
        this._fail("The live model server did not answer within 30 s (" + this.cfg.ws_url + "). Reload the page.");
    }, 30000);
    ws.onclose = () => { if (this.running) this.stop(); };
  }

  resume() { if (this.ctx && this.ctx.state === "suspended") this.ctx.resume(); }

  _onAudio(f32) {
    let sum = 0; for (let i = 0; i < f32.length; i++) sum += f32[i] * f32[i];
    this._cb("onLevel", 10 * Math.log10(sum / f32.length + 1e-12), f32);
    if (!this.ready) return;                                   // drop audio until the model is loaded
    this._pending.push(f32); this._pendingN += f32.length;
    if (this._pendingN >= this.sr * this.chunkS) this._flush();
  }

  _flush() {
    const ws = this.ws;
    if (!this._pendingN || !ws || ws.readyState !== 1) { this._pending = []; this._pendingN = 0; return; }
    const pcm = new Int16Array(this._pendingN); let o = 0;
    for (const c of this._pending) for (let i = 0; i < c.length; i++) { const v = Math.max(-1, Math.min(1, c[i])); pcm[o++] = v < 0 ? v * 32768 : v * 32767; }
    this._pending = []; this._pendingN = 0;
    ws.send(pcm.buffer); this.sent += pcm.length;
    if (this.record && this.recN < this.maxRecS * this.sr) { this.recChunks.push(pcm); this.recN += pcm.length; }
  }

  stop() {
    if (!this.running) return;
    this.running = false; this.ready = false;
    try { this._flush(); if (this.ws && this.ws.readyState === 1) this.ws.send(JSON.stringify({ type: "stop" })); } catch (e) {}
    try { this.ws && this.ws.close(); } catch (e) {}
    try { this.node && this.node.disconnect(); this.stream && this.stream.getTracks().forEach(t => t.stop()); this.ctx && this.ctx.close(); } catch (e) {}
    this.ws = this.node = this.stream = this.ctx = null;
    this._cb("onStatus", "Microphone off", false);
    this._cb("onStop");
  }

  _fail(msg) { this._cb("onError", msg); this.stop(); }

  wavBlob() {   // the recording so far, 16-bit PCM WAV at the microphone's sample rate
    const n = this.recN, sr = this.sr, buf = new ArrayBuffer(44 + n * 2), v = new DataView(buf);
    const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
    w(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); w(8, "WAVE"); w(12, "fmt "); v.setUint32(16, 16, true);
    v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true);
    v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, n * 2, true);
    let o = 44; for (const c of this.recChunks) { new Int16Array(buf, o, c.length).set(c); o += c.length * 2; }
    return new Blob([buf], { type: "audio/wav" });
  }
}

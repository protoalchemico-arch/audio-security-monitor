(() => {
  const TARGET_SR = 16000;
  const CHUNK_SAMPLES = 1024; // 64 ms at 16 kHz (~32 KB/s PCM16)
  const MIN_DB = -80;
  const MAX_DB = 0;

  const zoneNameInput = document.getElementById("phone-zone-name");
  const sensorModeSelect = document.getElementById("phone-sensor-mode");
  const streamToggleBtn = document.getElementById("stream-toggle-btn");
  const phonePill = document.getElementById("phone-pill");
  const phoneSub = document.getElementById("phone-sub");
  const httpsWarning = document.getElementById("https-warning");
  const phoneError = document.getElementById("phone-error");
  const phoneErrorText = document.getElementById("phone-error-text");
  const stateBadge = document.getElementById("phone-state-badge");
  const stateText = document.getElementById("phone-state-text");
  const rmsEl = document.getElementById("phone-rms");
  const peakEl = document.getElementById("phone-peak");
  const meterFill = document.getElementById("phone-meter-fill");
  const threshMarker = document.getElementById("phone-thresh-marker");
  const aiStatus = document.getElementById("phone-ai-status");
  const dimScreenBtn = document.getElementById("dim-screen-btn");
  const dimOverlay = document.getElementById("dim-overlay");
  const dimStatusText = document.getElementById("dim-status-text");

  // Restore saved zone name & mode from localStorage
  try {
    const savedName = localStorage.getItem("audio_sec_phone_name");
    if (savedName) zoneNameInput.value = savedName;
    const savedMode = localStorage.getItem("audio_sec_phone_mode");
    if (savedMode) sensorModeSelect.value = savedMode;
  } catch (_) {}

  let streaming = false;
  let ws = null;
  let audioCtx = null;
  let mediaStream = null;
  let sourceNode = null;
  let processorNode = null;
  let wakeLock = null;
  let sampleQueue = [];

  function dbToPercent(db) {
    if (!Number.isFinite(db)) return 0;
    const clamped = Math.max(MIN_DB, Math.min(MAX_DB, db));
    return ((clamped - MIN_DB) / (MAX_DB - MIN_DB)) * 100;
  }

  function formatDb(db) {
    if (!Number.isFinite(db) || db <= -120) return "-∞ dB";
    return `${db.toFixed(1)} dB`;
  }

  function showError(msg) {
    if (!msg) {
      phoneError.classList.add("hidden");
      return;
    }
    phoneErrorText.textContent = msg;
    phoneError.classList.remove("hidden");
  }

  function setStatusPill(mode, text) {
    phonePill.className = `pill pill-${mode}`;
    phonePill.textContent = text;
  }

  // Warn immediately if opened over insecure HTTP on a non-localhost LAN IP
  if (!window.isSecureContext && location.hostname !== "localhost" && location.hostname !== "127.0.0.1") {
    httpsWarning.classList.remove("hidden");
  }

  async function requestWakeLock() {
    try {
      if ("wakeLock" in navigator) {
        wakeLock = await navigator.wakeLock.request("screen");
      }
    } catch (_) {}
  }

  async function releaseWakeLock() {
    try {
      if (wakeLock) {
        await wakeLock.release();
        wakeLock = null;
      }
    } catch (_) {}
  }

  document.addEventListener("visibilitychange", () => {
    if (streaming && document.visibilityState === "visible") {
      requestWakeLock();
    }
  });

  function downsampleTo16k(input, inputRate) {
    if (inputRate === TARGET_SR) {
      return input;
    }
    const ratio = inputRate / TARGET_SR;
    const outLen = Math.floor(input.length / ratio);
    const out = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const pos = i * ratio;
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const a = input[idx] || 0;
      const b = input[idx + 1] !== undefined ? input[idx + 1] : a;
      out[i] = a + (b - a) * frac;
    }
    return out;
  }

  function flushPcmChunks() {
    while (sampleQueue.length >= CHUNK_SAMPLES) {
      const slice = sampleQueue.splice(0, CHUNK_SAMPLES);
      const pcm = new Int16Array(CHUNK_SAMPLES);
      for (let i = 0; i < CHUNK_SAMPLES; i++) {
        const s = Math.max(-1, Math.min(1, slice[i]));
        pcm[i] = s < 0 ? Math.round(s * 32768) : Math.round(s * 32767);
      }
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(pcm.buffer);
      }
    }
  }

  function renderTelemetry(zone) {
    if (!zone) return;
    rmsEl.textContent = formatDb(zone.rms_db);
    peakEl.textContent = formatDb(zone.peak_db);
    const isContact = zone.sensor_mode === "contact" || zone.sensor_mode === "contact_tamper";
    meterFill.style.width = `${dbToPercent(isContact ? zone.peak_db : zone.rms_db)}%`;
    threshMarker.style.left = `${dbToPercent(zone.threshold_db)}%`;

    const isRec = zone.state === "RECORDING";
    const isAn = zone.state === "ANALYZING";
    stateBadge.className = `state-badge ${isRec ? "state-recording" : isAn ? "state-analyzing" : "state-idle"}`;
    stateText.textContent = zone.state;
    dimOverlay.classList.toggle("is-alert", isRec);
    dimStatusText.textContent = `${zone.name.toUpperCase()} • ${zone.state} • TAP TO WAKE`;

    if (zone.last_classification) {
      const pct = Math.round((zone.last_classification.confidence || 0) * 100);
      aiStatus.textContent = `Last: ${zone.last_classification.label} (${pct}%) • ${zone.last_classification.decision}`;
    }
  }

  function stopStreaming(reason) {
    streaming = false;
    sampleQueue = [];
    dimOverlay.classList.add("hidden");
    dimScreenBtn.disabled = true;
    zoneNameInput.disabled = false;

    if (processorNode) {
      try { processorNode.disconnect(); } catch (_) {}
      processorNode = null;
    }
    if (sourceNode) {
      try { sourceNode.disconnect(); } catch (_) {}
      sourceNode = null;
    }
    if (audioCtx) {
      try { audioCtx.close(); } catch (_) {}
      audioCtx = null;
    }
    if (mediaStream) {
      for (const track of mediaStream.getTracks()) track.stop();
      mediaStream = null;
    }
    if (ws) {
      try {
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "stop" }));
        }
        ws.close();
      } catch (_) {}
      ws = null;
    }
    releaseWakeLock();

    streamToggleBtn.textContent = "Start Streaming Mic";
    streamToggleBtn.classList.remove("is-streaming");
    setStatusPill("muted", "IDLE");
    stateBadge.className = "state-badge state-idle";
    stateText.textContent = "OFFLINE";
    meterFill.style.width = "0%";
    if (reason) {
      aiStatus.textContent = reason;
    }
  }

  async function startStreaming() {
    showError("");
    const name = zoneNameInput.value.trim() || "Phone Mic";
    const mode = sensorModeSelect.value || "microphone";
    try {
      localStorage.setItem("audio_sec_phone_name", name);
      localStorage.setItem("audio_sec_phone_mode", mode);
    } catch (_) {}

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError("Browser microphone API unavailable. Make sure you opened the HTTPS URL.");
      return;
    }

    setStatusPill("connecting", "CONNECTING");
    streamToggleBtn.disabled = true;

    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
          channelCount: 1,
        },
        video: false,
      });

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AudioCtx();
      if (audioCtx.state === "suspended") {
        await audioCtx.resume();
      }

      const proto = location.protocol === "https:" ? "wss:" : "ws:";
      ws = new WebSocket(`${proto}//${location.host}/ws/remote-mic`);
      ws.binaryType = "arraybuffer";

      await new Promise((resolve, reject) => {
        ws.onopen = resolve;
        ws.onerror = () => reject(new Error("WebSocket connection failed"));
      });

      ws.send(
        JSON.stringify({
          type: "hello",
          name,
          samplerate: TARGET_SR,
          sensor_mode: mode,
        })
      );

      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data);
          if (msg.type === "ready" && msg.zone) {
            phoneSub.textContent = `Connected as "${msg.zone.name}" • 16 kHz Wi-Fi`;
            renderTelemetry(msg.zone);
          } else if (msg.type === "telemetry" && msg.zone) {
            renderTelemetry(msg.zone);
          } else if (msg.type === "removed") {
            stopStreaming("Disconnected from desktop dashboard");
          }
        } catch (_) {}
      };

      ws.onclose = () => {
        if (streaming) {
          stopStreaming("Connection closed");
        }
      };

      sourceNode = audioCtx.createMediaStreamSource(mediaStream);
      // ScriptProcessorNode works across both Android Chrome and iOS Safari without extra worklet files
      processorNode = audioCtx.createScriptProcessor(4096, 1, 1);
      const nativeSr = audioCtx.sampleRate;

      processorNode.onaudioprocess = (event) => {
        if (!streaming) return;
        const ch = event.inputBuffer.getChannelData(0);
        const down = downsampleTo16k(ch, nativeSr);
        for (let i = 0; i < down.length; i++) {
          sampleQueue.push(down[i]);
        }
        flushPcmChunks();
      };

      // Connect through a silent gain node so the processor stays active without speaker feedback
      const zeroGain = audioCtx.createGain();
      zeroGain.gain.value = 0;
      sourceNode.connect(processorNode);
      processorNode.connect(zeroGain);
      zeroGain.connect(audioCtx.destination);

      streaming = true;
      zoneNameInput.disabled = true;
      dimScreenBtn.disabled = false;
      streamToggleBtn.textContent = "Stop Streaming";
      streamToggleBtn.classList.add("is-streaming");
      setStatusPill("live", "STREAMING");
      aiStatus.textContent = "Streaming live audio to PC…";
      requestWakeLock();
    } catch (err) {
      stopStreaming();
      showError(err && err.message ? err.message : "Failed to start microphone stream.");
    } finally {
      streamToggleBtn.disabled = false;
    }
  }

  streamToggleBtn.addEventListener("click", () => {
    if (streaming) {
      stopStreaming("Stopped by user");
    } else {
      startStreaming();
    }
  });

  sensorModeSelect.addEventListener("change", () => {
    const mode = sensorModeSelect.value;
    try { localStorage.setItem("audio_sec_phone_mode", mode); } catch (_) {}
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "set_sensor_mode", sensor_mode: mode }));
    }
  });

  dimScreenBtn.addEventListener("click", () => {
    dimOverlay.classList.remove("hidden");
  });

  dimOverlay.addEventListener("click", () => {
    dimOverlay.classList.add("hidden");
  });
})();

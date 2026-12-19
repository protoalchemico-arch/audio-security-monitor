(() => {
  const MIN_DB = -80;
  const MAX_DB = 0;

  const zonesContainer = document.getElementById("zones-container");
  const clipsList = document.getElementById("clips-list");
  const clipsCount = document.getElementById("clips-count");
  const alertsList = document.getElementById("alerts-list");
  const alertsCount = document.getElementById("alerts-count");
  const wsPill = document.getElementById("ws-pill");
  const overflowPill = document.getElementById("overflow-pill");
  const deviceMeta = document.getElementById("device-meta");
  const errorBanner = document.getElementById("error-banner");
  const errorText = document.getElementById("error-text");
  const reconnectBtn = document.getElementById("reconnect-btn");
  const bannerReconnectBtn = document.getElementById("banner-reconnect-btn");
  const refreshClipsBtn = document.getElementById("refresh-clips-btn");
  const clearAlertsBtn = document.getElementById("clear-alerts-btn");

  const sirenCard = document.getElementById("siren-card");
  const sirenEnabledToggle = document.getElementById("siren-enabled-toggle");
  const sirenEnabledLabel = document.getElementById("siren-enabled-label");
  const sirenStatePill = document.getElementById("siren-state-pill");
  const testSirenBtn = document.getElementById("test-siren-btn");
  const stopSirenBtn = document.getElementById("stop-siren-btn");
  const sirenDurationSlider = document.getElementById("siren-duration-slider");
  const sirenDurationInput = document.getElementById("siren-duration-input");
  const sirenDurationReadout = document.getElementById("siren-duration-readout");
  const sirenVolumeSlider = document.getElementById("siren-volume-slider");
  const sirenVolumeReadout = document.getElementById("siren-volume-readout");
  const sirenModeSelect = document.getElementById("siren-mode-select");
  const uploadAlarmBtn = document.getElementById("upload-alarm-btn");
  const uploadAlarmInput = document.getElementById("upload-alarm-input");

  const securityBar = document.getElementById("security-bar");
  const secModePill = document.getElementById("sec-mode-pill");
  const secCountdownPill = document.getElementById("sec-countdown-pill");
  const secMetaReadout = document.getElementById("sec-meta-readout");
  const notifStatusPill = document.getElementById("notif-status-pill");
  const presetBtns = Array.from(document.querySelectorAll("[data-sec-mode]"));

  const toggleSettingsBtn = document.getElementById("toggle-settings-btn");
  const settingsDrawer = document.getElementById("settings-drawer");
  const closeSettingsBtn = document.getElementById("close-settings-btn");
  const securityConfigForm = document.getElementById("security-config-form");
  const secExitDelay = document.getElementById("sec-exit-delay");
  const secEntryDelay = document.getElementById("sec-entry-delay");
  const secCurrentPinInput = document.getElementById("sec-current-pin-input");
  const secPinInput = document.getElementById("sec-pin-input");
  const secSchedEnabled = document.getElementById("sec-sched-enabled");
  const secSchedArm = document.getElementById("sec-sched-arm");
  const secSchedDisarm = document.getElementById("sec-sched-disarm");
  const secSchedMode = document.getElementById("sec-sched-mode");
  const secSaveFeedback = document.getElementById("sec-save-feedback");

  const notifierConfigForm = document.getElementById("notifier-config-form");
  const notifEnabled = document.getElementById("notif-enabled");
  const notifNtfy = document.getElementById("notif-ntfy");
  const notifTgToken = document.getElementById("notif-tg-token");
  const notifTgChat = document.getElementById("notif-tg-chat");
  const notifDiscord = document.getElementById("notif-discord");
  const notifAttachWav = document.getElementById("notif-attach-wav");
  const testNotifBtn = document.getElementById("test-notif-btn");
  const notifFeedback = document.getElementById("notif-feedback");

  const sfLearnedRow = document.getElementById("sf-learned-row");
  const sfLearnedList = document.getElementById("sf-learned-list");
  const phoneQrImg = document.getElementById("phone-qr-img");

  const sfStatusPill = document.getElementById("sf-status-pill");
  const sfStatsPill = document.getElementById("sf-stats-pill");
  const sfLastReadout = document.getElementById("sf-last-readout");
  const sfEnabledToggle = document.getElementById("sf-enabled-toggle");
  const sfEnabledLabel = document.getElementById("sf-enabled-label");
  const sfHpfToggle = document.getElementById("sf-hpf-toggle");
  const sfHpfSlider = document.getElementById("sf-hpf-slider");
  const sfHpfReadout = document.getElementById("sf-hpf-readout");
  const sfAdaptiveToggle = document.getElementById("sf-adaptive-toggle");
  const sfSnrSlider = document.getElementById("sf-snr-slider");
  const sfSnrReadout = document.getElementById("sf-snr-readout");
  const sfConfSlider = document.getElementById("sf-conf-slider");
  const sfConfReadout = document.getElementById("sf-conf-readout");
  const sfCatGlass = document.getElementById("sf-cat-glass");
  const sfCatVoices = document.getElementById("sf-cat-voices");
  const sfCatDoors = document.getElementById("sf-cat-doors");
  const sfCatUnclassified = document.getElementById("sf-cat-unclassified");
  const sfDiscardToggle = document.getElementById("sf-discard-toggle");

  const zonesCount = document.getElementById("zones-count");
  const togglePhoneBtn = document.getElementById("toggle-phone-btn");
  const phoneConnectPanel = document.getElementById("phone-connect-panel");
  const closePhonePanelBtn = document.getElementById("close-phone-panel-btn");
  const phoneUrlDisplay = document.getElementById("phone-url-display");
  const copyPhoneUrlBtn = document.getElementById("copy-phone-url-btn");
  const phoneConnectNote = document.getElementById("phone-connect-note");
  const toggleAddZoneBtn = document.getElementById("toggle-add-zone-btn");
  const addZonePanel = document.getElementById("add-zone-panel");
  const addZoneForm = document.getElementById("add-zone-form");
  const newZoneName = document.getElementById("new-zone-name");
  const newZoneDevice = document.getElementById("new-zone-device");
  const newZoneChannel = document.getElementById("new-zone-channel");
  const newZoneMode = document.getElementById("new-zone-mode");
  const refreshDevicesBtn = document.getElementById("refresh-devices-btn");
  const cancelAddZoneBtn = document.getElementById("cancel-add-zone-btn");
  const submitAddZoneBtn = document.getElementById("submit-add-zone-btn");

  let ws = null;
  let reconnectDelayMs = 1000;
  let recordings = [];
  let alerts = [];
  let availableDevices = [];
  let currentSecurity = null;
  let settingsHydrated = false;
  let activeListenSlug = null;
  let listenWs = null;
  let listenAudioCtx = null;
  let listenNextTime = 0;
  const waveformCache = new Map(); // filename -> number[]
  const draggingSliders = new Set();
  const peakHold = new Map(); // slug -> { db, lastTs }
  const zoneNodes = new Map(); // slug -> DOM element refs
  let draggingSirenDuration = false;
  let draggingSirenVolume = false;
  let draggingSfSlider = false;

  function dbToPercent(db) {
    if (!Number.isFinite(db)) return 0;
    const clamped = Math.max(MIN_DB, Math.min(MAX_DB, db));
    return ((clamped - MIN_DB) / (MAX_DB - MIN_DB)) * 100;
  }

  function formatDb(db) {
    if (!Number.isFinite(db) || db <= -120) return "-∞ dB";
    return `${db.toFixed(1)} dB`;
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes < 1024) return `${bytes || 0} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function formatTimestamp(iso) {
    if (!iso) return "";
    return iso.replace("T", " ");
  }

  function escapeHtml(str) {
    return String(str)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function setWsBadge(mode, text) {
    wsPill.className = `pill pill-${mode}`;
    wsPill.textContent = text;
  }

  function updateStatusHeader(status) {
    if (!status) return;
    if (typeof status.overflows === "number") {
      overflowPill.textContent = `Overflows: ${status.overflows}`;
    }
    if (Array.isArray(status.devices) && status.devices.length > 1) {
      const names = status.devices.map((d) => `[${d.index}] ${d.name}`).join(" + ");
      deviceMeta.textContent = `${status.devices.length} audio devices active • ${names}`;
    } else if (status.device) {
      deviceMeta.textContent = `[${status.device.index}] ${status.device.name} (${status.device.hostapi}) • ${status.samplerate} Hz`;
    } else if (status.running) {
      deviceMeta.textContent = `Monitoring active • ${status.samplerate || 48000} Hz`;
    } else {
      deviceMeta.textContent = "Audio input not connected";
    }

    if (status.last_error) {
      errorText.textContent = status.last_error;
      errorBanner.classList.remove("hidden");
    } else {
      errorBanner.classList.add("hidden");
    }
  }

  function sendWs(payload) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
      return true;
    }
    return false;
  }

  async function postThreshold(slug, thresholdDb) {
    await fetch(`/api/zones/${encodeURIComponent(slug)}/threshold`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ threshold_db: thresholdDb }),
    });
  }

  async function postArmed(slug, armed) {
    await fetch(`/api/zones/${encodeURIComponent(slug)}/armed`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ armed }),
    });
  }

  async function postSensorMode(slug, sensorMode) {
    await fetch(`/api/zones/${encodeURIComponent(slug)}/mode`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sensor_mode: sensorMode }),
    });
  }

  async function deleteZone(slug) {
    const resp = await fetch(`/api/zones/${encodeURIComponent(slug)}`, { method: "DELETE" });
    if (resp.ok) {
      const data = await resp.json();
      if (data.status) {
        updateStatusHeader(data.status);
        renderZones(data.status.zones);
      }
    }
  }

  function populateChannelOptions() {
    const selectedIdx = parseInt(newZoneDevice.value, 10);
    const dev = availableDevices.find((d) => d.index === selectedIdx);
    const maxCh = dev ? Math.max(1, dev.max_input_channels) : 2;
    newZoneChannel.innerHTML = "";
    for (let ch = 0; ch < maxCh; ch++) {
      const opt = document.createElement("option");
      opt.value = String(ch);
      opt.textContent = `Input ${ch + 1}`;
      newZoneChannel.appendChild(opt);
    }
  }

  async function loadAvailableDevices() {
    refreshDevicesBtn.disabled = true;
    try {
      const resp = await fetch("/api/devices");
      if (!resp.ok) return;
      const data = await resp.json();
      availableDevices = data.devices || [];
      const prev = newZoneDevice.value;
      newZoneDevice.innerHTML = "";
      for (const d of availableDevices) {
        const opt = document.createElement("option");
        opt.value = String(d.index);
        opt.textContent = `[${d.index}] ${d.name} (${d.hostapi}) • ${d.max_input_channels} ch`;
        newZoneDevice.appendChild(opt);
      }
      if (prev && availableDevices.some((d) => String(d.index) === prev)) {
        newZoneDevice.value = prev;
      }
      populateChannelOptions();
    } catch (_) {
    } finally {
      refreshDevicesBtn.disabled = false;
    }
  }

  const MODE_HINTS = {
    microphone: "RMS trigger • YAMNet street-noise AI",
    contact: "Peak impact • 250 Hz rumble cut • Set input to INST",
    contact_tamper: "2 impacts in 2s • Ignores single creaks • Set input to INST",
  };

  async function postSirenConfig(payload) {
    const resp = await fetch("/api/siren/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (resp.ok) {
      renderSiren(await resp.json());
    }
  }

  async function postSmartFilterConfig(payload) {
    const resp = await fetch("/api/smart-filter/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (resp.ok) {
      renderSmartFilter(await resp.json());
    }
  }

  function renderSmartFilter(sf) {
    if (!sf) return;
    sfEnabledToggle.checked = Boolean(sf.enabled);
    sfEnabledLabel.textContent = sf.enabled ? "AI Filter On" : "AI Filter Off";

    if (sf.enabled && sf.model_loaded) {
      sfStatusPill.className = "pill pill-live";
      sfStatusPill.textContent = "AI ACTIVE";
    } else if (sf.enabled && !sf.model_loaded) {
      sfStatusPill.className = "pill pill-offline";
      sfStatusPill.textContent = "MODEL MISSING";
    } else if (sf.highpass_enabled || sf.adaptive_floor_enabled) {
      sfStatusPill.className = "pill pill-connecting";
      sfStatusPill.textContent = "DSP ONLY";
    } else {
      sfStatusPill.className = "pill pill-muted";
      sfStatusPill.textContent = "BYPASSED";
    }

    const stats = sf.stats || { analyzed: 0, triggered: 0, ignored: 0 };
    sfStatsPill.textContent = `Filtered: ${stats.ignored} • Alerts: ${stats.triggered}`;

    if (sf.last_result) {
      const pct = Math.round((sf.last_result.confidence || 0) * 100);
      const verdict = sf.last_result.decision === "IGNORED" ? "IGNORED" : "ALERT";
      sfLastReadout.textContent = `Last: ${sf.last_result.label} (${pct}%) • ${verdict}`;
    } else if (sf.load_error) {
      sfLastReadout.textContent = `AI error: ${sf.load_error}`;
    } else {
      sfLastReadout.textContent = sf.model_loaded ? "Offline YAMNet ready" : "DSP filtering only";
    }

    sfHpfToggle.checked = Boolean(sf.highpass_enabled);
    sfAdaptiveToggle.checked = Boolean(sf.adaptive_floor_enabled);
    sfCatGlass.checked = Boolean(sf.allow_glass_break);
    sfCatVoices.checked = Boolean(sf.allow_voices);
    sfCatDoors.checked = Boolean(sf.allow_doors_footsteps);
    sfCatUnclassified.checked = Boolean(sf.allow_unclassified);
    sfDiscardToggle.checked = Boolean(sf.discard_ignored_clips);

    const ignoredList = Array.isArray(sf.ignored_sounds) ? sf.ignored_sounds : [];
    if (sfLearnedRow && sfLearnedList) {
      sfLearnedRow.classList.toggle("hidden", ignoredList.length === 0);
      sfLearnedList.innerHTML = ignoredList
        .map(
          (item) => `
          <span class="learned-chip">
            ${escapeHtml(item.label)}
            <button type="button" data-del-ignored="${escapeHtml(item.id)}" title="Remove learned ignore">×</button>
          </span>
        `
        )
        .join("");
    }

    if (!draggingSfSlider) {
      if (typeof sf.highpass_hz === "number") {
        const hz = Math.round(sf.highpass_hz);
        sfHpfSlider.value = String(Math.min(500, Math.max(80, hz)));
        sfHpfReadout.textContent = sf.highpass_enabled ? `${hz} Hz` : "Off";
      }
      if (typeof sf.min_snr_db === "number") {
        sfSnrSlider.value = String(Math.min(25, Math.max(3, Math.round(sf.min_snr_db))));
        sfSnrReadout.textContent = sf.adaptive_floor_enabled ? `+${sf.min_snr_db.toFixed(1)} dB` : "Off";
      }
      if (typeof sf.min_confidence === "number") {
        const pct = Math.round(sf.min_confidence * 100);
        sfConfSlider.value = String(Math.min(75, Math.max(10, pct)));
        sfConfReadout.textContent = `${pct}%`;
      }
    }
  }

  function renderSiren(siren) {
    if (!siren) return;
    sirenEnabledToggle.checked = Boolean(siren.enabled);
    sirenEnabledLabel.textContent = siren.enabled ? "Siren Enabled" : "Siren Disabled";

    sirenCard.classList.toggle("is-playing", Boolean(siren.playing));
    stopSirenBtn.classList.toggle("is-active", Boolean(siren.playing));

    if (siren.playing) {
      sirenStatePill.className = "pill pill-offline";
      sirenStatePill.textContent = "SOUNDING";
    } else if (siren.suppressed && siren.cooldown_remaining > 0) {
      sirenStatePill.className = "pill pill-connecting";
      sirenStatePill.textContent = `COOLDOWN ${siren.cooldown_remaining.toFixed(1)}s`;
    } else if (siren.enabled) {
      sirenStatePill.className = "pill pill-live";
      sirenStatePill.textContent = "READY";
    } else {
      sirenStatePill.className = "pill pill-muted";
      sirenStatePill.textContent = "MUTED";
    }

    if (!draggingSirenDuration && typeof siren.duration_seconds === "number") {
      const dur = siren.duration_seconds;
      sirenDurationSlider.value = String(Math.min(30, Math.max(1, dur)));
      if (document.activeElement !== sirenDurationInput) {
        sirenDurationInput.value = String(dur);
      }
      sirenDurationReadout.textContent = `${dur.toFixed(1)} s`;
    }

    if (!draggingSirenVolume && typeof siren.volume === "number") {
      const pct = Math.round(siren.volume * 100);
      sirenVolumeSlider.value = String(pct);
      sirenVolumeReadout.textContent = `${pct}%`;
    }

    if (sirenModeSelect && siren.deterrence_mode && document.activeElement !== sirenModeSelect) {
      sirenModeSelect.value = siren.deterrence_mode;
    }
  }

  function renderSecurity(sec) {
    if (!sec) return;
    currentSecurity = sec;

    const mode = sec.mode || "AWAY";
    secModePill.textContent = mode;
    secModePill.className = `pill ${mode === "DISARMED" ? "pill-connecting" : "pill-live"}`;

    for (const btn of presetBtns) {
      btn.classList.toggle("is-active", btn.getAttribute("data-sec-mode") === mode);
    }

    if (sec.pending_alarm && sec.entry_countdown > 0) {
      securityBar.classList.add("is-pending");
      secCountdownPill.className = "pill pill-offline";
      secCountdownPill.textContent = `ALARM IN ${Math.ceil(sec.entry_countdown)}s — DISARM NOW`;
    } else if (sec.exit_countdown > 0 && sec.exit_target_mode) {
      securityBar.classList.remove("is-pending");
      secCountdownPill.className = "pill pill-connecting";
      secCountdownPill.textContent = `ARMING ${sec.exit_target_mode} IN ${Math.ceil(sec.exit_countdown)}s`;
    } else {
      securityBar.classList.remove("is-pending");
      secCountdownPill.classList.add("hidden");
    }

    const parts = [];
    if (sec.exit_delay_seconds > 0) parts.push(`Exit ${sec.exit_delay_seconds}s`);
    if (sec.entry_delay_seconds > 0) parts.push(`Entry ${sec.entry_delay_seconds}s`);
    if (sec.pin_enabled) parts.push("PIN locked");
    if (sec.schedule_enabled) {
      parts.push(`Sched ${sec.schedule_arm_time}→${sec.schedule_disarm_time}`);
    }
    secMetaReadout.textContent = parts.length ? parts.join(" • ") : "Auto-saved to settings.json";

    if (!settingsHydrated) {
      secExitDelay.value = String(sec.exit_delay_seconds || 0);
      secEntryDelay.value = String(sec.entry_delay_seconds || 0);
      secSchedEnabled.checked = Boolean(sec.schedule_enabled);
      secSchedArm.value = sec.schedule_arm_time || "23:00";
      secSchedDisarm.value = sec.schedule_disarm_time || "07:00";
      secSchedMode.value = sec.schedule_mode || "NIGHT";
    }
  }

  function renderNotifier(noti) {
    if (!noti) return;
    const channels = [];
    if (noti.has_ntfy) channels.push("ntfy");
    if (noti.has_telegram) channels.push("TG");
    if (noti.has_discord) channels.push("Discord");

    if (noti.enabled && channels.length > 0) {
      notifStatusPill.className = "pill pill-live";
      notifStatusPill.textContent = `Push: ${channels.join("+")} (${noti.sent_count || 0})`;
    } else if (noti.enabled) {
      notifStatusPill.className = "pill pill-connecting";
      notifStatusPill.textContent = "Push: No target";
    } else {
      notifStatusPill.className = "pill pill-muted";
      notifStatusPill.textContent = "Push: Off";
    }

    if (!settingsHydrated) {
      notifEnabled.checked = Boolean(noti.enabled);
      notifNtfy.value = noti.ntfy_url || "";
      notifTgToken.value = noti.telegram_bot_token || "";
      notifTgChat.value = noti.telegram_chat_id || "";
      notifDiscord.value = noti.discord_webhook_url || "";
      notifAttachWav.checked = Boolean(noti.attach_wav);
    }
  }

  function stopListenIn() {
    activeListenSlug = null;
    if (listenWs) {
      try { listenWs.close(); } catch (_) {}
      listenWs = null;
    }
    if (listenAudioCtx) {
      try { listenAudioCtx.close(); } catch (_) {}
      listenAudioCtx = null;
    }
    listenNextTime = 0;
    for (const refs of zoneNodes.values()) {
      if (refs.listenBtn) {
        refs.listenBtn.classList.remove("is-listening");
        refs.listenBtn.textContent = "Listen";
      }
    }
  }

  async function toggleListenIn(slug) {
    if (activeListenSlug === slug) {
      stopListenIn();
      return;
    }
    stopListenIn();
    activeListenSlug = slug;
    const refs = zoneNodes.get(slug);
    if (refs && refs.listenBtn) {
      refs.listenBtn.classList.add("is-listening");
      refs.listenBtn.textContent = "Listening…";
    }

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    listenAudioCtx = new AudioCtx();
    if (listenAudioCtx.state === "suspended") {
      await listenAudioCtx.resume();
    }
    listenNextTime = listenAudioCtx.currentTime + 0.06;

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    listenWs = new WebSocket(`${proto}//${window.location.host}/ws/listen/${encodeURIComponent(slug)}`);
    listenWs.binaryType = "arraybuffer";

    listenWs.onmessage = (evt) => {
      if (!listenAudioCtx || !(evt.data instanceof ArrayBuffer)) return;
      const pcm = new Int16Array(evt.data);
      if (pcm.length === 0) return;
      const buf = listenAudioCtx.createBuffer(1, pcm.length, 16000);
      const out = buf.getChannelData(0);
      for (let i = 0; i < pcm.length; i++) {
        out[i] = pcm[i] / 32768.0;
      }
      const src = listenAudioCtx.createBufferSource();
      src.buffer = buf;
      src.connect(listenAudioCtx.destination);
      const now = listenAudioCtx.currentTime;
      if (listenNextTime < now || listenNextTime > now + 0.45) {
        listenNextTime = now + 0.04;
      }
      src.start(listenNextTime);
      listenNextTime += buf.duration;
    };

    listenWs.onclose = () => {
      if (activeListenSlug === slug) {
        stopListenIn();
      }
    };
  }

  function buildZoneCard(zone) {
    const card = document.createElement("article");
    card.className = "card zone-card";
    card.dataset.slug = zone.slug;

    const isRemote = zone.source_type === "remote";
    const inputLabel = isRemote ? "WI-FI PHONE" : `Input ${zone.input_number}`;

    card.innerHTML = `
      <div class="zone-header">
        <div class="zone-title-wrap">
          <h2 class="zone-title">${escapeHtml(zone.name)}</h2>
          <span class="input-tag ${isRemote ? "is-remote" : ""}">${inputLabel}</span>
          <span class="device-chip hidden" data-role="device-chip"></span>
        </div>
        <div class="zone-controls-right">
          <span class="state-badge state-idle" data-role="state-badge">
            <span class="state-dot"></span>
            <span data-role="state-text">IDLE</span>
          </span>
          <button class="btn btn-sm btn-listen" type="button" data-role="listen-btn" title="Stream live audio from this zone to your speakers">Listen</button>
          <label class="arm-toggle" title="Arm or disarm recording for this zone">
            <input type="checkbox" data-role="arm-checkbox" ${zone.armed ? "checked" : ""} />
            <span class="toggle-track"><span class="toggle-thumb"></span></span>
            <span class="arm-label ${zone.armed ? "armed" : "disarmed"}" data-role="arm-label">
              ${zone.armed ? "ARMED" : "DISARMED"}
            </span>
          </label>
          <button class="btn-remove-zone hidden" type="button" data-role="remove-zone-btn" title="Remove this zone">×</button>
        </div>
      </div>

      <div class="zone-mode-bar">
        <label class="mode-select-wrap">
          <span>Sensor</span>
          <select class="mode-select" data-role="mode-select" aria-label="${escapeHtml(zone.name)} sensor mode">
            <option value="microphone">Room Mic (RMS + AI)</option>
            <option value="contact">Piezo Contact (Instant Touch)</option>
            <option value="contact_tamper">Piezo Contact (2-Hit Tamper)</option>
          </select>
        </label>
        <span class="mode-hint" data-role="mode-hint">${escapeHtml(MODE_HINTS[zone.sensor_mode || "microphone"] || "")}</span>
      </div>

      <div class="readouts">
        <div class="readout-box" data-role="rms-box">
          <span class="readout-label">RMS Level</span>
          <span class="readout-value" data-role="rms-val">-∞ dB</span>
        </div>
        <div class="readout-box" data-role="peak-box">
          <span class="readout-label">Peak Level</span>
          <span class="readout-value" data-role="peak-val">-∞ dB</span>
        </div>
        <div class="readout-box">
          <span class="readout-label">Threshold</span>
          <span class="readout-value threshold-val" data-role="thresh-val">${zone.threshold_db.toFixed(1)} dB</span>
          <span class="readout-sub" data-role="ambient-sub">Floor: --</span>
        </div>
      </div>

      <div class="meter-section">
        <div class="meter-track">
          <div class="meter-clip">
            <div class="meter-fill" data-role="meter-fill"></div>
            <div class="meter-grid"></div>
            <div class="peak-marker" data-role="peak-marker"></div>
            <div class="effective-marker" data-role="effective-marker" title="Adaptive effective trigger threshold"></div>
          </div>
          <div class="threshold-marker" data-role="thresh-marker"></div>
        </div>
        <div class="meter-scale">
          <span>-80</span>
          <span>-60</span>
          <span>-40</span>
          <span>-20</span>
          <span>-10</span>
          <span>0 dBFS</span>
        </div>
      </div>

      <div class="slider-row">
        <div class="slider-header">
          <span>Trigger Threshold</span>
          <strong data-role="slider-readout">${zone.threshold_db.toFixed(1)} dBFS</strong>
        </div>
        <input
          type="range"
          class="threshold-slider"
          data-role="thresh-slider"
          min="${MIN_DB}"
          max="${MAX_DB}"
          step="0.5"
          value="${zone.threshold_db}"
          aria-label="${escapeHtml(zone.name)} trigger threshold in dBFS"
        />
      </div>
    `;

    const refs = {
      card,
      deviceChip: card.querySelector('[data-role="device-chip"]'),
      removeBtn: card.querySelector('[data-role="remove-zone-btn"]'),
      listenBtn: card.querySelector('[data-role="listen-btn"]'),
      stateBadge: card.querySelector('[data-role="state-badge"]'),
      stateText: card.querySelector('[data-role="state-text"]'),
      armCheckbox: card.querySelector('[data-role="arm-checkbox"]'),
      armLabel: card.querySelector('[data-role="arm-label"]'),
      modeSelect: card.querySelector('[data-role="mode-select"]'),
      modeHint: card.querySelector('[data-role="mode-hint"]'),
      rmsBox: card.querySelector('[data-role="rms-box"]'),
      peakBox: card.querySelector('[data-role="peak-box"]'),
      rmsVal: card.querySelector('[data-role="rms-val"]'),
      peakVal: card.querySelector('[data-role="peak-val"]'),
      threshVal: card.querySelector('[data-role="thresh-val"]'),
      ambientSub: card.querySelector('[data-role="ambient-sub"]'),
      meterFill: card.querySelector('[data-role="meter-fill"]'),
      peakMarker: card.querySelector('[data-role="peak-marker"]'),
      effectiveMarker: card.querySelector('[data-role="effective-marker"]'),
      threshMarker: card.querySelector('[data-role="thresh-marker"]'),
      sliderReadout: card.querySelector('[data-role="slider-readout"]'),
      slider: card.querySelector('[data-role="thresh-slider"]'),
    };

    const applyThresholdVisual = (val) => {
      const pct = dbToPercent(val);
      refs.threshMarker.style.left = `${pct}%`;
      refs.threshVal.textContent = `${val.toFixed(1)} dB`;
      refs.sliderReadout.textContent = `${val.toFixed(1)} dBFS`;
    };

    refs.slider.addEventListener("pointerdown", () => draggingSliders.add(zone.slug));
    window.addEventListener("pointerup", () => draggingSliders.delete(zone.slug));

    refs.slider.addEventListener("input", () => {
      const val = parseFloat(refs.slider.value);
      applyThresholdVisual(val);
      if (!sendWs({ type: "set_threshold", slug: zone.slug, threshold_db: val })) {
        postThreshold(zone.slug, val).catch(() => {});
      }
    });

    refs.slider.addEventListener("change", () => {
      const val = parseFloat(refs.slider.value);
      draggingSliders.delete(zone.slug);
      applyThresholdVisual(val);
      postThreshold(zone.slug, val).catch(() => {});
    });

    refs.armCheckbox.addEventListener("change", () => {
      const armed = refs.armCheckbox.checked;
      updateArmedVisual(refs, armed);
      postArmed(zone.slug, armed).catch(() => {});
    });

    refs.modeSelect.value = zone.sensor_mode || "microphone";
    refs.modeSelect.addEventListener("change", () => {
      const mode = refs.modeSelect.value;
      refs.modeHint.textContent = MODE_HINTS[mode] || "";
      postSensorMode(zone.slug, mode).catch(() => {});
    });

    refs.removeBtn.addEventListener("click", () => {
      if (activeListenSlug === zone.slug) stopListenIn();
      refs.removeBtn.disabled = true;
      deleteZone(zone.slug).catch(() => {
        refs.removeBtn.disabled = false;
      });
    });

    refs.listenBtn.addEventListener("click", () => {
      toggleListenIn(zone.slug).catch(() => stopListenIn());
    });

    applyThresholdVisual(zone.threshold_db);
    zoneNodes.set(zone.slug, refs);
    return card;
  }

  function updateArmedVisual(refs, armed) {
    refs.armCheckbox.checked = armed;
    refs.armLabel.textContent = armed ? "ARMED" : "DISARMED";
    refs.armLabel.className = `arm-label ${armed ? "armed" : "disarmed"}`;
    refs.card.classList.toggle("is-disarmed", !armed);
  }

  function renderZones(zones) {
    if (!Array.isArray(zones)) return;
    const now = performance.now();
    if (zonesCount) {
      zonesCount.textContent = String(zones.length);
    }

    const activeSlugs = new Set(zones.map((z) => z.slug));
    for (const [slug, refs] of Array.from(zoneNodes.entries())) {
      if (!activeSlugs.has(slug)) {
        refs.card.remove();
        zoneNodes.delete(slug);
        peakHold.delete(slug);
        draggingSliders.delete(slug);
      }
    }

    const distinctDevices = new Set(
      zones.map((z) => z.device_index).filter((id) => id !== null && id !== undefined)
    );
    const showDeviceChips = distinctDevices.size > 1;
    const canRemove = zones.length > 1;

    for (const z of zones) {
      if (!zoneNodes.has(z.slug)) {
        zonesContainer.appendChild(buildZoneCard(z));
      }
      const refs = zoneNodes.get(z.slug);
      if (refs.removeBtn) {
        refs.removeBtn.classList.toggle("hidden", !canRemove);
      }
      if (refs.deviceChip) {
        const hasDev = Boolean(z.device_name);
        refs.deviceChip.classList.toggle("hidden", !(showDeviceChips && hasDev));
        if (hasDev) {
          refs.deviceChip.textContent = z.device_name;
          refs.deviceChip.title = `[${z.device_index}] ${z.device_name}`;
        }
      }

      // Smooth peak hold decay (~24 dB/sec)
      const prevPeak = peakHold.get(z.slug) || { db: MIN_DB, lastTs: now };
      const dtSec = Math.max(0, (now - prevPeak.lastTs) / 1000);
      const decayedPeak = prevPeak.db - 24 * dtSec;
      const heldPeak = Math.max(z.peak_db, decayedPeak);
      peakHold.set(z.slug, { db: heldPeak, lastTs: now });

      const mode = z.sensor_mode || "microphone";
      const isContact = mode === "contact" || mode === "contact_tamper";
      if (refs.modeSelect && document.activeElement !== refs.modeSelect && refs.modeSelect.value !== mode) {
        refs.modeSelect.value = mode;
      }
      if (refs.modeHint) {
        refs.modeHint.textContent = MODE_HINTS[mode] || "";
      }
      refs.card.classList.toggle("is-contact", isContact);
      if (refs.peakBox) refs.peakBox.classList.toggle("is-primary-metric", isContact);
      if (refs.rmsBox) refs.rmsBox.classList.toggle("is-primary-metric", !isContact);

      refs.rmsVal.textContent = formatDb(z.rms_db);
      refs.peakVal.textContent = formatDb(z.peak_db);
      const meterDb = isContact ? z.peak_db : z.rms_db;
      refs.meterFill.style.width = `${dbToPercent(meterDb)}%`;
      refs.peakMarker.style.left = `calc(${dbToPercent(heldPeak)}% - 1.5px)`;

      const isRec = z.state === "RECORDING";
      const isAnalyzing = z.state === "ANALYZING";
      refs.card.classList.toggle("is-recording", isRec);
      refs.card.classList.toggle("is-analyzing", isAnalyzing);
      const badgeClass = isRec
        ? "state-recording"
        : isAnalyzing
        ? "state-analyzing"
        : "state-idle";
      refs.stateBadge.className = `state-badge ${badgeClass}`;
      refs.stateText.textContent = z.state;

      if (refs.ambientSub) {
        const floorTxt =
          typeof z.ambient_db === "number" ? `Floor ${z.ambient_db.toFixed(1)} dB` : "Floor --";
        const effDiff =
          typeof z.effective_threshold_db === "number" && z.effective_threshold_db > z.threshold_db + 0.3;
        refs.ambientSub.textContent = effDiff
          ? `${floorTxt} • Eff ${z.effective_threshold_db.toFixed(1)} dB`
          : floorTxt;
        if (refs.effectiveMarker) {
          refs.effectiveMarker.classList.toggle("is-visible", effDiff);
          if (effDiff) {
            refs.effectiveMarker.style.left = `${dbToPercent(z.effective_threshold_db)}%`;
          }
        }
      }

      updateArmedVisual(refs, Boolean(z.armed));

      if (!draggingSliders.has(z.slug)) {
        refs.slider.value = z.threshold_db;
        refs.threshMarker.style.left = `${dbToPercent(z.threshold_db)}%`;
        refs.threshVal.textContent = `${z.threshold_db.toFixed(1)} dB`;
        refs.sliderReadout.textContent = `${z.threshold_db.toFixed(1)} dBFS`;
      }
    }
  }

  function renderRecordings() {
    clipsCount.textContent = String(recordings.length);
    if (recordings.length === 0) {
      clipsList.innerHTML =
        '<div class="empty-state">No recordings saved yet. Triggered audio clips will appear here automatically.</div>';
      return;
    }

    clipsList.innerHTML = recordings
      .map((rec) => {
        const pillClass = rec.zone_slug === "zone2" ? "zone-pill-2" : "zone-pill-1";
        const peakTxt = rec.peak_db !== null && rec.peak_db !== undefined ? `Peak ${rec.peak_db.toFixed(1)} dB` : "";
        const stats = [`${rec.duration_seconds.toFixed(2)}s`, peakTxt, formatBytes(rec.size_bytes)]
          .filter(Boolean)
          .join(" • ");
        return `
          <div class="clip-item" data-filename="${escapeHtml(rec.filename)}">
            <div class="clip-top">
              <div class="clip-meta">
                <span class="zone-pill ${pillClass}">${escapeHtml(rec.zone_name)}</span>
                <span class="clip-time">${escapeHtml(formatTimestamp(rec.timestamp))}</span>
                <span class="clip-stats">${escapeHtml(stats)}</span>
              </div>
              <div class="clip-actions">
                <a class="btn btn-sm" href="${escapeHtml(rec.download_url)}" download="${escapeHtml(rec.filename)}">
                  Download WAV
                </a>
                <button class="btn btn-sm btn-danger-outline" type="button" data-delete="${escapeHtml(rec.filename)}">
                  Delete
                </button>
              </div>
            </div>
            <canvas class="clip-waveform" data-wave-file="${escapeHtml(rec.filename)}" width="600" height="46" title="Click anywhere on waveform to jump playback"></canvas>
            <audio class="clip-player" controls preload="none" src="${escapeHtml(rec.play_url)}"></audio>
          </div>
        `;
      })
      .join("");

    hydrateWaveforms();
  }

  function drawWaveform(canvas, peaks, progressRatio = 0) {
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    if (!peaks || peaks.length === 0) return;

    const barW = w / peaks.length;
    const mid = h / 2;
    for (let i = 0; i < peaks.length; i++) {
      const val = Math.max(0.04, peaks[i]);
      const barH = val * (h - 8);
      const x = i * barW;
      const ratio = i / peaks.length;
      ctx.fillStyle = ratio <= progressRatio ? "#34d399" : "#3b82f6";
      ctx.globalAlpha = ratio <= progressRatio ? 0.95 : 0.65;
      ctx.fillRect(x + 0.5, mid - barH / 2, Math.max(1.5, barW - 1.5), barH);
    }
    ctx.globalAlpha = 1;
  }

  function hydrateWaveforms() {
    const canvases = clipsList.querySelectorAll(".clip-waveform");
    canvases.forEach((canvas) => {
      const filename = canvas.getAttribute("data-wave-file");
      const item = canvas.closest(".clip-item");
      const audio = item ? item.querySelector(".clip-player") : null;
      if (!filename) return;

      const bindInteractive = (peaks) => {
        drawWaveform(canvas, peaks, 0);
        canvas.onclick = (evt) => {
          if (!audio) return;
          const rect = canvas.getBoundingClientRect();
          const ratio = Math.max(0, Math.min(1, (evt.clientX - rect.left) / rect.width));
          const seek = () => {
            if (Number.isFinite(audio.duration) && audio.duration > 0) {
              audio.currentTime = ratio * audio.duration;
              drawWaveform(canvas, peaks, ratio);
              audio.play().catch(() => {});
            }
          };
          if (Number.isFinite(audio.duration) && audio.duration > 0) {
            seek();
          } else {
            audio.addEventListener("loadedmetadata", seek, { once: true });
            audio.load();
          }
        };
        if (audio) {
          audio.ontimeupdate = () => {
            const ratio = audio.duration > 0 ? audio.currentTime / audio.duration : 0;
            drawWaveform(canvas, peaks, ratio);
          };
        }
      };

      if (waveformCache.has(filename)) {
        bindInteractive(waveformCache.get(filename));
      } else {
        fetch(`/api/recordings/${encodeURIComponent(filename)}/peaks?bars=100`)
          .then((r) => (r.ok ? r.json() : null))
          .then((data) => {
            if (data && Array.isArray(data.peaks)) {
              waveformCache.set(filename, data.peaks);
              bindInteractive(data.peaks);
            }
          })
          .catch(() => {});
      }
    });
  }

  function renderAlerts() {
    alertsCount.textContent = String(alerts.length);
    if (alerts.length === 0) {
      alertsList.innerHTML = '<div class="empty-state">Waiting for zone alerts…</div>';
      return;
    }

    alertsList.innerHTML = alerts
      .map((entry) => {
        const isSaved = entry.type === "saved";
        const isIgnored = entry.type === "ignored";
        const kindLabel = isSaved
          ? "SAVED CLIP"
          : isIgnored
          ? "IGNORED • NOISE"
          : "ZONE ALERT";

        let badgeHtml = "";
        if (entry.classification_label) {
          const pct =
            entry.classification_confidence !== null && entry.classification_confidence !== undefined
              ? ` ${Math.round(entry.classification_confidence * 100)}%`
              : "";
          const badgeCls = isIgnored ? "ai-badge-ignored" : "ai-badge-threat";
          badgeHtml = `<span class="ai-badge ${badgeCls}">${escapeHtml(entry.classification_label)}${pct}</span>`;
        }

        const body = isSaved
          ? `${entry.zone_name} (In ${entry.input_number || "?"}) → ${entry.filename} (${Number(entry.duration_seconds || 0).toFixed(2)}s, peak ${entry.peak_db} dBFS)`
          : isIgnored
          ? `${entry.zone_name} (In ${entry.input_number || "?"}) siren suppressed • RMS ${entry.rms_db} dBFS / Peak ${entry.peak_db} dBFS`
          : `${entry.zone_name} (In ${entry.input_number || "?"}) TRIGGERED • RMS ${entry.rms_db} dBFS / Peak ${entry.peak_db} dBFS (threshold ${entry.threshold_db} dBFS)`;

        const rowClass = isSaved ? "is-saved" : isIgnored ? "is-ignored" : "";
        const canLearn = !isSaved && !isIgnored && Boolean(entry.event_id);
        const learnBtn = canLearn
          ? `<button class="btn-ignore-similar" type="button" data-ignore-event="${escapeHtml(entry.event_id)}" data-ignore-label="${escapeHtml(entry.classification_label || entry.zone_name)}">Ignore Similar</button>`
          : "";
        return `
          <div class="alert-item ${rowClass}">
            <div class="alert-item-head">
              <span class="alert-kind">${kindLabel}${badgeHtml}</span>
              <span class="alert-ts">${escapeHtml(formatTimestamp(entry.timestamp))}</span>
            </div>
            <div class="alert-actions-row">
              <div class="alert-body">${escapeHtml(body)}</div>
              ${learnBtn}
            </div>
          </div>
        `;
      })
      .join("");
  }

  async function refreshRecordings() {
    try {
      const resp = await fetch("/api/recordings");
      if (!resp.ok) return;
      const data = await resp.json();
      recordings = data.recordings || [];
      if (Array.isArray(data.alerts) && alerts.length === 0) {
        alerts = data.alerts;
      }
      renderRecordings();
      renderAlerts();
    } catch (_) {}
  }

  async function triggerReconnect() {
    reconnectBtn.disabled = true;
    bannerReconnectBtn.disabled = true;
    try {
      const resp = await fetch("/api/reconnect", { method: "POST" });
      if (resp.ok) {
        const status = await resp.json();
        updateStatusHeader(status);
        renderZones(status.zones);
      }
    } catch (_) {
    } finally {
      reconnectBtn.disabled = false;
      bannerReconnectBtn.disabled = false;
    }
  }

  clipsList.addEventListener("click", async (evt) => {
    const delBtn = evt.target.closest("[data-delete]");
    if (!delBtn) return;
    const filename = delBtn.getAttribute("data-delete");
    if (!filename) return;
    delBtn.disabled = true;
    try {
      const resp = await fetch(`/api/recordings/${encodeURIComponent(filename)}`, { method: "DELETE" });
      if (resp.ok) {
        recordings = recordings.filter((r) => r.filename !== filename);
        renderRecordings();
      }
    } catch (_) {
      delBtn.disabled = false;
    }
  });

  reconnectBtn.addEventListener("click", triggerReconnect);
  bannerReconnectBtn.addEventListener("click", triggerReconnect);
  refreshClipsBtn.addEventListener("click", refreshRecordings);
  clearAlertsBtn.addEventListener("click", () => {
    alerts = [];
    renderAlerts();
  });

  sirenEnabledToggle.addEventListener("change", () => {
    const enabled = sirenEnabledToggle.checked;
    sirenEnabledLabel.textContent = enabled ? "Siren Enabled" : "Siren Disabled";
    postSirenConfig({ enabled }).catch(() => {});
  });

  testSirenBtn.addEventListener("click", async () => {
    try {
      const resp = await fetch("/api/siren/test", { method: "POST" });
      if (resp.ok) {
        const data = await resp.json();
        renderSiren(data.siren);
      }
    } catch (_) {}
  });

  stopSirenBtn.addEventListener("click", async () => {
    try {
      const resp = await fetch("/api/siren/stop", { method: "POST" });
      if (resp.ok) {
        const data = await resp.json();
        renderSiren(data.siren);
      }
    } catch (_) {}
  });

  sirenDurationSlider.addEventListener("pointerdown", () => {
    draggingSirenDuration = true;
  });
  window.addEventListener("pointerup", () => {
    draggingSirenDuration = false;
    draggingSirenVolume = false;
    draggingSfSlider = false;
  });

  sirenDurationSlider.addEventListener("input", () => {
    const val = parseFloat(sirenDurationSlider.value);
    sirenDurationInput.value = String(val);
    sirenDurationReadout.textContent = `${val.toFixed(1)} s`;
    sendWs({ type: "set_siren_config", duration_seconds: val });
  });

  sirenDurationSlider.addEventListener("change", () => {
    const val = parseFloat(sirenDurationSlider.value);
    draggingSirenDuration = false;
    postSirenConfig({ duration_seconds: val }).catch(() => {});
  });

  sirenDurationInput.addEventListener("change", () => {
    const parsed = parseFloat(sirenDurationInput.value);
    if (!Number.isFinite(parsed)) return;
    const clamped = Math.max(0.5, Math.min(60, parsed));
    sirenDurationInput.value = String(clamped);
    sirenDurationSlider.value = String(Math.min(30, Math.max(1, clamped)));
    sirenDurationReadout.textContent = `${clamped.toFixed(1)} s`;
    postSirenConfig({ duration_seconds: clamped }).catch(() => {});
  });

  sirenVolumeSlider.addEventListener("pointerdown", () => {
    draggingSirenVolume = true;
  });

  sirenVolumeSlider.addEventListener("input", () => {
    const pct = parseInt(sirenVolumeSlider.value, 10);
    sirenVolumeReadout.textContent = `${pct}%`;
    sendWs({ type: "set_siren_config", volume: pct / 100 });
  });

  sirenVolumeSlider.addEventListener("change", () => {
    const pct = parseInt(sirenVolumeSlider.value, 10);
    draggingSirenVolume = false;
    postSirenConfig({ volume: pct / 100 }).catch(() => {});
  });

  // Smart Audio Intelligence UI listeners
  sfEnabledToggle.addEventListener("change", () => {
    postSmartFilterConfig({ enabled: sfEnabledToggle.checked }).catch(() => {});
  });
  sfHpfToggle.addEventListener("change", () => {
    postSmartFilterConfig({ highpass_enabled: sfHpfToggle.checked }).catch(() => {});
  });
  sfAdaptiveToggle.addEventListener("change", () => {
    postSmartFilterConfig({ adaptive_floor_enabled: sfAdaptiveToggle.checked }).catch(() => {});
  });
  sfCatGlass.addEventListener("change", () => {
    postSmartFilterConfig({ allow_glass_break: sfCatGlass.checked }).catch(() => {});
  });
  sfCatVoices.addEventListener("change", () => {
    postSmartFilterConfig({ allow_voices: sfCatVoices.checked }).catch(() => {});
  });
  sfCatDoors.addEventListener("change", () => {
    postSmartFilterConfig({ allow_doors_footsteps: sfCatDoors.checked }).catch(() => {});
  });
  sfCatUnclassified.addEventListener("change", () => {
    postSmartFilterConfig({ allow_unclassified: sfCatUnclassified.checked }).catch(() => {});
  });
  sfDiscardToggle.addEventListener("change", () => {
    postSmartFilterConfig({ discard_ignored_clips: sfDiscardToggle.checked }).catch(() => {});
  });

  for (const el of [sfHpfSlider, sfSnrSlider, sfConfSlider]) {
    el.addEventListener("pointerdown", () => {
      draggingSfSlider = true;
    });
  }

  sfHpfSlider.addEventListener("input", () => {
    const hz = parseInt(sfHpfSlider.value, 10);
    sfHpfReadout.textContent = `${hz} Hz`;
    sendWs({ type: "set_smart_filter_config", highpass_hz: hz });
  });
  sfHpfSlider.addEventListener("change", () => {
    const hz = parseInt(sfHpfSlider.value, 10);
    draggingSfSlider = false;
    postSmartFilterConfig({ highpass_hz: hz }).catch(() => {});
  });

  sfSnrSlider.addEventListener("input", () => {
    const snr = parseFloat(sfSnrSlider.value);
    sfSnrReadout.textContent = `+${snr.toFixed(1)} dB`;
    sendWs({ type: "set_smart_filter_config", min_snr_db: snr });
  });
  sfSnrSlider.addEventListener("change", () => {
    const snr = parseFloat(sfSnrSlider.value);
    draggingSfSlider = false;
    postSmartFilterConfig({ min_snr_db: snr }).catch(() => {});
  });

  sfConfSlider.addEventListener("input", () => {
    const pct = parseInt(sfConfSlider.value, 10);
    sfConfReadout.textContent = `${pct}%`;
    sendWs({ type: "set_smart_filter_config", min_confidence: pct / 100 });
  });
  sfConfSlider.addEventListener("change", () => {
    const pct = parseInt(sfConfSlider.value, 10);
    draggingSfSlider = false;
    postSmartFilterConfig({ min_confidence: pct / 100 }).catch(() => {});
  });

  // Connect Phone Mic panel listeners
  async function loadPhoneInfo() {
    try {
      const resp = await fetch("/api/phone-info");
      if (!resp.ok) return;
      const info = await resp.json();
      phoneUrlDisplay.textContent = info.primary_url || `${location.origin}/phone`;
      if (phoneQrImg) {
        phoneQrImg.src = `/api/phone-qr?t=${Date.now()}`;
      }
      if (info.https_enabled) {
        const extra =
          Array.isArray(info.phone_urls) && info.phone_urls.length > 1
            ? ` Alternate LAN URLs: ${info.phone_urls.slice(1).join(", ")}.`
            : "";
        phoneConnectNote.textContent =
          `Local HTTPS is active on port ${info.https_port} so mobile browsers allow microphone access.${extra} Keep your phone plugged in and use "Dim Screen" on the phone page.`;
      } else {
        phoneConnectNote.textContent =
          "HTTPS companion port is disabled. Restart with --https-port 8443 for mobile LAN microphone access.";
      }
    } catch (_) {}
  }

  togglePhoneBtn.addEventListener("click", () => {
    const opening = phoneConnectPanel.classList.contains("hidden");
    phoneConnectPanel.classList.toggle("hidden", !opening);
    if (opening) {
      addZonePanel.classList.add("hidden");
      loadPhoneInfo();
    }
  });

  closePhonePanelBtn.addEventListener("click", () => {
    phoneConnectPanel.classList.add("hidden");
  });

  copyPhoneUrlBtn.addEventListener("click", async () => {
    const url = phoneUrlDisplay.textContent.trim();
    if (!url) return;
    try {
      await navigator.clipboard.writeText(url);
      copyPhoneUrlBtn.textContent = "Copied!";
      setTimeout(() => {
        copyPhoneUrlBtn.textContent = "Copy URL";
      }, 1500);
    } catch (_) {}
  });

  // Dynamic Add Zone panel listeners
  toggleAddZoneBtn.addEventListener("click", () => {
    const opening = addZonePanel.classList.contains("hidden");
    addZonePanel.classList.toggle("hidden", !opening);
    if (opening) {
      phoneConnectPanel.classList.add("hidden");
      newZoneName.value = `Zone ${zoneNodes.size + 1}`;
      loadAvailableDevices();
      newZoneName.focus();
      newZoneName.select();
    }
  });

  cancelAddZoneBtn.addEventListener("click", () => {
    addZonePanel.classList.add("hidden");
  });

  refreshDevicesBtn.addEventListener("click", loadAvailableDevices);
  newZoneDevice.addEventListener("change", populateChannelOptions);

  addZoneForm.addEventListener("submit", async (evt) => {
    evt.preventDefault();
    const name = newZoneName.value.trim();
    if (!name) return;
    const deviceIdx = parseInt(newZoneDevice.value, 10);
    const channelIdx = parseInt(newZoneChannel.value, 10);
    submitAddZoneBtn.disabled = true;
    try {
      const resp = await fetch("/api/zones", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name,
          device: Number.isFinite(deviceIdx) ? deviceIdx : null,
          channel_index: Number.isFinite(channelIdx) ? channelIdx : 0,
          sensor_mode: newZoneMode.value || "microphone",
        }),
      });
      if (resp.ok) {
        const data = await resp.json();
        if (data.status) {
          updateStatusHeader(data.status);
          renderZones(data.status.zones);
        }
        addZonePanel.classList.add("hidden");
      }
    } catch (_) {
    } finally {
      submitAddZoneBtn.disabled = false;
    }
  });

  // Deterrence mode + Custom WAV upload
  sirenModeSelect.addEventListener("change", () => {
    postSirenConfig({ deterrence_mode: sirenModeSelect.value }).catch(() => {});
  });

  uploadAlarmBtn.addEventListener("click", () => uploadAlarmInput.click());
  uploadAlarmInput.addEventListener("change", async () => {
    const file = uploadAlarmInput.files && uploadAlarmInput.files[0];
    if (!file) return;
    uploadAlarmBtn.disabled = true;
    uploadAlarmBtn.textContent = "Uploading…";
    try {
      const fd = new FormData();
      fd.append("file", file);
      const resp = await fetch("/api/siren/upload", { method: "POST", body: fd });
      if (resp.ok) {
        const data = await resp.json();
        renderSiren(data.siren);
        uploadAlarmBtn.textContent = "WAV Loaded";
        setTimeout(() => { uploadAlarmBtn.textContent = "Upload WAV"; }, 1800);
      } else {
        const err = await resp.json().catch(() => ({}));
        alert(err.detail || "Upload failed (must be 16-bit PCM WAV).");
        uploadAlarmBtn.textContent = "Upload WAV";
      }
    } finally {
      uploadAlarmBtn.disabled = false;
      uploadAlarmInput.value = "";
    }
  });

  // Security Mode presets & Settings Drawer
  for (const btn of presetBtns) {
    btn.addEventListener("click", async () => {
      const targetMode = btn.getAttribute("data-sec-mode");
      if (!targetMode) return;
      let pin = "";
      if (targetMode === "DISARMED" && currentSecurity && currentSecurity.pin_enabled) {
        pin = window.prompt("Enter Security PIN to disarm:") || "";
      }
      const resp = await fetch("/api/security/mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: targetMode, pin }),
      });
      if (resp.status === 403) {
        const err = await resp.json().catch(() => ({}));
        alert(err.detail || "PIN required or incorrect.");
      } else if (resp.ok) {
        const data = await resp.json();
        if (data.status) {
          renderSecurity(data.status.security);
          renderZones(data.status.zones);
          renderSiren(data.status.siren);
        }
      }
    });
  }

  toggleSettingsBtn.addEventListener("click", () => {
    settingsDrawer.classList.toggle("hidden");
  });
  closeSettingsBtn.addEventListener("click", () => {
    settingsDrawer.classList.add("hidden");
  });

  securityConfigForm.addEventListener("submit", async (evt) => {
    evt.preventDefault();
    secSaveFeedback.textContent = "Saving…";
    const payload = {
      exit_delay_seconds: parseInt(secExitDelay.value, 10) || 0,
      entry_delay_seconds: parseInt(secEntryDelay.value, 10) || 0,
      schedule_enabled: secSchedEnabled.checked,
      schedule_arm_time: secSchedArm.value || "23:00",
      schedule_disarm_time: secSchedDisarm.value || "07:00",
      schedule_mode: secSchedMode.value || "NIGHT",
    };
    if (secPinInput.value.trim() !== "") {
      payload.pin_code = secPinInput.value.trim();
      if (secCurrentPinInput && secCurrentPinInput.value.trim() !== "") {
        payload.current_pin = secCurrentPinInput.value.trim();
      }
    }
    const resp = await fetch("/api/security/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (resp.ok) {
      renderSecurity(await resp.json());
      secPinInput.value = "";
      if (secCurrentPinInput) secCurrentPinInput.value = "";
      secSaveFeedback.textContent = "Saved!";
      setTimeout(() => { secSaveFeedback.textContent = ""; }, 2000);
    } else {
      const err = await resp.json().catch(() => ({}));
      secSaveFeedback.textContent = err.detail || "Save failed";
    }
  });

  notifierConfigForm.addEventListener("submit", async (evt) => {
    evt.preventDefault();
    notifFeedback.textContent = "Saving…";
    const wantsWav = notifAttachWav.checked;
    let confirmedWav = false;
    if (wantsWav) {
      confirmedWav = window.confirm(
        "Confirm sending recorded WAV audio clips outbound to your configured Telegram/Discord destination?"
      );
      if (!confirmedWav) {
        notifAttachWav.checked = false;
        notifFeedback.textContent = "Cancelled WAV attachment.";
        return;
      }
    }
    const resp = await fetch("/api/notifications/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        enabled: notifEnabled.checked,
        ntfy_url: notifNtfy.value.trim(),
        telegram_bot_token: notifTgToken.value.trim(),
        telegram_chat_id: notifTgChat.value.trim(),
        discord_webhook_url: notifDiscord.value.trim(),
        attach_wav: wantsWav,
        confirm_attach_wav: confirmedWav,
      }),
    });
    if (resp.ok) {
      renderNotifier(await resp.json());
      notifFeedback.textContent = "Saved!";
      setTimeout(() => { notifFeedback.textContent = ""; }, 2000);
    } else {
      const err = await resp.json().catch(() => ({}));
      notifFeedback.textContent = err.detail || "Invalid notification settings";
    }
  });

  testNotifBtn.addEventListener("click", async () => {
    testNotifBtn.disabled = true;
    notifFeedback.textContent = "Sending…";
    try {
      const resp = await fetch("/api/notifications/test", { method: "POST" });
      if (resp.ok) {
        const data = await resp.json();
        renderNotifier(data.notifier);
        notifFeedback.textContent = data.message || (data.ok ? "Sent!" : "Failed");
      }
    } finally {
      testNotifBtn.disabled = false;
    }
  });

  // One-click "Ignore Similar" on Alert Log + Delete Learned Ignore chips
  alertsList.addEventListener("click", async (evt) => {
    const btn = evt.target.closest("[data-ignore-event]");
    if (!btn) return;
    const eventId = btn.getAttribute("data-ignore-event");
    const label = btn.getAttribute("data-ignore-label") || "Custom ignored sound";
    if (!eventId) return;
    btn.disabled = true;
    btn.textContent = "Learning…";
    try {
      const resp = await fetch("/api/smart-filter/ignore-sound", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ event_id: eventId, label }),
      });
      if (resp.ok) {
        const data = await resp.json();
        renderSmartFilter(data.smart_filter);
        btn.textContent = "Learned ✓";
      } else {
        btn.textContent = "Expired";
      }
    } catch (_) {
      btn.disabled = false;
      btn.textContent = "Ignore Similar";
    }
  });

  sfLearnedList.addEventListener("click", async (evt) => {
    const delBtn = evt.target.closest("[data-del-ignored]");
    if (!delBtn) return;
    const id = delBtn.getAttribute("data-del-ignored");
    if (!id) return;
    const resp = await fetch(`/api/smart-filter/ignored-sounds/${encodeURIComponent(id)}`, {
      method: "DELETE",
    });
    if (resp.ok) {
      const data = await resp.json();
      renderSmartFilter(data.smart_filter);
    }
  });

  function connectWebSocket() {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${window.location.host}/ws`;
    setWsBadge("connecting", "CONNECTING");

    ws = new WebSocket(url);

    ws.onopen = () => {
      reconnectDelayMs = 1000;
      setWsBadge("live", "LIVE • 20 Hz");
    };

    ws.onmessage = (event) => {
      let msg;
      try {
        msg = JSON.parse(event.data);
      } catch (_) {
        return;
      }

      if (msg.type === "init") {
        updateStatusHeader(msg.status);
        renderZones(msg.status && msg.status.zones);
        renderSiren(msg.status && msg.status.siren);
        renderSmartFilter(msg.status && msg.status.smart_filter);
        renderSecurity(msg.status && msg.status.security);
        renderNotifier(msg.status && msg.status.notifier);
        settingsHydrated = true;
        recordings = msg.recordings || [];
        alerts = msg.alerts || [];
        renderRecordings();
        renderAlerts();
      } else if (msg.type === "telemetry") {
        updateStatusHeader(msg);
        renderZones(msg.zones);
        renderSiren(msg.siren);
        renderSmartFilter(msg.smart_filter);
        renderSecurity(msg.security);
        renderNotifier(msg.notifier);
      } else if (msg.type === "zones_updated") {
        renderZones(msg.zones);
      } else if (msg.type === "siren_updated") {
        renderSiren(msg.siren);
      } else if (msg.type === "smart_filter_updated") {
        renderSmartFilter(msg.smart_filter);
      } else if (msg.type === "notifier_updated") {
        renderNotifier(msg.notifier);
      } else if (msg.type === "status") {
        updateStatusHeader(msg);
        renderZones(msg.zones);
        renderSiren(msg.siren);
        renderSmartFilter(msg.smart_filter);
        renderSecurity(msg.security);
        renderNotifier(msg.notifier);
      } else if (msg.type === "alert" || msg.type === "ignored") {
        alerts.unshift(msg);
        if (alerts.length > 100) alerts.pop();
        renderAlerts();
      } else if (msg.type === "clip_saved" && msg.recording) {
        recordings = [msg.recording, ...recordings.filter((r) => r.filename !== msg.recording.filename)];
        alerts.unshift({
          type: "saved",
          zone_slug: msg.recording.zone_slug,
          zone_name: msg.recording.zone_name,
          input_number: msg.recording.zone_slug === "zone2" ? 2 : 1,
          timestamp: msg.recording.timestamp,
          filename: msg.recording.filename,
          duration_seconds: msg.recording.duration_seconds,
          peak_db: msg.recording.peak_db,
        });
        if (alerts.length > 100) alerts.pop();
        renderRecordings();
        renderAlerts();
      } else if (msg.type === "clip_deleted") {
        recordings = recordings.filter((r) => r.filename !== msg.filename);
        renderRecordings();
      }
    };

    ws.onclose = () => {
      setWsBadge("offline", "RECONNECTING");
      setTimeout(connectWebSocket, reconnectDelayMs);
      reconnectDelayMs = Math.min(5000, reconnectDelayMs * 1.5);
    };

    ws.onerror = () => {
      ws.close();
    };
  }

  connectWebSocket();
})();

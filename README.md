# Audio Security Monitor

A **100% local, offline, AI-powered multi-zone audio security system** written in Python + FastAPI. Works with multi-channel USB audio interfaces (Focusrite Scarlett, Behringer UMC, etc.), multiple cheap USB mics/sound cards, piezo contact sensors on doors/windows, and spare smartphones streaming over Wi-Fi.

## Highlights

- **Multi-Zone & Multi-Device Capture:** Monitor 1, 2, 5, or 16+ channels across a single multi-channel interface or multiple simultaneous audio devices (auto-aligns per-device sample rates on Windows WASAPI and Linux PipeWire/JACK/ALSA).
- **Hybrid Smart Audio Intelligence (Zero Cloud):**
  - **2nd-Order Butterworth High-Pass Filter** (`80–500 Hz`, default `200 Hz`) cuts low-frequency street traffic rumble, trucks, and HVAC hum.
  - **Adaptive Ambient Noise Floor (Min SNR)** tracks background noise and dynamically raises the effective threshold when street noise rises.
  - **Offline YAMNet ONNX Classifier** (521 AudioSet classes, ~2 ms CPU inference) distinguishes break-ins (*Glass & Smashing*, *Voices & Shouting*, *Doors/Knocks/Footsteps*) from traffic, engines, sirens, wind, rain, and barking dogs.
  - **One-Click "Ignore Similar" Learning:** Uses YAMNet's 1024-dim acoustic embeddings to learn and suppress custom false alarms (appliances, pets, specific house noises) saved locally in `ignored_sounds.json`.
- **Dedicated Piezo Contact / Vibration Modes:**
  - `Piezo Contact (Instant Touch)`: Triggers on ultra-short Peak impulses + 250 Hz structural rumble cut (bypasses airborne AI for <25 ms response).
  - `Piezo Contact (2-Hit Tamper)`: Requires 2 distinct impacts (`≥ 120 ms` apart) within 2 seconds to ignore random house/window creaks while immediately catching knocks, lock jiggling, or prying.
- **Wireless Phone Mic Node (`/phone`):** Turn any Android or iPhone into a wireless 16 kHz security zone with automatic local HTTPS, a scannable QR code on the dashboard, Screen Wake Lock, and OLED Dim Screen mode.
- **Smarter Deterrence & Feedback Suppression:** Synthesized sweeping siren, warning chime, 2-stage escalation (chime → siren), or custom uploaded 16-bit WAV voice warning/barking dog — with automatic acoustic feedback suppression and cooldown.
- **Security Modes, Delays, Schedules & Push Alerts:**
  - `Away` / `Night` / `Disarm` presets, optional Exit & Entry delays, Disarm PIN, and daily auto-arm schedule — auto-saved to `settings.json`.
  - Push notifications via **`ntfy.sh`**, **Telegram** (with recorded WAV audio attached), and **Discord** (with WAV clip attached).
  - Live **Listen-In** audio streaming per zone + clickable **Waveform** scrubber on recorded pre/post-trigger WAV clips.
  - External sensor webhook (`POST /api/sensors/event`) for ESP32 reed switches, mmWave radar, or Home Assistant.

---

## Quick Start

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/) (or standard `pip`). On Debian/Ubuntu Linux, also install PortAudio (`sudo apt install libportaudio2`).

```powershell
# Install dependencies
uv sync

# Launch the web dashboard (HTTP on :8080 + LAN HTTPS for phones on :8443)
# On first launch, the offline YAMNet ONNX model (~15 MB) is downloaded automatically.
uv run python main.py
```

Open **http://127.0.0.1:8080** in your browser.

### Useful CLI Options

```powershell
# List all PortAudio input devices and see which one is auto-selected
uv run python main.py --list-devices

# Use a specific port or open 5 zones on a multi-channel interface
uv run python main.py --port 8085 --zones 5

# Start with Zone 1 as Room Mic and Zone 2 as a Door Piezo Contact Sensor
uv run python main.py --zone1-mode microphone --zone2-mode contact --zone2-name "Front Door"

# Terminal-only headless CLI mode
uv run python main.py --cli --threshold -35
```

---

## Connecting a Phone as a Wireless Mic

1. Connect your phone to the **same Wi-Fi network** as the PC running Audio Security Monitor.
2. Click **Connect Phone Mic** in the desktop dashboard to display the **QR code** and LAN HTTPS URL (`https://<your-pc-ip>:8443/phone`).
3. Scan the QR code or open the `https://` URL on your phone (Chrome on Android or Safari on iPhone).
4. **Accept the one-time local certificate warning** (generated automatically in `certs/` for your LAN IP):
   - **Android (Chrome):** *Advanced* → *Proceed to `<ip>` (unsafe)*
   - **iPhone (Safari):** *Show Details* → *visit this website* → *Visit Website*
5. Enter a **Zone Name** (e.g., `Hallway Phone`), choose `Room Mic (RMS + AI)` or `Vibration / Contact`, tap **Start Streaming Mic**, and grant microphone permission.
6. Plug the phone into a charger and tap **Dim Screen** to keep the browser awake overnight.

### Windows Firewall Note
If your phone times out loading port `8443`, allow inbound TCP `8443` on your **Private** Wi-Fi network (run PowerShell as Administrator):

```powershell
New-NetFirewallRule -DisplayName "Audio Security Phone HTTPS" -Direction Inbound -Protocol TCP -LocalPort 8443 -Profile Private -Action Allow
```

---

## Using a Piezo Contact Mic on a Door or Window

1. Wire a \$2–\$5 brass piezo contact disc (or acoustic guitar clip-on piezo pickup) to a **¼" TS jack** and plug it into your audio interface.
2. On Focusrite Scarlett interfaces, flip that input's switch to **`INST`** (Hi-Z) and leave `48V` phantom power off.
3. Tape or mount the piezo disc firmly near the door lock/handle (or center of a window pane) with a small strain-relief loop on the cable.
4. In the dashboard, switch that zone's **Sensor** dropdown to **`Piezo Contact (Instant Touch)`** or **`Piezo Contact (2-Hit Tamper)`**, mute the siren, and test knocking/tapping while dialing in the gain and threshold slider.

---

## External Sensor Webhook (ESP32 / Home Assistant)

Send a JSON `POST` to `/api/sensors/event` from any Wi-Fi microcontroller or automation:

```json
POST /api/sensors/event
{
  "sensor": "Front Door Reed",
  "event": "opened",
  "trigger_siren": true
}
```

---

## Running Tests

```powershell
uv run pytest -v
```

## License & Attribution

- Project code is released under the **MIT License** (see [LICENSE](LICENSE)).
- Offline sound classification uses Google's **YAMNet** / **AudioSet** class map (`audio_security/models/`), originally licensed under **Apache-2.0**.

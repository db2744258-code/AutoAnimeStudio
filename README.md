# AutoAnimeStudio — Autonomous Hindi Anime News & Documentary YouTube System

A complete, modular Python automation pipeline built for Indian anime fans (natural Hindi/Hinglish narration via **Gemini 3.8 Flash TTS**, structured planning via **Gemini Helium**, copyright-safe transformed anime visuals, dynamic lip-synced talking anime avatar, dark moody documentary UI, 1280×720 thumbnails, and safe `private`-by-default YouTube uploads).

Works seamlessly on **Windows (`D:\AutoAnimeStudio`)** and Linux/macOS using relative `pathlib` paths.

---

## Folder Structure

```text
AutoAnimeStudio/
├── config.json                # Formats (shorts/documentary), Gemini models/voice, RSS, avatar, quota
├── requirements.txt           # Python dependencies (google-genai >= 3.8.0)
├── .env                       # GEMINI_API_KEY (never commit!)
├── .env.example               # Template for .env
├── style_guide.pdf            # (Optional) Your animation & documentary style reference PDF
├── client_secrets.json        # YouTube OAuth2 Desktop App credentials (never commit!)
├── token.json                 # Auto-created after first YouTube OAuth2 sign-in
├── history.json               # Tracks covered news URLs/titles & daily upload counts
├── automation.log             # Runtime & upload progress log
├── avatar/                    # Transparent PNG sprites: idle.png, talking.png,
│                              #   optional shocked.png, excited.png, blinking.png
├── raw_clips/                 # (Optional) Official trailers/stills + optional bgm.mp3
├── temp_assets/               # Prepared muted cuts, Ken Burns stills, scene audio, overlays
├── generated_videos/          # Final .mp4, voiceover.wav, thumbnail.jpg, metadata .json
├── uploaded_videos/           # Archived bundles after successful YouTube upload
├── utils.py                   # Shared paths, logging, FFmpeg checks, retry & Gemini helpers
├── style_parser.py            # Module 1: style_guide.pdf -> style_config.json
├── news_fetcher.py            # Module 2: RSS (ANN, Crunchyroll, MAL) + fan feedback
├── analytics_fetcher.py       # Module 3: YouTube Data + Analytics -> performance_report.json
├── media_fetcher.py           # Module 4: Copyright-safe 2-4s muted cuts, Ken Burns & credits
├── script_generator.py        # Module 5: Hindi/Hinglish documentary script & choreography
├── voice_generator.py         # Module 6: Scene-by-scene Gemini 3.8 TTS -> voiceover.wav
├── avatar_animator.py         # Module 7: Lip-sync, blinks, bounce & anime transitions overlay
├── thumbnail_generator.py     # Module 8: Crisp 1280x720 (<2MB) documentary thumbnail
├── video_renderer.py          # Module 9: Z-ordered FFmpeg composite + ducked documentary BGM
├── youtube_uploader.py        # Module 10: Resumable upload, thumbnail, archive & history
├── scheduler.py               # Module 11: Periodic polling with daily upload quota cap (5/day)
└── main.py                    # Single-command end-to-end orchestrator
```

---

## 1. Prerequisites & FFmpeg Setup

### Python
Python **3.10+** (tested on 3.12). Create a virtual environment inside `D:\AutoAnimeStudio`:

```powershell
cd D:\AutoAnimeStudio
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### FFmpeg Installation
Check if FFmpeg is already installed:
```powershell
ffmpeg -version
```
If missing:
- **Windows (PowerShell):**
  ```powershell
  winget install Gyan.FFmpeg
  ```
  *(Alternative with Chocolatey: `choco install ffmpeg`)*
  Restart your terminal after installing so `ffmpeg` and `ffprobe` are on `PATH`.
- **Linux (Ubuntu/Debian):**
  ```bash
  sudo apt-get update && sudo apt-get install -y ffmpeg
  ```
- **macOS:**
  ```bash
  brew install ffmpeg
  ```

---

## 2. Credentials & Assets Setup

1. **Gemini API Key (`.env`):**
   Get a key from [Google AI Studio](https://aistudio.google.com/) and place it in `.env`:
   ```env
   GEMINI_API_KEY=your_actual_key_here
   ```

2. **YouTube OAuth2 Credentials (`client_secrets.json`):**
   - Go to [Google Cloud Console](https://console.cloud.google.com/).
   - Enable **YouTube Data API v3** and **YouTube Analytics API**.
   - Create **OAuth 2.0 Client ID** → Application type: **Desktop App**.
   - Download JSON and save it as `D:\AutoAnimeStudio\client_secrets.json`.
   - On first run of `analytics_fetcher.py` or `youtube_uploader.py`, a browser window opens once for sign-in and caches `token.json`.

3. **Talking Anime Avatar (`avatar/`):**
   Place transparent-background PNG cutouts (same canvas size recommended):
   - `idle.png` *(required — mouth closed)*
   - `talking.png` *(required — mouth open)*
   - `shocked.png` *(optional)*
   - `excited.png` *(optional)*
   - `blinking.png` *(optional)*
   > If missing, `avatar_animator.py` auto-generates stylized placeholder sprites so you can test the pipeline immediately.

4. **Optional Assets:**
   - `style_guide.pdf` — your visual/voice/pacing PDF guide.
   - `raw_clips/*.mp4` — official anime trailers (auto-cut into 2–4s muted snippets with crop, vignette, border, and credit watermark).
   - `raw_clips/bgm.mp3` — custom suspenseful background music (otherwise an atmospheric copyright-free documentary drone is auto-synthesized and sidechain-ducked under the narration).

---

## 3. Running AutoAnimeStudio

### Environment Diagnostic
```powershell
python main.py --check-env
```

### Full End-to-End Run (Single Command)
```powershell
python main.py
```

### Useful Flags
```powershell
# Generate a 16:9 deep-dive Documentary instead of vertical Shorts
python main.py --format documentary

# Render locally only (skip YouTube upload)
python main.py --skip-upload

# Dry-run upload validation
python main.py --dry-run

# Resume from a specific stage after editing current_plan.json
python main.py --from-step voice

# Cover a specific anime news article URL
python main.py --news-url "https://www.animenewsnetwork.com/..."

# Force re-parsing style_guide.pdf
python main.py --refresh-style
```

### Autonomous Scheduler (24/7 Polling with Daily Quota Cap)
```powershell
python scheduler.py
```
- Polls every `poll_interval_minutes` (default `90` minutes in `config.json`).
- Enforces `max_uploads_per_day: 5` using `history.json`.
- Test a single scheduled cycle with: `python scheduler.py --once --dry-run`.

---

## 4. Safety & Configuration Notes (`config.json`)

- **`privacy_status` defaults to `"private"`** so every rendered video can be verified for YouTube copyright checks and Hindi voiceover quality before switching to Public or Scheduled in YouTube Studio.
- **Copyright-Safe Anime Jhalak:** Clips from `raw_clips/` are strictly limited to 2–4s, muted (`-an`), slightly cropped, darkened/vignetted, framed with a glowing documentary border, and watermarked with `"Source: Official Trailer"`. No single static visual lingers beyond `max_static_visual_sec` (`4.5s`).
- **Gemini Models (`config.json`):**
  - Script & style parsing: `gemini-helium`
  - Hindi documentary voiceover: `gemini-3.8-flash-tts` (fallback: `gemini-3.8-flash-lite-tts`, default voice: `Charon` — informative documentary tone; other good options: `Orus`, `Fenrir`, `Puck`, `Kore`).

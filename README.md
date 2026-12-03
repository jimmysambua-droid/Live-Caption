# Live Caption

A small, local-first Windows captioning app. It listens to system audio, a microphone, or both together; keeps a transcript on this computer; and can paste the transcript into the active app with a global hotkey. The caption view is a compact, draggable, always-on-top bar with a friendly panda icon.

## Offline and privacy

Speech recognition runs locally. By default, the app uses `base.en` plus an optional `medium.en` sentence correction pass. If the local NeMo-Speech runtime and Nemotron 3.5 streaming model are installed, the app selects that streaming engine by default; Whisper remains available as a fallback. There is no API key, account, telemetry, or network request during normal use. Download the chosen runtime and model once during setup; after that, recognition works offline.

Audio is processed in memory and is not saved. The live transcript is written locally to `%LOCALAPPDATA%\LiveCaption\transcript.jsonl` while the app is open, then deleted when you close the caption window. The paste hotkey copies the accumulated transcript as plain text and sends Ctrl+V to the currently focused app.

## What the MVP does

- Captures Windows output audio through WASAPI loopback, a microphone, or a mixed system-audio + microphone feed.
- Transcribes English (US) speech locally with Whisper or the Nemotron streaming model.
- Shows a revisable live transcript and separates completed sentences onto their own lines.
- Lets you choose global hotkeys to start/stop listening (default: Ctrl+Alt+S) and paste the transcript (default: Ctrl+Alt+V).
- Lets you listen to system audio and microphone input together, mixed into one caption stream.

This MVP is aimed at Windows 10/11. The Whisper fallback uses overlapping 1-second audio windows refreshed about every 0.5 seconds. Nemotron consumes small audio frames continuously, avoiding repeated window transcription. Its local server binds only to `127.0.0.1` and is stopped when the caption app closes. The caption view receives only its recent visible text; the complete transcript is assembled when saved or pasted. Transcript snapshots are saved at most every two seconds while the app is running. Since it is not a certified accessibility product, review the transcript when exact wording matters.

## Develop and run

Requirements: 64-bit Windows and Python 3.11 or 3.13. The Whisper mode needs no Visual Studio or API key. Nemotron mode also needs the NeMo-Speech Windows runtime and a one-time model download.

1. Create and activate a virtual environment:

   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install the app dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. Optional: download a Whisper fallback model while online:

   ```powershell
   python download_model.py
   ```

   This downloads `base.en` into `models/faster-whisper-base.en`. To add its sentence correction pass, also run `python download_model.py --model medium.en`. The fallback stays available in Settings if the streaming runtime is not installed.

4. Install the local streaming engine and model while online. In PowerShell, install the CPU runtime and download Nemotron:

   ```powershell
   iex "& {$(irm https://github.com/NVIDIA/NeMo-Speech.cpp/raw/main/scripts/install.ps1)} -Backend cpu"
   nemo-speech pull nemotron-3.5
   ```

   Then reopen PowerShell, update the app's Python packages, and restart Live Caption:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   python main.py
   ```

   When the runtime and model are found, the app defaults to `Nemotron 3.5 · streaming`. Otherwise it keeps using the installed Whisper model. The runtime downloads its model to `%LOCALAPPDATA%\NeMoSpeech\models`; after setup the app passes that local model file to the local CPU server and needs no network access.

5. Start the app:

   ```powershell
   python main.py
   ```

The Whisper backend deliberately loads models from local folders only. Nemotron is also started from its local cached GGUF path; if it is missing, the app keeps using Whisper instead of attempting a download.

## Build the Windows installer

With the app dependencies and both `base.en` and `medium.en` models installed, build the app folder, ZIP archive, and Windows installer:

```powershell
.\build_product.ps1
```

The installer is `dist\PandaLiveCaptionSetup.exe`; the portable folder and ZIP are also saved in `dist`. The installer places the program under `%LOCALAPPDATA%\Programs\PandaLiveCaption`, installs both offline Whisper models with the app, adds Start Menu and Desktop shortcuts, and registers an uninstaller. The shortcuts launch the installed EXE from its app folder, so its bundled files and models are found correctly. Python is not needed on the target PC. The build requires PyInstaller and the Inno Setup 6 command-line compiler; the first build installs PyInstaller in the project's virtual environment.

## Notes

- Use the gear button to choose system audio, microphone, or both together.
- When Nemotron is installed, the app selects its streaming mode by default unless you explicitly selected another model in Settings. Otherwise it uses `base.en` when available.
- Drag the caption bar by its header; resize it from the bottom-right corner.
- The start/stop hotkey toggles listening from anywhere. The paste hotkey copies all saved transcript text, then pastes it into the active text field after you release the shortcut keys. Set each shortcut to one that does not conflict with another app.
- If Windows has no microphone permission enabled for desktop apps, allow microphone access in Windows Privacy settings.
- Model size and CPU speed affect responsiveness. The app uses CPU `int8` inference so it can run without an NVIDIA GPU.

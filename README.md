# Wordsmith

Wordsmith is a desktop subtitle finder and verifier for movies and TV series. It scans a folder, checks existing subtitle tracks and loose subtitle files, searches configured providers, aligns and verifies candidates, and can generate a fallback `.srt` from the video's audio with Whisper.

## What it can do

- Scan movies and episodes recursively.
- Read video tracks and duration with FFprobe.
- Check existing internal and external subtitles.
- Search SubDL, Subliminal providers, and the OpenSubtitles legacy API.
- Rank and download the best matching candidate.
- Align subtitles with `ffsubsync`.
- Verify dialogue timing and text using Whisper.
- Re-time badly aligned sections and rescue useful candidates.
- Detect ad and website lines in subtitle files.
- Generate a `.srt` when no usable online subtitle is available.
- Cache checks and transcripts, then re-use them on later scans.
- Show in the header whether a Whisper model is currently loaded in memory.

## Requirements

- Python 3.11 or newer
- `ffmpeg` and `ffprobe` available on `PATH`
- Internet access for online subtitle providers

Whisper can run on CPU. NVIDIA CUDA 12 is recommended for faster verification and transcription; CPU mode is available in Settings.

Wordsmith supports Windows, macOS, and Linux. The included `start subfetch.bat` launcher is Windows-only; on macOS and Linux, start it from a terminal with `python -m subfetch`.

### Windows

Install FFmpeg with:
```powershell
winget install --id Gyan.FFmpeg -e
```

Open a new terminal after installation, then confirm:
```powershell
ffmpeg -version
ffprobe -version
```

### macOS

Install FFmpeg with Homebrew:
```sh
brew install ffmpeg python@3.11
```

Use `python3.11` instead of `python` in the setup commands below if it is not your active Python command.

### Linux

Install Python 3.11+ and FFmpeg with your distribution's package manager. For Debian/Ubuntu:
```sh
sudo apt update
sudo apt install python3 python3-venv ffmpeg
```

## First setup

### Windows PowerShell

From a terminal in the project folder:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, enable it for the current user and retry:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

For an NVIDIA GPU, install the optional CUDA 12 packages listed in `requirements.txt`:
```powershell
pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12>=9.28.1.4,<10"
```

### macOS and Linux

From a terminal in the project folder:
```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

NVIDIA GPU acceleration is mainly relevant on Windows and Linux. macOS users can run Whisper in CPU mode.

## Launch

Activate the virtual environment, then run:
```sh
python -m subfetch
```

On Windows, the same command is available through `start subfetch.bat`.

On first launch, Wordsmith creates a TOML configuration file:

- Windows: `%USERPROFILE%\.subfetch\config.toml`
- macOS and Linux: `~/.subfetch/config.toml`

## Settings

Choose **Settings** to configure:

- up to two folders to remember (shown in the header dropdown), languages, and recursive scanning;
- internal and existing subtitle behavior;
- whether Whisper-generated subtitles are trusted as satisfying a language (on by default);
- subtitle providers and credentials;
- ffsubsync and Whisper options;
- verification and ad/link detection.

API keys and passwords are stored in plain text in that local config file. Environment variables can override provider secrets without saving them:

```text
SUBDL_API_KEY
OPENSUBTITLES_USERNAME
OPENSUBTITLES_PASSWORD
OPENSUBTITLES_API_KEY
```

## Basic use

1. Enter or browse to a folder containing movies or episodes, or pick one of the remembered folders from the dropdown next to it.
2. Set the languages in the header, for example `en, nl`.
3. Press **Scan**.
4. Review items marked Missing, Needs attention, or OK.
5. Select an item and press **Run** to fetch, align, verify, or fix its subtitles.
6. Open the log or removed-subtitle folder from the interface if a result needs investigation.

The dropdown lists the folders saved under **Settings → General → Switcher folders** and always ends with **Browse for another folder…**, so a one-off folder can be used without changing what is remembered. The folder currently in use is remembered automatically the first time, and a folder you browsed to is listed too while it stays active.

The app leaves removed subtitle files in a `removed` folder inside the scanned folder by default. It moves bad or replaced files rather than deleting them.

## Provider notes

- SubDL needs an API key.
- Subliminal providers can be enabled individually.
- OpenSubtitles.com can be used through Subliminal with a username, password, and optional API key.
- The OpenSubtitles legacy source is available anonymously and is rate-limited.
- Provider availability varies by region and provider status.

Use **Test providers** in Settings to check the configured providers.

## Running tests

The logic suite mocks Whisper, ffmpeg/ffprobe, and network-sensitive behavior:

```powershell
python -m unittest discover -s tests -v
```

import io
import os
import shutil
import struct
import zipfile
from pathlib import Path

from .errors import SubfetchError
from .parsing import episode_of

VIDEO_EXTS = {".mkv", ".mp4", ".avi", ".m4v", ".mov", ".wmv", ".webm", ".ts"}
from .subs import TEXT_EXTS as SUB_EXTS  # noqa: E402


def find_videos(folder, recursive, skip_folder="removed"):
    folder = Path(folder)
    it = folder.rglob("*") if recursive else folder.iterdir()
    files = [p for p in it if p.suffix.lower() in VIDEO_EXTS and p.is_file()
             and skip_folder not in p.relative_to(folder).parts[:-1]]
    return sorted(files, key=lambda p: str(p).lower())


def opensubtitles_hash(path):
    """Classic OpenSubtitles moviehash (size + first/last 64 KiB). Reads only 128 KiB."""
    chunk = 65536
    size = os.path.getsize(path)
    if size < chunk * 2:
        return None
    h = size
    with open(path, "rb") as f:
        for pos in (0, max(0, size - chunk)):
            f.seek(pos)
            buf = f.read(chunk)
            for (v,) in struct.iter_unpack("<Q", buf):
                h = (h + v) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def unpack_subtitle(data, media=None):
    """Raw download (zip or plain subtitle) -> (content bytes, extension)."""
    head = data[:300].lstrip().lower()
    if head.startswith((b"<!doctype", b"<html", b"<?xml", b"{")):
        raise SubfetchError("Got a web page / error instead of a subtitle file.")
    if zipfile.is_zipfile(io.BytesIO(data)):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            entries = [i for i in z.infolist()
                       if not i.is_dir() and Path(i.filename).suffix.lower() in SUB_EXTS]
            if not entries:
                raise SubfetchError("The zip contained no subtitle file.")
            chosen = None
            if media is not None and media.kind == "episode":
                want = (media.season, media.episode)
                same = [i for i in entries if episode_of(i.filename) == want]
                if same:
                    chosen = max(same, key=lambda i: i.file_size)
            entry = chosen or max(entries, key=lambda i: i.file_size)
            return z.read(entry), Path(entry.filename).suffix.lower()
    return data, ".srt"


def final_path(video_path, language, ext):
    return video_path.with_name(f"{video_path.stem}.{language.lower()}{ext}")


def generated_path(video_path, language):
    """Where a Whisper-generated subtitle goes: Movie.en.whisper.srt (players read it as English; subfetch
    knows it is only a fallback and replaces it when a real subtitle turns up)."""
    return video_path.with_name(f"{video_path.stem}.{language.lower()}.whisper.srt")


def quarantine(path, root=None, folder="removed"):
    """Move a file to <root>/<folder>/<same relative path>. Never deletes; never overwrites."""
    path = Path(path)
    if not path.exists():
        return None
    root = Path(root) if root else path.parent
    try:
        rel = path.relative_to(root)
    except ValueError:
        root, rel = path.parent, Path(path.name)
    dest, i = root / folder / rel, 2
    dest.parent.mkdir(parents=True, exist_ok=True)
    while dest.exists():
        dest = (root / folder / rel).with_name(f"{rel.name}.{i}")
        i += 1
    shutil.move(str(path), str(dest))
    return dest


def save_subtitle_bytes(data, video_path, language, media=None, root=None, folder="removed"):
    """Unzip if needed and save as '<video>.<lang>.<ext>' (no sync). An existing file is moved
    to the removed folder first. Returns the path."""
    content, ext = unpack_subtitle(data, media)
    out = final_path(video_path, language, ext)
    quarantine(out, root, folder)
    out.write_bytes(content)
    return out

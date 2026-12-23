from core.config import AUDIO_DIR
import json
import re
import subprocess
from pathlib import Path
from yt_dlp import YoutubeDL
from imageio_ffmpeg import get_ffmpeg_exe

OPTS = {"quiet": True, "skip_download": True, "socket_timeout": 60, "extractor_retries": 3}


def list_videos(url: str):
    """List of videos in a YouTube playlist or single video."""
    with YoutubeDL({**OPTS, "extract_flat": "in_playlist"}) as ydl:  # read ids and titles without opening each video
        info = ydl.extract_info(url, download=False)
    entries = info.get("entries") or [info]  # single video has no entries
    return [
        {
            "id": entry["id"],
            "title": entry["title"],
            "url": f"https://www.youtube.com/watch?v={entry['id']}",
        }
        for entry in entries
        if entry and entry.get("title") not in ["[Private video]", "[Deleted video]"]
    ]


def get_video(url):
    """Get information and captions of a video."""
    with YoutubeDL(OPTS) as ydl:
        info = ydl.extract_info(url, download=False)
        track = find_track(info.get("subtitles", {}), ["en", "en-US", "en-GB"]) \
            or find_track(info.get("automatic_captions", {}), ["en-orig", "en"])
        captions = parse_captions(json.loads(ydl.urlopen(track).read())) if track else None
    return {
        "id": info["id"],
        "title": info["title"],
        "url": f"https://www.youtube.com/watch?v={info['id']}",
        "captions": captions,
        "description": info.get("description") or "",
        "chapters": info.get("chapters") or [],
    }


def find_track(tracks, languages):
    """Find the first json3 track that matches the given languages."""
    for lang in languages:
        for fmt in tracks.get(lang, []):
            if fmt["ext"] == "json3":
                return fmt["url"]
    return None


def parse_captions(captions):
    """json3 captions dict -> [{start, end, text}]."""
    parsed_captions = []
    for ev in captions.get("events", []):
        text = "".join(seg.get("utf8", "") for seg in ev.get("segs", []))
        text = re.sub(r"\[.*?\]", "", text).replace("\n", " ").strip()  # remove [Music] etc.
        if text:
            start_time = round(ev["tStartMs"] / 1000, 2)
            end_time = round(start_time + ev.get("dDurationMs", 0) / 1000, 2)
            parsed_captions.append({"start": start_time, "end": end_time, "text": text})
    return parsed_captions


def download_audio(url):
    """Download audio and convert to 16 kHz mono wav."""
    opts = {"quiet": True, "format": "bestaudio", "outtmpl": str(AUDIO_DIR / "%(id)s.%(ext)s")}
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        src = ydl.prepare_filename(info)
    wav = AUDIO_DIR / f"{info['id']}.wav"
    subprocess.run([get_ffmpeg_exe(), "-y", "-i", src, "-ar", "16000", "-ac", "1", str(wav)],
                   check=True, capture_output=True)
    Path(src).unlink()  # delete original download
    return wav


if __name__ == "__main__":
    videos = list_videos("https://youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi&si=lr9c7Zk9CgnVrZU5")
    print(len(videos), "videos:", videos[:2])

    v = get_video(videos[0]["url"])
    print("\n", v["title"], "| chapters:", len(v["chapters"]))
    print("\n", v["captions"][:3] if v["captions"] else "NO CAPTIONS")

    print("\n", list_videos("https://youtube.com/watch?v=dQw4w9WgXcQ"))
    print("\n", download_audio("https://youtu.be/wjZofJX0v4M?si=4Y9n09v6JtYEito0"))
"""
data_loader.py — Extracting or transcribing YouTube videos.
Saving both the transcript and metadata into data/raw/.
"""

import os
import json
import tempfile
import subprocess
from datetime import datetime

from langchain_community.document_loaders import YoutubeLoader
from faster_whisper import WhisperModel

from config.config import RAW_DIR, PROCESSED_DIR

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)


# Helper: get YouTube title via yt-dlp

def fetch_title_with_ytdlp(url: str) -> str | None:
    """
    Use yt-dlp to fetch the official YouTube title.
    Returns the title string or None on failure.
    """
    try:
        result = subprocess.run(
            ["yt-dlp", "--get-title", url],
            capture_output=True,
            text=True,
            check=True,
        )
        title = result.stdout.strip().splitlines()[0]
        return title or None
    except Exception as e:
        print(f"⚠️ Could not fetch title with yt-dlp: {e}")
        return None


def load_youtube_video(url: str, save: bool = True):
    """
    Load transcript + metadata.
    Always return: (transcript_text, metadata_dict)
    """

    # extract pure video id
    video_id = url.split("v=")[-1].split("&")[0]

    # Try OFFICIAL YouTube transcript via YoutubeLoader
    
    transcript = None
    yt_title = None
    yt_channel = None
    yt_date = None
    yt_description = ""

    try:
        loader = YoutubeLoader.from_youtube_url(url, add_video_info=True)
        docs = loader.load()

        transcript = "\n".join([d.page_content for d in docs])
        metadata = docs[0].metadata

        print("✅ Transcript successfully loaded from YouTube.")

        # These are the REAL keys YoutubeLoader uses
        yt_title = metadata.get("title")
        yt_channel = metadata.get("author")
        yt_date = metadata.get("publish_date")
        yt_description = metadata.get("description", "")

    except Exception as e:
        print(f"⚠️ No transcript via YoutubeLoader. Reason: {e}")

    # Fallback → Whisper transcription if no transcript

    if not transcript:
        transcript = transcribe_with_whisper(url)

    # 3) Make sure we have a proper title
    #    - prefer YoutubeLoader title
    #    - otherwise ask yt-dlp directly

    if not yt_title or yt_title.strip() == "":
        dl_title = fetch_title_with_ytdlp(url)
        if dl_title:
            yt_title = dl_title
        else:
            yt_title = "Unknown Title"

    # sensible defaults for everything else
    if not yt_channel:
        yt_channel = "Unknown Channel"
    if not yt_date:
        yt_date = str(datetime.now())
    if yt_description is None:
        yt_description = ""

    # 4) Save transcript + metadata locally

    meta_out = {
        "video_id": video_id,
        "video_url": url,
        "title": yt_title,
        "channel": yt_channel,
        "publish_date": str(yt_date),
        "description": yt_description,
    }

    if save:
        transcript_path = os.path.join(RAW_DIR, f"{video_id}.txt")
        with open(transcript_path, "w", encoding="utf-8") as f:
            f.write(transcript)

        meta_out["transcript_path"] = transcript_path

        meta_path = os.path.join(RAW_DIR, f"{video_id}_meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta_out, f, indent=4)

        print(f"💾 Saved transcript: {transcript_path}")
        print(f"💾 Saved metadata:  {meta_path}")

    return transcript, meta_out


def transcribe_with_whisper(url: str, model_size: str = "base") -> str:
    """
    Download audio and transcribe with Faster-Whisper.
    """
    model = WhisperModel(model_size)

    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = os.path.join(tmpdir, "audio.mp3")

        subprocess.run(
            [
                "yt-dlp",
                "-x",
                "--audio-format",
                "mp3",
                "-o",
                audio_path,
                url,
            ],
            check=True,
        )

        print("🎧 Audio downloaded, running Faster-Whisper transcription...")

        segments, info = model.transcribe(audio_path)
        text = " ".join(seg.text for seg in segments)
        return text

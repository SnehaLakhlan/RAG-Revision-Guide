from core.config import TRANSCRIPTS_DIR
import json
import time
import re
from pathlib import Path
from core.youtube import list_videos, get_video, download_audio
from core.transcriber import transcribe
from core.chunker import make_chunks
from core.pdf import load_pdf
from core.vector_store import save
from core.guides import load_guides, make_guide_id , set_video_status, save_guides
from langchain_core.documents import Document


DONE = ("captions", "transcribed")

def store_video(guide_id, video, chunks, status):
    """Add video details to each chunk and save in the DB"""
    for chunk in chunks:
        chunk.metadata.update(type = status, title = video['title'], url = video['url'])
    save(guide_id, video['id'], chunks)


def placeholder_chunks(video):
    """Make chunks searchable from title, description and chapters when captions are not available"""
    description = re.sub(r"http\S+", "", video['description'])  # drop links
    description = re.sub(r"\s+", " ", description)[:1000]  # newlines and extra spaces -> one space
    chunks = [Document(page_content = f"{video['title']}. {description}",
                        metadata = {'start':0, 'end': 0})]

    for chapter in video['chapters']:
        chunks.append(Document(page_content = f"{video['title']} - {chapter['title']}",
        metadata = {"start": chapter['start_time'], "end": chapter['end_time']}))
    return chunks


def ingest_video(guide_id, video_url):
    """One video -> chunks in the DB. YouTube captions if they exist, else Parakeet."""
    video = get_video(video_url)
    if video['captions']:
        store_video(guide_id, video, make_chunks(video['captions']), "captions")
        return "captions"
    store_video(guide_id, video, make_chunks(get_transcript(video)), "transcribed")
    return "transcribed"


def get_transcript(video):
    """Transcribe a video with Parakeet and return its segments (cached)"""
    cache_file = TRANSCRIPTS_DIR / f"{video['id']}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text()) # Reuse already trnascrived videos
    wav = download_audio(video["url"])
    segments = transcribe(wav)
    wav.unlink()
    cache_file.write_text(json.dumps(segments))
    return segments


def ingest_guide(name, url, pdf_path = None, log = print):
    """stores guides from playlist or pdf"""
    guide_id = make_guide_id(name)
    guides = load_guides()
    old = guides.get(guide_id, {})
    old_status = {v["id"]: v["status"] for v in old.get("videos", [])}  # from last time
    videos = [{**v, "status": old_status.get(v["id"], "pending")} for v in list_videos(url)]

    guides[guide_id] = {"name": name, "url": url, "videos": videos,
                        "pdf": str(pdf_path) if pdf_path else old.get("pdf")}
    save_guides(guides)  # save the list first -> the app can show it, a crash keeps progress

    for i, video in enumerate(videos, start=1):
        if video["status"] in DONE:
            log(f"[{i}/{len(videos)}] already stored: {video['title']}")
            continue
        try:
            status = ingest_video(guide_id, video["url"])
        except Exception as error:  # one bad video should not stop the playlist
            status = "failed"
            log(f"    error: {error}")
        set_video_status(guide_id, video["id"], status)
        log(f"[{i}/{len(videos)}] {status}: {video['title']}")
        time.sleep(1)

    if pdf_path:
        pdf_chunks = load_pdf(pdf_path)
        for chunk in pdf_chunks:
            chunk.metadata.update(type = "pdf", title = Path(pdf_path).stem)
        save(guide_id, "pdf", pdf_chunks)
        log(f"PDF: {len(pdf_chunks)} chunks")
    return guide_id


if __name__ == "__main__":
    from core.config import DATA_DIR
    from core.vector_store import search

    playlist = "https://youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi&si=wMWetYvh3J2cgKNf"
    guide_id = ingest_guide("3B1B NN", playlist, DATA_DIR / "attention.pdf")

    video = get_video(load_guides()[guide_id]["videos"][0]["url"])
    print("\nPlaceholder test:", placeholder_chunks(video)[:3])

    for result in search("what is backpropagation?", guide_id, k=3):
        print(f"  {result.metadata['distance']} | {result.metadata['type']} | {result.metadata['start']} | {result.metadata['title'][:40]}")

    first = load_guides()[guide_id]["videos"][0]
    segments = get_transcript(first)
    print("\nTranscript segments:", len(segments))
    print("Cached:", (TRANSCRIPTS_DIR / f"{first['id']}.json").exists())
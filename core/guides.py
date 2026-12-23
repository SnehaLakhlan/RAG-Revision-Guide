from core.config import DATA_DIR
import json
import re
from core.vector_store import delete

GUIDES_FILE = DATA_DIR/"guides.json"

def load_guides():
    """Read all guides from guides.json"""
    if not GUIDES_FILE.exists():
        return {}
    return json.loads(GUIDES_FILE.read_text(encoding="utf-8"))


def save_guides(guides):
    """Write all guides to guides.json"""
    GUIDES_FILE.write_text(json.dumps(guides, indent= 2), encoding= "utf-8")


def make_guide_id(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def set_video_status(guide_id, video_id, status):
    """Update one video's status: captions/ placeholder / transcribed / failed"""
    guides = load_guides()
    for video in guides[guide_id]["videos"]:
        if video["id"] == video_id:
            video['status'] = status
    save_guides(guides)

def delete_guides(guide_id):
    """Remove a guide: its chunks from the vector DB and its entry from guides.json"""
    delete(guide_id)
    guides = load_guides()
    guides.pop(guide_id, None)
    save_guides(guides)



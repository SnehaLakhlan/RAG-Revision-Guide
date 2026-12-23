from langchain_core.documents import Document

def count_words(segments):
    """Count the total number of works in a lst of segements"""
    return sum(len(segment["text"].split()) for segment in segments)


def build_chunk(segments):
    """Join segments into a single Langchain Document with start, end in metadata"""
    return Document(
        page_content= " ".join(segment['text'] for segment in segments),
        metadata = {"start": segments[0]['start'], 'end': segments[-1]['end']},
    )


def get_tail(segments, n_words):
    """Return the last n_words of segments, preserving segment boundaries."""
    out = []
    for segment in reversed(segments):
        if count_words(out) >= n_words:
            break
        out.insert(0, segment)
    return out

def make_chunks(segments: list[dict], max_words: int = 150, overlap_words: int = 20):
    """Split segments into chunks of max_words, with overlap_words between chunks."""
    chunks = []
    current = []
    new = 0

    for segment in segments:
        current.append(segment)
        new += 1
        if count_words(current) >= max_words:
            chunks.append(build_chunk(current))
            current = get_tail(current, overlap_words)
            new = 0
    if new:
        chunks.append(build_chunk(current))

    return chunks

if __name__ == "__main__":
    from core.youtube import get_video

    segments = get_video("https://www.youtube.com/watch?v=aircAruvnKk")["captions"]
    chunks = make_chunks(segments)

    print(f"\n{len(segments)} segments: {len(chunks)} chunks")
    print("Words per chunk:", [len(c.page_content.split()) for c in chunks])
    print("\nFirst chunk:", chunks[0])
    print("\nSecond chunk:", chunks[1])

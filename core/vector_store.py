from core.config import DB_DIR, EMBED_MODEL, DEVICE
from functools import cache
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

@cache
def get_model():
    """Load BGE as a Langchain embedding model"""
    return HuggingFaceEmbeddings(
        model_name = EMBED_MODEL,
        model_kwargs = {"device": None if DEVICE == "auto" else DEVICE},
        encode_kwargs = {'normalize_embeddings': True},
        query_encode_kwargs = {'prompt': QUERY_PREFIX, 'normalize_embeddings': True}
    )

@cache
def get_store():
    """Get or create the Langchain ChromaDB collection for storing chunks, (saved in vector_db/)"""
    return Chroma(
        collection_name= "chunks",
        embedding_function= get_model(),
        persist_directory= str(DB_DIR),
    )


def embed_text(texts):
    """Embed a list of texts using the SentenceTransformer model."""
    model = get_model()
    return model.encode(texts, normalize_embeddings=True).tolist() ,

def delete(guide, source_id=None):
    """Delete a whole guide, or one video/pdf inside it."""
    if source_id is None:
        where = {"guide": guide}
    else:
        where = {"$and": [{"guide": guide}, {"source_id": source_id}]}  # both must match
    get_store().delete(where=where)


def save(guide, source_id, chunks):
    """Replace all chunks of one video/pdf in a guide."""
    delete(guide, source_id)  # remove old version -> no duplicates
    if not chunks:
        return
    for chunk in chunks:
        chunk.metadata.update(guide = guide, source_id = source_id)
    get_store().add_documents(
        chunks, 
        ids = [f"{guide}: {source_id} : {i}" for i in range(len(chunks))]
    )

def search(query, guide, k = 6):
    """search for relevant chunks in a guide"""
    results = get_store().similarity_search_with_score(query, k=k, filter = {'guide': guide})
    for doc, score in results:
        doc.metadata['distance'] = round(score, 3)
    return [doc for doc, score in results]

def get_retriever(guide, k =6, source_id = None):
    """Langchain retriever for one guide, or one video/pdf inside it"""
    if source_id is None:
        search_filter = {"guide": guide}
    else:
        search_filter = {"$and": [{"guide": guide}, {"source_id": source_id}]} 
    return get_store().as_retriever(search_kwargs = {"k": k, "filter": search_filter})

def get_source_docs(guide, source_id):
    """All chunks of one video/pdf in a guide, in time (or page) order."""
    result = get_store().get(where = {"$and": [{"guide": guide}, {"source_id": source_id}]})  # no search, just fetch
    docs = [Document(page_content = text, metadata = meta)
            for text, meta in zip(result["documents"], result["metadatas"])]
    return sorted(docs, key = lambda doc: doc.metadata["start"])  # Chroma doesn't keep order, sort by time

if __name__ == "__main__":
    from core.config import DATA_DIR
    from core.youtube import get_video
    from core.chunker import make_chunks
    from core.pdf import load_pdf

    vd = get_video("https://www.youtube.com/watch?v=aircAruvnKk")
    video_chunks = make_chunks(vd['captions'])
    for chunk in video_chunks:
        chunk.metadata.update(type = "video", title = vd["title"], url = vd["url"])
    pdf_chunks = load_pdf(DATA_DIR / "attention.pdf")
    for chunk in pdf_chunks:
        chunk.metadata.update(type = "pdf", title = "Attention Paper")

    save("test", vd["id"], video_chunks)
    save("test", "attention", pdf_chunks)
    print("Device:", get_model()._client.device, "| total chunks:", get_store()._collection.count())

    for q in ["what does a neuron hold?", "what is multi-head attention?"]:
        print("\nQ:", q)
        for r in search(q, "test", k=3):
            print(f"  {r.metadata['distance']} | ... ")

    delete("test", "attention")  # remove only the PDF
    print("\nAfter deleting PDF:", get_store()._collection.count())  # should be 26 (only video left)
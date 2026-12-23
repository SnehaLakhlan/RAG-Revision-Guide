# 📚 RAG Revision Guide

A **quick revision guide** for YouTube lecture courses. When revising, the hard part is often **finding where a topic was explained** across a long playlist and its notes. Ask a question and get a **short, well-framed answer built from the course itself**, with **links to the exact lecture timestamp or PDF page** behind each point.

![Answer with references to lecture timestamps](docs/chat.png)

## Features

- Build a guide from a **YouTube playlist or single video**, with optional **PDF notes**
- Uses **YouTube captions**; videos without captions are **transcribed locally with NVIDIA Parakeet** (GPU, with CPU fallback)
- Every answer has **citations linked to timestamps and pages**
- Chat with the **whole course** or with **one lecture** next to its video
- **Summary** and **key takeaways** for a single lecture
- Handles **follow-up questions** and says when a topic is **not in the course**

| Single-lecture mode | Building a guide |
|---|---|
| ![Single-lecture mode](docs/one-video.png) | ![Building a guide](docs/build.png) |

## How it works

![Architecture](docs/architecture.png)

Built with **LangChain**, **Chroma**, **Groq** (gpt-oss-120b), **yt-dlp** and **Streamlit**.

## Evaluation

Tested on the **CS7015 Deep Learning playlist (156 lectures)** with 10 topic questions and 3 off-topic ones (`eval.py`, `data/eval.json`):

| Check | Result |
|---|---|
| Correct lecture retrieved | **10 / 10** |
| Correct lecture cited | **9 / 10** |
| Off-topic questions declined | **3 / 3** |
| Average response time | **1.4 s** |

This is a small sanity check, not a full benchmark.

## Getting started

Needs **Python 3.11**, a free **[Groq API key](https://console.groq.com)**, and optionally an **NVIDIA GPU**.

```bash
git clone https://github.com/SnehaLakhlan/RAG-Revision-Guide.git
cd RAG-Revision-Guide

conda create -n revguide python=3.11 -y
conda activate revguide
pip install -r requirements.txt

# GPU only: replace the CPU onnxruntime that chromadb installs
pip uninstall -y onnxruntime onnxruntime-gpu && pip install "onnxruntime-gpu[cuda,cudnn]"

cp .env.example .env    # add your GROQ_API_KEY
streamlit run app.py
```

Open **http://localhost:8501** → **Add new guide** → paste a playlist link → **Build guide**.

- **No GPU?** Follow the comments at the top of `requirements.txt`.
- Models (**~3 GB**) download automatically on first run.

## Project structure

```
app.py               Streamlit interface
eval.py              evaluation script
core/
  config.py          paths, models, device
  youtube.py         playlist, captions, audio
  transcriber.py     Parakeet speech-to-text
  chunker.py         timestamped chunks
  pdf.py             PDF chunks and page images
  vector_store.py    embeddings and Chroma
  guides.py          saved guides
  ingest.py          building a guide
  revise.py          retrieval and answers
```

### Limitations

- **English only**
- Answer quality depends on **caption/transcript quality**
- Very large playlists may be **rate-limited by YouTube**; use **Finish building** to resume

### Acknowledgements

Test lectures: [CS7015 Deep Learning](https://www.youtube.com/playlist?list=PLEAYkSg4uSQ1r-2XrJ_GBzzS6I-f8yfRU) by **Prof. Mitesh M. Khapra** (IIT Madras, NPTEL). Speech-to-text: **NVIDIA Parakeet TDT 0.6B v2** via [onnx-asr](https://github.com/istupakov/onnx-asr). Embeddings: **BAAI BGE-base-en-v1.5**.
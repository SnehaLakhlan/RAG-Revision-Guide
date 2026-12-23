from core.config import LLM_MODEL  # first import (loads .env -> GROQ_API_KEY)
from core.vector_store import get_source_docs
import re
import math
import unicodedata
from functools import cache
from operator import itemgetter
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from core.vector_store import get_retriever
from langchain_core.messages import trim_messages

SYSTEM_PROMPT = """You are a revision guide for a course made of video lectures and a PDF.
Answer ONLY from the sources below. Each source starts with a label like [S1].
- Give a short refresher (3-5 sentences) of the concept.
- Cite every fact with its label, like [S1] or [S2][S4].
- Sources marked (placeholder) only have a lecture title or chapter name, not the content:
  for those, only say the topic may be covered in that lecture.
- Questions about this conversation itself (e.g. "what did I ask first?") can be answered from the chat history, without sources.
- If the sources only mention the topic briefly, say what they do say (with citations) and that the course doesn't explain it in detail.
- If the sources don't cover the question, say: "I couldn't find this in the course material."

Sources:
{context}"""


PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT),
                                           MessagesPlaceholder("history"), ("human", "{question}")])


REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the user's last question as a standalone search question, using the chat history "
               "to fill in what words like 'it', 'this' or 'more' refer to. "
               "If it is already standalone, return it unchanged. "
               "Do NOT answer or explain anything. Output ONE short line: only the question."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

OVERVIEW_TASKS = {
    "summary": "Summarize this lecture for revision in 5-7 sentences.",
    "takeaways": "List the 5-8 key takeaways as bullet points. End each bullet with the timestamp where it is explained, like [12:30].",
}

OVERVIEW_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You help a student revise a video lecture. Use ONLY the transcript below. "
               "Each part starts with its timestamp like [12:30].\n\nTranscript of '{title}':\n{transcript}"),
    ("human", "{task}"),
])

MAX_CHUNKS = 35

@cache
def get_llm():
    """Groq LLM through LangChain (key read from GROQ_API_KEY)."""
    return ChatGroq(model=LLM_MODEL, temperature=0)


def fmt_time(seconds):
    """125.4 -> '2:05', 3725 -> '1:02:05'"""
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def location(doc):
    """Where a chunk is: video title @ time, or PDF title + page."""
    meta = doc.metadata
    if meta["type"] == "pdf":
        return f"{meta['title']}, p. {meta['start']}"
    label = f"{meta['title']} @ {fmt_time(meta['start'])}"
    return label + " (placeholder)" if meta["type"] == "placeholder" else label


def source_link(doc):
    """Clickable link: YouTube at the right second, or PDF page."""
    meta = doc.metadata
    if meta["type"] == "pdf":
        return f"#page={meta['start']}"
    return f"{meta['url']}&t={int(meta['start'])}s"


def format_docs(docs):
    """Documents -> numbered text block for the prompt."""
    return "\n\n".join(f"[S{i}] {location(doc)}\n{doc.page_content}" for i, doc in enumerate(docs, start=1))


def clean_citations(answer):
    """Fix citation styles: ［S1］/【S1】 -> [S1], [S1, S3] -> [S1][S3]."""
    answer = unicodedata.normalize("NFKC", answer)
    answer = answer.replace("【", "[").replace("】", "]")
    return re.sub(r"\[(S\d+(?:,\s*S\d+)+)\]",
                  lambda m: "".join(f"[{s.strip()}]" for s in m.group(1).split(",")), answer)


def clean_chat_history(history, max_messages = 10):
    """Last few chat messages (LangChain trim_messages), without old [S#] tags."""
    recent = trim_messages(
        history,
        max_tokens = max_messages,
        token_counter = len,
        strategy = "last",
        start_on = "human"

    )
    return [type(message)(content = re.sub(r"\[S\d+\]", "", message.content)) for message in recent]

def rewrite_question(question, history):
    """Rewrite follow up questions as standalone to givee relevant answers"""
    if not history:
        return question
    rewrite_chain = REWRITE_PROMPT | get_llm() | StrOutputParser()
    rewritten = rewrite_chain.invoke({'question': question, 'history': history}).strip()
    first_line = rewritten.splitlines()[0].strip() if rewritten else ""  # keep only the first line
    if not first_line or len(first_line) > 200:  # empty or too long -> model ignored the rule, use the original
        return question
    return first_line

def get_answer_chain():
    """LCEL: {docs, question, history} -> prompt -> LLM -> answer text."""
    return (
        {"context": lambda x: format_docs(x["docs"]), "question": lambda x: x["question"], "history": lambda x: x["history"]}
        | PROMPT
        | get_llm()
        | StrOutputParser()
    )

def build_chain(guide_id, k=6, source_id= None):
    """LCEL chain: question -> retrieve -> prompt -> LLM -> answer (+ the docs used)."""

    return RunnableParallel(
        docs = itemgetter("search_query") | get_retriever(guide_id, k, source_id),
        question = itemgetter("question"),
        history = itemgetter("history")).assign(answer = get_answer_chain())


def build_result(prepared, answer):
    """Raw answer + the docs used -> {'answer', 'sources', 'search_query'} for the app."""
    answer = clean_citations(answer)
    cited = {int(n) for n in re.findall(r"\[S(\d+)\]", answer)}
    sources = [{"label": location(doc), "link": source_link(doc), "cited": i in cited,
                "type": doc.metadata["type"], "source_id": doc.metadata["source_id"],
                "start": doc.metadata["start"]}
               for i, doc in enumerate(prepared["docs"], start=1)]
    return {"answer": answer, "sources": sources, "search_query": prepared["search_query"]}

def revise(question, guide_id, source_id= None, history= None):
    """Question + (chat_history) -> {'answer': text, 'sources': [{label, link, cited, type, source_id, start}]}"""
    history = clean_chat_history(history or [])
    search_query = rewrite_question(question, history)
    inputs = {"question": question, "search_query": search_query, "history": history}
    result = build_chain(guide_id, source_id=source_id).invoke(inputs)
    return build_result({**inputs, "docs": result["docs"]}, result["answer"])

def prepare_answer(question, guide_id, source_id= None, history = None):
    """Prepare answer, everything before LLM"""
    history = clean_chat_history(history or [])
    search_query = rewrite_question(question, history)
    docs = get_retriever(guide_id, 6, source_id).invoke(search_query)
    return {"question": question, "history": history, "search_query": search_query, "docs": docs}


def stream_answer(prepared):
    """Yield the answer peice by piece as LLm writes it"""
    return get_answer_chain().stream(prepared)

def video_overview(guide_id, video_id, task):
    """Summary / key takeaways of ONE video, from its whole transcript (no search)."""
    docs = get_source_docs(guide_id, video_id)
    if not docs:
        return "This lecture isn't processed yet."
    step = max(1, math.ceil(len(docs) / MAX_CHUNKS))  # long video -> every 2nd/3rd chunk, still start to end
    transcript = "\n".join(f"[{fmt_time(doc.metadata['start'])}] {doc.page_content}" for doc in docs[::step])
    overview_chain = OVERVIEW_PROMPT | get_llm() | StrOutputParser()
    return overview_chain.invoke({"title": docs[0].metadata["title"], "transcript": transcript, "task": OVERVIEW_TASKS[task]})


if __name__ == "__main__":
    from langchain_core.messages import HumanMessage, AIMessage

    first = revise("what is self attention?", "ml-imp")
    print("Q1 answer:", first["answer"][:150], "...")

    history = [HumanMessage(content="what is self attention?"), AIMessage(content=first["answer"])]
    follow = revise("tell me more about it", "ml-imp", history=history)
    print("\nSearched for:", follow["search_query"])
    print("Q2 answer:", follow["answer"][:300], "...")

    history += [HumanMessage(content="tell me more about it"), AIMessage(content=follow["answer"])]
    print("\nQ3:", revise("what did I ask first?", "ml-imp", history=history)["answer"])

    print("\nStreaming test:")
    prepared = prepare_answer("what is self attention?", "ml-imp")
    for piece in stream_answer(prepared):  # prints word by word, like the app
        print(piece, end="", flush=True)
    print()
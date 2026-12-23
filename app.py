from core.config import DATA_DIR  # first import (sets GPU + model folder)
import html
import re
from pathlib import Path
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from core.guides import load_guides, make_guide_id, delete_guides
from core.ingest import ingest_guide
from core.pdf import save_pdf, page_image
from core.revise import prepare_answer, stream_answer, build_result, video_overview  # streaming answers
from core.vector_store import get_model, get_store  # for warm-up

COURSE_MODE, VIDEO_MODE = "📚 Whole course", "🎬 One video"
STATUS_ICON = {"captions": "✅", "transcribed": "🎙", "failed": "❌", "pending": "…"}
QUICK_ACTIONS = {"summary": "📝 Summary", "takeaways": "💡 Key takeaways"}  # task -> button label


def open_video(video_id, start=0):
    """Open a video in the One-video tab at a given second (applied on the next run)."""
    st.session_state.jump = (video_id, start)
    st.rerun()


def link_citations(answer, sources):
    """Turn [S1] in the answer into a link with a hover tooltip."""
    def to_link(match):
        number = int(match.group(1))
        if number > len(sources):  # model cited a source that doesn't exist -> leave as text
            return match.group(0)
        source = sources[number - 1]  # [S1] -> sources[0]
        tip = html.escape(source["label"], quote=True)
        if source["type"] == "pdf":
            return f'<span title="{tip}"><b>[S{number}]</b></span>'  # PDF: tooltip only (page is in the list below)
        return f'<a href="{source["link"]}" target="_blank" title="{tip}">[S{number}]</a>'  # new tab at that second
    return re.sub(r"\[S(\d+)\]", to_link, answer)


def to_seconds(stamp):
    """'12:30' -> 750, '1:02:05' -> 3725"""
    seconds = 0
    for part in stamp.split(":"):  # each step: minutes -> seconds, hours -> minutes
        seconds = seconds * 60 + int(part)
    return seconds


def link_timestamps(text, video_url):
    """[12:30] in text -> clickable link to YouTube at that second."""
    return re.sub(r"\[(\d{1,2}(?::\d{2}){1,2})\]",
                  lambda m: f"[[{m.group(1)}]]({video_url}&t={to_seconds(m.group(1))}s)", text)


def show_sources(sources, guide_id, guide, msg_key):
    """References under an answer: same place cited twice -> one line, e.g. [S1][S2] ml-imp.pdf · page 5."""
    groups = {}  # (source_id, start) -> list of [S#] numbers pointing there
    for n, source in enumerate(sources, start=1):
        if source["cited"]:
            groups.setdefault((source["source_id"], source["start"]), []).append(n)
    if not groups:
        return
    st.markdown("**References:**")
    for (source_id, start), numbers in groups.items():
        source = sources[numbers[0] - 1]  # all entries in a group point to the same place
        tags = "".join(f"[S{n}]" for n in numbers)  # e.g. "[S1][S2]"
        if source["type"] == "pdf":
            with st.expander(f"{tags} 📄 {Path(guide['pdf']).name} · page {start}"):
                st.image(page_image(guide["pdf"], start))
            continue
        if st.button(f"▶ {tags} {source['label']}", key=f"{msg_key}_play_{numbers[0]}", type="tertiary"):
            open_video(source_id, start)  # jump to that video at that second


def show_chat(chat_key, guide_id, guide, title, height):
    """One chat box: title, Clear button, scrollable messages. Returns the box (new answers stream into it)."""
    history = st.session_state.chats.setdefault(chat_key, [])  # each chat_key has its own messages
    title_col, clear_col = st.columns([4, 1])
    title_col.subheader(title)
    if clear_col.button("Clear chat", key=f"clear_{chat_key}"):
        history.clear()
        st.rerun()
    box = st.container(height=height)  # scrollable conversation box
    with box:
        for n, message in enumerate(history):
            with st.chat_message("user" if isinstance(message, HumanMessage) else "assistant"):
                if isinstance(message, AIMessage):
                    sources = message.additional_kwargs["sources"]
                    st.markdown(link_citations(message.content, sources), unsafe_allow_html=True)
                    show_sources(sources, guide_id, guide, msg_key=f"{chat_key}_{n}")
                    search_query = message.additional_kwargs.get("search_query")
                    if search_query and search_query != history[n - 1].content:  # only when a follow-up was rewritten
                        st.caption(f"🔎 Searched for: {search_query}")
                else:
                    st.markdown(message.content)
    st.caption("Answers are generated from the transcripts and PDF, and may contain errors.")
    return box


st.set_page_config(page_title="Revision Guide", page_icon="📚", layout="wide")
st.markdown("""
<style>
section[data-testid="stSidebar"] { min-width: 300px; }                              /* a bit wider than default */
section[data-testid="stSidebar"] h2 { font-size: 1.9rem; }                          /* "My guides" title */
section[data-testid="stSidebar"] [data-testid="stRadio"] p { font-size: 1.2rem; }  /* guide names */
section[data-testid="stSidebar"] [role="radiogroup"] { gap: 0.6rem; }               /* space between guides */
section[data-testid="stSidebar"] [data-testid="stCheckbox"] p,
section[data-testid="stSidebar"] button p { font-size: 1.05rem; }                   /* delete controls */
[data-testid="stRadio"] p { font-size: 1.1rem; }                                    /* Whole course / One video */
.stButton button p { font-size: 1.05rem; }                                          /* Summary / Key takeaways and other buttons */
[data-testid="stChatInput"] textarea { font-size: 1.05rem; }                        /* the question box and its hint */
</style>
""", unsafe_allow_html=True)  # bigger sidebar text (custom CSS)


@st.cache_resource(show_spinner="Loading models (first time only)...")
def warm_up():
    """Load BGE + open the vector DB once, when the app starts (so the first question isn't slow)."""
    get_store()  # opens vector_db/ and loads BGE (the store's embedding model)
    get_model().embed_query("warm up")  # one real embedding -> GPU is ready
    return True


warm_up()  # runs once per server start; every later rerun skips it instantly
guides = load_guides()
options = list(guides) + ["new"]  # guide ids + the "add new" option
st.session_state.setdefault("chats", {})  # chat_key -> list of LangChain messages
st.session_state.setdefault("starts", {})  # video_id -> second to start the player at

# ---------- Which guide is open (survives reruns) ----------
if "open_guide" in st.session_state:  # a guide was just built -> open it
    st.session_state.guide = st.session_state.pop("open_guide")
if st.session_state.get("guide") not in options:  # first visit, or guide was deleted
    st.session_state.guide = options[0]

# ---------- Sidebar ----------
with st.sidebar:
    st.header("📚 My guides")
    choice = st.radio(
        "Guides",
        options,
        key="guide",  # value stored in st.session_state.guide
        format_func=lambda g: "➕ Add new guide" if g == "new" else guides[g]["name"],
    )

# ---------- Add a new guide ----------
if choice == "new":
    st.title("➕ Add a playlist")
    with st.form("new_guide"):
        name = st.text_input("Guide name", placeholder="CS229-ML")
        url = st.text_input("YouTube playlist or video link")
        pdf = st.file_uploader("Course PDF (optional)", type="pdf")
        submitted = st.form_submit_button("Build guide")

    if submitted:
        if not name or not url:
            st.warning("Please enter a name and a link.")
            st.stop()
        guide_id = make_guide_id(name)
        pdf_path = save_pdf(pdf.getvalue(), guide_id) if pdf else None  # memory -> data/pdfs/<id>.pdf
        with st.status("Building guide... (don't click anything until it finishes)", expanded=True) as status:
            ingest_guide(name, url, pdf_path, log=status.write)  # each log line appears live
            status.update(label="Guide ready ✅", state="complete")
        st.session_state.open_guide = guide_id  # open it after the rerun
        st.rerun()
    st.stop()  # don't draw the guide page below

# ---------- Guide page ----------
guide = guides[choice]
videos = {video["id"]: video for video in guide["videos"]}  # id -> video, quick lookup

if "jump" in st.session_state:  # a timestamp was clicked -> switch tab + video BEFORE the widgets are drawn
    video_id, start = st.session_state.pop("jump")
    st.session_state.mode = VIDEO_MODE
    st.session_state[f"pick_{choice}"] = video_id
    st.session_state.starts[video_id] = start

statuses = [video["status"] for video in guide["videos"]]
with_text = statuses.count("captions") + statuses.count("transcribed")
st.title(f"📚 {guide['name']}")

submitted_info = [f"🔗 [{'Playlist' if 'list=' in guide['url'] else 'Video'} link]({guide['url']})"]
if guide["pdf"]:
    submitted_info.append(f"📄 {Path(guide['pdf']).name}")
st.markdown(" &nbsp;·&nbsp; ".join(submitted_info))  # what you submitted for this guide
st.caption(f"{len(statuses)} videos · {with_text} with text")

left_to_do = [video for video in guide["videos"] if video["status"] not in ("captions", "transcribed")]
if left_to_do:  # build interrupted, failed, or no text yet -> offer to finish it
    st.warning(f"{len(left_to_do)} lectures are not processed yet.")
    if st.button(f"⟳ Finish building ({len(left_to_do)} left)"):
        with st.status("Finishing guide... (don't click anything until it finishes)", expanded=True) as status:
            ingest_guide(guide["name"], guide["url"], log=status.write)  # skips lectures already done, keeps the PDF
            status.update(label="Guide ready ✅", state="complete")
        st.rerun()

mode = st.radio("Chat with", [COURSE_MODE, VIDEO_MODE], horizontal=True, key="mode",
                label_visibility="collapsed")  # looks like tabs, but can be switched from code

if mode == COURSE_MODE:
    chat_key, source_id, hint = choice, None, "Ask anything about the whole course..."
    with st.container(border=True):
        chat_box = show_chat(chat_key, choice, guide, "💬 Chat with sources", height=420)
else:
    video_id = st.selectbox("Lecture", list(videos), key=f"pick_{choice}",
                            format_func=lambda vid: f"{STATUS_ICON.get(videos[vid]['status'], '')} {videos[vid]['title']}")
    video = videos[video_id]
    if video["status"] not in ("captions", "transcribed"):
        st.warning("This lecture isn't processed yet. Use '⟳ Finish building' above.")
    chat_key, source_id, hint = f"{choice}:{video_id}", video_id, f"Ask about '{video['title'][:40]}'..."

    chat_col, video_col = st.columns([2, 3], gap="large")  # chat 40% | video 60% (bigger)
    with video_col:  # the video on the right
        with st.container(border=True):
            start = int(st.session_state.starts.get(video_id, 0))
            st.video(video["url"], start_time=start)
            st.markdown(f"[Open on YouTube]({video['url']}&t={start}s)")

            st.markdown("**Quick actions**")  # summary / takeaways of this video
            overviews = st.session_state.setdefault("overviews", {})  # (video_id, task) -> text
            for column, (task, label) in zip(st.columns(len(QUICK_ACTIONS)), QUICK_ACTIONS.items()):  # one column per button
                if column.button(label, key=f"{task}_{video_id}"):
                    with st.spinner(f"{label}..."):
                        try:
                            overviews[(video_id, task)] = video_overview(choice, video_id, task)
                        except Exception as error:  # e.g. Groq rate limit on a long video
                            st.error(f"Couldn't create it: {error}")
            for task, label in QUICK_ACTIONS.items():
                if (video_id, task) in overviews:  # show results made earlier for this video
                    with st.expander(label, expanded=True):
                        st.markdown(link_timestamps(overviews[(video_id, task)], video["url"]))
    with chat_col:  # chat with this video only, on the left
        with st.container(border=True):
            chat_box = show_chat(chat_key, choice, guide, "💬 Chat", height=620)

question = st.chat_input(hint)
if question:
    history = st.session_state.chats[chat_key]  # read history BEFORE adding the new question
    with chat_box:  # draw the new turn inside the chat box
        with st.chat_message("user"):
            st.markdown(question)  # show the question right away
        with st.chat_message("assistant"):
            with st.spinner("Searching..."):
                prepared = prepare_answer(question, choice, source_id, history)  # rewrite + search (before the LLM)
            answer = st.write_stream(stream_answer(prepared))  # words appear as the LLM writes them
    result = build_result(prepared, answer)  # clean citations + sources (same as before)
    history.append(HumanMessage(content=question))
    history.append(AIMessage(content=result["answer"],
                             additional_kwargs={"sources": result["sources"],
                                                "search_query": result["search_query"]}))  # keep what was searched
    st.rerun()

# ---------- Sidebar bottom ----------
with st.sidebar:
    st.divider()
    sure = st.checkbox("Yes, delete this guide")
    if st.button("🗑 Delete guide", disabled=not sure):  # button only works after ticking the box
        delete_guides(choice)
        for key in [k for k in st.session_state.chats if k == choice or k.startswith(f"{choice}:")]:
            del st.session_state.chats[key]  # forget the course chat and all its video chats
        st.rerun()
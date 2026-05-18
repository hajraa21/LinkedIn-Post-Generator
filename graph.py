from typing import Literal
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from state import AgentState
from tools import (
    generate_two_posts,
    get_best_posting_times,
    suggest_media,
    suggest_next_post_idea,
    storage,
)
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
import os
from dotenv import load_dotenv
load_dotenv()

groq_llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)

# -------------------------------------------------------------------
# 1. Generate posts (including style from pasted posts)
# -------------------------------------------------------------------
def generate_node(state: AgentState) -> dict:
    """Generate two LinkedIn drafts using the provided context and pasted posts."""
    # Build context from state (which was filled by the form)
    topic = state.get("topic", "")
    description = state.get("description", "")
    tone = state.get("tone", "professional")
    hashtags = state.get("hashtags", [])
    role = state.get("user_role", "")
    pasted_posts = state.get("pasted_posts", "")
    best_performing = state.get("best_performing_post", "")
    style_notes = state.get("style_notes", "")
    last_post = state.get("last_post_date", "unknown")
    audience = state.get("target_audience", "general")

    # Construct the style reference from what the user gave
    style_context = f"Recent posts: {pasted_posts}\n"
    if best_performing:
        style_context += f"Best performing post: {best_performing}\n"
    if style_notes:
        style_context += f"Style notes: {style_notes}\n"

    prompt = f"""User role: {role}
Topic: {topic}
Description: {description}
Tone: {tone}
Favourite hashtags: {', '.join(hashtags) if hashtags else 'none'}
Last posted: {last_post}
Target audience: {audience}

Style reference:
{style_context}

Write TWO distinct LinkedIn posts about the topic above.
Post 1: Storytelling style – authentic, personal, with a narrative arc.
Post 2: Educational / listicle style – clear, value‑dense, with bullet‑like points.

Output exactly in this format (do not add any other text):
### POST1
<storytelling post here>
### POST2
<educational post here>"""

    msg = groq_llm.invoke([
        SystemMessage(content="You are a LinkedIn ghostwriter. Write exactly two posts."),
        HumanMessage(content=prompt)
    ])

    content = msg.content
    if "### POST2" in content:
        parts = content.split("### POST2", 1)
        post1 = parts[0].replace("### POST1", "").strip()
        post2 = parts[1].strip()
    else:
        post1 = content
        post2 = ""

    return {"draft_posts": [post1, post2]}


# -------------------------------------------------------------------
# 2. Schedule + Media + Next Post (run in parallel)
# -------------------------------------------------------------------
def enrich_node(state: AgentState) -> dict:
    """Get best times, media suggestions, and next post idea in parallel."""
    def get_times():
        return get_best_posting_times(state)
    def get_media():
        return suggest_media(state)
    def get_next():
        return suggest_next_post_idea(state)

    with ThreadPoolExecutor(max_workers=3) as executor:
        fut_times = executor.submit(get_times)
        fut_media = executor.submit(get_media)
        fut_next = executor.submit(get_next)

        best_times = fut_times.result()
        media = fut_media.result()
        next_post = fut_next.result()

    return {
        "best_times": best_times,
        "media_suggestions": media,
        "next_post_suggestion": next_post,
        "next_step": "end",
    }

# -------------------------------------------------------------------
# Build graph
# -------------------------------------------------------------------
def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("generate", generate_node)
    builder.add_node("enrich", enrich_node)
    builder.add_node("end_node", lambda s: s)

    builder.set_entry_point("generate")
    builder.add_edge("generate", "enrich")
    builder.add_edge("enrich", "end_node")
    builder.add_edge("end_node", END)

    conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    graph = builder.compile(checkpointer=checkpointer)
    return graph
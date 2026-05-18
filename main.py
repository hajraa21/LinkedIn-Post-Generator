#Imports
import os, json, uuid
from datetime import datetime, timedelta
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from tavily import TavilyClient  
from typing import List, Dict, TypedDict, Annotated, Optional       # for optimal posting times research

#Call load_dotenv() and initalize llm
load_dotenv()
groq_llm = ChatGroq(model="llama3-70b-8192", temperature=0.7)
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
#State schema per user:
class AgentState(TypedDict):
    user_id: str                        # unique identifier
    messages: List[Dict[str, str]]      # full chat history (role, content)
    # Collected user info
    user_role: Optional[str]            # e.g., "AI founder"
    topic: Optional[str]
    description: Optional[str]
    last_post_date: Optional[str]       # ISO date string
    posting_frequency: Optional[str]    # "daily", "weekly", etc.
    # User preferences (persisted separately)
    tone: Optional[str]
    hashtags: Optional[List[str]]
    timezone: Optional[str]
    # Generated content
    draft_posts: List[str]              # two draft options
    best_times: Optional[str]           # natural‑language schedule
    media_suggestions: Optional[Dict]   # {type, value}
    feedback_requested: bool            # whether user asked for rewrite
    # Routing control
    next_step: str                      # "collect_info", "generate", "schedule", "media", "end"

#Define user ID
#Define functions: 
# 1. Take user input(role, topic, description of topic, when was the last post, how often the user posts, etc and store all this info for each user.)
# 2. Generate 2 posts, with a rewrite(feeedback) option, suggest best timings to post this(use tavily).
# 3. Based on the generated post, suggest media options; either genrate media or suggest what media can be good for this post or generate a prompt through which the user can generate their own media based on the post using nother llm.
def collect_user_info(state) -> dict:
    # If needed, ask user for role, last post date, etc.
    # Store extracted info in state.
    return {"user_role": ..., "last_post_date": ..., }

def generate_node(state) -> dict:
    drafts = generate_two_posts(state)
    return {"draft_posts": drafts}

def rewrite_node(state) -> dict:
    # Take the latest user message as feedback, regenerate one draft.
    ...

def schedule_node(state) -> dict:
    best_times = get_best_posting_times(state)
    return {"best_times": best_times}

def media_node(state) -> dict:
    media = suggest_media(state)
    return {"media_suggestions": media}

def end_node(state) -> dict:
    # Persist new post if user confirms, log everything
    ... 
#Define Nodes
builder = StateGraph(AgentState)
builder.add_node("collect", collect_user_info)
builder.add_node("generate", generate_node)
builder.add_node("rewrite", rewrite_node)
builder.add_node("schedule", schedule_node)
builder.add_node("media", media_node)
builder.add_node("end_node", end_node)

builder.set_entry_point("collect")
builder.add_edge("collect", "generate")
builder.add_conditional_edges("generate", route_after_generate)
builder.add_edge("rewrite", "schedule")
builder.add_edge("schedule", "media")
builder.add_conditional_edges("media", route_after_media)
builder.add_edge("end_node", END)

# Compile with persistent checkpoint
memory = SqliteSaver.from_conn_string("checkpoints.db")
graph = builder.compile(checkpointer=memory)
#Define graph
#Compile graph.

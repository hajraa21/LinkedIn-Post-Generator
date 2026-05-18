from typing import TypedDict, List, Optional, Dict, Any


class AgentState(TypedDict, total=False):
    user_id: str
    messages: List[Dict[str, str]]
    user_role: Optional[str]
    topic: Optional[str]
    description: Optional[str]
    last_post_date: Optional[str]       
    posting_frequency: Optional[str]
    tone: Optional[str]
    hashtags: Optional[List[str]]
    timezone: Optional[str]
    draft_posts: List[str]
    selected_draft_index: Optional[int]
    feedback: Optional[str]
    best_times: Optional[str]
    media_suggestions: Optional[Dict[str, Any]]
    next_step: str

    # Extended form inputs
    pasted_posts: Optional[str]
    best_performing_post: Optional[str]
    style_notes: Optional[str]
    target_audience: Optional[str]     
    next_post_suggestion: Optional[str]  
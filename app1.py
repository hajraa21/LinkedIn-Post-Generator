import streamlit as st
from graph import build_graph
from state import AgentState
from storage import UserStorage
from datetime import datetime, date

storage = UserStorage()
graph = build_graph()

st.set_page_config(page_title="LinkedIn Post Agent", layout="wide")

# ---------- Login (simple) ----------
if "user_id" not in st.session_state:
    st.sidebar.title("Login")
    user_id_input = st.sidebar.text_input("Your user ID:", value="", placeholder="Enter a unique ID to save your preferences")
    if st.sidebar.button("Start"):
        st.session_state.user_id = user_id_input
        st.rerun()
    st.stop()

user_id = st.session_state.user_id
st.sidebar.success(f"Logged in: {user_id}")

# ---------- Load saved preferences ----------
prefs = storage.get_preferences(user_id)
if "user_prefs" not in st.session_state:
    st.session_state.user_prefs = prefs

st.title("📝 LinkedIn Post Generator")

# ========== Main Form ==========
with st.form("input_form"):
    st.subheader("1. Post Content")
    topic = st.text_input("Topic *", placeholder="e.g., AI agents, leadership, remote work")
    description = st.text_area("Optional description / extra details",
                               placeholder="Any specific angle, call‑to‑action, or story you want included")

    st.subheader("2. About You")
    col1, col2 = st.columns(2)
    with col1:
        role = st.text_input("Your role / industry *",
                             value=st.session_state.user_prefs.get("role", ""),
                             placeholder="e.g., AI founder, software engineer")
        
        tone_options=["professional", "casual", "inspirational", "educational"]
        tone = st.selectbox("Tone *",tone_options ,
                            index=0 if st.session_state.user_prefs.get("tone") not in
                            ["casual", "inspirational", "educational"]
                            else tone_options.index(
                                st.session_state.user_prefs.get("tone")))
        
        frequency_options= ["daily", "2-3 times a week", "weekly", "occasionally"]

        frequency = st.selectbox("How often do you post? *",
                                 frequency_options,
                                 index=0 if st.session_state.user_prefs.get("frequency") not in
                                 ["2-3 times a week", "weekly", "occasionally"]
                                 else frequency_options.index(
                                     st.session_state.user_prefs.get("frequency")))
    with col2:
        timezone = st.selectbox("Your timezone *",
                                ["UTC", "US/Eastern", "US/Pacific", "Europe/London", "Asia/Kolkata"],
                                index=0 if st.session_state.user_prefs.get("timezone") not in
                                ["US/Eastern", "US/Pacific", "Europe/London", "Asia/Kolkata"]
                                else ["UTC", "US/Eastern", "US/Pacific", "Europe/London", "Asia/Kolkata"].index(
                                    st.session_state.user_prefs.get("timezone")))
        hashtags_input = st.text_input("Favourite hashtags (comma separated)",
                                       value=", ".join(st.session_state.user_prefs.get("hashtags", ["AI", "tech"])))
        last_post_date = st.date_input("When did you last post? (approx.)", value=None,
                                       help="Helps me suggest the best next posting day")

    st.subheader("3. Your Writing Style")
    pasted_posts = st.text_area("Paste 1–3 of your recent LinkedIn posts * (at least one)",
                                placeholder="Copy and paste your actual posts here to match your voice...")
    best_performing = st.text_area("Which post performed best? (optional)",
                                   placeholder="Paste it here to help me understand what works for you")
    style_notes = st.text_area("Any style notes? (optional)",
                               placeholder="e.g., 'I like short sentences, no emojis', 'I often start with a question'")

    st.subheader("4. Audience (optional)")
    target_audience = st.text_input("Who is your target audience?",
                                    placeholder="e.g., startup founders, HR leaders, AI researchers")

    submitted = st.form_submit_button("🚀 Generate My Post")

# ========== Processing ==========
if submitted:
    # Validate required fields
    if not topic:
        st.error("Topic is required.")
    elif not role:
        st.error("Role/industry is required.")
    elif not pasted_posts.strip():
        st.error("Please paste at least one recent LinkedIn post to match your voice.")
    else:
        hashtags_list = [h.strip() for h in hashtags_input.split(",") if h.strip()]
        # Save preferences for future sessions
        storage.update_preferences(user_id, {
            "role": role,
            "tone": tone,
            "frequency": frequency,
            "timezone": timezone,
            "hashtags": hashtags_list,
        })

        # Build state with all collected info
        input_state = AgentState(
            user_id=user_id,
            messages=[],               # no chat needed
            topic=topic,
            description=description,
            user_role=role,
            tone=tone,
            posting_frequency=frequency,
            timezone=timezone,
            hashtags=hashtags_list,
            last_post_date=last_post_date.isoformat() if last_post_date else None,
            pasted_posts=pasted_posts,
            best_performing_post=best_performing,
            style_notes=style_notes,
            target_audience=target_audience,
            draft_posts=[],
            next_step="generate",
        )

        with st.spinner("Generating your posts, schedule, and media... this may take a few seconds"):
            try:
                config = {"configurable": {"thread_id": user_id}}
                final_state = graph.invoke(input_state, config=config)
            except Exception as e:
                st.error(f"Error: {e}")
                st.stop()

        # ---------- Show Results ----------
        st.success("Done! Here's your complete package.")

        # Posts
        if "draft_posts" in final_state and final_state["draft_posts"]:
            st.subheader("📝 Draft Posts")
            for i, draft in enumerate(final_state["draft_posts"]):
                with st.expander(f"Option {i+1}", expanded=(i == 0)):
                    st.write(draft)

        # Schedule
        if "best_times" in final_state and final_state["best_times"]:
            st.subheader("⏰ Best Posting Times")
            st.info(final_state["best_times"])

        # Media
        if "media_suggestions" in final_state and final_state["media_suggestions"]:
            media = final_state["media_suggestions"]
            st.subheader("🖼️ Media Suggestions")
            st.write(f"**AI Prompt:** {media.get('prompt', '')}")
            st.write(f"**Stock keywords:** {media.get('stock_keywords', '')}")
            st.image(media.get("image_url", ""), caption="Preview (Pollinations.ai)")

        # Next post idea
        if "next_post_suggestion" in final_state and final_state["next_post_suggestion"]:
            st.subheader("📅 Next Post Idea")
            st.success(final_state["next_post_suggestion"])
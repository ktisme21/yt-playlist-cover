import re
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from src import config


def remove_names(text, names):
    for name in sorted(names, key=len, reverse=True):
        if len(name) >= 3:
            text = re.sub(re.escape(name), "", text, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", text).strip()


PROMPT_SYSTEM = """You write prompts for an image generator that makes square music-playlist covers.
Rules:
- Describe ONE clear subject, the background, lighting, colours and art style.
- Cartoon style with a limited colour palette.
- Leave a calm, empty area at the bottom for a title (it is added later).
- NEVER ask for text, letters, words, logos, people, faces or real names.
- Write ONE paragraph of 40-80 words. Output only the prompt."""

prompt_llm = ChatOllama(model=config.CHAT_MODEL, temperature=0.5)

def build_prompt(state):
    v = state["vibe"]
    user_msg = (
        f"Mood: {', '.join(v['mood'])}\n"
        f"Genre: {v['genre']}\n"
        f"Palette: {', '.join(v['palette'])}\n"
        f"Subject: {v['subject']}\n\n"
        "Style rules to follow:\n- " + "\n- ".join(state["styles"])
        
    )

    feedback = state.get("feedback_history", [])
    if feedback:                                      # NEW
        user_msg += "\n\nFeedback on earlier covers (fix ALL of these):\n- " + "\n- ".join(feedback)

    result = prompt_llm.invoke([
        SystemMessage(content=PROMPT_SYSTEM),
        HumanMessage(content=user_msg)
    ])
    prompt = remove_names(result.content, state["artists"])
    prompt += " No text, no letters, no people. Square 1:1 composition."
    attempt = state.get("attempt", 0) + 1
    print(f"attempt {attempt} prompt:", prompt)
    return {"image_prompt": prompt, "attempt": attempt}

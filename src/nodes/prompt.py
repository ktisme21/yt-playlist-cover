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
- Art style: classical art like byznantine mosaics, rococo, pop art, or renaissance paintings, with
  bold dark outlines, flat overlapping planes, visible painterly texture.
- Describe ONE clear subject (an object or still life, e.g. ship, an cartoon character, mountain),
  plus the background, lighting and colours.
- NEVER include any other logos, people or faces.
- Describe colours with words, never hex codes.
- Write ONE paragraph of 40-80 words. Output only the prompt."""

prompt_llm = ChatOllama(model=config.CHAT_MODEL, temperature=0.5, keep_alive=0)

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

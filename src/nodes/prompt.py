import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from src import config

MAX_WORDS = 55            # SDXL-Turbo only reads ~77 tokens, so keep prompts short


# ---------- safety net: strip artist names ----------
def remove_names(text, names):
    for name in sorted(names, key=len, reverse=True):
        if len(name) >= 3:
            text = re.sub(re.escape(name), "", text, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", text).strip()


# ---------- structured output: only the prompt comes back, no chatty preface ----------
class ImagePrompt(BaseModel):
    prompt: str = Field(description="ONE image prompt, 30-50 words, most important details first")


PROMPT_SYSTEM = """You write prompts for an image generator that makes square music-playlist covers.
Rules:
- Combine all SCENE IDEAs into ONE single prompt.
- If an ART STYLE is given, use it for the medium and technique.
  If there is no art style, use a clean modern digital illustration style.
- Start with the subject and the art style, then background, lighting and colours.
- Describe colours with words, never hex codes.
- NEVER include text, letters, words, logos, people, faces or real names.
- 30-50 words. Output only the prompt, no introduction."""

prompt_llm = ChatOllama(model=config.CHAT_MODEL, temperature=0.5).with_structured_output(ImagePrompt)


def build_prompt(state):
    v = state["vibe"]
    user_msg = (
        f"Mood: {', '.join(v['mood'])}\n"
        f"Genre: {v['genre']}\n"
        f"Colours: {', '.join(v['colours'])}\n"
        f"Subject: {v['subject']}\n\n"
        "Style rules to follow:\n- " + "\n- ".join(state.get("styles", []))
    )

    feedback = state.get("feedback_history", [])
    if feedback:
        user_msg += "\n\nFeedback on earlier covers (fix ALL of these):\n- " + "\n- ".join(feedback)

    result = prompt_llm.invoke([
        SystemMessage(content=PROMPT_SYSTEM),
        HumanMessage(content=user_msg),
    ])

    prompt = remove_names(result.prompt, state["artists"])     # .prompt (structured), not .content
    words = prompt.split()
    if len(words) > MAX_WORDS:                                  # hard limit in code
        prompt = " ".join(words[:MAX_WORDS])
    prompt = "Cartoon illustration, no text, no people. " + prompt   # essentials FIRST, never cut off

    attempt = state.get("attempt", 0) + 1
    print(f"attempt {attempt} prompt ({len(prompt.split())} words):", prompt)
    return {"image_prompt": prompt, "attempt": attempt}
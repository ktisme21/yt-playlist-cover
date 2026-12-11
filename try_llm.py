from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama

class VibeOutput(BaseModel):
    title: str = Field(description="Short, catchy playlist title, e.g. 'Never Gonna Give You Up'")
    mood: list[str] = Field(description="list of moods, e.g. ['romantic', 'upbeat', 'nostalgic']")
    genre: str = Field(description="Main genre")
    palette: list[str] = Field(description="list of hex colors, e.g. ['#ff0000', '#00ff00']")
    subject: str = Field(description="main subject of the cover, e.g. 'a car', 'a city skyline', 'a person'")

llm = ChatOllama(model="llama3.2", temperature=0.7)
structured = llm.structured_output(VibeOutput)

tracks = "Kavinsky - Nightcall\nThe Midnight - Sunset\nFM-84 - Running in the Night" #dummy
result = structured.invoke(f"Describe the vibe of this playlist for a cover image:\n{tracks}")

print(type(result))
print(result)
print(result.title, "|", result.genre)
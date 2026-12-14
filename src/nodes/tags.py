import time
from collections import Counter
from functools import lru_cache

import requests

from src import config
from src.nodes.fetch import split_artist, split_names

API = "https://itunes.apple.com/search"


@lru_cache(maxsize=1000)                       # remember answers: the same song is never looked up twice
def genre_for(track):
    artist_credit, song = split_artist(track)
    names = split_names(artist_credit)
    term = f"{names[0]} {song}" if names else song
    try:
        r = requests.get(API, timeout=10,
                         params={"term": term, "entity": "song", "limit": 1})
        r.raise_for_status()
        results = r.json().get("results", [])
        return results[0]["primaryGenreName"] if results else None
    except (requests.RequestException, ValueError, KeyError, IndexError):
        return None                            # network error, rate limit (403), not found → skip


def lookup_tags(state):
    counts = Counter()
    for track in state["tracks"][:config.MAX_LOOKUPS]:
        genre = genre_for(track)
        print(f"  {track} → {genre}")
        if genre:
            counts[genre] += 1
        time.sleep(3)                          # ~20 calls/min limit → one call every 3 s

    top = [f"{g} ({n} tracks)" for g, n in counts.most_common(5)]
    print("genres found online:", top)
    return {"top_tags": top}
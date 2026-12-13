import re

NOISE = re.compile(r"\s*[\(\[][^\)\]]*(official|video|audio|lyric|4k|hd|mv)[^\)\]]*[\)\]]",
                   re.IGNORECASE)


#  cleaning and splitting functions
def clean_title(title):
    title = NOISE.sub("", title)       # remove (Official Video), [4K], (Lyrics) ...
    return title.strip()

def split_artist(track):
    if " - " in track:
        artist, song = track.split(" - ", 1)
        return artist.strip(), song.strip()
    return "", track.strip()

def split_names(artist):
    artist = re.sub(r"\(.*?\)", "", artist)                         # drop "(of Red Velvet)"
    parts = re.split(r"\s+(?:feat\.?|ft\.?|&|x|and|with)\s+|,", artist, flags=re.IGNORECASE)
    return [p.strip() for p in parts if p.strip()]

def fetch_tracks(state):
    text = state.get("tracklist_text", "")
    tracks = [clean_title(line) for line in text.splitlines()]
    tracks = [t for t in tracks if t]                      # drop empty lines
    artists = sorted({name for t in tracks for name in split_names(split_artist(t)[0])})

    if not tracks:
        print("no tracks found in state; did you forget to set tracklist_text?")

    print("fetched", len(tracks), "tracks; artists:", artists)
    return {"tracks": tracks, "artists": artists}


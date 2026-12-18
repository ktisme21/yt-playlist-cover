import re
import requests
from src import config

YT_API = "https://www.googleapis.com/youtube/v3/playlistItems"
SKIP_TITLES = {"deleted video", "private video"}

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
    # 1. choose the source: a link wins, otherwise the pasted text
    if state.get("playlist_url", "").strip():
        raw = from_youtube(state["playlist_url"].strip())
    else:
        raw = state.get("tracklist_text", "").splitlines()

    # 2. clean
    tracks = [clean_title(line) for line in raw]
    tracks = [t for t in tracks if t]                      # drop empty lines

    # 3. collect artists FROM THE FINAL TRACKS
    artists = sorted({name for t in tracks for name in split_names(split_artist(t)[0])})

    if not tracks:
        print("no tracks found: empty playlist, or no link/tracklist given")

    print("fetched", len(tracks), "tracks; artists:", artists)
    return {"tracks": tracks, "artists": artists}

def playlist_id(url):
    """'https://music.youtube.com/playlist?list=PLabc123' → 'PLabc123'"""
    m = re.search(r"[?&]list=([\w-]+)", url)
    if not m:
        raise ValueError(f"No playlist ID (list=...) in this link: {url}")
    return m.group(1)


def clean_channel(channel):
    """'Kavinsky - Topic' or 'KavinskyVEVO' → 'Kavinsky'"""
    channel = re.sub(r"\s*-\s*Topic$", "", channel or "")
    return re.sub(r"VEVO$", "", channel).strip()


def from_youtube(url):
    if not config.YOUTUBE_API_KEY:
        raise RuntimeError("YOUTUBE_API_KEY is missing in .env")
    params = {"part": "snippet", "maxResults": 50,
              "playlistId": playlist_id(url), "key": config.YOUTUBE_API_KEY}
    lines = []
    while len(lines) < config.MAX_TRACKS:
        r = requests.get(YT_API, params=params, timeout=15)
        r.raise_for_status()                       # 404 = private/deleted playlist, 403 = bad key
        data = r.json()
        for item in data.get("items", []):
            sn = item["snippet"]
            title = sn.get("title", "")
            if title.lower() in SKIP_TITLES:
                continue
            if " - " not in title:                 # YouTube Music: title "Nightcall", channel "Kavinsky - Topic"
                artist = clean_channel(sn.get("videoOwnerChannelTitle", ""))
                if artist:
                    title = f"{artist} - {title}"
            lines.append(title)
        if "nextPageToken" not in data:            # 50 per page; follow the pages
            break
        params["pageToken"] = data["nextPageToken"]
    return lines[:config.MAX_TRACKS]
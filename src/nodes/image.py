import random
import textwrap
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from src import config

# node 3: generate cover image          
SIZE = config.COVER_SIZE

def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

def make_background(palette):
    colours = [hex_to_rgb(c) for c in palette]
    top, bottom = colours[0], colours[-1]
    img = Image.new("RGB", (SIZE, SIZE))
    draw = ImageDraw.Draw(img)

    # vertical gradient: blend from the top colour to the bottom colour, one line at a time
    for y in range(SIZE):
        t = y / SIZE                                     # 0.0 at the top → 1.0 at the bottom
        colour = tuple(int(top[i] * (1 - t) + bottom[i] * t) for i in range(3))
        draw.line([(0, y), (SIZE, y)], fill=colour)

    # a few soft blurred circles in the palette colours, for some depth
    shapes = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))   # transparent layer
    sd = ImageDraw.Draw(shapes)
    for _ in range(6):
        r = random.randint(80, 300)
        x, y = random.randint(0, SIZE), random.randint(0, 700)
        c = random.choice(colours)
        sd.ellipse([x - r, y - r, x + r, y + r], fill=(*c, 120))   # 120 = semi-transparent
    shapes = shapes.filter(ImageFilter.GaussianBlur(40))
    return Image.alpha_composite(img.convert("RGBA"), shapes).convert("RGB")

def load_font(px):
    for path in ["C:/Windows/Fonts/arialbd.ttf",                    # Windows
                 "/System/Library/Fonts/Supplemental/Arial Bold.ttf"]:   # Mac
        try:
            return ImageFont.truetype(path, px)
        except OSError:
            continue
    return ImageFont.load_default(size=px)                          # fallback

def add_title(img, title):
    w, h = img.size
    band_top = int(h * 0.75)                             # bottom 25% of the image

    # dark semi-transparent band so white text is always readable
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(overlay).rectangle([0, band_top, w, h], fill=(0, 0, 0, 150))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    draw = ImageDraw.Draw(img)
    lines = textwrap.wrap(title.upper(), width=16)[:2]   # max 2 lines, ~16 characters each
    font = load_font(90 if len(lines) == 1 else 72)
    line_h = font.getbbox("Ag")[3] + 12                  # height of one line + gap
    y = band_top + ((h - band_top) - line_h * len(lines)) // 2   # vertically centred in the band
    for line in lines:
        x = (w - draw.textlength(line, font=font)) // 2  # horizontally centred
        draw.text((x, y), line, font=font, fill="white")
        y += line_h
    return img


def generate_cover(state):
    vibe = state["vibe"]
    img = make_background(vibe["palette"])     # later: replace with a real AI image from state["image_prompt"]
    img = add_title(img, vibe["title"])

    path = config.OUTPUT_DIR / f"attempt_{state['attempt']}.jpg"
    path.parent.mkdir(exist_ok=True)           # create the outputs/ folder if it doesn't exist
    img.save(path, "JPEG", quality=90)
    print("saved cover:", path)
    return {"cover_path": str(path)}
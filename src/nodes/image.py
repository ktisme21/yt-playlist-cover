import random
import textwrap

from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageFont

from src import config

SIZE = config.COVER_SIZE


# ---------- colours ----------
def name_to_rgb(name):
    """'deep red' → try 'deepred', then 'red'; unknown → grey-blue."""
    for candidate in (name.replace(" ", ""), name.split()[-1]):
        try:
            return ImageColor.getrgb(candidate)
        except ValueError:
            continue
    return (90, 90, 120)


# ---------- mock background (no AI) ----------
def make_background(colours):
    rgb = [name_to_rgb(c) for c in colours] or [(40, 40, 60), (200, 60, 120)]
    top, bottom = rgb[0], rgb[-1]
    img = Image.new("RGB", (SIZE, SIZE))
    draw = ImageDraw.Draw(img)

    for y in range(SIZE):                                    # vertical gradient
        t = y / SIZE
        colour = tuple(int(top[i] * (1 - t) + bottom[i] * t) for i in range(3))
        draw.line([(0, y), (SIZE, y)], fill=colour)

    shapes = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))   # soft blurred circles
    sd = ImageDraw.Draw(shapes)
    for _ in range(6):
        r = random.randint(80, 300)
        x, y = random.randint(0, SIZE), random.randint(0, 700)
        c = random.choice(rgb)                               # FIXED: numbers, not words
        sd.ellipse([x - r, y - r, x + r, y + r], fill=(*c, 120))
    shapes = shapes.filter(ImageFilter.GaussianBlur(40))
    return Image.alpha_composite(img.convert("RGBA"), shapes).convert("RGB")


# ---------- title ----------
def load_font(px):
    for path in ["C:/Windows/Fonts/arialbd.ttf",
                 "/System/Library/Fonts/Supplemental/Arial Bold.ttf"]:
        try:
            return ImageFont.truetype(path, px)
        except OSError:
            continue
    return ImageFont.load_default(size=px)


def add_title(img, title, colours):
    w, h = img.size
    band_top = int(h * 0.75)

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(overlay).rectangle([0, band_top, w, h], fill=(0, 0, 0, 150))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    draw = ImageDraw.Draw(img)
    lines = textwrap.wrap(title.upper(), width=16)[:2]
    font = load_font(90 if len(lines) == 1 else 72)
    line_h = font.getbbox("Ag")[3] + 12
    y = band_top + ((h - band_top) - line_h * len(lines)) // 2
    for line in lines:
        x = (w - draw.textlength(line, font=font)) // 2
        draw.text((x, y), line, font=font, fill="white")
        y += line_h
    return img


# ---------- real image model (SDXL-Turbo) ----------
_pipe = None                                                 # loaded ONCE, on first use


def get_pipe():
    global _pipe
    if _pipe is None:
        import torch                                         # heavy imports only when really needed
        from diffusers import AutoPipelineForText2Image
        print("loading image model (first time only)...")
        _pipe = AutoPipelineForText2Image.from_pretrained(
            config.IMAGE_MODEL, dtype=torch.float16, variant="fp16"
        ).to("cuda")                                         # fits fully on the GPU: no offload
    return _pipe


def generate_image(prompt, colours, seed):
    if config.IMAGE_PROVIDER == "local":
        import torch
        img = get_pipe()(prompt=prompt, num_inference_steps=2, guidance_scale=0.0,
                         width=512, height=512,
                         generator=torch.Generator("cuda").manual_seed(seed)).images[0]
        return img.resize((SIZE, SIZE), Image.LANCZOS)       # upscale to the cover size
    return make_background(colours)                          # mock


def generate_cover(state):
    vibe = state["vibe"]
    img = generate_image(state["image_prompt"], vibe["colours"], seed=state["attempt"])
    if config.TITLE_MODE == "overlay" or config.IMAGE_PROVIDER == "mock":
        img = add_title(img, vibe["title"], vibe["colours"])

    path = config.OUTPUT_DIR / state.get("run_id", "run") / f"attempt_{state['attempt']}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "JPEG", quality=90)
    print("saved cover:", path)
    return {"cover_path": str(path)}
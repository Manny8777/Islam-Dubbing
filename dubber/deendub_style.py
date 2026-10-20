"""Burned-in captions and logo in deendub.com's style: a port of drawCaption / drawMark in the DeenDub project's
app/render.js, so a video dubbed here looks like one rendered on the site.

Each caption line sits on its own rounded dark box (rgba 10,12,20 at 72%), bold off-white text (#fbfaf6) at 5.8% of
the frame width, wrapped at 84% of the width, centred about 72% down and kept above the logo. The logo sits
bottom-right on a dark rounded badge at 70% opacity. Captions and logo are drawn as PNGs and overlaid with ffmpeg.
"""
import pathlib

from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOGO = ROOT / "assets" / "deendub_watermark.png"
FONTS = ["C:/Windows/Fonts/segoeuib.ttf", "/System/Library/Fonts/SFNS.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]     # system-ui bold, as the site uses
BOX = (10, 12, 20, round(0.72 * 255))
TEXT = (0xfb, 0xfa, 0xf6, 255)


_ARABIC = __import__("re").compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")


def _vis(text):
    """Text as it is drawn. Arabic is joined into its letter forms and put right-to-left (Pillow here has no
    complex-script support of its own); other text is unchanged."""
    if not _ARABIC.search(text or ""):
        return text
    import arabic_reshaper
    from bidi.algorithm import get_display
    return get_display(arabic_reshaper.reshape(text))


def _font(size):
    for f in FONTS:
        if pathlib.Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


def _visible_logo():
    """The logo with its transparent margins trimmed (alpha > 16), plus 2 px, as visibleWatermark() does."""
    img = Image.open(LOGO).convert("RGBA")
    alpha = img.getchannel("A").point(lambda a: 255 if a > 16 else 0)
    l, t, r, b = alpha.getbbox()
    l, t = max(0, l - 2), max(0, t - 2)
    r, b = min(img.width, r + 2), min(img.height, b + 2)
    return img, img.crop((l, t, r, b))


def logo_layout(w, h):
    """(badge image, left, top) for a w x h frame (watermarkLayout + drawMark)."""
    full, vis = _visible_logo()
    size = min(w, h)
    scale = min(w * 0.34, h * 0.24) / full.width                    # the artwork's own scale, margins excluded
    lw, lh = max(1, round(vis.width * scale)), max(1, round(vis.height * scale))
    px, py = max(2, size * 0.008), max(1, size * 0.003)
    bw, bh = round(lw + px * 2), round(lh + py * 2)
    inset = size * 0.035
    left, top = round(w - bw - inset), round(h - bh - inset)
    badge = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    ImageDraw.Draw(badge).rounded_rectangle((0, 0, bw - 1, bh - 1), radius=size * 0.008, fill=(0, 0, 0, round(0.82 * 255)))
    badge.alpha_composite(vis.resize((lw, lh), Image.LANCZOS), (round(px), round(py)))
    badge.putalpha(badge.getchannel("A").point(lambda a: round(a * 0.7)))  # globalAlpha 0.7
    return badge, left, top


def wrap(font, text, max_w):
    """Greedy word wrap by measured width; a word wider than a line is split by letters (wrapCaptionLines)."""
    lines, line = [], ""
    for word in str(text).split():
        cand = f"{line} {word}" if line else word
        if font.getlength(_vis(cand)) <= max_w:
            line = cand
            continue
        if line:
            lines.append(line)
            line = ""
        for ch in word:
            if line and font.getlength(_vis(line + ch)) > max_w:
                lines.append(line)
                line = ""
            line += ch
    if line:
        lines.append(line)
    return lines


def box_text_width(w, box, scale=1.0):
    """How wide caption text may run: 84% of the frame (the site's), or the caption box set on the Output tab minus
    the dark box's own padding, never narrower than 30% of the frame."""
    if not box:
        return w * 0.84
    fs = round(w * 0.058 * scale)
    return max(w * 0.3, min(w * 0.84, box[2] - fs))


def split_lines(text, w, max_lines=2, scale=1.0, max_w=None):
    """Split a dubbed line into caption pieces of at most max_lines lines at the caption font size, so the screen
    follows the voice instead of showing the whole sentence. A piece ends early at the end of a sentence, and a
    full piece breaks after the last comma / full stop in it when there is one past its first third."""
    font, max_w = _font(round(w * 0.058 * scale)), max_w or w * 0.84
    fits = lambda ws: len(wrap(font, " ".join(ws), max_w)) <= max_lines
    pieces, cur = [], []
    for word in str(text).split():
        if cur and not fits(cur + [word]):
            cut = max((i for i, x in enumerate(cur[:-1]) if x[-1:] in ",;:.?!—" and i >= len(cur) / 3), default=None)
            if cut is not None:
                pieces.append(cur[:cut + 1])
                cur = cur[cut + 1:]
            else:
                pieces.append(cur)
                cur = []
        cur.append(word)
        if word[-1:] in ".?!" and len(" ".join(cur)) >= 16:      # a finished sentence gets its own caption
            pieces.append(cur)
            cur = []
    if cur:
        if pieces and len(cur) <= 2 and fits(pieces[-1] + cur):   # no one- or two-word leftovers
            pieces[-1] += cur
        else:
            pieces.append(cur)
    return [" ".join(p) for p in pieces] or [str(text)]


def caption_image(text, w, h, logo_top=None, center_y=None, scale=1.0, center_x=None, max_w=None):
    """(image, x, y) for one caption, or None for empty text. center_y overrides the site's default height."""
    if not str(text).strip():
        return None
    fs = round(w * 0.058 * scale)                 # scale: Settings.caption_scale (1.0 = as on the site)
    font = _font(fs)
    max_w = max_w or w * 0.84
    lines = wrap(font, text, max_w)
    lh, pad_x, pad_y = fs * 1.28, fs * 0.5, fs * 0.28
    half = ((len(lines) - 1) * lh) / 2 + fs / 2 + pad_y
    logo_top = h if logo_top is None else logo_top
    if center_y is None:
        center_y = min(h * 0.72, logo_top - min(w, h) * 0.015 - half)
    center_y = min(center_y, logo_top - min(w, h) * 0.015 - half)        # never over the logo
    base_y = center_y - ((len(lines) - 1) * lh) / 2
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # Boxes first, then text: the line boxes overlap a little, and a box drawn after a line would otherwise
    # cover its descenders (g, y, p).
    for i, ln in enumerate(lines):
        y = base_y + i * lh
        tw = min(max_w, font.getlength(_vis(ln)))
        cx = _center_x(center_x, tw, pad_x, w)
        d.rounded_rectangle((cx - tw / 2 - pad_x, y - fs / 2 - pad_y, cx + tw / 2 + pad_x, y + fs / 2 + pad_y),
                            radius=fs * 0.3, fill=BOX)
    for i, ln in enumerate(lines):
        tw = min(max_w, font.getlength(_vis(ln)))
        d.text((_center_x(center_x, tw, pad_x, w), base_y + i * lh + fs * 0.04), _vis(ln), font=font, fill=TEXT, anchor="mm")
    box = img.getbbox()
    return img.crop(box), box[0], box[1]


def _center_x(center_x, tw, pad_x, w):
    """Middle of a caption line: the caption box's middle (or the frame's), kept fully inside the frame."""
    cx = w / 2 if center_x is None else center_x
    return min(max(cx, tw / 2 + pad_x + 2), w - tw / 2 - pad_x - 2)


def overlays(job, cues, w, h, captions=True, logo=True, center_y=None, scale=1.0, center_x=None, max_w=None):
    """Write the PNGs and return [(png path, x, y, start, end or None)]. The logo stays on the whole video."""
    out_dir = job.path("work", "deendub_overlays")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()
    items, logo_top = [], None
    if logo and LOGO.exists():
        badge, left, top = logo_layout(w, h)
        p = out_dir / "logo.png"
        badge.save(p)
        items.append((p, left, top, None, None))
        logo_top = top
    if captions:
        for i, (t1, t2, en, _ar) in enumerate(cues):
            cap = caption_image(en, w, h, logo_top, center_y, scale, center_x, max_w)
            if cap:
                p = out_dir / f"cue_{i:04d}.png"
                cap[0].save(p)
                items.append((p, cap[1], cap[2], t1, t2))
    return items

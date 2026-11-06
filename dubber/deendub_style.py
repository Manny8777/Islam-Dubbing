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
HIGHLIGHT = (0xff, 0xa5, 0x1f, 255)      # the word being spoken (owner's reference video, 2026-11-02)


_ARABIC = __import__("re").compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")


def _vis(text):
    """Text as it is drawn. Arabic is joined into its letter forms and put right-to-left (Pillow here has no
    complex-script support of its own); other text is unchanged."""
    if not _ARABIC.search(text or ""):
        return text
    import arabic_reshaper
    from bidi.algorithm import get_display
    return get_display(arabic_reshaper.reshape(text))


CJK_FONTS = ["C:/Windows/Fonts/msyhbd.ttc", "/System/Library/Fonts/PingFang.ttc",
             "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]       # bold, like the Latin caption font
_CJK = __import__("re").compile(r"[\u3000-\u30ff\u3400-\u9fff\uf900-\ufaff\uff00-\uffef]")
CJK_NO_START = "，。！？；：、）」』”’》"          # punctuation that never begins a Chinese line


def is_cjk(text):
    return bool(_CJK.search(str(text or "")))


def _font(size, text=""):
    for f in (CJK_FONTS if is_cjk(text) else []) + FONTS:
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
    if is_cjk(text):                  # Chinese has no spaces: wrap by character, keeping punctuation on its line
        lines, line = [], ""
        for ch in str(text).replace(" ", ""):
            if line and ch not in CJK_NO_START and font.getlength(line + ch) > max_w:
                lines.append(line)
                line = ""
            line += ch
        return lines + [line] if line else lines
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
    font, max_w = _font(round(w * 0.058 * scale), text), max_w or w * 0.84
    cjk = is_cjk(text)
    sep = "" if cjk else " "                     # Chinese: characters, joined without spaces
    fits = lambda ws: len(wrap(font, sep.join(ws), max_w)) <= max_lines
    pieces, cur = [], []
    for word in (list(str(text).replace(" ", "")) if cjk else str(text).split()):
        if cur and not fits(cur + [word]):
            cut = max((i for i, x in enumerate(cur[:-1]) if x[-1:] in ",;:.?!—，；：。？！" and i >= len(cur) / 3), default=None)
            if cut is not None:
                pieces.append(cur[:cut + 1])
                cur = cur[cut + 1:]
            else:
                pieces.append(cur)
                cur = []
        cur.append(word)
        if word[-1:] in ".?!。？！" and len(sep.join(cur)) >= (8 if cjk else 16):   # a finished sentence: its own caption
            pieces.append(cur)
            cur = []
    if cur:
        if pieces and len(cur) <= 2 and fits(pieces[-1] + cur):   # no one- or two-word leftovers
            pieces[-1] += cur
        else:
            pieces.append(cur)
    return [sep.join(p) for p in pieces] or [str(text)]


def caption_image(text, w, h, logo_top=None, center_y=None, scale=1.0, center_x=None, max_w=None, highlight=None):
    """(image, x, y) for one caption, or None for empty text. center_y overrides the site's default height.
    highlight: the index of a word (in text.split()) drawn in HIGHLIGHT; left-to-right scripts only."""
    if not str(text).strip():
        return None
    fs = round(w * 0.058 * scale)                 # scale: Settings.caption_scale (1.0 = as on the site)
    font = _font(fs, text)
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
    plain = highlight is None or is_cjk(text) or _ARABIC.search(str(text))
    first = 0                                       # index of each line's first word in text.split()
    for i, ln in enumerate(lines):
        tw = min(max_w, font.getlength(_vis(ln)))
        cx, cy = _center_x(center_x, tw, pad_x, w), base_y + i * lh + fs * 0.04
        words = ln.split()
        if plain or not first <= highlight < first + len(words):
            d.text((cx, cy), _vis(ln), font=font, fill=TEXT, anchor="mm")
        else:                                       # the same line, word by word, so one word can be coloured
            x = cx - font.getlength(ln) / 2
            for k, word in enumerate(words):
                d.text((x, cy), word, font=font, fill=HIGHLIGHT if first + k == highlight else TEXT, anchor="lm")
                x += font.getlength(word + " ")
        first += len(words)
    box = img.getbbox()
    return img.crop(box), box[0], box[1]


SHAPED_SIZE = 1.5       # Urdu (Noto Naskh Arabic) at this many times the Latin size: Arabic-script letters sit small
                        # in the em, and the owner asked for Urdu "a bit bigger" (2026-11-02)
FONTS_DIR = ROOT / "assets" / "fonts"     # bundled fonts libass loads (Noto Naskh Arabic, SIL OFL 1.1: OFL.txt)


def bundled_fonts(dest):
    """Copy the bundled fonts next to an .ass file, for ffmpeg's fontsdir=. (a relative path, no drive colons)."""
    import shutil
    dest = pathlib.Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for f in FONTS_DIR.glob("*.ttf"):
        if not (dest / f.name).exists():
            shutil.copy(f, dest / f.name)


def shaped_masks(job, texts, w, fs, font, max_w, words=False):
    """White-on-black renders of each text by libass (HarfBuzz shaping), one per text, for scripts Pillow here
    can't shape (Urdu: Pillow has no raqm). Each text is wrapped by libass at max_w and centred. All texts
    go in one ffmpeg call: frame k of a 1 fps blank video is one render.
    words=True: returns (masks, word masks), the second a list per text of one mask per word (text.split()) with
    only that word drawn, at the same place as in the whole text: the word being spoken is coloured from it."""
    import subprocess
    if not texts:
        return ([], []) if words else []
    d = job.path("work", "shaped_captions")
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("*"):
        old.unlink()
    hgt = round(fs * 9)
    margin = max(0, round((w - max_w) / 2))
    esc = lambda t: str(t).replace("\r", "").replace("\n", " ").replace("{", "(").replace("}", ")")
    ass = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {w}", f"PlayResY: {hgt}", "WrapStyle: 0", "",
           "[V4+ Styles]",
           "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
           "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
           "MarginR, MarginV, Encoding",
           # plain strokes: a bold-like outline made Nastaliq harder to read
           f"Style: T,{font},{fs},&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,"
           # Encoding -1: libass finds each line's base direction itself. With 1, a word coloured apart (the
           # highlighted one) was moved to the far end of a right-to-left line
           f"{margin},{margin},0,-1",
           "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    frames, layout = [], []          # layout: (text index, word index or None) of each frame
    for k, t in enumerate(texts):
        ws = esc(t).split()
        # with words, the whole text carries the same per-word tags (all opaque): a tag splits libass's runs, and
        # untagged text laid out differently, so the word masks missed their words (job youtube_com_20261020-171631)
        frames.append(" ".join("{\\alpha&H00&}" + x for x in ws) if words else esc(t))
        layout.append((k, None))
        if words:
            for j in range(len(ws)):
                # every word stays in the line (so the layout is the same), all but word j fully transparent
                frames.append(" ".join(("{\\alpha&H00&}" if n == j else "{\\alpha&HFF&}") + x for n, x in enumerate(ws)))
                layout.append((k, j))
    for n, t in enumerate(frames):
        # right-to-left marks: libass lays a line out left-to-right by default, which put a closing comma or full
        # stop at the start of the Urdu line ("،سب سے…")
        ass.append(f"Dialogue: 0,{_ts(n)},{_ts(n + 0.5)},T,,0,0,0,,\u200f{t}\u200f")
    (d / "shaped.ass").write_text("\n".join(ass), encoding="utf-8-sig")
    bundled_fonts(d)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=black:s={w}x{hgt}:r=1:d={len(frames)}",
                    "-vf", "ass=shaped.ass:fontsdir=.", "-frames:v", str(len(frames)), "-start_number", "0", "m_%04d.png"],
                   cwd=d, check=True, capture_output=True)
    imgs = [Image.open(d / f"m_{n:04d}.png").convert("L") for n in range(len(frames))]
    masks = [img for img, (_k, j) in zip(imgs, layout) if j is None]
    if not words:
        return masks
    per_word = [[] for _ in texts]
    for img, (k, j) in zip(imgs, layout):
        if j is not None:
            per_word[k].append(img)
    return masks, per_word


def _ts(t):
    return f"{int(t // 3600)}:{int(t // 60 % 60):02d}:{t % 60:05.2f}"


def caption_from_mask(mask, w, h, fs, logo_top=None, center_y=None, center_x=None, highlight=None):
    """(image, x, y) for one caption drawn as libass shaped it (mask: white text on black), on the same rounded
    dark boxes, padding and position as caption_image: one box per text line."""
    if mask is None or not mask.getbbox():
        return None
    m = mask.point(lambda v: 255 if v > 40 else 0)
    rows = [y for y in range(m.height) if m.crop((0, y, m.width, y + 1)).getbbox()]
    runs, gap = [], fs * 0.35                     # a line's dots and marks belong to it: small gaps join
    for y in rows:
        if runs and y - runs[-1][1] <= gap:
            runs[-1][1] = y
        else:
            runs.append([y, y])
    pad_x, pad_y = fs * 0.5, fs * 0.28
    top, bottom = runs[0][0], runs[-1][1]
    half = (bottom - top) / 2 + pad_y
    logo_top = h if logo_top is None else logo_top
    if center_y is None:
        center_y = min(h * 0.72, logo_top - min(w, h) * 0.015 - half)
    center_y = min(center_y, logo_top - min(w, h) * 0.015 - half)
    l, _, r, _ = mask.getbbox()
    cx = _center_x(center_x, r - l, pad_x, w)
    dx, dy = round(cx - (l + r) / 2), round(center_y - (top + bottom) / 2)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    boxes = []
    for y0, y1 in runs:
        bl, _, br, _ = m.crop((0, y0, m.width, y1 + 1)).getbbox()
        boxes.append([bl - pad_x, y0 - pad_y, br + pad_x, y1 + pad_y])
    for upper, lower in zip(boxes, boxes[1:]):     # line boxes always meet, as the other languages' do: Nastaliq's
        upper[3] = lower[1] = (upper[3] + lower[1]) / 2 + 1    # tall line spacing would show the video between them
    for x0, y0, x1, y1 in boxes:
        d.rounded_rectangle((x0 + dx, y0 + dy, x1 + dx, y1 + dy), radius=fs * 0.3, fill=BOX)
    text = Image.new("RGBA", mask.size, TEXT[:3] + (0,))
    text.putalpha(mask)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    layer.paste(text, (dx, dy))
    img = Image.alpha_composite(img, layer)
    if highlight is not None:                     # the word being spoken, drawn over itself in HIGHLIGHT
        word = Image.new("RGBA", highlight.size, HIGHLIGHT[:3] + (0,))
        word.putalpha(highlight)
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        layer.paste(word, (dx, dy))
        img = Image.alpha_composite(img, layer)
    box = img.getbbox()
    return img.crop(box), box[0], box[1]


def _center_x(center_x, tw, pad_x, w):
    """Middle of a caption line: the caption box's middle (or the frame's), kept fully inside the frame."""
    cx = w / 2 if center_x is None else center_x
    return min(max(cx, tw / 2 + pad_x + 2), w - tw / 2 - pad_x - 2)


def overlays(job, cues, w, h, captions=True, logo=True, center_y=None, scale=1.0, center_x=None, max_w=None,
             shaped_font=None, word_starts=None):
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
    masks, word_masks = {}, {}
    if captions and shaped_font:        # Urdu: libass shapes the letters, the boxes are drawn here
        fs = round(w * 0.058 * scale * SHAPED_SIZE)
        texts = list(dict.fromkeys(en for _t1, _t2, en, _ar in cues if str(en).strip()))
        lit = {en for i, (_t1, _t2, en, _ar) in enumerate(cues) if (word_starts or {}).get(i)}
        whole, words = shaped_masks(job, texts, w, fs, shaped_font, max_w or w * 0.84, words=bool(lit))
        masks, word_masks = dict(zip(texts, whole)), dict(zip(texts, words))

    def draw(en, k=None):
        if shaped_font:
            hm = word_masks.get(en, [])[k] if k is not None and k < len(word_masks.get(en, [])) else None
            return caption_from_mask(masks.get(en), w, h, round(w * 0.058 * scale), logo_top, center_y, center_x, hm)
        return caption_image(en, w, h, logo_top, center_y, scale, center_x, max_w, highlight=k)

    if captions:
        for i, (t1, t2, en, _ar) in enumerate(cues):
            cap = draw(en)
            if not cap:
                continue
            starts = (word_starts or {}).get(i)
            if not starts:
                p = out_dir / f"cue_{i:04d}.png"
                cap[0].save(p)
                items.append((p, cap[1], cap[2], t1, t2))
                continue
            # karaoke: the caption as it is until its first word, then one image per word with that word in orange
            if starts[0] > t1 + 0.02:
                p = out_dir / f"cue_{i:04d}.png"
                cap[0].save(p)
                items.append((p, cap[1], cap[2], t1, starts[0]))
            for k, a in enumerate(starts):
                b = starts[k + 1] if k + 1 < len(starts) else t2
                if b - a < 0.005:
                    continue
                word = draw(en, k)
                p = out_dir / f"cue_{i:04d}_w{k:03d}.png"
                word[0].save(p)
                items.append((p, word[1], word[2], a, b))
    return items

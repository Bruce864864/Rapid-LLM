"""Drawing helpers for the Project 2 deck (python-pptx). All lengths are inches.

The look follows the UCLA Samueli presentation template: white slides, grey bold Arial
titles over a UCLA-blue rule, the school logo bottom left. The colours carry meaning and
are the same in the diagrams and in the figures (project2/plots.py):

    blue  = sliding window, local layers        gold = dense attention, global layers
    grey  = what the window does not touch
"""

from __future__ import annotations

from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

BLUE, DARK_BLUE, NAVY = "2774AE", "005587", "003B5C"
LIGHT_BLUE, PALE_BLUE, PALEST_BLUE = "8BB8E8", "DAE6F4", "EEF4FA"
GOLD, PALE_GOLD = "EBA900", "FBEFCC"
INK, GRAY, MUTED = "2B2C2E", "58595B", "898989"
RULE, PANEL, WHITE = "CDD2D9", "F4F6F9", "FFFFFF"
FONT, MONO = "Arial", "Courier New"

WIDTH, HEIGHT = 13.333, 7.5
LEFT, RIGHT = 0.45, 12.883  # content edges
ASSETS = Path(__file__).resolve().parent / "assets"
SECTIONS = ("Concept", "Model", "Results")

_ALIGN = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}
_ANCHOR = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}
_DASH = {"dash": MSO_LINE.DASH, "dot": MSO_LINE.ROUND_DOT, "sysdash": MSO_LINE.SQUARE_DOT}


def rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def new_presentation():
    """A 16:9 presentation whose theme uses Arial and the UCLA colours, so that anything
    added later in PowerPoint starts in the same look."""
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(WIDTH), Inches(HEIGHT)
    theme = prs.slide_masters[0].part.part_related_by(RT.THEME)
    xml = theme.blob.decode("utf-8")
    for old in ('typeface="Calibri Light"', 'typeface="Calibri"'):
        xml = xml.replace(old, f'typeface="{FONT}"')
    root = etree.fromstring(xml.encode("utf-8"))
    scheme = root.find(".//" + qn("a:clrScheme"))
    scheme.set("name", "UCLA")
    colors = {"dk1": INK, "lt1": WHITE, "dk2": NAVY, "lt2": PALE_BLUE, "accent1": BLUE, "accent2": GOLD,
              "accent3": DARK_BLUE, "accent4": LIGHT_BLUE, "accent5": GRAY, "accent6": NAVY, "hlink": DARK_BLUE,
              "folHlink": GRAY}
    for name, value in colors.items():
        slot = scheme.find(qn(f"a:{name}"))
        for child in list(slot):
            slot.remove(child)
        etree.SubElement(slot, qn("a:srgbClr")).set("val", value)
    theme._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
    return prs


# ----------------------------------------------------------------------------- text
def _fill_paragraph(paragraph, content, base):
    """content: a string, or a list of runs; a run is a string or (string, {options})."""
    runs = [content] if isinstance(content, (str, tuple)) else content
    for item in runs:
        string, options = (item, {}) if isinstance(item, str) else item
        style = {**base, **options}
        run = paragraph.add_run()
        run.text = string
        font = run.font
        font.name = style.get("font", FONT)
        font.size = Pt(style["size"])
        font.bold = bool(style.get("bold", False))
        font.italic = bool(style.get("italic", False))
        font.color.rgb = rgb(style.get("color", INK))
        if style.get("sub"):  # subscript
            run._r.get_or_add_rPr().set("baseline", "-25000")


def write(frame, paragraphs, *, size=16, color=INK, bold=False, align="l", anchor="t", spacing=0.0,
          line_spacing=None, margins=(0.0, 0.0, 0.0, 0.0), font=FONT, wrap=True):
    """Fill a text frame. paragraphs: a string, or a list of paragraphs; a paragraph is a string,
    a list of runs, or a dict {"runs": ..., "bullet": True, "size": ..., "align": ..., "space": pt}."""
    frame.word_wrap = wrap
    frame.auto_size = MSO_AUTO_SIZE.NONE
    frame.vertical_anchor = _ANCHOR[anchor]
    frame.margin_left, frame.margin_top, frame.margin_right, frame.margin_bottom = (Inches(m) for m in margins)
    if isinstance(paragraphs, (str, tuple)):
        paragraphs = [paragraphs]
    for index, item in enumerate(paragraphs):
        options = item if isinstance(item, dict) else {"runs": item}
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = _ALIGN[options.get("align", align)]
        paragraph.space_after = Pt(options.get("space", spacing))
        if line_spacing or options.get("line_spacing"):
            paragraph.line_spacing = options.get("line_spacing", line_spacing)
        base = {"size": options.get("size", size), "color": options.get("color", color),
                "bold": options.get("bold", bold), "font": options.get("font", font)}
        if options.get("bullet"):
            indent = options.get("indent", 0.2)
            properties = paragraph._p.get_or_add_pPr()
            properties.set("marL", str(Inches(indent)))
            properties.set("indent", str(-Inches(indent)))
            bullet_color = etree.SubElement(properties, qn("a:buClr"))
            etree.SubElement(bullet_color, qn("a:srgbClr")).set("val", options.get("bullet_color", BLUE))
            etree.SubElement(properties, qn("a:buFont")).set("typeface", "Arial")
            etree.SubElement(properties, qn("a:buChar")).set("char", "•")
        _fill_paragraph(paragraph, options["runs"], base)
    return frame


def text(target, x, y, w, h, paragraphs, *, name=None, **options):
    box = target.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    write(box.text_frame, paragraphs, **options)
    return box


# ----------------------------------------------------------------------------- shapes
def box(target, x, y, w, h, *, fill=None, line=None, line_width=1.0, shape="rect", radius=0.07, dash=None,
        name=None, label=None, **label_options):
    """A rectangle ("rect"), rounded rectangle ("round") or ellipse ("oval"), optionally with text."""
    kind = {"rect": MSO_SHAPE.RECTANGLE, "round": MSO_SHAPE.ROUNDED_RECTANGLE, "oval": MSO_SHAPE.OVAL}[shape]
    item = target.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    item.shadow.inherit = False
    if shape == "round":
        item.adjustments[0] = min(0.5, radius / max(1e-6, min(w, h)))
    if fill:
        item.fill.solid()
        item.fill.fore_color.rgb = rgb(fill)
    else:
        item.fill.background()
    if line:
        item.line.color.rgb = rgb(line)
        item.line.width = Pt(line_width)
        if dash:
            item.line.dash_style = _DASH[dash]
    else:
        item.line.fill.background()
    if name:
        item.name = name
    options = {"size": 13, "align": "c", "anchor": "m", "margins": (0.06, 0.03, 0.06, 0.03)}
    options.update(label_options)
    write(item.text_frame, label if label is not None else "", **options)
    return item


def _finish_line(item, color, width, dash, head, tail):
    item.line.color.rgb = rgb(color)
    item.line.width = Pt(width)
    if dash:
        item.line.dash_style = _DASH[dash]
    properties = item._element.spPr.get_or_add_ln()
    for tag, wanted in (("a:headEnd", head), ("a:tailEnd", tail)):  # schema order: head before tail
        if wanted:
            etree.SubElement(properties, qn(tag), {"type": "triangle", "w": "med", "len": "med"})
    return item


def line(target, x1, y1, x2, y2, *, color=GRAY, width=1.25, dash=None, arrow=False, both=False, name=None):
    """A straight line from (x1, y1) to (x2, y2); arrow=True puts a head at the end."""
    item = target.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    item.shadow.inherit = False
    if name:
        item.name = name
    return _finish_line(item, color, width, dash, both, arrow or both)


def polyline(target, points, *, color=GRAY, width=1.25, dash=None, arrow=False, name=None):
    """An open path through the points, as one shape; arrow=True puts a head at the last point."""
    emu = [(int(Inches(x)), int(Inches(y))) for x, y in points]
    builder = target.shapes.build_freeform(emu[0][0], emu[0][1])
    builder.add_line_segments(emu[1:], close=False)
    item = builder.convert_to_shape()
    item.shadow.inherit = False
    item.fill.background()
    if name:
        item.name = name
    return _finish_line(item, color, width, dash, False, arrow)


def badge(target, x, y, label, *, diameter=0.34, fill=BLUE, color=WHITE, size=13):
    """A numbered disc centred on (x, y)."""
    return box(target, x - diameter / 2, y - diameter / 2, diameter, diameter, fill=fill, shape="oval",
               label=(label, {"bold": True}), size=size, color=color, margins=(0, 0, 0, 0))


def picture(target, path, x, y, w, h, *, alt="", align="c"):
    """Fit a picture into the w x h slot at (x, y), keeping its shape. Returns (left, top, width, height)."""
    with Image.open(path) as image:
        pixels_w, pixels_h = image.size
    scale = min(w / pixels_w, h / pixels_h)
    pw, ph = pixels_w * scale, pixels_h * scale
    left = x + {"l": 0.0, "c": (w - pw) / 2, "r": w - pw}[align]
    item = target.shapes.add_picture(str(path), Inches(left), Inches(y), width=Inches(pw), height=Inches(ph))
    item._element.nvPicPr.cNvPr.set("descr", alt)
    return left, y, pw, ph


def group(target, name=None):
    item = target.shapes.add_group_shape()
    if name:
        item.name = name
    return item


# ----------------------------------------------------------------------------- tables
def _borders(cell, bottom):
    properties = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        for old in properties.findall(qn(tag)):
            properties.remove(old)
    position = 0
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        element = etree.Element(qn(tag))
        if tag == "a:lnB" and bottom:
            color, width = bottom
            element.set("w", str(int(width * 12700)))
            etree.SubElement(etree.SubElement(element, qn("a:solidFill")), qn("a:srgbClr")).set("val", color)
        else:
            element.set("w", "0")
            etree.SubElement(element, qn("a:noFill"))
        properties.insert(position, element)  # borders come before the fill in a:tcPr
        position += 1


def table(target, x, y, col_widths, rows, *, row_height=0.42, size=13, header_size=None, header_fill=BLUE,
          header_color=WHITE, aligns=None, bold_first_column=False, highlight=None, name=None):
    """A native table. rows[0] is the header. aligns: one of "l" / "c" / "r" per column.
    highlight: {row index: fill colour}. Cells may be strings or lists of runs."""
    n_rows, n_cols = len(rows), len(rows[0])
    heights = row_height if isinstance(row_height, (list, tuple)) else [row_height] * n_rows
    frame = target.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(sum(col_widths)),
                                    Inches(sum(heights)))
    if name:
        frame.name = name
    grid = frame.table
    properties = grid._tbl.tblPr
    properties.set("bandRow", "0")
    properties.set("firstRow", "1")
    for index, width in enumerate(col_widths):
        grid.columns[index].width = Inches(width)
    for index, height in enumerate(heights):
        grid.rows[index].height = Inches(height)
    aligns = aligns or ["l"] + ["c"] * (n_cols - 1)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = grid.cell(i, j)
            header = i == 0
            _borders(cell, None if header else (RULE, 0.75))
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(header_fill if header else (highlight or {}).get(i, WHITE))
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            write(cell.text_frame, value if isinstance(value, (list, tuple)) else str(value),
                  size=(header_size or size) if header else size, color=header_color if header else INK,
                  bold=header or (bold_first_column and j == 0), align=aligns[j], anchor="m",
                  margins=(0.09, 0.03, 0.09, 0.03))
    return grid


# ----------------------------------------------------------------------------- slide frames
def _logo(slide, x, y, height, dark=False):
    path = ASSETS / ("ucla_samueli_logo_white.png" if dark else "ucla_samueli_logo.png")
    if not path.exists():
        return
    with Image.open(path) as image:
        ratio = image.size[0] / image.size[1]
    item = slide.shapes.add_picture(str(path), Inches(x), Inches(y), height=Inches(height), width=Inches(height * ratio))
    item._element.nvPicPr.cNvPr.set("descr", "UCLA Samueli School of Engineering")
    item.name = "UCLA logo"


def _title(slide, string, x, y, w, h, size, anchor="b", align="l", color=GRAY):
    holder = slide.shapes.title
    holder.left, holder.top, holder.width, holder.height = Inches(x), Inches(y), Inches(w), Inches(h)
    write(holder.text_frame, string, size=size, color=color, bold=True, anchor=anchor, align=align)
    return holder


def content_slide(prs, title, *, section=None, number=None, title_size=None):
    """Title above the blue rule, logo, section tracker and page number below. Returns the slide."""
    slide = prs.slides.add_slide(prs.slide_layouts[5])  # "Title Only"
    size = title_size or (28 if len(title) <= 56 else 26 if len(title) <= 62 else 24)
    _title(slide, title, LEFT, 0.2, RIGHT - LEFT, 0.78, size)
    line(slide, LEFT, 1.04, RIGHT, 1.04, color=BLUE, width=2.25, name="Title rule")
    _logo(slide, LEFT, 6.985, 0.3)
    if section is not None:
        runs = []
        for index, label in enumerate(SECTIONS):
            if index:
                runs.append(("   •   ", {"color": RULE}))
            runs.append((label, {"color": BLUE, "bold": True} if label == section else {"color": MUTED}))
        if section not in SECTIONS:
            runs = [(section, {"color": MUTED})]
        text(slide, 4.67, 7.02, 4.0, 0.26, [runs], size=10.5, align="c", anchor="m", name="Section")
    if number is not None:
        text(slide, RIGHT - 0.8, 7.02, 0.8, 0.26, str(number), size=11, color=MUTED, align="r", anchor="m",
             name="Slide number")
    return slide


def opener_slide(prs, title, subtitle):
    """The template's opener: logo top left, the title between two blue rules."""
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    _logo(slide, 0.62, 0.55, 0.52)
    line(slide, 0.62, 2.0, WIDTH - 0.62, 2.0, color=BLUE, width=3.0, name="Rule")
    _title(slide, title, 0.62, 2.12, WIDTH - 1.24, 0.95, 42, anchor="m")
    text(slide, 0.62, 3.05, WIDTH - 1.24, 0.6, subtitle, size=21, color=GRAY, anchor="m", name="Subtitle")
    line(slide, 0.62, 3.85, WIDTH - 0.62, 3.85, color=BLUE, width=3.0, name="Rule")
    return slide


def closing_slide(prs, title):
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    _title(slide, title, 0.62, 1.3, WIDTH - 1.24, 0.95, 42, anchor="b", align="c")
    line(slide, 0.62, 2.35, WIDTH - 0.62, 2.35, color=BLUE, width=3.0, name="Rule")
    _logo(slide, LEFT, 6.985, 0.3)
    return slide


def notes(slide, string: str) -> None:
    slide.notes_slide.notes_text_frame.text = string


def emu_inches(value) -> float:
    return Emu(value).inches

"""Use editable Unicode Greek text in the installed Symbol typeface."""

from pathlib import Path
import re
from tempfile import TemporaryDirectory

from fontTools import subset
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables._c_m_a_p import CmapSubtable
import matplotlib as mpl
from matplotlib.cbook import _get_data_path
from matplotlib.font_manager import FontProperties, findfont, fontManager
from matplotlib.ft2font import FT2Font
from matplotlib.mathtext import MathTextParser


ALIAS = "Matplotlib Symbol Greek"
GREEK_TO_LEGACY = {"Δ": 0xF044, "Σ": 0xF053, "θ": 0xF071}


def use_symbol():
    """Select a temporary Unicode-mapped glyph subset of the installed font.

    The original Symbol outlines are retained. The returned temporary directory
    must remain alive through export. Only the usual in-document subset is embedded.
    """
    source = findfont(FontProperties(family="Symbol"), fallback_to_default=False)
    temporary = TemporaryDirectory(prefix="glutamate_symbol_", ignore_cleanup_errors=True)
    target = Path(temporary.name) / "symbol_greek.ttf"
    with TTFont(source) as font:
        if font["OS/2"].fsType & (0x0002 | 0x0100 | 0x0200):
            raise RuntimeError("The installed Symbol font does not permit subset embedding.")
        legacy = font["cmap"].getcmap(3, 0).cmap
        cmap = CmapSubtable.newSubtable(4)
        cmap.platformID, cmap.platEncID, cmap.language = 3, 1, 0
        cmap.cmap = {ord(character): legacy[index] for character, index in GREEK_TO_LEGACY.items()}
        font["cmap"].tables = [cmap]
        names = font["name"]
        for name_id, value in ((1, ALIAS), (2, "Regular"), (4, ALIAS), (6, "SymbolMT")):
            names.setName(value, name_id, 3, 1, 1033)
        options = subset.Options()
        options.drop_tables.append("meta")
        area = subset.Subsetter(options=options)
        area.populate(unicodes=cmap.cmap)
        area.subset(font)
        font.save(target)
    fontManager.addfont(target)
    renderer_font = FT2Font(str(target))
    if renderer_font.family_name != ALIAS or not all(
        renderer_font.get_char_index(ord(character)) for character in GREEK_TO_LEGACY
    ):
        raise RuntimeError("The Symbol Greek glyphs are not available to the renderer.")
    mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.sf": ALIAS,
                          "mathtext.rm": "Arial", "mathtext.it": "Arial:italic"})
    return temporary


def greek(character):
    """Select the Symbol glyph in a mathtext expression."""
    if character not in GREEK_TO_LEGACY:
        raise ValueError(f"Unsupported Symbol Greek character {character!r}")
    return r"\mathsf{" + character + "}"


def inline_greek(character):
    """Select the Symbol glyph in otherwise non-mathematical label text."""
    return "$" + greek(character) + "$"


def finish_svg(path):
    """Reference the installed Symbol with a Unicode fallback in editable SVG."""
    path = Path(path)
    svg = path.read_text(encoding="utf-8")
    if ALIAS not in svg:
        raise RuntimeError("The SVG has no Symbol Greek text.")
    svg = svg.replace(f"'{ALIAS}'", "'Symbol', 'Arial', sans-serif")
    svg = outline_widehat(svg)
    path.write_text(svg, encoding="utf-8")


def outline_widehat(svg):
    """Draw the decorative math accent independently of a viewer's cmex10 font."""
    if "'cmex10'" not in svg:
        return svg
    span = re.compile(
        r'<text>\s*<tspan x="([\d.\-]+)" y="([\d.\-]+)" style="font-size: '
        r'([\d.]+)px; font-family: \'cmex10\'; fill: (#[\da-f]+)">d</tspan>'
    )
    with TTFont(_get_data_path("fonts/ttf/cmex10.ttf")) as font:
        glyphs = font.getGlyphSet()
        widehat = SVGPathPen(glyphs)
        glyphs[font.getBestCmap()[ord("d")]].draw(widehat)
        unit_size = font["head"].unitsPerEm

    def draw(match):
        x, y, size, fill = match.groups()
        scale = float(size) / unit_size
        return (
            f'<path d="{widehat.getCommands()}" transform="translate({x} {y}) '
            f'scale({scale:.9g} {-scale:.9g})" fill="{fill}"/>\n     <text>'
        )

    revised, count = span.subn(draw, svg)
    if count != 1:
        raise RuntimeError("Expected one wide hat accent in the SVG.")
    return revised


def release_symbol(temporary):
    """Close the cached FreeType references before removing the temporary font."""
    from matplotlib.font_manager import _get_font

    MathTextParser._parse_cached.cache_clear()
    _get_font.cache_clear()
    temporary.cleanup()

#!/usr/bin/env python3
"""Say how much memory and time PDFium will need to draw one page, without drawing the page.

    python3 -I page_cost.py FILE PAGE [--dpi 200] [--max-mb 1024] [--max-seconds 20]     PAGE starts at 1

    from page_cost import look, estimate, advise
    facts = look("plan.pdf", 1)             # reads the page once, about 10 ms for a normal page
    estimate(facts, 200)                    # {"mb": ..., "seconds": ..., "sure": ..., "largest": [...], "unsure": [...]}
    advise(facts, 200, max_mb=1024, max_seconds=20)      # draw, draw smaller, or refuse, with a sentence

Needs Python 3.11 or newer and pypdf 7.4.2 or newer. PDFium is not used here: PDFium already unpacks and
reads the whole page when the page is opened, and that step alone can use up the memory.

"mb" is the highest memory of a process that opens the file with pypdfium2 and calls page.render(scale=dpi/72),
Python included. "seconds" is processor time. The numbers in MODEL_... were measured, see README.md.

The program never unpacks a picture. Page contents are unpacked with a limit (LIMITS), every loop ends at a limit
for time, and each part of a page (form) is read only once. If a limit is reached, "sure" is False: treat the page
as heavy. Start this program in a process of its own too, with 512 MB: the last wall is outside of the program.
"""
import argparse
import json
import math
import re
import sys
import time
import zlib
from operator import sub

LIMITS = {
    "seconds": 8.0,                    # time for one page
    "content_bytes": 100_000_000,      # unpacked contents of the page and its forms together
    "stream_bytes": 60_000_000,        # one unpacked stream
    "forms": 20_000,                   # different forms
    "pages": 50_000,                   # pages and branches of the page tree
    "depth": 40,                       # forms in forms. PDFium stops at about the same level
    "numbers": 1_500_000,              # coordinates that are read for the size of paths. After that a sample is used
}

# Measured with pypdfium2 5.16.0 (PDFium 161.0.8216.0), see README.md. Bytes, or seconds of processor time.
MODEL_BYTES = {
    "content": 2.16, "segments": 18.3, "paths": 273.0, "letters": 29.2, "texts": 718.0, "saves": 164.0,
    "fonts": 3.41,
}
MODEL_SECONDS = {
    "jpeg_bytes": 2.85e-09, "jpeg": 1.36e-09, "jpeg_all": 7.07e-10, "progressive": 2.56e-09,
    "jpx_bytes": 1.45e-07, "jpx": 1.11e-08, "jbig2": 7.12e-10, "ccitt": 5.82e-10, "flate": 7.53e-10,
    "predictor": 9.92e-10, "convert": 1.88e-09, "cmyk": 2.07e-08, "icc": 1.39e-08, "mask": 2.1e-09,
    "page": 2.62e-09, "saves": 1.64e-07, "fonts": 7.59e-09, "content": 1.24e-09, "segments": 7.05e-07,
    "paths": 2.01e-06, "letters": 1.26e-07, "texts": 4.77e-06, "clips": 5.49e-06, "tiles": 6.16e-08,
    "draws": 0.00012, "dashes": 1.26e-07, "stroke": 4.19e-08, "path_box": 1.68e-08, "fill": 9.2e-10,
    "letter_box": 1.17e-09, "clip": 5.15e-10, "group": 2.49e-09, "blend": 5.53e-09, "soft": 2.02e-09,
    "redraw": 1.49e-08, "redraw_lines": 1.06e-07, "redraw_tests": 1.05e-08, "tile": 1.28e-09, "shade": 2.89e-09,
    "shade_round": 3.19e-08, "picture_out": 3.11e-09, "clip_new": 4.93e-10,
}

GiB = 1 << 30
HUGE = 60_000_000                      # PDFium keeps an unpacked picture in memory only below this size
NUMBER = rb"[-+.\d]++"
TOKEN = re.compile(rb"""
    \[(?P<line>(?:[^()\[\]]++|\((?:[^()\\]++|\\.)*+\))*+)\]\s*+TJ   # a line of text in pieces
  | (?P<text>\((?:[^()\\]++|\\.)*+\)?)                                   # a text. The end is optional: no second look
  | (?P<hex><[0-9A-Fa-f\s]*+>)
  | %[^\r\n]*+
  | \[(?P<dash>[^\[\]()<>]{0,300}+)\]\s*+[-+.\d]*+\s++d(?![\w*])
  | (?<![^\s\])>])(?:
        (?P<path>(?:(?:""" + NUMBER + rb"""\s++){0,6}+(?:re|[mlcvyh])(?![\w*'"/(.])\s*+)++)
      | (?P<matrix>(?:""" + NUMBER + rb"""\s++){6}+(?:cm|Tm)(?!\w))
      | (?P<saves>(?:q\s++){2,}+)
      | (?P<returns>(?:Q\s++){2,}+)
      | (?P<move>(?:"""  + NUMBER + rb"""\s++){2}+(?:Td|TD)(?!\w))
      | (?P<op>BT|q|Q|W\*?|n|S|s|f\*?|F|B\*?|b\*?|BI|ET|EMC|BMC|BDC|rg|g|k|scn?)(?![\w*])
      | (?:""" + NUMBER + rb"""\s++){1,50}+                              # the rest is skipped in large steps
      | [^\s()<>\[\]/%]{40,}+
      )
  | /OC\s*+/(?P<layer>[^\s/<>\[\](){}%]*+)\s*+BDC
  | /(?P<name>[^\s/<>\[\](){}%]*+)\s++(?:(?P<size>""" + NUMBER + rb""")\s++(?=Tf))?+(?P<use>Do|gs|sh|scn|SCN|Tf)(?!\w)
  | /[^\s/<>\[\](){}%]*+ | \[{2,}+ | <{2,}+ | >{2,}+ | \){2,}+
""", re.X | re.S)
LETTERS = bytes(32 if chr(c).isalpha() else c for c in range(256))
FILTERS = {"/Fl": "/FlateDecode", "/DCT": "/DCTDecode", "/CCF": "/CCITTFaxDecode", "/A85": "/ASCII85Decode",
           "/AHx": "/ASCIIHexDecode", "/LZW": "/LZWDecode", "/RL": "/RunLengthDecode"}
CODECS = {"/DCTDecode": "jpeg", "/JPXDecode": "jpx", "/JBIG2Decode": "jbig2", "/CCITTFaxDecode": "ccitt"}

# What is added up. The last word says how a value grows with the resolution: not at all, with the side, with the area.
SUMS = ("content n", "segments n", "paths n", "letters n", "texts n", "clips n", "groups n", "tiles n", "draws n", "dashes n", "stroke side",
        "path_box side", "fill area", "letter_box area", "clip area", "group area", "blend area", "soft area", "redraw area", "redraw_lines n", "redraw_tests n", "tile area", "shade area", "shade_round area", "picture_out area",
        "scaled n")
INDEX = {entry.split()[0]: number for number, entry in enumerate(SUMS)}
GROWS = [{"n": 0, "side": 1, "area": 2}[entry.split()[1]] for entry in SUMS]


class TooMuch(Exception):
    """A limit of this program was reached."""


class Refused(Exception):
    """The file or the page cannot be read."""


def times(one, two):
    a, b, c, d, e, f = one
    g, h, i, j, k, l = two
    return (a * g + b * i, a * h + b * j, c * g + d * i, c * h + d * j, e * g + f * i + k, e * h + f * j + l)


def box_of(box, m):
    x0, y0, x1, y1 = box
    xs = [x * m[0] + y * m[2] + m[4] for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
    ys = [x * m[1] + y * m[3] + m[5] for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
    return min(xs), min(ys), max(xs), max(ys)


def cut(one, two):
    x0, y0, x1, y1 = max(one[0], two[0]), max(one[1], two[1]), min(one[2], two[2]), min(one[3], two[3])
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else (x0, y0, x0, y0)


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def number(value, other=0.0):
    try:
        value = float(value)
        return value if math.isfinite(value) else other
    except (TypeError, ValueError, OverflowError):
        return other


def numbers(values, count):
    try:
        found = [float(value.get_object()) for value in list(values.get_object())[:count]]
    except Exception:
        return None
    return found if len(found) == count and all(map(math.isfinite, found)) else None


def entry(holder, *names):
    """The entry of a dictionary, without an error for anything that is not there."""
    for name in names:
        try:
            holder = holder.get(name)
            holder = holder.get_object() if holder is not None else None
        except Exception:
            return None
        if holder is None:
            return None
    return holder


class State:
    __slots__ = ("m", "clip", "box", "mask_area", "blend", "smask", "alpha", "fill", "font", "text", "dash", "direct")

    def copy(self):
        new = State.__new__(State)
        for name in State.__slots__:
            setattr(new, name, getattr(self, name))
        return new


class Look:
    """Read one page."""

    def __init__(self, reader, page, limits):
        self.limits, self.ends = limits, time.monotonic() + limits["seconds"]
        self.bytes_left, self.numbers_left = limits["content_bytes"], limits["numbers"]
        self.sums, self.unsure = [0.0] * len(SUMS), []
        self.pictures, self.forms, self.streams, self.profiles = {}, {}, {}, {}
        self.peak_group = self.peak_clip = self.peak_tile = 0.0        # square points at the same time
        self.lines = self.saves = self.loose = 0
        self.last_clip, self.clip_number, self.font_bytes, self.fonts = 0, 0, 0, set()
        self.drawn, self.grid = [], None                           # what is already on the page, for effects that need it again
        self.reach = None                                          # the box around everything that was painted
        self.hidden_layers = self.layers_off(reader)
        self.page_size(page)
        state = State()
        state.m, state.clip, state.box, state.mask_area = (1, 0, 0, 1, 0, 0), 0, self.box, 0.0
        state.blend, state.smask, state.alpha, state.fill, state.font, state.text = False, None, 1.0, None, 1.0, (1, 0, 0, 1, 0, 0)
        state.dash, state.direct = 0.0, True
        try:
            self.contents(self.page_content(page), entry(page, "/Resources"), state, 0)
            self.notes(page, state)
        except TooMuch as reason:
            self.unsure.append(str(reason))
        except RecursionError:
            self.unsure.append("parts inside parts")

    # ---------------------------------------------------------------- the page

    def page_size(self, page):
        """The same size as PDFium: crop box inside the page box, letter size for a box that is no box. No /UserUnit."""
        def read(name):
            box = numbers(entry(page, name), 4) if entry(page, name) is not None else None
            if box is None:
                return None
            box = (min(box[0], box[2]), min(box[1], box[3]), max(box[0], box[2]), max(box[1], box[3]))
            return box if area(box) > 0 else None
        media = read("/MediaBox") or (0.0, 0.0, 612.0, 792.0)
        crop = read("/CropBox")
        self.box = cut(crop, media) if crop else media
        self.width, self.height = self.box[2] - self.box[0], self.box[3] - self.box[1]
        if int(number(entry(page, "/Rotate"))) // 90 % 2:
            self.width, self.height = self.height, self.width
        self.user_unit = number(entry(page, "/UserUnit"), 1.0) or 1.0

    def layers_off(self, reader):
        """The layers that are switched off. PDFium does not draw them."""
        off = set()
        try:
            layers = entry(reader.trailer, "/Root", "/OCProperties")
            shown = entry(layers, "/D")
            if entry(shown, "/BaseState") == "/OFF":
                off = {item.idnum for item in entry(layers, "/OCGs") or []}
                off -= {item.idnum for item in entry(shown, "/ON") or []}
            off |= {item.idnum for item in entry(shown, "/OFF") or []}
        except Exception:
            pass
        return off

    def hidden(self, holder, name):
        """True if this layer, or each layer of this set of layers, is off."""
        if not self.hidden_layers or holder is None:
            return False
        try:
            raw = holder.raw_get(name)
            if getattr(raw, "idnum", None) in self.hidden_layers:
                return True
            group = raw.get_object()
            if group.get("/Type") != "/OCMD":
                return False
            members = group.raw_get("/OCGs")
            members = [members] if hasattr(members, "idnum") and hasattr(members.get_object(), "keys") else members.get_object()
            off = [getattr(member, "idnum", None) in self.hidden_layers for member in members]
            policy = group.get("/P", "/AnyOn")
            return bool(off) and {"/AllOn": any(off), "/AnyOff": not any(off), "/AllOff": not all(off)}.get(policy, all(off))
        except Exception:
            return False

    def page_content(self, page):
        content = entry(page, "/Contents")
        if content is None:
            return b""
        parts = content if isinstance(content, list) else [content]
        return b"\n".join(self.unpack(part.get_object()) for part in parts)

    def unpack(self, stream):
        """The unpacked bytes of a stream, within the limits."""
        if time.monotonic() > self.ends:
            raise TooMuch("the time for the estimate is over")
        if not hasattr(stream, "get_data"):
            return b""
        try:
            data = stream.get_data()
            if hasattr(stream, "decoded_self"):
                stream.decoded_self = None                         # do not keep it twice
        except Exception as error:
            if "Limit" in type(error).__name__ or "limit" in str(error).lower() or isinstance(error, MemoryError):
                raise TooMuch("a page content is larger than %d MB when it is unpacked" % (self.limits["stream_bytes"] // 1000000))
            self.unsure.append("a page content cannot be unpacked")
            return b""
        self.bytes_left -= len(data)
        if self.bytes_left < 0:
            raise TooMuch("the page contents are larger than %d MB when they are unpacked" % (self.limits["content_bytes"] // 1000000))
        return data

    def notes(self, page, state):
        """Comments, stamps and form fields are drawn like forms."""
        notes = entry(page, "/Annots")
        for note in (notes if isinstance(notes, list) else [])[:5000]:
            note = note.get_object()
            if not hasattr(note, "get") or int(number(entry(note, "/F"))) & 2 or entry(note, "/Subtype") == "/Popup":
                continue
            look = entry(note, "/AP", "/N")
            if look is not None and not hasattr(look, "get_data"):
                look = entry(look, str(entry(note, "/AS")))
            place, box = numbers(entry(note, "/Rect"), 4) if entry(note, "/Rect") is not None else None, None
            if look is None or not hasattr(look, "get_data") or place is None:
                continue
            box = numbers(entry(look, "/BBox"), 4) if entry(look, "/BBox") is not None else None
            if box is None or box[2] == box[0] or box[3] == box[1]:
                continue
            new = state.copy()
            wide, high = abs(place[2] - place[0]) / abs(box[2] - box[0]), abs(place[3] - place[1]) / abs(box[3] - box[1])
            new.m = (wide, 0, 0, high, min(place[0], place[2]) - box[0] * wide, min(place[1], place[3]) - box[1] * high)
            self.form(look, new, 1, None)

    # ---------------------------------------------------------------- the commands of a content

    def add(self, name, value):
        self.sums[INDEX[name]] += value

    def contents(self, data, resources, state, depth):
        """Follow the commands of one content. Returns the group memory that is needed at the same time, in square points."""
        self.add("content", len(data))
        if len(data) > 20000:                                      # very long lists stay in memory as a whole
            self.loose += 14 * sum(len(found[0]) for found in re.finditer(rb"\[[^\[\]()\x00-\x08\x0e-\x1f\x7f-\xff]{20000,}+", data))
            if data.count(b"[") - data.count(b"]") > 1000:
                self.unsure.append("a page content is damaged")
        sums, stack, blocks, clip_next, hidden, marks = self.sums, [], [], False, 0, []
        names, inner, count, layers = {}, 0.0, 0, entry(resources, "/Properties")
        place = 0
        while True:
            jump = None
            for match in TOKEN.finditer(data, place):
                kind = match.lastgroup
                count += 1
                if not count & 1023 and time.monotonic() > self.ends:
                    done = max(1, match.end())
                    raise TooMuch("the time for the estimate is over after %d %% of a content" % (100 * done // max(1, len(data))))
                if kind == "path":
                    blocks.append(match.span())
                elif kind == "op":
                    op = match["op"]
                    if op == b"q":
                        stack.append(state)
                        state = state.copy()
                        if len(stack) > self.saves:
                            self.saves = len(stack)
                    elif op == b"Q":
                        if stack:
                            state = stack.pop()
                    elif op in b"W*":
                        clip_next = True
                    elif op in (b"n", b"S", b"s", b"f", b"f*", b"F", b"B", b"B*", b"b", b"b*"):
                        if blocks:
                            inner = max(inner, self.path(data, blocks, op, state, clip_next, hidden, resources, depth))
                            blocks = []
                        clip_next = False
                    elif op in (b"rg", b"g", b"k", b"sc", b"scn"):
                        state.fill = None
                    elif op == b"BT":
                        state.text = (1, 0, 0, 1, 0, 0)
                    elif op == b"EMC":
                        if marks:
                            hidden -= marks.pop()
                    elif op in (b"BDC", b"BMC"):
                        marks.append(0)
                    elif op == b"BI":
                        jump = self.inline(data, match.end(), state, hidden)
                        break
                elif kind == "matrix":
                    values = match["matrix"].split()
                    try:
                        m = tuple(map(float, values[:6]))
                    except ValueError:
                        continue
                    if values[6] == b"cm":
                        state.m = times(m, state.m)
                    else:
                        state.text = m
                elif kind == "move":
                    x, y = match["move"].split()[:2]
                    try:
                        x, y, t = float(x), float(y), state.text
                    except ValueError:
                        continue
                    state.text = (t[0], t[1], t[2], t[3], x * t[0] + y * t[2] + t[4], x * t[1] + y * t[3] + t[5])
                elif kind in ("text", "hex"):
                    if not hidden:
                        inner = max(inner, self.letters((len(match[0]) - 2) / (1 if kind == "text" else 2), state, resources, depth))
                elif kind == "line":
                    if not hidden:
                        line = match["line"]
                        count = len(line.translate(None, b"0123456789.-+ \r\n()<>" if b"(" in line else b" \r\n<>"))
                        inner = max(inner, self.letters(count if b"(" in line else count / 2, state, resources, depth))
                elif kind == "use":
                    use, name = match["use"], match["name"]
                    if use == b"Tf":
                        state.font = abs(number(match["size"], 1.0))
                        self.font(resources, name)
                        continue
                    if use == b"Do":
                        thing = names.get(name)
                        if thing is None:
                            try:
                                holder = entry(resources, "/XObject")
                                thing = names[name] = (entry(holder, "/" + name.decode("latin-1")), holder)
                            except Exception:
                                continue
                        thing = thing[0]
                        if not hidden and thing is not None and not self.hidden(thing, "/OC"):
                            if entry(thing, "/Subtype") == "/Image":
                                inner = max(inner, self.picture(thing, state, resources, depth))
                            elif hasattr(thing, "get_data"):
                                inner = max(inner, self.form(thing, state, depth + 1, resources))
                    elif use == b"gs":
                        self.graphics(entry(resources, "/ExtGState", "/" + name.decode("latin-1")), state)
                    elif use == b"sh":
                        if not hidden:
                            self.shade(state, state.box, entry(resources, "/Shading", "/" + name.decode("latin-1")))
                    elif use == b"scn":
                        state.fill = name
                elif kind == "dash":
                    values = [abs(number(value)) for value in match["dash"].split()[:20]]
                    state.dash = sum(values) / len(values) if values else 0.0
                elif kind == "layer":
                    off = self.hidden(layers, "/" + match["layer"].decode("latin-1"))
                    marks.append(1 if off else 0)
                    hidden += marks[-1]
                elif kind == "saves":
                    more = match["saves"].count(b"q")
                    self.saves = max(self.saves, len(stack) + more)
                    stack.extend([state] * min(more, 100000))
                    state = state.copy()
                elif kind == "returns":
                    for _ in range(min(match["returns"].count(b"Q"), len(stack))):
                        state = stack.pop()
            if jump is None:
                break
            place = jump
        self.loose = max(self.loose, sum(end - start for start, end in blocks))     # a path that is never painted
        return inner

    def graphics(self, settings, state):
        if settings is None:
            return
        blend = entry(settings, "/BM")
        if blend is not None:
            blend = blend[0] if isinstance(blend, list) and blend else blend
            state.blend = blend not in ("/Normal", "/Compatible")
        if entry(settings, "/ca") is not None:
            state.alpha = number(entry(settings, "/ca"), 1.0)
        mask = entry(settings, "/SMask")
        if mask is not None:
            group = entry(mask, "/G") if hasattr(mask, "get") else None
            state.smask = (group, state.m) if group is not None and hasattr(group, "get_data") else None

    def painted(self, box, state, depth, resources, whole=False, ink=None, lines=0, open_group=False):
        """Each painted thing: a changed clip is made again, and an effect needs a picture of its own."""
        sums = self.sums
        if box[2] > box[0]:
            old = self.reach
            self.reach = box if old is None else (min(old[0], box[0]), min(old[1], box[1]), max(old[2], box[2]), max(old[3], box[3]))
        if state.clip != self.last_clip:
            self.last_clip = state.clip
            if state.mask_area:
                sums[INDEX["clips"]] += 1
                sums[INDEX["clip"]] += state.mask_area
                self.peak_clip = max(self.peak_clip, area(state.box))
        size = area(box)
        if state.blend and state.direct and size:
            self.redraw(box)
        if box[2] > box[0]:
            self.drawn.append((box, size if ink is None else ink, lines))
        if not (state.blend or state.smask or whole):
            return 0.0
        sums[INDEX["groups"]] += 1
        sums[INDEX["group"]] += size
        need = (7 if open_group else 4) * size                     # bytes, if one point were one pixel. Not isolated: also a copy of the page
        if state.blend:
            sums[INDEX["blend"]] += size
            need = 19 * size
        if state.smask:
            sums[INDEX["soft"]] += size
            new = state.copy()
            (group, new.m), new.smask, new.blend, new.box = state.smask, None, False, box
            need += self.form(group, new, depth + 1, resources, mask=True)
        self.peak_group = max(self.peak_group, need)
        return need

    CELLS = 24

    def redraw(self, box):
        """For a blended thing, PDFium draws everything again that is below the box. Many of them on one place: a very slow page."""
        cells = self.CELLS
        if self.grid is None:
            self.grid, self.under = [[0.0, 0.0] for _ in range(cells * cells)], 0
        x, y, wide, high = self.box[0], self.box[1], (self.box[2] - self.box[0]) / cells, (self.box[3] - self.box[1]) / cells
        if not wide * high:
            return

        def covered(place):
            left, right = max(0, int((place[0] - x) / wide)), min(cells - 1, int((place[2] - x) / wide))
            low, top = max(0, int((place[1] - y) / high)), min(cells - 1, int((place[3] - y) / high))
            return [self.grid[row * cells + column] for row in range(low, top + 1) for column in range(left, right + 1)]
        for place, ink, lines in self.drawn:
            under = covered(place)
            if under:
                share = max(len(under) * wide * high, area(place))
                for cell in under:
                    cell[0] += ink / share                         # how many layers lie on this cell
                    cell[1] += lines / len(under)
        self.under += len(self.drawn)
        self.drawn = []
        if time.monotonic() > self.ends:
            raise TooMuch("the time for the estimate is over")
        under = covered(box)
        if under:
            self.add("redraw", area(box) * sum(cell[0] for cell in under) / len(under))
            self.add("redraw_lines", sum(cell[1] for cell in under) * min(1.0, 2 * area(box) / (len(under) * wide * high)))
        self.add("redraw_tests", self.under)

    def path(self, data, blocks, op, state, clip_next, hidden, resources, depth):
        sums, start, end = self.sums, blocks[0][0], blocks[-1][1]
        if op == b"n" and not clip_next:
            self.loose = max(self.loose, end - start)
            return 0.0                                             # not kept by PDFium
        text = data[start:end] if end - start < 20 * sum(b - a for a, b in blocks) else b" ".join(data[a:b] for a, b in blocks[:50])
        rectangles = text.count(b"re")
        segments = text.count(b"l") + 3 * text.count(b"c") + 3 * text.count(b"v") + 3 * text.count(b"y") + 5 * rectangles + 1
        share = 1.0
        if self.numbers_left < len(text) // 5 and len(text) > 400:
            share, text = len(text) / 400, text[:400]
            rectangles = text.count(b"re")
        try:
            values = list(map(float, text.translate(LETTERS).split()))
        except ValueError:
            values = [number(value) for value in text.translate(LETTERS).split()]
        self.numbers_left -= len(values)
        length, straight = 0.0, False
        if rectangles and len(values) >= 4 and rectangles * 4 >= len(values) - 3:
            xs, ys, ws, hs = values[0::4], values[1::4], values[2::4], values[3::4]
            box = (min(map(min, xs, map(sum, zip(xs, ws)))), min(map(min, ys, map(sum, zip(ys, hs)))),
                   max(map(max, xs, map(sum, zip(xs, ws)))), max(map(max, ys, map(sum, zip(ys, hs))))) if hs else (0, 0, 0, 0)
            length = 2 * (sum(map(abs, ws)) + sum(map(abs, hs)))
            filled = sum(abs(w * h) for w, h in zip(ws, hs))
            straight = rectangles == 1
        else:
            xs, ys = values[0::2], values[1::2]
            if not ys:
                return 0.0
            box = (min(xs), min(ys), max(xs), max(ys))
            across, up = list(map(sub, xs[1:], xs)), list(map(sub, ys[1:], ys))
            length = sum(map(abs, across)) + sum(map(abs, up))
            filled = area(box)
            straight = 4 <= len(ys) <= 5 and all(not a or not b for a, b in zip(across, up))
        m = state.m
        scale = abs(m[0] * m[3] - m[1] * m[2])
        shown = cut(box_of(box, m), state.box)
        if clip_next:
            self.clip_number += 1
            state.clip = self.clip_number
            state.box = shown
            if not (straight and (abs(m[1]) + abs(m[2]) < 1e-6 or abs(m[0]) + abs(m[3]) < 1e-6)):
                state.mask_area += area(shown)
        if op == b"n":
            return 0.0
        sums[INDEX["segments"]] += segments
        sums[INDEX["paths"]] += 1
        if hidden:
            return 0.0
        if shown[0] == shown[2] == shown[1] or shown[2] < state.box[0] or shown[0] > state.box[2]:
            return 0.0
        side = math.sqrt(scale)
        if op not in (b"f", b"F", b"f*"):
            sums[INDEX["stroke"]] += length * side * share
            if state.dash > 0:
                sums[INDEX["dashes"]] += length * share / state.dash
        else:
            sums[INDEX["path_box"]] += length * side * share
        need = self.painted(shown, state, depth, resources, ink=min(filled * scale, area(shown)) if op not in (b"S", b"s") else 0.0,
                            lines=segments)
        if op not in (b"S", b"s"):
            if state.fill is not None:
                need = max(need, self.pattern(state, shown, resources, depth))
            else:
                sums[INDEX["fill"]] += min(filled * scale, area(shown))
        return need

    def letters(self, count, state, resources, depth):
        self.lines += 1
        weight = 1
        if self.lines > 20000 and state.clip == self.last_clip and not state.blend and not state.smask:
            if self.lines & 7:                                     # very many short texts: look at each eighth one only
                self.sums[INDEX["letters"]] += count
                self.sums[INDEX["texts"]] += 1
                return 0.0
            weight = 8
        count, size = max(1.0, count), state.font
        m = times(state.text, state.m)
        shown = cut(box_of((0, -0.3 * size, 0.6 * size * count, size), m), state.box)
        self.sums[INDEX["letters"]] += count
        self.sums[INDEX["texts"]] += 1
        self.sums[INDEX["letter_box"]] += weight * min(size * size * abs(m[0] * m[3] - m[1] * m[2]) * count / 2, area(state.box))
        return self.painted(shown, state, depth, resources, ink=weight * area(shown) / 4, lines=weight * count)

    def shade(self, state, box, shading):
        self.add("shade_round" if entry(shading, "/ShadingType") != 2 else "shade", area(box))
        self.painted(box, state, 0, None)
        self.peak_tile = max(self.peak_tile, area(box))

    def pattern(self, state, box, resources, depth):
        pattern = entry(resources, "/Pattern", "/" + state.fill.decode("latin-1"))
        if pattern is None:
            return 0.0
        if entry(pattern, "/PatternType") != 1:
            self.shade(state, box, entry(pattern, "/Shading"))
            return 0.0
        m = numbers(entry(pattern, "/Matrix"), 6) if entry(pattern, "/Matrix") is not None else None
        m = tuple(m or (1, 0, 0, 1, 0, 0))
        scale = abs(m[0] * m[3] - m[1] * m[2])
        step = abs(number(entry(pattern, "/XStep")) * number(entry(pattern, "/YStep"))) * scale
        tiles = min(1e12, area(box) / step + 1) if step > 0 else 1.0
        new = state.copy()
        new.m, new.fill, new.blend, new.smask = m, None, False, None
        cell = numbers(entry(pattern, "/BBox"), 4) if entry(pattern, "/BBox") is not None else None
        size = area(box_of(cell, m)) if cell else 0.0
        tiles = min(tiles, 1e9)
        self.add("tiles", tiles)
        self.add("tile", min(tiles * size, 4 * area(box)) + area(box))
        self.peak_tile = max(self.peak_tile, area(box) + min(size, area(box)))
        new.box = box_of(cell, m) if cell else box
        big = size > area(box)                                     # then PDFium draws the parts of each tile anew
        return self.form(pattern, new, depth + 1, resources, repeat=min(tiles, 1e6) if big else 1, mask=True)

    def form(self, stream, state, depth, resources, repeat=1, mask=False):
        """A part of the page. The second use of the same part is not read again: its sums are added again."""
        key = getattr(getattr(stream, "indirect_reference", None), "idnum", None) or id(stream)
        m = numbers(entry(stream, "/Matrix"), 6) if entry(stream, "/Matrix") is not None and not mask else None
        new = state.copy()
        if m:
            new.m = times(tuple(m), state.m)
        scale = abs(new.m[0] * new.m[3] - new.m[1] * new.m[2])
        known = self.forms.get(key)
        box = numbers(entry(stream, "/BBox"), 4) if entry(stream, "/BBox") is not None else None
        shown = cut(box_of(box, new.m), state.box) if box else state.box
        group = entry(stream, "/Group")
        alone = not mask and (state.alpha != 1.0 or bool(entry(group, "/I")))
        if known == "open" or depth > self.limits["depth"]:
            return 0.0                                             # PDFium leaves out a part inside itself
        outside, self.reach, ink, lines = self.reach, None, 0.0, 0
        if known is None:
            if len(self.forms) >= self.limits["forms"]:
                raise TooMuch("the page has more than %d parts" % self.limits["forms"])
            self.forms[key], self.streams[key] = "open", stream
            start = self.sums[:]
            new.box, new.clip, new.mask_area = shown, state.clip, 0.0
            new.blend, new.smask, new.alpha = False, None, 1.0
            new.direct = state.direct and not (mask or alone or state.blend or state.smask)
            inner = self.contents(self.unpack(stream), entry(stream, "/Resources") or resources, new, depth)
            known = self.forms[key] = ([b - a for a, b in zip(start, self.sums)], scale, inner, self.reach is None)
            inside = cut(shown, self.reach) if self.reach else None
            repeat -= 1
        else:
            inside = None if known[3] else shown
            grown = scale / known[1] if known[1] > 0 else 1.0
            ink = grown * sum(known[0][INDEX[name]] for name in ("fill", "picture_out", "letter_box", "shade", "shade_round", "tile"))
            lines = known[0][INDEX["segments"]] + known[0][INDEX["letters"]]
        if repeat > 0:
            sums, first = known[:2]
            side = math.sqrt(scale / first) if first > 0 else 1.0
            grow = (repeat, repeat * side, repeat * side * side)
            for index, value in enumerate(sums):
                if value:
                    self.sums[index] = min(1e18, self.sums[index] + value * grow[GROWS[index]])
        self.reach, need = outside, known[2]
        if inside is not None:                                     # the picture for an effect is as large as what is painted
            need += 5 * area(inside) if mask else self.painted(inside, state, depth, resources, whole=alone, ink=ink, lines=lines,
                                                                       open_group=group is not None and not entry(group, "/I"))
        self.peak_group = max(self.peak_group, need)
        return need

    def font(self, resources, name):
        try:
            font = entry(resources, "/Font", "/" + name.decode("latin-1"))
            if font is None or id(font) in self.fonts:
                return
            self.fonts.add(id(font))
            below = entry(font, "/DescendantFonts")
            about = entry(below[0].get_object() if below else font, "/FontDescriptor")
            for kind in ("/FontFile", "/FontFile2", "/FontFile3"):
                file = entry(about, kind)
                if file is not None and id(file) not in self.fonts:
                    self.fonts.add(id(file))
                    self.font_bytes += max(len(file._data), min(int(number(entry(file, "/Length1"))), 20 * len(file._data)))
        except Exception:
            pass

    # ---------------------------------------------------------------- pictures: only the description is read

    def inline(self, data, start, state, hidden):
        """A picture inside the content. Returns the place after the picture."""
        begin = data.find(b"ID", start, start + 4000)
        if begin < 0:
            return start
        about = {key.decode("latin-1"): value for key, value in
                 re.findall(rb"/(W|Width|H|Height|BPC|BitsPerComponent|CS|ColorSpace|F|Filter|IM|ImageMask)\s*+\[?\s*+/?([\w.]++)", data[start:begin])}
        wide = int(number(about.get("W", about.get("Width"))))
        high = int(number(about.get("H", about.get("Height"))))
        bits = int(number(about.get("BPC", about.get("BitsPerComponent")), 8)) if b"true" not in (about.get("IM"), about.get("ImageMask")) else 1
        colour = about.get("CS", about.get("ColorSpace", b"G"))
        parts = {b"RGB": 3, b"DeviceRGB": 3, b"CMYK": 4, b"DeviceCMYK": 4}.get(colour, 1)
        end = begin + 3
        if not about.get("F", about.get("Filter")):
            end += (wide * parts * bits + 7) // 8 * high
        end = data.find(b"EI", min(end, len(data)))
        if not hidden and wide > 0 and high > 0:
            self.placed("inline %d" % start, dict(w=wide, h=high, parts=parts, bits=bits, codec="flate", raw=0,
                                                       bpp=1 if parts * bits == 1 else 8 if parts * bits <= 8 else 24,
                                                       out=1 if parts * bits <= 8 else 3), state)
        return len(data) if end < 0 else end + 2

    def picture(self, stream, state, resources, depth):
        key = getattr(getattr(stream, "indirect_reference", None), "idnum", None) or id(stream)
        known = self.pictures.get(key)
        about = known or self.describe(stream, resources)
        if about is None:
            return 0.0
        box = cut(box_of((0, 0, 1, 1), state.m), state.box)
        self.streams[key] = stream
        need = self.painted(box, state, depth, resources)
        self.placed(key, about, state)
        return need

    def describe(self, stream, resources, mask=False):
        wide, high = int(number(entry(stream, "/Width"))), int(number(entry(stream, "/Height")))
        if not (0 < wide <= 0x1ffff and 0 < high <= 0x1ffff):
            return None                                            # PDFium does not draw such a picture
        names = entry(stream, "/Filter")
        names = [str(name.get_object()) for name in names] if isinstance(names, list) else [str(names)] if names is not None else []
        names = [FILTERS.get(name, name) for name in names]
        codec = CODECS.get(names[-1], "flate") if names else "flate"
        bits = 1 if entry(stream, "/ImageMask") else int(number(entry(stream, "/BitsPerComponent"), 8)) or 8
        raw = getattr(stream, "_data", b"") or b""
        colours = entry(stream, "/ColorSpace")
        parts, indexed = self.parts(colours, resources)
        plain = colours is None or str(colours) in ("/DeviceGray", "/DeviceRGB", "/G", "/RGB")
        if entry(stream, "/ImageMask"):
            parts = 1
        about = dict(w=wide, h=high, parts=parts or 1, bits=bits, codec=codec, raw=len(raw), before=0)
        if codec == "jpeg":
            head = raw if len(names) == 1 else b""
            found = re.search(rb"\xff([\xc0-\xc2])..\x08(..)(..)(.)", head[:200000], re.S)
            if found:
                about["parts"] = found[4][0]
                about["progressive"] = found[1] == b"\xc2"
            about["bits"] = 8
        elif codec == "jpx":
            found = re.search(rb"\xff\x51..\x00.(....)(....)(....)(....)(....)(....)........(..)", raw[:100000], re.S)
            if found:
                w, h, x, y = (int.from_bytes(found[i], "big") for i in range(1, 5))
                about["parts"], about["w"], about["h"] = int.from_bytes(found[7], "big") or 1, max(wide, w - x), max(high, h - y)
            about["bits"] = 8
        elif codec in ("jbig2", "ccitt"):
            about["bits"] = about["parts"] = 1
        row = (wide * about["parts"] * about["bits"] + 7) // 8
        if codec == "flate":
            packed = [name for name in names if name in ("/FlateDecode", "/LZWDecode")]
            most = len(raw) * (1032 ** len(packed) if packed else 128 if "/RunLengthDecode" in names else 1)
            about["rows"] = min(high, most // max(1, row) + 1)     # a small stream cannot hold a large picture
        if len(names) > 1:                                         # all filters but the last are unpacked as a whole
            about["before"] = self.unpacked_size(raw) if names[0] == "/FlateDecode" else len(raw)
        shades = about["bits"] * about["parts"]
        about["icc"] = self.profile(colours, resources) and bits == 8
        about["plain"] = plain                                     # no change of colours is needed
        settings = entry(stream, "/DecodeParms") or entry(stream, "/DP")
        settings = settings[-1].get_object() if isinstance(settings, list) and settings else settings
        about["predictor"] = codec == "flate" and number(entry(settings, "/Predictor"), 1) > 1
        about["bpp"] = 1 if shades == 1 else 8 if shades <= 8 else 24
        about["out"] = 1 if about["bpp"] < 24 and not indexed else 3
        if not mask:
            soft = entry(stream, "/SMask") or entry(stream, "/Mask")
            if soft is not None and hasattr(soft, "get_data"):
                about["mask"] = self.describe(soft, resources, True)
        return about

    def profile(self, colours, resources):
        """True for a colour profile that is not the usual sRGB one. PDFium then calculates each pixel."""
        try:
            if isinstance(colours, str) and entry(resources, "/ColorSpace", colours) is not None:
                colours = entry(resources, "/ColorSpace", colours)
            if not isinstance(colours, list) or colours[0] != "/ICCBased":
                return False
            stream = colours[1].get_object()
            if id(stream) not in self.profiles:
                data = self.unpack(stream)
                self.streams[id(stream)] = stream
                self.profiles[id(stream)] = not (len(data) == 3144 and data[0x190:0x190 + 17] == b"sRGB IEC61966-2.1")
            return self.profiles[id(stream)]
        except TooMuch:
            raise
        except Exception:
            return False

    def unpacked_size(self, raw):
        """The size after the first filter. Nothing is kept. Above 50 MB the answer is 1 GiB, where PDFium stops."""
        size, unpacker = 0, zlib.decompressobj()
        try:
            while size < 50_000_000 and not unpacker.eof:
                piece = unpacker.decompress(raw, 1 << 20)
                raw = unpacker.unconsumed_tail
                size += len(piece)
                if not piece:
                    return size
                if time.monotonic() > self.ends:
                    break
        except zlib.error:
            return size
        return size if unpacker.eof else GiB

    def parts(self, colours, resources, depth=0):
        """The number of colours in one pixel, and whether the pixels are numbers of a colour table."""
        if isinstance(colours, list) and colours:
            kind = str(colours[0].get_object())
            if kind in ("/Indexed", "/I"):
                return 1, True
            if kind == "/ICCBased" and len(colours) > 1:
                return int(number(entry(colours[1].get_object(), "/N"), 3)) or 3, False
            if kind == "/DeviceN" and len(colours) > 1:
                return max(1, min(32, len(colours[1].get_object()))), False
            if kind == "/Pattern":
                return 1, False
        else:
            kind = str(colours)
            other = entry(resources, "/ColorSpace", kind) if depth < 2 and colours is not None else None
            if other is not None and other != colours:
                return self.parts(other, resources, depth + 1)
        return {"/DeviceRGB": 3, "/RGB": 3, "/CalRGB": 3, "/Lab": 3, "/DeviceCMYK": 4, "/CMYK": 4}.get(kind, 1), False

    def placed(self, key, about, state):
        """Add the work for one use of a picture and remember its largest size on the page."""
        m, sums = state.m, self.sums
        full = box_of((0, 0, 1, 1), m)
        shown = cut(full, state.box)
        if not area(shown):
            return
        across, up = math.hypot(m[0], m[1]), math.hypot(m[2], m[3])
        part = min(1.0, area(shown) / area(full)) if area(full) else 1.0
        seen = math.sqrt(part)
        old = self.pictures.get(key)
        for one in (about, about.get("mask")):
            if one:
                size = one["w"] * one.get("rows", one["h"])
                sums[INDEX["scaled"]] += size * seen
        sums[INDEX["draws"]] += 1
        sums[INDEX["picture_out"]] += area(shown) * (3 if about.get("mask") else 1)
        if old is None or across * up * part > old["across"] * old["up"] * old["part"] ** 2:
            if old is None and len(self.pictures) > 50000:
                raise TooMuch("the page has more than 50 000 pictures")
            self.pictures[key] = dict(about, across=across, up=up, part=seen, uses=old["uses"] + 1 if old else 1)
        else:
            old["uses"] += 1

    def facts(self):
        """Everything that estimate() needs. No objects of the file stay in memory."""
        return dict(width=self.width, height=self.height, user_unit=self.user_unit, sums=dict(zip(INDEX, self.sums)),
                    pictures=list(self.pictures.values()), group=self.peak_group, clip=self.peak_clip, tile=self.peak_tile,
                    saves=self.saves, loose=self.loose, fonts=self.font_bytes, unsure=self.unsure)


def look(path, page=1, limits=None):
    """Read one page. Raises Refused, with a sentence for the user, if the file or the page cannot be read."""
    import pypdf
    limits = {**LIMITS, **(limits or {})}
    most = limits["stream_bytes"]
    start = time.monotonic()
    with pypdf.apply_configuration(
            zlib_maximum_output_length=most, lzw_maximum_output_length=most, run_length_maximum_output_length=most,
            brotli_maximum_output_length=most, ascii85_maximum_output_length=most, array_based_stream_maximum_output_length=most,
            stream_decoding_work_maximum_length=2 * most, zlib_maximum_recovery_input_length=1_000_000,
            maximum_declared_stream_length=4_000_000_000, page_tree_maximum_entries=limits["pages"], disable_legacy_handling=True):
        try:
            reader = pypdf.PdfReader(path)
            if reader.is_encrypted and not reader.decrypt(""):
                raise Refused("The file needs a password.")
            count = len(reader.pages)
            if not 1 <= page <= count:
                raise Refused("The file has %d pages. Page %d is not there." % (count, page))
            one = reader.pages[page - 1]
        except Refused:
            raise
        except (Exception, RecursionError) as error:
            raise Refused("The file cannot be read (%s: %s)." % (type(error).__name__, str(error)[:120]))
        limits["seconds"] = max(0.5, limits["seconds"] - (time.monotonic() - start))
        return Look(reader, one, limits).facts()


# ---------------------------------------------------------------- memory and time at one resolution

def work(facts, dpi, channels=3):
    """Split the cost into parts: bytes of memory, and counts for the time."""
    scale = dpi / 72
    square = scale * scale
    wide, high = max(1, math.ceil(facts["width"] * scale)), max(1, math.ceil(facts["height"] * scale))
    page = (wide * channels + 3) // 4 * 4 * high
    sums = facts["sums"]
    kept, moving = 0.0, 0.0
    effort = dict.fromkeys(("jpeg_bytes", "jpeg", "jpeg_all", "progressive", "jpx_bytes", "jpx", "jbig2", "ccitt", "flate", "predictor", "convert", "cmyk", "icc", "mask"), 0.0)
    for one in facts["pictures"]:
        to_wide, to_high = min(1 << 20, one["across"] * scale), min(1 << 20, one["up"] * scale)
        for part in (one, one.get("mask")):
            if not part:
                continue
            codec, w, h, rows = part["codec"], part["w"], part["h"], part.get("rows", part["h"])
            extra = 0.0
            if codec in ("jpx", "jpeg"):                           # PDFium takes a smaller level of the picture
                levels = int(math.log2(max(1, min(w // (wide + 1), h // (high + 1)))))
                if codec == "jpx":
                    extra = 0.1 * w * h                            # the decoder's list of blocks, for all levels
                else:                                              # for a JPEG only if it is a huge one
                    levels = min(3, levels) if w * h * part["bpp"] / 8 > HUGE else 0
                w, h = max(1, w >> levels), max(1, h >> levels)
                rows = h
                if codec == "jpx":
                    extra += 4.0 * w * h * part["parts"]
            stored = (w * part["bpp"] + 31) // 32 * 4 * h
            stays = stored <= HUGE or codec in ("jpx", "jbig2") or part is not one
            if stays:
                kept += stored
            if part.get("progressive"):
                extra += 2.0 * part["w"] * part["h"] * min(3, part["parts"]) * (0.5 if part["parts"] == 3 else 1)
            moving = max(moving, extra + part.get("before", 0) + rows * one["part"] * to_wide * one["part"] * part["out"]
                         + (5 * to_wide * to_high * one["part"] ** 2 if one.get("mask") else 0))
            again = 1 if stays else one["uses"]
            effort[codec] += again * w * rows * (part["parts"] if codec != "flate" else part["bpp"] / 8)
            if codec == "jpeg":
                effort["jpeg_bytes"] += again * part["raw"]
                effort["jpeg_all"] += again * part["w"] * part["h"] * part["parts"]
                effort["progressive"] += again * part["w"] * part["h"] * part["parts"] if part.get("progressive") else 0
            if codec == "jpx":
                effort["jpx_bytes"] += part["raw"]
            if part.get("predictor"):
                effort["predictor"] += again * w * rows * part["bpp"] / 8
            if not part.get("plain", True):
                effort["icc" if part.get("icc") else "cmyk" if part["parts"] > 3 else "convert"] += again * w * rows
            if part is not one:
                effort["mask"] += w * rows
            kept += 2 * part["raw"]                                # as stored in the file: once in the file, once for the decoder
    memory = dict(page=page, kept=kept, moving=max(moving, facts["clip"] * square), group=facts["group"] * square,
                  tile=4 * facts["tile"] * square, content=sums["content"], segments=sums["segments"], paths=sums["paths"],
                  letters=sums["letters"], texts=sums["texts"], saves=facts["saves"], fonts=facts["fonts"], loose=2 * facts["loose"])
    effort.update(page=wide * high, saves=facts["saves"], fonts=facts["fonts"])
    for entry_ in SUMS:
        name, grows = entry_.split()
        effort[name] = sums[name] * {"n": 1, "side": scale, "area": square}[grows]
    effort["tiles"] = min(effort["tiles"], effort["tile"])
    # a picture above 32 MB gets new memory from the system each time, and that takes longer than the work on it
    effort["clip_new"] = effort["clip"] if effort["clip"] > 32e6 * sums["clips"] else 0
    effort["group_new"] = effort["group"] if effort["group"] * 4 > 32e6 * sums["groups"] else 0
    return memory, effort


PROGRAM_BYTES = 20 << 20               # Python with pypdfium2, before a page is open
SAFETY_MB, SAFETY_SECONDS = 1.2, 2.0   # advise() expects this much more than estimate() says


def estimate(facts, dpi, channels=3):
    """Memory in MB (1 048 576 bytes) and processor time in seconds for page.render(scale=dpi / 72).

    "sure" is False if the page could not be read to its end. Then both numbers are too small.
    "largest" names the parts that need the most memory and time.
    """
    memory, effort = work(facts, dpi, channels)
    parts = {name: value * MODEL_BYTES.get(name, 1 if name in ("loose", "page", "kept", "moving", "group", "tile") else 0)
             for name, value in memory.items()}
    slow = {name: value * MODEL_SECONDS.get(name, 0) for name, value in effort.items()}
    first = lambda found: max(found, key=found.get)
    return dict(mb=round((PROGRAM_BYTES + sum(parts.values())) / 1048576, 1), seconds=round(sum(slow.values()) + 0.002, 3),
                sure=not facts["unsure"], largest=[first(parts), first(slow)], unsure=facts["unsure"][:3])


def advise(facts, dpi, max_mb=1024, max_seconds=20, lowest_dpi=72, lowest_side=2000, max_pixels=100_000_000):
    """What to do with the page: ("draw", dpi, sentence), ("smaller", dpi, sentence) or ("refuse", 0, sentence)."""
    if facts["unsure"]:
        return "refuse", 0, "This page is too complex to be drawn: %s." % facts["unsure"][0]

    def fits(at):
        cost = estimate(facts, at)
        pixels = facts["width"] * facts["height"] * (at / 72) ** 2
        return cost["mb"] * SAFETY_MB <= max_mb and cost["seconds"] * SAFETY_SECONDS <= max_seconds and pixels <= max_pixels
    if fits(dpi):
        return "draw", dpi, ""
    longest = max(facts["width"], facts["height"], 1e-6)
    low, high = min(lowest_dpi, dpi, 72 * lowest_side / longest), dpi     # a very large sheet: at least 2 000 pixels on its long side
    if not fits(low):
        cost = estimate(facts, low)
        return "refuse", 0, "This page can need %d MB and %d s even as a small picture. The limits are %d MB and %d s." % (
            math.ceil(cost["mb"] * SAFETY_MB), math.ceil(cost["seconds"] * SAFETY_SECONDS), max_mb, max_seconds)
    while high > 1.01 * low:
        middle = (low + high) / 2
        low, high = (middle, high) if fits(middle) else (low, middle)
    return "smaller", round(low, 4), "This page is drawn with %.3g in place of %g dots per inch, because it is too large or too complex." % (low, dpi)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("file"), parser.add_argument("page", type=int, nargs="?", default=1)
    parser.add_argument("--dpi", type=float, default=200), parser.add_argument("--max-mb", type=float, default=1024)
    parser.add_argument("--max-seconds", type=float, default=20), parser.add_argument("--facts", action="store_true")
    args = parser.parse_args()
    try:
        facts = look(args.file, args.page)
    except Refused as sentence:
        print(json.dumps(dict(advice="refuse", sentence=str(sentence))))
        return 3
    advice, dpi, sentence = advise(facts, args.dpi, args.max_mb, args.max_seconds)
    print(json.dumps(dict(estimate(facts, args.dpi), advice=advice, dpi=dpi, sentence=sentence, **({"facts": facts} if args.facts else {}))))
    return 3 if advice == "refuse" else 0


if __name__ == "__main__":
    sys.exit(main())

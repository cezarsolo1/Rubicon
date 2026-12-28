"""Read the lines of an SVG file.

read(file) gives a list of strokes; a stroke is a list of (x, y) points, y down as in SVG. Only
outlines: fills are ignored. shapes(file) also gives the colours. Text, images and <use> are not drawn; convert text to paths first
(Inkscape: Path > Object to Path).
"""
import math
import re
import xml.etree.ElementTree as ET

NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
TOKEN = re.compile(r"([MmLlHhVvCcSsQqTtAaZz])|" + NUMBER.pattern)
SKIP = {"defs", "clipPath", "mask", "symbol", "marker", "pattern", "metadata"}
IGNORED = {"text", "image", "use"}
NAMES = {"black": "#000000", "white": "#ffffff", "red": "#ff0000", "orange": "#ffa500", "yellow": "#ffff00",
         "green": "#008000", "blue": "#0000ff", "purple": "#800080", "pink": "#ffc0cb", "brown": "#a52a2a",
         "gray": "#808080", "grey": "#808080"}
PIECES = 24                # straight pieces per curve


def _times(a, b):
    """Two transforms (a b c d e f), b first."""
    return (a[0]*b[0] + a[2]*b[1], a[1]*b[0] + a[3]*b[1], a[0]*b[2] + a[2]*b[3], a[1]*b[2] + a[3]*b[3],
            a[0]*b[4] + a[2]*b[5] + a[4], a[1]*b[4] + a[3]*b[5] + a[5])


def _transform(text):
    t = (1, 0, 0, 1, 0, 0)
    for name, args in re.findall(r"(\w+)\s*\(([^)]*)\)", text or ""):
        v = [float(n) for n in NUMBER.findall(args)]
        if name == "matrix":
            t = _times(t, v)
        elif name == "translate":
            t = _times(t, (1, 0, 0, 1, v[0], v[1] if len(v) > 1 else 0))
        elif name == "scale":
            t = _times(t, (v[0], 0, 0, v[-1], 0, 0))
        elif name == "rotate":
            c, s = math.cos(math.radians(v[0])), math.sin(math.radians(v[0]))
            x, y = v[1:3] if len(v) > 2 else (0, 0)
            t = _times(t, (c, s, -s, c, x - c*x + s*y, y - s*x - c*y))
        elif name == "skewX":
            t = _times(t, (1, 0, math.tan(math.radians(v[0])), 1, 0, 0))
        elif name == "skewY":
            t = _times(t, (1, math.tan(math.radians(v[0])), 0, 1, 0, 0))
    return t


def _bezier(points):
    """Points along a quadratic or cubic curve, without its start."""
    n, out = len(points) - 1, []
    for i in range(1, PIECES + 1):
        t = i / PIECES
        w = [math.comb(n, k) * (1 - t) ** (n - k) * t ** k for k in range(n + 1)]
        out.append(tuple(sum(a * p[j] for a, p in zip(w, points)) for j in (0, 1)))
    return out


def _arc(p, rx, ry, turn, large, sweep, q):
    """Points along an elliptical arc from p to q, without its start (SVG spec, F.6)."""
    rx, ry = abs(rx), abs(ry)
    if p == q or not rx or not ry:
        return [q]
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    dx, dy = (p[0] - q[0]) / 2, (p[1] - q[1]) / 2
    x, y = c*dx + s*dy, -s*dx + c*dy
    grow = math.sqrt(max(1, (x/rx)**2 + (y/ry)**2))
    rx, ry = rx * grow, ry * grow
    under = (rx*y)**2 + (ry*x)**2
    k = math.sqrt(max(0, (rx*ry)**2 - under) / under) * (-1 if bool(large) == bool(sweep) else 1)
    cx, cy = k*rx*y/ry, -k*ry*x/rx
    a0 = math.atan2((y - cy)/ry, (x - cx)/rx)
    da = math.atan2((-y - cy)/ry, (-x - cx)/rx) - a0
    if sweep and da < 0:
        da += 2*math.pi
    elif not sweep and da > 0:
        da -= 2*math.pi
    mx, my = (p[0] + q[0]) / 2 + c*cx - s*cy, (p[1] + q[1]) / 2 + s*cx + c*cy
    out = []
    for i in range(1, 2*PIECES + 1):
        a = a0 + da * i / (2*PIECES)
        u, v = rx*math.cos(a), ry*math.sin(a)
        out.append((mx + c*u - s*v, my + s*u + c*v))
    return out[:-1] + [q]


def _numbers_for_arc(text):
    """Arc flags may be glued together (a5 5 0 0110 10): put spaces round them."""
    n = NUMBER.pattern
    one = re.compile(rf"\s*,?\s*({n})\s*,?\s*({n})\s*,?\s*({n})\s*,?\s*([01])\s*,?\s*([01])\s*,?\s*({n})\s*,?\s*({n})")
    return " ".join(" ".join(m.groups()) for m in one.finditer(text))


def _path(text):
    text = re.sub(r"([Aa])([^MmLlHhVvCcSsQqTtAaZz]*)", lambda m: f"{m[1]} {_numbers_for_arc(m[2])} ", text)
    tokens = [m.group(0) for m in TOKEN.finditer(text)]
    strokes, stroke, cmd, at, start, handle, i = [], [], None, (0, 0), (0, 0), None, 0
    size = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7}
    while i < len(tokens):
        if tokens[i].isalpha():
            cmd, i = tokens[i], i + 1
            if cmd in "Zz":
                stroke.append(start)
                strokes.append(stroke)
                at, stroke, handle = start, [start], None
                continue
        kind = cmd.upper()
        if kind == "Z" or i + size[kind] > len(tokens):
            break                                       # broken path: keep what came before
        v = [float(t) for t in tokens[i:i + size[kind]]]
        i += size[kind]
        ox, oy = at if cmd.islower() else (0, 0)
        new_handle = None
        if kind == "H":
            stroke.append((ox + v[0], at[1]))
        elif kind == "V":
            stroke.append((at[0], oy + v[0]))
        elif kind == "A":
            stroke += _arc(at, *v[:5], (ox + v[5], oy + v[6]))
        else:
            p = [(ox + a, oy + b) for a, b in zip(v[::2], v[1::2])]
            if kind == "M":
                strokes.append(stroke)
                stroke, start, cmd = [p[0]], p[0], "l" if cmd == "m" else "L"
            elif kind == "L":
                stroke.append(p[0])
            else:
                if kind in "ST":                        # smooth: mirror the last handle
                    same = handle and handle[0] == ("C" if kind == "S" else "Q")
                    hx, hy = handle[1] if same else at
                    p.insert(0, (2*at[0] - hx, 2*at[1] - hy))
                stroke += _bezier([at] + p)
                new_handle = ("C" if kind in "CS" else "Q", p[-2])
        at, handle = stroke[-1], new_handle
    return strokes + [stroke]


def _shape(tag, e):
    def n(name, default=0.0):
        found = NUMBER.match(e.get(name, "").strip())
        return float(found[0]) if found else default
    if tag == "path":
        return _path(e.get("d", ""))
    if tag == "line":
        return [[(n("x1"), n("y1")), (n("x2"), n("y2"))]]
    if tag in ("polyline", "polygon"):
        v = [float(t) for t in NUMBER.findall(e.get("points", ""))]
        p = list(zip(v[::2], v[1::2]))
        return [p + p[:1] if tag == "polygon" else p]
    if tag == "rect":
        x, y, w, h = n("x"), n("y"), n("width"), n("height")
        rx = min(n("rx", n("ry")), w/2)
        ry = min(n("ry", n("rx")), h/2)
        return _path(f"M{x+rx} {y}H{x+w-rx}A{rx} {ry} 0 0 1 {x+w} {y+ry}V{y+h-ry}A{rx} {ry} 0 0 1 {x+w-rx} {y+h}"
                     f"H{x+rx}A{rx} {ry} 0 0 1 {x} {y+h-ry}V{y+ry}A{rx} {ry} 0 0 1 {x+rx} {y}")
    if tag in ("circle", "ellipse"):
        rx, ry = (n("r"), n("r")) if tag == "circle" else (n("rx"), n("ry"))
        return [[(n("cx") + rx*math.cos(a), n("cy") + ry*math.sin(a))
                 for a in (2*math.pi*i/72 for i in range(73))]]
    return []


def _colour(text):
    """SVG colour -> "#rrggbb", or None for no paint."""
    text = text.strip().lower()
    if text in ("none", "transparent"):
        return None
    text = NAMES.get(text, text)
    if re.fullmatch(r"#[0-9a-f]{3}", text):
        text = "#" + "".join(2 * c for c in text[1:])
    if text.startswith("rgb(") and "%" not in text:
        text = "#" + "".join(f"{round(float(n)):02x}" for n in NUMBER.findall(text)[:3])
    if not re.fullmatch(r"#[0-9a-f]{6}", text):
        raise ValueError(f"colour {text!r} is not supported, use one like #ff7a00")
    return text


def read(file):
    """Strokes of the file, and the names of things in it that are not drawn."""
    found, ignored = shapes(file, colours=False)
    return [s for _, _, strokes in found for s in strokes], ignored


def shapes(file, colours=True):
    """[(fill, stroke, strokes)] from back to front, colours "#rrggbb" or None; and what is not drawn."""
    found, ignored = [], set()

    def walk(e, t, fill="black", stroke="none"):
        tag = e.tag.split("}")[-1] if isinstance(e.tag, str) else ""
        if tag in SKIP or e.get("display") == "none" or "display:none" in e.get("style", "").replace(" ", ""):
            return
        if tag in IGNORED:
            ignored.add(tag)
            return
        t = _times(t, _transform(e.get("transform")))
        style = dict(re.findall(r"([\w-]+)\s*:\s*([^;]+)", e.get("style", "")))
        fill = style.get("fill", e.get("fill", fill))
        stroke = style.get("stroke", e.get("stroke", stroke))
        strokes = []
        for s in _shape(tag, e):
            s = [(t[0]*x + t[2]*y + t[4], t[1]*x + t[3]*y + t[5]) for x, y in s]
            s = [p for i, p in enumerate(s) if i == 0 or p != s[i - 1]]
            if len(s) > 1:
                strokes.append(s)
        if strokes:
            found.append((_colour(fill), _colour(stroke), strokes) if colours else (None, None, strokes))
        for child in e:
            walk(child, t, fill, stroke)

    walk(ET.parse(file).getroot(), (1, 0, 0, 1, 0, 0))
    return found, ignored

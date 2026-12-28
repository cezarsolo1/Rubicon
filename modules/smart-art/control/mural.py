"""From coloured shapes to spray lines, one colour after the other.

1. Shapes later in the file lie on top, so they are cut out of the colours below them. A colour that
   is painted first goes a little under its neighbour, so no wall shows in between.
2. An area is painted like by hand: once round the edge, then back and forth inside, with lines
   closer together than one line is wide.
3. A shape's outline (stroke) is one sprayed line; its width in the file is ignored.
"""
import math

import numpy as np
from manifold3d import CrossSection

UNDER = 0.006              # m, how far an earlier colour goes under a later one


def _region(strokes):
    """Inside of the strokes (nonzero rule: the library only counts one turning direction)."""
    loops = [np.array(s) for s in strokes if len(s) > 2]
    return CrossSection(loops) + CrossSection([p[::-1] for p in loops])


def _grow(region, by):
    return region.offset(by, quality=32)


def _back_and_forth(polygons, gap):
    """Horizontal lines through the inside of the polygons, joined at the ends where they are close."""
    a = np.concatenate([p for p in polygons])
    b = np.concatenate([np.roll(p, -1, axis=0) for p in polygons])
    low, high = a[:, 1].min(), a[:, 1].max()
    n = max(1, round((high - low) / gap))
    chains, open_chains = [], []
    for z in low + (np.arange(n) + 0.5) * (high - low) / n:
        cut = (a[:, 1] <= z) != (b[:, 1] <= z)
        xs = np.sort(a[cut, 0] + (z - a[cut, 1]) * (b[cut, 0] - a[cut, 0]) / (b[cut, 1] - a[cut, 1]))
        still_open = []
        for left, right in zip(xs[::2], xs[1::2]):
            ends = [(float(left), float(z)), (float(right), float(z))]
            chain = None
            for c in open_chains:
                near = min(ends, key=lambda e: math.dist(e, c[-1]))
                if math.dist(near, c[-1]) < 2.5 * gap:
                    chain = c
                    open_chains.remove(c)
                    break
            if chain is None:
                chain = []
                chains.append(chain)
                near = ends[0]
            chain += [near, ends[1] if near == ends[0] else ends[0]]
            still_open.append(chain)
        open_chains = still_open
    return chains


def fill(region, line):
    """Spray lines that cover the region. Second value: size (m2) of parts too thin for the spray."""
    lines, lost = [], 0.0
    for part in region.decompose():
        for inset in (line / 2, line / 3, line / 6):      # thin parts: closer to the edge
            edge = _grow(part, -inset)
            if not edge.is_empty():
                break
        else:
            lost += part.area()
            continue
        edge = edge.simplify(0.0003)
        for p in edge.to_polygons():
            lines.append([tuple(map(float, q)) for q in p] + [tuple(map(float, p[0]))])
        inside = _grow(edge, -0.4 * line)
        if not inside.is_empty():
            lines += _back_and_forth(inside.to_polygons(), 0.65 * line)
    return lines, lost


def plan(shapes, line):
    """[(colour, spray lines)] in painting order: the order in which the colours first appear."""
    colours = list(dict.fromkeys(c for fill_, stroke, _ in shapes for c in (fill_, stroke) if c))
    regions = {c: CrossSection() for c in colours}
    outlines = {c: [] for c in colours}
    for fill_, stroke, strokes in shapes:
        if fill_:
            shape = _region(strokes)
            for c in colours:
                if c != fill_:
                    first = colours.index(c) < colours.index(fill_)
                    regions[c] -= _grow(shape, -UNDER) if first else shape
            regions[fill_] += shape
        if stroke:
            outlines[stroke] += strokes
    out, lost = [], 0.0
    for c in colours:
        lines, missed = fill(regions[c], line)
        lost += missed
        if lines or outlines[c]:                    # a hidden colour needs no paint change
            out.append((c, lines + outlines[c]))
    return out, lost


def _inside(strokes, x, z):
    """Which points are inside (nonzero rule)."""
    turns = np.zeros(x.shape, int)
    for s in strokes:
        for (x0, z0), (x1, z1) in zip(s, s[1:] + s[:1]):
            side = (x1 - x0) * (z - z0) - (x - x0) * (z1 - z0)
            turns += ((z0 <= z) & (z1 > z) & (side > 0)).astype(int) - ((z1 <= z) & (z0 > z) & (side < 0))
    return turns != 0


def target(shapes, line, x, z):
    """What colour every point should get: index in the returned colour list, -1 = bare wall."""
    colours = list(dict.fromkeys(c for fill_, stroke, _ in shapes for c in (fill_, stroke) if c))
    want = np.full(x.shape, -1)
    for fill_, _, strokes in shapes:
        if fill_:
            want[_inside(strokes, x, z)] = colours.index(fill_)
    for c in colours:                               # outlines are sprayed after the areas of their colour
        for _, stroke, strokes in shapes:
            for a, b in ((p, q) for s in strokes for p, q in zip(s, s[1:]) if stroke == c):
                ab = np.subtract(b, a)
                t = np.clip(((x - a[0]) * ab[0] + (z - a[1]) * ab[1]) / max(ab @ ab, 1e-12), 0, 1)
                want[np.hypot(a[0] + t * ab[0] - x, a[1] + t * ab[1] - z) < line / 2] = colours.index(c)
    return want, colours

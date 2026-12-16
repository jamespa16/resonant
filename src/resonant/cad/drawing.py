"""Dimensioned 2D drawing (SVG, PDF) with a fingering chart table.

Layout: title block, a side section (outer wall, bore, hole positions with dimension line from
x = 0), a front view with the holes drawn at their true diameters, and the fingering chart
(filled circle = closed, empty = open, grey = half-holed). Everything is generated from the
:class:`~resonant.geometry.Instrument`; lengths in mm.

The drawing is a list of primitives so it renders to SVG with no dependencies; PDF goes through
matplotlib (``cad`` extra).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from resonant.cad.mesh import BuildOptions, Design, FippleHead, fipple_head, plan_design
from resonant.geometry.instrument import Instrument

Item = tuple[Any, ...]


@dataclass
class Drawing:
    width: float
    height: float
    items: list[Item] = field(default_factory=list)

    def line(
        self, x1: float, y1: float, x2: float, y2: float, w: float = 1.0, dash: str = ""
    ) -> None:
        self.items.append(("line", x1, y1, x2, y2, w, dash))

    def poly(self, pts: list[tuple[float, float]], fill: str = "none", w: float = 1.2) -> None:
        self.items.append(("poly", pts, fill, w))

    def circle(self, cx: float, cy: float, r: float, fill: str = "none", w: float = 1.0) -> None:
        self.items.append(("circle", cx, cy, r, fill, w))

    def text(
        self,
        x: float,
        y: float,
        s: str,
        size: float = 11,
        anchor: str = "start",
        bold: bool = False,
    ) -> None:
        self.items.append(("text", x, y, s, size, anchor, bold))


def build_drawing(
    instrument: Instrument, options: BuildOptions | None = None, design: Design | None = None
) -> Drawing:
    d = design or plan_design(instrument, options or BuildOptions())
    width = 1400.0
    margin = 50.0
    scale = (width - 2 * margin) / d.length_mm
    rmax = max(d.outer_fn(z) for z in (d.z_head, 0.0, d.z_end))
    2 * rmax * scale
    chart = instrument.fingerings.fingerings
    n_h = len(d.holes)
    row_h = 22.0
    table_h = (len(chart) + 2) * row_h if chart else 0.0
    y_title = 30.0
    y_sec = 70.0 + rmax * scale
    y_dim = y_sec + rmax * scale + 40.0
    y_front = y_dim + 60.0 + rmax * scale
    y_table = y_front + rmax * scale + 50.0
    height = y_table + table_h + 40.0
    dr = Drawing(width, height)

    def X(z: float) -> float:
        return margin + (z - d.z_head) * scale

    ex = instrument.excitation
    dr.text(margin, y_title, f"{instrument.name}  ({instrument.family}, {ex.kind})", 18, bold=True)
    dr.text(
        width - margin,
        y_title,
        f"length {d.length_mm:.1f} mm, outer Ø {2 * d.outer_fn(0.0):.1f} mm, "
        f"bore Ø {2 * d.bore_r(0.0):.2f} mm   (all dimensions mm; x = 0 at excitation plane)",
        11,
        "end",
    )

    # side section (front up)
    head = fipple_head(d)
    breaks = {d.z_head, d.z_end, 0.0, *[z for z, _ in d.bore_points]}
    breaks |= {z for z, _ in d.void_head}  # the cavity starts exactly at the plug
    if d.z_head_end < 0.0:  # the thickened head ends with a step: sample both sides
        breaks |= {d.z_head_end - 1e-6, d.z_head_end}
    if head is not None and head.beak is not None:
        breaks.add(head.beak.z1)
    zs = sorted(
        z
        for z in breaks | {d.z_head + i * d.length_mm / 200.0 for i in range(201)}
        if d.z_head <= z <= d.z_end
    )
    ext = [d.outer_extent(z) for z in zs]
    top = [(X(z), y_sec - e[0] * scale) for z, e in zip(zs, ext, strict=True)]
    bot = [(X(z), y_sec + e[1] * scale) for z, e in zip(zs, ext, strict=True)]
    dr.poly(top + bot[::-1], "#f3ece0", 1.6)
    cav: list[tuple[float, float]] = []
    for z in zs:
        r = d.cavity_r(z)
        if r is not None:
            cav.append((z, r))
    if cav:
        dr.poly(
            [(X(z), y_sec - r * scale) for z, r in cav]
            + [(X(z), y_sec + r * scale) for z, r in cav[::-1]],
            "#ffffff",
            1.2,
        )
    if head is not None:
        _draw_fipple_section(dr, d, head, X, y_sec, scale)
    dr.line(margin - 10, y_sec, width - margin + 10, y_sec, 0.6, "8 3 2 3")
    dr.line(X(0), y_sec - rmax * scale - 15, X(0), y_sec + rmax * scale + 15, 0.8, "4 3")
    dr.text(X(0), y_sec - rmax * scale - 20, "x = 0", 10, "middle")

    # holes: labels above, position dimensions below
    dr.line(X(0), y_dim, X(d.z_end), y_dim, 0.8)
    for h in d.holes:
        top_side = math.cos(h.azimuth) >= 0
        yo = y_sec - h.outer_r * scale if top_side else y_sec + h.outer_r * scale
        yb = y_sec - h.bore_r * scale if top_side else y_sec + h.bore_r * scale
        for sgn in (-1, 1):
            dr.line(X(h.x + sgn * h.radius), yo, X(h.x + sgn * h.radius), yb, 1.4)
        dr.text(
            X(h.x),
            y_sec - rmax * scale - 8 - 12 * (h.index % 2),
            f"{h.name} Ø{h.nominal_diameter:.1f}",
            10,
            "middle",
        )
        dr.line(X(h.x), yo, X(h.x), y_dim + 6, 0.4, "2 2")
        dr.line(X(h.x), y_dim - 5, X(h.x), y_dim + 5, 1.0)
        dr.text(X(h.x), y_dim + 18 + 11 * (h.index % 2), f"{h.x:.1f}", 10, "middle")
    dr.line(X(d.z_end), y_dim - 5, X(d.z_end), y_dim + 5, 1.0)
    dr.text(X(d.z_end), y_dim - 8, f"foot {d.z_end:.1f}", 10, "end")
    dr.line(X(d.z_head), y_dim - 5, X(d.z_head), y_dim + 5, 1.0)
    dr.text(X(d.z_head), y_dim - 8, f"mouth end {d.z_head:.1f}", 10, "start")

    # front view
    dr.text(
        margin,
        y_front - rmax * scale - 8,
        "Front view (azimuth 0 faces the player's away side)",
        10,
    )
    half = [e[2] for e in ext]
    dr.poly(
        [(X(z), y_front - w * scale) for z, w in zip(zs, half, strict=True)]
        + [(X(z), y_front + w * scale) for z, w in zip(zs[::-1], half[::-1], strict=True)],
        "#f3ece0",
        1.2,
    )
    if head is not None:  # the window, seen from the front
        z_a, z_b = head.window[0][0], head.edge[0]
        hw = head.window_width / 2.0
        dr.poly(
            [
                (X(z_a), y_front - hw * scale),
                (X(z_b), y_front - hw * scale),
                (X(z_b), y_front + hw * scale),
                (X(z_a), y_front + hw * scale),
            ],
            "#ffffff",
            1.0,
        )
    for h in d.holes:
        yc = y_front + h.outer_r * math.sin(h.azimuth) * scale
        dr.circle(X(h.x), yc, h.radius * scale, "#ffffff", 1.2)
        dr.text(X(h.x), yc + 3, str(h.index + 1), 9, "middle")

    # fingering chart
    if chart and n_h:
        col = 60.0
        x0 = margin + 90.0
        dr.text(
            margin,
            y_table - 10,
            "Fingering chart (filled = closed, empty = open, grey = half)",
            12,
            bold=True,
        )
        dr.text(margin, y_table + row_h * 0.7, "note", 11, bold=True)
        for h in d.holes:
            dr.text(x0 + h.index * col, y_table + row_h * 0.7, h.name, 11, "middle", True)
        dr.text(x0 + n_h * col, y_table + row_h * 0.7, "reg.", 11, "middle", True)
        for r, f in enumerate(chart, start=1):
            y = y_table + row_h * (r + 0.7)
            dr.text(margin, y, f.note, 11)
            for i, v in enumerate(f.open_fractions()):
                fill = "#000000" if v == 0.0 else ("#aaaaaa" if v < 1.0 else "#ffffff")
                dr.circle(x0 + i * col, y - 4, 7, fill, 1.2)
            dr.text(x0 + n_h * col, y, str(f.resonance), 11, "middle")
    return dr


def _draw_fipple_section(
    dr: Drawing,
    d: Design,
    head: FippleHead,
    X: Any,
    y_sec: float,
    scale: float,
) -> None:
    """Windway, window and labium in the side section (mid-plane, front up)."""

    def Y(u: float) -> float:
        return y_sec - u * scale

    def front(z: float) -> float:
        return d.outer_extent(z)[0]

    # windway, clipped to the mouth end
    (z_in, b_in), (z_out, b_out), (_, t_out), (_, t_in) = head.windway
    f = (d.z_head - z_in) / (z_out - z_in)
    b0, t0 = b_in + f * (b_out - b_in), t_in + f * (t_out - t_in)
    way = [(d.z_head, b0), (z_out, b_out), (z_out, t_out), (d.z_head, t0)]
    dr.poly([(X(z), Y(u)) for z, u in way], "#ffffff", 0.8)
    # window + labium cut: white fill (covering the outline over the opening), then its walls
    pad = 1.5 / scale  # outline stroke half-width and then some, in mm
    pts: list[tuple[float, float]] = []
    ring = [*head.window, head.window[0]]
    for (za, ua), (zb, ub) in itertools.pairwise(ring):
        n = max(1, math.ceil(math.hypot(zb - za, ub - ua) / 0.2))
        for k in range(n):
            z = za + (zb - za) * k / n
            pts.append((z, min(ua + (ub - ua) * k / n, front(z) + pad)))
    dr.poly([(X(z), Y(u)) for z, u in pts], "#ffffff", 0.0)
    z_exit = head.window[0][0]
    r0 = d.bore_r(0.0)
    z_e, u_e = head.edge
    # upstream wall: plug face below the windway, block face above it
    dr.line(X(z_exit), Y(head.window[0][1]), X(z_exit), Y(b_out), 1.2)
    dr.line(X(z_exit), Y(t_out), X(z_exit), Y(front(z_exit - 1e-6)), 1.2)
    # labium ramp up to the outer surface
    tan = math.tan(head.ramp_angle)
    z_r = z_e
    while z_r < d.z_end and u_e + (z_r - z_e) * tan < front(z_r):
        z_r += 0.05
    dr.line(X(z_e), Y(u_e), X(z_r), Y(front(z_r)), 1.2)
    # labium undercut down to the bore
    z_l, u_l = head.window[-1]
    zb = z_e + (z_l - z_e) * (u_e - r0) / (u_e - u_l)
    dr.line(X(z_e), Y(u_e), X(zb), Y(r0), 1.2)


def render_svg(dr: Drawing) -> str:
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{dr.width:.0f}" height="{dr.height:.0f}" '
        f'viewBox="0 0 {dr.width:.0f} {dr.height:.0f}" font-family="sans-serif">',
        f'<rect width="{dr.width:.0f}" height="{dr.height:.0f}" fill="white"/>',
    ]
    for it in dr.items:
        k = it[0]
        if k == "line":
            _, x1, y1, x2, y2, w, dash = it
            da = f' stroke-dasharray="{dash}"' if dash else ""
            out.append(
                f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="black" '
                f'stroke-width="{w}"{da}/>'
            )
        elif k == "poly":
            _, pts, fill, w = it
            p = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
            out.append(f'<polygon points="{p}" fill="{fill}" stroke="black" stroke-width="{w}"/>')
        elif k == "circle":
            _, cx, cy, r, fill, w = it
            out.append(
                f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}" stroke="black" '
                f'stroke-width="{w}"/>'
            )
        elif k == "text":
            _, x, y, s, size, anchor, bold = it
            fw = ' font-weight="bold"' if bold else ""
            out.append(
                f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}"{fw}>'
                f"{escape(s)}</text>"
            )
    out.append("</svg>")
    return "\n".join(out)


def export_svg(instrument: Instrument, path: str | Path, **options: Any) -> Path:
    """Write the dimensioned drawing + fingering chart as SVG."""
    opts = options.pop("options", None) or BuildOptions(**options)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_svg(build_drawing(instrument, opts)), encoding="utf-8")
    return p


def export_pdf(instrument: Instrument, path: str | Path, **options: Any) -> Path:
    """Write the same drawing as a vector PDF (requires matplotlib)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon

    opts = options.pop("options", None) or BuildOptions(**options)
    dr = build_drawing(instrument, opts)
    fig = plt.figure(figsize=(dr.width / 96.0, dr.height / 96.0))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, dr.width)
    ax.set_ylim(dr.height, 0)
    ax.axis("off")
    ha = {"start": "left", "middle": "center", "end": "right"}
    for it in dr.items:
        k = it[0]
        if k == "line":
            _, x1, y1, x2, y2, w, dash = it
            ax.plot([x1, x2], [y1, y2], color="k", lw=w * 0.75, ls="--" if dash else "-")
        elif k == "poly":
            _, pts, fill, w = it
            ax.add_patch(Polygon(pts, closed=True, fc=fill, ec="k", lw=w * 0.75))
        elif k == "circle":
            _, cx, cy, r, fill, w = it
            ax.add_patch(Circle((cx, cy), r, fc=fill, ec="k", lw=w * 0.75))
        elif k == "text":
            _, x, y, s, size, anchor, bold = it
            ax.text(
                x,
                y,
                s,
                fontsize=size * 0.75,
                ha=ha[anchor],
                va="baseline",
                fontweight="bold" if bold else "normal",
            )
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, format="pdf")
    plt.close(fig)
    return p

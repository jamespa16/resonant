"""Dimensioned 2D drawing (SVG, PDF) with a fingering chart table.

Layout: title block, a side section (outer wall, bore, hole positions with dimension line from
x = 0), a front view with the holes drawn at their true diameters, and the fingering chart
(filled circle = closed, empty = open, grey = half-holed). Everything is generated from the
:class:`~resonant.geometry.Instrument`; lengths in mm.

The drawing is a list of primitives so it renders to SVG with no dependencies; PDF goes through
matplotlib (``cad`` extra).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from resonant.cad.mesh import BuildOptions, Design, plan_design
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

    # side section
    zs = sorted(
        {d.z_head, d.z_end, 0.0, *[z for z, _ in d.bore_points]}
        | {d.z_head + i * d.length_mm / 200.0 for i in range(201)}
    )
    top = [(X(z), y_sec - d.outer_fn(z) * scale) for z in zs]
    bot = [(X(z), y_sec + d.outer_fn(z) * scale) for z in zs]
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
    dr.poly(
        [
            (X(d.z_head), y_front - d.outer_fn(0.0) * scale),
            (X(d.z_end), y_front - d.outer_fn(0.0) * scale),
            (X(d.z_end), y_front + d.outer_fn(0.0) * scale),
            (X(d.z_head), y_front + d.outer_fn(0.0) * scale),
        ],
        "#f3ece0",
        1.2,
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

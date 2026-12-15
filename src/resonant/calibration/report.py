"""Validation report: predicted vs measured pitch before/after calibration (Markdown / HTML)."""

from __future__ import annotations

import html
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from resonant import __version__
from resonant.calibration.fit import (
    PARAMETERS,
    FitResult,
    PitchObservation,
    pitch_observations,
    predict_cents,
)
from resonant.calibration.measurements import MeasurementSet, design_hash
from resonant.calibration.profile import IDENTITY, CalibrationProfile
from resonant.calibration.tuning import TuningAdvice, suggest_tuning
from resonant.project import Project

__all__ = ["ReportData", "build_report_data", "write_report"]


@dataclass
class ReportData:
    observations: list[PitchObservation]
    measured_cents: np.ndarray
    predicted_before: np.ndarray
    predicted_after: np.ndarray
    profile: CalibrationProfile
    advice: TuningAdvice
    design_warning: str | None


def build_report_data(
    project: Project,
    measurements: MeasurementSet,
    profile: CalibrationProfile,
    base: CalibrationProfile | None = None,
) -> ReportData:
    """Evaluate the model before (``base`` or no corrections) and after ``profile``."""
    assert project.instrument is not None
    obs = pitch_observations(project, measurements)
    meas = np.array([1200.0 * math.log2(o.measured_hz / o.target_hz) for o in obs])
    before = predict_cents(project, base.corrections() if base else IDENTITY, observations=obs)
    after = predict_cents(project, profile.corrections(), observations=obs)
    advice = suggest_tuning(project.instrument, obs, profile.corrections(), project.conditions)
    return ReportData(
        obs, meas, before, after, profile, advice, measurements.check_design(project.instrument)
    )


def _plot(data: ReportData, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(data.observations)
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(max(6.0, 0.6 * n + 2), 4.0))
    ax.axhline(0.0, color="0.6", lw=0.8)
    ax.plot(x, data.measured_cents, "o", color="#1f2933", label="measured", zorder=3)
    ax.plot(x, data.predicted_before, "s", mfc="none", color="#c05621", label="model, uncalibrated")
    ax.plot(x, data.predicted_after, "^", color="#2b6cb0", label="model, calibrated")
    ax.set_xticks(x, [o.note for o in data.observations], rotation=60)
    ax.set_ylabel("deviation from target (cents)")
    ax.set_title("Predicted vs measured pitch")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2))) if x.size else float("nan")


def _factor_rows(p: CalibrationProfile) -> list[tuple[str, float, float | None, str]]:
    rows = []
    for name in PARAMETERS:
        val = float(getattr(p, name))
        sd = p.uncertainty.get(name)
        status = "not identified (prior)" if name in p.unidentified else "fitted"
        rows.append((name, val, sd, status))
    return rows


def write_report(
    project: Project,
    measurements: MeasurementSet,
    profile: CalibrationProfile,
    out: str | Path,
    *,
    fit: FitResult | None = None,
    base: CalibrationProfile | None = None,
    html_output: bool = False,
) -> list[Path]:
    """Write ``out`` (Markdown) and a PNG next to it (and an HTML copy if requested)."""
    data = build_report_data(project, measurements, profile, base)
    md_path = Path(out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    png = md_path.with_suffix(".png")
    _plot(data, png)
    inst = project.instrument
    assert inst is not None
    pm = measurements.print
    L: list[str] = []
    L.append(f"# Validation report: {inst.name}")
    L.append("")
    L.append(
        f"Resonant {__version__}; design hash `{design_hash(inst)}`; profile `{profile.name}`."
    )
    if data.design_warning:
        L += ["", f"**Warning:** {data.design_warning}"]
    L += ["", "## Print and measurement setup", ""]
    for k, v in [
        ("printer", pm.printer),
        ("material", pm.material),
        ("process", pm.process),
        ("layer height (mm)", pm.layer_height_mm),
        ("nozzle (mm)", pm.nozzle_mm),
        ("post-processing", ", ".join(pm.post_processing)),
        ("reamed", pm.reamed),
        ("sealed", pm.sealed),
        ("notes", pm.notes),
    ]:
        if v not in (None, ""):
            L.append(f"- {k}: {v}")
    players = sorted({m.player for m in measurements.pitches if m.player})
    if players:
        L.append(f"- players: {', '.join(players)}")
    L += ["", "## Summary", ""]
    L.append(
        f"- rms deviation of the model from the measurements: "
        f"**{_rms(data.predicted_before - data.measured_cents):.1f} cents before** and "
        f"**{_rms(data.predicted_after - data.measured_cents):.1f} cents after** calibration "
        f"({len(data.observations)} notes)."
    )
    L.append(f"- rms measured deviation from target: {_rms(data.measured_cents):.1f} cents.")
    L += ["", f"![predicted vs measured]({png.name})", ""]
    L += ["## Pitch per note (cents relative to the design target)", ""]
    L.append(
        "| note | target Hz | measured Hz | measured | model before | model after "
        "| err before | err after |"
    )
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for i, o in enumerate(data.observations):
        m, b, a = data.measured_cents[i], data.predicted_before[i], data.predicted_after[i]
        L.append(
            f"| {o.note} | {o.target_hz:.2f} | {o.measured_hz:.2f} | {m:+.1f} | {b:+.1f} | "
            f"{a:+.1f} | {b - m:+.1f} | {a - m:+.1f} |"
        )
    L += ["", "## Fitted correction factors", ""]
    L.append("| factor | value | 1-sigma | status |")
    L.append("|---|---:|---:|---|")
    for name, val, sd, status in _factor_rows(profile):
        sd_txt = f"{sd:.3g}" if sd is not None else "-"
        L.append(f"| {name} | {val:.4g} | {sd_txt} | {status} |")
    if fit is not None and fit.warnings:
        L += ["", "Identifiability warnings:", ""]
        L += [f"- {w}" for w in fit.warnings]
    elif profile.unidentified:
        L += [
            "",
            "Not identified from this data (reported at the prior): "
            + ", ".join(profile.unidentified)
            + ".",
        ]
    L += ["", "## Post-print tuning suggestions", ""]
    big = [h for h in data.advice.holes if h.increase_mm > 0]
    if big:
        L.append("Enlarge (ream or file out) these holes, then re-measure:")
        L.append("")
        L.append("| hole | current diameter (mm) | enlarge by (mm) |")
        L.append("|---|---:|---:|")
        for h in big:
            L.append(f"| {h.hole} | {h.current_diameter_mm:.2f} | +{h.increase_mm:.2f} |")
        L.append("")
        L.append(
            f"Predicted rms error after the changes: {_rms(data.advice.error_after):.1f} cents "
            f"(from {_rms(data.advice.error_before):.1f})."
        )
    else:
        L.append("No hole enlargement is predicted to help.")
    if data.advice.cannot_fix:
        L += [
            "",
            "Notes that stay sharp (enlarging holes only raises pitch; partly fill the hole with "
            "wax/putty or reprint smaller): "
            + ", ".join(sorted(set(data.advice.cannot_fix)))
            + ".",
        ]
    L += [
        "",
        "## Caveats",
        "",
        "- Factors are fitted to one print and one player; they describe the process, not a "
        "universal constant, until several prints agree.",
        "- Pitch-only data cannot separate hole-size, bore-size and end-correction errors; "
        "see the identifiability notes above.",
        "- Blowing pressure, temperature drift and the player's embouchure move pitches by "
        "tens of cents; record them in the measurement file.",
        "",
    ]
    text = "\n".join(L)
    md_path.write_text(text, encoding="utf-8")
    outs = [md_path, png]
    if html_output:
        hp = md_path.with_suffix(".html")
        hp.write_text(_to_html(text, png.name), encoding="utf-8")
        outs.append(hp)
    return outs


def _to_html(md: str, png_name: str) -> str:
    """Minimal Markdown-to-HTML for this report's own constructs (headings, lists, tables)."""
    out = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Validation report</title>",
        "<style>body{font-family:sans-serif;max-width:60rem;margin:2rem auto}"
        "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:2px 8px}"
        "</style></head><body>",
    ]
    table: list[str] = []

    def flush() -> None:
        if table:
            rows = [r.strip("|").split("|") for r in table if not set(r) <= set("|-: ")]
            out.append("<table>")
            for k, r in enumerate(rows):
                tag = "th" if k == 0 else "td"
                out.append(
                    "<tr>"
                    + "".join(f"<{tag}>{html.escape(c.strip())}</{tag}>" for c in r)
                    + "</tr>"
                )
            out.append("</table>")
            table.clear()

    in_list = False
    for line in md.splitlines():
        if line.startswith("|"):
            table.append(line)
            continue
        flush()
        if line.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{html.escape(line[2:])}</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        if line.startswith("!["):
            out.append(f"<img src='{png_name}' alt='predicted vs measured'>")
        elif line.startswith("#"):
            lvl = len(line) - len(line.lstrip("#"))
            out.append(f"<h{lvl}>{html.escape(line.lstrip('# '))}</h{lvl}>")
        elif line.strip():
            out.append(f"<p>{html.escape(line)}</p>")
    flush()
    if in_list:
        out.append("</ul>")
    out.append("</body></html>")
    return "\n".join(out)

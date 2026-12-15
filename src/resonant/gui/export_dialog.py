"""Export dialog: format, bed size, material, segmentation, orientation and ream allowance."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from resonant.geometry.instrument import Instrument

FORMATS = ("stl", "3mf", "step", "svg", "pdf")


class ExportDialog(QDialog):
    """Calls :mod:`resonant.cad`; shows the mesh check report for mesh formats."""

    def __init__(self, instrument: Instrument, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export")
        self.instrument = instrument
        self.format = QComboBox()
        self.format.addItems([f.upper() for f in FORMATS])
        self.bed_x = QDoubleSpinBox()
        self.bed_y = QDoubleSpinBox()
        self.bed_z = QDoubleSpinBox()
        for sp, v in ((self.bed_x, 220), (self.bed_y, 220), (self.bed_z, 250)):
            sp.setRange(10, 2000)
            sp.setSuffix(" mm")
            sp.setValue(v)
        self.material = QComboBox()
        self.material.addItems(["(none)", "PLA", "PETG", "ABS", "RESIN"])
        self.segment = QCheckBox("Split into pieces that fit the bed (STL / 3MF)")
        self.orientation = QComboBox()
        self.orientation.addItems(["auto", "vertical", "horizontal"])
        self.joint = QComboBox()
        self.joint.addItems(["tenon", "oring"])
        self.outer_style = QComboBox()
        self.outer_style.addItems(["cylinder", "taper", "beads"])
        self.ream = QDoubleSpinBox()
        self.ream.setRange(0.0, 5.0)
        self.ream.setDecimals(2)
        self.ream.setSuffix(" mm")
        self.out_dir = QLineEdit(str(Path.home()))
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.export_btn = QPushButton("Export")
        self.check_btn = QPushButton("Check mesh")
        self.export_btn.clicked.connect(self._export_clicked)
        self.check_btn.clicked.connect(self.check)
        self.written: list[Path] = []

        form = QFormLayout()
        form.addRow("Format", self.format)
        bed = QHBoxLayout()
        for sp in (self.bed_x, self.bed_y, self.bed_z):
            bed.addWidget(sp)
        form.addRow("Bed size (x, y, z)", bed)
        form.addRow("Material", self.material)
        form.addRow("", self.segment)
        form.addRow("Orientation", self.orientation)
        form.addRow("Joint", self.joint)
        form.addRow("Outer style", self.outer_style)
        form.addRow("Ream allowance", self.ream)
        d = QHBoxLayout()
        d.addWidget(self.out_dir)
        d.addWidget(browse)
        form.addRow("Output folder", d)
        btns = QHBoxLayout()
        btns.addWidget(self.check_btn)
        btns.addStretch(1)
        btns.addWidget(self.export_btn)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addLayout(btns)
        lay.addWidget(self.report)
        self.resize(560, 560)

    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Output folder", self.out_dir.text())
        if d:
            self.out_dir.setText(d)

    def _options(self) -> dict[str, Any]:
        from resonant.cad import OuterStyle

        mat = self.material.currentText()
        return {
            "outer_style": OuterStyle(kind=self.outer_style.currentText()),  # type: ignore[arg-type]
            "ream_allowance_mm": self.ream.value(),
            "material": None if mat == "(none)" else mat,
        }

    def check(self) -> str:
        """Build the solid and show the mesh check report; returns the text."""
        from resonant.cad import build_solid, check_mesh

        opts = self._options()
        try:
            mesh = build_solid(self.instrument, **opts)
            text = check_mesh(mesh, self.instrument, material=opts["material"]).summary()
        except Exception as exc:
            text = f"check failed: {type(exc).__name__}: {exc}"
        self.report.setPlainText(text)
        return text

    def _export_clicked(self) -> None:
        try:
            self.do_export()
        except Exception as exc:
            self.report.setPlainText(f"export failed: {type(exc).__name__}: {exc}")

    def do_export(self, out_dir: Path | None = None) -> list[Path]:
        """Write the selected format into ``out_dir`` (default: the dialog's folder)."""
        from resonant.cad import (
            Bed,
            JointSpec,
            check_mesh,
            export_3mf,
            export_pdf,
            export_step,
            export_stl,
            export_svg,
            segment_instrument,
        )
        from resonant.cad.export import write_3mf

        inst = self.instrument
        out = out_dir or Path(self.out_dir.text())
        out.mkdir(parents=True, exist_ok=True)
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", inst.name).strip("_") or "instrument"
        fmt = self.format.currentText().lower()
        opts = self._options()
        written: list[Path] = []
        lines: list[str] = []
        if self.segment.isChecked():
            if fmt not in ("stl", "3mf"):
                raise ValueError("segmentation only applies to STL and 3MF")
            bed = Bed(self.bed_x.value(), self.bed_y.value(), self.bed_z.value())
            pieces = segment_instrument(
                inst,
                bed,
                orientation=self.orientation.currentText(),  # type: ignore[arg-type]
                joint=JointSpec(kind=self.joint.currentText()),  # type: ignore[arg-type]
                **opts,
            )
            if fmt == "stl":
                for p in pieces:
                    path = out / f"{stem}_part{p.index + 1}.stl"
                    p.print_mesh.export(path, file_type="stl")
                    written.append(path)
            else:
                written.append(
                    write_3mf(
                        [p.print_mesh for p in pieces],
                        out / f"{stem}.3mf",
                        [f"{stem}_part{p.index + 1}" for p in pieces],
                    )
                )
            for p in pieces:
                rep = check_mesh(p.mesh, material=opts["material"])
                lines.append(f"piece {p.index + 1}: {rep.summary()}")
        else:
            path = out / f"{stem}.{fmt}"
            if fmt == "stl":
                export_stl(inst, path, **opts)
            elif fmt == "3mf":
                export_3mf(inst, path, **opts)
            elif fmt == "step":
                export_step(inst, path, **opts)
            elif fmt == "svg":
                export_svg(inst, path, **opts)
            else:
                export_pdf(inst, path, **opts)
            written.append(path)
            if fmt in ("stl", "3mf"):
                lines.append(self.check())
        lines += [f"wrote {w}" for w in written]
        self.report.setPlainText("\n".join(lines))
        self.written = written
        return written

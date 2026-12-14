"""Physical validation loop (Phase 6): measurements, calibration profiles and reports.

* :mod:`~resonant.calibration.measurements`: measurement data model, file format, importers.
* :mod:`~resonant.calibration.audio`: pitch analysis of a recorded scale.
* :mod:`~resonant.calibration.profile`: correction factors, :class:`CalibrationProfile`,
  corrected forward-model wrappers.
* :mod:`~resonant.calibration.fit`: least-squares fit with identifiability analysis.
* :mod:`~resonant.calibration.materials`: material / process database with acoustic fields.
* :mod:`~resonant.calibration.tuning`: which holes to enlarge after printing.
* :mod:`~resonant.calibration.report`: Markdown/HTML validation reports.

The physical prototype and the measurements themselves still have to be done by a human;
see ``docs/validation-workflow.md``.
"""

from __future__ import annotations

from resonant.calibration.fit import FitResult, fit_corrections
from resonant.calibration.measurements import (
    ImpedanceMeasurement,
    MeasurementSet,
    PitchMeasurement,
    PrintMetadata,
    design_hash,
    import_cents_csv,
    import_frequency_csv,
)
from resonant.calibration.profile import (
    CalibrationProfile,
    ModelCorrections,
    apply_corrections,
    corrected_input_impedance,
    corrected_playing_frequencies,
    load_profile,
    resolve_profile,
    save_profile,
)

__all__ = [
    "CalibrationProfile",
    "FitResult",
    "ImpedanceMeasurement",
    "MeasurementSet",
    "ModelCorrections",
    "PitchMeasurement",
    "PrintMetadata",
    "apply_corrections",
    "corrected_input_impedance",
    "corrected_playing_frequencies",
    "design_hash",
    "fit_corrections",
    "import_cents_csv",
    "import_frequency_csv",
    "load_profile",
    "resolve_profile",
    "save_profile",
]

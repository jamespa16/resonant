"""Rule-of-thumb instrument presets. NOT optimised or validated designs.

See ``docs/families.md`` for the modelling status of each family. :data:`PRESETS` maps a
family name to a project factory ``(key, octave) -> Project`` used by ``resonant new``.
"""

from __future__ import annotations

from collections.abc import Callable

from resonant.presets.clarinet import (
    clarinet,
    clarinet_chart,
    clarinet_project,
    clarinet_targets,
)
from resonant.presets.flute import flute, flute_chart, flute_project, flute_targets
from resonant.presets.oboe import oboe, oboe_chart, oboe_project, oboe_targets
from resonant.presets.ocarina import ocarina, ocarina_chart, ocarina_project, ocarina_targets
from resonant.presets.recorder import recorder, recorder_chart, recorder_project, recorder_targets
from resonant.presets.saxophone import (
    sax_chart,
    sax_project,
    sax_targets,
    saxophone,
)
from resonant.presets.whistle import (
    whistle,
    whistle_chart,
    whistle_project,
    whistle_targets,
    whistle_tonic_midi,
)
from resonant.project import Project

#: Registry used by ``resonant new <preset>``: name -> project factory ``(key, octave)``.
PRESETS: dict[str, Callable[[str, int | None], Project]] = {
    "whistle": whistle_project,
    "recorder": recorder_project,
    "flute": flute_project,
    "clarinet": clarinet_project,
    "saxophone": sax_project,
    "oboe": oboe_project,
    "ocarina": ocarina_project,
}

#: Default key (tonic) of each preset, used by ``resonant new`` when ``--key`` is not given.
DEFAULT_KEYS: dict[str, str] = {
    "whistle": "D",
    "recorder": "C",
    "flute": "D",
    "clarinet": "C",
    "saxophone": "Bb",
    "oboe": "C",
    "ocarina": "C",
}

__all__ = [
    "DEFAULT_KEYS",
    "PRESETS",
    "clarinet",
    "clarinet_chart",
    "clarinet_project",
    "clarinet_targets",
    "flute",
    "flute_chart",
    "flute_project",
    "flute_targets",
    "oboe",
    "oboe_chart",
    "oboe_project",
    "oboe_targets",
    "ocarina",
    "ocarina_chart",
    "ocarina_project",
    "ocarina_targets",
    "recorder",
    "recorder_chart",
    "recorder_project",
    "recorder_targets",
    "sax_chart",
    "sax_project",
    "sax_targets",
    "saxophone",
    "whistle",
    "whistle_chart",
    "whistle_project",
    "whistle_targets",
    "whistle_tonic_midi",
]

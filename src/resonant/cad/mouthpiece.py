"""Mouthpiece interface data.

Fipple heads are generated in :mod:`resonant.cad.mesh`. This module holds the receiver/socket
presets for commercial reed mouthpieces.

Geometry of the fipple head (side section, bore axis horizontal, front/window side up)::

      mouth end                  window            labium
      x=-head_len     x=-wl/2  x=0  x=+wl/2    ramp (labium_angle)
        |  ___________________                          ___
        | |     windway       |\\                       /
        | |  (tapered, h x w) | \\______ jet ______  edge/_______ outer wall
        | |___________________|  window cut ww wide  \\/ undercut
        |#####plug (closed)###|                        \\  bore void ................
        |#####################|_________________________\\_________________________

* The windway is a rectangular channel in the front wall, ``windway_width`` wide and tapering
  from ``1.5 x windway_height`` at the mouth end to ``windway_height`` at the exit (x = -wl/2).
  Its floor sits 0.6 mm above the top of the bore. It is straight (not curved).
* The window is a prismatic cut ``window_length`` (axial, centred at x = 0) by ``window_width``.
  It reaches 0.5 mm into the bore at its sides, so it opens into the bore over its full width.
* The labium edge is the tip of the wedge at x = +wl/2, at the jet centre line, bevelled outward
  at ``labium_angle`` from the bore axis and undercut below at ``LABIUM_UNDERCUT_ANGLE`` (in
  :mod:`resonant.cad.mesh`), so the edge is sharp rather than a step down to the bore.
* Proportions that make the head speak (window / flue, window / bore, windway roof) are in
  :mod:`resonant.geometry.voicing`; :func:`resonant.cad.check_mesh` warns about them.
* The bore is closed upstream (plug) at ``-max(head_stub_length, window_length / 2)``; a longer
  stub leaves a closed void under the windway.
* The head is ``max(body.head_length, windway_length + window_length/2)`` long; if the body head
  is longer, the windway is extended to the mouth end.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SocketSpec:
    """A cylindrical receiver socket for a commercial mouthpiece shank / tenon.

    Attributes:
        name: identifier.
        inner_diameter_mm: socket bore diameter.
        depth_mm: socket depth from the mouth end.
        note: provenance of the numbers.
    """

    name: str
    inner_diameter_mm: float
    depth_mm: float
    note: str = "approximate, verify against your mouthpiece"


#: APPROXIMATE, VERIFY: typical shank-with-cork dimensions. Real mouthpieces vary by maker and
#: cork thickness; measure your own mouthpiece and use a custom :class:`SocketSpec`.
SOCKET_PRESETS: dict[str, SocketSpec] = {
    "clarinet_bb": SocketSpec("clarinet_bb", 24.0, 32.0, "approximate, verify (barrel socket)"),
    "soprano_sax": SocketSpec("soprano_sax", 19.5, 28.0, "approximate, verify (neck cork)"),
    "alto_sax": SocketSpec("alto_sax", 23.0, 34.0, "approximate, verify (neck cork)"),
    "tenor_sax": SocketSpec("tenor_sax", 26.5, 38.0, "approximate, verify (neck cork)"),
    "oboe_staple": SocketSpec("oboe_staple", 4.8, 14.0, "approximate, verify (staple socket)"),
}


def resolve_socket(socket: str | SocketSpec | None, default: str = "clarinet_bb") -> SocketSpec:
    if socket is None:
        return SOCKET_PRESETS[default]
    if isinstance(socket, SocketSpec):
        return socket
    try:
        return SOCKET_PRESETS[socket]
    except KeyError:
        raise ValueError(f"unknown socket {socket!r}; known: {sorted(SOCKET_PRESETS)}") from None

# Test fixtures

## `openwind_reference.npz`

Reference input impedances computed with **OpenWInD 0.12.4** (https://openwind.inria.fr,
GPL-3.0) by `validation/openwind_reference.py`, run in a throwaway virtual environment.
OpenWInD is used **only as an external reference**: no OpenWInD code is copied into Resonant
and it is not a dependency. Only numerical results (resonance frequencies and a decimated
impedance curve) are stored here.

Settings: 1D finite elements (`compute_method="FEM"`), Zwikker–Kosten (`"bessel"`) losses,
plane waves, no bore-discontinuity mass, Nederveen matching volume, Silva et al. (2009)
non-causal radiation (unflanged at the bell; flanged or unflanged at holes as recorded per
case), 25 °C air (OpenWInD's constants are stored in `air`: c, rho, mu, kappa, gamma, Cp).

Cases (`<case>/bore` rows `x0 x1 r0 r1`, `<case>/holes` rows `position radius chimney`, all
SI; `<case>/fingerings` open fractions):

* `cylinder`: L = 0.6 m, r = 7.5 mm.
* `cone`: L = 0.6 m, r = 5 -> 25 mm.
* `flute_like`: the D whistle preset bore (262 mm, r = 6.25 mm) with its 6 holes (3 mm
  chimneys, flanged hole radiation), 7 fingerings (closing from the foot).
* `clarinet_like`: 0.54 m cylinder r = 7.5 mm + 60 mm flare to 15 mm, 4 tone holes and a
  small register hole (12 mm chimney), 6 fingerings.

For each case/fingering `<case>/minima` and `<case>/maxima` hold the first 8 phase zero
crossings of Z (upward = minima, downward = maxima), linearly interpolated on a 0.25 Hz grid
from 40 to 4000 Hz; `<case>/z_coarse` is Z (Pa·s/m^3) on the 400-point `coarse_freqs` grid.
`provenance` records the generation date and options. Regenerate with:

    uv venv /tmp/ow && VIRTUAL_ENV=/tmp/ow uv pip install openwind numpy
    /tmp/ow/bin/python validation/openwind_reference.py tests/data/openwind_reference.npz

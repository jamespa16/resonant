# Building a simple impedance measurement rig

Status: **a guide, not a validated design.** Nobody has built this rig with Resonant yet. Treat
the numbers as starting points and calibrate against a known load (below) before trusting any
curve.

Measuring the input impedance Z(f) of a printed bore lets you compare the model's peak
frequencies, peak heights and widths directly, without a player. The calibration code uses it
to separate wall losses from end-correction errors, which pitch measurements alone cannot do.

## What is measured

`Z = p / U` at the instrument's input plane (Pa s / m^3, exp(+j omega t) convention, as in
`resonant.acoustics`). The rig drives a known volume velocity into the instrument and records
the pressure.

## Option A: two-microphone transfer-function head (ISO 10534-2 style)

A rigid tube (the "impedance tube") of the same internal diameter as the instrument's input
(or with a stepped adapter, see below), a loudspeaker at one end and the instrument at the
other. Two pressure microphones sit in the tube wall at distances `x1` and `x2` from the
instrument end (`x1 > x2`, spacing `s = x1 - x2`).

Parts:
* Two matched electret or MEMS microphones (e.g. identical capsules; matching is done in
  software, below). Flush-mounted in the tube wall through small holes, sealed.
* A compression driver or small loudspeaker coupled through a short horn or tube.
* A stereo audio interface (two input channels at 44.1/48 kHz, one output).
* A tube of 10-25 mm bore, rigid (aluminium, brass or a thick printed tube sealed with epoxy).

Spacing: the usable band is roughly `0.1 c / s < f < 0.45 c / s` (c = 343 m/s). For
`s = 50 mm`: about 700 Hz to 3 kHz. Use two spacings (e.g. 20 mm and 80 mm) to cover a wider
range and merge the results.

Procedure:
1. Excite with a logarithmic sweep or MLS noise (a sweep from 100 Hz to 4 kHz, 5 s, averaged
   10 times).
2. Compute the transfer function `H12(f) = P2(f) / P1(f)` of the two microphones.
3. **Microphone calibration (essential):** swap the two microphones, measure again to get `H21`,
   and use `Hc = sqrt(H12 / H21)` as the channel correction, i.e. `H12_corrected = H12 / Hc`.
4. The reflection coefficient at the instrument plane is
   `R = (H12 - exp(-j k s)) / (exp(+j k s) - H12) * exp(+2 j k x1)`, with `k = omega / c`
   (use the measured temperature for `c`; add the small visco-thermal attenuation of the
   tube if the tube is long).
5. The impedance of the instrument, referred to the plane `x = 0`, is
   `Z = Z_c (1 + R) / (1 - R)` with `Z_c = rho c / (pi a^2)` of the *tube* (a = tube radius). If
   the instrument bore differs from the tube, the adapter volume must be included or
   de-embedded (a short, tapered adapter is better than a step).

## Option B: single microphone with a known source impedance (Dickens / Smith / Wolfe)

Following the style of the Smith/Wolfe impedance head (Dickens et al., 2007): a loudspeaker
drives the instrument through a **high acoustic impedance** (a capillary or a narrow tube
whose impedance is much larger than the instrument's, so the source behaves like a constant
volume-velocity source `U`), and one microphone next to the instrument input measures `p`.
Then `Z = p / U`, with `U` obtained by calibrating against known loads.

Calibration against known loads:
1. Measure a **closed** rigid cylinder (a tube of known length and radius, stopped at the end):
   the model gives its exact impedance (`input_impedance` with no holes and `lossy=True`).
2. Measure an **open** cylinder of the same length and optionally a second length.
3. Solve for the complex gain `G(f)` (and an offset/series term) that maps measured `p` to the
   modelled `Z` of these loads; apply `G` to the instrument measurement. Agreement of a third,
   different known tube to within 1 dB / 0.5 % in peak frequency is a good acceptance test.

## Practical notes

* Temperature: record it (the file format accepts `temperature_c` per curve); 1 degC shifts
  all peaks by ~0.17 % (3 cents).
* Seal the instrument to the head with a gasket or soft putty; leaks look like extra open holes.
* Fingering: close holes with tape or the actual pads. Record the fingering per curve.
* Measure each fingering with the window/mouthpiece in place: the rig measures the **bare
  bore**; the model counterpart is `resonant.calibration.corrected_input_impedance` (excitation
  not included). For a whistle, block the window with tape and drive through the windway
  position, or measure from the foot end instead.
* Absolute amplitude is often uncertain. The calibration fit therefore removes a constant
  gain (in dB) per curve and only uses the *shape* (peak positions, heights relative to the
  curve, widths).

## CSV format expected by Resonant

One file per fingering. Header optional. Columns either

```
f_hz,re,im          # Z in Pa s / m^3, real and imaginary parts
```

or

```
f_hz,mag,phase_deg  # |Z| in Pa s / m^3 and phase in degrees (header must contain "phase")
```

Frequencies in Hz, ascending or not (sorted on import), up to a few thousand points; curves
with more than 300 points are subsampled for the fit. Reference the files from the
measurement file, relative to it:

```toml
[[impedances]]
file = "z_D5.csv"
note = "D5"
temperature_c = 21.5
```

(`resonant.calibration.MeasurementSet.impedances`, `ImpedanceMeasurement`.) The model's own
export for comparison is `resonant analyze proj.toml --impedance-csv model.csv`.

## References

* ISO 10534-2:2023, Acoustics: determination of acoustic properties in impedance tubes, Part 2:
  transfer-function method.
* J. Dickens, J. Smith, J. Wolfe, "High precision measurements of the acoustic impedance of
  wind instruments", Proc. ISMA 2007; and the "Smith / Wolfe" multi-microphone impedance
  spectrometers described on the UNSW Music Acoustics site.
* A. Chaigne, J. Kergomard, *Acoustics of Musical Instruments*, Springer 2016, Ch. 3 and 5.

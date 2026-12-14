# Instrument families

Phase 8 adds rule-of-thumb **presets plus modelling** for several instrument families. They are
starting points for the optimizer, not validated instruments: no family except (partly) the
whistle has been compared with a measured instrument, and the reed models are uncalibrated.

Create a project with `resonant new <family> [--key K] [--octave N] -o project.toml`
(families: `whistle`, `recorder`, `flute`, `clarinet`, `saxophone`, `oboe`, `ocarina`). Every
factory is also available from Python (`resonant.presets`), e.g. `recorder_project("F")`.

## Summary

Pitch error is the predicted playing frequency (`resonant.acoustics.playing_frequencies`, 20 C,
50 % RH) minus the equal-tempered target, over every chart note of the default key. The
presets were fitted (least squares on hole positions, diameters and, where it helped, the
bore length) to the model itself, so they only show that the preset is self-consistent in the
model, not that a printed copy would play in tune. Regression thresholds are in
`tests/test_families.py`.

| Family | Default key | Excitation | Bore | Notes | rms (cents) | max (cents) | Status |
|---|---|---|---|---|---|---|---|
| whistle | D | fipple | cylinder | 14 | 36.5 | 77.7 | rule of thumb (unchanged since Phase 0) |
| recorder | C (F: alto) | fipple | cylinder + cone | 16 | 33.2 | 86.7 | rule of thumb |
| flute | D | air jet | slight cone | 14 | 5.7 | 9.4 | rule of thumb |
| clarinet | C (B-flat: lowest Bb2) | single reed | cylinder + bell flare | 14 | 1.9 | 3.7 | approximate reed numbers |
| saxophone | B-flat | single reed | truncated cone | 14 | 22.6 | 45.9 | toy |
| oboe | C | double reed | truncated cone | 14 | 24.8 | 40.6 | experimental |
| ocarina | C | Helmholtz | proxy cylinder | 7 | 0.0 | 0.0 | separate lumped model |

Non-reference keys are obtained by scaling and are less accurate (tens of cents; see below).

## Common assumptions

* The 1D plane-wave transfer-matrix model of `resonant.acoustics` is used for every family
  except the ocarina. `x = 0` is the excitation plane; the head (windway, mouthpiece, staple)
  is represented by the excitation parameters, not by bore geometry.
* Preset geometry for the reference key is tuned against the model; other keys are scaled.
  Fipple and air-jet presets scale by geometric similarity (lengths and radii with the
  wavelength ratio), or with the square root for radii (whistle). Reed presets scale only the
  air column beyond the mouthpiece (fixed mouthpiece and bore radius at the joint, as it is a
  commercial part) about the effective length, so hole diameters are fixed and errors grow
  with the transposition (a few tens of cents within a fourth).
* Fingering charts are transposable semitone-offset templates, listed in
  `resonant/presets/<family>.py`. Cross fingerings were only kept where the model plays them
  within the tolerance (the flute lost its fork-fingered F and C natural for this reason).
* Folded and bent bores: the 1D model treats a bend as straight length. This is a known
  approximation (a bend adds a small extra mass correction and some mode coupling at high
  frequency). Bends or folded bores are metadata only here: there is no `Bend` element and no
  3D solver. A folded design must be given as its unfolded axial length and bent in CAD by
  hand.

## Recorder

Baroque-style soprano in C / alto in F: fipple head, cylindrical head joint then a conical
body tapering toward the foot, a thumb hole on the back (azimuth pi) and seven front holes. The
real double holes of the two lowest fingers are single holes. The chart has 10 first-register
notes (C5-B5 including the cross-fingered F, F#, G#, Bb) and 6 second-register notes that use
the thumb at the half-open position (open fraction 0.5) with the low-register finger pattern
and resonance 2. Known gaps: the cross-fingered notes are the least accurate; the real
fingering of the second register differs from "same pattern, half thumb" (it is
note-specific); half-holing of a single hole is approximated by the Keefe model with an open
fraction (roughly right for slits, not for real thumb pinching); jet and windway behaviour is
not modelled.

## Transverse flute

Simple-system keyless flute in D: air-jet embouchure with a stopper (cork) 17 mm upstream of
the embouchure hole, near-cylindrical bore tapering 5 % toward the foot, six holes, major
scale in two registers (resonances 1 and 2). The jet's blowing-pressure dependence is not
modelled (a real player adjusts pitch by tens of cents with the embouchure); the cork distance
and embouchure dimensions were not tuned.

## Clarinet / chalumeau

Single reed on a cylinder with a 45 mm flare at the bell, a 2.5 mm register hole on the thumb
side and six finger holes. Lowest note C3 (B-flat key: Bb2).

**Resonance indexing for reeds.** `playing_frequencies` finds the upward zero crossings of the
phase of `1/Z_load` (the maxima of the load impedance), counted from low frequency. A reed on
a cylinder gives only odd harmonics, so resonance 1 is the fundamental and **resonance 2 is the
second impedance peak, i.e. the 3rd harmonic** (the clarion register, a twelfth up). This is
confirmed by `test_clarinet_register_is_third_harmonic` (ratio of f2/f1 between 2.7 and 3.1,
below 3 because of the reed and mouthpiece compliance). For the conical instruments (saxophone,
oboe) all harmonics are present and resonance 2 is the octave.

The chart has the 7 chalumeau notes (register hole closed) and the 7 clarion notes
(register hole open); the six-hole instrument has no throat keys, hence a sixth-sized gap
between the registers.

**Mouthpiece socket.** The preset uses `mouthpiece_volume = 1.0e-5 m^3` as the *equivalent*
volume of a standard B-flat clarinet mouthpiece plus barrel, and the library-default reed
values (tip opening 1.0 mm, width 13 mm, stiffness 8e6 Pa/m, resonance 2.5 kHz, damping 0.4).
**All of these are approximate.** The reed values are not calibrated and the mouthpiece
volume has to be measured for a real mouthpiece (volume and the "missing length" depend on its
internal chamber). Export with `build_solid(inst, socket="clarinet_bb")`; the socket
dimensions are themselves marked "approximate, verify" in `resonant.cad`.

## Saxophone-like toy

A single truncated cone (12 mm to 56 mm bore, 549 mm), `mouthpiece_volume` equal to the volume
of the missing apex cone (the classic rule), an octave vent and six large *keyed* holes
(`kind="keyed"`, `pad_height` 4 mm). It is a toy: one row of holes instead of about 20 keys,
no bell, an unrealistic hole size up to 26 mm. The model lumps the mouthpiece volume as a
cylinder of the joint radius rather than the cone it replaces, which is inaccurate for high
registers (the second register of the toy runs up to about 45 cents flat). Export with
`socket="soprano_sax"`.

## Oboe-like (experimental)

Narrow truncated cone with a 47 mm staple (continuing the bore cone) and a lumped reed
cavity equal to the missing cone tip, an octave vent and six holes. The double-reed
parameters are library defaults and uncalibrated; the tip opening, reed volume and the
strongly variable embouchure of a real double reed make this the least trustworthy family.
Real oboes have bore profiles optimized per note and many keys; the preset only demonstrates
the pipeline (model, chart, CAD staple socket `oboe_staple`). Treat its numbers as
illustrative.

## Ocarina (vessel flute): Helmholtz model

The 1D TMM does not apply to a vessel flute (a closed cavity much smaller than the
wavelength), so `resonant.acoustics.helmholtz` provides a lumped model:

    f = c / (2 pi) * sqrt( (G_window + sum_i s_i G_i) / V ),   G = A / (t + 2 * 0.85 a)

for volume `V`, openings of area `A` (equivalent radius `a`) in a wall of thickness `t`, and
open fractions `s_i`. API: `vessel_frequencies(volume, window, holes, fingerings, air)` with
`Openings` pytrees (JAX, differentiable), `circular_openings`, `conductance`,
`diameter_for_conductance`. The tests compare it to the closed formula.

In the project file the vessel is stored as an ordinary `Instrument` with `family="ocarina"`: a
*proxy* cylinder with the same volume (the real egg shape is not generated), a `Fipple`
whose window area gives the sound window, and six holes. `resonant.presets.ocarina` converts
it (`vessel_from_instrument`, `ocarina_frequencies`). The CAD builds the proxy as a printable
tube with a fipple head. Known gaps: mutual interaction of nearby holes is ignored (real
totals are lower, so crowded holes play sharp); half-holes are linear in the open fraction;
the jet, the windway, wall radiation, losses and the typical pitch rise with blowing pressure
are not modelled. **`resonant analyze` and the optimizer use the TMM and are not meaningful
for this family;** use `ocarina_frequencies`.

## Not implemented

* A `Bend` element, curved/folded bores, 3D geometry (see milestone M8 in the roadmap).
* Bassoon, bagpipes, brass, free-reed instruments.
* Calibration of any reed or jet parameter against measurements (Phase 6).

# Validation workflow: print, measure, calibrate, re-optimize

The Phase 6 software is in `resonant.calibration` (see `ROADMAP.md`). **The physical prototype
and the measurements themselves still need to be done by a human**: no instrument has been
printed or measured with this tooling yet, and the shipped material numbers are unmeasured
placeholders.

```
design  ->  print  ->  measure  ->  calibrate  ->  re-optimize  ->  print again
 (project.toml)  (STL)   (WAV / tuner CSV / Z(f))   (profile)      (project.calibration)
```

## 1. Print

Export with `resonant export` and record how you printed: printer, material, process, layer
height, nozzle, post-processing (reamed? sealed? acetone-smoothed?). Use the hole-size
compensation of `resonant.cad.materials` and note any change you made. Do not edit the
instrument geometry in the project between printing and measuring: the measurement file stores
a hash of the geometry (`design_hash`) and `calibrate fit` warns if it differs.

## 2. Measure

Warm up the instrument (the model's default 20 degC is not playing temperature; see
`PhysicalConditions`), record the room temperature and humidity, and play each note of the
chart steadily at a **normal** blowing pressure (also record soft/loud if you want the scatter).

* From a recording: `resonant measure pitch scale.wav --project proj.toml -o proj.measurements.toml --material PLA --process FDM --layer-height 0.2 --temperature 22`.
  Play the notes in ascending order, with a short pause (or a legato scale; notes are
  also split on pitch changes). Check the printed table: missing notes are listed.
* From a tuner app: export `note,cents` (cents relative to your design target, with the app's
  reference pitch set to the project's `reference_pitch`) or `note,frequency_hz`, then
  `resonant measure import tuner.csv --kind cents --project proj.toml -o proj.measurements.toml`.
* Impedance (optional, see `impedance-rig.md`): add `[[impedances]]` entries to the file.

## 3. Calibrate

```
resonant calibrate fit proj.toml proj.measurements.toml --profile PLA-0.2mm-FDM
resonant calibrate report proj.toml proj.measurements.toml --profile PLA-0.2mm-FDM -o report/report.md --html
```

The fit estimates five factors: a wall-loss multiplier, a tone-hole end-correction scale, a
window/reed excitation scale, a hole-diameter offset and a bore-radius offset, with priors
toward "no correction". Read the identifiability section of the output:

* Pitch-only data cannot separate hole diameter, bore radius and end-correction scale (they
  all move pitches in similar ways), and barely sees wall losses at all. Factors the data do
  not determine are reported as **not identified** and stay near their prior.
* Impedance curves add information on losses and peak positions. Use `--freeze` to hold
  factors you know.
* Fit with many notes and several fingerings (cross-fingerings help to separate the factors),
  and do not trust a fit with fewer measurements than free parameters.

The profile is written to `calibrations/<name>.toml` next to the project (or to
`~/.config/resonant/calibrations/` to share between projects). `--set-project` stores the name
in the project (`calibration = "..."`); `resonant analyze` then applies it. Profiles for known
materials start from `resonant calibrate profiles` (database: `src/resonant/calibration/data/
materials.toml`, extend it in `~/.config/resonant/materials.toml`).

## 4. Tune the print and re-optimize

The report lists which holes to enlarge to fix the measured errors (using the calibrated
model's sensitivities). Holes can only be made larger after printing; sharp notes need putty
or a reprint. For the next print, re-optimize the design with the calibrated model so the
systematic print error is compensated in the geometry rather than by hand.

## 5. Publish validation results with each release

Copy `validation/releases/TEMPLATE.md` to `validation/releases/<version>.md`, fill it in from
`calibrate report` (printer/material, factors with uncertainties, per-note errors before and
after, photos/recordings), and link it from the release notes. State plainly what was and
was not validated. Raw measurement files and the profile used belong next to the report.

## Milestone 3 check

"A printed whistle plays its full scale within +-10 cents of the design" is checked by the
`measured` column of the report (cents relative to target) after the post-print tuning step.

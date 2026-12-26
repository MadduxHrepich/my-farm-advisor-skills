# Local Instructions

## Purpose

This folder owns the reusable grower-level Row Crop Intelligence Dashboard: runtime discovery,
meteorological and Sentinel-2 NDVI metrics, SSURGO survey soil index, CSV tables, a
self-contained Plotly HTML dashboard, and optional static storyline PNGs.

## Safe edit scope

Edits should stay inside this folder and its children unless the user explicitly asks for a
broader skill change. Do not change the parent `eda/INDEX.md`, sibling EDA workflows, or root
policy except for the documented routing/index hook when explicitly requested.

## Read nearby docs first

Read `GUIDE.md` for the workflow and `DASHBOARD_INFO.md` for the assignment/project notes.
For routing context read `../INDEX.md` and `../../SKILL.md`; for shared data conventions read
`../../data-pipeline/README.md` and `../../../AGENTS.md`. Start from the root validation
contract `../../../AGENTS.md` before adding assets.

## Data boundary

Inputs are read only from `${DATA_PIPELINE_DATA_ROOT}/data-pipeline` (default root
`~/my-farm-advisor-runtime`). The default output is
`${DATA_PIPELINE_DATA_ROOT}/data-pipeline/growers/<grower>/derived/dashboard/`; any `--out`
must resolve inside the same `data-pipeline` folder. Never read, copy, or commit runtime
inputs, downloaded assets, or generated `data/` outputs.

## Interpretation boundary

Keep outputs descriptive and evidence-first:

- Missing soil, NDVI, weather, or crop data must display as `No data` (or `No crop data`),
  never as zero or a guessed fill.
- The soil score is a 0–100 **class-project SSURGO survey index**, not a lab soil test.
- No significance tests, causal claims, yield predictions, or next-crop forecasts are added
  to captions, tables, figures, or findings.

## Local validation

Run from the repository root:

```bash
./scripts/validate.sh
```

Run the unit tests with the runtime virtualenv:

```bash
/home/coder/my-farm-advisor-runtime/data-pipeline/.venv/bin/python -m unittest \
  discover -s my-farm-advisor/eda/grower-dashboard/src/tests -v
```

Inspect any regenerated storyline PNGs against the five-point vision review in
`../../../CONTRIBUTING.md` before treating them as done.

## Local-delta-only reminder

This nested AGENTS.md records only local workflow instructions. Do not duplicate root-wide
vendor, asset, or validation policy here; use the root `../../../AGENTS.md` as the source of
truth.

# Smart Energy Intelligence

A CMPS 262 Milestone 2 analysis of building electricity consumption. The project groups buildings by their usage patterns and compares approaches for identifying unusually high consumption. It uses a cleaned, site-stratified 2016–2017 sample from the Building Data Genome Project 2 (BDG2).

**Contributors:** MHD Hazem Idilbi and Hadi Fakhouri.

## Methodology

- Validate the Milestone 1 R-to-Python data handoff and assess annual coverage.
- Build annual, area-normalized profiles and compare k-means and Ward clustering on 2016 data. Assess 2017 assignments, feature sensitivity, and bootstrap stability.
- Fit per-building median and contextual ridge predictors on January–September 2016; calibrate residual thresholds on the final quarter and evaluate on 2017 data. Compare an hour-of-week baseline and alternative calibration.
- Examine alert burden, example alerts, and sensitivity to artificial consumption spikes. The data contain no confirmed fault labels, so synthetic detection does not establish real-world fault recall.

## Results

The selected k-means solution has two clusters across 70 training buildings. Of 68 buildings with profiles in both years, 66 retained their assignments (adjusted Rand index 0.869). The contextual model improved 2017 mean absolute error over the building median for 59 of 74 evaluated buildings. These are retrospective, sample-specific results; the [full report](milestone_2/results/report.html) discusses calibration, limitations, figures, and supporting tables.

## Technology and structure

Python 3.10+ with NumPy and Matplotlib; exact versions are in `milestone_2/requirements.txt`. The input is a cleaned CSV exported by the earlier R milestone.

```text
milestone_2/
  analysis.py          Analysis and HTML report generation
  requirements.txt     Python dependencies
  README.md            Original milestone instructions
  results/             HTML report, figures, and CSV result tables
output/                Local input export (not included in Git)
```

## Reproduction

The original cleaned input is approximately 200 MB and is excluded from this repository. To reproduce the published results, obtain the **same Milestone 1 cleaned export** and place it at `output/electricity_cleaned_sample.csv`. The original Milestone 1 cleaning code and export are not included here; the upstream BDG2 data alone will not reproduce the exact sample without that preprocessing. A different compatible export can be supplied with `--input`, but its results may differ.

From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r milestone_2/requirements.txt
python milestone_2/analysis.py
```

Open `milestone_2/results/report.html` locally; its relative links point to the accompanying figures and tables. The script writes results to that directory by default. To keep the checked-in results untouched, use `python milestone_2/analysis.py --input /path/to/export.csv --output /path/to/results` instead.

## Data source and attribution

The input is a cleaned and filtered derivative of the [Building Data Genome Project 2 dataset](https://github.com/buds-lab/building-data-genome-project-2), described by Miller et al. (2020), [*Scientific Data*](https://doi.org/10.1038/s41597-020-00712-x). The dataset's [upstream license](https://github.com/buds-lab/building-data-genome-project-2/blob/master/LICENSE) permits sharing and adaptation subject to its attribution and share-alike conditions. The upstream license file labels itself “Attribution-ShareAlike 4.0 Unported” while its text refers to version 3.0; consult the source license when redistributing data or adaptations. The cleaned input is not distributed in this repository. The result tables and figures are derived from the cleaned sample.

This implementation was developed with Codex assistance, as disclosed in the original milestone instructions.

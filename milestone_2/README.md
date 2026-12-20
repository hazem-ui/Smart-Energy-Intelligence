# Smart Energy Intelligence — Milestone 2
MHD Hazem Idilbi and Hadi Fakhouri · CMPS 262

Run from the project folder with Python 3.10+:

```sh
python3 -m pip install -r milestone_2/requirements.txt
python3 milestone_2/analysis.py
```

Open `milestone_2/results/report.html`. The script reads the Milestone 1 export
at `output/electricity_cleaned_sample.csv`. Use `--input` and `--output` to
run against a different export or write elsewhere.

All analysis code is in `milestone_2/analysis.py`. The numbered sections cover
data loading, clustering and stability, prediction baselines, alert diagnostics,
and report generation. The script generates a single HTML report with the
supporting charts and tables in `milestone_2/results/`.

1. Validate the R-to-Python handoff and report annual coverage.
2. Construct interpretable building profiles and fit clustering models on 2016.
3. Compare models and check stability in 2017.
4. Fit and calibrate consumption baselines on 2016. Compare their 2017 errors,
   examine flagged hours, and evaluate sensitivity using artificial spikes.
5. Export the analysis, figures and supporting CSVs to `results/`.

The syllabus requires team members to verify the work, explain their choices,
and disclose material AI assistance. This implementation was developed with
Codex assistance. Review the choices and results together and follow the course's
instructions for disclosure.

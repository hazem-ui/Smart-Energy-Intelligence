# CMPS 262 - Milestone 2
# MHD Hazem Idilbi and Hadi Fakhouri
# Smart Energy Intelligence

"""Model building electricity consumption using the Milestone 1 R export."""
# Part 1: Setup and input data

import argparse
import csv
import html
from collections import defaultdict
from datetime import date
from pathlib import Path
from string import Template

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
SEED = 262


REPORT_TEMPLATE = """<!doctype html><html lang="en"><meta charset="utf-8">
<title>Smart Energy Intelligence — Milestone 2</title>
<style>body{max-width:1020px;margin:44px auto;padding:0 20px;font:16px/1.6 system-ui;color:#183044}
table{border-collapse:collapse;font-size:.88rem;margin:1em 0}th,td{border-bottom:1px solid #ccd9e2;padding:7px 10px;text-align:left}
th{background:#eef5f9}img{max-width:100%}h1,h2{line-height:1.2}code{background:#eef5f9}</style>
<h1>Smart Energy Intelligence</h1>
<p>Milestone 2 — Python Modeling and Evaluation<br>MHD Hazem Idilbi and Hadi Fakhouri · CMPS 262 · Fall 2026</p>
<h2>1. Objective and data handoff</h2>
<p>Can we identify stable groups of buildings from their electricity-use patterns and flag unusually high
consumption relative to a building’s expected use? We use the cleaned 2016–2017 BDG2 sample exported
by Milestone 1. The input contains ${row_count} building-hour rows,
${building_count} buildings and ${site_count} sites.
Missing electricity is omitted from calculations. The R spike flag is retained for review.
An annual profile requires 70% usable electricity, valid area, and enough information to compute the ratios.
Annual coverage is provided in <a href="annual_coverage.csv">the coverage table</a>.</p>
<h2>2. Building profile clustering</h2>
<p>Each building contributes one row per year. Features describe normalized consumption level,
relative variability, overnight use (00:00–05:59 versus 08:00–17:59), and weekend use.
We log-transform mean hourly kWh/m² and use log(1 + coefficient of variation) to reduce the influence
of large values. The 2016 mean and standard deviation set the scale for both years.
Site and building usage are kept as context. The single mean is a reference for squared distance.
K-means and Ward are compared for 2–6 clusters using silhouette and minimum cluster size.
The selection rule is the highest 2016 silhouette among candidates with at least three buildings per cluster.</p>
${model_scores}
<p>${method} with ${cluster_count} clusters was selected on ${training_count} buildings.
Its silhouette was ${silhouette_score}. The table shows cluster centroids in interpretable units
(back-transformed where applicable). Cluster ${most_intense} has the highest typical normalized consumption and cluster ${most_overnight}
has the highest overnight-to-daytime ratio. These describe electricity behavior and can reflect building
use or schedules. They do not establish inefficiency. The plot gives each building equal weight.</p>
${cluster_summary}
<img src="cluster_profiles.png" alt="Weekday hourly electricity profiles by cluster">
<p>For the ${paired_count} buildings with profiles in both years, 2017 profiles were assigned to the nearest
2016 centroid in the original standardized feature space. ${agreement} stayed in the same group.
The adjusted Rand index was ${adjusted}, which measures agreement in group membership after accounting
for chance. Ward assignments in 2017 use this nearest-centroid extension.
Transitions can reflect changes in operations, missing data, or a profile near a cluster boundary.</p>
${transition_table}
<p>We refit the selected algorithm with the same number of clusters, omitting one feature at a time.
The adjusted Rand index compares each refit with the original 2016 grouping. The weekend-to-weekday
ratio drives the strongest changes, so the two groups mainly describe differences in weekly schedules.</p>
${sensitivity_table}
<h3>Proposal features and stability</h3>
<p>We added peak load per square meter, peak-to-average use, typical peak hour,
nighttime share, and deviation from a rolling baseline. The original
log relative variability already measures the coefficient of variation.
Typical peak hour is the hour with the highest median consumption.
Sine and cosine keep nearby hours close across midnight.
Nighttime share uses 00:00–05:59. Rolling deviation averages the absolute
difference from the prior 24-hour mean, scaled by mean consumption.
Each window requires at least 18 observations.</p>
${feature_sets}
<p>Both feature sets use the same buildings and cluster count. Each scaler is
fitted on 2016. Silhouette is descriptive within each feature space because
adding variables changes distances. The 2017 agreement and adjusted Rand index
show how much each grouping transfers to the following year. The expanded
set improved agreement by one building (67 of 68 versus 66 of 68), while
its own-space silhouette was lower. We retain the four-feature fit for the
main analysis because it is simpler to interpret and the temporal gain
from the expanded set was small in this cohort.</p>
<p>We resampled 2016 buildings with replacement 100 times, refitted scaling and
K-means, and compared assignments for buildings left out of each resample.
We evaluated ${bootstrap_count} replicates containing at least two reference
clusters among the left-out buildings. Median adjusted Rand index was
${bootstrap_median}, with a 10th percentile of ${bootstrap_low}.
The low tail shows that some resamples produce substantially different groups
even though membership transfers well across years for the original cohort.</p>
<img src="cluster_elbow.png" alt="K-means elbow plot">
${elbow_values}
<p>The elbow shows the trade-off between fit and cluster count. Adding a third
cluster improves the fit, but the 2016 comparison shows that it isolates a
single building. We combine the elbow with silhouette and minimum cluster size.</p>
<h3>Building type by cluster</h3>
${type_table}
<img src="cluster_building_types.png" alt="Building-use composition by cluster">
<p>Education and office buildings appear in both groups and make up a larger
share of the smaller cluster. The groups describe consumption patterns within
this sample. The building types were used to interpret the groups afterward.
Small category counts and shared sites limit inference beyond this sample.</p>
<h2>3. Expected consumption and unusually high hours</h2>
<p>For each building we fit two predictors on January–September 2016. The baseline predicts the
building median. The contextual model fits ridge regression on log(1 + kWh), using cyclical clock-hour
terms, weekend interactions and heating/cooling terms around 18°C. Missing temperature uses the training
median with a missingness indicator. A fixed ridge penalty of 1 stabilizes the fit.
October–December 2016 residuals set a building-specific upper threshold at the 99th percentile for each model.
An hour is flagged when observed kWh minus predicted kWh exceeds that threshold.</p>
<p>2017 evaluation covers ${evaluation_count} buildings and ${evaluation_hours} usable hours.
We use mean absolute error per m² and summarize each building equally. The contextual model
improved MAE in ${improved} buildings. Between these two predictors, the preferred model under the majority-of-buildings criterion
is the <strong>${chosen}</strong>. This retrospective comparison uses 2017 outcomes to identify the preferred
predictor; an additional period would be needed to independently evaluate that choice.</p>
${metric_summary}
<img src="prediction_errors.png" alt="Building-level prediction errors for the two models">
<p>The buildings below had the largest increases in contextual MAE relative to the fixed baseline.
They are candidates for checking schedule changes and seasonal drift. A threshold calibrated only on
the final quarter of 2016 may transfer unevenly across seasons.</p>
${largest_errors}
<h3>Hour-of-week baseline</h3>
<p>We also tested the proposed baseline. Each building predicts the median for
the same weekday and hour from January–September 2016. Slots with fewer than
five usable readings fall back to the building median. The baseline uses the
same Q4 residual percentile and 2017 evaluation hours as the other models.</p>
${weekly_table}
<p>The contextual model had lower MAE than the hour-of-week baseline in
${contextual_wins} of ${evaluation_count} buildings. The weekly baseline tests
how much of the prediction can be explained by a recurring schedule alone.
Its median MAE was slightly lower than that of contextual ridge. For this
sample, a weekly schedule is a competitive default; the contextual model
provides a complementary comparison that adjusts for temperature.</p>
<h3>Alert burden and calibration</h3>
<p>The highest contextual alert rate under Q4 calibration was ${focus_rate} for ${focus_id}.
Its highest month was ${focus_month}, with ${focus_month_rate} of usable hours flagged.
As a sensitivity check, we built a second threshold using pooled out-of-fold residuals from all four
2016 quarters. Each quarter was predicted by a model trained on the other quarters. We kept the
original 2017 predictions fixed so the comparison isolates the effect of changing the threshold.
This is retrospective calibration. No 2017 outcomes enter either threshold.</p>
<p>For this building, the all-quarter threshold flagged ${focus_alt} of 2017 hours.
Across buildings the median changed from ${original_median} to ${alt_median}. The maximum
under all-quarter calibration was ${alt_max}, for ${highest_alt_building}. A lower alert rate can reduce review workload,
but true faults could also be missed. The alternative pools errors from fits that differ from the
fixed January–September model, so its threshold is an empirical sensitivity check.</p>
<img src="seasonal_alerts.png" alt="Daily observed electricity, predictions, and thresholds for the most flagged building">
<p>Using the same sampled hours and a 50% artificial increase, the mean fraction of newly triggered
alerts fell from ${original_detection} with Q4 calibration to ${alternate_detection} with
all-quarter calibration. For ${focus_building}, it fell from ${focus_original_detection}
to ${focus_alternate_detection}. At each threshold, an hour already flagged before injection
does not count as a new detection. These results show a trade-off between review workload and
sensitivity to artificial spikes. Without confirmed faults, we cannot choose a threshold based on
real-world detection performance.</p>
<p>See <a href="monthly_alert_rates.csv">monthly alert rates</a> and
<a href="calibration_comparison.csv">annual calibration comparison</a>.</p>
<h3>Investigating the three highest alert rates</h3>
<p>For each building, the table shows its highest-alert month under Q4 calibration.
The 2016 and 2017 observed columns compare the same calendar month. All energy
columns show monthly medians over usable hours. Residuals compare each hour's
observed and predicted use before taking the median.</p>
${high_alert_table}
<img src="high_alert_buildings.png" alt="Monthly use and alert rates for the three most flagged buildings">
<p>Moose and Bull had substantially higher observed monthly medians than in
the same month in 2016. Gator had almost the same observed July median in both
years, but the model predicted a lower median in July 2017. This points to
underprediction as a plausible contributor at Gator. Bull's June alert rate
stayed around 55% under both thresholds.</p>
<p>For deployment, these cases need a review of the meter and building schedule.
A persistent gap between expected and observed use suggests the threshold is
responding to a sustained change. The readings alone cannot identify its cause.
<a href="high_alert_buildings.csv">Full monthly evidence</a>.</p>
<h3>When the methods disagree</h3>
<p>One example per alert type is selected by the largest area-normalized exceedance above a
threshold that triggered an alert. The strongest example in each category comes from
${example_building}.
These examples illustrate the alert rules. In a baseline-only case the reading exceeds the constant
cutoff but is within the contextual cutoff. A contextual-only case crosses the contextual
cutoff even though it is below or equal to the constant cutoff.</p>
${example_table}
<img src="alert_cases.png" alt="Observed electricity and alert cutoffs within 24 hours of each example">
<h3>Artificial spikes and alert burden</h3>
<p>We added 25%, 50%, or 100% to the same set of up to 200 sampled positive 2017 readings per
building. Eligible hours were unflagged by both methods at the 99th-percentile threshold and had no
R spike flag. We reused these hours across calibration percentiles. The table pairs median observed
alert rates with mean newly triggered detection rates across buildings. An hour already
flagged at a more permissive threshold does not count as a new detection. Read each detection result alongside its
alert burden. Observed alert rates measure review workload because the original data have no
confirmed fault labels. <a href="threshold_sensitivity.csv">Building-level results</a>.</p>
${burden_table}
<h2>4. Conclusions and limitations</h2>
<p>${retained_assignments} of ${final_paired_count} comparable buildings kept their cluster assignment from
2016 to 2017. The groups depended most strongly on the weekend-to-weekday consumption ratio,
so they are best interpreted as profiles of weekly electricity use. The contextual model lowered
2017 prediction error in ${final_improved} of ${final_evaluation_count} evaluated buildings compared with the
building median baseline.
Residual alerts can help prioritize meter and operations review. No verified fault labels are available,
so observed alerts have unknown precision and synthetic detection rates do not establish real fault recall.</p>
<p>The site-stratified sample and coverage filters limit generalization. Milestone 1 explored both years
and applied a pooled coverage screen, so 2017 is a temporal check within the retained cohort.
The R zero-run cleaning can remove genuine closures and suppress some unusual low usage.
Weather gaps, missing observations and unobserved occupancy or schedule changes affect the results.
The anomaly analysis focuses on unusually high individual readings. Clusters and alerts should be
reviewed with site context before making operational decisions.</p>
<p>This milestone uses exploratory building-type comparisons and prediction
diagnostics. Formal hypothesis testing, inferential regression-coefficient
analysis, and full time-series decomposition remain outside this modeling report.</p>
<p>Source: Building Data Genome Project 2, Miller et al. (2020),
<a href="https://doi.org/10.1038/s41597-020-00712-x">doi:10.1038/s41597-020-00712-x</a>.
Supporting CSVs and execution instructions accompany this report.</p></html>"""


def load(path):
    readings = defaultdict(list)
    meta = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            b = row["building_id"]
            t = row["timestamp"]
            year = int(t[:4])
            if year not in (2016, 2017):
                raise ValueError(f"Unexpected year: {t}")
            m = (row["site_id"], row["primaryspaceusage"], float(row["sqm"]))
            if meta.setdefault(b, m) != m or m[2] <= 0:
                raise ValueError(f"Inconsistent metadata: {b}")
            def number(field):
                value = row[field]
                return float(value) if value not in ("", "NA") else np.nan
            y = number("kwh")
            if np.isfinite(y) and y < 0:
                raise ValueError(f"Negative cleaned reading: {b}, {t}")
            hour = int(row["hour"])
            weekend = row["day_type"] == "Weekend"
            temperature = number("airTemperature")
            spike = row["spike_flagged"] == "TRUE"
            readings[b, year].append((t, hour, weekend, temperature, y, spike))
    if not readings:
        raise ValueError("Input contains no readings")
    for key, rows in readings.items():
        if len({r[0] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate building-hour in {key}")
    return readings, meta


# Part 2: Building profiles and clustering

FEATURES = ("log mean kWh/m²", "log relative variability",
            "night/day ratio", "weekend/weekday ratio")


def profile(rows, area):
    _, h, w, _, y, _ = arrays(rows)
    if np.mean(np.isfinite(y)) < .70:
        return None
    day = (h >= 8) & (h < 18)
    night = h < 6
    masks = (day, night, w, ~w)
    if any(not np.isfinite(y[m]).any() for m in masks):
        return None
    day_mean, night_mean, weekend_mean, weekday_mean = [np.nanmean(y[m]) for m in masks]
    mean = np.nanmean(y)
    if min(mean, day_mean, weekday_mean) <= 0:
        return None
    return [np.log(mean / area), np.log1p(np.nanstd(y) / mean),
            night_mean / day_mean, weekend_mean / weekday_mean]


def arrays(rows):
    t, h, w, temp, y, spike = zip(*rows)
    return np.array(t), np.array(h), np.array(w), np.array(temp), np.array(y), np.array(spike)


def distances(x, centers):
    return ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)


def kmeans(x, k, seed):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(20):
        centers = x[rng.choice(len(x), k, replace=False)]
        for _ in range(100):
            labels = distances(x, centers).argmin(axis=1)
            if len(set(labels)) < k:
                break
            new = np.array([x[labels == j].mean(axis=0) for j in range(k)])
            if np.allclose(centers, new):
                loss = distances(x, new).min(axis=1).sum()
                if best is None or loss < best[0]:
                    best = loss, labels, new
                break
            centers = new
    if best is None:
        raise ValueError(f"K-means could not fit {k} nonempty clusters")
    return best[1:]


def ward(x, k):
    groups = [[i] for i in range(len(x))]
    centers = list(x)
    while len(groups) > k:
        weights = np.array([len(g) for g in groups])
        costs = distances(np.array(centers), np.array(centers))
        costs *= weights[:, None] * weights / (weights[:, None] + weights)
        costs[np.tril_indices(len(groups))] = np.inf
        i, j = np.unravel_index(costs.argmin(), costs.shape)
        groups[i].extend(groups.pop(j))
        centers[i] = x[groups[i]].mean(axis=0)
        centers.pop(j)
    labels = np.empty(len(x), dtype=int)
    for j, group in enumerate(groups):
        labels[group] = j
    return labels, np.array(centers)


def silhouette(x, labels):
    d = np.sqrt(distances(x, x))
    groups = [np.where(labels == j)[0] for j in np.unique(labels)]
    if len(groups) < 2:
        return np.nan
    scores = []
    for i, j in enumerate(labels):
        own = next(g for g in groups if i in g)
        a = d[i, own].sum() / max(1, len(own) - 1)
        b = min(d[i, g].mean() for g in groups if i not in g)
        scores.append((b-a) / max(a, b) if len(own) > 1 and max(a, b) > 0 else 0)
    return np.mean(scores)


# Part 3: Hourly predictions and alert thresholds

def features(h, weekend, temp, median):
    degree = np.where(np.isfinite(temp), temp, median)
    angle = h * np.pi / 12
    return np.column_stack([np.ones(len(h)), weekend, np.sin(angle), np.cos(angle),
                            np.sin(2*angle), np.cos(2*angle),
                            np.sin(angle)*weekend, np.cos(angle)*weekend,
                            np.maximum(18-degree, 0)/10, np.maximum(degree-18, 0)/10,
                            ~np.isfinite(temp)])


def anomaly(train, test):
    t, h, w, temp, y, _ = arrays(train)
    fit = (t < "2016-10-01") & np.isfinite(y)
    cal = (t >= "2016-10-01") & np.isfinite(y)
    if min(fit.sum(), cal.sum()) < 500:
        return None
    def fit_predict(training, hours, weekends, temperatures):
        observed_temp = temp[training & np.isfinite(temp)]
        median = np.median(observed_temp) if len(observed_temp) else 18
        design = features(h[training], w[training], temp[training], median)
        penalty = np.eye(design.shape[1])
        penalty[0, 0] = 0
        beta = np.linalg.solve(np.einsum("ni,nj->ij", design, design) + penalty,
                               np.einsum("ni,n->i", design, np.log1p(y[training])))
        target = features(hours, weekends, temperatures, median)
        return np.maximum(0, np.expm1(np.einsum("ni,i->n", target, beta)))

    base = np.median(y[fit])
    calibration_prediction = fit_predict(fit, h[cal], w[cal], temp[cal])
    cal_errors = np.column_stack((y[cal] - base, y[cal] - calibration_prediction))
    thresholds = np.quantile(cal_errors, [.98, .99, .995], axis=0)
    # Score every available 2016 quarter using models fit on the other quarters.
    # These are retrospective calibration folds entirely before the 2017 evaluation.
    quarters = (np.array([int(v[5:7]) for v in t])-1)//3
    held_out = []
    for quarter in range(4):
        validation = (quarters == quarter) & np.isfinite(y)
        training = (quarters != quarter) & np.isfinite(y)
        if validation.any():
            prediction = fit_predict(training, h[validation], w[validation], temp[validation])
            held_out.extend(y[validation]-prediction)
    alternate = np.quantile(held_out, .99)
    test_t, test_h, test_w, test_temp, test_y, spike = arrays(test)
    valid = np.isfinite(test_y)
    predictions = fit_predict(fit, test_h[valid], test_w[valid], test_temp[valid])
    t, y, spike = test_t[valid], test_y[valid], spike[valid]
    p = np.column_stack((np.full(len(y), base), predictions))
    errors = y[:, None] - p
    flags = errors > thresholds[1]
    rng = np.random.default_rng(SEED)
    eligible = np.flatnonzero(~flags.any(axis=1) & ~spike & (y > 0))
    idx = rng.choice(eligible, min(200, len(eligible)), replace=False)
    recall = np.full((3, 3, 2), np.nan)
    if len(idx):
        for q, threshold in enumerate(thresholds):
            for j, increase in enumerate((.25, .50, 1)):
                before = errors[idx] > threshold
                after = (errors[idx] + y[idx, None]*increase) > threshold
                recall[q, j] = (after & ~before).mean(axis=0)
    original = errors[idx, 1]
    injected = original + .50*y[idx]
    alternate_detection = (np.mean((original <= alternate) & (injected > alternate))
                           if len(idx) else np.nan)
    return (
        t, y, spike, p, errors, flags, thresholds, recall, len(idx),
        alternate, alternate_detection,
    )


# Part 4: Tables and evaluation helpers

def write_csv(out, name, header, rows):
    with (out / (name + ".csv")).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def table(header, rows):
    def cell(x):
        if isinstance(x, (float, np.floating)):
            x = f"{x:.4g}" if np.isfinite(x) else "—"
        return html.escape(str(x))
    return ("<table><thead><tr>" + "".join(f"<th>{cell(x)}</th>" for x in header)
            + "</tr></thead><tbody>" + "".join(
                "<tr>" + "".join(f"<td>{cell(x)}</td>" for x in row) + "</tr>"
                for row in rows) + "</tbody></table>")


def ari(a, b):
    # Adjusted Rand index compares pair membership independently of cluster labels.
    counts = np.array([[sum((a == i) & (b == j)) for j in np.unique(b)] for i in np.unique(a)])
    pairs = lambda n: (n * (n-1) / 2).sum()
    observed = pairs(counts)
    left, right = pairs(counts.sum(axis=0)), pairs(counts.sum(axis=1))
    expected = left * right / pairs(counts.sum())
    denominator = (left+right)/2 - expected
    return (observed-expected)/denominator if denominator else 1


# Part 5: Build the additional electricity-use features.

EXTRA_FEATURES = [
    "Peak kWh/m²", "Peak-to-average ratio", "Peak hour",
    "Peak hour sine", "Peak hour cosine", "Nighttime electricity share",
    "Relative rolling deviation",
]


def extended_profile(rows, area):
    """Describe peak use, overnight use and short-term variation."""
    rows = sorted(rows)
    stamps = np.array([row[0] for row in rows], dtype="datetime64[h]")
    hours = np.array([row[1] for row in rows])
    use = np.array([row[4] for row in rows])
    mean_use = np.nanmean(use)

    hourly_medians = [
        np.median(use[(hours == hour) & np.isfinite(use)])
        if np.any((hours == hour) & np.isfinite(use)) else -np.inf
        for hour in range(24)
    ]
    peak_hour = int(np.argmax(hourly_medians))
    angle = 2 * np.pi * peak_hour / 24

    # Reindex to clock hours so a gap never counts as an observed hour.
    offsets = (stamps - stamps[0]).astype(int)
    series = np.full(offsets[-1] + 1, np.nan)
    series[offsets] = use
    # At each hour use only the preceding 24 hours, requiring 18 readings.
    observed = np.isfinite(series)
    sums = np.r_[0, np.cumsum(np.where(observed, series, 0))]
    counts = np.r_[0, np.cumsum(observed)]
    window_sum = sums[24:-1] - sums[:-25]
    window_count = counts[24:-1] - counts[:-25]
    usable = (window_count >= 18) & observed[24:]
    deviation = np.mean(np.abs(
        series[24:][usable] - window_sum[usable] / window_count[usable]
    ))
    return [
        np.nanmax(use) / area,
        np.nanmax(use) / mean_use,
        peak_hour,
        np.sin(angle),
        np.cos(angle),
        np.nansum(use[hours < 6]) / np.nansum(use),
        deviation / mean_use,
    ]


# Part 6: Compare feature sets and check cluster stability.


def review_clusters(out, readings, meta, train_ids, paired, x, x17,
                    labels, cluster_count, kmeans, distances, ari,
                    silhouette, write_csv):
    years = [(2016, train_ids), (2017, paired)]
    feature_rows = []
    expanded = []
    for year, buildings in years:
        values = []
        for building in buildings:
            profile = extended_profile(readings[building, year], meta[building][2])
            feature_rows.append((building, year, *profile))
            values.append(profile)
        expanded.append(np.array(values))
    write_csv(out, "proposal_features", ["Building", "Year", *EXTRA_FEATURES],
              feature_rows)

    # Raw peak hour is exported for interpretation. The sine/cosine pair
    # represents midnight and 23:00 as neighboring hours in the model.
    train_extra, test_extra = [values[:, [0, 1, 3, 4, 5, 6]] for values in expanded]
    mean = train_extra.mean(axis=0)
    scale = train_extra.std(axis=0)
    scale[scale == 0] = 1
    expanded_train = np.column_stack((x, (train_extra - mean) / scale))
    expanded_test = np.column_stack((x17, (test_extra - mean) / scale))
    paired_indices = [train_ids.index(b) for b in paired]
    comparison = []

    for name, training, test in (
        ("Core features", x, x17),
        ("Core + proposed features", expanded_train, expanded_test),
    ):
        fitted, centers = kmeans(training, cluster_count, 262)
        predicted = distances(test, centers).argmin(axis=1)
        comparison.append((
            name, silhouette(training, fitted), np.bincount(fitted).min(),
            ari(fitted[paired_indices], predicted),
            np.mean(fitted[paired_indices] == predicted),
        ))
    write_csv(out, "feature_set_comparison", [
        "Features", "2016 silhouette", "Smallest cluster",
        "2017 adjusted Rand index", "2017 assignment agreement",
    ], comparison)

    # Resample buildings with replacement. Score left-out buildings only.
    rng = np.random.default_rng(262)
    bootstrap = []
    all_indices = np.arange(len(x))
    for repetition in range(100):
        sample = rng.choice(all_indices, len(x), replace=True)
        omitted = np.setdiff1d(all_indices, sample)
        if len(omitted) < 2 or len(np.unique(labels[omitted])) < 2:
            continue
        mean = x[sample].mean(axis=0)
        scale = x[sample].std(axis=0)
        scale[scale == 0] = 1
        training = (x[sample] - mean) / scale
        _, centers = kmeans(training, cluster_count, 262 + repetition)
        predicted = distances((x[omitted] - mean) / scale, centers).argmin(axis=1)
        bootstrap.append((repetition + 1, len(omitted), ari(labels[omitted], predicted)))
    write_csv(out, "bootstrap_stability", [
        "Replicate", "Left-out buildings", "Adjusted Rand index",
    ], bootstrap)

    # Plot the same within-cluster loss used for the original model comparison.
    elbow = [(1, distances(x, x.mean(axis=0)[None]).mean())]
    for k in range(2, 7):
        _, centers = kmeans(x, k, 262)
        elbow.append((k, distances(x, centers).min(axis=1).mean()))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(*zip(*elbow), "o-")
    ax.set(xlabel="Number of clusters", ylabel="Mean squared distance",
           title="K-means elbow on 2016 profiles", xticks=range(1, 7))
    fig.tight_layout()
    fig.savefig(out / "cluster_elbow.png", dpi=140)
    plt.close(fig)

    # Compare cluster composition using counts and within-cluster percentages.
    categories = sorted({meta[b][1] for b in train_ids})
    counts = np.zeros((cluster_count, len(categories)), dtype=int)
    for building, label in zip(train_ids, labels):
        counts[label, categories.index(meta[building][1])] += 1
    shares = counts / counts.sum(axis=1, keepdims=True)
    composition = [
        (category, *[f"{counts[j, i]} ({shares[j, i]:.1%})"
                     for j in range(cluster_count)])
        for i, category in enumerate(categories)
    ]
    columns = ["Building use", *[f"Cluster {j + 1}" for j in range(cluster_count)]]
    write_csv(out, "cluster_building_types", columns, composition)
    fig, ax = plt.subplots(figsize=(8, 4))
    bottom = np.zeros(cluster_count)
    for category, share in zip(categories, shares.T):
        ax.bar(range(1, cluster_count + 1), share, bottom=bottom, label=category)
        bottom += share
    ax.set(xlabel="Cluster", ylabel="Share of buildings", ylim=(0, 1),
           xticks=range(1, cluster_count + 1))
    ax.legend(loc="center left", bbox_to_anchor=(1, .5), fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "cluster_building_types.png", dpi=140)
    plt.close(fig)
    return comparison, bootstrap, elbow, columns, composition


# Part 7: Predict from the historical median for each hour of the week.


def hour_of_week(stamps):
    return np.array([
        24 * date.fromisoformat(stamp[:10]).weekday() + int(stamp[11:13])
        for stamp in stamps
    ])


def weekly_baseline(training_rows, test_stamps, actual):
    stamps = np.array([row[0] for row in training_rows])
    use = np.array([row[4] for row in training_rows])
    slot = hour_of_week(stamps)
    fit = (stamps < "2016-10-01") & np.isfinite(use)
    calibration = (stamps >= "2016-10-01") & np.isfinite(use)
    fallback = np.median(use[fit])
    medians = np.full(168, fallback)
    for hour in range(168):
        values = use[fit & (slot == hour)]
        if len(values) >= 5:
            medians[hour] = np.median(values)
    cutoff = np.quantile(use[calibration] - medians[slot[calibration]], .99)
    errors = actual - medians[hour_of_week(test_stamps)]
    return np.mean(np.abs(errors)), np.mean(errors > cutoff), cutoff


# Part 8: Investigate buildings with unusually high alert rates.


def inspect_alerts(training_rows, stamps, actual, prediction, cutoff, alternate):
    old_stamps = np.array([row[0] for row in training_rows])
    old_use = np.array([row[4] for row in training_rows])
    month_labels = np.array([stamp[5:7] for stamp in stamps])
    residuals = actual - prediction
    rows = []
    for month in sorted(set(month_labels)):
        mask = month_labels == month
        old_mask = np.array([stamp[5:7] == month for stamp in old_stamps])
        old = old_use[old_mask & np.isfinite(old_use)]
        rows.append((
            month, mask.sum(), np.median(old) if len(old) else np.nan,
            np.median(actual[mask]), np.median(prediction[mask]),
            np.median(residuals[mask]),
            np.mean(residuals[mask] > cutoff), np.mean(residuals[mask] > alternate),
        ))
    return rows


def plot_review_cases(out, cases):
    fig, axes = plt.subplots(len(cases), 2, figsize=(11, 8), squeeze=False)
    for (building, rows), (use_ax, flag_ax) in zip(cases, axes):
        months = [row[0] for row in rows]
        values = np.array([row[1:] for row in rows])
        use_ax.plot(months, values[:, 1], "o-", label="2016 observed")
        use_ax.plot(months, values[:, 2], "o-", label="2017 observed")
        use_ax.plot(months, values[:, 3], "o-", label="2017 predicted")
        use_ax.set(title=building, ylabel="Monthly median kWh")
        flag_ax.plot(months, 100 * values[:, 5], "o-", label="Q4 threshold")
        flag_ax.plot(months, 100 * values[:, 6], "o-", label="All-quarter threshold")
        flag_ax.set(ylabel="Usable hours flagged (%)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Calendar month")
    fig.tight_layout()
    fig.savefig(out / "high_alert_buildings.png", dpi=140)
    plt.close(fig)


# Part 9: Run the analysis and save the results

def run(source, out):
    readings, meta = load(source)
    out.mkdir(parents=True, exist_ok=True)
    # Check annual coverage.
    coverage = [(b, y, len(rows), sum(np.isfinite(r[4]) for r in rows),
                 np.mean([np.isfinite(r[4]) for r in rows]))
                for (b, y), rows in sorted(readings.items())]
    coverage_columns = ["building", "year", "rows", "usable", "coverage"]
    write_csv(out, "annual_coverage", coverage_columns, coverage)
    # Build annual profiles and fit the scaler on 2016 only.
    profiles = {(b, y): profile(rows, meta[b][2]) for (b, y), rows in readings.items()}
    train_ids = sorted(b for b in meta if profiles.get((b, 2016)) is not None)
    paired = [b for b in train_ids if profiles.get((b, 2017)) is not None]
    if len(train_ids) < 10 or len(paired) < 3:
        raise ValueError("Insufficient buildings for clustering and temporal comparison")
    raw = np.array([profiles[b, 2016] for b in train_ids])
    mean, scale = raw.mean(axis=0), raw.std(axis=0)
    scale[scale == 0] = 1
    x = (raw-mean)/scale
    x17 = (np.array([profiles[b, 2017] for b in paired])-mean)/scale
    paired_idx = [train_ids.index(b) for b in paired]
    # Compare both clustering methods with the single-mean baseline.
    models = []
    scores = [("Single mean", 1, len(x), np.nan, distances(x, x.mean(axis=0)[None]).mean())]
    for method in (kmeans, ward):
        for k in range(2, 7):
            labels, centers = method(x, k, SEED) if method is kmeans else method(x, k)
            name = "K-means" if method is kmeans else "Ward"
            score = (name, k, np.bincount(labels).min(), silhouette(x, labels),
                     distances(x, centers)[np.arange(len(x)), labels].mean())
            scores.append(score)
            models.append((score, labels, centers))
    score, labels, centers = max((m for m in models if m[0][2] >= 3), key=lambda m: m[0][3])
    # Assign 2017 profiles to the nearest 2016 cluster center.
    later = distances(x17, centers).argmin(axis=1)
    retained_assignments = int(np.sum(labels[paired_idx] == later))
    agreement = retained_assignments / len(paired)
    adjusted = ari(labels[paired_idx], later)
    later_labels = dict(zip(paired, later+1))
    assignments = [(b, *meta[b], labels[i]+1, later_labels.get(b, ""), *raw[i])
                   for i, b in enumerate(train_ids)]
    write_csv(out, "building_profiles", ["building", "site", "use", "sqm", "cluster_2016",
                                         "cluster_2017", *FEATURES], assignments)
    score_head = ["Method", "k", "Smallest cluster", "Silhouette", "Mean squared distance"]
    write_csv(out, "clustering_comparison", score_head, scores)
    centers_raw = centers*scale + mean
    cluster_rows = [(j+1, sum(labels == j), np.exp(c[0]), np.expm1(c[1]), *c[2:])
                    for j, c in enumerate(centers_raw)]
    most_intense = int(np.argmax(centers_raw[:, 0])) + 1
    most_overnight = int(np.argmax(centers_raw[:, 2])) + 1
    feature_sensitivity = []
    for j, feature in enumerate(FEATURES):
        reduced = np.delete(x, j, axis=1)
        fit_model = kmeans if score[0] == "K-means" else ward
        new_labels, _ = (fit_model(reduced, score[1], SEED) if fit_model is kmeans
                         else fit_model(reduced, score[1]))
        feature_sensitivity.append((feature, ari(labels, new_labels)))
    feature_columns = ["Omitted feature", "Adjusted Rand index"]
    write_csv(out, "feature_sensitivity", feature_columns, feature_sensitivity)
    transitions = [(j+1, *[sum((labels[paired_idx] == j) & (later == k))
                            for k in range(len(centers))]) for j in range(len(centers))]
    fig, ax = plt.subplots(figsize=(8, 4))
    for j in range(len(centers)):
        building_curves = []
        for i in np.flatnonzero(labels == j):
            b = train_ids[i]
            _, h, weekend, _, y, _ = arrays(readings[b, 2016])
            building_curves.append([np.nanmean(y[(h == hr) & ~weekend])/meta[b][2]
                                    for hr in range(24)])
        ax.plot(range(24), np.nanmean(building_curves, axis=0), label=f"Cluster {j+1}")
    ax.set(
        xlabel="Local clock hour",
        ylabel="Mean kWh/m²",
        title="2016 weekday profiles by cluster",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "cluster_profiles.png", dpi=140)
    plt.close(fig)

    feature_sets, bootstrap, elbow, type_columns, types = review_clusters(
        out, readings, meta, train_ids, paired, x, x17, labels, score[1],
        kmeans, distances, ari, silhouette, write_csv,
    )

    # Evaluate the hourly models and alerts on 2017.
    metrics, examples, injections, sensitivity = [], [], [], []
    monthly, annual_alt, cases = [], [], {}
    focus = None
    weekly_rows = []
    diagnostics = {}
    for b in sorted(meta):
        if (b, 2016) not in readings or (b, 2017) not in readings:
            continue
        test = readings[b, 2017]
        if np.mean([np.isfinite(r[4]) for r in test]) < .70:
            continue
        result = anomaly(readings[b, 2016], test)
        if result is None:
            continue
        (
            t, y, spikes, p, errors, flags, thresholds, recall, n,
            alternate, alternate_detection,
        ) = result
        mae = np.abs(errors).mean(axis=0) / meta[b][2]
        metrics.append((b, meta[b][0], meta[b][1], len(y), *mae, *flags.mean(axis=0),
                        np.mean(flags[:, 0] & flags[:, 1]), *thresholds[1]))
        weekly_mae, weekly_rate, weekly_cutoff = weekly_baseline(
            readings[b, 2016], t, y,
        )
        weekly_rows.append((
            b, len(y), *mae, weekly_mae / meta[b][2],
            *flags.mean(axis=0), weekly_rate, weekly_cutoff,
        ))
        diagnostics[b] = inspect_alerts(
            readings[b, 2016], t, y, p[:, 1], thresholds[1, 1], alternate,
        )
        injections.append((b, n, *recall[1].ravel()))
        for q, threshold, detected in zip((.98, .99, .995), thresholds, recall):
            sensitivity.append((b, q, *(errors > threshold).mean(axis=0), *detected.ravel()))
        alternate_flags = errors[:, 1] > alternate
        annual_alt.append((
            b, flags[:, 1].mean(), alternate_flags.mean(),
            thresholds[1, 1], alternate, n, recall[1, 1, 1],
            alternate_detection,
        ))
        months = np.array([v[:7] for v in t])
        for month in np.unique(months):
            mask = months == month
            monthly.append((
                b, month, mask.sum(), *flags[mask].mean(axis=0),
                alternate_flags[mask].mean(),
            ))
        if focus is None or flags[:, 1].mean() > focus[0]:
            focus = (flags[:, 1].mean(), b, t, y, p, thresholds[1], alternate)
        alert_types = (
            ("Baseline only", (True, False)),
            ("Contextual only", (False, True)),
            ("Both methods", (True, True)),
        )
        for name, pattern in alert_types:
            candidates = np.flatnonzero(np.all(flags == pattern, axis=1))
            if len(candidates):
                # Select the largest exceedance above a threshold among flagging methods.
                margin = np.max((errors[candidates]-thresholds[1])[:, list(pattern)], axis=1)
                j = int(np.argmax(margin))
                strength = margin[j]/meta[b][2]
                if name not in cases or strength > cases[name][0]:
                    cases[name] = (strength, b, t, y, p, thresholds[1], candidates[j])
        indices = np.flatnonzero(flags.any(axis=1))
        if len(indices):
            # One high contextual exceedance per building, expressed in area-normalized units.
            i = indices[np.argmax(errors[indices, 1] - thresholds[1, 1])]
            examples.append((b, str(t[i]), y[i], *p[i], *flags[i], bool(spikes[i]),
                             (errors[i, 1]-thresholds[1, 1])/meta[b][2]))
    if not metrics:
        raise ValueError("No buildings meet anomaly evaluation coverage")
    metric_head = ["Building", "Site", "Use", "2017 hours", "Median baseline MAE per m²",
                   "Contextual MAE per m²", "Median baseline flag rate",
                   "Contextual flag rate",
                   "Joint flag rate", "Median baseline threshold kWh",
                   "Contextual threshold kWh"]
    write_csv(out, "anomaly_metrics", metric_head, metrics)
    example_head = ["Building", "Local timestamp", "Observed kWh", "Median prediction",
                    "Contextual prediction", "Median flag", "Contextual flag", "R spike flag",
                    "Contextual exceedance kWh/m²"]
    examples.sort(key=lambda row: row[-1], reverse=True)
    write_csv(out, "anomaly_examples", example_head, examples)
    injection_head = ["Building", "Test injections", "Baseline +25%", "Contextual +25%",
                      "Baseline +50%", "Contextual +50%", "Baseline +100%", "Contextual +100%"]
    write_csv(out, "synthetic_recall", injection_head, injections)
    write_csv(out, "threshold_sensitivity", ["Building", "Calibration quantile",
              "Baseline rate", "Contextual rate", *injection_head[2:]], sensitivity)
    write_csv(out, "monthly_alert_rates", ["Building", "Month", "Hours", "Baseline rate",
              "Contextual Q4 rate", "Contextual all-quarter rate"], monthly)
    write_csv(out, "calibration_comparison", ["Building", "Q4 rate", "All-quarter rate",
              "Q4 residual threshold kWh", "All-quarter residual threshold kWh",
              "Injection count", "Q4 +50% detection",
              "All-quarter +50% detection"], annual_alt)
    burden = [(q, *np.median(a[:, :2], axis=0), *np.nanmean(a[:, 2:], axis=0))
              for q in (.98, .99, .995)
              for a in [np.array([r[2:] for r in sensitivity if r[1] == q])]]
    focus_rate, focus_id, ft, fy, fp, fth, alt = focus
    focus_month = max((r for r in monthly if r[0] == focus_id), key=lambda r: r[4])
    focus_calibration = next(r for r in annual_alt if r[0] == focus_id)
    focus_alt = focus_calibration[2]
    mean_detection = np.nanmean([r[-2:] for r in annual_alt], axis=0)
    alt_median = np.median([r[2] for r in annual_alt])
    alt_max = max(r[2] for r in annual_alt)
    fig, ax = plt.subplots(figsize=(9, 4))
    # Daily averaging keeps the year-long plot readable. Alert rates use hourly data.
    dates = np.array([v[:10] for v in ft])
    unique_dates, ix = np.unique(dates, return_inverse=True)
    counts = np.bincount(ix)
    plot_series = (
        (fy, "Observed"),
        (fp[:, 1], "Expected"),
        (fp[:, 1] + fth[1], "Q4 threshold"),
        (fp[:, 1] + alt, "All-quarter threshold"),
    )
    for values, label in plot_series:
        daily_mean = np.bincount(ix, weights=values) / counts
        ax.plot(unique_dates.astype("datetime64[D]"), daily_mean, label=label)
    ax.set(ylabel="Daily mean kWh per usable hour", title=focus_id)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "seasonal_alerts.png", dpi=140)
    plt.close(fig)

    # Plot one example of each alert type.
    case_rows = []
    fig, axes = plt.subplots(3, 1, figsize=(9, 9))
    for ax, name in zip(axes, ("Baseline only", "Contextual only", "Both methods")):
        if name not in cases:
            ax.set_title(f"{name}: no example")
            continue
        _, b, t, y, p, th, i = cases[name]
        relative = (t.astype("datetime64[h]")-np.datetime64(t[i], "h")).astype(int)
        mask = np.abs(relative) <= 24
        order = np.argsort(relative[mask])
        hours = relative[mask][order]
        ax.plot(hours, y[mask][order], ".-", label="Observed")
        ax.plot(hours, p[mask, 1][order], label="Contextual expected")
        ax.plot(hours, p[mask, 1][order]+th[1], "--", label="Contextual threshold")
        ax.axhline(p[i, 0]+th[0], linestyle=":", color="gray", label="Baseline threshold")
        ax.axvline(0, linewidth=1, color="black")
        ax.set(title=f"{name} · {b} · {t[i]}", ylabel="kWh")
        case_rows.append((name, b, t[i], y[i], p[i, 0], p[i, 0]+th[0], p[i, 1], p[i, 1]+th[1]))
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("Local clock hours from flagged reading")
    fig.tight_layout()
    fig.savefig(out / "alert_cases.png", dpi=140)
    plt.close(fig)
    m = np.array([r[4:9] for r in metrics])
    median = np.median(m, axis=0)
    improved = int(sum(m[:, 1] < m[:, 0]))
    chosen = "contextual model" if improved > len(metrics)/2 else "building median baseline"
    worst = sorted(metrics, key=lambda r: r[5]-r[4], reverse=True)[:5]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(m[:, 0], m[:, 1], alpha=.65)
    limit = m[:, :2].max()
    ax.plot([0, limit], [0, limit], "--", color="gray")
    ax.set(xlabel="Median baseline MAE (kWh/m²)", ylabel="Contextual MAE (kWh/m²)",
           title="2017 consumption prediction errors")
    fig.tight_layout()
    fig.savefig(out / "prediction_errors.png", dpi=140)
    plt.close(fig)
    finite_metrics = np.isfinite(m).all()
    if not finite_metrics or not np.isfinite(centers).all():
        raise ValueError("Model evaluation produced non-finite results")
    cluster_columns = [
        "Cluster", "Buildings", "Hourly kWh/m²",
        "Coefficient of variation", "Night/day", "Weekend/weekday",
    ]
    transition_columns = ["2016 cluster"]
    transition_columns += [f"2017 cluster {i + 1}" for i in range(len(centers))]
    metric_columns = ["Median across buildings", "Median baseline", "Contextual model"]
    metric_rows = [
        ("MAE (kWh/m²)", *median[:2]),
        ("Flagged fraction", *median[2:4]),
        ("Flagged by both", median[4], median[4]),
    ]
    error_columns = [
        "Building", "Site", "Use", "Baseline MAE", "Contextual MAE", "Change",
    ]
    error_rows = [(r[0], r[1], r[2], r[4], r[5], r[5] - r[4]) for r in worst]
    case_columns = [
        "Alert type", "Building", "Local timestamp", "Observed",
        "Baseline expected", "Baseline cutoff", "Contextual expected",
        "Contextual cutoff",
    ]
    case_buildings = {row[1] for row in case_rows}
    example_building = "the building listed below"
    if len(case_buildings) == 1:
        example_building = html.escape(str(case_rows[0][1]))
    burden_columns = [
        "Calibration quantile", "Baseline alert rate", "Contextual alert rate",
        *injection_head[2:],
    ]

    weekly_columns = [
        "Building", "Hours", "Constant MAE per m²", "Contextual MAE per m²",
        "Weekly MAE per m²", "Constant alert rate", "Contextual alert rate",
        "Weekly alert rate", "Weekly threshold kWh",
    ]
    write_csv(out, "weekly_baseline_comparison", weekly_columns, weekly_rows)
    weekly_values = np.array([r[2:8] for r in weekly_rows])
    weekly_summary = [
        (name, np.median(weekly_values[:, i]), np.median(weekly_values[:, i + 3]))
        for i, name in enumerate(("Constant median", "Contextual ridge", "Hour of week"))
    ]
    contextual_wins = np.sum(weekly_values[:, 1] < weekly_values[:, 2])
    cases_by_rate = sorted(annual_alt, key=lambda r: r[1], reverse=True)[:3]
    review_cases = [(r[0], diagnostics[r[0]]) for r in cases_by_rate]
    diagnostic_columns = [
        "Month", "2017 usable hours", "2016 observed kWh", "2017 observed kWh",
        "2017 expected kWh", "2017 residual kWh", "Q4 alert rate",
        "All-quarter alert rate",
    ]
    write_csv(out, "high_alert_buildings", ["Building", *diagnostic_columns], [
        (building, *row) for building, months in review_cases for row in months
    ])
    plot_review_cases(out, review_cases)
    peak_months = []
    for building, months in review_cases:
        peak_months.append((building, *max(months, key=lambda row: row[-2])))
    bootstrap_scores = [r[2] for r in bootstrap]

    # Fill the report with the calculated results.
    template = Template(REPORT_TEMPLATE)
    report = template.substitute(
        feature_sets=table(["Feature set", "Silhouette", "Smallest cluster",
                            "2017 ARI", "2017 agreement"], feature_sets),
        bootstrap_count=len(bootstrap),
        bootstrap_median=format(np.median(bootstrap_scores), ".3f"),
        bootstrap_low=format(np.quantile(bootstrap_scores, .10), ".3f"),
        elbow_values=table(["k", "Mean squared distance"], elbow),
        type_table=table(type_columns, types),
        weekly_table=table(["Model", "Median MAE (kWh/m²)",
                            "Median alert rate"], weekly_summary),
        contextual_wins=contextual_wins,
        high_alert_table=table(["Building", *diagnostic_columns], peak_months),
        row_count=format(sum((len(r) for r in readings.values())), ','),
        building_count=len(meta),
        site_count=len({v[0] for v in meta.values()}),
        model_scores=table(score_head, scores),
        method=score[0],
        cluster_count=score[1],
        training_count=len(train_ids),
        silhouette_score=format(score[3], '.3f'),
        most_intense=most_intense,
        most_overnight=most_overnight,
        cluster_summary=table(cluster_columns, cluster_rows),
        paired_count=len(paired),
        agreement=format(agreement, '.1%'),
        adjusted=format(adjusted, '.3f'),
        transition_table=table(transition_columns, transitions),
        sensitivity_table=table(feature_columns, feature_sensitivity),
        evaluation_count=len(metrics),
        evaluation_hours=format(sum((r[3] for r in metrics)), ','),
        improved=improved,
        chosen=chosen,
        metric_summary=table(metric_columns, metric_rows),
        largest_errors=table(error_columns, error_rows),
        focus_rate=format(focus_rate, '.1%'),
        focus_id=html.escape(focus_id),
        focus_month=focus_month[1],
        focus_month_rate=format(focus_month[4], '.1%'),
        focus_alt=format(focus_alt, '.1%'),
        original_median=format(median[3], '.1%'),
        alt_median=format(alt_median, '.1%'),
        alt_max=format(alt_max, '.1%'),
        highest_alt_building=html.escape(max(annual_alt, key=lambda r: r[2])[0]),
        original_detection=format(mean_detection[0], '.1%'),
        alternate_detection=format(mean_detection[1], '.1%'),
        focus_building=html.escape(focus_id),
        focus_original_detection=format(focus_calibration[-2], '.1%'),
        focus_alternate_detection=format(focus_calibration[-1], '.1%'),
        example_building=example_building,
        example_table=table(case_columns, case_rows),
        burden_table=table(burden_columns, burden),
        retained_assignments=retained_assignments,
        final_paired_count=len(paired),
        final_improved=improved,
        final_evaluation_count=len(metrics),
    )
    (out / "report.html").write_text(report, encoding="utf-8")
    print(f"Report: {out / 'report.html'}")
    print(
        f"Clustering: {score[0]}, k={score[1]}, 2016 n={len(train_ids)}, "
        f"paired n={len(paired)}, ARI={adjusted:.3f}"
    )
    print(
        f"Anomaly evaluation: {len(metrics)} buildings; "
        f"contextual MAE improved in {improved}"
    )

# Part 10: Command-line options

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cleaned_csv = ROOT.parent / "output/electricity_cleaned_sample.csv"
    parser.add_argument("--input", type=Path, default=cleaned_csv)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    run(args.input, args.output)

"""Credit card fraud detection. Run with 'python fraud.py' from the project root."""
from pathlib import Path
from urllib.request import urlopen
import hashlib
import json
import shutil
import tempfile

import imblearn
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import sklearn
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score,
)
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEED = 42
DATA = Path("data/creditcard.csv")
OUT = Path("outputs")
SOURCE = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
DIGEST = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
COMPONENTS = [f"V{i}" for i in range(1, 29)]
FAMILIES = ("Logistic regression", "Extra Trees")
SAMPLERS = ("Original", "Under-sampling", "SMOTE")
RATIO = 0.05  # 1 fraud for 20 legitimate rows after sampling


# %% Download and audit
def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_data(path=DATA):
    """Verify the exact public CSV before use. Never replace a user's local copy."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            part = Path(tmp) / "download.csv"
            with urlopen(SOURCE, timeout=150) as response, part.open("wb") as file:
                shutil.copyfileobj(response, file)
            if checksum(part) != DIGEST:
                raise ValueError("Incomplete or changed CSV. Check the source and retry.")
            part.rename(path)
    elif checksum(path) != DIGEST:
        raise ValueError(f"Unexpected CSV at {path}. Move it aside to fetch the reference file.")

    df = pd.read_csv(path)
    if list(df) != ["Time", *COMPONENTS, "Amount", "Class"]:
        raise ValueError("Unexpected column names or order.")
    if not np.isfinite(df.to_numpy()).all() or df.Amount.min() < 0:
        raise ValueError("Missing, infinite or negative amount values.")
    if not df.Class.isin([0, 1]).all() or len(df) != 284807 or df.Class.sum() != 492:
        raise ValueError("Reference label counts do not match.")
    return df.sort_values("Time", kind="stable").reset_index(drop=True)


def split_by_time(df):
    hours = df.Time / 3600
    parts = (df[hours < 24], df[(hours >= 24) & (hours < 36)], df[hours >= 36])
    train, valid, test = parts
    assert len(train) + len(valid) + len(test) == len(df)
    assert train.Time.max() < valid.Time.min() <= valid.Time.max() < test.Time.min()
    return parts


def split_profile(parts):
    rows = []
    for name, frame in zip(("Train", "Validation", "Test"), parts):
        duplicates = frame.duplicated()
        rows.append(dict(split=name, rows=len(frame), fraud=int(frame.Class.sum()),
                         legitimate=int((frame.Class == 0).sum()), rate=frame.Class.mean(),
                         repeated_rows=int(duplicates.sum()),
                         repeated_fraud=int(frame.loc[duplicates, "Class"].sum())))
    return pd.DataFrame(rows)


def features(frame):
    # Time determines the split. Class is the outcome. Neither enters X.
    return frame[COMPONENTS].assign(log_amount=np.log1p(frame.Amount))


def amount_profile(train):
    return (train.groupby("Class").Amount.agg(
        rows="size", median="median", mean="mean", p90=lambda x: x.quantile(.9),
        maximum="max").rename(index={0: "Legitimate", 1: "Fraud"}))


# %% Set up the experiment
def build_pipeline(family, sampling):
    if family == "Logistic regression":
        estimator = LogisticRegression(max_iter=1000, random_state=SEED)
    elif family == "Extra Trees":
        estimator = ExtraTreesClassifier(
            n_estimators=120, min_samples_leaf=2, random_state=SEED, n_jobs=4)
    else:
        raise ValueError(f"Unknown model family: {family}")

    sampler = {
        "Original": "passthrough",
        "Under-sampling": RandomUnderSampler(sampling_strategy=RATIO, random_state=SEED),
        "SMOTE": SMOTE(sampling_strategy=RATIO, random_state=SEED, k_neighbors=5),
    }[sampling]
    return Pipeline([("scale", StandardScaler()), ("sample", sampler), ("model", estimator)])


def risk_scores(model, frame):
    # Make tree scores insensitive to floating point summation order across threads.
    return model.predict_proba(features(frame))[:, 1].round(10)


def metrics(y, scores, threshold):
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return dict(threshold=float(threshold), precision=precision_score(y, predicted, zero_division=0),
                recall=recall_score(y, predicted, zero_division=0),
                f1=f1_score(y, predicted, zero_division=0),
                ap=average_precision_score(y, scores), accuracy=accuracy_score(y, predicted),
                tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn), alerts=int(tp + fp),
                alerts_per_10k=10000 * (tp + fp) / len(y))


def choose_threshold(y, scores):
    """Sweep unique validation scores. Break F1 ties by precision, then cutoff."""
    p, r, cutoffs = precision_recall_curve(y, scores)
    # The final (precision=1, recall=0) pair has no corresponding threshold.
    p, r = p[:-1], r[:-1]
    f1 = 2 * p * r / np.maximum(p + r, 1e-15)
    best = np.lexsort((cutoffs, p, f1.round(12)))[-1]
    return float(cutoffs[best])


# %% Fit on training data and select using validation only
def select_model(train, valid):
    X_train, y_train = features(train), train.Class
    rows, models, validation_scores = [], {}, {}
    for family in FAMILIES:
        for sampling in SAMPLERS:
            name = f"{family} / {sampling}"
            pipeline = build_pipeline(family, sampling)
            with threadpool_limits(limits=1, user_api="blas"):
                pipeline.fit(X_train, y_train)
            score = risk_scores(pipeline, valid)
            cutoff = choose_threshold(valid.Class, score)
            models[name], validation_scores[name] = pipeline, score
            for rule, t in [("Default", 0.5), ("Tuned", cutoff)]:
                rows.append(dict(name=name, family=family, sampling=sampling, rule=rule,
                                 **metrics(valid.Class, score, t)))
    table = pd.DataFrame(rows)
    ranked = table[table.rule == "Tuned"].sort_values(
        ["f1", "precision", "ap", "name"], ascending=[False, False, False, True])
    selected = ranked.iloc[0]["name"]
    return selected, table, models, validation_scores


def workload(y, scores, cutoff):
    """Validation operating points, sampled densely near the alert volumes of interest."""
    y = np.asarray(y)
    order = np.argsort(-scores, kind="stable")
    # Include all tied scores together. Every row is an attainable queue.
    ends = np.flatnonzero(np.r_[np.diff(scores[order]) != 0, True])
    alerts = ends + 1
    tp = y[order].cumsum()[ends]
    frame = pd.DataFrame({"threshold": scores[order][ends], "alerts": alerts,
                          "tp": tp, "fp": alerts - tp, "fn": y.sum() - tp,
                          "precision": tp / alerts, "recall": tp / y.sum(),
                          "f1": 2 * tp / (alerts + y.sum()),
                          "alerts_per_10k": alerts * 10000 / len(y)})
    frame["selected"] = frame.threshold.eq(cutoff)
    assert frame.selected.sum() == 1
    return frame


def selected_metrics(table, selected):
    return table.loc[(table.name == selected) & (table.rule == "Tuned")].iloc[0]


# %% Evaluate the frozen decision rules
def evaluate(test, validation, models):
    """Report all prespecified comparisons without re-ranking or changing cutoffs."""
    rows = []
    test_scores = {name: risk_scores(model, test) for name, model in models.items()}
    for row in validation.itertuples():
        scores = test_scores[row.name]
        rows.append(dict(name=row.name, family=row.family, sampling=row.sampling, rule=row.rule,
                         **metrics(test.Class, scores, row.threshold)))
    return pd.DataFrame(rows), test_scores


def error_analysis(test, scores, threshold):
    fraud = test.Class.to_numpy() == 1
    flagged = scores >= threshold
    cases = test.assign(
        result=np.select([fraud & flagged, fraud, flagged],
                         ["Detected fraud", "Missed fraud", "False alert"], "Cleared legitimate"))
    summary = (cases.groupby("result").Amount.agg(
        count="size", median_amount="median", total_amount="sum")
        .reindex(["Detected fraud", "Missed fraud", "False alert", "Cleared legitimate"]))
    summary["count"] = summary["count"].fillna(0).astype(int)
    summary["total_amount"] = summary["total_amount"].fillna(0)
    return summary


def duplicate_check(test, scores, threshold):
    keep = ~test.duplicated().to_numpy()
    return pd.DataFrame([
        dict(sample="Original test", **metrics(test.Class, scores, threshold)),
        dict(sample="One per exact row", **metrics(test.Class[keep], scores[keep], threshold)),
    ])


# %% Training data exploration
INK, SUBTLE, TEAL, BLUE, RUST, LINE = (
    "#112D40", "#496174", "#00776D", "#3265A3", "#BB4B2C", "#DFE7E8")


def style_axis(ax, title):
    ax.set_title(title, loc="left", weight="bold", fontsize=13, color=INK, pad=14)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=SUBTLE, length=0, labelsize=10, pad=7)
    ax.grid(axis="y", color=LINE, linewidth=.8)
    ax.set_axisbelow(True)


def training_chart(train):
    bins = [0, np.nextafter(1., np.inf), 10, 50, 100, 500, np.inf]
    labels = ["0 to 1", ">1 to <10", "10 to <50", "50 to <100", "100 to <500", "500+"]
    bands = pd.cut(train.Amount, bins, right=False, labels=labels)
    groups = train.groupby(bands, observed=True).Class.agg(["size", "sum", "mean"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 4.15), layout="constrained")
    for ax, field, color, title in [
        (left, "sum", BLUE, "Fraud cases by amount"),
        (right, "mean", TEAL, "Fraud rate within each amount band"),
    ]:
        style_axis(ax, title)
        values = groups[field].to_numpy()
        bars = ax.bar(np.arange(len(values)), values, color=color, width=.68)
        ax.set_xticks(np.arange(len(values)), labels, rotation=27, ha="right")
        ax.set_ylim(0, values.max() * 1.22)
        text = [f"{v:.2%}" if field == "mean" else str(v) for v in values]
        ax.bar_label(bars, labels=text, padding=5, color=INK, fontsize=10)
        if field == "mean":
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    fig.supxlabel("Transaction amount in the source data  |  First 24 hours", fontsize=10, color=SUBTLE)
    return fig, groups


# %% Validation diagnostics
def validation_chart(valid, validation, validation_scores, selected, queue):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.45), layout="constrained")
    style_axis(left, "Precision vs. recall")
    style_axis(right, "What a larger review queue buys")
    tuned = validation[validation.rule == "Tuned"]
    for row in tuned.itertuples():
        p, r, _ = precision_recall_curve(valid.Class, validation_scores[row.name])
        color = {"Original": INK, "Under-sampling": RUST, "SMOTE": TEAL}[row.sampling]
        family = "ET" if row.family == "Extra Trees" else "LR"
        left.step(r, p, where="post", color=color, lw=1.65, ls="-" if family == "ET" else "--",
                  label=f"{family} / {row.sampling}  ({row.ap:.3f})")
    left.legend(title="Validation average precision", fontsize=8.3, title_fontsize=9,
                loc="lower left", frameon=False, ncol=1)
    left.set(xlim=(0, 1.01), ylim=(0, 1.05), xlabel="Recall", ylabel="Precision")
    left.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    q = queue[queue.alerts <= 220]
    right.plot(q.alerts, q.tp, color=TEAL, lw=2.4, label="Fraud detected")
    right.plot(q.alerts, q.fp, color=RUST, lw=2.4, label="False alerts")
    chosen = queue.loc[queue.selected].iloc[0]
    right.axvline(chosen.alerts, color=INK, lw=1.2, ls="--", label=f"Chosen: {chosen.alerts} alerts")
    right.scatter([chosen.alerts] * 2, [chosen.tp, chosen.fp], color=[TEAL, RUST],
                  s=54, zorder=3, edgecolor="white")
    right.set(xlim=(0, 220), ylim=(0, max(q.fp.max(), q.tp.max()) * 1.15),
              xlabel="Validation alerts sent for review", ylabel="Number of transactions")
    right.legend(loc="upper left", frameon=False, fontsize=9)
    fig.supxlabel(f"Validation only   |   LR = Logistic regression, ET = Extra Trees   |   Queue model: {selected}",
                  fontsize=10, color=SUBTLE)
    return fig


# %% Test chart
def outcome_chart(result):
    fig, ax = plt.subplots(figsize=(9.7, 4.0))
    ax.set(xlim=(0, 2), ylim=(0, 2))
    ax.set_xticks([.5, 1.5], ["Flag for review", "Let through"], color=INK, fontsize=11)
    ax.xaxis.tick_top()
    ax.set_yticks([1.5, .5], ["Actual fraud", "Legitimate"], color=INK, fontsize=11)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9)
    for i, j, value, text, color, font in [
        (0, 1, result.tp, "Fraud detected", TEAL, "white"),
        (1, 1, result.fn, "Fraud missed", "#FFE4D9", RUST),
        (0, 0, result.fp, "False alerts", "#FFE4D9", RUST),
        (1, 0, result.tn, "Correctly cleared", "#DFEFED", INK),
    ]:
        ax.add_patch(plt.Rectangle((i, j), 1, 1, facecolor=color, edgecolor="white", lw=4))
        ax.text(i + .5, j + .59, f"{value:,}", color=font, ha="center", va="center",
                size=25, weight="bold")
        ax.text(i + .5, j + .29, text, color=font, ha="center", va="center", size=11)
    fig.tight_layout()
    return fig


# %% Export the audit trail
def export(parts, bands, validation, selected, queue, results, errors, sensitivity,
           charts, out=OUT):
    out.mkdir(exist_ok=True, parents=True)
    chosen = selected_metrics(validation, selected)
    record = dict(model=selected, cutoff=float(chosen.threshold), seed=SEED,
                  criterion="Maximum validation F1, then precision, then AP, then name",
                  source=SOURCE, sha256=DIGEST, score_decimals=10, ratio=RATIO,
                  scikit_learn=sklearn.__version__, imbalanced_learn=imblearn.__version__)
    (out / "selection.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    tables = {"split_audit": split_profile(parts), "validation_metrics": validation,
              "test_metrics": results, "test_repeats": sensitivity,
              "validation_queue": queue, "test_outcomes": errors.reset_index(),
              "training_amount_bands": bands.reset_index(),
              "training_amount_summary": amount_profile(parts[0]).reset_index()}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.10f")
    for name, fig in charts.items():
        fig.savefig(out / f"{name}.png", dpi=155, bbox_inches="tight", facecolor="white")


# %% Command-line run
def main():
    parts = split_by_time(load_data())
    train, valid, test = parts
    print(split_profile(parts).to_string(index=False))
    eda, bands = training_chart(train)
    selected, validation, models, validation_scores = select_model(train, valid)
    threshold = selected_metrics(validation, selected).threshold
    print(f"Validation pick: {selected}, threshold = {threshold:.10f}")
    queue = workload(valid.Class, validation_scores[selected], threshold)
    tradeoff = validation_chart(valid, validation, validation_scores, selected, queue)

    results, test_scores = evaluate(test, validation, models)
    chosen = selected_metrics(results, selected)
    matrix = outcome_chart(chosen)
    errors = error_analysis(test, test_scores[selected], threshold)
    sensitivity = duplicate_check(test, test_scores[selected], threshold)
    charts = {"amount_bands": eda, "precision_recall": tradeoff, "confusion_matrix": matrix}
    export(parts, bands, validation, selected, queue, results, errors, sensitivity, charts)
    plt.close("all")
    print(results.loc[results.rule == "Tuned", [
        "name", "precision", "recall", "f1", "ap", "tp", "fp", "fn", "alerts"
    ]].round(4).to_string(index=False))
    print(f"Outputs saved in {OUT.resolve()}")


if __name__ == "__main__":
    main()

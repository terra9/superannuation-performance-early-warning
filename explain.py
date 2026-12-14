"""Export class-1 Tree SHAP contributions for the three Power BI visuals."""

# Load archive files, identify the original model, and publish the verified export.
import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

# Calculate explanations with the same numeric inputs and model used for scoring.
import joblib
import numpy as np
import pandas as pd
import shap
import sklearn

from transform import ENTITY_KEYS, convert_dates

# A prediction identifies one product/menu representation of an option in one run.
PROJECT_ROOT = Path(__file__).resolve().parent
PREDICTION_KEYS = ["run_id", *ENTITY_KEYS, "period_end_date"]
SCORE_FIELDS = ["model_version", "predicted_probability", "threshold", "warning"]


def read_scored_rows(run_dir, metadata):
    """Match archived inputs to their issued probabilities in a stable key order."""
    # Read identifiers as text and recover the original binary64 probabilities from CSV.
    text_keys = {key: "string" for key in ["run_id", *ENTITY_KEYS]}
    predictions = pd.read_csv(
        run_dir / "predictions.csv", usecols=PREDICTION_KEYS + SCORE_FIELDS,
        dtype=text_keys, float_precision="round_trip",
    )
    snapshot = pd.read_parquet(
        run_dir / "scored_snapshot.parquet", columns=PREDICTION_KEYS + metadata["features"],
    ).astype(text_keys)

    # The CSV is score-sorted. Match all keys, including the menu, before using any row.
    for frame in (predictions, snapshot):
        frame["period_end_date"] = convert_dates(frame["period_end_date"])
    scored = snapshot.merge(predictions, on=PREDICTION_KEYS, validate="one_to_one", sort=True)
    if scored.empty or not (len(scored) == len(snapshot) == len(predictions) == metadata["rows"]):
        raise ValueError("Archived scores and inputs must match one-to-one for every prediction.")
    if scored[PREDICTION_KEYS].isna().any().any() or not scored["run_id"].eq(metadata["run_id"]).all():
        raise ValueError("Missing prediction identifiers or inconsistent run ID.")

    # Check that the score, model version and warning displayed in Power BI agree.
    scores = scored["predicted_probability"]
    if not scored["model_version"].eq(metadata["model_version"]).all():
        raise ValueError("Archived scores refer to a different model version.")
    if not scores.between(0, 1).all() or not scored["threshold"].eq(metadata["threshold"]).all():
        raise ValueError("Invalid archived probability or inconsistent warning threshold.")
    if not scored["warning"].eq(scores.ge(scored["threshold"])).all():
        raise ValueError("Archived warnings disagree with the score and threshold.")
    return scored


def write_shap_values(run_dir, model, metadata):
    """Verify each issued score and write one baseline row plus one row per feature."""
    # Select the exact trained feature order and the bottom-quartile probability column.
    run_dir = Path(run_dir)
    features = metadata["features"]
    if list(model.feature_names_in_) != features or set(model.classes_) != {0, 1}:
        raise ValueError("The fitted model's features or classes disagree with the archive.")
    positive_column = list(model.classes_).index(1)
    scored = read_scored_rows(run_dir, metadata)
    inputs = scored[features].to_numpy(dtype=float, na_value=np.nan)

    # This scikit-learn forest returns probabilities. Keep missing inputs on their tree paths.
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    contributions = explainer.shap_values(inputs)[:, :, positive_column]
    baseline = float(explainer.expected_value[positive_column])

    # Reconstruct each archived probability at full precision before exporting its components.
    reconstructed = baseline + contributions.sum(axis=1)
    matches = np.isclose(reconstructed, scored["predicted_probability"], rtol=0, atol=1e-6)
    if not matches.all():
        row = scored.iloc[np.flatnonzero(~matches)[0]]
        raise ValueError(
            f"SHAP contributions do not reconstruct the archived score for "
            f"{row['abn_investment_option_identifier']} in menu {row['abn_investment_menu_identifier']}."
        )

    # Assign a stable ID within the immutable, key-sorted run and keep the original identifiers.
    context = scored[PREDICTION_KEYS + SCORE_FIELDS].copy()
    row_numbers = pd.Series(range(1, len(context) + 1), dtype="string")
    context.insert(0, "prediction_id", context["run_id"] + "/" + row_numbers)
    context["period_end_date"] = context["period_end_date"].dt.date
    context["source_edition"] = metadata["source_edition"]
    context["baseline_probability"] = baseline

    # Each feature row supplies a scatter point and one observation for mean absolute importance.
    feature_rows = context.loc[context.index.repeat(len(features))].reset_index(drop=True)
    feature_rows["row_type"] = "feature"
    feature_rows["feature"] = np.tile(features, len(context))
    feature_rows["feature_value"] = inputs.ravel()
    feature_rows["shap_pp"] = (100 * contributions).ravel()
    feature_rows["abs_shap_pp"] = feature_rows["shap_pp"].abs()

    # Rank steps within each prediction. Prefixed labels sort correctly in a Power BI waterfall.
    ranks = feature_rows.groupby("prediction_id", sort=False)["abs_shap_pp"].rank(
        method="first", ascending=False,
    ).astype(int)
    feature_rows["waterfall_order"] = ranks
    feature_rows["waterfall_step"] = ranks.astype("string").str.zfill(2) + " " + feature_rows["feature"]
    feature_rows["waterfall_value_pp"] = feature_rows["shap_pp"]

    # Start each waterfall at the baseline percentage. Power BI's total gives the final score.
    baseline_rows = context.assign(
        row_type="baseline", waterfall_order=0, waterfall_step="00 Baseline",
        waterfall_value_pp=100 * baseline,
    )
    report = pd.concat([feature_rows, baseline_rows], ignore_index=True)

    # Publish one complete Parquet file, including when refreshing an existing run's export.
    output = run_dir / "shap_values.parquet"
    with TemporaryDirectory(dir=run_dir) as temporary:
        staged = Path(temporary) / "export.tmp"
        report.to_parquet(staged, engine="pyarrow", index=False)
        staged.replace(output)
    return output


def explain_run(run_dir, model_path=None):
    """Generate the same export from an existing completed prediction archive."""
    # Read the completion marker. Older archives used the name manifest.json.
    run_dir = Path(run_dir)
    marker = run_dir / "run_metadata.json"
    if not marker.is_file():
        marker = run_dir / "manifest.json"
    if not marker.is_file():
        raise FileNotFoundError(f"No completed prediction archive found in {run_dir}.")
    metadata = json.loads(marker.read_text(encoding="utf-8"))
    if metadata.get("status") != "complete" or metadata["run_id"] != run_dir.name:
        raise ValueError(f"Incomplete or mismatched prediction archive in {run_dir}.")

    # Verify the saved model bytes before loading them, including when the model has moved.
    model_path = Path(model_path or metadata.get("model_file") or "")
    if not model_path.is_file():
        raise FileNotFoundError("Supply the archived model's current location with --model.")
    model_bytes = model_path.read_bytes()
    if hashlib.sha256(model_bytes).hexdigest() != metadata["model_version"]:
        raise ValueError("The supplied model's SHA-256 fingerprint differs from the archived model version.")
    bundle = joblib.load(io.BytesIO(model_bytes))
    if bundle["specification"]["sklearn_version"] != sklearn.__version__:
        raise ValueError("Use the scikit-learn version recorded with the archived model.")
    return write_shap_values(run_dir, bundle["model"], metadata)


def main():
    # Select an existing run by ID and optionally point to its original model in a new location.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Folder name under outputs/prediction_runs")
    parser.add_argument("--model", type=Path, help="Path to the model bundle used for this run")
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}:
        parser.error("--run-id must be a prediction run folder name.")
    run_dir = PROJECT_ROOT / "outputs" / "prediction_runs" / args.run_id
    print(f"Saved SHAP export: {explain_run(run_dir, args.model)}")


# Run the standalone export when invoked from the terminal.
if __name__ == "__main__":
    main()

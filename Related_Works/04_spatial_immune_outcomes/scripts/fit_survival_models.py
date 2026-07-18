from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fit univariate Cox models for PUMA spatial features.")
    parser.add_argument("--features", required=True)
    parser.add_argument("--clinical", required=True)
    parser.add_argument("--id-col", default="sample_id")
    parser.add_argument("--time-col", required=True)
    parser.add_argument("--event-col", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser


def numeric_feature_columns(frame: pd.DataFrame, exclude: set[str]) -> list[str]:
    cols = []
    for col in frame.columns:
        if col in exclude:
            continue
        if pd.api.types.is_numeric_dtype(frame[col]):
            cols.append(col)
    return cols


def main() -> None:
    args = build_parser().parse_args()
    features = pd.read_csv(args.features)
    clinical = pd.read_csv(args.clinical)
    merged = features.merge(clinical, on=args.id_col, how="inner")
    if merged.empty:
        raise SystemExit("No rows after merging features and clinical data.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_dir / "merged_features_clinical.csv", index=False)

    exclude = {args.id_col, args.time_col, args.event_col}
    columns = numeric_feature_columns(merged, exclude)
    rows = []
    try:
        from lifelines import CoxPHFitter
    except ImportError:
        summary = pd.DataFrame(
            {
                "feature": columns,
                "note": "lifelines is not installed; run python -m pip install lifelines",
            }
        )
        summary.to_csv(output_dir / "cox_univariate_summary.csv", index=False)
        print(f"Wrote install note to {output_dir / 'cox_univariate_summary.csv'}")
        return

    for feature in columns:
        sub = merged[[args.time_col, args.event_col, feature]].copy()
        sub = sub.replace([np.inf, -np.inf], np.nan).dropna()
        if len(sub) < 10 or sub[feature].nunique() < 2:
            continue
        sub[feature] = (sub[feature] - sub[feature].median()) / max(sub[feature].std(ddof=0), 1e-9)
        try:
            model = CoxPHFitter()
            model.fit(sub, duration_col=args.time_col, event_col=args.event_col)
            s = model.summary.loc[feature]
            rows.append(
                {
                    "feature": feature,
                    "n": int(len(sub)),
                    "hazard_ratio": float(s["exp(coef)"]),
                    "coef": float(s["coef"]),
                    "p": float(s["p"]),
                    "ci_lower": float(s["exp(coef) lower 95%"]),
                    "ci_upper": float(s["exp(coef) upper 95%"]),
                }
            )
        except Exception as exc:
            rows.append({"feature": feature, "n": int(len(sub)), "error": str(exc)})

    out = pd.DataFrame(rows).sort_values("p", na_position="last") if rows else pd.DataFrame()
    out.to_csv(output_dir / "cox_univariate_summary.csv", index=False)
    print(f"Wrote {len(out)} Cox rows to {output_dir / 'cox_univariate_summary.csv'}")


if __name__ == "__main__":
    main()


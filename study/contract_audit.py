"""Paired target-gain contrast and contract-identity audit for archived futures quotes."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = ["curve", "persistence", "simple_selected"]
KEY = ["asset", "year", "horizon", "date", "target_date"]
TARGETS = ["active_quote", "fixed_contract"]
DRAWS = 4999


def matched_panel(dated):
    active = dated.loc[dated.target.eq("active_quote")].copy()
    fixed = dated.loc[dated.target.eq("fixed_contract")].copy()
    audit_keys = ["actual", "switched", "start_contract", "end_active_contract"]
    panel = active.merge(fixed[KEY + MODELS + audit_keys], how="outer", on=KEY,
                         suffixes=("_active", "_fixed"), indicator=True, validate="one_to_one")
    if panel._merge.eq("right_only").any():
        raise ValueError("A fixed-contract window has no matching active quote")
    missing = panel._merge.eq("left_only")
    if not panel.loc[missing, "switched_active"].all():
        raise ValueError("Unexpected unmatched non-roll outcome")
    shared = panel.loc[~missing].copy()
    for col in ["switched", "start_contract", "end_active_contract"]:
        np.testing.assert_array_equal(shared[col + "_active"], shared[col + "_fixed"])
    same = ~shared.switched_active
    np.testing.assert_allclose(shared.loc[same, "actual_active"], shared.loc[same, "actual_fixed"], rtol=0, atol=1e-12)
    return active, shared


def gain(sums):
    """sums axes: ... x market/horizon/year cell x target x model."""
    improvement = .5 * np.log(sums[..., :1] / sums[..., 1:])
    return -100 * np.expm1(improvement.mean(axis=-3))


def forecast_contrast(shared, references, bootstrap_weights):
    loss_columns = []
    for target in ["active", "fixed"]:
        for model in MODELS:
            col = model + "_" + target
            shared[col] = (shared["actual_" + target] - shared[col]).pow(2)
            loss_columns.append(col)
    yearly = []
    total_cells = 0
    for _, sub in shared.groupby("year", sort=True):
        panel = sub.pivot(index="date", columns=["asset", "horizon"], values=loss_columns).sort_index()
        cells = sorted(set(zip(sub.asset, sub.horizon)))
        columns = pd.MultiIndex.from_tuples([(k, a, q) for a, q in cells for k in loss_columns])
        # A missing market date has no paired loss and contributes zero to both loss sums.
        arr = panel.reindex(columns=columns).fillna(0).to_numpy()
        yearly.append((arr, len(cells)))
        total_cells += len(cells)
    records = []
    for length in (22, 44):
        rng = np.random.default_rng(11691 + length)
        actual_sums, sampled_sums = [], []
        for arr, ncell in yearly:
            weights = bootstrap_weights(len(arr), length, DRAWS, rng)
            actual_sums.append(arr.sum(axis=0).reshape(ncell, len(TARGETS), len(MODELS)))
            sampled_sums.append((weights @ arr).reshape(DRAWS, ncell, len(TARGETS), len(MODELS)))
        actual = np.concatenate(actual_sums)
        sampled = np.concatenate(sampled_sums, axis=1)
        valid = (sampled > 0).all(axis=(1, 2, 3))
        if not valid.all() or not (actual > 0).all():
            raise ValueError("A cell has no positive estimated loss")
        estimates = gain(actual)
        boot = gain(sampled[valid])
        for m, comparator in enumerate(MODELS[1:]):
            for t, target in enumerate(TARGETS):
                row = references.loc[(references.target == target) & (references.model == "curve") &
                                     (references.comparator == comparator) & (references.block == length)].iloc[0]
                np.testing.assert_allclose(estimates[t, m], row.gain_pct, rtol=0, atol=1e-9)
                np.testing.assert_allclose(np.quantile(boot[:, t, m], [.025, .975]),
                                           [row.ci_low_pct, row.ci_high_pct], rtol=0, atol=1e-9)
            contrast = boot[:, 0, m] - boot[:, 1, m]
            low, high = np.quantile(contrast, [.025, .975])
            records.append(dict(comparator=comparator, block=length, draws=DRAWS,
                                valid_draws=int(valid.sum()), shared_windows=len(shared), cells=total_cells,
                                active_gain_pct=estimates[0, m], fixed_gain_pct=estimates[1, m],
                                active_minus_fixed_pp=estimates[0, m]-estimates[1, m],
                                ci_low_pp=low, ci_high_pp=high))
    return pd.DataFrame(records)


def contract_audit(active, shared, study):
    manifest = json.loads((study / "data/manifest.json").read_text())
    paths = {row["asset"]: study / "data" / row["file"] for row in manifest["instruments"]}
    records = []
    common = shared[KEY].assign(common=True)
    for asset, g in active.groupby("asset", sort=True):
        raw = pd.read_csv(paths[asset], parse_dates=["DATETIME"])
        raw = raw.dropna(subset=["PRICE", "PRICE_CONTRACT"]).sort_values("DATETIME", kind="stable")
        raw["date"] = raw.DATETIME.dt.normalize()
        day = raw.loc[raw.date.dt.weekday.lt(5)].drop_duplicates("date", keep="last").set_index("date")
        day["roll_count"] = day.PRICE_CONTRACT.ne(day.PRICE_CONTRACT.shift()).cumsum()
        origin_columns = ["FORWARD_CONTRACT", "FORWARD", "PRICE_CONTRACT", "roll_count"]
        joined = g.merge(day[origin_columns], left_on="date", right_index=True, validate="many_to_one")
        joined = joined.merge(day[["roll_count","PRICE_CONTRACT"]], left_on="target_date", right_index=True,
                              suffixes=("_origin", "_end"), validate="many_to_one")
        if len(joined) != len(g):
            raise ValueError(f"Could not identify every {asset} endpoint")
        np.testing.assert_array_equal(joined.PRICE_CONTRACT_origin, joined.start_contract)
        np.testing.assert_array_equal(joined.PRICE_CONTRACT_end, joined.end_active_contract)
        joined = joined.merge(common, on=KEY, how="left", validate="one_to_one")
        joined["in_common"] = joined.common.eq(True)
        changes = joined.roll_count_end - joined.roll_count_origin
        np.testing.assert_array_equal(changes.gt(0), joined.switched)
        if (changes > 3).any():
            raise ValueError("Found a new switch count beyond the tabulated range")
        available = joined.FORWARD.notna() & joined.FORWARD_CONTRACT.notna() & joined.FORWARD_CONTRACT.ne(joined.start_contract)
        ids_match = joined.FORWARD_CONTRACT.eq(joined.end_active_contract) & joined.switched
        for q, sub in joined.groupby("horizon", sort=True):
            idx = sub.index
            records.append(dict(asset=asset, horizon=q, windows=len(sub),
                                unchanged=int((~sub.switched).sum()), switched=int(sub.switched.sum()),
                                matched_windows=int(sub.in_common.sum()), switched_matched=int((sub.switched & sub.in_common).sum()),
                                single_change=int(changes[idx].eq(1).sum()), two_changes=int(changes[idx].eq(2).sum()),
                                three_changes=int(changes[idx].eq(3).sum()), unavailable_forward=int((~available[idx]).sum()),
                                switched_origin_forward_id_matches=int(ids_match[idx].sum()),
                                switched_origin_forward_id_and_price_match=int((ids_match[idx]&available[idx]).sum())))
    return pd.DataFrame(records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    study = args.study.resolve()
    sys.path.insert(0, str(study))
    from curve_score import bootstrap_weights
    results = study / "results"
    dated = pd.read_csv(results / "dated.csv.gz", parse_dates=["date", "target_date"])
    refs = pd.read_csv(results / "common_support_scores.csv")
    active, shared = matched_panel(dated)
    contrasts = forecast_contrast(shared.copy(), refs, bootstrap_weights)
    audit = contract_audit(active, shared, study)
    args.out.mkdir(exist_ok=True, parents=True)
    contrasts.to_csv(args.out / "target_gain_contrast.csv", index=False)
    audit.to_csv(args.out / "contract_id_audit.csv", index=False)
    print(contrasts.to_string(index=False))
    print(audit.drop(columns=["asset", "horizon"]).sum().to_string())


if __name__ == "__main__":
    main()

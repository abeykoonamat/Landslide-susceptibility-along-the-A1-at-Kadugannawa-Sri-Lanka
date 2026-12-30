import matplotlib; matplotlib.use("Agg")
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn import metrics as M
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import config as C

def daily_features():
    h = pd.read_csv(C.RAW / "rain_hourly.csv", parse_dates=["time"]).set_index("time").precip_mm
    print(f"rain hours {len(h)}, missing {h.isna().sum()}")
    monthly = h["1990":"2020"].resample("MS").sum()
    monthly.groupby(monthly.index.month).mean().round(1).to_csv(C.OUT / "monthly_means_1990_2020.csv")
    annual = h["1990":"2025"].resample("YS").sum()
    annual.index = annual.index.year
    annual.round(0).to_csv(C.OUT / "annual_totals_1990_2025.csv")
    ax = annual.plot.bar(figsize=(12, 4), title="ERA5 annual rainfall (mm), Kadugannawa cell")
    ax.figure.tight_layout(); ax.figure.savefig(C.OUT / "annual_rainfall.png", dpi=150)

    h = h.fillna(0)
    day = (h.index + pd.Timedelta(hours=15)).normalize()
    f = pd.DataFrame({"r1d": h.groupby(day).sum(), "max1h": h.groupby(day).max(),
                      "max3h": h.rolling(3, min_periods=1).sum().groupby(day).max(),
                      "max6h": h.rolling(6, min_periods=1).sum().groupby(day).max()})
    for n in (3, 5, 10, 15, 30):
        f[f"r{n}d"] = f.r1d.rolling(n).sum()
    f["api"] = f.r1d.ewm(alpha=0.1, adjust=False).mean() * 10
    return f.dropna()

def main():
    f = daily_features()
    ev = pd.read_csv(C.LABELS / "events.csv", parse_dates=["date"])
    dates = pd.DatetimeIndex(ev.date.dt.normalize().unique()).intersection(f.index)
    pct = f.rank(pct=True).loc[dates] * 100
    table = f.loc[dates].round(1).join(pct.round(1).add_suffix("_percentile"))
    table.to_csv(C.OUT / "event_rainfall.csv")
    print("\nRainfall before each event (percentile of all days):\n",
          pct[["r1d", "r3d", "r15d", "r30d"]].round(1).to_string())
    if len(dates) < 15 or len(set(dates.year)) < 5:
        print(f"\nOnly {len(dates)} event dates in {len(set(dates.year))} years. Need at least 15 dates in "
              "5 years before F1 scores mean anything. Add dated events to data/labels/events.csv.")
        return

    y = pd.Series(0, index=f.index)
    keep = pd.Series(True, index=f.index)
    for d in dates:
        keep[d - pd.Timedelta(days=5): d + pd.Timedelta(days=5)] = False
    keep[dates] = True; y[dates] = 1
    X, y = f[keep], y[keep].values
    groups = X.index.year
    models = {"Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000)),
              "Random forest": RandomForestClassifier(500, min_samples_leaf=5, class_weight="balanced_subsample", random_state=C.SEED, n_jobs=-1),
              "Threshold on 3-day rain": None}
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=C.SEED).split(X, y, groups))
    def cut(yt, s):
        pr, rc, th = M.precision_recall_curve(yt, s)
        return th[np.argmax((2*pr*rc/np.maximum(pr+rc, 1e-12))[:-1])]
    rows = []
    for name, m in models.items():
        score, pred = np.zeros(len(y)), np.zeros(len(y), int)
        for tr, te in folds:
            if m is None:
                s_tr, score[te] = X.r3d.values[tr], X.r3d.values[te]
            elif name == "Random forest":
                m.set_params(oob_score=True).fit(X.iloc[tr], y[tr])
                s_tr, score[te] = m.oob_decision_function_[:, 1], m.predict_proba(X.iloc[te])[:, 1]
            else:
                m.fit(X.iloc[tr], y[tr])
                s_tr, score[te] = m.predict_proba(X.iloc[tr])[:, 1], m.predict_proba(X.iloc[te])[:, 1]
            pred[te] = score[te] >= cut(y[tr], s_tr)
        rows.append(dict(model=name,
            F1_event=M.f1_score(y, pred, zero_division=0), F1_macro=M.f1_score(y, pred, average="macro"),
            Precision=M.precision_score(y, pred, zero_division=0), Recall=M.recall_score(y, pred),
            ROC_AUC=M.roc_auc_score(y, score) if m is not None else M.roc_auc_score(y, X.r3d),
            PR_AUC=M.average_precision_score(y, score),
            false_alarm_days_per_year=((pred == 1) & (y == 0)).sum() / len(set(groups))))
    res = pd.DataFrame(rows)
    res.to_csv(C.OUT / "trigger_metrics.csv", index=False)
    print("\n", res.round(3).to_string(index=False))

if __name__ == "__main__":
    main()

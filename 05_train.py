import joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn import metrics as M
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import config as C

S = C.SEED
def models():
    return {
        "Baseline: slope only": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced")),
        "SVM (RBF)": make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(class_weight="balanced"), ensemble=False)),
        "Random forest": RandomForestClassifier(500, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=S),
        "Extra trees": ExtraTreesClassifier(500, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=S),
        "Gradient boosting": HistGradientBoostingClassifier(learning_rate=0.03, max_iter=300, max_leaf_nodes=15,
                                 l2_regularization=1.0, class_weight="balanced", random_state=S),
    }

def best_threshold(y, p, w):
    pr, rc, th = M.precision_recall_curve(y, p, sample_weight=w)
    f = 2*pr[:-1]*rc[:-1] / np.maximum(pr[:-1]+rc[:-1], 1e-12)
    return th[np.argmax(f)]

def scores(y, yhat, p, w):
    tn, fp, fn, tp = M.confusion_matrix(y, yhat, sample_weight=w, labels=[0, 1]).ravel()
    return dict(
        F1_landslide=M.f1_score(y, yhat, sample_weight=w, zero_division=0),
        F1_no_landslide=M.f1_score(y, yhat, pos_label=0, sample_weight=w, zero_division=0),
        F1_macro=M.f1_score(y, yhat, average="macro", sample_weight=w, zero_division=0),
        F1_weighted=M.f1_score(y, yhat, average="weighted", sample_weight=w, zero_division=0),
        Precision=M.precision_score(y, yhat, sample_weight=w, zero_division=0),
        Recall=M.recall_score(y, yhat, sample_weight=w, zero_division=0),
        Specificity=tn / max(tn+fp, 1e-12),
        Accuracy=M.accuracy_score(y, yhat, sample_weight=w),
        MCC=M.matthews_corrcoef(y, yhat, sample_weight=w),
        Kappa=M.cohen_kappa_score(y, yhat, sample_weight=w),
        ROC_AUC=M.roc_auc_score(y, p, sample_weight=w),
        PR_AUC=M.average_precision_score(y, p, sample_weight=w),
        TP=tp, FP=fp, FN=fn, TN=tn)

def main():
    d = pd.read_csv(C.PROC / "samples.csv")
    bg = pd.read_csv(C.PROC / "background.csv")
    feats = [c for c in d.columns if c not in ("x", "y", "block", "label")]
    X, y, groups = d[feats], d.label.values, d.block.values
    k = 5
    if y.sum() < 20 or len(np.unique(groups[y == 1])) < k:
        raise SystemExit("Too few landslides/blocks for 5-fold spatial CV. Widen BBOX or add inventory.")
    folds = list(StratifiedGroupKFold(k, shuffle=True, random_state=S).split(X, y, groups))
    ratios = {"1:1": np.where(y == 1, 1.0, y.sum() / (y == 0).sum()),
              f"1:{C.NEG_PER_POS}": np.ones(len(y))}

    rows, fold_rows, oof, hard = [], [], {}, {}
    for name, model in models().items():
        cols = ["slope"] if name.startswith("Baseline") else feats
        prob = np.zeros(len(y)); pred = {r: np.zeros(len(y), int) for r in ratios}
        capture = []
        for fi, (tr, te) in enumerate(folds):
            inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=S).split(X.iloc[tr], y[tr], groups[tr]))
            p_in = cross_val_predict(clone(model), X.iloc[tr][cols], y[tr], cv=inner, method="predict_proba")[:, 1]
            m = clone(model).fit(X.iloc[tr][cols], y[tr])
            prob[te] = m.predict_proba(X.iloc[te][cols])[:, 1]
            pbg = np.sort(m.predict_proba(bg[cols])[:, 1])
            capture += list(np.searchsorted(pbg, prob[te][y[te] == 1]) / len(pbg))
            for r, w in ratios.items():
                th = best_threshold(y[tr], p_in, w[tr])
                pred[r][te] = (prob[te] >= th).astype(int)
                fold_rows.append(dict(model=name, ratio=r, fold=fi+1, **scores(y[te], pred[r][te], prob[te], w[te])))
        p_rand = cross_val_predict(clone(model), X[cols], y, method="predict_proba",
                                   cv=StratifiedKFold(k, shuffle=True, random_state=S))[:, 1]
        capture = np.array(capture)
        for r, w in ratios.items():
            s = scores(y, pred[r], prob, w)
            f = [x["F1_landslide"] for x in fold_rows if x["model"] == name and x["ratio"] == r]
            rows.append(dict(model=name, ratio=r, **s, F1_fold_mean=np.mean(f), F1_fold_std=np.std(f),
                             ROC_AUC_random_CV=M.roc_auc_score(y, p_rand),
                             slides_in_top10pct_area=np.mean(capture >= 0.90),
                             slides_in_top25pct_area=np.mean(capture >= 0.75)))
        oof[name], hard[name] = prob, pred["1:1"]
        print(f"done: {name}")

    res = pd.DataFrame(rows)
    res.to_csv(C.OUT / "metrics_summary.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(C.OUT / "metrics_per_fold.csv", index=False)
    show = ["model", "ratio", "F1_landslide", "F1_macro", "Precision", "Recall", "ROC_AUC", "PR_AUC", "MCC"]
    print("\nSpatial-block CV results\n", res[show].round(3).to_string(index=False))

    ranked = res[(res.ratio == "1:1") & ~res.model.str.startswith("Baseline")]
    best = ranked.sort_values("PR_AUC").iloc[-1].model
    print("\nBest model by PR-AUC:", best)
    rep = "".join(f"\n{n}\n{M.classification_report(y, h, sample_weight=ratios['1:1'], target_names=['stable','landslide'], digits=3)}"
                  for n, h in hard.items())
    (C.OUT / "classification_reports.txt").write_text(rep)

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for n, p in oof.items():
        fpr, tpr, _ = M.roc_curve(y, p); pr, rc, _ = M.precision_recall_curve(y, p)
        ax[0].plot(fpr, tpr, label=f"{n} ({M.roc_auc_score(y, p):.2f})")
        ax[1].plot(rc, pr, label=f"{n} ({M.average_precision_score(y, p):.2f})")
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (out-of-fold)")
    ax[1].set(xlabel="Recall", ylabel="Precision", title=f"Precision-recall, 1:{C.NEG_PER_POS}")
    for a in ax: a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(C.OUT / "roc_pr.png", dpi=200)

    fig, ax = plt.subplots(2, 3, figsize=(12, 8))
    for a, (n, h) in zip(ax.flat, hard.items()):
        M.ConfusionMatrixDisplay.from_predictions(y, h, display_labels=["stable", "slide"], ax=a, colorbar=False)
        a.set_title(n, fontsize=10)
    fig.tight_layout(); fig.savefig(C.OUT / "confusion_matrices.png", dpi=200)

    imp = []
    for tr, te in folds:
        m = clone(models()[best]).fit(X.iloc[tr], y[tr])
        imp.append(permutation_importance(m, X.iloc[te], y[te], scoring="average_precision",
                                          n_repeats=10, random_state=S).importances_mean)
    imp = pd.DataFrame(imp, columns=feats)
    mean = imp.mean().sort_values()
    std = imp.std()[mean.index]
    pd.DataFrame({"drop_in_PR_AUC": mean, "std_across_folds": std}).to_csv(C.OUT / "feature_importance.csv")
    plt.close("all")
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(mean.index, mean.values, xerr=std.values, color="#2c7bb6", ecolor="#999999", capsize=2)
    ax.axvline(0, color="black", lw=0.8)
    ax.set(title=f"Permutation importance: {best}", xlabel="Drop in PR-AUC when the feature is shuffled")
    fig.tight_layout(); fig.savefig(C.OUT / "feature_importance.png", dpi=300); plt.close(fig)

    joblib.dump({"model": models()[best].fit(X, y), "features": feats, "name": best}, C.OUT / "best_model.joblib")

if __name__ == "__main__":
    main()

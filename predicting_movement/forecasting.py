"""
AUTHOR: Olivia BenAoumeur
CINF 625 Final Project

This is my main file for fitting models and running evaluation metrics. It uses models.py and pulls either:
[ALL MODELS]: A list of all of the classical + neural networks
[CLASSICAL]: the list of just the classical models
[NEURAL]: the list of just the neural networks
or, pick one model specifically to run just one.

It dumps results into a summary CSV that I can use to save my model performance.

It also uses a GroupKFold method to group by individual when I do run the models. This ensures that individuals are not bleeding across the train and test sets. Keeping
them separate prevents data leakage.

imports controlled by uv virtual environment. 
To run in terminal: 
uv sync
uv run python forecasting.py
"""
import time
import warnings
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import (accuracy_score, cohen_kappa_score, roc_auc_score,
                             balanced_accuracy_score, f1_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_class_weight

import models #this uses my models.py module

# ==========================================
# CONFIG
# ==========================================
DATA_CSV = "/Users/bluet/white-storks/fall2026/outputs_pooled/behavioral_features.csv" #my behavior feature classes
RESULTS_CSV = "results_summary.csv"
CONFUSION_TXT = "confusion_matrices.txt"

MODELS = models.ALL_MODELS            # or e.g. ["decision_tree", "random_forest", "LSTM"] whichever one i want. Can also do [CLASSICAL] or [NEURAL] to just run one type of models
#MODELS = models.CLASSICAL #as of 11/30 it just checks the 3 new models from models.py #update 12/5 i fixed so it runs all classical models 
MAIN_FEATURES = "no_speed"            #every model is run on this feature set, see below
ABLATION_MODELS = ["random_forest", "LSTM"]   #these also run on the other feature sets

SEQ_LEN = 6 #fixes per window
MAX_GAP_H = 3.0 #windows never span a gap larger than this
N_FOLDS = 5
TRAIN_EVAL_MAX = 50_000 #train accuracy is computed on a random subsample (speed)
LABELS = [0, 1, 2]
CLASS_NAMES = {0: "Stationary", 1: "Local Movement", 2: "Migration"}

DAY_START, DAY_END = 5, 18 # daytime = solar hour in [DAY_START, DAY_END)
TRAIN_DAYTIME_ONLY = True # True: train AND test on daytime windows only

BASE = ["turn_angle", "straightness", "hour_sin", "hour_cos"] #leaves out speed, good so the models don't memorize
SPEED = ["speed_kmh", "step_km", "rolling_speed_mean", "rolling_speed_std", "rolling_step_sum"] #but if needed there are options to ablate the study, but this is outside the scope of my project's goals
FEATURE_SETS = {
    "no_speed_no_hour": ["turn_angle", "straightness"],
    "no_speed":         BASE,
    "with_speed":       BASE + SPEED,
}

warnings.filterwarnings("ignore", category=RuntimeWarning) #nanmean of all-NaN columns

#Load and clean one more time
df = pd.read_csv(DATA_CSV)
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
df = df.replace([np.inf, -np.inf], np.nan)

df["solar_hour"] = (np.arctan2(df["hour_sin"], df["hour_cos"]) * 24 / (2 * np.pi)) % 24
df["is_day"] = (df["solar_hour"] >= DAY_START) & (df["solar_hour"] < DAY_END)

all_feats = sorted(set(sum(FEATURE_SETS.values(), [])))
n_before = len(df)
df = df.dropna(subset=all_feats + ["behavior_state", "individual_id"]).reset_index(drop=True)
df = df.sort_values(["individual_id", "timestamp"]).reset_index(drop=True)
print(f"Dropped {n_before - len(df):,} rows with NaN/inf ({len(df):,} remain)")
print("Class distribution (all / daytime only):")
print(pd.DataFrame({
    "all": df["behavior_state"].value_counts(normalize=True).sort_index(),
    "day": df.loc[df["is_day"], "behavior_state"].value_counts(normalize=True).sort_index(),
}).round(3))


def make_sequences(df, features, seq_len=SEQ_LEN, max_gap_h=MAX_GAP_H):
    """
    Sliding windows per bird. Label = state of the last fix in the window.
    Segments are split wherever consecutive fixes are > max_gap_h apart.
    """
    Xs, ys, gs, last_idx = [], [], [], []
    for bird, g in df.groupby("individual_id", sort=False):
        dt_h = g["timestamp"].diff().dt.total_seconds().div(3600)
        seg_id = (dt_h > max_gap_h).cumsum()
        for _, seg in g.groupby(seg_id):
            if len(seg) < seq_len:
                continue
            arr = seg[features].to_numpy(dtype=np.float32)
            win = sliding_window_view(arr, seq_len, axis=0).transpose(0, 2, 1)
            Xs.append(win)
            ys.append(seg["behavior_state"].to_numpy(dtype=int)[seq_len - 1:])
            gs.append(np.full(len(win), bird))
            last_idx.append(seg.index.to_numpy()[seq_len - 1:])
    return (np.concatenate(Xs), np.concatenate(ys),
            np.concatenate(gs), np.concatenate(last_idx))


_seq_cache = {}
def get_sequences(feature_name):
    if feature_name not in _seq_cache:
        _seq_cache[feature_name] = make_sequences(df, FEATURE_SETS[feature_name])
    return _seq_cache[feature_name]


def metrics(y_true, y_pred, y_prob):
    """All metrics for one subset. Classes absent from y_true give NaN, not a fake 0."""
    present = np.unique(y_true)
    p, r, f, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0)
    out = {
        "acc": accuracy_score(y_true, y_pred),
        "bal_acc": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
        "kappa": cohen_kappa_score(y_true, y_pred),
        # macro averages over the classes present in this subset
        "macro_prec": float(np.mean(p[present])),
        "macro_rec": float(np.mean(r[present])),
    }
    for i, c in enumerate(LABELS):
        ok = sup[i] > 0
        out[f"prec_{c}"] = p[i] if ok else np.nan
        out[f"rec_{c}"] = r[i] if ok else np.nan
        out[f"f1_{c}"] = f[i] if ok else np.nan
    try:
        out["auc"] = roc_auc_score(y_true, y_prob, multi_class="ovr",
                                   average="macro", labels=LABELS)
    except ValueError:
        out["auc"] = np.nan
    return out


def mean_std(values):
    arr = np.array(values, dtype=float)
    if np.isnan(arr).all():
        return np.nan, np.nan
    return np.nanmean(arr), np.nanstd(arr)


def run_cv(model_name, feature_name):
    X, y, groups, last_idx = get_sequences(feature_name)
    day = df.loc[last_idx, "is_day"].to_numpy()
    print(f"\n##### {model_name} | features: {feature_name} | {len(X):,} windows "
          f"({day.mean():.0%} daytime), {len(np.unique(groups))} birds #####")

    rng = np.random.default_rng(0)
    gkf = GroupKFold(n_splits=N_FOLDS)
    subsets = ["all", "day"]
    fold_metrics = {s: [] for s in subsets}
    pooled = {s: ([], []) for s in subsets}
    t0 = time.time()

    for fold, (tv_idx, te_idx) in enumerate(gkf.split(X, y, groups)):
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        tr, va = next(gss.split(X[tv_idx], y[tv_idx], groups[tv_idx]))
        tr_idx, va_idx = tv_idx[tr], tv_idx[va]
        if TRAIN_DAYTIME_ONLY:
            tr_idx, va_idx, te_idx = (i[day[i]] for i in (tr_idx, va_idx, te_idx))

        #class weights from this fold's training labels only
        cw_arr = compute_class_weight("balanced", classes=np.array(LABELS), y=y[tr_idx])
        cw = {c: w for c, w in zip(LABELS, cw_arr)}

        models.set_seed(12)
        clf = models.train_model(model_name, X[tr_idx], y[tr_idx], X[va_idx], y[va_idx], cw)

        y_pred = clf.predict(X[te_idx])
        y_prob = clf.predict_proba(X[te_idx])
        y_te = y[te_idx]

        #train / validation accuracy (train on a subsample so KNN etc. stay fast)
        ev = rng.choice(tr_idx, size=min(len(tr_idx), TRAIN_EVAL_MAX), replace=False)
        ev_pred, va_pred = clf.predict(X[ev]), clf.predict(X[va_idx])

        def subset_acc(idx, pred, mask):
            return accuracy_score(y[idx][mask], pred[mask]) if mask.any() else np.nan
        train_acc = {"all": subset_acc(ev, ev_pred, np.ones(len(ev), bool)),
                     "day": subset_acc(ev, ev_pred, day[ev])}
        val_acc = {"all": subset_acc(va_idx, va_pred, np.ones(len(va_idx), bool)),
                   "day": subset_acc(va_idx, va_pred, day[va_idx])}

        #baselines: majority class and a shallow tree on one speed-derived column
        majority = np.bincount(y[tr_idx], minlength=3).argmax()
        stump = DecisionTreeClassifier(max_depth=2, random_state=0, class_weight=cw).fit(
            df.loc[last_idx[tr_idx], ["rolling_step_sum"]], y[tr_idx])
        s_pred = stump.predict(df.loc[last_idx[te_idx], ["rolling_step_sum"]])

        for s, mask in (("all", np.ones(len(te_idx), bool)), ("day", day[te_idx])):
            if mask.sum() == 0:
                continue
            m = metrics(y_te[mask], y_pred[mask], y_prob[mask])
            m["majority_acc"] = float((y_te[mask] == majority).mean())
            m["stump_bal_acc"] = balanced_accuracy_score(y_te[mask], s_pred[mask])
            m["stump_f1"] = f1_score(y_te[mask], s_pred[mask], average="macro",
                                     labels=np.unique(y_te[mask]), zero_division=0)
            m["train_acc"] = train_acc[s]
            m["val_acc"] = val_acc[s]
            fold_metrics[s].append(m)
            pooled[s][0].append(y_te[mask])
            pooled[s][1].append(y_pred[mask])

        last = fold_metrics["day"][-1] if fold_metrics["day"] else fold_metrics["all"][-1]
        print(f"  Fold {fold+1}/{N_FOLDS}: train {train_acc['all']:.3f} | val {val_acc['all']:.3f} | "
              f"test(all) {fold_metrics['all'][-1]['acc']:.3f} | "
              f"day macro-F1 {last['macro_f1']:.3f} | AUC {fold_metrics['all'][-1]['auc']:.3f}")

    rows = []
    with open(CONFUSION_TXT, "a") as fh:
        for s in subsets:
            keys = fold_metrics[s][0].keys()
            row = {"model": model_name, "features": feature_name, "eval_on": s}
            for k in keys:
                row[k], row[f"{k}_std"] = mean_std([m[k] for m in fold_metrics[s]])
            rows.append(row)

            yt, yp = np.concatenate(pooled[s][0]), np.concatenate(pooled[s][1])
            cm = pd.DataFrame(confusion_matrix(yt, yp, labels=LABELS),
                              index=[f"true {CLASS_NAMES[c]}" for c in LABELS],
                              columns=[f"pred {CLASS_NAMES[c]}" for c in LABELS])
            fh.write(f"\n=== {model_name} | {feature_name} | {s} (pooled out-of-fold) ===\n")
            fh.write(cm.to_string() + "\n")
    print(f"  done in {time.time() - t0:.0f}s")
    return rows


#here's where everything runs !
runs = [(m, MAIN_FEATURES) for m in MODELS]
runs += [(m, f) for m in ABLATION_MODELS if m in MODELS for f in FEATURE_SETS if f != MAIN_FEATURES]

open(CONFUSION_TXT, "w").close()
all_rows = []
for model_name, feature_name in runs:
    try:
        all_rows += run_cv(model_name, feature_name)
    except Exception as e:                       # one failing model shouldn't kill the sweep
        print(f"!!! {model_name} / {feature_name} failed: {e}")
    pd.DataFrame(all_rows).to_csv(RESULTS_CSV, index=False)   # save progress after every run

res = pd.DataFrame(all_rows)


def fmt(row, k):
    if pd.isna(row[k]):
        return "-"
    return f"{row[k]:.3f} ± {row[f'{k}_std']:.3f}"


def show(title, sub, cols):
    print("\n" + "=" * 100 + f"\n {title}\n" + "=" * 100)
    table = pd.DataFrame([{"model": r["model"], "features": r["features"],
                           **{c: fmt(r, c) for c in cols}}
                          for _, r in sub.iterrows()])
    print(table.to_string(index=False))


head_cols = ["train_acc", "val_acc", "acc", "bal_acc", "macro_f1", "kappa", "auc",
             "majority_acc", "stump_f1"]
class_cols = [f"{m}_{c}" for c in LABELS for m in ("prec", "rec", "f1")]

main = res[res["features"] == MAIN_FEATURES]
for s in ["day", "all"]:
    show(f"MODEL COMPARISON | features={MAIN_FEATURES} | eval on {s} fixes",
         main[main["eval_on"] == s], head_cols)
    show(f"PER-CLASS (0={CLASS_NAMES[0]}, 1={CLASS_NAMES[1]}, 2={CLASS_NAMES[2]}) | eval on {s}",
         main[main["eval_on"] == s], class_cols)

abl = res[res["model"].isin(ABLATION_MODELS)]
show("FEATURE ABLATION | eval on day fixes",
     abl[abl["eval_on"] == "day"].sort_values(["model", "features"]),
     ["acc", "bal_acc", "macro_f1", "kappa", "auc", "stump_f1"])

#produce classification report for final project report !!
REPORT_COLS = {"Train_accuracy": "train_acc", "Val_accuracy": "val_acc",
               "Test_accuracy": "acc", "F1_score": "macro_f1", "Kappa": "kappa",
               "Recall": "macro_rec", "Precision": "macro_prec", "AUC": "auc"}

for s in ["day", "all"]:
    sub = main[main["eval_on"] == s]
    numeric = pd.DataFrame({"Model": sub["model"].values,
                            **{n: sub[c].values for n, c in REPORT_COLS.items()}})
    numeric.round(4).to_csv(f"report_table_{s}.csv", index=False)
    pretty = pd.DataFrame([{"Model": r["model"], **{n: fmt(r, c) for n, c in REPORT_COLS.items()}}
                           for _, r in sub.iterrows()])
    pretty.to_csv(f"report_table_{s}_with_std.csv", index=False)
    print("\n" + "=" * 100 +
          f"\n REPORT TABLE | features={MAIN_FEATURES} | evaluated on {s} fixes "
          f"(F1/Recall/Precision = macro average over classes)\n" + "=" * 100)
    print(pretty.to_string(index=False))

print(f"\nSaved: {RESULTS_CSV} (all numbers), {CONFUSION_TXT} (pooled confusion matrices), "
      f"report_table_day.csv / report_table_all.csv (+ _with_std versions)")
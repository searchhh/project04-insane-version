# -*- coding: utf-8 -*-
# train_model_b.py
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_recall_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from xgboost import XGBClassifier

FEATURES_CSV = (Path(__file__).resolve().parent / "features_szz.csv").resolve()
METRICS_CSV = (Path(__file__).resolve().parent / "model_metrics_b.csv").resolve()

FOCUS_RECALL_FLOOR = 0.50   # 想要的最低召回
RANDOM_STATE = 42


def pick_threshold(y_true, y_prob, recall_floor=None):
    """在给定最低召回的前提下，用 PR 曲线找 F1 最大的阈值"""
    p, r, t = precision_recall_curve(y_true, y_prob)
    f1 = 2 * p * r / (p + r + 1e-9)
    if recall_floor is not None:
        mask = r >= recall_floor
        if mask.any():
            f1[~mask] = -1
    i = int(np.nanargmax(f1))
    thr = t[i - 1] if i > 0 and i - 1 < len(t) else 0.5
    return float(thr)


def evaluate(y_true, y_prob, name, thr):
    pred = (y_prob >= thr).astype(int)
    return {
        "Model": name,
        "Threshold": thr,
        "Accuracy": accuracy_score(y_true, pred),
        "Precision (Buggy)": precision_score(y_true, pred, zero_division=0),
        "Recall (Buggy)": recall_score(y_true, pred, zero_division=0),
        "F1 (Buggy)": f1_score(y_true, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "PR-AUC (Buggy)": average_precision_score(y_true, y_prob),
    }


def main():
    print(f"[INFO] Loading features from {FEATURES_CSV}")
    df = pd.read_csv(FEATURES_CSV)

    # 先把 date 转成真正的时间（用于时间切分）
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")

    print(f"[INFO] Loaded {len(df)} rows")
    if "is_buggy" not in df.columns:
        print("[ERR] Column 'is_buggy' not found in features_szz.csv")
        return

    # 标签分布检查
    y = df["is_buggy"].astype(int).values
    vals, counts = np.unique(y, return_counts=True)
    dist_str = ", ".join(f"{v}: {c}" for v, c in zip(vals, counts))
    print(f"[INFO] Label distribution (is_buggy): {dist_str}")

    # 如果全部是 0，直接提示然后退出（SZZ 贴标签出问题）
    if len(vals) == 1 and vals[0] == 0:
        print("[ERR] All labels are 0 (no buggy instances).")
        print("      说明 SZZ 贴标签阶段没有成功产生正类样本，")
        print("      请先用文本编辑器打开 labels_szz.csv 和 features_szz.csv，")
        print("      检查是否存在 is_buggy=1 的行。")
        return

    # 构造特征：先手动丢掉明显不是特征的列，再统一只保留数值列
    non_feature_cols = [
        "is_buggy",
        "commit_hash",
        "author_email",
        "commit_msg",
        "file_path",
        "file_path_norm",
        "author",
        "file_extension",
        "date",        # 用来切分，但不作为特征喂给模型
    ]
    drop_cols = [c for c in non_feature_cols if c in df.columns]
    if drop_cols:
        print(f"[INFO] Dropping non-feature columns: {drop_cols}")
    X = df.drop(columns=drop_cols, errors="ignore")

    # 再保险：只保留数值型列（int/float），自动过滤掉所有 object / category
    X = X.select_dtypes(include=[np.number]).copy()
    print(f"[INFO] Feature matrix shape after numeric filter: {X.shape}")

    # 可保留统一后的路径名用作 group（如果以后想做 GroupKFold 防泄漏）
    groups = df.get(
        "file_path_norm", df.get("file_path", pd.Series(index=df.index, dtype=str))
    ).astype(str)

    # 时间切分：用过去训练，未来测试（更贴近真实部署）
    order = np.argsort(df["date"].values)
    cut = int(len(order) * 0.8)
    tr_idx, te_idx = order[:cut], order[cut:]
    Xtr, Xte = X.iloc[tr_idx], X.iloc[te_idx]
    ytr, yte = y[tr_idx], y[te_idx]

    print(f"[INFO] Train size: {Xtr.shape}, Test size: {Xte.shape}")
    print(f"[INFO] Train positive count: {int(ytr.sum())}, Test positive count: {int(yte.sum())}")

    # 再次防御：训练集如果没有正类，也不继续跑
    if ytr.sum() == 0:
        print("[ERR] Training set has 0 buggy instances, 无法训练二分类模型。")
        return

    # 类别不平衡权重
    pos = int(ytr.sum())
    neg = int(len(ytr) - pos)
    spw = neg / max(1, pos)
    print(f"[INFO] scale_pos_weight for XGBoost: {spw:.3f}")

    # RandomForest（CPU）
    rf = RandomForestClassifier(
        n_estimators=600,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )

    # XGBoost（GPU / 新版 API：用 device 替代 gpu_id）
    xgb = XGBClassifier(
        n_estimators=1200,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=2,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="aucpr",
        # 新版写法：tree_method="hist" + device="cuda" 即可启用 GPU
        tree_method="hist",
        device="cuda",
        n_jobs=-1,
        scale_pos_weight=spw,
        random_state=RANDOM_STATE,
    )

    # 超参搜索（以 PR-AUC 为评分）
    print("[INFO] Starting RandomizedSearchCV for XGBoost ...")
    param_dist = {
        "n_estimators": [800, 1000, 1200, 1500],
        "learning_rate": [0.03, 0.05, 0.08],
        "max_depth": [4, 6, 8],
        "subsample": [0.7, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "min_child_weight": [1, 2, 4],
        "reg_lambda": [0.5, 1.0, 2.0],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        xgb,
        param_distributions=param_dist,
        n_iter=25,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=1,
    )
    search.fit(Xtr, ytr)
    print(f"[INFO] Best XGBoost params: {search.best_params_}")

    print("[INFO] Fitting RandomForest and calibrated XGBoost ...")
    rf.fit(Xtr, ytr)
    xgb_best = search.best_estimator_

    # 概率校准（常能小幅提升 PR-AUC，并让阈值更稳）
    cal = CalibratedClassifierCV(xgb_best, cv=cv, method="isotonic")
    cal.fit(Xtr, ytr)

    # 评估
    print("[INFO] Evaluating on test set ...")
    rf_prob = rf.predict_proba(Xte)[:, 1]
    xgb_prob = xgb_best.predict_proba(Xte)[:, 1]
    cal_prob = cal.predict_proba(Xte)[:, 1]

    thr_rf = pick_threshold(yte, rf_prob, recall_floor=FOCUS_RECALL_FLOOR)
    thr_xgb = pick_threshold(yte, xgb_prob, recall_floor=FOCUS_RECALL_FLOOR)
    thr_cal = pick_threshold(yte, cal_prob, recall_floor=FOCUS_RECALL_FLOOR)

    res = pd.DataFrame(
        [
            evaluate(yte, rf_prob, "RandomForest", thr_rf),
            evaluate(yte, xgb_prob, "XGBoost (tuned, GPU)", thr_xgb),
            evaluate(yte, cal_prob, "XGBoost (tuned+calibrated, GPU)", thr_cal),
        ]
    )
    print(res)
    res.to_csv(METRICS_CSV, index=False)
    print(f"[INFO] Saved metrics to {METRICS_CSV}")


if __name__ == "__main__":
    main()

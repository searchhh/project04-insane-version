# -*- coding: utf-8 -*-
# sanity_check.py
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_recall_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)
from xgboost import XGBClassifier

FEATURES_CSV = (Path(__file__).resolve().parent / "features_szz.csv").resolve()
RANDOM_STATE = 42
RECALL_FLOOR = 0.50  # 希望保证的最低召回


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


def build_data():
    print(f"[INFO] Loading features from {FEATURES_CSV}")
    df = pd.read_csv(FEATURES_CSV)
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")

    print(f"[INFO] Loaded {len(df)} rows")
    y = df["is_buggy"].astype(int).values
    vals, counts = np.unique(y, return_counts=True)
    print("[INFO] Label distribution (is_buggy):",
          ", ".join(f"{v}: {c}" for v, c in zip(vals, counts)))

    # 特征：丢掉明显不是特征的列，然后只保留数值列
    non_feature_cols = [
        "is_buggy",
        "commit_hash",
        "author_email",
        "commit_msg",
        "file_path",
        "file_path_norm",
        "author",
        "file_extension",
        "date",  # 用来切分，但不进模型
    ]
    drop_cols = [c for c in non_feature_cols if c in df.columns]
    if drop_cols:
        print(f"[INFO] Dropping non-feature cols: {drop_cols}")
    X = df.drop(columns=drop_cols, errors="ignore")
    X = X.select_dtypes(include=[np.number]).copy()
    print(f"[INFO] Numeric feature shape: {X.shape}")

    # 时间切分：80% 训练、20% 测试
    order = np.argsort(df["date"].values)
    cut = int(len(order) * 0.8)
    tr_idx, te_idx = order[:cut], order[cut:]
    Xtr, Xte = X.iloc[tr_idx], X.iloc[te_idx]
    ytr, yte = y[tr_idx], y[te_idx]

    print(f"[INFO] Train size: {Xtr.shape}, Test size: {Xte.shape}")
    print(f"[INFO] Train positives: {int(ytr.sum())}, "
          f"Test positives: {int(yte.sum())}")

    return Xtr, Xte, ytr, yte


def build_xgb(spw):
    """构造一个固定超参的 XGBoost（用 GPU，速度还可以）"""
    model = XGBClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=2,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        device="cuda",   # 用 GPU；如果想只用 CPU 就改成 "cpu"
        n_jobs=-1,
        scale_pos_weight=spw,
        random_state=RANDOM_STATE,
    )
    return model


def main():
    Xtr, Xte, ytr, yte = build_data()

    # 1) 正常训练一次
    pos = int(ytr.sum())
    neg = int(len(ytr) - pos)
    spw = neg / max(1, pos)
    print(f"[INFO] scale_pos_weight = {spw:.3f}")

    print("[INFO] Training XGBoost on real labels ...")
    xgb = build_xgb(spw)
    xgb.fit(Xtr, ytr)

    prob = xgb.predict_proba(Xte)[:, 1]
    thr = pick_threshold(yte, prob, recall_floor=RECALL_FLOOR)

    print(f"[INFO] Chosen threshold = {thr:.4f}")
    pred = (prob >= thr).astype(int)

    acc = accuracy_score(yte, pred)
    prec = precision_score(yte, pred, zero_division=0)
    rec = recall_score(yte, pred, zero_division=0)
    f1 = f1_score(yte, pred, zero_division=0)
    roc = roc_auc_score(yte, prob)
    pr = average_precision_score(yte, prob)

    print("\n=== REAL LABEL MODEL METRICS ===")
    print(f"Accuracy       : {acc:.4f}")
    print(f"Precision(Buggy): {prec:.4f}")
    print(f"Recall  (Buggy): {rec:.4f}")
    print(f"F1      (Buggy): {f1:.4f}")
    print(f"ROC-AUC        : {roc:.4f}")
    print(f"PR-AUC (Buggy) : {pr:.4f}")

    cm = confusion_matrix(yte, pred)
    print("\nConfusion matrix (rows=true, cols=pred):")
    print(cm)
    print("\nClassification report:")
    print(classification_report(yte, pred, digits=3))

    # 2) 随机标签实验：如果这时 AUC 还很高，就说明有严重问题
    print("\n[INFO] Running RANDOM LABEL experiment ...")
    ytr_shuffled = np.random.permutation(ytr)
    xgb_rand = build_xgb(spw)
    xgb_rand.fit(Xtr, ytr_shuffled)
    prob_rand = xgb_rand.predict_proba(Xte)[:, 1]

    roc_rand = roc_auc_score(yte, prob_rand)
    pr_rand = average_precision_score(yte, prob_rand)

    print("\n=== RANDOM LABEL MODEL METRICS ===")
    print(f"ROC-AUC        : {roc_rand:.4f}")
    print(f"PR-AUC (Buggy) : {pr_rand:.4f}")
    print("（正常情况下应该接近 0.5 左右，如果还是 0.9+ 就说明存在泄漏或实现问题）")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
# szz_classic_label.py
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from pydriller import Repository
from pydriller.git import Git

# ------------ 配置（按需修改） ------------
REPO_DIR = (Path(__file__).resolve().parent /
            ".." / "repos" / "jenkins").resolve()
RAW_XLSX = (Path(__file__).resolve().parent / ".." / "data" /
            "complete_jenkins_dataset.xlsx").resolve()
LABELS_CSV = (Path(__file__).resolve().parent /
              "labels_szz.csv").resolve()          # 输出：纯标签
FEATURES_CSV = (Path(__file__).resolve().parent /
                "features_szz.csv").resolve()      # 输出：特征+标签

# 仅保留这些后缀（减少噪声）
CODE_EXTS = {".java", ".groovy", ".kt", ".xml", ".gradle", ".properties"}

# 排除路径关键字
EXCLUDE_PATH_PATTERNS = [
    "/test/", "\\test\\",
    "/docs/", "\\docs\\",
    "/doc/", "\\doc\\",
    "/resources/", "\\resources\\",
]

# bugfix 识别（非捕获组），并尽量过滤 false positives
BUGFIX_RE = re.compile(
    r"(?:fix(?:e[sd])?\b|bug(?:s)?\b|jenkins-\d+\b|npe\b|null\s*pointer|"
    r"regression\b|crash\b|defect\b|issue-\d+)",
    re.IGNORECASE,
)
REVERT_RE = re.compile(r"\brevert\b", re.IGNORECASE)
FORMAT_RE = re.compile(
    r"\bformat|style|checkstyle|spotless|whitespace\b", re.IGNORECASE)


def is_code_file(path: str) -> bool:
    """根据后缀和路径模式判断是否为需要考虑的源码文件"""
    if not path:
        return False
    lp = path.lower()
    if any(s in lp for s in EXCLUDE_PATH_PATTERNS):
        return False
    return any(lp.endswith(ext) for ext in CODE_EXTS)


def normalize_path(p: str) -> str:
    if p is None:
        return None
    return p.replace("\\", "/")


def mine_bug_inducing_pairs(repo_dir: Path, since=None, to=None, interested_files=None):
    """
    使用 PyDriller 的 Git.get_commits_last_modified_lines 实现 SZZ。
    返回集合 {(bug_inducing_commit_hash, file_path_norm), ...}
    """
    repo_dir = Path(repo_dir)
    gr = Git(str(repo_dir))
    inducing_pairs = set()

    print("[INFO] Scanning commits to find bug-fix commits and deleted lines...")

    repo_kwargs = {
        "path_to_repo": str(repo_dir),
        "order": "date",
        "only_no_merge": True,
    }
    if since is not None:
        repo_kwargs["since"] = since
    if to is not None:
        repo_kwargs["to"] = to

    bugfix_commits = 0
    commits_with_deleted = 0

    try:
        for commit in Repository(**repo_kwargs).traverse_commits():
            msg = commit.msg or ""
            if not BUGFIX_RE.search(msg):
                continue
            if REVERT_RE.search(msg) or FORMAT_RE.search(msg):
                continue

            bugfix_commits += 1
            # 使用 PyDriller 内置的 SZZ
            szz_result = gr.get_commits_last_modified_lines(commit)
            if not szz_result:
                continue

            has_deleted = False

            for file_path, bug_commits in szz_result.items():
                if not bug_commits:
                    continue

                file_norm = normalize_path(file_path)
                if not file_norm:
                    continue
                if not is_code_file(file_norm):
                    continue
                if interested_files is not None and file_norm not in interested_files:
                    # 只保留 Excel 数据集中出现过的文件，可以大幅减少样本数量
                    continue

                has_deleted = True
                for bc in bug_commits:
                    inducing_pairs.add((bc, file_norm))

            if has_deleted:
                commits_with_deleted += 1
    finally:
        # 释放底层资源（尤其是 Windows 上的文件句柄）
        gr.clear()

    print(
        f"[DEBUG] bugfix_commits={bugfix_commits}, "
        f"commits_with_deleted={commits_with_deleted}, "
        f"pairs_count={len(inducing_pairs)}"
    )
    return inducing_pairs


def main():
    if not REPO_DIR.exists():
        print(f"[ERR] Repo dir not found: {REPO_DIR}")
        sys.exit(1)
    if not RAW_XLSX.exists():
        print(f"[ERR] Raw Excel not found: {RAW_XLSX}")
        sys.exit(1)

    raw = pd.read_excel(RAW_XLSX)

    # 预处理 Excel 路径，统一斜杠
    raw["file_path_norm"] = (
        raw["file_path"]
        .astype(str)
        .str.replace("\\\\", "/", regex=True)
        .str.replace("\\", "/", regex=False)
    )

    # 只对 Excel 中出现过的文件做 SZZ，可大幅加速
    interested_files = set(raw["file_path_norm"].dropna().unique())

    # 根据数据集时间范围，收缩需要遍历的 commit 窗口（前后各留一点 buffer）
    if "date" in raw.columns:
        dates = pd.to_datetime(raw["date"], errors="coerce", utc=True)
        min_date = dates.min()
        max_date = dates.max()
        if pd.notna(min_date) and pd.notna(max_date):
            since = (min_date - pd.Timedelta(days=90)).to_pydatetime()
            to = (max_date + pd.Timedelta(days=7)).to_pydatetime()
        else:
            since = to = None
    else:
        since = to = None

    inducing_pairs = mine_bug_inducing_pairs(
        REPO_DIR,
        since=since,
        to=to,
        interested_files=interested_files,
    )
    print(
        f"[INFO] Found {len(inducing_pairs)} bug-inducing (commit,file) pairs")

    if inducing_pairs:
        lab = pd.DataFrame(list(inducing_pairs), columns=[
                           "commit_hash", "file_path_norm"])
        lab["is_buggy"] = 1
    else:
        # 防止 merge 时报错，给一个空框架
        lab = pd.DataFrame(
            columns=["commit_hash", "file_path_norm", "is_buggy"])

    lab.to_csv(LABELS_CSV, index=False)
    print(f"[INFO] Saved labels to: {LABELS_CSV}")

    # --- 合并标签到 Excel，并添加一些演化/历史特征 ---
    df = raw.copy()
    df = df.merge(lab, on=["commit_hash", "file_path_norm"], how="left")
    df["is_buggy"] = df["is_buggy"].fillna(0).astype(int)

    # 时间 & 基础数值
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
    for c in ["added_lines", "deleted_lines", "nloc", "complexity", "token_count", "commit_msg_length"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "commit_msg_length" not in df.columns and "commit_msg" in df.columns:
        df["commit_msg_length"] = df["commit_msg"].astype(str).str.len()

    # 作者频次、路径深度、后缀（小 OHE）
    if "author" in df.columns:
        df["author_freq"] = df["author"].map(
            df["author"].value_counts()).astype(float)
    else:
        df["author_freq"] = 0.0

    df["path_depth"] = df["file_path_norm"].astype(
        str).str.count(r"/").fillna(0) + 1

    if "file_extension" in df.columns:
        ext = df["file_extension"].astype(str).str.lower()
    else:
        ext = pd.Series("", index=df.index)

    for e in ext.value_counts().head(12).index:
        df[f"ext_{e}"] = (ext == e).astype(int)

    # —— 历史/演化特征：last-K ——#
    df = df.sort_values(["file_path_norm", "date"]).reset_index(drop=True)

    def add_lastk(g, ks=(3, 5, 10)):
        for k in ks:
            g[f"last{k}_added_sum"] = g["added_lines"].shift(
                1).rolling(k, min_periods=1).sum()
            g[f"last{k}_deleted_sum"] = g["deleted_lines"].shift(
                1).rolling(k, min_periods=1).sum()
            g[f"last{k}_commits"] = (~g["commit_hash"].shift(
                1).isna()).rolling(k, min_periods=1).sum()
        # 历史缺陷率
        g["hist_bug_rate"] = g["is_buggy"].shift(
            1).rolling(50, min_periods=5).mean()
        return g

    df = df.groupby("file_path_norm", group_keys=False).apply(
        add_lastk).fillna(0)

    out = df.copy()
    out.to_csv(FEATURES_CSV, index=False)
    print(f"[INFO] Saved features+labels to: {FEATURES_CSV}")


if __name__ == "__main__":
    main()

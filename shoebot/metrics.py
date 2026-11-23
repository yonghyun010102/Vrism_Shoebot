"""Recall@10, 쿼리별 JSONL, run.log 기록.

Recall@10 = (1/N) Σ 1[g_i ∈ R_i^10]  (1차년도와 같은 정의)
"""
import glob
import hashlib
import json
import os
import platform
import time

import numpy as np

from . import config


def code_hash() -> str:
    """소스(shoebot/, exp_*/ 의 .py·.sh, run_all_eval.sh, run_supp_eval.sh)의 sha256 앞 16자리."""
    h = hashlib.sha256()
    files = sorted(glob.glob(os.path.join(config.ROOT, "shoebot", "*.py"))
                   + glob.glob(os.path.join(config.ROOT, "exp_*", "*.py"))
                   + glob.glob(os.path.join(config.ROOT, "exp_*", "*.sh"))
                   + [os.path.join(config.ROOT, "run_all_eval.sh"), os.path.join(config.ROOT, "run_supp_eval.sh")])
    for f in files:
        if os.path.exists(f) and "__pycache__" not in f:
            h.update(os.path.relpath(f, config.ROOT).encode())
            h.update(open(f, "rb").read())
    return h.hexdigest()[:16]


def gpu_name() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "cpu"


def recall_at_k(records, k=10) -> float:
    if not records:
        return 0.0
    return sum(1 for r in records if r["gold_id"] in r["top10_ids"][:k] or
               (isinstance(r["gold_id"], list) and set(r["gold_id"]) & set(r["top10_ids"][:k])))\
        / len(records)


KS = (1, 5, 10, 50)        # 계획서: Recall@K, K=50까지 (1차 후보 단계 확인)
MRR_KS = (1, 5, 10)        # 계획서: MRR@K, K = 1(즉시 클릭)·5(한 화면)·10(짧은 탐색). MRR@1 = R@1


def gold_ranks(S, gold):
    """S [Nq, Nd] 점수 행렬, gold[i] = 정답 열 번호(int) 또는 정답 열 번호 집합 → 1부터 시작하는 순위 [Nq].
    순위는 np.argsort(-S, kind="stable") 의 위치(기존 Top-10 계산과 같은 순서). 정답이 여럿이면 가장 앞선 것."""
    order = np.argsort(-S, axis=1, kind="stable")
    pos = np.empty_like(order)
    pos[np.arange(order.shape[0])[:, None], order] = np.arange(order.shape[1])[None, :]
    out = np.empty(S.shape[0], dtype=np.int64)
    for i, g in enumerate(gold):
        out[i] = (min(pos[i, j] for j in g) if isinstance(g, (set, list, tuple)) else pos[i, g]) + 1
    return out, order


def rank_metrics(ranks):
    """ranks: 1부터 시작하는 정답 순위 → {R@1, R@5, R@10, R@50, MRR@1, MRR@5, MRR@10}."""
    r = np.asarray(ranks, dtype=np.float64)
    out = {f"R@{k}": float((r <= k).mean()) for k in KS}
    out.update({f"MRR@{k}": float(np.where(r <= k, 1.0 / r, 0.0).mean()) for k in MRR_KS})
    return out


def fmt_rank(m):
    return " ".join(f"{k}={v:.4f}" for k, v in m.items())


def write_jsonl(path, records):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class RunLog:
    def __init__(self, out_dir: str, name: str):
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, f"{name}.run.log")
        self.f = open(self.path, "w", encoding="utf-8")
        self.log(f"start_time: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
        self.log(f"code_hash: {code_hash()}")
        self.log(f"host: {platform.node()}  gpu: {gpu_name()}  slurm_job: {os.environ.get('SLURM_JOB_ID', '-')}")

    def log(self, msg: str):
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()

    def close(self):
        self.log(f"end_time: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
        self.f.close()

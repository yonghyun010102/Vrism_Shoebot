"""Recall@10, 쿼리별 JSONL, run.log 기록.

Recall@10 = (1/N) Σ 1[g_i ∈ R_i^10]  (1차년도와 같은 정의)
"""
import glob
import hashlib
import json
import os
import platform
import time

from . import config


def code_hash() -> str:
    """소스(shoebot/, exp_*/ 의 .py·.sh, run_all_eval.sh)의 sha256 앞 16자리."""
    h = hashlib.sha256()
    files = sorted(glob.glob(os.path.join(config.ROOT, "shoebot", "*.py"))
                   + glob.glob(os.path.join(config.ROOT, "exp_*", "*.py"))
                   + glob.glob(os.path.join(config.ROOT, "exp_*", "*.sh"))
                   + [os.path.join(config.ROOT, "run_all_eval.sh")])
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

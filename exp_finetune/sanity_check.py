"""학습 직후 확인: make_encoder("8B+lora:<어댑터>") 로 불러지고, (1) 학습 직후 PEFT 모델(병합 전)과 같은 임베딩을 내고
(2) 기본 8B 와는 다른 임베딩을 내는지. 입력은 train.py 가 저장한 고정 8개 (질의 4 + 상품 이미지 4), 하나씩 인코딩.

  CUDA_VISIBLE_DEVICES=6 HF_HUB_OFFLINE=1 python exp_finetune/sanity_check.py checkpoints/ft1
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shoebot import config  # noqa: E402
from shoebot.encoder import _load_image, make_encoder  # noqa: E402
from shoebot.metrics import RunLog  # noqa: E402


def embed_all(enc, inputs):
    out = []
    for x in inputs:
        item = {"instruction": config.DOC_INSTRUCTION}
        if x.get("q_text"):
            item["text"] = x["q_text"]
        img = x.get("q_image") or x.get("d_image")
        if img:
            item["image"] = _load_image(os.path.join(config.ROOT, img))
        out.append(enc.model.process([item]).float().cpu().numpy())
    return np.concatenate(out)


def main():
    ad = sys.argv[1]
    name = os.path.basename(os.path.normpath(ad))
    rl = RunLog(os.path.join(config.ROOT, "logs", "supp", "ft"), f"sanity_{name}")
    inputs = json.load(open(os.path.join(ad, "sanity_inputs.json")))["inputs"]
    ref = np.load(os.path.join(ad, "sanity_emb.npy"))
    ft = make_encoder(f"8B+lora:{ad}")
    rl.log(f"loaded: {ft.describe()}")
    e_ft = embed_all(ft, inputs)
    del ft
    import torch
    torch.cuda.empty_cache()
    base = make_encoder("8B")
    e_base = embed_all(base, inputs)
    c_ref = (e_ft * ref).sum(1)
    c_base = (e_ft * e_base).sum(1)
    rl.log(f"cos(make_encoder 병합 모델, 학습 직후 PEFT 모델) per input: {np.round(c_ref, 4).tolist()} (min {c_ref.min():.4f})")
    rl.log(f"cos(make_encoder 병합 모델, 기본 8B)          per input: {np.round(c_base, 4).tolist()} (mean {c_base.mean():.4f})")
    n = len(inputs) // 2
    for tag, E in (("base", e_base), ("ft", e_ft)):
        S = E[:n] @ E[n:].T
        rl.log(f"{tag}: 질의→자기 상품 cos {np.round(np.diag(S), 4).tolist()}, 다른 상품 평균 {S[~np.eye(n, dtype=bool)].mean():.4f}")
    ok = bool(c_ref.min() > 0.99 and c_base.mean() < 0.999)
    rl.log(f"SANITY {'OK' if ok else 'FAIL'}: loads via make_encoder, matches train-time model, differs from base")
    rl.close()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

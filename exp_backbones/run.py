"""Y1 백본 비교 + FT 인코더 평가: 이미지 모드 원문 검색 (구조화 없음, M1·M2 없음, 하이퍼파라미터 없음 → val 불필요).

A (FashionGen 운동화 219): 질의 219개 (data/fashiongen/test/meta.json 의 query) ↔ 상품 사진 219장
   (data/fashiongen/test/images/<product_id>.png). T2I = 질의 → 사진, I2T = 사진 → 질의, 정답 = 같은 번호.
B (Flickr30K Entities test): 질의 876개 (data/flickr_pref_entities/test/queries.jsonl, 정답 = gold_id 사진) ↔
   test 후보 풀 1,000장 (사진 전체, data/flickr30k_entities/test/images/<filename>, 순서는 exp_b run.py load 와 같음).
   I2T 는 질의가 하나 이상 있는 사진 637장 → 질의 876개, 정답 = 그 사진에서 나온 질의들 (가장 앞선 것의 순위).
점수 = cos(질의 텍스트 임베딩, 사진 임베딩). 순위·지표 = shoebot.metrics.gold_ranks / rank_metrics.

인코더 (행 이름 bb_<태그>_img):
  fashionclip            FashionCLIP (영문 CLIP 텍스트 인코더, 77토큰에서 자름; 질의는 한국어 원문 그대로)
  2B, 8B                 Qwen3-VL-Embedding 이미지 모드 (8B = 계획서 행 img_base)
  8B+lora:checkpoints/ft1  FT-1 (img_ft1),  8B+lora:checkpoints/ft2  FT-2 (img_ft2)
결과: results/supp/backbones/{exp_a,exp_b}_bb_<태그>_img.{metrics.json, t2i.jsonl, i2t.jsonl} + run.log

  CUDA_VISIBLE_DEVICES=4 HF_HUB_OFFLINE=1 python exp_backbones/run.py --encoder 8B [--dataset A|B|both]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shoebot import config  # noqa: E402
from shoebot.encoder import make_encoder  # noqa: E402
from shoebot.metrics import RunLog, fmt_rank, gold_ranks, rank_metrics, write_jsonl  # noqa: E402

PLAN_ROW = {"8B": "img_base", "8B+lora:checkpoints/ft1": "img_ft1", "8B+lora:checkpoints/ft2": "img_ft2"}


def enc_tag(name):
    if "+lora:" in name:
        b, p = name.split("+lora:", 1)
        return f"{b}_{os.path.basename(os.path.normpath(p))}"
    return name


def load_a():
    d = os.path.join(config.DATA, "fashiongen", "test")
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    return {"qids": [m["query_id"] for m in meta], "queries": [m["query"] for m in meta],
            "doc_ids": [m["product_id"] for m in meta],
            "images": [os.path.join(d, "images", m["product_id"] + ".png") for m in meta],
            "gold_t2i": list(range(len(meta))), "i2t_docs": list(range(len(meta))),
            "gold_i2t": list(range(len(meta)))}


def load_b():
    meta = json.load(open(os.path.join(config.DATA, "flickr30k_entities", "test", "meta.json")))
    st = json.load(open(os.path.join(config.DATA, "flickr_pref_entities", "test", "stats.json")))
    assert st["n_images"] == len(meta), "test 후보 풀은 1,000장 전체 (exp_b run.py load 와 같음)"
    qs = [json.loads(l) for l in open(os.path.join(config.DATA, "flickr_pref_entities", "test", "queries.jsonl"))]
    pool = [m["image_id"] for m in meta]
    pos = {iid: k for k, iid in enumerate(pool)}
    gold = [pos[q["gold_id"]] for q in qs]
    docs = sorted(set(gold))
    return {"qids": [q["query_id"] for q in qs], "queries": [q["query"] for q in qs], "doc_ids": pool,
            "images": [os.path.join(config.DATA, "flickr30k_entities", "test", "images", m["filename"]) for m in meta],
            "gold_t2i": gold, "i2t_docs": docs,
            "gold_i2t": [{j for j, g in enumerate(gold) if g == k} for k in docs]}


def run(ds_name, D, enc, enc_name, out, log):
    tag = enc_tag(enc_name)
    name = f"{'exp_a' if ds_name == 'A' else 'exp_b'}_bb_{tag}_img"
    missing = [p for p in D["images"] if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"{ds_name}: 사진 {len(missing)}장 없음 (예: {missing[0]})")
    pre = "bb_a_test" if ds_name == "A" else "bb_b_test"
    Q = enc.encode(D["queries"], cache_name=f"{pre}_q")
    I = enc.encode_images(D["images"], keys=[os.path.relpath(p, config.ROOT) for p in D["images"]],
                          cache_name=f"{pre}_img")
    S = Q @ I.T                                   # [Nq, Ndoc]
    rt, ot = gold_ranks(S, D["gold_t2i"])
    Si = S[:, D["i2t_docs"]].T                    # [N_I2T 사진, Nq]
    ri, oi = gold_ranks(Si, D["gold_i2t"])
    t2i = [{"query_id": D["qids"][i], "direction": "T2I", "query": D["queries"][i],
            "gold_id": D["doc_ids"][D["gold_t2i"][i]], "gold_rank": int(rt[i]), "hit": int(rt[i] <= 10),
            "top10_ids": [D["doc_ids"][j] for j in ot[i, :10]], "top50_ids": [D["doc_ids"][j] for j in ot[i, :50]]}
           for i in range(len(rt))]
    i2t = [{"query_id": "I_" + D["doc_ids"][k], "direction": "I2T",
            "gold_id": sorted(D["qids"][j] for j in (g if isinstance(g, set) else {g})),
            "gold_rank": int(ri[n]), "hit": int(ri[n] <= 10),
            "top10_ids": [D["qids"][j] for j in oi[n, :10]], "top50_ids": [D["qids"][j] for j in oi[n, :50]]}
           for n, (k, g) in enumerate(zip(D["i2t_docs"], D["gold_i2t"]))]
    mt, mi = rank_metrics(rt), rank_metrics(ri)
    met = {"name": name, "dataset": ds_name, "encoder_name": enc_name, "encoder": enc.describe(),
           "plan_row": PLAN_ROW.get(enc_name, f"bb_{tag}_img"), "mode": "image (raw query text ↔ image, no structuring)",
           "N_T2I": len(t2i), "N_I2T": len(i2t), "pool": len(D["doc_ids"]),
           "T2I_R@10": mt["R@10"], "I2T_R@10": mi["R@10"], "mean_R@10": (mt["R@10"] + mi["R@10"]) / 2,
           "T2I": mt, "I2T": mi}
    write_jsonl(os.path.join(out, f"{name}.t2i.jsonl"), t2i)
    write_jsonl(os.path.join(out, f"{name}.i2t.jsonl"), i2t)
    json.dump(met, open(os.path.join(out, f"{name}.metrics.json"), "w"), indent=1, ensure_ascii=False)
    log(f"RESULT {name}: T2I={mt['R@10']:.4f} I2T={mi['R@10']:.4f} mean={met['mean_R@10']:.4f} "
        f"(N_T2I={len(t2i)}, N_I2T={len(i2t)}, pool={len(D['doc_ids'])})")
    log(f"  RANK {name} T2I: {fmt_rank(mt)}")
    log(f"  RANK {name} I2T: {fmt_rank(mi)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--dataset", default="both", choices=["A", "B", "both"])
    ap.add_argument("--out", default=os.path.join(config.RESULTS, "supp", "backbones"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rl = RunLog(a.out, f"bb_{enc_tag(a.encoder)}_img")
    enc = make_encoder(a.encoder)
    rl.log(f"encoder: {enc.describe()} | instruction={config.DOC_INSTRUCTION!r} (Qwen3-VL) | mode=image raw retrieval")
    if a.dataset in ("A", "both"):
        run("A", load_a(), enc, a.encoder, a.out, rl.log)
    if a.dataset in ("B", "both"):
        run("B", load_b(), enc, a.encoder, a.out, rl.log)
    rl.close()


if __name__ == "__main__":
    main()

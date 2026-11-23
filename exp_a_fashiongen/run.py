"""실험 A: FashionGen 운동화 219개, 질의 → 상품 Top-10 (T2I) / 상품 → 질의 Top-10 (I2T). M3 없음.

입력: 1차년도 한국어 합성 질의 219개 (data/fashiongen/test/meta.json). 후보: 같은 상품 219개.
상품 레코드 = M2 (Sonnet 5.5, 상품 사진 + 카테고리·성별·영문 설명 → 핏·착용감 / 기능·용도 / 스타일·외형).
  첫 필드 "브랜드·가격" = "브랜드, 제품명, MSRP×USD_KRW 원" (코드가 상품 정보에서 채움, 관측값, 텍스트 cos 비교).
질의 = M1 (Haiku 5.5, 4필드 구조화).
점수 = schema4.weighted_scores: 필드별 cos 를 w_f = p_f^α · c_f 로 가중 평균.
  c_f: 관측 필드(브랜드·가격, 스타일·외형) 1, M2 추정 필드(핏·착용감, 기능·용도) γ.
α, γ, λ 는 val 317개(FashionGen validation 의 운동화 외 신발, 질의는 make_val_queries.py)에서 평균 R@10 최대로 선택.
I2T 는 같은 점수 행렬의 전치.

행:
 s1_raw_unstruct    : 원문 질의 ↔ M2 상품 레코드 전체 텍스트
 s2_struct_uniform  : 4필드 질의 ↔ 4필드 상품, 균등 가중 (α=0, γ=1)
 s3_struct_weighted : 4필드 + 가중 (α, γ 는 val 에서 선택)
 s4_hybrid          : λ·(원문 ↔ 레코드 전체) + (1-λ)·s3 점수 (λ 는 val 에서 선택)  ← 최종

  python exp_a_fashiongen/run.py [--offline] [--out DIR] [--encoder 8B|2B|kalm|8B+lora:<경로>]
모든 행에 R@1·5·10·50, MRR@1·5·10 (shoebot.metrics.rank_metrics)을 같이 기록한다. R@10 은 기존과 같은 계산.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shoebot import config, schema4  # noqa: E402
from shoebot.encoder import encode_records, make_encoder  # noqa: E402
from shoebot.m1_struct4 import StructQueryParser  # noqa: E402
from shoebot.m2_struct4 import Struct4Augmenter  # noqa: E402
from shoebot.metrics import RunLog, fmt_rank, gold_ranks, rank_metrics, write_jsonl  # noqa: E402

OBSERVED = {"브랜드·가격", "스타일·외형"}  # FashionGen: 브랜드·제품명·가격은 상품 정보, 외형은 사진


def info_str(category, gender, desc):
    return f"카테고리: {category}\n성별: {gender}\n설명(영문): {desc}"


def krw(usd):
    return int(round(float(usd) * config.USD_KRW, -3))


def load(split):
    d = os.path.join(config.DATA, "fashiongen", split)
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    for m in meta:
        m["info"] = info_str(m["category"], m["gender"], m["description"])
        m["price_krw"] = krw(m["msrpUSD"])
        m["brand_name"] = f"{m['brand']}, {m['name']}"
        m["image_path"] = os.path.join(d, "images", m["product_id"] + ".png")
    return meta


LAMBDA_CANDIDATES = [0.25, 0.5, 0.75]


def featurize(meta, enc, offline, split):
    recs = Struct4Augmenter(offline=offline).products([open(m["image_path"], "rb").read() for m in meta],
                                                       [m["info"] for m in meta], [m["price_krw"] for m in meta],
                                                       [m["brand_name"] for m in meta])
    qf = [p["fields"] for p in StructQueryParser(offline=offline).parse_many([m["query"] for m in meta])]
    d_emb, d_mask = encode_records(enc, recs, cache_name=f"a_{split}_items")
    q_emb, q_mask = encode_records(enc, qf, cache_name=f"a_{split}_q")
    raw_q = enc.encode([m["query"] for m in meta], cache_name=f"a_{split}_rawq")
    d_full = enc.encode([schema4.record_text(r) for r in recs], cache_name=f"a_{split}_itemfull")
    price = (np.array([schema4.query_price_range(f) for f in qf]), np.array([r["price_krw"] for r in recs], dtype=float))
    return dict(recs=recs, qf=qf, d_emb=d_emb, d_mask=d_mask, q_emb=q_emb, q_mask=q_mask, raw_q=raw_q, d_full=d_full,
                price=price)


def score(F, row, alpha=None, gamma=1.0, lam=0.0):
    full = F["raw_q"] @ F["d_full"].T
    if row == "s1_raw_unstruct":
        return full
    fs = schema4.weighted_scores(F["q_emb"], F["q_mask"], F["d_emb"], F["d_mask"], schema4.weights(alpha, gamma, OBSERVED),
                                 price=F["price"])
    return lam * full + (1 - lam) * fs if lam else fs


def evaluate(S, full=False):
    n = len(S)
    rt, ot = gold_ranks(S, range(n))
    ri, oi = gold_ranks(S.T, range(n))
    t2i, i2t = ot[:, :10], oi[:, :10]
    out = (t2i, i2t, np.array([i in t2i[i] for i in range(n)]), np.array([j in i2t[j] for j in range(n)]))
    return out + (rt, ri, ot[:, :50], oi[:, :50]) if full else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--out", default=os.path.join(config.RESULTS, "exp_a"))
    ap.add_argument("--encoder", default="8B")
    a = ap.parse_args()
    schema4.configure(brand=True)
    os.makedirs(a.out, exist_ok=True)
    tag = "exp_a" if a.encoder == "8B" else "exp_a_" + os.path.basename(os.path.normpath(a.encoder.replace("+lora:", "_")))
    rl = RunLog(a.out, f"{tag}_all")
    log = rl.log
    enc = make_encoder(a.encoder)
    log(f"encoder: {enc.describe()} | M1={config.LLM_FAST} | M2={config.VLM} | fields={schema4.FIELDS} | USD_KRW={config.USD_KRW}")
    log(f"field prior p_f = {dict(zip(schema4.FIELDS, np.round(schema4.prior(), 4).tolist()))}")

    val, test = load("val"), load("test")
    Fv = featurize(val, enc, a.offline, "val")
    res = {}
    _, _, ht, hi = evaluate(score(Fv, "s1_raw_unstruct", None))
    log(f"VAL s1_raw_unstruct: T2I={ht.mean():.4f} I2T={hi.mean():.4f}")
    for al in schema4.ALPHA_CANDIDATES:
        for g in schema4.GAMMA_CANDIDATES:
            _, _, ht, hi = evaluate(score(Fv, "s3", al, g, 0.0))
            res[(al, g)] = (ht.mean() + hi.mean()) / 2
            log(f"VAL alpha={al} gamma={g}: T2I={ht.mean():.4f} I2T={hi.mean():.4f} mean={res[(al, g)]:.4f}")
    alpha, gamma = max(res, key=lambda x: (res[x], -x[0], -x[1]))
    w = schema4.weights(alpha, gamma, OBSERVED)
    log(f"VAL selected alpha={alpha} gamma={gamma} → weights {dict(zip(schema4.FIELDS, np.round(w / w.sum(), 4).tolist()))}")
    lres = {}
    for lam in LAMBDA_CANDIDATES:
        _, _, ht, hi = evaluate(score(Fv, "s4", alpha, gamma, lam))
        lres[lam] = (ht.mean() + hi.mean()) / 2
        log(f"VAL hybrid lambda={lam}: T2I={ht.mean():.4f} I2T={hi.mean():.4f} mean={lres[lam]:.4f}")
    lam_sel = max(LAMBDA_CANDIDATES, key=lambda x: (lres[x], -x))
    log(f"VAL selected lambda={lam_sel}")
    json.dump({"encoder": a.encoder, "alpha": alpha, "gamma": gamma, "lambda": lam_sel,
               "val": {f"{k[0]},{k[1]}": float(v) for k, v in res.items()},
               "val_lambda": {str(k): float(v) for k, v in lres.items()}},
              open(os.path.join(a.out, f"{tag}_selected.json"), "w"), indent=1)

    Ft = featurize(test, enc, a.offline, "test")
    ids = [m["product_id"] for m in test]
    for row, al, g, lm in [("s1_raw_unstruct", None, None, None),
                           ("s2_struct_uniform", 0.0, 1.0, 0.0), ("s3_struct_weighted", alpha, gamma, 0.0),
                           ("s4_hybrid", alpha, gamma, lam_sel)]:
        name = f"{tag}_{row}"
        t2i, i2t, ht, hi, rkt, rki, t50, i50 = evaluate(score(Ft, row, al, g, lm or 0.0), full=True)
        rt = [{"query_id": m["query_id"], "direction": "T2I", "query": m["query"], "query_fields": Ft["qf"][i],
               "top10_ids": [ids[j] for j in t2i[i]], "gold_id": m["product_id"], "hit": int(ht[i]),
               "gold_rank": int(rkt[i]), "top50_ids": [ids[j] for j in t50[i]]}
              for i, m in enumerate(test)]
        ri = [{"query_id": "I" + m["query_id"], "direction": "I2T", "query": f"item:{m['product_id']}",
               "top10_ids": [test[j]["query_id"] for j in i2t[i]], "gold_id": m["query_id"], "hit": int(hi[i]),
               "gold_rank": int(rki[i]), "top50_ids": [test[j]["query_id"] for j in i50[i]]}
              for i, m in enumerate(test)]
        write_jsonl(os.path.join(a.out, f"{name}.t2i.jsonl"), rt)
        write_jsonl(os.path.join(a.out, f"{name}.i2t.jsonl"), ri)
        met = {"name": name, "encoder": enc.describe(), "row": row, "alpha": al, "gamma": g, "lambda": lm,
               "weights": None if al is None else dict(zip(schema4.FIELDS, schema4.weights(al, g, OBSERVED).tolist())),
               "N": len(test), "T2I_R@10": float(ht.mean()), "I2T_R@10": float(hi.mean()),
               "mean_R@10": float((ht.mean() + hi.mean()) / 2), "offline": a.offline,
               "T2I": rank_metrics(rkt), "I2T": rank_metrics(rki)}
        json.dump(met, open(os.path.join(a.out, f"{name}.metrics.json"), "w"), indent=1, ensure_ascii=False)
        log(f"RESULT {name}: T2I={met['T2I_R@10']:.4f} I2T={met['I2T_R@10']:.4f} mean={met['mean_R@10']:.4f}")
        log(f"  RANK {name} T2I: {fmt_rank(met['T2I'])}")
        log(f"  RANK {name} I2T: {fmt_rank(met['I2T'])}")
    json.dump([{"product_id": m["product_id"], **r} for m, r in zip(test, Ft["recs"])],
              open(os.path.join(a.out, f"{tag}_test_records.json"), "w"), ensure_ascii=False, indent=1)
    rl.close()


if __name__ == "__main__":
    main()

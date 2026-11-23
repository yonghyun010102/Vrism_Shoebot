"""실험 B: Flickr30K Entities test 1,000장, 사진 기반 선호 질의 → Top-10 사진 (T2I, 주 지표). M3 없음.

DB: 사진의 clothing 엔티티마다 4필드 상품 레코드 (build_queries.py 1단계, M2 Sonnet 5.5).
질의: M1 (Haiku 5.5) 4필드 구조화 + 예산 범위. 점수(질의, 옷) = schema4.weighted_scores,
사진 점수 = 그 사진 옷들의 최고 점수. 옷 레코드가 없는 사진은 맨 뒤.
T2I: 질의 → 1,000장 중 Top-10, 정답 = 질의를 만든 사진.
I2T: 질의가 있는 사진 → 질의 전체 중 Top-10, 정답 = 그 사진에서 나온 질의들 (하나라도 있으면 hit).
가격: 상품 판매가(숫자)와 질의 예산 범위를 숫자로 비교 (schema4.price_sim).
가중치: w_f = p_f^α · c_f. 상품 레코드는 스타일·외형만 사진 관측, 나머지(가격·핏·기능)는 M2 추정 → c_f = γ.
α·γ·λ 는 val(300장, 질의 268개)에서 T2I 최대로 선택.
시간: 질의별 [M1 API(캐시에 저장된 최초 실측)] → 필드·원문 인코딩 → 점수 계산·정렬 (현장 실측).
T2I 지표는 시간을 잰 온라인 경로(질의 1개씩 인코딩)의 Top-10으로 계산한다. I2T는 일괄 계산.

행: e0_raw_unstruct (원문 ↔ 레코드 전체 텍스트), e1_struct_uniform (α=0, γ=1),
    e2_struct_weighted (α, γ: val 선택), e3_hybrid (λ·e0 + (1-λ)·e2, λ: val 선택)  ← 최종

  python exp_b_flickr_entities/run.py [--offline] [--out DIR] [--encoder 8B|2B|kalm|8B+lora:<경로>]
모든 행에 R@1·5·10·50, MRR@1·5·10 을 같이 기록한다 (T2I 는 온라인 경로 순위, I2T 는 일괄 계산). R@10 은 기존과 같은 계산.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shoebot import config, schema4  # noqa: E402
from shoebot.encoder import encode_records, make_encoder  # noqa: E402
from shoebot.m1_struct4 import StructQueryParser  # noqa: E402
from shoebot.metrics import RunLog, fmt_rank, gold_ranks, rank_metrics, write_jsonl  # noqa: E402

OBSERVED = {"스타일·외형"}
LAMBDA_CANDIDATES = [0.25, 0.5, 0.75]
QDIR = os.path.join(config.DATA, "flickr_pref_entities")


def load(split):
    d = os.path.join(QDIR, split)
    items = json.load(open(os.path.join(d, "items.json")))
    qs = [json.loads(l) for l in open(os.path.join(d, "queries.jsonl"))]
    meta = json.load(open(os.path.join(config.DATA, "flickr30k_entities", split, "meta.json")))
    st = json.load(open(os.path.join(d, "stats.json")))
    if st["n_images"] != len(meta):  # val: 무작위 부분 집합이 후보 풀
        import random
        meta = sorted(random.Random(0).sample(meta, st["n_images"]), key=lambda m: m["image_id"])
    return [m["image_id"] for m in meta], items, qs


class Split:
    def __init__(self, split, enc, offline):
        self.pool, self.items, self.qs = load(split)
        self.pos = {iid: k for k, iid in enumerate(self.pool)}
        self.item_img = np.array([self.pos[it["image_id"]] for it in self.items])
        self.d_emb, self.d_mask = encode_records(enc, [it["record"] for it in self.items], cache_name=f"b_{split}_items")
        self.d_full = enc.encode([schema4.record_text(it["record"]) for it in self.items], cache_name=f"b_{split}_itemfull")
        self.parser = StructQueryParser(offline=offline)
        self.parsed = self.parser.parse_many([q["query"] for q in self.qs])
        self.q_emb, self.q_mask = encode_records(enc, [p["fields"] for p in self.parsed], cache_name=f"b_{split}_q")
        self.raw_q = enc.encode([q["query"] for q in self.qs], cache_name=f"b_{split}_rawq")
        self.d_price = np.array([it["record"].get("price_krw") or np.nan for it in self.items], dtype=float)
        self.q_rng = np.array([schema4.query_price_range(p["fields"]) for p in self.parsed])

    def image_scores(self, S_items):
        """[Nq, Nitems] → [Nq, Npool] (사진 내 옷 최고 점수, 옷 없는 사진 = -inf)."""
        out = np.full((S_items.shape[0], len(self.pool)), -np.inf, dtype=np.float32)
        for j in range(S_items.shape[1]):
            k = self.item_img[j]
            np.maximum(out[:, k], S_items[:, j], out=out[:, k])
        return out

    def item_scores(self, row, alpha=None, gamma=1.0, lam=0.0, q_emb=None, q_mask=None, raw=None, q_rng=None):
        r = self.raw_q if raw is None else raw
        full = r @ self.d_full.T
        if row == "e0_raw_unstruct":
            return full
        qe = self.q_emb if q_emb is None else q_emb
        qm = self.q_mask if q_mask is None else q_mask
        qr = self.q_rng if q_rng is None else q_rng
        fs = schema4.weighted_scores(qe, qm, self.d_emb, self.d_mask, schema4.weights(alpha, gamma, OBSERVED),
                                     price=(qr, self.d_price))
        return lam * full + (1 - lam) * fs if lam else fs

    def evaluate(self, row, alpha=None, gamma=1.0, lam=0.0, full=False):
        Simg = self.image_scores(self.item_scores(row, alpha, gamma, lam))
        t2i = np.argsort(-Simg, axis=1, kind="stable")[:, :10]
        gold = np.array([self.pos[q["gold_id"]] for q in self.qs])
        ht = np.array([gold[i] in t2i[i] for i in range(len(self.qs))])
        imgs = sorted(set(gold.tolist()))
        i2t = {k: np.argsort(-Simg[:, k], kind="stable")[:10] for k in imgs}
        hi = np.array([any(gold[j] == k for j in i2t[k]) for k in imgs])
        if full:
            rki, _ = gold_ranks(Simg[:, imgs].T, [{j for j in range(len(gold)) if gold[j] == k} for k in imgs])
            return t2i, i2t, ht, hi, imgs, rki
        return t2i, i2t, ht, hi, imgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--out", default=os.path.join(config.RESULTS, "exp_b"))
    ap.add_argument("--encoder", default="8B")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tag = "exp_b" if a.encoder == "8B" else "exp_b_" + os.path.basename(os.path.normpath(a.encoder.replace("+lora:", "_")))
    rl = RunLog(a.out, f"{tag}_all")
    log = rl.log
    enc = make_encoder(a.encoder)
    log(f"encoder: {enc.describe()} | M1={config.LLM_FAST} | fields={schema4.FIELDS}")

    V = Split("val", enc, a.offline)
    res = {}
    _, _, ht, hi, _ = V.evaluate("e0_raw_unstruct")
    log(f"VAL e0_raw_unstruct: T2I={ht.mean():.4f} I2T={hi.mean():.4f} (N={len(ht)}, pool={len(V.pool)})")
    for al in schema4.ALPHA_CANDIDATES:
        for g in schema4.GAMMA_CANDIDATES:
            _, _, ht, hi, _ = V.evaluate("e2", al, g)
            res[(al, g)] = (float(ht.mean()), float(hi.mean()))
            log(f"VAL alpha={al} gamma={g}: T2I={ht.mean():.4f} I2T={hi.mean():.4f}")
    alpha, gamma = max(res, key=lambda x: (res[x][0], res[x][1], -x[0], -x[1]))  # 주 지표 T2I로 선택
    log(f"VAL selected alpha={alpha} gamma={gamma}")
    lres = {}
    for lam in LAMBDA_CANDIDATES:
        _, _, ht, hi, _ = V.evaluate("e3", alpha, gamma, lam)
        lres[lam] = (float(ht.mean()), float(hi.mean()))
        log(f"VAL hybrid lambda={lam}: T2I={ht.mean():.4f} I2T={hi.mean():.4f}")
    lam_sel = max(LAMBDA_CANDIDATES, key=lambda x: (lres[x][0], lres[x][1], -x))
    log(f"VAL selected lambda={lam_sel}")
    json.dump({"encoder": a.encoder, "alpha": alpha, "gamma": gamma, "lambda": lam_sel,
               "val": {f"{k[0]},{k[1]}": v for k, v in res.items()}, "val_lambda": {str(k): v for k, v in lres.items()}},
              open(os.path.join(a.out, f"{tag}_selected.json"), "w"), indent=1)

    T = Split("test", enc, a.offline)
    enc.encode_timed(["워밍업"])
    for row, al, g, lm in [("e0_raw_unstruct", None, None, 0.0), ("e1_struct_uniform", 0.0, 1.0, 0.0),
                           ("e2_struct_weighted", alpha, gamma, 0.0), ("e3_hybrid", alpha, gamma, lam_sel)]:
        name = f"{tag}_{row}"
        t2i, i2t, ht, hi, imgs, rki = T.evaluate(row, al, g, lm, full=True)
        recs = []
        for i, q in enumerate(T.qs):  # 질의 1개씩 온라인 경로로 다시 계산해 시간 측정 (인코딩 수치 차이로 일괄 계산과 순위가 조금 다를 수 있음)
            bd = {}
            if row == "e0_raw_unstruct":
                e, bd["encode"] = enc.encode_timed([q["query"]])
                t0 = time.perf_counter()
                s = T.image_scores(T.item_scores(row, al, raw=e))
            else:
                p = T.parsed[i]
                bd["m1_api"] = p["latency_sec"]
                texts = [schema4.field_text(f, p["fields"][f]) for f in schema4.FIELDS if p["fields"][f]]
                if lm:
                    texts = texts + [q["query"]]  # 하이브리드: 원문도 같은 호출에서 인코딩
                e, bd["encode"] = enc.encode_timed(texts)
                raw = e[-1:] if lm else None
                fe = e[:-1] if lm else e
                qe = np.zeros((1, len(schema4.FIELDS), e.shape[1]), dtype="float32")
                qm = np.array([[bool(p["fields"][f]) for f in schema4.FIELDS]])
                qe[0, qm[0]] = fe
                t0 = time.perf_counter()
                s = T.image_scores(T.item_scores(row, al, g, lm, q_emb=qe, q_mask=qm, q_rng=T.q_rng[i:i + 1],
                                                 raw=raw if lm else np.zeros((1, e.shape[1]), dtype="float32")))
            order = np.argsort(-s[0], kind="stable")
            top = order[:10]
            bd["search"] = time.perf_counter() - t0
            gold_k = T.pos[q["gold_id"]]
            g_rank = int(np.nonzero(order == gold_k)[0][0]) + 1
            recs.append({"query_id": q["query_id"], "query": q["query"], "category": q["category"],
                         "query_fields": None if row == "e0_raw_unstruct" else T.parsed[i]["fields"],
                         "top10_ids": [T.pool[k] for k in top], "gold_id": q["gold_id"], "hit": int(gold_k in top),
                         "batch_hit": int(ht[i]), "online_top10_same": bool(list(top) == list(t2i[i])),
                         "gold_rank": g_rank, "top50_ids": [T.pool[k] for k in order[:50]],
                         "latency_sec": sum(bd.values()), "latency_breakdown": bd})
        i2t_recs = [{"query_id": "I_" + T.pool[k], "top10_ids": [T.qs[j]["query_id"] for j in i2t[k]],
                     "gold_id": [q["query_id"] for q in T.qs if q["gold_id"] == T.pool[k]], "hit": int(h),
                     "gold_rank": int(r)}
                    for k, h, r in zip(imgs, hi, rki)]
        shoes = [r["hit"] for r in recs if r["category"] == "shoes"]
        t2i_r = float(np.mean([r["hit"] for r in recs]))
        met = {"name": name, "encoder": enc.describe(), "row": row, "alpha": al, "gamma": g, "lambda": lm or None,
               "weights": None if al is None else dict(zip(schema4.FIELDS, schema4.weights(al, g, OBSERVED).tolist())),
               "N_T2I": len(recs), "N_I2T": len(i2t_recs), "pool": len(T.pool),
               "T2I_R@10": t2i_r, "T2I_R@10_batch": float(ht.mean()), "I2T_R@10": float(hi.mean()),
               "mean_R@10": float((t2i_r + hi.mean()) / 2),
               "shoes_N": len(shoes), "shoes_T2I_R@10": float(np.mean(shoes)) if shoes else None,
               "mean_retrieval_time_sec": float(np.mean([r["latency_sec"] for r in recs])),
               "max_retrieval_time_sec": float(np.max([r["latency_sec"] for r in recs])),
               "mean_time_breakdown_sec": {k: float(np.mean([r["latency_breakdown"].get(k, 0) for r in recs]))
                                           for k in sorted({k for r in recs for k in r["latency_breakdown"]})},
               "online_matches_batch": all(r["online_top10_same"] for r in recs), "offline": a.offline,
               "api_time_note": "m1_api = 최초 호출 실측값(캐시 저장)",
               "T2I": rank_metrics([r["gold_rank"] for r in recs]), "I2T": rank_metrics(rki)}
        write_jsonl(os.path.join(a.out, f"{name}.t2i.jsonl"), recs)
        write_jsonl(os.path.join(a.out, f"{name}.i2t.jsonl"), i2t_recs)
        json.dump(met, open(os.path.join(a.out, f"{name}.metrics.json"), "w"), indent=1, ensure_ascii=False)
        log(f"RESULT {name}: T2I={met['T2I_R@10']:.4f} I2T={met['I2T_R@10']:.4f} mean={met['mean_R@10']:.4f} "
            f"shoes={met['shoes_T2I_R@10']} time={met['mean_retrieval_time_sec']:.3f}s online==batch {met['online_matches_batch']}")
        log(f"  RANK {name} T2I: {fmt_rank(met['T2I'])}")
        log(f"  RANK {name} I2T: {fmt_rank(met['I2T'])}")
    rl.close()


if __name__ == "__main__":
    main()

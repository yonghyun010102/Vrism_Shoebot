"""B-P 개인화 평가: B 질의 + 합성 이력 (data/flickr_pref_entities/{split}/history.jsonl). 후보 풀·정답은 B와 같다.

행 (test, 질의 876개 / 사진 1,000장):
  bp_e0_raw_unstruct : 원문 질의 ↔ 상품 레코드 전체 텍스트 (B e0, 참고)
  bp_p0_e3           : B e3 그대로 (이력 없음). α·γ·λ 는 exp_b run.py 와 같은 후보·같은 동점 처리로 val에서 다시 고른다.
  bp_p1_e3_pref      : e3 상품 점수 + μ·cos(8B(pref_text), 8B(레코드 전체 텍스트)), 상품 단위로 더한 뒤 사진 점수(사진 내 최고).
                       pref_text = Haiku 5.5 가 이력·프로필 텍스트를 4필드로 파싱한 결과 (pref_parse.py).
                       이력이 없는 질의(판정 탈락)는 +0 (= p0). μ ∈ {0.1, 0.25, 0.5}: val T2I R@10 최대, 동점이면 작은 μ.
  bp_bb_8B_img       : 원문 질의 → 사진 전체 (Qwen3-VL-Embedding-8B 이미지 모드, 참고. 구조화 없음)
지표: T2I R@1·5·10·50, MRR@1·5·10 — 일괄(batch) 계산 (질의를 한꺼번에 인코딩. B run.py 의 온라인 경로와 조금 다를 수 있음).
      I2T 는 B run.py 와 같은 방식 (질의가 있는 사진 → 질의 전체, 정답 = 그 사진에서 나온 질의들).
Personalization score (계획서 Y2, CLIP 대신 Qwen3-VL-Embedding-8B 이미지 모드):
  이력 상품 5개의 옷 영역(items.json boxes 의 합집합)을 잘라 임베딩 → p_u = 평균의 L2 정규화.
  행의 Top-10 사진마다 그 사진 DB 옷 영역들과 p_u 의 최대 cos, DB 옷이 없는 사진은 빼고 평균 → 이력 있는 질의 평균.
모든 LLM 호출은 캐시 재생 (--offline 이면 캐시 미스 시 오류). 임베딩은 data/cache/emb/ 에 캐시.

  CUDA_VISIBLE_DEVICES=4 HF_HUB_OFFLINE=1 python exp_bp_personal/run.py [--offline] [--out results/supp/bp]
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from shoebot import config, schema4  # noqa: E402
from shoebot.encoder import make_encoder  # noqa: E402
from shoebot.metrics import RunLog, fmt_rank, gold_ranks, rank_metrics, write_jsonl  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from pref_parse import PrefParser  # noqa: E402

_spec = importlib.util.spec_from_file_location("exp_b_run", os.path.join(ROOT, "exp_b_flickr_entities", "run.py"))
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

MU_CANDIDATES = [0.1, 0.25, 0.5]
QDIR = os.path.join(config.DATA, "flickr_pref_entities")
IMG_DIR = os.path.join(config.DATA, "flickr30k_entities")


def crop_union(path, boxes):
    """옷 박스들의 합집합 영역 (여백·테두리 없음)."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    W, H = im.size
    x0, y0 = max(0, min(b[0] for b in boxes)), max(0, min(b[1] for b in boxes))
    x1, y1 = min(W, max(b[2] for b in boxes)), min(H, max(b[3] for b in boxes))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return im
    return im.crop((x0, y0, x1, y1))


def filenames(split):
    return {m["image_id"]: m["filename"] for m in json.load(open(os.path.join(IMG_DIR, split, "meta.json")))}


def item_crop_emb(enc, split, items):
    """DB 옷 영역 임베딩 [N_items, D] (items.json 순서)."""
    fn = filenames(split)
    keys = [f"{split}/{it['item_id']}/{json.dumps(it['boxes'])}" for it in items]
    imgs = [crop_union(os.path.join(IMG_DIR, split, "images", fn[it["image_id"]]), it["boxes"]) for it in items]
    return enc.encode_images(imgs, keys, cache_name=f"bp_{split}_itemcrops")


class Personal:
    """한 분할의 이력·선호·p_u."""

    def __init__(self, split, S, enc, crops, offline):
        self.split = split
        hist = {h["query_id"]: h for h in map(json.loads, open(os.path.join(QDIR, split, "history.jsonl")))}
        self.hist = [hist.get(q["query_id"]) for q in S.qs]
        self.has = np.array([h is not None and h["status"] == "ok" for h in self.hist])
        ok = [h for h, m in zip(self.hist, self.has) if m]
        self.parser = PrefParser(offline=offline)
        parsed = self.parser.parse_many(ok)
        self.pref = [None] * len(S.qs)
        for i, p in zip(np.nonzero(self.has)[0], parsed):
            self.pref[i] = p
        self.has_pref = np.array([p is not None and bool(p["pref_text"]) for p in self.pref])
        idx = np.nonzero(self.has_pref)[0]
        D = S.d_full.shape[1]
        self.pref_emb = np.zeros((len(S.qs), D), dtype="float32")
        if len(idx):
            self.pref_emb[idx] = enc.encode([self.pref[i]["pref_text"] for i in idx], cache_name=f"bp_{split}_pref")
        self.pref_sim = self.pref_emb @ S.d_full.T  # [Nq, Nitems], 선호 없는 질의는 0
        # p_u: 이력 상품(다른 분할 DB) 옷 영역 임베딩 평균
        other = "val" if split == "test" else "test"
        E_hist, pos_hist = crops[other]
        self.p_u = np.zeros((len(S.qs), E_hist.shape[1]), dtype="float32")
        for i in np.nonzero(self.has)[0]:
            v = E_hist[[pos_hist[h["item_id"]] for h in self.hist[i]["history"]]].mean(0)
            self.p_u[i] = v / np.linalg.norm(v)
        E_db, _ = crops[split]
        self.cos_db = self.p_u @ E_db.T  # [Nq, Nitems] p_u ↔ 이 분할 DB 옷
        self.photo_items = [[] for _ in S.pool]
        for j, k in enumerate(S.item_img):
            self.photo_items[k].append(j)

    def pers_scores(self, order):
        """order [Nq, ≥10] 사진 순위 → 질의별 점수(이력 없거나 유효 사진 없으면 None), 질의별 유효 사진 수."""
        out, n = [], []
        for i in range(order.shape[0]):
            if not self.has[i]:
                out.append(None), n.append(0)
                continue
            vals = [float(self.cos_db[i, self.photo_items[k]].max()) for k in order[i, :10] if self.photo_items[k]]
            out.append(float(np.mean(vals)) if vals else None)
            n.append(len(vals))
        return out, n


def evaluate(S, Simg):
    """T2I·I2T 일괄 순위. exp_b run.py Split.evaluate 와 같은 순서(np.argsort(-S, stable))."""
    gold = np.array([S.pos[q["gold_id"]] for q in S.qs])
    rk, order = gold_ranks(Simg, gold)
    imgs = sorted(set(gold.tolist()))
    rki, order_i = gold_ranks(Simg[:, imgs].T, [{j for j in range(len(gold)) if gold[j] == k} for k in imgs])
    return rk, order, imgs, rki, order_i


def summarize(S, P, Simg):
    rk, order, imgs, rki, order_i = evaluate(S, Simg)
    ps, n = P.pers_scores(order)
    valid = [x for x in ps if x is not None]
    return {"rk": rk, "order": order, "imgs": imgs, "rki": rki, "order_i": order_i, "pers": ps, "pers_n": n,
            "T2I_R@10": float((rk <= 10).mean()), "I2T_R@10": float((rki <= 10).mean()),
            "pers_score": float(np.mean(valid)) if valid else None, "pers_N": len(valid)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--out", default=os.path.join(config.RESULTS, "supp", "bp"))
    a = ap.parse_args()
    rl = RunLog(a.out, "bp_all")
    log = rl.log
    enc = make_encoder("8B")
    log(f"encoder: {enc.describe()} | M1={config.LLM_FAST} | pref_parse={config.LLM_FAST} | fields={schema4.FIELDS}")
    log("scoring: batch (질의 일괄 인코딩). T2I/I2T 모두 일괄 계산. offline=" + str(a.offline))

    # α·γ·λ: exp_b run.py main() 과 같은 후보·같은 선택 규칙 (val, T2I 우선, 동점 → I2T → 작은 α·γ / 작은 λ)
    V = B.Split("val", enc, a.offline)
    res = {}
    for al in schema4.ALPHA_CANDIDATES:
        for g in schema4.GAMMA_CANDIDATES:
            _, _, ht, hi, _ = V.evaluate("e2", al, g)
            res[(al, g)] = (float(ht.mean()), float(hi.mean()))
            log(f"VAL alpha={al} gamma={g}: T2I={ht.mean():.4f} I2T={hi.mean():.4f}")
    alpha, gamma = max(res, key=lambda x: (res[x][0], res[x][1], -x[0], -x[1]))
    log(f"VAL selected alpha={alpha} gamma={gamma}")
    lres = {}
    for lam in B.LAMBDA_CANDIDATES:
        _, _, ht, hi, _ = V.evaluate("e3", alpha, gamma, lam)
        lres[lam] = (float(ht.mean()), float(hi.mean()))
        log(f"VAL hybrid lambda={lam}: T2I={ht.mean():.4f} I2T={hi.mean():.4f}")
    lam = max(B.LAMBDA_CANDIDATES, key=lambda x: (lres[x][0], lres[x][1], -x))
    log(f"VAL selected lambda={lam}")

    T = B.Split("test", enc, a.offline)
    crops = {}
    for sp, S in (("val", V), ("test", T)):
        crops[sp] = (item_crop_emb(enc, sp, S.items), {it["item_id"]: j for j, it in enumerate(S.items)})
    log(f"item crop embeddings: val {crops['val'][0].shape}, test {crops['test'][0].shape}")
    PV = Personal("val", V, enc, crops, a.offline)
    PT = Personal("test", T, enc, crops, a.offline)
    for sp, P in (("val", PV), ("test", PT)):
        log(f"HISTORY {sp}: queries={len(P.has)} with_history={int(P.has.sum())} missing={int((~P.has).sum())} "
            f"nonempty_pref={int(P.has_pref.sum())}")

    # μ: val T2I R@10 (동점 → 작은 μ)
    e3v = V.item_scores("e3", alpha, gamma, lam)
    p0v = summarize(V, PV, V.image_scores(e3v))
    _, _, ht, _, _ = V.evaluate("e3", alpha, gamma, lam)
    assert abs(p0v["T2I_R@10"] - float(ht.mean())) < 1e-12, "p0 != exp_b e3 (val)"
    log(f"VAL p0 (e3): T2I={p0v['T2I_R@10']:.4f} I2T={p0v['I2T_R@10']:.4f} pers={p0v['pers_score']:.4f}")
    mres = {}
    for mu in MU_CANDIDATES:
        r = summarize(V, PV, V.image_scores(e3v + mu * PV.pref_sim))
        mres[mu] = (r["T2I_R@10"], r["I2T_R@10"], r["pers_score"])
        log(f"VAL p1 mu={mu}: T2I={r['T2I_R@10']:.4f} I2T={r['I2T_R@10']:.4f} pers={r['pers_score']:.4f} "
            f"| T2I {fmt_rank(rank_metrics(r['rk']))}")
    mu = max(MU_CANDIDATES, key=lambda x: (mres[x][0], -x))
    log(f"VAL selected mu={mu} (T2I R@10 기준, 동점이면 작은 μ)")
    json.dump({"alpha": alpha, "gamma": gamma, "lambda": lam, "mu": mu,
               "val_alpha_gamma": {f"{k[0]},{k[1]}": v for k, v in res.items()},
               "val_lambda": {str(k): v for k, v in lres.items()},
               "val_p0": [p0v["T2I_R@10"], p0v["I2T_R@10"], p0v["pers_score"]],
               "val_mu": {str(k): v for k, v in mres.items()}, "val_mu_columns": ["T2I_R@10", "I2T_R@10", "pers_score"]},
              open(os.path.join(a.out, "bp_selected.json"), "w"), indent=1)

    # 백본 8B 이미지 모드: 원문 질의 → 사진 1,000장
    fn = filenames("test")
    photo = enc.encode_images([os.path.join(IMG_DIR, "test", "images", fn[i]) for i in T.pool], [f"test/{i}" for i in T.pool],
                              cache_name="bp_test_photos")
    e3t = T.item_scores("e3", alpha, gamma, lam)
    rows = [("bp_e0_raw_unstruct", T.image_scores(T.item_scores("e0_raw_unstruct")), {}),
            ("bp_p0_e3", T.image_scores(e3t), {"alpha": alpha, "gamma": gamma, "lambda": lam}),
            ("bp_p1_e3_pref", T.image_scores(e3t + mu * PT.pref_sim), {"alpha": alpha, "gamma": gamma, "lambda": lam, "mu": mu}),
            ("bp_bb_8B_img", (T.raw_q @ photo.T).astype(np.float32), {"image_mode": True})]
    for name, Simg, hp in rows:
        r = summarize(T, PT, Simg)
        recs = []
        for i, q in enumerate(T.qs):
            rec = {"query_id": q["query_id"], "query": q["query"], "category": q["category"], "gold_id": q["gold_id"],
                   "gold_rank": int(r["rk"][i]), "hit": int(r["rk"][i] <= 10),
                   "top10_ids": [T.pool[k] for k in r["order"][i, :10]], "top50_ids": [T.pool[k] for k in r["order"][i, :50]],
                   "has_history": bool(PT.has[i]), "personalization_score": r["pers"][i], "pers_n_photos": r["pers_n"][i]}
            if name == "bp_p1_e3_pref":
                rec["pref_text"] = PT.pref[i]["pref_text"] if PT.pref[i] else None
            recs.append(rec)
        i2t = [{"query_id": "I_" + T.pool[k], "top10_ids": [T.qs[j]["query_id"] for j in r["order_i"][n, :10]],
                "gold_id": [q["query_id"] for q in T.qs if q["gold_id"] == T.pool[k]], "hit": int(r["rki"][n] <= 10),
                "gold_rank": int(r["rki"][n])} for n, k in enumerate(r["imgs"])]
        met = {"name": name, "encoder": enc.describe(), **hp, "scoring": "batch",
               "N_T2I": len(recs), "N_I2T": len(i2t), "pool": len(T.pool),
               "T2I_R@10": r["T2I_R@10"], "I2T_R@10": r["I2T_R@10"], "mean_R@10": (r["T2I_R@10"] + r["I2T_R@10"]) / 2,
               "T2I": rank_metrics(r["rk"]), "I2T": rank_metrics(r["rki"]),
               "personalization_score": r["pers_score"], "personalization_N": r["pers_N"],
               "N_with_history": int(PT.has.sum()), "N_nonempty_pref": int(PT.has_pref.sum()),
               "personalization_def": "p_u = 이력 상품 5개 옷 영역(박스 합집합) Qwen3-VL-Embedding-8B 이미지 임베딩 평균(L2 정규화); "
                                      "질의 점수 = Top-10 사진 중 DB 옷이 있는 사진마다 max cos(p_u, 그 사진 옷 영역)의 평균; "
                                      "행 점수 = 이력 있는 질의 평균",
               "offline": a.offline,
               "cache_calls": {"m1_struct4": [T.parser.cache.hits, T.parser.cache.misses],
                               "bp_pref_parse": [PT.parser.cache.hits, PT.parser.cache.misses]}}
        write_jsonl(os.path.join(a.out, f"{name}.t2i.jsonl"), recs)
        write_jsonl(os.path.join(a.out, f"{name}.i2t.jsonl"), i2t)
        json.dump(met, open(os.path.join(a.out, f"{name}.metrics.json"), "w"), indent=1, ensure_ascii=False)
        log(f"RESULT {name}: T2I={met['T2I_R@10']:.4f} I2T={met['I2T_R@10']:.4f} mean={met['mean_R@10']:.4f} "
            f"pers={met['personalization_score']:.4f} (N_pers={met['personalization_N']}/{met['N_with_history']})")
        log(f"  RANK {name} T2I: {fmt_rank(met['T2I'])}")
        log(f"  RANK {name} I2T: {fmt_rank(met['I2T'])}")
    log(f"CACHE m1_struct4 hits/misses: val {V.parser.cache.hits}/{V.parser.cache.misses}, "
        f"test {T.parser.cache.hits}/{T.parser.cache.misses} | bp_pref_parse hits/misses: "
        f"val {PV.parser.cache.hits}/{PV.parser.cache.misses}, test {PT.parser.cache.hits}/{PT.parser.cache.misses}")
    rl.close()


if __name__ == "__main__":
    main()

"""B-MT 멀티턴 평가: 3턴 대화(U1 → A1 → U2 → A2 → U3, A = 코드가 넣은 방해 상품 추천) → 턴마다 Top-K 사진 (T2I).

후보 풀·정답·점수는 실험 B 와 같다 (exp_b_flickr_entities/run.py 의 Split, e3 하이브리드:
λ·cos(원문, 레코드 전체 텍스트) + (1−λ)·가중 4필드 점수). α·γ·λ 는 exp_b 와 같은 코드로 B val 에서 다시 고른다.
행 (턴 t = 1, 2, 3 마다 검색, 최종 턴 = 3):
  mt0  U_t 만 → M1 (Haiku 5.5) → e3 (원문 = U_t)
  mt1  U_1..U_t 이어붙임 → M1 → e3 (원문 = 이어붙인 사용자 턴)
  mt2  U_1, A_1, ..., U_t 이어붙임 (추천 턴 포함) → M1 → e3 (원문 = 이어붙인 전체)
  mt3  필드 메모리 추적기 + Haiku 5.5 → 메모리 4필드 → e3 (원문 = mt1 과 같은 사용자 턴 이어붙임)
  mt4  같은 추적기 + Qwen3-8B 일반 greedy (로컬 HF)
  mt5  같은 추적기 + Qwen3-8B + IHDec (β ∈ {300, 800, 1300} 중 B-MT val 최종 턴 T2I R@10 최대, 같으면 작은 β; decay 0.97)
  mt6  GuideCQR Q_baseline: Haiku 5.5 대화 재작성 질의 1개 → M1 → e3 (원문 = Q_baseline)          (guidecqr.py)
  mt7  GuideCQR 전체 (상품 DB 적응, τ ∈ {4, 5, 6} 은 B-MT val 최종 턴 T2I R@10 으로 선택)     (guidecqr.py)
  ref  원 단일 질의의 e3 (같은 실행, 같은 대화 부분집합) — 상한 참고값
검색은 일괄 인코딩 경로(Split.item_scores)로 계산한다 (exp_b 보고값은 질의 1개씩 온라인 경로라 아주 조금 다를 수 있다).
모든 LLM 호출은 캐시: M1 → data/cache/bmt_m1.jsonl, Haiku 메모리 → bmt_memory_haiku.jsonl (구조화 출력),
GuideCQR 재작성 → bmt_cqr.jsonl, Qwen3-8B → bmt_memory_qwen3_8b.jsonl.

  CUDA_VISIBLE_DEVICES=4 python exp_bmt_multiturn/run.py [--offline] [--out results/supp/bmt]
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shoebot import config, schema4  # noqa: E402
from shoebot.encoder import encode_records, make_encoder  # noqa: E402
from shoebot.llm_cache import LLMCache  # noqa: E402
from shoebot.m1_struct4 import StructQueryParser  # noqa: E402
from shoebot.metrics import RunLog, fmt_rank, gold_ranks, rank_metrics, write_jsonl  # noqa: E402
import tracker as T_  # noqa: E402
import guidecqr as G  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "exp_b_run", os.path.join(os.path.dirname(__file__), "..", "exp_b_flickr_entities", "run.py"))
exp_b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp_b)

BETA_CANDIDATES = [300, 800, 1300]
OFFLINE = [False]
ROWS = {"mt0": "U_t 만 → M1 → e3", "mt1": "U_1..U_t 이어붙임 → M1 → e3", "mt2": "U_1,A_1,..,U_t 이어붙임 → M1 → e3",
        "mt3": "필드 메모리 + Haiku 5.5 → e3", "mt4": "필드 메모리 + Qwen3-8B greedy → e3",
        "mt5": "필드 메모리 + Qwen3-8B + IHDec → e3",
        "mt6": "GuideCQR Q_baseline: Haiku 5.5 가 대화(U_1,A_1..U_t)를 독립 질의 1개로 재작성 → M1 → e3 (원문 = Q_baseline)",
        "mt7": ("GuideCQR 전체 (우리 상품 DB 적응): Q_baseline 1차 검색 상위 50 → 8B cos 재정렬 상위 10 → 상위 4 문서의 "
                "키워드(필드 쉼표 구, m=5) + 예상 답(스타일·외형 필드, 읽기 모델 대신) → FilterScore ≥ τ (공통 τ 하나) → "
                "Q_final = Q_baseline + 키워드 + 예상 답 → 필드 = M1(Q_baseline), 원문 = Q_final → e3"),
        "ref": "원 단일 질의 e3 (상한 참고)"}


def load_dialogs(split, limit=0):
    p = os.path.join(exp_b.QDIR, split, "dialogs.jsonl")
    ds = [json.loads(l) for l in open(p)]
    return ds[:limit] if limit else ds


def user_concat(d, t):
    return " ".join(x["text"] for x in d["turns"][: 2 * t - 1] if x["role"] == "user")


def all_concat(d, t):
    return " ".join(x["text"] for x in d["turns"][: 2 * t - 1])


def select_e3(V, log):
    """exp_b run.py main() 의 val 선택 코드와 같은 순서·같은 기준 (T2I 우선, 동률이면 I2T, 작은 α·γ·λ)."""
    res = {}
    for al in schema4.ALPHA_CANDIDATES:
        for g in schema4.GAMMA_CANDIDATES:
            _, _, ht, hi, _ = V.evaluate("e2", al, g)
            res[(al, g)] = (float(ht.mean()), float(hi.mean()))
            log(f"VAL(B) alpha={al} gamma={g}: T2I={ht.mean():.4f} I2T={hi.mean():.4f}")
    alpha, gamma = max(res, key=lambda x: (res[x][0], res[x][1], -x[0], -x[1]))
    lres = {}
    for lam in exp_b.LAMBDA_CANDIDATES:
        _, _, ht, hi, _ = V.evaluate("e3", alpha, gamma, lam)
        lres[lam] = (float(ht.mean()), float(hi.mean()))
        log(f"VAL(B) hybrid lambda={lam}: T2I={ht.mean():.4f} I2T={hi.mean():.4f}")
    lam = max(exp_b.LAMBDA_CANDIDATES, key=lambda x: (lres[x][0], lres[x][1], -x))
    log(f"VAL(B) selected alpha={alpha} gamma={gamma} lambda={lam}  (exp_b 와 같은 선택 코드)")
    return alpha, gamma, lam


class Scorer:
    def __init__(self, S, split, enc, sel):
        self.S, self.split, self.enc, self.sel = S, split, enc, sel

    def ranks(self, dialogs, fields, raws, tag):
        """fields: [{4필드 + price_range}], raws: [원문] → (gold rank [N], top50 [N][50])."""
        S = self.S
        qe, qm = encode_records(self.enc, fields, cache_name=f"bmt_{self.split}_{tag}_q")
        raw = self.enc.encode(raws, cache_name=f"bmt_{self.split}_{tag}_raw")
        q_rng = np.array([schema4.query_price_range(f) for f in fields]).reshape(-1, 2)
        al, g, lam = self.sel
        Simg = S.image_scores(S.item_scores("e3", al, g, lam, q_emb=qe, q_mask=qm, raw=raw, q_rng=q_rng))
        gold = [S.pos[d["gold_id"]] for d in dialogs]
        r, order = gold_ranks(Simg, gold)
        return r, [[S.pool[k] for k in order[i, :50]] for i in range(len(dialogs))]


def summarize(name, row, dialogs, per_turn, extra, sel, pool, log, out_dir, recs):
    """per_turn: {t: gold ranks}. 최종 턴 = 3."""
    fin = per_turn[3]
    corr = np.array([d["correction"] is not None for d in dialogs])
    met = {"name": name, "row": row, "desc": ROWS[row], "split": "test", "N": len(dialogs), "pool": pool,
           "alpha": sel[0], "gamma": sel[1], "lambda": sel[2],
           "T2I_R@10": rank_metrics(fin)["R@10"], "T2I": rank_metrics(fin),
           "per_turn": {f"t{t}": rank_metrics(per_turn[t]) for t in sorted(per_turn)},
           "per_turn_R@10": [rank_metrics(per_turn[t])["R@10"] for t in sorted(per_turn)],
           "final_R@10_with_correction": rank_metrics(fin[corr])["R@10"] if corr.any() else None,
           "final_R@10_without_correction": rank_metrics(fin[~corr])["R@10"] if (~corr).any() else None,
           "N_with_correction": int(corr.sum()), "offline": OFFLINE[0], **extra}
    json.dump(met, open(os.path.join(out_dir, f"{name}.metrics.json"), "w"), indent=1, ensure_ascii=False)
    write_jsonl(os.path.join(out_dir, f"{name}.dialogs.jsonl"), recs)
    pt = " ".join(f"t{t}={v:.4f}" for t, v in zip(sorted(per_turn), met["per_turn_R@10"]))
    ex = f" activation={extra['ihdec_activation_rate']:.4f} beta={extra['beta']}" if "ihdec_activation_rate" in extra else ""
    log(f"RESULT {name}: final T2I R@10={met['T2I_R@10']:.4f} | per-turn R@10 {pt} | "
        f"corr={met['final_R@10_with_correction']} nocorr={met['final_R@10_without_correction']}{ex}")
    log(f"  RANK {name} T2I(final): {fmt_rank(met['T2I'])}")
    return met


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--out", default=os.path.join(config.RESULTS, "supp", "bmt"))
    ap.add_argument("--limit", type=int, default=0, help="대화 앞 n개만 (스모크 테스트)")
    a = ap.parse_args()
    OFFLINE[0] = a.offline
    os.makedirs(a.out, exist_ok=True)
    rl = RunLog(a.out, "bmt_all")
    log = rl.log
    enc = make_encoder("8B")
    log(f"encoder: {enc.describe()} | M1={config.LLM_FAST} | tracker: Haiku={config.LLM_FAST}, "
        f"Qwen={config.TRACKER_LLM} | offline={a.offline}")

    V = exp_b.Split("val", enc, a.offline)
    sel = select_e3(V, log)
    Tst = exp_b.Split("test", enc, a.offline)
    dl = {"test": load_dialogs("test", a.limit), "val": load_dialogs("val", a.limit)}
    log(f"dialogs: test={len(dl['test'])} (of {len(Tst.qs)} B queries) val={len(dl['val'])} (of {len(V.qs)})")
    sc = {"test": Scorer(Tst, "test", enc, sel), "val": Scorer(V, "val", enc, sel)}
    D = dl["test"]
    results = {}

    # ---- 참고 상한: 원 단일 질의 e3 (같은 대화 부분집합) ----
    Simg = Tst.image_scores(Tst.item_scores("e3", *sel))
    gold_all = [Tst.pos[q["gold_id"]] for q in Tst.qs]
    r_all, order = gold_ranks(Simg, gold_all)
    log(f"ref (B test 전체 {len(Tst.qs)}개, 일괄 경로) e3 T2I R@10={rank_metrics(r_all)['R@10']:.4f}")
    qi = {q["query_id"]: i for i, q in enumerate(Tst.qs)}
    rr = np.array([r_all[qi[d["query_id"]]] for d in D])
    recs = [{"dialog_id": d["dialog_id"], "query_id": d["query_id"], "gold_id": d["gold_id"], "query": d["query"],
             "fields": Tst.parsed[qi[d["query_id"]]]["fields"], "gold_rank": int(rr[k]),
             "top50_ids": [Tst.pool[j] for j in order[qi[d["query_id"]], :50]]} for k, d in enumerate(D)]
    results["ref"] = summarize("bmt_ref", "ref", D, {3: rr}, {}, sel, len(Tst.pool), log, a.out, recs)

    # ---- mt0~mt2: 텍스트 → M1 → e3 ----
    parser = StructQueryParser(offline=a.offline)
    parser.cache = LLMCache("bmt_m1", offline=a.offline)  # 멀티턴 M1 호출은 별도 캐시 파일 (키 형식은 M1 과 같음)
    texts = {"mt0": lambda d, t: d["turns"][2 * t - 2]["text"], "mt1": user_concat, "mt2": all_concat}
    uniq = sorted({fn(d, t) for fn in texts.values() for d in D for t in (1, 2, 3)})
    parsed = dict(zip(uniq, parser.parse_many(uniq)))
    log(f"M1 (bmt_m1) unique texts={len(uniq)} hits={parser.cache.hits} misses={parser.cache.misses}")
    for row, fn in texts.items():
        per_turn, per_rec = {}, [{"dialog_id": d["dialog_id"], "query_id": d["query_id"], "gold_id": d["gold_id"],
                                  "correction": d["correction"], "turns": []} for d in D]
        for t in (1, 2, 3):
            tx = [fn(d, t) for d in D]
            fields = [parsed[x]["fields"] for x in tx]
            r, top = sc["test"].ranks(D, fields, tx, f"{row}_t{t}")
            per_turn[t] = r
            for k in range(len(D)):
                per_rec[k]["turns"].append({"t": t, "input": tx[k], "fields": fields[k], "gold_rank": int(r[k]),
                                            "top50_ids": top[k]})
        results[row] = summarize(f"bmt_{row}", row, D, per_turn, {}, sel, len(Tst.pool), log, a.out, per_rec)

    # ---- 메모리 추적기 행 공통 ----
    def memory_row(row, dialogs, mem, split, extra_fn=None, write=True):
        per_turn, fb_cnt, pf_cnt = {}, 0, 0
        per_rec = [{"dialog_id": d["dialog_id"], "query_id": d["query_id"], "gold_id": d["gold_id"],
                    "correction": d["correction"], "turns": []} for d in dialogs]
        for t in (1, 2, 3):
            fields, raws = [], []
            for d in dialogs:
                m = mem[d["dialog_id"]][t - 1]
                f, fb = T_.memory_fields(m["memory"], user_concat(d, t))
                fb_cnt += fb
                pf_cnt += not m["parse_ok"]
                fields.append(f)
                raws.append(user_concat(d, t))
            tag = f"{row}_t{t}" if split == "test" else f"{row}_t{t}_val"
            r, top = sc[split].ranks(dialogs, fields, raws, tag)
            per_turn[t] = r
            for k, d in enumerate(dialogs):
                m = mem[d["dialog_id"]][t - 1]
                tr = {"t": t, "input": raws[k], "memory": m["memory"], "memory_raw": m["text"], "parse_ok": m["parse_ok"],
                      "fields": fields[k], "gold_rank": int(r[k]), "top50_ids": top[k]}
                if m.get("stats") is not None:
                    tr["gen_stats"] = m["stats"]
                per_rec[k]["turns"].append(tr)
        extra = {"memory_parse_fail": pf_cnt, "memory_empty_fallback": fb_cnt}
        if extra_fn:
            extra.update(extra_fn(dialogs, mem))
        return per_turn, per_rec, extra

    def act_stats(dialogs, mem):
        st = [mem[d["dialog_id"]][t]["stats"] for d in dialogs for t in range(3)]
        steps = sum(s["steps"] for s in st)
        act = sum(s["active_steps"] for s in st)
        per_t = {}
        for t in range(3):
            s_t = [mem[d["dialog_id"]][t]["stats"] for d in dialogs]
            per_t[f"t{t + 1}"] = sum(s["active_steps"] for s in s_t) / max(1, sum(s["steps"] for s in s_t))
        return {"ihdec_activation_rate": act / max(1, steps), "ihdec_activation_rate_per_turn": per_t,
                "ihdec_generations_with_any_activation": sum(s["active_steps"] > 0 for s in st) / max(1, len(st)),
                "ihdec_mean_influence": {r: float(np.mean([s["mean_influence"].get(r, np.nan) for s in st if r in s["mean_influence"]]))
                                         for r in ("sys", "usr", "asst")},
                "truncated_generations": sum(s["truncated"] for s in st)}

    # ---- mt3: Haiku 메모리 ----
    mem3, c3 = T_.run_haiku(D, a.offline, log)
    pt, pr, ex = memory_row("mt3", D, mem3, "test")
    results["mt3"] = summarize("bmt_mt3", "mt3", D, pt, ex, sel, len(Tst.pool), log, a.out, pr)

    # ---- mt4: Qwen3-8B greedy ----
    qt = T_.QwenTracker(a.offline, log)
    mem4 = qt.run(D, None)
    pt, pr, ex = memory_row("mt4", D, mem4, "test",
                            extra_fn=lambda ds, m: {"truncated_generations": sum(m[d["dialog_id"]][t]["stats"]["truncated"]
                                                                                for d in ds for t in range(3))})
    results["mt4"] = summarize("bmt_mt4", "mt4", D, pt, ex, sel, len(Tst.pool), log, a.out, pr)

    # ---- mt5: IHDec, β 는 B-MT val 에서 ----
    Dv = dl["val"]
    vres = {}
    for beta in BETA_CANDIDATES:
        mv = qt.run(Dv, beta)
        pt, _, ex = memory_row("mt5", Dv, mv, "val", extra_fn=act_stats)
        vres[beta] = {"final_R@10": rank_metrics(pt[3])["R@10"], "per_turn_R@10": [rank_metrics(pt[t])["R@10"] for t in (1, 2, 3)],
                      "final": rank_metrics(pt[3]), "activation": ex["ihdec_activation_rate"]}
        log(f"VAL(B-MT) mt5 beta={beta}: final T2I R@10={vres[beta]['final_R@10']:.4f} per-turn "
            f"{' '.join(f'{x:.4f}' for x in vres[beta]['per_turn_R@10'])} activation={ex['ihdec_activation_rate']:.4f} "
            f"(N={len(Dv)})")
    beta_sel = max(BETA_CANDIDATES, key=lambda b: (vres[b]["final_R@10"], -b))
    log(f"VAL(B-MT) selected beta={beta_sel} (최종 턴 T2I R@10 최대, 같으면 작은 β)")
    json.dump({"alpha": sel[0], "gamma": sel[1], "lambda": sel[2], "beta": beta_sel, "N_val": len(Dv),
               "val_beta": {str(k): v for k, v in vres.items()}},
              open(os.path.join(a.out, "bmt_selected.json"), "w"), indent=1, ensure_ascii=False)
    mem5 = qt.run(D, beta_sel)
    pt, pr, ex = memory_row("mt5", D, mem5, "test", extra_fn=act_stats)
    ex["beta"] = beta_sel
    results["mt5"] = summarize("bmt_mt5", "mt5", D, pt, ex, sel, len(Tst.pool), log, a.out, pr)

    # ---- mt6·mt7: GuideCQR (arXiv 2407.12363) — guidecqr.py ----
    cqr = {"val": G.run_cqr(Dv, a.offline, log), "test": G.run_cqr(D, a.offline, log)}
    c6 = [cqr["val"][1], cqr["test"][1]]
    qb_texts = sorted({x["q"] for sp in ("val", "test") for v in cqr[sp][0].values() for x in v})
    qb_parsed = dict(zip(qb_texts, parser.parse_many(qb_texts)))
    log(f"M1 (bmt_m1) on Q_baseline: unique={len(qb_texts)} | bmt_m1 total hits={parser.cache.hits} misses={parser.cache.misses}")

    def cqr_split(split, dialogs, taus):
        """반환: mt6 (턴별 순위, 대화별 기록), mt7 {τ: (턴별 순위, 대화별 기록, 통계)}."""
        Sc, S = sc[split], sc[split].S
        al, g, lam = sel
        cq = cqr[split][0]
        ex = G.Expander(S, enc, split)
        ut = sorted({x["text"] for d in dialogs for x in d["turns"] if x["role"] == "user"})
        E_u = dict(zip(ut, enc.encode(ut, cache_name=f"bmt_{split}_cqr_uturns")))
        r6, rec6 = {}, [{"dialog_id": d["dialog_id"], "query_id": d["query_id"], "gold_id": d["gold_id"],
                         "correction": d["correction"], "turns": []} for d in dialogs]
        r7 = {tau: {} for tau in taus}
        rec7 = {tau: [{"dialog_id": d["dialog_id"], "query_id": d["query_id"], "gold_id": d["gold_id"],
                       "correction": d["correction"], "turns": []} for d in dialogs] for tau in taus}
        st7 = {tau: {"n_kept": {}, "n_kept_keywords": {}, "n_kept_answers": {}, "share_no_expansion": {}} for tau in taus}
        fs_all = []
        gold = [S.pos[d["gold_id"]] for d in dialogs]
        for t in (1, 2, 3):
            qbs = [cq[d["dialog_id"]][t - 1]["q"] for d in dialogs]
            fields = [qb_parsed[q]["fields"] for q in qbs]
            qe, qm = encode_records(enc, fields, cache_name=f"bmt_{split}_mt6_t{t}_q")
            raw_qb = enc.encode(qbs, cache_name=f"bmt_{split}_mt6_t{t}_raw")
            q_rng = np.array([schema4.query_price_range(f) for f in fields]).reshape(-1, 2)
            S_items = S.item_scores("e3", al, g, lam, q_emb=qe, q_mask=qm, raw=raw_qb, q_rng=q_rng)
            r, order = gold_ranks(S.image_scores(S_items), gold)
            r6[t] = r
            for k, d in enumerate(dialogs):
                rec6[k]["turns"].append({"t": t, "q_baseline": qbs[k], "cqr_parse_ok": cq[d["dialog_id"]][t - 1]["ok"],
                                         "fields": fields[k], "gold_rank": int(r[k]),
                                         "top50_ids": [S.pool[j] for j in order[k, :50]]})
            cands = []
            for k, d in enumerate(dialogs):
                top50, rr, cs = ex.candidates(S_items[k], raw_qb[k])
                u = np.stack([E_u[x["text"]] for x in d["turns"][: 2 * t - 1] if x["role"] == "user"])
                ex.filter_scores(cs, u)
                fs_all += [c["filter_score"] for c in cs]
                cands.append((top50, rr, cs))
            for tau in taus:
                outs = [ex.final_query(qbs[k], cands[k][2], tau) for k in range(len(dialogs))]
                raw_f = enc.encode([o[0] for o in outs], cache_name=f"bmt_{split}_mt7_tau{tau}_t{t}_raw")
                r, order = gold_ranks(S.image_scores(S.item_scores("e3", al, g, lam, q_emb=qe, q_mask=qm, raw=raw_f,
                                                                    q_rng=q_rng)), gold)
                r7[tau][t] = r
                s = st7[tau]
                s["n_kept"][f"t{t}"] = float(np.mean([len(o[1]) for o in outs]))
                s["n_kept_keywords"][f"t{t}"] = float(np.mean([o[2] for o in outs]))
                s["n_kept_answers"][f"t{t}"] = float(np.mean([o[3] for o in outs]))
                s["share_no_expansion"][f"t{t}"] = float(np.mean([len(o[1]) == 0 for o in outs]))
                for k in range(len(dialogs)):
                    top50, rr, cs = cands[k]
                    rec7[tau][k]["turns"].append({
                        "t": t, "q_baseline": qbs[k], "q_final": outs[k][0], "kept": outs[k][1],
                        "candidates": [{"kind": c["kind"], "text": c["text"], "item_id": c["item_id"], "doc_rank": c["doc_rank"],
                                        "query_score": round(c["query_score"], 4), "history_score": round(c["history_score"], 4),
                                        "filter_score": round(c["filter_score"], 4)} for c in cs],
                        "first_top50_item_ids": [S.items[j]["item_id"] for j in top50],
                        "rerank_top10_item_ids": [S.items[j]["item_id"] for j in rr],
                        "fields": fields[k], "gold_rank": int(r[k]), "top50_ids": [S.pool[j] for j in order[k, :50]]})
        fs = np.array(fs_all)
        fstats = {"n": int(fs.size), "mean": float(fs.mean()), "p10": float(np.percentile(fs, 10)),
                  "p50": float(np.percentile(fs, 50)), "p90": float(np.percentile(fs, 90))}
        return (r6, rec6), {tau: (r7[tau], rec7[tau], st7[tau]) for tau in taus}, fstats

    (v6, _), v7, vfs = cqr_split("val", Dv, G.TAU_CANDIDATES)
    v6_pt = [rank_metrics(v6[t])["R@10"] for t in (1, 2, 3)]
    log(f"VAL(B-MT) mt6 (참고, 선택 없음): final T2I R@10={v6_pt[2]:.4f} per-turn "
        f"{' '.join(f'{x:.4f}' for x in v6_pt)} (N={len(Dv)})")
    log(f"VAL(B-MT) mt7 FilterScore 분포 (후보 {vfs['n']}개): mean={vfs['mean']:.2f} p10={vfs['p10']:.2f} "
        f"p50={vfs['p50']:.2f} p90={vfs['p90']:.2f}")
    tres = {}
    for tau in G.TAU_CANDIDATES:
        rt, _, st = v7[tau]
        tres[tau] = {"final_R@10": rank_metrics(rt[3])["R@10"], "per_turn_R@10": [rank_metrics(rt[t])["R@10"] for t in (1, 2, 3)],
                     "final": rank_metrics(rt[3]), "n_kept": st["n_kept"], "share_no_expansion": st["share_no_expansion"]}
        log(f"VAL(B-MT) mt7 tau={tau}: final T2I R@10={tres[tau]['final_R@10']:.4f} per-turn "
            f"{' '.join(f'{x:.4f}' for x in tres[tau]['per_turn_R@10'])} kept/turn="
            f"{' '.join(f'{v:.2f}' for v in st['n_kept'].values())} (N={len(Dv)})")
    tau_sel = max(G.TAU_CANDIDATES, key=lambda x: (tres[x]["final_R@10"], -x))
    log(f"VAL(B-MT) selected tau={tau_sel} (최종 턴 T2I R@10 최대, 같으면 작은 τ)")
    json.dump({"tau": tau_sel, "N_val": len(Dv), "val_tau": {str(k): v for k, v in tres.items()},
               "val_mt6": {"final": rank_metrics(v6[3]), "per_turn_R@10": [rank_metrics(v6[t])["R@10"] for t in (1, 2, 3)]},
               "val_filter_score": vfs},
              open(os.path.join(a.out, "bmt_selected_cqr.json"), "w"), indent=1, ensure_ascii=False)
    (p6, rec6), t7, tfs = cqr_split("test", D, [tau_sel])
    n_fb = sum(not x["ok"] for v in cqr["test"][0].values() for x in v)
    results["mt6"] = summarize("bmt_mt6", "mt6", D, p6, {
        "cqr_model": config.LLM_FAST, "cqr_parse_fallback": n_fb,
        "q_baseline_len_chars_mean": float(np.mean([len(x["q"]) for v in cqr["test"][0].values() for x in v]))},
        sel, len(Tst.pool), log, a.out, rec6)
    r7, rec7, st7 = t7[tau_sel]
    results["mt7"] = summarize("bmt_mt7", "mt7", D, r7, {
        "tau": tau_sel, "tau_candidates": G.TAU_CANDIDATES, "kept_stats": st7, "filter_score_stats": tfs,
        "settings": {"first_retrieval_top": G.N_FIRST, "rerank_keep": G.N_RERANK, "keyword_docs_n": G.N_KW_DOCS,
                     "keywords_per_doc_m": G.M_KW, "answer_docs_k": G.K_ANS},
        "adaptations": ["문서 = 옷 상품 레코드(4필드), 1차 검색 = 상품 단위 e3 (필드 M1(Q_baseline), 원문 Q_baseline)",
                        "재정렬 = 8B cos(Q_baseline, 레코드 전체 텍스트)",
                        "키워드 = 가격 뺀 필드의 쉼표 구, cos(8B 구, 8B 레코드 전체) 상위 m (KeyBERT 방식, 새 모델 없음)",
                        "예상 답 = 문서의 스타일·외형 필드 텍스트 (읽기 모델 없음)",
                        "필터 임계값 = 키워드·예상 답 공통 τ 하나 (논문은 2개)",
                        "확장 질의는 원문 유사도(raw) 쪽에만, 필드는 M1(Q_baseline) 그대로"]},
        sel, len(Tst.pool), log, a.out, rec7)
    log(f"  mt7 kept per turn (test, tau={tau_sel}): {json.dumps(st7, ensure_ascii=False)}")

    # ---- 표·캐시 ----
    log("TABLE row | final R@1 R@5 R@10 R@50 MRR@10 | per-turn R@10 t1 t2 t3")
    for row in ["mt0", "mt1", "mt2", "mt3", "mt4", "mt5", "mt6", "mt7", "ref"]:
        m = results[row]
        log(f"TABLE {row} | {m['T2I']['R@1']:.4f} {m['T2I']['R@5']:.4f} {m['T2I']['R@10']:.4f} {m['T2I']['R@50']:.4f} "
            f"{m['T2I']['MRR@10']:.4f} | {' '.join(f'{x:.4f}' for x in m['per_turn_R@10'])}")
    log(f"CACHE bmt_m1 hits={parser.cache.hits} misses={parser.cache.misses} | bmt_memory_haiku hits={c3.hits} "
        f"misses={c3.misses} | bmt_memory_qwen3_8b hits={qt.cache.hits} misses={qt.cache.misses} | "
        f"m1_struct4(원 질의) val hits={V.parser.cache.hits} misses={V.parser.cache.misses} "
        f"test hits={Tst.parser.cache.hits} misses={Tst.parser.cache.misses} | "
        f"bmt_cqr hits={sum(c.hits for c in c6)} misses={sum(c.misses for c in c6)}")
    log(f"HAIKU_CALLS_THIS_RUN {parser.cache.misses + c3.misses + V.parser.cache.misses + Tst.parser.cache.misses + sum(c.misses for c in c6)}")
    qt.free()
    rl.close()


if __name__ == "__main__":
    main()

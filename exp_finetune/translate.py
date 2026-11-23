"""FT 학습 데이터 번역: 로컬 Qwen3.8-27B (vLLM, exp_finetune/serve_local_llm.sh) + 왕복(back-translation) 필터.

단계 (--stage, 기본 all = 순서대로 전부):
  captions  상품 캡션 표본 30,000개(caption_sample.jsonl) EN→KO           캐시 모듈 ft_translate
  back      KO→EN 역번역                                                 캐시 모듈 ft_backtranslate
  dialogs   대화의 human 턴만 한국어 구어체로, 대화 1개 = 호출 1번, JSON {"turns": [...]}  캐시 모듈 ft_translate_dialog
  filter    이미지를 찾은 상품(items.jsonl)만 남기고, cos(EN 원문, EN 역번역) (Qwen3-VL-Embedding-8B 텍스트 모드)
            하위 10% 제거 (고정 규칙) → 출력 파일
모든 호출: shoebot/llm_cache.py LLMCache(backend="local"), model=config.LOCAL_LLM, temperature 0, thinking 끔.
--offline: 캐시 재생만 (서버 불필요). 캐시에 없거나 실패한 호출은 '번역 실패'로 빠진다.

출력: data/fashionrec_ft/captions_ko.jsonl  (필터 통과분만: item_id, description_en, description_ko, back_en, rt_cos, image, category)
      data/fashionrec_ft/dialogs_ko.jsonl   (유효한 대화만: dialogs_en.jsonl 항목 + human_turns_ko)
      data/fashionrec_ft/stats.json, review_30.html, review_captions_30.csv, review_dialogs_30.csv

  VRIZM_LOCAL_URLS=http://127.0.0.1:8011/v1,http://127.0.0.1:8012/v1 VRIZM_LOCAL_CONC=192 \
    python exp_finetune/translate.py --stage captions   (back, dialogs 도 같은 식)
  CUDA_VISIBLE_DEVICES=4 HF_HUB_OFFLINE=1 python exp_finetune/translate.py --stage filter --offline
"""
import argparse
import csv
import html
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shoebot import config  # noqa: E402
from shoebot.llm_cache import LLMCache, extract_json  # noqa: E402

FT = os.path.join(config.DATA, "fashionrec_ft")
DROP_FRAC = 0.10  # 왕복 유사도 하위 10% 제거 (고정 규칙, 조정하지 않음)
HANGUL = re.compile(r"[가-힣]")

SYS_TR = "You are a professional English-to-Korean translator for a Korean online fashion shopping mall."
P_EN2KO = ("Translate the following English product description into natural Korean, written the way a product "
           "description appears on a Korean online shopping mall. Keep every detail (item type, color, material, "
           "shape, parts, fit). Do not add information. Output only the Korean translation.\n\n"
           "English product description:\n{text}")
SYS_BT = "You are a professional Korean-to-English translator."
P_KO2EN = ("Translate the following Korean product description into English. Keep every detail and do not add "
           "information. Output only the English translation.\n\nKorean product description:\n{text}")
SYS_DLG = "You are a professional English-to-Korean translator for a Korean online fashion shopping chat service."
P_DLG = ("Below are a customer's messages from a fashion recommendation chat, in English, as a JSON list "
         "(the assistant's replies are omitted). Translate each message into natural spoken Korean, the way a "
         "Korean shopper would type to a shopping-mall chatbot (polite 해요체). Keep the meaning and every fashion "
         "detail; do not add or drop information. Return only JSON of the form {{\"turns\": [...]}} with exactly "
         "{n} Korean strings, in the same order.\n\nCustomer messages:\n{turns}")


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def run_jobs(cache, jobs, workers):
    """chat 을 병렬로 부르되 실패(서버 오류·빈 응답·offline 캐시 미스)는 None 으로 남긴다. 순서 보존."""
    done = [0]
    t0 = time.time()

    def one(j):
        try:
            r = cache.chat(**j)
        except Exception as e:  # noqa: BLE001
            r = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        done[0] += 1
        if done[0] % 2000 == 0:
            print(f"  {cache.module}: {done[0]}/{len(jobs)} ({time.time() - t0:.0f}s, hits {cache.hits}, "
                  f"misses {cache.misses})", flush=True)
        return r

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, jobs))


def clean(text):
    t = (text or "").strip()
    t = re.sub(r"^```[a-z]*\s*|\s*```$", "", t).strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'“”":
        t = t[1:-1].strip()
    return t


def cap_jobs(items):
    return [dict(model=config.LOCAL_LLM, max_tokens=1024, temperature=0.0, reasoning=False,
                 messages=[{"role": "system", "content": SYS_TR},
                           {"role": "user", "content": P_EN2KO.format(text=it["description_en"])}]) for it in items]


def back_jobs(kos):
    return [dict(model=config.LOCAL_LLM, max_tokens=1024, temperature=0.0, reasoning=False,
                 messages=[{"role": "system", "content": SYS_BT},
                           {"role": "user", "content": P_KO2EN.format(text=k)}]) for k in kos]


def dlg_jobs(dialogs):
    return [dict(model=config.LOCAL_LLM, max_tokens=2048, temperature=0.0, reasoning=False, json_mode=True,
                 messages=[{"role": "system", "content": SYS_DLG},
                           {"role": "user", "content": P_DLG.format(
                               n=len(d["human_turns_en"]),
                               turns=json.dumps(d["human_turns_en"], ensure_ascii=False, indent=1))}])
            for d in dialogs]


def translate_captions(items, offline, workers):
    c = LLMCache("ft_translate", offline=offline, backend="local")
    res = run_jobs(c, cap_jobs(items), workers)
    kos = []
    for r in res:
        t = clean(r.get("text")) if "text" in r else ""
        kos.append(t if HANGUL.search(t) else None)
    print(f"EN→KO: {sum(k is not None for k in kos)}/{len(items)} ok (hits {c.hits}, misses {c.misses}, "
          f"errors {sum('error' in r for r in res)})", flush=True)
    return kos


def back_translate(kos, offline, workers):
    c = LLMCache("ft_backtranslate", offline=offline, backend="local")
    idx = [i for i, k in enumerate(kos) if k]
    res = run_jobs(c, back_jobs([kos[i] for i in idx]), workers)
    back = [None] * len(kos)
    for i, r in zip(idx, res):
        t = clean(r.get("text")) if "text" in r else ""
        back[i] = t or None
    print(f"KO→EN: {sum(b is not None for b in back)}/{len(idx)} ok (hits {c.hits}, misses {c.misses}, "
          f"errors {sum('error' in r for r in res)})", flush=True)
    return back


def translate_dialogs(dialogs, offline, workers):
    c = LLMCache("ft_translate_dialog", offline=offline, backend="local")
    res = run_jobs(c, dlg_jobs(dialogs), workers)
    out, why = [], {"call_failed": 0, "json_invalid": 0, "turn_count": 0, "empty_or_not_korean": 0}
    for d, r in zip(dialogs, res):
        if "text" not in r:
            why["call_failed"] += 1
            out.append(None)
            continue
        try:
            j = extract_json(r["text"])
            turns = j["turns"] if isinstance(j, dict) else None
        except Exception:  # noqa: BLE001
            turns = None
        if not isinstance(turns, list):
            why["json_invalid"] += 1
            out.append(None)
        elif len(turns) != len(d["human_turns_en"]):
            why["turn_count"] += 1
            out.append(None)
        elif not all(isinstance(t, str) and t.strip() and HANGUL.search(t) for t in turns):
            why["empty_or_not_korean"] += 1
            out.append(None)
        else:
            out.append([t.strip() for t in turns])
    print(f"dialogs: {sum(o is not None for o in out)}/{len(dialogs)} valid, dropped {why} "
          f"(hits {c.hits}, misses {c.misses})", flush=True)
    return out, why


def write_review(cap_rows, dlg_rows):
    rng = random.Random(0)
    cs = rng.sample(cap_rows, min(30, len(cap_rows)))
    ds = rng.sample(dlg_rows, min(30, len(dlg_rows)))
    with open(os.path.join(FT, "review_captions_30.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "kept", "rt_cos", "description_en", "description_ko", "back_en", "image"])
        for r in cs:
            w.writerow([r["item_id"], r["kept"], f"{r['rt_cos']:.4f}", r["description_en"], r["description_ko"],
                        r["back_en"], r["image"]])
    with open(os.path.join(FT, "review_dialogs_30.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dialog_id", "turn", "human_en", "human_ko", "partial_image"])
        for d in ds:
            for k, (e, h) in enumerate(zip(d["human_turns_en"], d["human_turns_ko"])):
                w.writerow([d["dialog_id"], k + 1, e, h, d.get("partial_image") or ""])
    esc = html.escape
    img = lambda p: f'<img src="{esc(os.path.relpath(os.path.join(config.ROOT, p), FT))}" width="160">' if p else ""  # noqa: E731
    parts = ["<!doctype html><meta charset='utf-8'><title>FashionRec 번역 검수 30</title>",
             "<style>body{font-family:sans-serif;margin:16px}table{border-collapse:collapse}td,th{border:1px solid #ccc;"
             "padding:6px;vertical-align:top;font-size:13px;max-width:420px}</style>",
             "<h2>상품 캡션 30개 (EN 원문 → KO 번역 → EN 역번역, rt_cos = 왕복 유사도, kept = 필터 통과)</h2><table>",
             "<tr><th>사진</th><th>EN 원문</th><th>KO 번역</th><th>EN 역번역</th><th>rt_cos / kept</th></tr>"]
    for r in cs:
        parts.append(f"<tr><td>{img(r['image'])}<br>{esc(r['item_id'])}</td><td>{esc(r['description_en'])}</td>"
                     f"<td>{esc(r['description_ko'])}</td><td>{esc(r['back_en'])}</td>"
                     f"<td>{r['rt_cos']:.4f}<br>{'통과' if r['kept'] else '제거'}</td></tr>")
    parts.append("</table><h2>대화 30개 (human 턴만 번역)</h2><table>"
                 "<tr><th>부분 코디 사진</th><th>EN</th><th>KO</th></tr>")
    for d in ds:
        en = "<br><br>".join(f"{k + 1}. {esc(t)}" for k, t in enumerate(d["human_turns_en"]))
        ko = "<br><br>".join(f"{k + 1}. {esc(t)}" for k, t in enumerate(d["human_turns_ko"]))
        parts.append(f"<tr><td>{img(d.get('partial_image'))}<br>{esc(d['dialog_id'])}</td><td>{en}</td><td>{ko}</td></tr>")
    parts.append("</table>")
    open(os.path.join(FT, "review_30.html"), "w", encoding="utf-8").write("\n".join(parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "captions", "back", "dialogs", "filter"])
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--workers", type=int, default=config.LOCAL_CONCURRENCY)
    a = ap.parse_args()
    t0 = time.time()
    items = read_jsonl(os.path.join(FT, "caption_sample.jsonl"))
    dialogs = read_jsonl(os.path.join(FT, "dialogs_en.jsonl"))
    print(f"caption sample {len(items)}, dialogs {len(dialogs)}", flush=True)
    st = {"local_llm": config.LOCAL_LLM, "temperature": 0.0, "thinking": False}

    if a.stage in ("all", "captions"):
        translate_captions(items, a.offline, a.workers)
    if a.stage in ("all", "back"):
        back_translate(translate_captions(items, True, a.workers), a.offline, a.workers)
    if a.stage in ("all", "dialogs"):
        translate_dialogs(dialogs, a.offline, a.workers)
    if a.stage not in ("all", "filter"):
        print(f"stage {a.stage} done ({time.time() - t0:.0f}s)")
        return

    # ---- filter: 모두 캐시 재생으로 다시 모은다 ----
    kos = translate_captions(items, True, a.workers)
    back = back_translate(kos, True, a.workers)
    img = {it["item_id"]: it["image"] for it in read_jsonl(os.path.join(FT, "items.jsonl")) if it["in_caption_sample"]}
    for it in items:
        it["image"] = img.get(it["item_id"])
    ok = [i for i in range(len(items)) if kos[i] and back[i] and items[i]["image"]]
    from shoebot.encoder import make_encoder
    enc = make_encoder("8B", batch_size=64)
    print(f"round-trip encoder: {enc.describe()}", flush=True)
    E0 = enc.encode([items[i]["description_en"] for i in ok], cache_name="ft_rt_en_orig")
    E1 = enc.encode([back[i] for i in ok], cache_name="ft_rt_en_back")
    cos = (E0 * E1).sum(1)
    order = np.argsort(cos, kind="stable")
    n_drop = int(round(DROP_FRAC * len(ok)))
    dropped = set(order[:n_drop].tolist())
    thr = float(cos[order[n_drop]]) if n_drop < len(ok) else None
    cap_rows = []
    for k, i in enumerate(ok):
        it = items[i]
        cap_rows.append({"item_id": it["item_id"], "description_en": it["description_en"], "description_ko": kos[i],
                         "back_en": back[i], "rt_cos": float(cos[k]), "kept": k not in dropped,
                         "image": it["image"], "category": it["category"]})
    with open(os.path.join(FT, "captions_ko.jsonl"), "w", encoding="utf-8") as f:
        for r in cap_rows:
            if r["kept"]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    q = [0, 0.01, 0.05, 0.10, 0.25, 0.5, 0.75, 0.9, 1.0]
    st["captions"] = {"sampled": len(items), "with_image": len(img), "ko_ok": sum(k is not None for k in kos),
                      "back_ok": sum(1 for i in range(len(items)) if kos[i] and back[i]),
                      "translated_and_with_image": len(ok), "dropped_bottom_frac": DROP_FRAC, "n_dropped": n_drop,
                      "kept": len(ok) - n_drop, "keep_threshold_cos": thr,
                      "rt_cos_quantiles": {str(x): float(np.quantile(cos, x)) for x in q},
                      "rt_cos_mean": float(cos.mean()),
                      "rt_cos_hist_0.05bins": {f"{lo:.2f}": int(((cos >= lo) & (cos < lo + 0.05)).sum())
                                              for lo in np.arange(0.5, 1.0, 0.05)},
                      "rt_cos_below_0.5": int((cos < 0.5).sum()),
                      "embed": enc.describe()}
    print("round-trip:", json.dumps(st["captions"], indent=1), flush=True)

    dko, why = translate_dialogs(dialogs, True, a.workers)
    dlg_rows = []
    with open(os.path.join(FT, "dialogs_ko.jsonl"), "w", encoding="utf-8") as f:
        for d, t in zip(dialogs, dko):
            if t is None:
                continue
            d = dict(d, human_turns_ko=t)
            dlg_rows.append(d)
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    st["dialogs"] = {"total": len(dialogs), "valid": len(dlg_rows), "dropped": why,
                     "valid_by_shard": {s: sum(d["shard"] == s for d in dlg_rows) for s in ("basic", "personalized")}}
    st["elapsed_filter_sec"] = round(time.time() - t0, 1)
    json.dump(st, open(os.path.join(FT, "stats.json"), "w"), indent=1, ensure_ascii=False)
    write_review(cap_rows, dlg_rows)
    print(json.dumps(st["dialogs"], indent=1))


if __name__ == "__main__":
    main()

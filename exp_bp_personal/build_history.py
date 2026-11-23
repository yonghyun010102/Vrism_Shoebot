"""B-P 개인화 평가셋: B 질의마다 사용자 과거 이력(조회·좋아요·구매) + 프로필을 합성한다.

방식 (arXiv 2608.13947: 실제 내용 + 속성 제약 추출 + LLM 판정 필터 / arXiv 2601.04716: 핵심 필드(목적·상황) 중심 프로필)
 1. 내용(실제): B 질의의 사진 기반 프로필 중 성별·연령대 / 스타일 성향 / 활동·상황 만 준다.
    착장 요약·outfit·질의·정답 상품 레코드는 정답 상품을 묘사하므로 절대 주지 않는다 (누설 방지).
    이력 후보 = 다른 분할 DB의 실제 상품 레코드 (test 질의 → val/items.json, val 질의 → test/items.json).
    이력 상품이 후보 풀(같은 분할의 사진)에 들어가지 않게 하기 위해서다. 질의마다 30개를
    random.Random(sha256(분할, 질의 ID, 시도 번호)) 로 뽑고, 생성기가 그중 정확히 5개를 골라 조회/좋아요/구매를 붙인다.
 2. 제약(추출): 4개 범주(체형, 스타일 취향, 감성 키워드, 상황 컨텍스트) 중 k ~ U{0,1,2} 개를 질의별 seed로 뽑고,
    값은 생성기가 프로필과 어울리게 채운다.
 3. 출력 JSON: 고른 상품 id + 상호작용 종류, 짧은 한국어 이력 텍스트, 짧은 한국어 프로필 텍스트(목적·상황 먼저).
 4. 코드 검사: 정확히 5개의 서로 다른 후보 id, 상호작용 종류, 필수 키, 요청한 속성 범주 = 생성한 속성 범주, 길이.
 5. LLM 판정(로컬 Qwen3.8-27B, json_mode): 프로필과 모순 / 속성 값 어긋남 / 형식 위반 → 하나라도 true면 탈락.
    탈락(코드 검사 포함)하면 다른 후보 30개로 1회 재시도, 그래도 탈락하면 그 질의는 이력 없음(p1은 p0와 같게 처리).
생성·판정 모델: 로컬 Qwen3.8-27B (config.LOCAL_LLM, vLLM), temperature 0, thinking 끔. 캐시: data/cache/bp_build_history.jsonl
검색 결과를 보고 이력을 고르거나 지우지 않는다.

출력: data/flickr_pref_entities/{split}/history.jsonl (질의마다 1줄, status=ok|missing), history_stats.json,
      test 에서는 history_review_30.html (사람 검토용 30개, seed 0, 텍스트만)

  VRIZM_LOCAL_URLS=$(cat logs/vllm/READY) VRIZM_LOCAL_CONC=64 python exp_bp_personal/build_history.py --split test
  python exp_bp_personal/build_history.py --split val [--offline]
"""
import argparse
import collections
import hashlib
import html
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shoebot import config, schema4  # noqa: E402
from shoebot.llm_cache import LLMCache, extract_json  # noqa: E402

QDIR = os.path.join(config.DATA, "flickr_pref_entities")
OTHER = {"test": "val", "val": "test"}
PROFILE_KEYS = ["성별·연령대", "스타일 성향", "활동·상황"]  # 착장 요약은 주지 않는다 (정답 상품 묘사)
N_CAND, N_PICK = 30, 5
TYPES = ("조회", "좋아요", "구매")
ATTR_CATS = {
    "체형": "키·체격·체형 특징 (예: \"키가 크고 마른 편\", \"어깨가 넓은 편\")",
    "스타일 취향": "평소 좋아하는 스타일·색감 (예: \"모노톤 미니멀\", \"밝은 원색 스트리트\")",
    "감성 키워드": "옷에서 원하는 느낌을 나타내는 짧은 키워드 2~3개 (예: \"편안함, 단정함\")",
    "상황 컨텍스트": "옷이 필요한 구체적인 상황 (예: \"주말 야외 공연\", \"여름 휴가 여행\")",
}
MAX_HIST_CHARS, MAX_PROF_CHARS = 600, 300

P_GEN = """당신은 패션 쇼핑앱의 사용자 행동 로그를 합성하는 도우미입니다.
아래 [사용자 프로필]의 사람이 이 앱에서 과거에 남긴 상호작용 이력(조회·좋아요·구매)과 이 사람의 짧은 프로필을 만드세요.

[사용자 프로필 (사실)] {profile}
[추가로 정할 속성] {attr_block}
[후보 상품 {n_cand}개 (앱 DB의 실제 상품)]
{cands}

규칙:
- 후보 중 이 사람이 실제로 보거나 좋아하거나 샀을 법한 상품을 정확히 {n_pick}개 고른다. item_id는 후보 목록의 값을 그대로 쓰고, 같은 상품을 두 번 고르지 않는다.
- 고른 상품마다 상호작용 종류를 하나 붙인다: "조회"(둘러봄), "좋아요"(마음에 들어 저장), "구매"(샀음).
- 프로필의 성별·연령대, 스타일 성향, 활동·상황과 맞지 않는 상품은 고르지 않는다.
- attributes: [추가로 정할 속성]에 있는 항목만, 프로필과 어울리는 값으로 짧게 정한다. 목록에 없는 항목은 만들지 않는다 (없으면 빈 객체 {{}}).
- history_text: 고른 {n_pick}개 상품의 이력을 오래된 것부터 앱 로그처럼 한국어로 쓴다. 상품마다 한 줄, "[구매] 3주 전 · 상품 설명" 형식,
  상품 설명은 그 상품의 종류와 눈에 띄는 특징만 30자 안팎으로. 고른 상품 외의 상품은 쓰지 않는다.
- profile_text: 이 사람을 1~3문장, 150자 이내 한국어로 쓴다. 목적·상황(어떤 활동·상황에 입을 옷을 찾는지)을 맨 앞에 쓰고,
  그다음 성별·연령대, 스타일 취향, 추가 속성 순으로 쓴다. 지금 입은 옷이나 사진은 언급하지 않는다.
- 브랜드명·제품명은 쓰지 않는다.
JSON으로만 답하세요: {{"history": [{{"item_id": "...", "type": "조회|좋아요|구매"}}, ...], "attributes": {{"항목": "값"}}, "history_text": "...", "profile_text": "..."}}"""

P_JUDGE = """합성된 쇼핑앱 사용자 이력·프로필을 검수합니다. 세 질문에 true/false로 답하세요.
[주어진 사용자 프로필 (사실)] {profile}
[요청된 추가 속성 항목] {req}
[고른 상품과 상호작용]
{picked}
[생성된 추가 속성] {attrs}
[생성된 이력 텍스트]
{history_text}
[생성된 프로필 텍스트] {profile_text}
Q1 profile_contradiction: 고른 상품이나 생성된 텍스트가 주어진 프로필과 명백히 모순되는가? (예: 성별·연령대가 다른 사람용 상품, 프로필의 스타일·활동과 정반대인 상품이나 설명)
Q2 attribute_incoherent: 생성된 추가 속성 값이 서로 어긋나거나 주어진 프로필과 맞지 않거나, 요청된 항목이 빠졌거나 요청되지 않은 항목이 있는가?
Q3 format_violation: 이력 텍스트가 고른 상품·상호작용과 맞지 않거나(없는 상품, 다른 상호작용, 빠진 상품), 프로필 텍스트가 목적·상황으로 시작하지 않거나, 브랜드명·제품명이 들어 있거나, 한국어가 아닌가?
JSON으로만 답하세요: {{"profile_contradiction": bool, "attribute_incoherent": bool, "format_violation": bool, "note": "짧은 이유"}}"""


def seed_of(*parts):
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def profile_core(q):
    return {k: q["profile"][k] for k in PROFILE_KEYS if q["profile"].get(k)}


def pstr(core):
    return ", ".join(f"{k}: {v}" for k, v in core.items())


def sample_attr_cats(split, qid):
    rng = random.Random(seed_of("bp_attr", split, qid))
    k = rng.choice([0, 1, 2])
    cats = list(ATTR_CATS)
    return sorted(rng.sample(cats, k), key=cats.index)


def sample_cands(split, qid, attempt, db):
    rng = random.Random(seed_of("bp_cand", split, qid, attempt))
    return sorted(rng.sample(range(len(db)), N_CAND))


def item_line(it):
    r = it["record"]
    body = "; ".join(f"{f}: {r[f]}" for f in ["스타일·외형", "핏·착용감", "기능·용도", "가격"] if r.get(f))
    return f"- item_id={it['item_id']} [{it.get('category') or 'other'}] {body}"


def gen_job(t, db):
    attr_block = ("\n" + "\n".join(f"- {c}: {ATTR_CATS[c]}" for c in t["attr_cats"])) if t["attr_cats"] else \
        "(없음: 추가 속성을 만들지 않는다)"
    txt = P_GEN.format(profile=pstr(t["profile_core"]), attr_block=attr_block, n_cand=N_CAND, n_pick=N_PICK,
                       cands="\n".join(item_line(db[j]) for j in t["cand_idx"]))
    return dict(model=config.LOCAL_LLM, json_mode=True, max_tokens=1500, temperature=0.0, reasoning=False,
                messages=[{"role": "user", "content": txt}])


def judge_job(t, out, by_id):
    picked = "\n".join(f"- [{h['type']}] {item_line(by_id[h['item_id']])[2:]}" for h in out["history"])
    txt = P_JUDGE.format(profile=pstr(t["profile_core"]), req=", ".join(t["attr_cats"]) or "(없음)", picked=picked,
                         attrs=json.dumps(out["attributes"], ensure_ascii=False), history_text=out["history_text"],
                         profile_text=out["profile_text"])
    return dict(model=config.LOCAL_LLM, json_mode=True, max_tokens=400, temperature=0.0, reasoning=False,
                messages=[{"role": "user", "content": txt}])


def last_json(text):
    for line in reversed([x.strip() for x in (text or "").splitlines() if x.strip().startswith("{")]):
        try:
            return json.loads(line)
        except Exception:
            pass
    return extract_json(text)


def code_check(t, text, db):
    """→ (정리된 출력, 실패 사유 목록)."""
    try:
        j = last_json(text)
    except Exception:
        return None, ["json_error"]
    if not isinstance(j, dict):
        return None, ["json_not_object"]
    bad = []
    cand_ids = {db[k]["item_id"] for k in t["cand_idx"]}
    hist = j.get("history")
    out_hist = []
    if not isinstance(hist, list) or len(hist) != N_PICK:
        bad.append("history_not_5")
    else:
        for h in hist:
            iid = str(h.get("item_id", "")).strip() if isinstance(h, dict) else ""
            typ = str(h.get("type", "")).strip() if isinstance(h, dict) else ""
            if iid not in cand_ids:
                bad.append("history_id_not_in_candidates")
            if typ not in TYPES:
                bad.append("history_bad_type")
            out_hist.append({"item_id": iid, "type": typ})
        if len({h["item_id"] for h in out_hist}) != len(out_hist):
            bad.append("history_duplicate_id")
    attrs = j.get("attributes") or {}
    if not isinstance(attrs, dict):
        attrs, bad = {}, bad + ["attributes_not_object"]
    attrs = {str(k).strip(): schema4.clean(v) for k, v in attrs.items()}
    attrs = {k: v for k, v in attrs.items() if v}
    if set(attrs) != set(t["attr_cats"]):
        bad.append("attributes_mismatch_requested")
    ht, pt = j.get("history_text"), j.get("profile_text")
    ht = ht.strip() if isinstance(ht, str) else ""
    pt = pt.strip() if isinstance(pt, str) else ""
    if not ht:
        bad.append("history_text_missing")
    elif len(ht) > MAX_HIST_CHARS:
        bad.append("history_text_too_long")
    if not pt:
        bad.append("profile_text_missing")
    elif len(pt) > MAX_PROF_CHARS:
        bad.append("profile_text_too_long")
    out = {"history": out_hist, "attributes": attrs, "history_text": ht, "profile_text": pt}
    return out, sorted(set(bad))


def judge_parse(text):
    try:
        j = last_json(text)
    except Exception:
        return {"note": "judge_json_error"}, ["judge_json_error"]
    bad = [k for k in ("profile_contradiction", "attribute_incoherent", "format_violation") if j.get(k) is not False]
    return j, ["judge_" + b for b in bad]


def copy_ratio(text, src, n=4):
    """text 글자 n-gram(공백 제외) 중 src 에 그대로 있는 비율 (누설 진단용, 필터에는 쓰지 않음)."""
    q, s = "".join(text.split()), "".join((src or "").split())
    grams = [q[i:i + n] for i in range(len(q) - n + 1)]
    return sum(g in s for g in grams) / max(1, len(grams))


def write_review(split, rows, db, prefs=None, n=30):
    """사람 검토용 HTML (텍스트만, seed 0 무작위 30개, status=ok 중)."""
    by_id = {it["item_id"]: it for it in db}
    ok = [r for r in rows if r["status"] == "ok"]
    sample = sorted(random.Random(0).sample(ok, min(n, len(ok))), key=lambda r: r["query_id"])
    trs = []
    for i, r in enumerate(sample, 1):
        items = "<br>".join(f"<b>[{h['type']}]</b> <code>{h['item_id']}</code> "
                            f"{html.escape(by_id[h['item_id']]['record'].get('스타일·외형') or '-')}"
                            f" <small>({html.escape(by_id[h['item_id']]['record'].get('기능·용도') or '-')})</small>"
                            for h in r["history"])
        prof = "<br>".join(f"{k}: {html.escape(v)}" for k, v in r["profile_core"].items())
        attrs = "<br>".join(f"{k}: {html.escape(v)}" for k, v in r["attributes"].items()) or "(없음)"
        pref = ""
        if prefs is not None:
            p = prefs.get(r["query_id"])
            pref = "<br>".join(f"<b>{f}</b>: {html.escape(p['fields'].get(f) or '-')}" for f in schema4.FIELDS) if p else "-"
        trs.append(f"<tr><td>{i}<br><code>{r['query_id']}</code><br>try {r['attempt']}</td>"
                   f"<td><small>{prof}<br><i>요청 속성</i>: {', '.join(r['attr_categories']) or '없음'}<br>{attrs}</small></td>"
                   f"<td><small>{items}</small></td><td><small>{html.escape(r['history_text']).replace(chr(10), '<br>')}</small></td>"
                   f"<td><small>{html.escape(r['profile_text'])}</small></td>"
                   + (f"<td><small>{pref}</small></td>" if prefs is not None else "")
                   + f"<td><small>{html.escape(str(r['judge'].get('note', '')))}</small></td></tr>")
    head = ("<tr><th>#</th><th>실제 프로필(입력) / 추가 속성</th><th>고른 이력 상품 (다른 분할 DB)</th><th>이력 텍스트</th>"
            "<th>프로필 텍스트</th>" + ("<th>Haiku 파싱 선호 4필드</th>" if prefs is not None else "") + "<th>판정 메모</th></tr>")
    path = os.path.join(QDIR, split, f"history_review_{n}.html")
    open(path, "w", encoding="utf-8").write(
        f"<html><meta charset='utf-8'><body><h3>B-P 합성 이력 사람 검토 {len(sample)}개 ({split}, seed 0)</h3>"
        "<p>확인: 이력 상품·텍스트가 프로필과 맞는가, 프로필 텍스트가 목적·상황부터 쓰였는가, 정답 상품(질의 대상) 정보가 새지 않았는가."
        " 생성기는 성별·연령대·스타일 성향·활동·상황만 받고, 질의·착장·정답 레코드는 받지 않는다.</p>"
        "<table border=1 cellpadding=6 style='border-collapse:collapse'>" + head + "\n".join(trs) + "</table></body></html>")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="앞에서 N개 질의만 (스모크 테스트, 파일은 쓰지 않음)")
    a = ap.parse_args()
    d = os.path.join(QDIR, a.split)
    qs = [json.loads(l) for l in open(os.path.join(d, "queries.jsonl"))]
    if a.limit:
        qs = qs[:a.limit]
    db = json.load(open(os.path.join(QDIR, OTHER[a.split], "items.json")))
    by_id = {it["item_id"]: it for it in db}
    cache = LLMCache("bp_build_history", offline=a.offline, backend="local")
    cnt = collections.Counter()

    tasks = [{"query_id": q["query_id"], "profile_core": profile_core(q), "attr_cats": sample_attr_cats(a.split, q["query_id"]),
              "fails": {}, "out": None, "judge": None, "attempt": None} for q in qs]
    todo = tasks
    for attempt in (0, 1):
        for t in todo:
            t["cand_idx"] = sample_cands(a.split, t["query_id"], attempt, db)
        cnt[f"try{attempt}_generated"] = len(todo)
        gens = cache.chat_many([gen_job(t, db) for t in todo])
        passed_code = []
        for t, g in zip(todo, gens):
            out, bad = code_check(t, g["text"], db)
            if bad:
                t["fails"][str(attempt)] = bad
                cnt.update(f"try{attempt}_code_{b}" for b in bad)
                cnt[f"try{attempt}_code_rejected"] += 1
            else:
                t["_out"] = out
                passed_code.append(t)
        judges = cache.chat_many([judge_job(t, t["_out"], by_id) for t in passed_code])
        for t, jr in zip(passed_code, judges):
            j, bad = judge_parse(jr["text"])
            if bad:
                t["fails"][str(attempt)] = bad
                cnt.update(f"try{attempt}_{b}" for b in bad)
                cnt[f"try{attempt}_judge_rejected"] += 1
            else:
                t["out"], t["judge"], t["attempt"] = t["_out"], j, attempt
                t["cands"] = [db[k]["item_id"] for k in t["cand_idx"]]
                cnt[f"try{attempt}_passed"] += 1
        todo = [t for t in todo if t["out"] is None]
    cnt["missing"] = len(todo)

    qby = {q["query_id"]: q for q in qs}
    rows = []
    for k, t in enumerate(tasks):
        r = {"query_id": t["query_id"], "split": a.split, "status": "ok" if t["out"] else "missing",
             "attempt": t["attempt"], "profile_core": t["profile_core"], "attr_categories": t["attr_cats"],
             "candidate_split": OTHER[a.split], "fail_reasons": t["fails"]}
        if t["out"]:
            o = t["out"]
            r.update({"history": [{**h, "image_id": by_id[h["item_id"]]["image_id"]} for h in o["history"]],
                      "attributes": o["attributes"], "history_text": o["history_text"], "profile_text": o["profile_text"],
                      "candidates": t["cands"], "judge": t["judge"]})
            # 누설 진단(보고용, 필터 아님): 생성 텍스트와 정답 상품 외형 문구의 4-gram 겹침 vs 다른 질의 정답 상품
            txt = o["history_text"] + " " + o["profile_text"]
            other = qs[(k + len(qs) // 2) % len(qs)]
            r["copy_ratio_gold_visual"] = round(copy_ratio(txt, qby[t["query_id"]]["record"].get("스타일·외형")), 4)
            r["copy_ratio_other_visual"] = round(copy_ratio(txt, other["record"].get("스타일·외형")), 4)
        rows.append(r)

    ok = [r for r in rows if r["status"] == "ok"]
    stats = {"split": a.split, "n_queries": len(rows), "n_with_history": len(ok), "n_missing": len(rows) - len(ok),
             "n_passed_try0": cnt["try0_passed"], "n_retried": cnt["try1_generated"], "n_passed_try1": cnt["try1_passed"],
             "candidate_split": OTHER[a.split], "n_candidate_db_items": len(db), "n_candidates": N_CAND, "n_pick": N_PICK,
             "counts": dict(sorted(cnt.items())),
             "attr_k_distribution": dict(collections.Counter(len(r["attr_categories"]) for r in rows)),
             "attr_category_distribution": dict(collections.Counter(c for r in rows for c in r["attr_categories"])),
             "interaction_type_distribution": dict(collections.Counter(h["type"] for r in ok for h in r["history"])),
             "history_item_category_distribution": dict(collections.Counter(
                 by_id[h["item_id"]].get("category") or "other" for r in ok for h in r["history"])),
             "n_distinct_history_items": len({h["item_id"] for r in ok for h in r["history"]}),
             "history_text_chars_mean": round(sum(len(r["history_text"]) for r in ok) / max(1, len(ok)), 1),
             "profile_text_chars_mean": round(sum(len(r["profile_text"]) for r in ok) / max(1, len(ok)), 1),
             "leak_check_copy_ratio_gold_visual_mean": round(sum(r["copy_ratio_gold_visual"] for r in ok) / max(1, len(ok)), 4),
             "leak_check_copy_ratio_other_visual_mean": round(sum(r["copy_ratio_other_visual"] for r in ok) / max(1, len(ok)), 4),
             "models": {"generate": config.LOCAL_LLM, "judge": config.LOCAL_LLM},
             "cache_calls": {"bp_build_history": [cache.hits, cache.misses]}}
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    if a.limit:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False))
        return
    with open(os.path.join(d, "history.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(stats, open(os.path.join(d, "history_stats.json"), "w"), ensure_ascii=False, indent=1)
    if a.split == "test":
        print("review:", write_review(a.split, rows, db))


if __name__ == "__main__":
    main()

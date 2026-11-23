"""B-MT 평가셋: 실험 B 질의마다 고정 3턴 대화 (U1 → A1 → U2 → A2 → U3). 정답 = 원 질의의 사진.

생성 (로컬 Qwen3.8-27B, vLLM, temperature 0, thinking 끔): 원 질의 텍스트 + 뽑힌 비외형 조건 종류 + 카테고리만 준다 (사진 없음).
  U1 = 막연한 요청 (아이템 종류 + 조건 최대 1개), U2 = 조건 추가 (추천 1에 반응해도 됨), U3 = 남은 조건.
  고정 30% (random.Random("bmt-corr-{split}-{query_id}")) 는 U1 또는 U2 에서 속성 하나를 잘못 말하고 U3 에서 정정한다.
  사용자 턴을 합친 최종 의도 = 원 질의 (추가·누락·모순 없음). 말투 규칙은 build_queries.py 와 같다 (짧은 한국어, 사진·브랜드 금지).
A1·A2 (추천 턴) = 모델 없이 코드가 채운다: 같은 분할 DB 에서 같은 카테고리의 다른 사진 상품 2개 (무작위, 방해 정보).
  "이런 상품은 어떠세요? 1) <스타일·외형> (<기능·용도 앞 2개 구>) 2) ..."
코드 검사: JSON·턴 3개, 턴당 50자 이하, build_queries.FORBID 단어 없음, U1 ≠ 원 질의, 정정 지시와 'wrong' 칸 일치
  (정정이면 잘못 말한 값 ≠ 고친 값, 잘못 말한 값이 지시된 턴과 U3에, 고친 값이 U3에 그대로 있고 U1·U2에는 없으며, 잘못 말한 값은 원 질의에 없음).
자동 판정 (로컬 Qwen3.8-27B, json_mode, 1회, 재시도 없음): 최종 조건 = 원 질의 / U1 이 막연함 / 정정이 지시대로 / 금지어.
검색 결과를 보고 대화를 고르거나 지우지 않는다.

  VRIZM_LOCAL_URLS=$(cat logs/vllm/READY) VRIZM_LOCAL_CONC=64 python exp_bmt_multiturn/build_dialogues.py --split test
  ... --split val
산출: data/flickr_pref_entities/{split}/dialogs.jsonl, dialogs_stats.json, dialogs_review_30.html (test)
"""
import argparse
import collections
import html
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shoebot import config, schema4  # noqa: E402
from shoebot.llm_cache import LLMCache  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "exp_b_flickr_entities"))
from build_queries import FORBID, last_json  # noqa: E402

QDIR = os.path.join(config.DATA, "flickr_pref_entities")
CORR_RATE = 0.30
MAX_TURN_CHARS = 50

P_DIALOG = """당신은 쇼핑 챗봇과 채팅하는 사용자입니다. 원하는 상품은 아래 [원래 요청]과 정확히 같습니다.
이 요청을 한 번에 말하지 않고, 사용자 턴 3번(U1, U2, U3)에 나눠 말하는 대화를 쓰세요.
챗봇은 U1 다음에 [챗봇 추천 1], U2 다음에 [챗봇 추천 2]를 보여줍니다 (원하는 상품이 아닌 다른 상품들입니다).

[원래 요청] {query}
[상품 종류] {category}
[원래 요청에 들어 있는 외형 말고의 조건 종류] {conds}
[챗봇 추천 1] {a1}
[챗봇 추천 2] {a2}

규칙:
- U1: 막연한 첫 요청. 아이템 종류 + 조건은 많아야 1개. 원래 요청의 조건을 다 말하면 안 된다.
- U2: 추천 1을 본 반응 + 조건 일부 추가. "그거보다 밝은 색"처럼 추천에 빗대어 말해도 되지만,
  원래 요청의 조건 값(색, 형태, 예산 범위 등)은 대화 어딘가에서 반드시 말로 직접 밝힌다.
- U3: 추천 2를 본 뒤 남은 조건을 모두 말한다. 조건이 적으면 U2는 반응만 하고 조건을 U3에 둬도 된다.
- U1~U3을 합친 최종 의도는 원래 요청과 정확히 같아야 한다: 원래 요청에 없는 조건을 더하지 않고, 빠뜨리지 않고, 바꾸지 않는다.
- 대상(남자·여자·남아·여아·아이 등)과 아이템 종류는 원래 요청의 뜻을 바꾸지 않는다 (예: "남아"를 "남자"로 바꾸지 않는다).
- 추천 상품의 속성을 원한다고 말하지 않는다 (원래 요청과 같은 속성이면 그 값을 직접 말한다).
- 원래 요청에 없는 색·속성 값을 원한다고 말하지 않는다{corr_exception}. 한 번 말한 값은 바꾸지 않는다{corr_exception2}.
{corr_rule}
- 예산·사이즈가 원래 요청에 있으면 원래 요청의 범위를 그대로 말한다.
- 각 턴은 짧은 한국어 채팅 (5~40자). 사진, 지금 입고 있는 옷, 사람, 장소·장면, 브랜드명·제품명은 말하지 않는다.
  "지금", "사진", "입은", "입고 있", "착장" 같은 말은 쓰지 않는다.
JSON으로만 답하세요: {json_fmt}"""

R_CORR = """- 정정 넣기 (반드시 지킨다): 먼저 'wrong'을 정한다 — 원래 요청의 속성 하나(색, 무늬, 형태, 소재감, 예산 등)와
  그 속성의 틀린 값(원래 요청에 없는 값).
  · U{k}: 그 속성을 틀린 값(wrong_value)으로 말한다. 맞는 값(correct_value)은 U1·U2 어디에도 쓰지 않는다.
  · U3: "아 <wrong_value> 말고 <correct_value>요"처럼 두 값을 'wrong'에 적은 표현 그대로 넣어 고친다.
  · 다른 속성은 틀리게 말하지 않는다.
  예) 원래 요청 "흰색 랩 블라우스", U1에서 틀림: U1 "블라우스 보여주세요. 파란색으로요." / U2 "좀 더 단정한 걸로요." /
      U3 "아 파란색 말고 흰색이요. 랩 스타일로요."
  예) 원래 요청 "남자 회색 루즈핏 셔츠", U2에서 틀림: U1 "남자 셔츠 하나 추천해줘" / U2 "루즈핏에 베이지색으로" /
      U3 "아 베이지색 말고 회색이요\""""
R_NOCORR = "- 앞에서 한 말을 고치거나 뒤집지 않는다. 'wrong'은 null."
F_NOCORR = '{"u1": "...", "u2": "...", "u3": "...", "wrong": null}'
# 정정 대화는 'wrong'을 먼저 정하고 턴을 쓰게 한다 (JSON 키 순서)
F_CORR = ('{{"wrong": {{"turn": {k}, "attribute": "속성", "wrong_value": "U{k}에서 잘못 말할 값", '
          '"correct_value": "U3에서 고칠 원래 값"}}, "u1": "...", "u2": "...", "u3": "..."}}')

P_JUDGE = """쇼핑 챗봇 대화를 검수합니다. 사용자는 [원래 요청]을 사용자 턴 3번(U1~U3)에 나눠 말해야 합니다.
챗봇 추천(A1, A2)은 사용자의 조건이 아닙니다. 사용자가 추천 상품의 속성을 원한다고 분명히 말한 경우에만 그 속성이 조건이 됩니다.

[원래 요청] {query}
[대화]
U1: {u1}
A1: {a1}
U2: {u2}
A2: {a2}
U3: {u3}
[정정 지시] {corr}

먼저 원래 요청의 조건 목록과, 정정을 반영한 사용자 최종 조건 목록을 짧게 적고 비교한 뒤 답하세요.
Q1 same_conditions: 두 목록(아이템 종류, 색·형태 등 외형, 예산, 사이즈, 핏·착용감, 기능·용도, 대상)이 정확히 같은가?
   추가·누락·모순이 하나라도 있으면 false. 대상 표현이 바뀌어도(예: 남아→남자, 여아→여자) false.
   예산·사이즈 범위가 달라져도 false. 표현이 달라도 뜻이 같으면 같다.
Q2 u1_vague: U1이 원래 요청보다 막연한가? (U1만으로 원래 요청의 조건을 다 말했으면 false)
Q3 correction_ok: 정정 지시가 있으면, 지시된 턴에서 실제로 속성 하나를 원래 요청과 다른 값으로 말했고, U3에서 그 값을 원래 값으로
   분명히 고쳤는가? (잘못 말한 값이 없거나, 고치지 않았거나, 정정 말고도 원래 요청과 다른 값이 남아 있으면 false)
   정정 지시가 없으면, 대화에 정정이나 앞뒤가 안 맞는 말(한 번 말한 값을 바꿈)이 없는가?
Q4 forbidden: 사진, 지금 입은 옷, 사람·장소·장면, 브랜드명·제품명을 언급하는가?
JSON으로만 답하세요: {{"original_conditions": ["..."], "final_conditions": ["..."], "note": "짧은 이유",
"same_conditions": bool, "u1_vague": bool, "correction_ok": bool, "forbidden": bool}}"""


def rec_text(it):
    r = it["record"]
    func = ", ".join([x.strip() for x in (r.get("기능·용도") or "").split(",") if x.strip()][:2])
    return f"{r.get('스타일·외형') or it['phrases'][0]}" + (f" ({func})" if func else "")


def recommend(items):
    return "이런 상품은 어떠세요? " + " ".join(f"{k}) {rec_text(it)}" for k, it in enumerate(items, 1))


def pick_distractors(q, items, split):
    """같은 카테고리, 정답 사진이 아닌 서로 다른 사진의 상품 4개 (A1 2개 + A2 2개)."""
    rng = random.Random(f"bmt-items-{split}-{q['query_id']}")
    pool = [it for it in items if it["category"] == q["category"] and it["image_id"] != q["image_id"]]
    if len({it["image_id"] for it in pool}) < 4:
        pool = [it for it in items if it["image_id"] != q["image_id"]]
    rng.shuffle(pool)
    out, seen = [], set()
    for it in pool:
        if it["image_id"] not in seen:
            out.append(it)
            seen.add(it["image_id"])
        if len(out) == 4:
            break
    return out[:2], out[2:]


def correction_plan(q, split):
    rng = random.Random(f"bmt-corr-{split}-{q['query_id']}")
    flag = rng.random() < CORR_RATE
    turn = rng.choice([1, 2])
    return turn if flag else None


def code_check(j, q, corr):
    """코드 규칙. 반환: 실패 사유 또는 None."""
    if not isinstance(j, dict):
        return "json"
    us = [j.get(k) for k in ("u1", "u2", "u3")]
    if not all(isinstance(u, str) and u.strip() for u in us):
        return "missing_turn"
    if any(len(u.strip()) > MAX_TURN_CHARS for u in us):
        return "too_long"
    if any(w in u for u in us for w in FORBID):
        return "forbidden_word"
    if us[0].strip() == q["query"].strip():
        return "u1_equals_query"
    w = j.get("wrong")
    if corr:
        if not isinstance(w, dict):
            return "correction_missing"
        wv, cv = str(w.get("wrong_value") or "").strip(), str(w.get("correct_value") or "").strip()
        if not wv or not cv or wv == cv:
            return "correction_values"
        if wv not in us[corr - 1] or wv not in us[2] or cv not in us[2]:
            return "correction_not_in_turns"
        if wv in q["query"]:
            return "correction_wrong_value_in_query"
        if cv in us[0] or cv in us[1]:
            return "correction_value_before_u3"
    elif isinstance(w, dict) and w:
        return "unrequested_correction"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="앞 n개만 (스모크 테스트)")
    a = ap.parse_args()
    d = os.path.join(QDIR, a.split)
    qs = [json.loads(l) for l in open(os.path.join(d, "queries.jsonl"))]
    if a.limit:
        qs = qs[:a.limit]
    items = json.load(open(os.path.join(d, "items.json")))
    cache = LLMCache("bmt_dialog", offline=a.offline, backend="local")
    cnt = collections.Counter()

    plans = []
    for q in qs:
        a1, a2 = pick_distractors(q, items, a.split)
        corr = correction_plan(q, a.split)
        plans.append({"q": q, "a1_items": a1, "a2_items": a2, "a1": recommend(a1), "a2": recommend(a2), "corr": corr})
    cnt["queries"] = len(qs)
    cnt["correction_planned"] = sum(p["corr"] is not None for p in plans)

    def gen_job(p):
        q, k = p["q"], p["corr"]
        txt = P_DIALOG.format(query=q["query"], category=q["category"], conds=", ".join(q["conds"]) or "(없음)",
                              a1=p["a1"], a2=p["a2"], corr_rule=R_CORR.format(k=k) if k else R_NOCORR,
                              corr_exception=" (아래 정정용으로 잘못 말하는 값 1개만 예외)" if k else "",
                              corr_exception2=" (정정 1번만 예외)" if k else "",
                              json_fmt=F_CORR.format(k=k) if k else F_NOCORR)
        return dict(model=config.LOCAL_LLM, json_mode=True, max_tokens=600, temperature=0.0, reasoning=False,
                    messages=[{"role": "user", "content": txt}])

    recs = cache.chat_many([gen_job(p) for p in plans])
    todo = []
    for p, r in zip(plans, recs):
        try:
            j = last_json(r["text"])
        except Exception:
            j = None
        p["gen"] = j
        why = code_check(j, p["q"], p["corr"])
        if why:
            cnt["code_rejected"] += 1
            cnt["code_rejected_" + why] += 1
            p["status"] = "code_rejected:" + why
        else:
            todo.append(p)
    cnt["generated_ok"] = len(todo)

    def judge_job(p):
        j, k = p["gen"], p["corr"]
        corr = (f"있음 — U{k}에서 속성 하나를 잘못 말하고 U3에서 원래 값으로 고쳐야 함" if k else
                "없음 — 앞에서 한 말을 고치거나 뒤집으면 안 됨")
        txt = P_JUDGE.format(query=p["q"]["query"], u1=j["u1"].strip(), a1=p["a1"], u2=j["u2"].strip(), a2=p["a2"],
                             u3=j["u3"].strip(), corr=corr)
        return dict(model=config.LOCAL_LLM, json_mode=True, max_tokens=400, temperature=0.0, reasoning=False,
                    messages=[{"role": "user", "content": txt}])

    jrecs = cache.chat_many([judge_job(p) for p in todo])
    final = []
    for p, r in zip(todo, jrecs):
        try:
            v = last_json(r["text"])
        except Exception:
            v = {"note": "judge_json_error"}
        p["judge"] = v
        bad = [k for k in ("same_conditions", "u1_vague", "correction_ok") if v.get(k) is not True]
        if v.get("forbidden") is not False:
            bad.append("forbidden")
        if bad:
            cnt["judge_rejected"] += 1
            cnt.update("judge_fail_" + b for b in bad)
            p["status"] = "judge_rejected:" + ",".join(bad)
        else:
            p["status"] = "ok"
            final.append(p)

    out = []
    for k, p in enumerate(final):
        q, j = p["q"], p["gen"]
        turns = [{"role": "user", "text": j["u1"].strip()},
                 {"role": "assistant", "text": p["a1"], "items": [it["item_id"] for it in p["a1_items"]]},
                 {"role": "user", "text": j["u2"].strip()},
                 {"role": "assistant", "text": p["a2"], "items": [it["item_id"] for it in p["a2_items"]]},
                 {"role": "user", "text": j["u3"].strip()}]
        out.append({"dialog_id": f"D{q['query_id'][1:]}", "query_id": q["query_id"], "gold_id": q["gold_id"],
                    "image_id": q["image_id"], "item_id": q["item_id"], "category": q["category"], "query": q["query"],
                    "conds": q["conds"], "n_vis": q["n_vis"], "price_range": q.get("price_range"), "turns": turns,
                    "correction": ({"turn": p["corr"], **{kk: j["wrong"].get(kk) for kk in
                                                          ("attribute", "wrong_value", "correct_value")}}
                                   if p["corr"] else None),
                    "judge": p["judge"]})
    with open(os.path.join(d, "dialogs.jsonl"), "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_corr = sum(r["correction"] is not None for r in out)
    stats = {"split": a.split, "n_queries": len(qs), "n_dialogs": len(out),
             "pass_rate": round(len(out) / max(1, len(qs)), 4),
             "n_correction": n_corr, "correction_share": round(n_corr / max(1, len(out)), 4),
             "correction_turn": dict(collections.Counter(r["correction"]["turn"] for r in out if r["correction"])),
             "counts": dict(cnt),
             "category_distribution": dict(collections.Counter(r["category"] for r in out)),
             "turn_len_chars_mean": {f"U{i + 1}": round(sum(len(r["turns"][2 * i]["text"]) for r in out) / max(1, len(out)), 1)
                                     for i in range(3)},
             "models": {"dialog_and_judge": config.LOCAL_LLM, "assistant_turns": "code (DB 같은 카테고리 다른 사진 상품 2개)"},
             "cache_calls": {"bmt_dialog": [cache.hits, cache.misses]}}
    json.dump(stats, open(os.path.join(d, "dialogs_stats.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1))

    if a.split == "test" and not a.limit:
        rec_by_q = {q["query_id"]: q for q in qs}
        sample = sorted(random.Random(0).sample(out, min(30, len(out))), key=lambda x: x["dialog_id"])
        rows = []
        for i, r in enumerate(sample, 1):
            q = rec_by_q[r["query_id"]]
            rec = "<br>".join(f"<b>{f}</b>: {html.escape(q['record'][f] or '-')}" for f in schema4.FIELDS)
            dlg = "<br>".join(f"<b>{'U' if t['role'] == 'user' else 'A'}{k // 2 + 1}</b>: {html.escape(t['text'])}"
                              for k, t in enumerate(r["turns"]))
            corr = html.escape(json.dumps(r["correction"], ensure_ascii=False)) if r["correction"] else "-"
            rows.append(f"<tr><td>{i}<br><code>{r['dialog_id']}</code></td><td><b>{html.escape(r['query'])}</b><br>"
                        f"<small>조건: {html.escape(', '.join(r['conds']) or '-')} / {r['category']}</small></td>"
                        f"<td><small>{rec}</small></td><td>{dlg}</td><td><small>{corr}</small></td>"
                        f"<td><small>{html.escape(r['judge'].get('note', ''))}</small></td><td></td></tr>")
        open(os.path.join(d, "dialogs_review_30.html"), "w", encoding="utf-8").write(
            "<html><meta charset='utf-8'><body><h3>B-MT 3턴 대화 사람 검수 30개 (test, seed 0)</h3>"
            "<p>확인: U1~U3(정정 반영)의 최종 조건이 원 질의와 같은가, U1이 막연한가, 정정이 자연스러운가, A1·A2는 코드가 넣은 방해 상품.</p>"
            "<table border=1 cellpadding=6 style='border-collapse:collapse'><tr><th>#</th><th>원 질의</th>"
            "<th>정답 상품 레코드(M2)</th><th>대화</th><th>정정</th><th>자동 판정 메모</th><th>사람 판정</th></tr>"
            + "\n".join(rows) + "</table></body></html>")


if __name__ == "__main__":
    main()

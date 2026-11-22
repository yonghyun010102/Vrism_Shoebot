"""실험 B 질의셋 구축: Flickr30K Entities 의류 DB + 사용자 프로필 + 사진 기반 짧은 질의.

질의는 텍스트만 검색에 들어간다 (사진·지금 착장·장면 언급 금지). 8~40자로 짧고 함축적이며 상품 정보의 일부만 담는다.
외형 특징 수 n_vis ∈ {1,2,3} 추출, 비외형 조건(예산·사이즈·핏·착용감·기능·용도·대상)은 사용자 니즈 빈도표 비율로
독립 추출 (0개 허용). 뽑히지 않은 필드는 생성 프롬프트에서 뺀다. 상품은 판매가 하나, 질의는 예산 범위.

단계:
 1. 옷 DB (M2, Sonnet 5.5): 캡션의 clothing 구절 + 옷 박스 사진 → 4필드 상품 레코드 (사진의 모든 옷).
    사진·구절로 알 수 없는 착용감·기능·가격은 추정해 채움. 브랜드·제품명은 쓰지 않음.
 2. 질의 대상 선택(규칙, 결정적): 착용자가 연결된 옷, 이미지당 ≤ 2개. 신발 우선 → 구절 수 많은 순 → 엔티티 id 순.
 3. 사용자 프로필 (Sonnet 5.5): 착용자의 people 구절 + 사람 박스 사진 → 성별·연령대 / 스타일 성향 / 활동·상황.
 4. 질의 생성 (Sonnet 5.5): 옷 사진(빨간 테두리 crop) + 프로필 + 뽑힌 비외형 조건의 레코드 필드만.
    외형은 레코드가 아니라 사진에서만 쓴다 (질의와 DB 레코드가 같은 어휘를 공유하지 않도록).
 4b. 코드 검사: 예산 범위가 판매가를 포함하고 경계가 10% 이상 떨어져야 함, 뽑히지 않은 예산 금지,
     50자 이하, 지금 착장·사진 언급 금지.
 5. 자동 검수 (Sonnet 5.5, 1회, 사진 + 비외형 레코드): 근거 없는 조건 / 상품과 모순 / 브랜드·제품명 → 제외.
 6. 사람 검수 50개(test, seed 0) → human_review_50.html/.csv
 7. gold = 원본 이미지 ID.  8. stats.json (copy_ratio = 질의 글자 4-gram 중 레코드 문구에 그대로 있는 비율)
검색 결과를 보고 질의를 고르거나 지우지 않는다.

  python exp_b_flickr_entities/build_queries.py --split test
  python exp_b_flickr_entities/build_queries.py --split val --n_images 300   # α·γ·λ 선택용 (seed 0 무작위 300장)
"""
import argparse
import base64
import collections
import csv
import html
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shoebot import config, schema4  # noqa: E402
from shoebot.llm_cache import LLMCache, extract_json, image_part  # noqa: E402
from shoebot.m2_struct4 import Struct4Augmenter, crop_with_box  # noqa: E402

DATA = os.path.join(config.DATA, "flickr30k_entities")
OUT = os.path.join(config.DATA, "flickr_pref_entities")

R_BUDGET = """  · 예산: 실제 사람처럼 범위로 말한다 (예: "5만원 이하", "3만~6만원 사이", "10만원 안쪽").
    경계는 만원(1만원 미만이면 천원) 단위의 둥근 수, 판매가가 범위 안에 들어가되 경계가 판매가에서
    10% 이상 떨어지게 하고, 판매가 숫자를 그대로 쓰지 않는다."""
R_SIZE = """  · 사이즈: 상품의 사이즈 범위 전체를 옮기지 말고, 내가 입을 사이즈를 범위나 대략으로 말한다
    (예: "M~L 정도", "260~270 사이", "아이가 120 입어요"). 상품 사이즈 범위 안이어야 한다."""
R_OTHER = """  · 핏·착용감·기능·용도·대상: 정보의 표현을 복사하지 말고 상황이나 필요로 말한다
    (예: "통기성 좋은 경량 소재" → "더운 날에도 답답하지 않은")."""


# 외형 단어를 DB 레코드에서 고르지 않도록, 생성기는 옷 사진(빨간 테두리)만 보고 외형을 쓴다.
# 레코드는 사진으로 알 수 없는 비외형 조건(뽑힌 것만)에만 준다. 질의는 텍스트만 검색에 들어간다.
P_QUERY_PHOTO = """당신은 아래 배경의 사람입니다. 머릿속에 원하는 옷이 있는데, 그 모습이 첨부 사진의 빨간 테두리 안 옷과 같습니다.
이 옷을 찾으려고 쇼핑앱 검색창이나 챗봇에 실제로 칠 법한 짧은 요청을 1개 쓰세요.
사람들은 보통 귀찮아서 짧고 함축적으로 씁니다. 상품 정보를 다 말하지 않습니다.

[나에 대한 배경 (취향·용도 참고용)] {profile}
[사진으로는 알 수 없는 상품 정보 (판매 정보, 아래 조건에만 사용)] {record}

규칙:
- 아이템 종류 + 사진에서 직접 보이는 특징 정확히 {n_vis}개(색, 패턴, 형태, 소재감 중 눈에 띄는 것)만 쓴다. 사진에서 확실히 보이는 것만.
{cond_rules}
- 요청은 글자로만 전송된다. 사진, 지금 입고 있는 옷, 사람, 장소·장면은 절대 언급하지 않는다.
- 배경은 필요하면 "남자", "애기", "출근용"처럼 몇 단어로만 녹인다.
- 브랜드명·제품명은 쓰지 않는다.
- 8~40자. 완전한 문장이 아니어도 된다. 예: "남자 네이비 린넨셔츠 5만 이하", "애기 노란 장화", "출근용 검정 슬랙스 와이드핏",
  "등산할 때 쓸 빨간 비니 있어?"
- 요청의 조건은 모두 이 상품이 만족해야 한다.
JSON으로만 답하세요: {{"query": "...", "price_range": [하한원, 상한원] 또는 null}}
(price_range: 요청에 예산을 넣었을 때 그 범위, 열린 쪽은 null)"""

P_CHECK_PHOTO = """생성된 쇼핑 요청을 검수합니다. 첨부 사진의 빨간 테두리 안 옷이 정답 상품입니다. 세 질문에 true/false로 답하세요.
[정답 상품의 판매 정보] {record}
[사용자 배경 - 요청 속 사용자 설명(성별·연령·용도)으로만 허용] {profile}
[요청] {query}
요청은 상품 정보를 사용자 말로 바꿔 말해도 된다 (예: "통기성 좋은" → "더운 날 답답하지 않은").
Q1 added_attribute: 요청이 찾는 상품에 대해, 사진 속 옷이나 판매 정보로 뒷받침되지 않는 조건(색, 형태, 소재, 기능 등)을 요구하는가?
Q2 contradiction: 요청 조건이 사진 속 옷이나 판매 정보와 맞지 않는가? (색·종류가 다름, 예산 범위가 판매가를 포함하지 않음, 사이즈가 겹치지 않음 등)
Q3 brand: 브랜드명이나 제품명이 들어 있는가?
JSON으로만 답하세요: {{"added_attribute": bool, "contradiction": bool, "brand": bool, "note": "짧은 이유"}}"""


def cond_rules(conds):
    if not conds:
        return "- 외형 말고 다른 조건(예산, 사이즈, 핏, 착용감, 기능, 용도)은 넣지 않는다."
    lines = [f"- 외형 말고는 다음 조건만 짧게 넣는다: {', '.join(conds)}",
             "  상품 정보의 문구를 그대로 옮기지 말고 사용자 입장의 필요로 바꿔 말한다."]
    if "예산" in conds:
        lines.append(R_BUDGET)
    if "사이즈" in conds:
        lines.append(R_SIZE)
    if any(c not in ("예산", "사이즈") for c in conds):
        lines.append(R_OTHER)
    no = [x for x, c in (("예산·가격", "예산"), ("사이즈(치수)", "사이즈")) if c not in conds]
    if no:
        lines.append(f"- {', '.join(no)}: 절대 말하지 않는다.")
    lines.append("- 위 목록에 없는 핏·착용감·기능·용도 조건은 넣지 않는다.")
    return "\n".join(lines)


# 사용자 니즈 빈도표(전체 619건) 비율 → 의류 전반 조건 (브랜드·제품명 제외). 질의마다 seed=대상 순번으로 독립 추출,
# 하나도 안 뽑히면 비율 가중으로 1개를 뽑는다. 외형(스타일/디자인)은 항상 넣는다.
ATTR_RATE = {"발볼": .228, "예산/가격": .173, "쿠션": .162, "사이즈": .089, "착용감/편안함": .089, "등산 난이도": .079,
             "사용자 유형": .050, "방수": .045, "무게": .044, "접지력/그립": .040, "아치 지지": .027, "발등 높이": .024}
ATTR_TO_COND = {"발볼": "핏(몸에 맞는 정도)", "아치 지지": "핏(몸에 맞는 정도)", "발등 높이": "핏(몸에 맞는 정도)",
                "예산/가격": "예산", "사이즈": "사이즈", "착용감/편안함": "착용감", "쿠션": "착용감(쿠션·소재감)",
                "등산 난이도": "활동·용도", "사용자 유형": "대상 사용자", "방수": "소재 기능(방수·보온·통기 등)",
                "무게": "소재 기능(무게)", "접지력/그립": "소재 기능(그립·미끄럼 방지 등)"}


COND_FIELD = {"예산": "가격", "사이즈": "핏·착용감", "핏(몸에 맞는 정도)": "핏·착용감", "착용감": "핏·착용감",
              "착용감(쿠션·소재감)": "핏·착용감", "활동·용도": "기능·용도", "대상 사용자": "기능·용도"}


def cond_fields(conds):
    """뽑힌 조건이 쓰는 레코드 필드 (+ 외형). 뽑히지 않은 필드는 생성 프롬프트에서 아예 뺀다."""
    return {"스타일·외형"} | {COND_FIELD.get(c, "기능·용도") for c in conds}


def sample_conds(k):
    """표 비율대로 독립 추출, 하나도 안 뽑혀도 그대로 (외형만 있는 질의)."""
    rng = random.Random(k)
    attrs = [a for a, p in ATTR_RATE.items() if rng.random() < p]
    return list(dict.fromkeys(ATTR_TO_COND[a] for a in attrs))


N_VIS = {1: .35, 2: .45, 3: .20}  # 질의에 넣을 외형 특징 수 (아이템 종류 제외)


def sample_n_vis(k):
    return random.Random(100_000 + k).choices(list(N_VIS), weights=list(N_VIS.values()))[0]


FORBID = ["지금", "입고 있", "입은", "입고있", "사진", "착장"]


def last_json(text):
    """생성기가 JSON을 낸 뒤 스스로 고친 JSON을 덧붙이는 경우가 있어, 마지막으로 파싱되는 JSON 객체를 쓴다."""
    for line in reversed([x.strip() for x in text.splitlines() if x.strip().startswith("{")]):
        try:
            return json.loads(line)
        except Exception:
            pass
    return extract_json(text)


def style_ok(q):
    """코드 검사: 길이 ≤ 50자, 지금 착장·사진 언급 없음."""
    return len(q) <= 50 and not any(w in q for w in FORBID)


NONVISUAL = [f for f in schema4.FIELDS if f not in ("스타일·외형", "가격")]


def copy_ratio(query, record, n=4, fields=None):
    """질의 글자 n-gram(공백 제외) 중 레코드 필드(기본: 비시각 핏·착용감, 기능·용도) 텍스트에 그대로 있는 비율."""
    q = "".join(query.split())
    src = "".join("".join((record.get(f) or "").split()) for f in (fields or NONVISUAL))
    grams = [q[i:i + n] for i in range(len(q) - n + 1)]
    return sum(g in src for g in grams) / max(1, len(grams))


def price_ok(t):
    """질의에 예산을 넣었으면 그 범위가 판매가를 포함해야 한다 (코드 검사)."""
    r, p = t.get("price_range"), t["record"].get("price_krw")
    if not r:
        return True
    if "예산" not in t["conds"]:  # 뽑히지 않은 예산을 넣음
        return False
    lo, hi = (r + [None, None])[:2]
    if p is None:
        return False
    return (lo is None or lo <= 0 or lo <= 0.9 * p) and (hi is None or hi >= 1.1 * p)


def load(split, n_images):
    meta = json.load(open(os.path.join(DATA, split, "meta.json")))
    if n_images:
        meta = sorted(random.Random(0).sample(meta, n_images), key=lambda m: m["image_id"])
    for m in meta:
        m["image_path"] = os.path.join(DATA, split, "images", m["filename"])
    return meta


def build_items(meta, offline=False):
    """사진의 모든 clothing 엔티티(박스 있음) → 4필드 레코드. 반환: items(list), 사진별 인덱스."""
    items = []
    for m in meta:
        for e in m["entities"]:
            if "clothing" in e["types"] and e["boxes"]:
                items.append({"item_id": f"{m['image_id']}_{e['id']}", "image_id": m["image_id"], "entity_id": e["id"],
                              "phrases": e["phrases"], "boxes": e["boxes"], "wearer": e.get("wearer"),
                              "image_path": m["image_path"]})
    aug = Struct4Augmenter(offline=offline)
    recs = aug.clothing([crop_with_box(it["image_path"], it["boxes"]) for it in items], [it["phrases"] for it in items])
    for it, r in zip(items, recs):
        it["category"] = r.pop("category", None) or "other"
        it["record"] = r
    return items, aug


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--n_images", type=int, default=0)
    args = ap.parse_args()
    meta = load(args.split, args.n_images)
    out_dir = os.path.join(OUT, args.split)
    os.makedirs(out_dir, exist_ok=True)
    cnt = collections.Counter()

    # 1. 옷 DB
    items, aug = build_items(meta)
    cnt["db_items"] = len(items)
    json.dump([{k: v for k, v in it.items() if k != "image_path"} for it in items],
              open(os.path.join(out_dir, "items.json"), "w"), ensure_ascii=False, indent=1)

    # 2. 질의 대상 선택
    by_img = collections.defaultdict(list)
    for it in items:
        if it["wearer"]:
            by_img[it["image_id"]].append(it)
    targets = []
    for iid, its in by_img.items():
        its = sorted(its, key=lambda x: (x["category"] != "shoes", -len(x["phrases"]), int(x["entity_id"])))
        cnt["candidates_with_wearer"] += len(its)
        targets += its[:2]
    cnt["targets"] = len(targets)

    # 3. 사용자 프로필 (착용자별 1회)
    ents = {(m["image_id"], e["id"]): e for m in meta for e in m["entities"]}
    paths = {m["image_id"]: m["image_path"] for m in meta}
    persons = sorted({(t["image_id"], t["wearer"]) for t in targets})
    profs = aug.people([crop_with_box(paths[i], ents[(i, p)]["boxes"]) for i, p in persons],
                       [ents[(i, p)]["phrases"] for i, p in persons])
    prof_by = dict(zip(persons, profs))
    cnt["profiles"] = len(persons)

    # 4. 질의 생성
    def outfit(t):
        others = [x for x in items if x["image_id"] == t["image_id"] and x["wearer"] == t["wearer"]
                  and x["item_id"] != t["item_id"]]
        return "; ".join(x["record"]["스타일·외형"] or x["phrases"][0] for x in others) or "(정보 없음)"

    def pstr(t, full=False):
        p = prof_by[(t["image_id"], t["wearer"])]
        keys = list(p) if full else ["성별·연령대", "스타일 성향", "활동·상황"]  # 착장 요약은 생성에 주지 않는다
        return ", ".join(f"{k}: {p[k]}" for k in keys if p.get(k))

    def rstr(t, only=None, visual=True):
        keep = cond_fields(t["conds"]) if only else set(schema4.FIELDS)
        if not visual:
            keep = keep - {"스타일·외형"}
        return json.dumps({f: t["record"][f] for f in schema4.FIELDS if t["record"][f] and f in keep}, ensure_ascii=False)

    c = LLMCache("b_build_query")
    crop = {}

    def img(t):
        if t["item_id"] not in crop:
            crop[t["item_id"]] = crop_with_box(t["image_path"], t["boxes"])
        return image_part(crop[t["item_id"]], "image/jpeg")

    def gen_job(t):
        rec = rstr(t, only=True, visual=False)
        txt = P_QUERY_PHOTO.format(profile=pstr(t), record=rec if rec != "{}" else "(없음)", cond_rules=cond_rules(t["conds"]), n_vis=t["n_vis"])
        return dict(model=config.VLM, json_mode=True, max_tokens=1500, reasoning="low",
                    messages=[{"role": "user", "content": [img(t), {"type": "text", "text": txt}]}])

    def check_job(t):
        txt = P_CHECK_PHOTO.format(record=rstr(t, visual=False), profile=pstr(t), query=t["query"])
        return dict(model=config.VLM, json_mode=True, max_tokens=1500, reasoning="low",
                    messages=[{"role": "user", "content": [img(t), {"type": "text", "text": txt}]}])
    for k, t in enumerate(sorted(targets, key=lambda x: x["item_id"])):
        t["profile"], t["outfit"] = prof_by[(t["image_id"], t["wearer"])], outfit(t)
        t["conds"] = sample_conds(k)
        t["n_vis"] = sample_n_vis(k)
    r4 = c.chat_many([gen_job(t) for t in targets])
    for t, r in zip(targets, r4):
        try:
            j = last_json(r["text"])
            t["query"], t["used_fields"] = j["query"].strip(), j.get("used_fields", [])
            pr = j.get("price_range")
            t["price_range"] = [None if x is None else float(x) for x in pr][:2] if isinstance(pr, list) and pr else None
        except Exception:
            t["query"] = None
    todo = [t for t in targets if t.get("query")]
    cnt["query_gen_failed"] = len(targets) - len(todo)
    bad_price = [t for t in todo if not price_ok(t)]
    cnt["price_range_rejected"] = len(bad_price)
    todo = [t for t in todo if price_ok(t)]
    cnt["style_rejected(len>50 or outfit/photo mention)"] = sum(not style_ok(t["query"]) for t in todo)
    todo = [t for t in todo if style_ok(t["query"])]

    # 5. 자동 검수
    r5 = c.chat_many([check_job(t) for t in todo])
    final = []
    for t, r in zip(todo, r5):
        try:
            chk = last_json(r["text"])
        except Exception:
            chk = {"added_attribute": True, "note": "check_json_error"}
        t["auto_check"] = chk
        bad = [k for k in ("added_attribute", "contradiction", "brand") if chk.get(k) is True]
        if bad:
            cnt.update(["autocheck_" + b for b in bad])
            cnt["autocheck_rejected"] += 1
        else:
            final.append(t)

    # 7. gold
    for k, t in enumerate(sorted(final, key=lambda x: x["item_id"])):
        t["query_id"], t["gold_id"] = f"Q{k:05d}", t["image_id"]
    final = sorted(final, key=lambda x: x["query_id"])
    for t in final:
        t["copy_ratio"] = round(copy_ratio(t["query"], t["record"]), 4)
        t["copy_ratio_visual"] = round(copy_ratio(t["query"], t["record"], fields=["스타일·외형"]), 4)
    keys = ["query_id", "image_id", "gold_id", "item_id", "category", "phrases", "record", "profile", "outfit",
            "conds", "n_vis", "query", "used_fields", "price_range", "copy_ratio", "copy_ratio_visual", "auto_check"]
    with open(os.path.join(out_dir, "queries.jsonl"), "w", encoding="utf-8") as f:
        for t in final:
            f.write(json.dumps({k: t[k] for k in keys}, ensure_ascii=False) + "\n")

    # 6. 사람 검수 50개
    if args.split == "test":
        sample = sorted(random.Random(0).sample(final, min(50, len(final))), key=lambda x: x["query_id"])
        with open(os.path.join(out_dir, "human_review_50.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["no", "query_id", "image_file", "clothing_phrases", "record", "profile", "query",
                        "pass(1/0)", "comment"])
            for i, t in enumerate(sample, 1):
                w.writerow([i, t["query_id"], t["image_id"] + ".jpg", " / ".join(t["phrases"]),
                            json.dumps(t["record"], ensure_ascii=False), json.dumps(t["profile"], ensure_ascii=False),
                            t["query"], "", ""])
        rows = []
        for i, t in enumerate(sample, 1):
            b64 = base64.b64encode(crop_with_box(paths[t["image_id"]], t["boxes"], pad=1.0)).decode()
            rec = "<br>".join(f"<b>{f}</b>: {html.escape(t['record'][f] or '-')}" for f in schema4.FIELDS)
            prof = "<br>".join(f"{k}: {html.escape(v or '-')}" for k, v in t["profile"].items())
            rows.append(f"<tr><td>{i}<br><code>{t['query_id']}</code></td><td><img src='data:image/jpeg;base64,{b64}' "
                        f"width=300></td><td><small>구절: {html.escape(' / '.join(t['phrases']))}<br>{rec}</small></td>"
                        f"<td><small>{prof}<br>착장: {html.escape(t['outfit'])}</small></td>"
                        f"<td><b>{html.escape(t['query'])}</b></td></tr>")
        open(os.path.join(out_dir, "human_review_50.html"), "w", encoding="utf-8").write(
            "<html><meta charset='utf-8'><body><h3>Flickr30K Entities 질의 사람 검수 50개 (seed 0)</h3>"
            "<p>확인: 질의의 상품 조건이 레코드·사진과 맞는가, 사진 속 옷(빨간 테두리)을 찾는 질의로 자연스러운가.</p>"
            "<table border=1 cellpadding=6 style='border-collapse:collapse'><tr><th>#</th><th>사진</th>"
            "<th>옷 구절 / 상품 레코드(4필드)</th><th>사용자 프로필 / 착장</th><th>질의</th></tr>"
            + "\n".join(rows) + "</table></body></html>")

    # 8. 통계
    stats = {"dataset": "Flickr30K Entities", "split": args.split, "n_images": len(meta),
             "n_db_items": len(items), "n_images_with_items": len({it["image_id"] for it in items}),
             "n_queries": len(final), "n_images_with_query": len({t["image_id"] for t in final}),
             "db_category_distribution": dict(collections.Counter(it["category"] for it in items)),
             "query_category_distribution": dict(collections.Counter(t["category"] for t in final)),
             "n_shoe_queries": sum(t["category"] == "shoes" for t in final),
             "used_fields_distribution": dict(collections.Counter(f for t in final for f in t.get("used_fields", []))),
             "counts": dict(cnt), "human_review": None,
             "mean_copy_ratio_visual": round(sum(t["copy_ratio_visual"] for t in final) / max(1, len(final)), 4),
             "mean_copy_ratio_nonvisual": round(sum(t["copy_ratio"] for t in final) / max(1, len(final)), 4),
             "sampled_condition_distribution": dict(collections.Counter(c for t in final for c in t["conds"])),
             "query_len_chars": {"mean": round(sum(len(t["query"]) for t in final) / max(1, len(final)), 1),
                                 "max": max((len(t["query"]) for t in final), default=0)},
             "n_vis_distribution": dict(collections.Counter(t["n_vis"] for t in final)),
             "n_queries_with_budget": sum(bool(t.get("price_range")) for t in final),
             "models": {"augment": config.VLM, "query_and_check": config.VLM},
             "cache_calls": {"m2_struct4": [aug.cache.hits, aug.cache.misses], "query": [c.hits, c.misses]}}
    json.dump(stats, open(os.path.join(out_dir, "stats.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

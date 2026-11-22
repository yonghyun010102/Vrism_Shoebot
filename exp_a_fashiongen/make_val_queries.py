"""실험 A val 질의 생성 (α·γ·λ 선택용, test 질의는 보지 않는다).

신발 커뮤니티 사용자 니즈 속성 빈도표(전체 619건)의 비율대로 질의마다 넣을 속성을 독립적으로 뽑는다
(seed = 질의 번호). 브랜드·제품명은 표 비율(61.7%, 30.4%)로 포함, 예산은 코드가 판매가(MSRP×USD_KRW)를
포함하도록 정한 범위 표현, 사이즈는 범위. 표에 없는 사용자 조건(발볼·쿠션 등)은 자연스럽게 지어낸다.
모델: anthropic/claude-haiku-5.5 (상품 사진 + 상품 메타). 결과: data/fashiongen/val/meta.json 의 query
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shoebot import config  # noqa: E402
from shoebot.llm_cache import LLMCache, image_part  # noqa: E402

# 사용자 제공 표 '전체(619건)' 열의 비율
ATTR_RATE = {"브랜드": .617, "특정 제품명(또는 모델 스타일)": .304, "발볼": .228, "예산/가격": .173, "쿠션": .162,
             "사이즈": .089, "착용감/편안함": .089, "사용자 유형": .050, "방수": .045, "무게": .044,
             "접지력/그립": .040, "스타일/디자인": .036, "아치 지지": .027, "발등 높이": .024}

PROMPT = """당신은 한국 온라인 쇼핑몰에서 신발을 찾는 실제 사용자입니다.
아래 상품을 찾고 싶은 사용자가 챗봇에 입력할 한국어 추천 요청 문장을 1개 쓰세요.
- 한 문장(60~140자), 구어체, 추천 요청으로 끝맺기
- 사진에서 보이는 색상·소재·형태·디테일 중 2~3개를 반드시 넣기
- 다음 조건을 반드시 넣기: {attrs}
  (예산은 아래 '예산 표현'을 그대로 쓴다. 사이즈는 "260~270 사이", "250 정도"처럼 대략·범위로.
   상품 정보에 없는 사용자 조건(발볼·쿠션 등)은 사용자 입장에서 자연스럽게 지어서)
- 위 목록에 없는 브랜드명·제품명은 쓰지 말 것 (목록에 있으면 아래 정보 그대로 또는 자연스러운 한국어 표기로).{forbid}
문장만 출력하세요.

카테고리: {category}
성별: {gender}
설명: {description}{extra}"""


def man(v):
    return f"{v // 10000}만원" if v >= 10000 else f"{v:,}원"


def budget_phrase(p, k):
    """판매가 p(원)를 반드시 포함하는 사람다운 예산 표현 (코드가 정한다, seed = 질의 번호)."""
    step = 10 ** (len(str(int(p))) - 1)  # 83.3만 → 10만 단위
    hi = -(-int(p * 1.1) // step) * step
    lo = int(p * 0.85) // step * step
    form = random.Random(10_000 + k).choice(["이하", "사이", "대"])
    if form == "이하" or lo <= 0:
        return f"{man(hi)} 이하"
    if form == "사이":
        return f"{man(lo)}~{man(hi)} 사이"
    b = int(p) // step * step
    return f"{man(b)}대" if step >= 10000 and b + step > p else f"{man(hi)} 이하"


def sample_attrs(k):
    rng = random.Random(k)
    return [a for a, p in ATTR_RATE.items() if rng.random() < p]


def main():
    vdir = os.path.join(config.DATA, "fashiongen", "val")
    meta = json.load(open(os.path.join(vdir, "meta.json")))
    cache = LLMCache("a_val_querygen")
    jobs = []
    for k, m in enumerate(meta):
        m["query_attrs"] = sample_attrs(k)
        img = open(os.path.join(vdir, "images", m["product_id"] + ".png"), "rb").read()
        at = m["query_attrs"]
        p = int(round(float(m["msrpUSD"]) * config.USD_KRW, -3))
        m["query_budget"] = budget_phrase(p, k) if "예산/가격" in at else None
        extra = ((f"\n브랜드: {m['brand']}" if "브랜드" in at else "")
                 + (f"\n상품명: {m['name']}" if any(a.startswith("특정 제품명") for a in at) else "")
                 + (f"\n예산 표현: {m['query_budget']}" if m["query_budget"] else ""))
        # 브랜드·제품명은 프롬프트에 넣지 않고, 뽑히지 않은 가격도 뺀다 (설명문 속 브랜드 언급까지 막지는 못함)
        no = [x for x, a in (("예산·가격", "예산/가격"), ("사이즈(치수)", "사이즈")) if a not in at]
        forbid = f"\n- {', '.join(no)}: 절대 말하지 말 것." if no else ""
        txt = PROMPT.format(attrs=", ".join(at) or "(추가 조건 없음)", forbid=forbid, category=m["category"],
                            gender=m["gender"], description=m["description"], extra=extra)
        jobs.append(dict(model=config.LLM_FAST, max_tokens=400,
                         messages=[{"role": "user", "content": [image_part(img), {"type": "text", "text": txt}]}]))
    for m, r in zip(meta, cache.chat_many(jobs)):
        m["query"] = r["text"].strip().strip('"')
    json.dump(meta, open(os.path.join(vdir, "meta.json"), "w"), ensure_ascii=False, indent=1)
    n = len(meta)
    print("val queries:", n, "| budget rate", sum("예산/가격" in m["query_attrs"] for m in meta) / n,
          "| cache", cache.hits, cache.misses)
    import re
    print("budget-like mentions:", sum(bool(re.search(r"\d+\s*만\s*원|만원", m["query"])) for m in meta),
          "size-like:", sum(bool(re.search(r"사이즈|\d{3}\s*(mm|정도|사이)", m["query"])) for m in meta))
    for m in meta[:3]:
        print(" -", m["query_attrs"], m["query"])


if __name__ == "__main__":
    main()

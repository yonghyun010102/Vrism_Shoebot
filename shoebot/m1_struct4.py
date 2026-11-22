"""M1. 질의 4필드 구조화 (슈봇: 질의 구조 단순화 / 선호 프로필)

사용자 질의를 schema4.FIELDS 로 구조화한다 (A: 브랜드·가격 / B: 가격, + 핏·착용감 / 기능·용도 / 스타일·외형).
A는 브랜드·제품명을 "브랜드·가격"에 넣고, B는 버린다. 예산은 숫자 범위(price_range, 원)로도 뽑는다.
상품 데이터(M2)도 같은 4필드로 구조화되어, 검색은 필드끼리 비교하고 schema4 가중치로 합친다.
모델: anthropic/claude-haiku-5.5, temperature 0, few-shot 없음. 캐시: data/cache/m1_struct4.jsonl
"""
from . import config, schema4
from .llm_cache import LLMCache, extract_json

def system_prompt():
    """schema4.configure 이후의 필드 이름으로 만든다 (A: 브랜드·가격, B: 가격)."""
    brand = schema4.FIELDS[0] == "브랜드·가격"
    rule_brand = ('- 브랜드명·제품명(모델명)은 "브랜드·가격"에 쓴다.' if brand else
                  '- 브랜드명·제품명(모델명)은 어느 필드에도 넣지 않는다. "~ 스타일"처럼 외형을 가리키면 외형 특징만 쓴다.')
    pf = schema4.FIELDS[0]
    return f"""당신은 패션 쇼핑 챗봇의 질의 파서입니다.
사용자 요청에서 '찾고 있는 상품'의 조건을 아래 4개 필드로 나눠 JSON으로 출력하세요.

필드:
""" + "\n".join(f'- "{f}": {schema4.FIELD_DESC[f]}' for f in schema4.FIELDS) + f"""

규칙:
- 요청에 있는 조건만 쓰고, 없는 필드는 null. 추측해서 채우지 않는다.
- 사용자 자신의 상황(직업, 활동, 나이대, 체형 고민 등)은 상품 조건으로 바꿔 알맞은 필드에 넣는다
  (예: "주말마다 등산" → 기능·용도 "등산용", "발볼이 넓어서" → 핏·착용감 "발볼 넓은 발에 맞는").
- 사용자가 지금 입고 있는 다른 옷은 찾는 상품의 조건이 아니다. 다만 "청바지에 어울리는"처럼 코디 조건이면
  스타일·외형에 짧게 넣는다.
- 찾는 아이템 종류는 항상 스타일·외형 맨 앞에 쓴다.
{rule_brand}
- 사이즈는 사용자가 말한 범위 그대로 핏·착용감에 쓴다 (예: "M~L", "260~270mm").
- 예산이 있으면 "{pf}"에 표현 그대로 쓰고, "price_range"에 원 단위 [하한, 상한]을 쓴다 (없는 쪽은 null).
  예: "5만원 이하" → [null, 50000], "3만~5만원 사이" → [30000, 50000], "10만 원대" → [100000, 199999],
  "60만~70만원대" → [600000, 799999], "100만 원 이상" → [1000000, null]. 예산이 없으면 "price_range": null.
- 각 값은 짧은 한국어 구(phrase). JSON 외 텍스트 금지."""


def _range(r):
    if not isinstance(r, (list, tuple)) or len(r) != 2:
        return None
    out = []
    for x in r:
        try:
            out.append(float(x) if x is not None else None)
        except (TypeError, ValueError):
            out.append(None)
    return out if any(x is not None for x in out) else None


class StructQueryParser:
    def __init__(self, offline=False):
        self.cache = LLMCache("m1_struct4", offline=offline)

    def _job(self, query):
        return dict(model=config.LLM_FAST, json_mode=True, max_tokens=600,
                    messages=[{"role": "system", "content": system_prompt()}, {"role": "user", "content": f"요청: {query}"}])

    def _post(self, rec, query):
        try:
            raw = extract_json(rec["text"])
        except Exception:
            raw = {}
        if isinstance(raw, list):
            raw = next((d for d in raw if isinstance(d, dict)), {})
        fields = schema4.normalize_record(raw)
        if not any(fields.values()):  # 파싱 실패 → 원문을 스타일·외형으로
            fields["스타일·외형"] = query
        fields["price_range"] = _range(raw.get("price_range"))
        return {"fields": fields, "latency_sec": rec["latency_sec"]}

    def parse(self, query):
        return self._post(self.cache.chat(**self._job(query)), query)

    def parse_many(self, queries):
        recs = self.cache.chat_many([self._job(q) for q in queries])
        return [self._post(r, q) for r, q in zip(recs, queries)]

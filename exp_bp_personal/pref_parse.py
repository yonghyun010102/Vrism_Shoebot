"""B-P 이력 → 4필드 선호 파싱 (계획서 Y2 "Text로 파싱"). M1과 같은 모델·형식.

합성 이력 텍스트 + 프로필 텍스트 → schema4.FIELDS (가격, 핏·착용감, 기능·용도, 스타일·외형), 근거 없으면 null, 브랜드 없음.
pref_text = schema4.record_text(fields)  (질의 쪽 원문처럼 상품 레코드 전체 텍스트와 cos 비교에 쓴다)
모델: anthropic/claude-haiku-5.5 (config.LLM_FAST, OpenRouter), temperature 0, json_mode, reasoning 끔, few-shot 없음.
캐시: data/cache/bp_pref_parse.jsonl. 평가(run.py --offline)는 캐시 재생만 한다.

  source ~/.vrizm_secrets && python exp_bp_personal/pref_parse.py --split test --limit 5   # 스모크 테스트
  source ~/.vrizm_secrets && python exp_bp_personal/pref_parse.py --split test             # 전체 (캐시 채움)
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shoebot import config, schema4  # noqa: E402
from shoebot.llm_cache import LLMCache, extract_json  # noqa: E402

QDIR = os.path.join(config.DATA, "flickr_pref_entities")


def system_prompt():
    return """당신은 패션 쇼핑 챗봇의 사용자 선호 파서입니다.
사용자의 과거 쇼핑 이력(조회·좋아요·구매)과 프로필에서 '이 사용자가 평소 선호하는 상품'의 조건을 아래 4개 필드로 나눠 JSON으로 출력하세요.

필드:
""" + "\n".join(f'- "{f}": {schema4.FIELD_DESC[f]}' for f in schema4.FIELDS) + """

규칙:
- 이력과 프로필에 근거가 있는 선호만 쓰고, 근거가 없는 필드는 null. 추측해서 채우지 않는다.
- 여러 상품에 공통으로 나타나는 경향(아이템 종류, 색감, 핏, 소재 기능, 용도)을 우선 쓴다. 구매·좋아요는 조회보다 강한 선호로 본다.
- 사용자 자신의 상황(목적, 활동, 나이대, 체형 등)은 상품 조건으로 바꿔 알맞은 필드에 넣는다
  (예: "주말마다 등산" → 기능·용도 "등산용", "어깨가 넓은 편" → 핏·착용감 "어깨 여유 있는 핏").
- 스타일·외형에는 선호하는 아이템 종류·색감·패턴·스타일 무드를 쓴다.
- 가격은 이력이나 프로필에 가격대가 나올 때만 짧게 쓴다 (예: "3만~5만원대").
- 브랜드명·제품명(모델명)은 어느 필드에도 넣지 않는다.
- 각 값은 짧은 한국어 구(phrase). JSON 외 텍스트 금지."""


def user_text(h):
    return f"[과거 이력]\n{h['history_text']}\n[프로필]\n{h['profile_text']}"


class PrefParser:
    def __init__(self, offline=False):
        self.cache = LLMCache("bp_pref_parse", offline=offline)

    def _job(self, h):
        return dict(model=config.LLM_FAST, json_mode=True, max_tokens=600, temperature=0.0, reasoning=False,
                    messages=[{"role": "system", "content": system_prompt()}, {"role": "user", "content": user_text(h)}])

    def _post(self, rec):
        try:
            raw = extract_json(rec["text"])
        except Exception:
            raw = {}
        if isinstance(raw, list):
            raw = next((d for d in raw if isinstance(d, dict)), {})
        fields = schema4.normalize_record(raw)
        return {"fields": fields, "pref_text": schema4.record_text(fields), "usage": rec.get("usage")}

    def pending(self, hists):
        return sum(self.cache.key(j["model"], j["messages"], {"max_tokens": j["max_tokens"], "temperature": j["temperature"],
                                                               "json_mode": j["json_mode"], "reasoning": j["reasoning"]})
                   not in self.cache.store for j in map(self._job, hists))

    def parse_many(self, hists):
        """hists: history.jsonl 의 status=ok 행 목록 → 같은 순서의 파싱 결과."""
        recs = self.cache.chat_many([self._job(h) for h in hists])
        return [self._post(r) for r in recs]


def load_hist(split):
    return [json.loads(l) for l in open(os.path.join(QDIR, split, "history.jsonl"))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--max_calls", type=int, default=1300, help="예산 보호: 새 API 호출이 이보다 많으면 멈춘다")
    a = ap.parse_args()
    rows = load_hist(a.split)
    ok = [r for r in rows if r["status"] == "ok"]
    if a.limit:
        ok = ok[:a.limit]
    p = PrefParser(offline=a.offline)
    n_new = p.pending(ok)
    print(f"split={a.split} with_history={len(ok)} new_calls={n_new} model={config.LLM_FAST}", flush=True)
    if n_new > a.max_calls:
        raise SystemExit(f"new calls {n_new} > max_calls {a.max_calls}")
    out = p.parse_many(ok)
    tok_in = sum((o["usage"] or {}).get("prompt_tokens", 0) for o in out)
    tok_out = sum((o["usage"] or {}).get("completion_tokens", 0) for o in out)
    cost = sum(((o["usage"] or {}).get("cost") or 0) for o in out)
    n_empty = sum(not o["pref_text"] for o in out)
    fill = {f: sum(bool(o["fields"][f]) for o in out) for f in schema4.FIELDS}
    print(json.dumps({"split": a.split, "n": len(out), "cache_hits": p.cache.hits, "cache_misses": p.cache.misses,
                      "tokens_in": tok_in, "tokens_out": tok_out, "usage_cost_usd_sum": cost, "n_empty_pref": n_empty,
                      "field_fill": fill}, ensure_ascii=False), flush=True)
    if a.limit:
        for h, o in zip(ok, out):
            print(h["query_id"], "|", h["profile_text"], "\n  →", o["pref_text"])
        return
    if a.split == "test":
        from build_history import write_review  # noqa: E402
        db = json.load(open(os.path.join(QDIR, "val", "items.json")))
        print("review:", write_review("test", rows, db, prefs={h["query_id"]: o for h, o in zip(ok, out)}))


if __name__ == "__main__":
    main()

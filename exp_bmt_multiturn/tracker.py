"""Cascaded field memory 추적기 (계획서 "Cascaded Memory" 의 대체 구현).

학습된 NTM·메모리 네트워크가 아니라, LLM 이 메모리 쓰기·지우기를 맡는 프롬프트 기반 추적기다.
  장기 기억 = 4필드 블록 (schema4.FIELDS: 가격 / 핏·착용감 / 기능·용도 / 스타일·외형) + price_range
  단기 기억 = 대화 턴 원문 (U1, A1, ..., U_t)
턴 t: system = 메모리 규칙(+ M1 과 같은 필드 규칙) + 현재 메모리 JSON, 이어서 지금까지의 대화(user/assistant) →
      갱신된 메모리 JSON. U_t 이후 메모리가 턴 t+1 의 입력이 된다.

백엔드: mt3 = Claude Haiku 5.5 (OpenRouter 구조화 출력 json_schema, LLMCache "bmt_memory_haiku" 의 cached()),
        mt4 = Qwen3-8B 일반 greedy, mt5 = Qwen3-8B + IHDec (로컬 HF, LLMCache "bmt_memory_qwen3_8b" 의 cached()).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shoebot import config, schema4  # noqa: E402
from shoebot.llm_cache import LLMCache, extract_json  # noqa: E402
from shoebot.m1_struct4 import _range, system_prompt as m1_system_prompt  # noqa: E402

MAX_NEW_TOKENS = 320
QWEN_BATCH = 32  # 로컬 HF 생성 묶음 크기 (캐시 params 에 기록)


def empty_memory():
    m = {f: None for f in schema4.FIELDS}
    m["price_range"] = None
    return m


def memory_rules():
    """M1 시스템 프롬프트의 필드 정의·규칙을 그대로 가져와, 메모리 갱신 규칙을 앞에 붙인다."""
    m1 = m1_system_prompt()
    fields = m1.split("필드:\n", 1)[1].split("\n\n규칙:", 1)[0]
    rules = m1.split("규칙:\n", 1)[1]
    return f"""당신은 패션 쇼핑 챗봇의 '조건 메모리' 관리자입니다.
[현재 메모리]는 지금까지 사용자가 말한 '찾고 있는 상품'의 조건을 4개 필드로 정리한 장기 기억입니다.
이어지는 대화(사용자·챗봇 턴)의 마지막 사용자 말까지 반영해 메모리를 갱신하고, 갱신된 메모리 전체를 JSON으로 출력하세요.

필드:
{fields}

메모리 갱신 규칙:
- 사용자가 취소하거나 바꾸지 않은 조건은 그대로 둔다.
- 사용자가 조건을 정정하면(예: "아 빨간색 말고 초록색") 옛 값을 지우고 새 값으로 바꾼다.
- 챗봇이 추천한 상품의 속성은 사용자가 그것을 원한다고 분명히 받아들일 때만 메모리에 넣는다
  (예: "1번처럼 줄무늬로 해주세요"). 추천을 보기만 했거나 거절했으면 넣지 않는다.
- "그거보다 밝은 색"처럼 추천 상품에 빗대어 말하면, 사용자가 원하는 조건으로 풀어 쓴다.

필드 규칙:
{rules}
- 출력 키: {json.dumps(schema4.FIELDS + ["price_range"], ensure_ascii=False)}"""


def tracker_messages(memory, turns, t):
    """turns: dialogs.jsonl 의 turns (U1, A1, U2, A2, U3). t = 1..3 → U_t 까지의 메시지."""
    sys_msg = memory_rules() + "\n\n[현재 메모리]\n" + json.dumps(memory, ensure_ascii=False)
    msgs = [{"role": "system", "content": sys_msg}]
    for x in turns[: 2 * t - 1]:
        msgs.append({"role": x["role"], "content": x["text"]})
    return msgs


def parse_memory(text, prev):
    """LLM 출력 → (메모리 dict, ok). 파싱 실패면 이전 메모리를 그대로 둔다."""
    try:
        raw = extract_json(text)
        if isinstance(raw, list):
            raw = next((d for d in raw if isinstance(d, dict)), None)
        if not isinstance(raw, dict):
            raise ValueError("not a dict")
    except Exception:
        return dict(prev), False
    m = schema4.normalize_record(raw)
    m["price_range"] = _range(raw.get("price_range"))
    return m, True


def memory_fields(memory, fallback_text):
    """메모리 → 검색용 필드 (M1 출력과 같은 형태). 필드가 모두 비면 M1 처럼 원문을 스타일·외형에 넣는다."""
    f = {k: memory.get(k) for k in schema4.FIELDS}
    fb = not any(f.values())
    if fb:
        f["스타일·외형"] = fallback_text
    f["price_range"] = memory.get("price_range")
    return f, fb


_STR = {"anyOf": [{"type": "string"}, {"type": "null"}]}
_NUM = {"anyOf": [{"type": "number"}, {"type": "null"}]}
MEMORY_SCHEMA = {"type": "object", "additionalProperties": False, "required": schema4.FIELDS + ["price_range"],
                 "properties": {**{f: _STR for f in schema4.FIELDS},
                                "price_range": {"anyOf": [{"type": "array", "items": _NUM}, {"type": "null"}]}}}
HAIKU_PARAMS = {"max_tokens": 600, "temperature": 0.0, "reasoning": False, "response_format": "json_schema",
                "schema": MEMORY_SCHEMA}


def _haiku_call(messages):
    """OpenRouter 구조화 출력(json_schema, strict). 1차 실행에서 json_mode(json_object)는 Anthropic 경로에서 강제되지 않아
    Haiku 가 대화를 이어 쇼핑 챗봇 답변을 쓴 경우가 27%(632/2,346) 있었다. 스키마 강제로 메모리 JSON 만 나오게 한다."""
    import time
    from openai import OpenAI
    cl = OpenAI(api_key=config.OPENROUTER_API_KEY, base_url=config.OPENROUTER_BASE_URL, timeout=120, max_retries=4)
    last = None
    for attempt in range(4):
        try:
            resp = cl.chat.completions.create(
                model=config.LLM_FAST, messages=messages, max_tokens=600, temperature=0.0,
                response_format={"type": "json_schema", "json_schema": {"name": "memory", "strict": True,
                                                                         "schema": MEMORY_SCHEMA}},
                extra_body={"reasoning": {"enabled": False}})
            text = resp.choices[0].message.content or ""
            if not text.strip():
                raise RuntimeError(f"empty response (finish={resp.choices[0].finish_reason})")
            return text, {"resolved_model": getattr(resp, "model", config.LLM_FAST),
                          "usage": resp.usage.model_dump() if resp.usage else None}
        except Exception as e:  # 네트워크·429 등
            last = e
            time.sleep(2 * (attempt + 1))
    raise last


def run_haiku(dialogs, offline, log=print):
    """mt3: 대화별 3턴 메모리 (Haiku 5.5, 구조화 출력). 캐시: LLMCache("bmt_memory_haiku").cached().
    반환: ({dialog_id: [ {memory, parse_ok, text} x3 ]}, cache)."""
    from concurrent.futures import ThreadPoolExecutor
    cache = LLMCache("bmt_memory_haiku", offline=offline)
    mem = {d["dialog_id"]: empty_memory() for d in dialogs}
    out = {d["dialog_id"]: [] for d in dialogs}
    for t in (1, 2, 3):
        msgs = [tracker_messages(mem[d["dialog_id"]], d["turns"], t) for d in dialogs]
        uniq = {}
        for m in msgs:  # 같은 턴 안의 같은 입력은 한 번만 부른다
            uniq.setdefault(cache.key(config.LLM_FAST, m, HAIKU_PARAMS), m)
        with ThreadPoolExecutor(config.LLM_CONCURRENCY) as ex:
            got = dict(zip(uniq, ex.map(lambda m: cache.cached(config.LLM_FAST, m, HAIKU_PARAMS,
                                                               lambda m=m: _haiku_call(m)), uniq.values())))
        for d, m in zip(dialogs, msgs):
            r = got[cache.key(config.LLM_FAST, m, HAIKU_PARAMS)]
            mm, ok = parse_memory(r["text"], mem[d["dialog_id"]])
            mem[d["dialog_id"]] = mm
            out[d["dialog_id"]].append({"memory": mm, "parse_ok": ok, "text": r["text"]})
    log(f"mt3 memory cache (bmt_memory_haiku): hits={cache.hits} misses={cache.misses}")
    return out, cache


class QwenTracker:
    """mt4/mt5: Qwen3-8B 로컬 HF. 생성은 QWEN_BATCH 개씩 묶어서 하고, 대화마다 LLMCache.cached 로 저장한다."""

    def __init__(self, offline, log=print):
        self.cache = LLMCache("bmt_memory_qwen3_8b", offline=offline)
        self.offline = offline
        self.log = log
        self.dec = None

    def _decoder(self):
        if self.dec is None:
            from ihdec import IHDecQwen
            self.dec = IHDecQwen()
            self.log(f"tracker model: {self.dec.describe()}")
        return self.dec

    def free(self):
        if self.dec is not None:
            import torch
            del self.dec
            self.dec = None
            torch.cuda.empty_cache()

    @staticmethod
    def params(beta):
        p = {"decoder": "greedy" if beta is None else "ihdec", "max_new_tokens": MAX_NEW_TOKENS,
             "enable_thinking": False, "dtype": "bf16", "batch_size": QWEN_BATCH}
        if beta is not None:
            p.update({"beta": beta, "decay": 0.97, "delta_interval": 1, "priority": "system>user>assistant"})
        return p

    def run(self, dialogs, beta):
        """beta=None → 일반 greedy (mt4), 숫자 → IHDec (mt5). 반환: {dialog_id: [ {memory, ok, text, stats} x3 ]}."""
        from ihdec import MODEL_ID
        params = self.params(beta)
        mem = {d["dialog_id"]: empty_memory() for d in dialogs}
        out = {d["dialog_id"]: [] for d in dialogs}
        for t in (1, 2, 3):
            msgs = [tracker_messages(mem[d["dialog_id"]], d["turns"], t) for d in dialogs]
            keys = [self.cache.key(MODEL_ID, m, params) for m in msgs]
            todo = [i for i, k in enumerate(keys) if k not in self.cache.store]
            if todo and self.offline:
                raise RuntimeError(f"[offline] cache miss in bmt_memory_qwen3_8b: {len(todo)} (beta={beta}, turn {t})")
            gen = {}
            if todo:
                import time
                dec = self._decoder()
                for s in range(0, len(todo), QWEN_BATCH):
                    idx = todo[s:s + QWEN_BATCH]
                    t0 = time.perf_counter()
                    res = dec.generate_batch([msgs[i] for i in idx], beta=0.0 if beta is None else beta,
                                             max_new_tokens=MAX_NEW_TOKENS,
                                             mode="greedy" if beta is None else "ihdec")
                    sec = time.perf_counter() - t0
                    for i, r in zip(idx, res):
                        gen[i] = (r, sec / len(idx), len(idx))
                    self.log(f"  qwen beta={beta} turn {t}: {min(s + QWEN_BATCH, len(todo))}/{len(todo)} "
                             f"({sec:.1f}s / {len(idx)})")
            for i, d in enumerate(dialogs):
                if i in gen:
                    r, sec, n = gen[i]
                    rec = self.cache.cached(MODEL_ID, msgs[i], params,
                                            lambda r=r, sec=sec, n=n: (r["text"], {"latency_sec": sec,
                                                                                    "batch_n": n,
                                                                                    "stats": r["stats"]}))
                else:
                    rec = self.cache.cached(MODEL_ID, msgs[i], params, None)
                m, ok = parse_memory(rec["text"], mem[d["dialog_id"]])
                mem[d["dialog_id"]] = m
                out[d["dialog_id"]].append({"memory": m, "parse_ok": ok, "text": rec["text"],
                                            "stats": rec.get("stats")})
        return out

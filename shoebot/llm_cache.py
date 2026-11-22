"""LLM·VLM 호출 + 파일 캐시 (슈봇의 '판정 동결' 원칙).

- 키 = sha256(model, messages, params). 이미지(data URI)는 해시에 포함되지만 캐시 파일에는
  `<image sha256=...>`로만 저장해, 어떤 텍스트가 프롬프트에 들어갔는지 grep으로 확인할 수 있다.
- 캐시에 있으면 API를 부르지 않는다. offline=True인데 캐시에 없으면 에러.
- 최초 호출의 실측 지연시간(latency_sec)을 같이 저장한다. 재생할 때 이 값을 쓴다.
"""
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

from . import config

_locks = {}
_stores = {}
_glock = threading.Lock()


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _redact(messages):
    """data URI 이미지를 해시로 바꾼 사본 (캐시 저장용)."""
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, list):
            nc = []
            for part in c:
                if part.get("type") == "image_url":
                    url = part["image_url"]["url"]
                    nc.append({"type": "image", "sha256": _sha(url)})
                else:
                    nc.append(part)
            out.append({"role": m["role"], "content": nc})
        else:
            out.append(m)
    return out


class LLMCache:
    def __init__(self, module: str, offline: bool = False):
        self.module = module
        self.offline = offline
        self.path = os.path.join(config.CACHE, module + ".jsonl")
        os.makedirs(config.CACHE, exist_ok=True)
        with _glock:
            if self.path not in _stores:
                store = {}
                if os.path.exists(self.path):
                    with open(self.path, encoding="utf-8") as f:
                        for line in f:
                            if line.strip():
                                r = json.loads(line)
                                store[r["key"]] = r
                _stores[self.path] = store
                _locks[self.path] = threading.Lock()
        self.store = _stores[self.path]
        self.lock = _locks[self.path]
        self.client = None if offline else OpenAI(api_key=config.OPENROUTER_API_KEY,
                                                  base_url=config.OPENROUTER_BASE_URL,
                                                  timeout=120, max_retries=4)
        self.hits = 0
        self.misses = 0

    def key(self, model, messages, params):
        return _sha(json.dumps({"model": model, "messages": messages, "params": params},
                               ensure_ascii=False, sort_keys=True))

    def chat(self, model, messages, json_mode=False, max_tokens=800, temperature=0.0, reasoning=False):
        # reasoning=False: OpenRouter 기본값이면 Haiku/Sonnet 5.5가 보이지 않는 추론에 출력 토큰을 다 써서
        # 본문이 비는 경우가 있었다(2026-11-17 M1 첫 실행 219개 중 117개). 추론을 끄고 쓴다.
        params = {"max_tokens": max_tokens, "temperature": temperature, "json_mode": json_mode,
                  "reasoning": reasoning}
        k = self.key(model, messages, params)
        if k in self.store:
            self.hits += 1
            return self.store[k]
        if self.offline:
            raise RuntimeError(f"[offline] cache miss in {self.module}: {k}")
        self.misses += 1
        kw = dict(model=model, messages=messages, max_tokens=max_tokens, temperature=temperature,
                  extra_body={"reasoning": ({"effort": reasoning} if isinstance(reasoning, str)
                                            else {"enabled": bool(reasoning)})})
        if json_mode:
            kw["response_format"] = {"type": "json_object"}
        last = None
        for attempt in range(4):
            t0 = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(**kw)
                lat = time.perf_counter() - t0
                text = resp.choices[0].message.content or ""
                if not text.strip():
                    raise RuntimeError(f"empty response (finish={resp.choices[0].finish_reason})")
                break
            except Exception as e:  # 네트워크·429 등
                last = e
                time.sleep(2 * (attempt + 1))
        else:
            raise last
        rec = {
            "key": k, "module": self.module, "model": model,
            "resolved_model": getattr(resp, "model", model),
            "messages": _redact(messages), "params": params,
            "text": text, "latency_sec": lat,
            "usage": resp.usage.model_dump() if resp.usage else None,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with self.lock:
            self.store[k] = rec
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def chat_many(self, jobs, workers=None):
        """jobs: list of dict(kwargs for chat). 순서 보존."""
        workers = workers or config.LLM_CONCURRENCY
        with ThreadPoolExecutor(workers) as ex:
            return list(ex.map(lambda j: self.chat(**j), jobs))


def extract_json(text: str):
    import re
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except Exception:
        pass
    s, e = t.find("{"), t.rfind("}")
    if s != -1 and e > s:
        return json.loads(t[s:e + 1])
    s, e = t.find("["), t.rfind("]")
    if s != -1 and e > s:
        return json.loads(t[s:e + 1])
    raise ValueError("JSON not found: " + t[:200])


def image_part(png_or_jpg_bytes: bytes, mime: str = "image/png"):
    import base64
    return {"type": "image_url",
            "image_url": {"url": f"data:{mime};base64," + base64.b64encode(png_or_jpg_bytes).decode()}}

"""GuideCQR (arXiv 2407.12363, "Conversational Query Reformulation with the Guidance of Retrieved Documents",
학습 없음, 공개 코드 없음) 를 B-MT 상품 DB 에 맞춘 구현 (mt6, mt7).

mt6 = Q_baseline 만: Haiku 5.5 가 지금까지의 대화(U_1, A_1, …, U_t)를 독립적인 한국어 쇼핑 검색 질의 1개로 다시 쓴다
      (생략·지시어 풀기, 정정 반영, 사용자가 받아들이지 않은 추천 상품 속성은 넣지 않음, 브랜드 없음, 짧게).
      검색: 필드 = M1(Q_baseline), 원문 = Q_baseline → e3 하이브리드.
mt7 = GuideCQR 전체 (mt6 위에):
  1. 1차 검색: 상품(옷) 단위 e3 점수 (필드 = M1(Q_baseline), 원문 = Q_baseline) → 상위 50개 상품
  2. 재정렬 (편향 줄이기): 50개를 cos(8B(Q_baseline), 8B(레코드 전체 텍스트)) 로 다시 정렬 → 상위 10개 문서
  3. 키워드 (KeyBERT 방식, 새 모델 없음): 재정렬 상위 n=4 문서마다, 가격을 뺀 필드의 쉼표 구들을 후보로
     cos(8B(구), 8B(그 레코드 전체 텍스트)) 상위 m=5 개
  4. 예상 답 (적응: 읽기 모델을 넣지 않음): 상위 k=4 문서마다 그 문서의 스타일·외형 필드 텍스트 1개
  5. 필터 (논문 식): QueryScore = 10·cos(8B(U_t), 8B(후보)), HistoryScore = 10·max_{i<t} cos(8B(U_i), 8B(후보))
     (t=1 이면 HistoryScore = QueryScore), FilterScore = (QueryScore + HistoryScore)/2 ≥ τ 인 후보만 남김.
     키워드·예상 답에 같은 τ 하나 (논문의 임계값 2개를 1개로 단순화), τ ∈ {4, 5, 6} 은 B-MT val 최종 턴 T2I R@10 으로 선택.
  6. Q_final = Q_baseline + 남은 키워드 + 남은 예상 답 (중복 제거, 순서 유지, 공백으로 이어붙임).
     검색: 필드 = M1(Q_baseline) (mt6 과 같음), 원문 = Q_final → e3 (확장은 원문 유사도 쪽에만 들어간다).
캐시: Haiku 재작성 → data/cache/bmt_cqr.jsonl, M1 → bmt_m1.jsonl (기존 M1 경로).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shoebot import config, schema4  # noqa: E402
from shoebot.llm_cache import LLMCache  # noqa: E402

TAU_CANDIDATES = [4, 5, 6]
N_FIRST, N_RERANK, N_KW_DOCS, M_KW, K_ANS = 50, 10, 4, 5, 4
KW_FIELDS = [f for f in schema4.FIELDS if f != "가격"]

P_CQR = """당신은 패션 쇼핑 챗봇의 검색 질의 재작성기입니다.
아래 [대화]를 보고, 사용자가 마지막 말까지 원하는 상품을 찾는 독립적인 한국어 검색 질의 1개로 다시 쓰세요.

규칙:
- 생략된 말과 지시어("그거", "1번처럼", "그거보다 밝은 색" 등)는 뜻을 풀어서 쓴다.
- 사용자가 정정한 조건(예: "빨간색 말고 초록색")은 고친 값만 쓴다.
- 챗봇이 추천한 상품의 속성은 사용자가 그것을 원한다고 분명히 받아들인 경우에만 넣는다.
- 사용자가 말한 조건(아이템 종류, 색·형태 등 외형, 예산, 사이즈, 핏·착용감, 기능·용도, 대상)은 빠뜨리지 않고, 말하지 않은 조건은 더하지 않는다.
- 브랜드명·제품명은 쓰지 않는다. 짧은 한 줄(60자 이내)로, 질의만 출력한다.

[대화]
{dialog}"""


def dialog_text(d, t):
    return "\n".join(("사용자: " if x["role"] == "user" else "챗봇: ") + x["text"] for x in d["turns"][: 2 * t - 1])


def cqr_job(d, t):
    return dict(model=config.LLM_FAST, json_mode=False, max_tokens=200,
                messages=[{"role": "user", "content": P_CQR.format(dialog=dialog_text(d, t))}])


def parse_cqr(text):
    """첫 번째 비어 있지 않은 줄, 따옴표·머리말 제거. 반환: (질의 또는 None)."""
    for line in (text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        for pre in ("검색 질의:", "검색질의:", "질의:", "검색어:"):
            if s.startswith(pre):
                s = s[len(pre):].strip()
        s = s.strip("\"'“”‘’`* ").strip()
        if s:
            return s
    return None


def user_concat(d, t):
    return " ".join(x["text"] for x in d["turns"][: 2 * t - 1] if x["role"] == "user")


def run_cqr(dialogs, offline, log=print):
    """대화별 3턴 Q_baseline. 반환: ({dialog_id: [ {q, ok, text} x3 ]}, cache). 같은 입력은 한 번만 부른다."""
    cache = LLMCache("bmt_cqr", offline=offline)
    jobs = {}
    for d in dialogs:
        for t in (1, 2, 3):
            j = cqr_job(d, t)
            jobs.setdefault(j["messages"][0]["content"], j)
    keys = list(jobs)
    recs = dict(zip(keys, cache.chat_many([jobs[k] for k in keys])))
    out = {}
    for d in dialogs:
        out[d["dialog_id"]] = []
        for t in (1, 2, 3):
            r = recs[cqr_job(d, t)["messages"][0]["content"]]
            q = parse_cqr(r["text"])
            out[d["dialog_id"]].append({"q": q if q else user_concat(d, t), "ok": q is not None, "text": r["text"]})
    log(f"GuideCQR Q_baseline cache (bmt_cqr): unique={len(keys)} hits={cache.hits} misses={cache.misses}")
    return out, cache


def phrases(record):
    out = []
    for f in KW_FIELDS:
        for p in (record.get(f) or "").split(","):
            p = p.strip()
            if p and p not in out:
                out.append(p)
    return out


class Expander:
    """분할(S = exp_b Split) 하나의 키워드·예상 답 후보 임베딩을 미리 계산해 두고, 대화·턴마다 후보와 FilterScore 를 만든다."""

    def __init__(self, S, enc, split):
        self.S = S
        self.ph = [phrases(it["record"]) for it in S.items]
        flat = sorted({p for ps in self.ph for p in ps})
        self.ph_idx = {p: i for i, p in enumerate(flat)}
        self.E_ph = enc.encode(flat, cache_name=f"bmt_{split}_cqr_phrases")
        self.ans = [it["record"].get("스타일·외형") for it in S.items]
        ans_flat = sorted({a for a in self.ans if a})
        self.ans_idx = {a: i for i, a in enumerate(ans_flat)}
        self.E_ans = enc.encode(ans_flat, cache_name=f"bmt_{split}_cqr_answers")
        self.enc, self.split = enc, split

    def candidates(self, s_items, raw_qb):
        """s_items [Nitems] 1차 점수, raw_qb [D] Q_baseline 임베딩 → (top50 상품, 재정렬 top10, 후보 목록).
        후보: {"kind": keyword|answer, "text", "item_id", "doc_rank", "emb"} — 키워드(문서 1..4, 문서 안 점수순) 다음 예상 답."""
        S = self.S
        top50 = np.argsort(-s_items, kind="stable")[:N_FIRST]
        rr = top50[np.argsort(-(S.d_full[top50] @ raw_qb), kind="stable")][:N_RERANK]
        cands = []
        for r, j in enumerate(rr[:N_KW_DOCS]):
            ps = self.ph[j]
            if not ps:
                continue
            E = self.E_ph[[self.ph_idx[p] for p in ps]]
            sc = E @ S.d_full[j]
            for k in np.argsort(-sc, kind="stable")[:M_KW]:
                cands.append({"kind": "keyword", "text": ps[k], "item_id": S.items[j]["item_id"], "doc_rank": r + 1,
                              "kw_score": float(sc[k]), "emb": E[k]})
        for r, j in enumerate(rr[:K_ANS]):
            a = self.ans[j]
            if a:
                cands.append({"kind": "answer", "text": a, "item_id": S.items[j]["item_id"], "doc_rank": r + 1,
                              "emb": self.E_ans[self.ans_idx[a]]})
        return top50, rr, cands

    @staticmethod
    def filter_scores(cands, u_embs):
        """u_embs [t, D] = U_1..U_t 임베딩. QueryScore = 10·cos(U_t, c), HistoryScore = 10·max_{i<t} cos(U_i, c)."""
        if not cands:
            return
        C = np.stack([c["emb"] for c in cands])
        q = 10 * (C @ u_embs[-1])
        h = 10 * (C @ u_embs[:-1].T).max(1) if len(u_embs) > 1 else q
        for c, a, b in zip(cands, q, h):
            c["query_score"], c["history_score"], c["filter_score"] = float(a), float(b), float((a + b) / 2)

    @staticmethod
    def final_query(qb, cands, tau):
        """반환: (Q_final, 남은 텍스트 목록, 남은 키워드 수, 남은 예상 답 수). 중복·Q_baseline 과 같은 텍스트는 뺀다."""
        kept, n_kw, n_ans = [], 0, 0
        for c in cands:
            if c["filter_score"] >= tau and c["text"] not in kept and c["text"] != qb:
                kept.append(c["text"])
                n_kw += c["kind"] == "keyword"
                n_ans += c["kind"] == "answer"
        return " ".join([qb] + kept), kept, n_kw, n_ans

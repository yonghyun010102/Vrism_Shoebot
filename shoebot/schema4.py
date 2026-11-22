"""4필드 의류 스키마와 필드 가중치 (질의·상품 데이터 공통 구조화).

근거: 신발 커뮤니티 사용자 니즈 속성 빈도표 (전체 619건, 사용자 제공). 신발 속성을 의류 전반으로 넓혀 4개 필드로 묶었다.

| 필드 | 묶은 신발 속성 (빈도) | 의류 전반으로 확장한 내용 |
| 가격 | 예산/가격 107 → 107 | 상품: 판매가(원) / 질의: 예산 범위 |
| 핏·착용감 | 발볼 141, 사이즈 55, 착용감/편안함 55, 아치 지지 17, 발등 높이 15 → 283 | 핏(슬림·레귤러·오버), 사이즈(범위), 기장, 신축성, 편안함 |
| 기능·용도 | 쿠션 100, 등산 난이도 49, 사용자 유형 31, 방수 28, 무게 27, 접지력 25 → 260 | 소재 기능(방수·보온·통기·경량·쿠션·그립), 활동·상황, 대상 사용자 |
| 스타일·외형 | 스타일/디자인 22 → 22 | 아이템 종류, 색상, 패턴, 형태, 디테일, 스타일 무드 |
(브랜드 382·특정 제품명 188: 실험 A는 첫 필드 "브랜드·가격"에 포함, 실험 B는 사진으로 알 수 없어 제외. configure() 참고)

가중치 메소드 (빈도 사전 × 데이터 신뢰도 가중, frequency-prior × provenance field weighting):
  p_f = 필드 f 빈도 / 전체 빈도                      ← 사용자가 그 필드를 얼마나 자주 찾는가 (표)
  c_f = 1 (상품 쪽 값이 사진·주어진 상품 정보로 확인된 필드) / γ (M2가 추정해 채운 필드)
                                                      ← 상품 쪽 값을 얼마나 믿을 수 있는가
  w_f(α, γ) = p_f^α · c_f    α = 0 → 균등, α = 1 → 빈도 그대로, 0.5 → 완화
  score(q, d) = Σ_{f ∈ F(q)∩F(d)} w_f · cos(e_q,f , e_d,f) / Σ_{f ∈ F(q)∩F(d)} w_f
  가격 필드는 숫자로 비교한다 (price_sim): 질의 예산 범위 [lo, hi] 안이면 1, 밖이면 벗어난 비율 r 만큼
  1 - 2·min(1, r) (r = 거리 / 넘어선 경계값). 질의나 상품에 숫자가 없으면 텍스트 cos 로 대신한다.
  F(·) = 값이 있는 필드. 질의가 언급한 필드만 점수에 들어가고, 사용자들이 자주 찾는 필드일수록 크게 반영된다.
  α, γ는 검증 데이터에서만 고른다(ALPHA_CANDIDATES, GAMMA_CANDIDATES).
"""
import numpy as np

FIELDS = ["가격", "핏·착용감", "기능·용도", "스타일·외형"]
PRICE = FIELDS.index("가격")
FIELD_SOURCE = {
    "가격": {"예산/가격": 107},
    "핏·착용감": {"발볼": 141, "사이즈": 55, "착용감/편안함": 55, "아치 지지": 17, "발등 높이": 15},
    "기능·용도": {"쿠션": 100, "등산 난이도": 49, "사용자 유형": 31, "방수": 28, "무게": 27, "접지력/그립": 25},
    "스타일·외형": {"스타일/디자인": 22},
}
EXCLUDED = {"브랜드": 382, "특정 제품명": 188}  # B(기본)에서 제외. A는 configure(brand=True)로 첫 필드에 포함
FIELD_COUNTS = {f: sum(v.values()) for f, v in FIELD_SOURCE.items()}
FIELD_DESC = {
    "가격": "가격·예산",
    "핏·착용감": "핏(슬림/레귤러/오버 등), 사이즈(범위), 기장, 신축성, 착용감·편안함",
    "기능·용도": "소재 기능(방수·보온·통기·경량·쿠션·그립 등), 활동·상황(출근·운동·등산·일상 등), 대상 사용자",
    "스타일·외형": "아이템 종류, 색상, 패턴, 형태, 디테일, 스타일 무드",
}
ALPHA_CANDIDATES = [0.0, 0.5, 1.0]
GAMMA_CANDIDATES = [0.0, 0.5, 1.0]  # 1.0 = 신뢰도 구분 없음


NUMERIC_PRICE = True  # 첫 필드가 가격만일 때(B) 숫자 비교


def configure(brand):
    """데이터셋별 첫 필드. brand=True (A, FashionGen: 브랜드·제품명이 실제 상품 정보로 있음) → "브랜드·가격"
    (빈도표의 브랜드·제품명 포함, 텍스트 cos 비교). brand=False (B: 사진으로 알 수 없음) → "가격" (숫자 비교)."""
    global NUMERIC_PRICE
    old = FIELDS[0]
    new = "브랜드·가격" if brand else "가격"
    FIELDS[0] = new
    FIELD_SOURCE.pop(old)
    FIELD_SOURCE[new] = ({"브랜드": 382, "특정 제품명": 188, "예산/가격": 107} if brand else {"예산/가격": 107})
    FIELD_COUNTS.clear()
    FIELD_COUNTS.update({f: sum(FIELD_SOURCE[f].values()) for f in FIELDS})
    FIELD_DESC.pop(old)
    FIELD_DESC[new] = "브랜드, 제품명, 가격·예산" if brand else "가격·예산"
    NUMERIC_PRICE = not brand


def prior():
    tot = sum(FIELD_COUNTS.values())
    return np.array([FIELD_COUNTS[f] / tot for f in FIELDS])


def weights(alpha, gamma=1.0, observed=None):
    """observed: 상품 쪽 값이 관측(사진·주어진 정보)인 필드 집합. None 이면 전부 관측으로 본다."""
    c = np.array([1.0 if (observed is None or f in observed) else gamma for f in FIELDS])
    return prior() ** alpha * c


def clean(v):
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        v = ", ".join(str(x) for x in v if x)
    if isinstance(v, dict):
        v = ", ".join(f"{k} {x}" for k, x in v.items() if x)
    v = str(v).strip()
    return v if v and v.lower() not in ("null", "none", "-", "없음", "n/a") else None


def normalize_record(raw):
    """LLM JSON → {필드: 문자열 또는 None} (필드 순서 고정)."""
    raw = raw if isinstance(raw, dict) else {}
    return {f: clean(raw.get(f)) for f in FIELDS}


def field_text(f, v):
    return f"{f}: {v}"


def record_text(rec):
    return " / ".join(field_text(f, rec[f]) for f in FIELDS if rec.get(f))


def krw_text(p):
    return f"{int(p):,}원"


def price_sim(q_rng, d_price):
    """q_rng [Nq,2] (원, nan = 열린 경계), d_price [Nd] (원, nan = 없음) → (S [Nq,Nd], valid [Nq,Nd])."""
    q_rng = np.asarray(q_rng, dtype=np.float64).reshape(-1, 2)
    p = np.asarray(d_price, dtype=np.float64)[None, :]
    has_q = ~(np.isnan(q_rng[:, 0]) & np.isnan(q_rng[:, 1]))
    lo = np.nan_to_num(q_rng[:, :1], nan=0.0)
    hi = np.where(np.isnan(q_rng[:, 1:]), np.inf, q_rng[:, 1:])
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.where(p < lo, lo - p, np.where(p > hi, p - hi, 0.0))
        ref = np.where(p < lo, lo, np.where(p > hi, hi, 1.0))
        s = 1 - 2 * np.minimum(1.0, d / np.maximum(ref, 1.0))
    valid = has_q[:, None] & ~np.isnan(p)
    return np.where(valid, s, 0.0).astype(np.float32), valid


def query_price_range(fields):
    r = fields.get("price_range") if isinstance(fields, dict) else None
    return [np.nan if x is None else float(x) for x in r] if r else [np.nan, np.nan]


def weighted_scores(q_emb, q_mask, d_emb, d_mask, w, price=None):
    """q_emb [Nq,4,D], q_mask [Nq,4] (bool), d_emb [Nd,4,D], d_mask [Nd,4], w [4] → S [Nq,Nd].
    임베딩은 L2 정규화되어 있다고 가정 (내적 = cos).
    price = (q_rng [Nq,2], d_price [Nd]) 이면 가격 필드는 둘 다 숫자가 있을 때 price_sim 으로 바꾼다."""
    num = np.zeros((q_emb.shape[0], d_emb.shape[0]), dtype=np.float32)
    den = np.zeros_like(num)
    for k in range(len(FIELDS)):
        both = np.outer(q_mask[:, k], d_mask[:, k]).astype(np.float32)
        if not both.any():
            continue
        sim = q_emb[:, k] @ d_emb[:, k].T
        if k == PRICE and price is not None and NUMERIC_PRICE:
            ps, valid = price_sim(*price)
            sim = np.where(valid, ps, sim)
        num += w[k] * both * sim
        den += w[k] * both
    return np.where(den > 0, num / np.maximum(den, 1e-9), -1.0)

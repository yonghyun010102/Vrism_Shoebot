"""M2. 이미지 기반 상품 데이터 증강 + 4필드 구조화 (슈봇: 상품 이미지 image2text 증강)

증강 1 (상품·옷): 상품/옷 사진 + 텍스트 단서(FashionGen 상품 정보 또는 Flickr30K Entities clothing 구절)
            → schema4 4필드 상품 레코드. 외형은 사진에서, 사진·텍스트로 알 수 없는 기능·착용감·가격은
            그 상품에 그럴듯한 값으로 추정해 채운다. M2 는 브랜드·제품명을 쓰지 않는다.
            첫 필드: A = "브랜드, 제품명, MSRP × config.USD_KRW 원" (코드가 상품 정보로 채움, 관측),
                     B = M2가 추정한 판매가 하나 (원).
증강 2 (사람): 사람 사진(박스 영역) + Entities people 구절 → 사용자 프로필 (실험 B 질의 생성용).
모델: anthropic/claude-sonnet-5.5 (reasoning low). 캐시: data/cache/m2_struct4.jsonl
"""
import io

from . import config, schema4
from .llm_cache import LLMCache, extract_json, image_part

# M2 프롬프트의 필드 설명은 가격 변형으로 고정한다 (A의 브랜드·제품명·판매가는 M2가 아니라 코드가 상품 정보에서 채움)
FIELD_SPEC = "\n".join(f'- "{f}": {d}' for f, d in [("가격", "가격·예산")] + [(f, schema4.FIELD_DESC[f]) for f in schema4.FIELDS[1:]])

PROMPT_PRODUCT = """당신은 쇼핑몰 상품 데이터를 만드는 담당자입니다. 사진과 상품 정보를 보고 이 상품의 레코드를
아래 필드로 작성해 JSON으로 출력하세요.

필드:
{spec}

규칙:
- "가격"은 null로 둔다 (판매가는 따로 채운다). 브랜드·제품명은 어디에도 쓰지 않는다.
- 스타일·외형: 사진에서 확인되는 아이템 종류, 색상, 형태, 소재감, 디테일을 쓴다 (맨 앞은 아이템 종류).
- 핏·착용감, 기능·용도처럼 사진과 정보로 알 수 없는 내용은 이 상품에 그럴듯한 값으로 추정해 채운다.
  핏·착용감에는 판매하는 사이즈 범위를 넣는다 (예: "230~290mm", "S~XL").
- 각 필드는 짧은 한국어 구 2~5개를 쉼표로 이은 문자열. JSON 외 텍스트 금지.

상품 정보:
{info}"""

PROMPT_CLOTHING = """당신은 쇼핑몰 상품 데이터를 만드는 담당자입니다. 사진은 한 사람이 착용한 옷 하나를 보여 줍니다
(사진 속 빨간 테두리 안). 사람들이 쓴 이 옷의 설명 구절과 사진을 보고, 이 옷을 상품으로 판다고 생각하고
상품 레코드를 아래 필드로 작성해 JSON으로 출력하세요.

필드:
{spec}

규칙:
- 스타일·외형: 사진에서 확인되는 아이템 종류, 색상, 패턴, 형태, 소재감, 디테일 (맨 앞은 아이템 종류).
  설명 구절과 사진이 다르면 사진을 따른다.
- 브랜드·제품명은 어디에도 쓰지 않는다.
- "가격": 이 옷의 그럴듯한 판매가 하나를 원 단위 정수로 추정한다 (예: 39000). 범위가 아니라 숫자 하나.
- 핏·착용감, 기능·용도처럼 사진으로 알 수 없는 내용은 이 옷에 그럴듯한 값으로 추정해 채운다.
  핏·착용감에는 판매하는 사이즈 범위를 넣는다 (예: "S~XL", "230~280mm", "프리사이즈").
- 추가로 "category" 키에 다음 중 하나를 쓴다: shoes, top, bottom, outerwear, dress, hat, bag, accessory, other
- 가격 외 필드는 짧은 한국어 구 2~5개를 쉼표로 이은 문자열. JSON 외 텍스트 금지.

이 옷의 설명 구절: {phrases}"""

PROMPT_PERSON = """사진의 빨간 테두리 안 사람을 쇼핑 챗봇 사용자라고 생각하고, 사진과 설명 구절을 바탕으로
사용자 프로필을 JSON으로 작성하세요.

키:
- "성별·연령대": 겉보기로 추정 (예: "20대 여성", "어린이 남아")
- "스타일 성향": 지금 옷차림에서 드러나는 스타일 (예: 캐주얼, 스포티, 포멀)
- "활동·상황": 사진에서 하고 있는 활동이나 있는 장소 (예: 등산 중, 거리 공연, 출근길)
- "착장 요약": 지금 입고 있는 옷·신발·소품을 짧게 나열
인종, 국적, 외모 평가, 체형은 쓰지 않는다. 각 값은 짧은 한국어 구. JSON 외 텍스트 금지.

이 사람의 설명 구절: {phrases}"""


def _int_price(v):
    if isinstance(v, (int, float)) and v > 0:
        return int(v)
    if isinstance(v, str):
        import re
        d = re.sub(r"[^0-9]", "", v.split("~")[0])
        if d:
            n = int(d)
            if "만" in v and n < 10000:
                n *= 10000
            return n or None
    return None


def crop_with_box(img_path, boxes, pad=0.25, min_side=160):
    """여러 박스의 합집합 영역을 여백을 두고 잘라, 원래 박스에 빨간 테두리를 그려 JPEG bytes로."""
    from PIL import Image, ImageDraw
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    if boxes:
        x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
        x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    else:
        x0, y0, x1, y1 = 0, 0, W, H
    d = ImageDraw.Draw(im)
    for b in boxes:
        d.rectangle(b, outline=(255, 0, 0), width=max(2, W // 200))
    w, h = x1 - x0, y1 - y0
    px, py = max(w * pad, (min_side - w) / 2, 0), max(h * pad, (min_side - h) / 2, 0)
    c = im.crop((max(0, int(x0 - px)), max(0, int(y0 - py)), min(W, int(x1 + px)), min(H, int(y1 + py))))
    buf = io.BytesIO()
    c.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class Struct4Augmenter:
    def __init__(self, offline=False):
        self.cache = LLMCache("m2_struct4", offline=offline)

    def _job(self, img_bytes, mime, text):
        return dict(model=config.VLM, json_mode=True, max_tokens=3000, reasoning="low",
                    messages=[{"role": "user", "content": [image_part(img_bytes, mime), {"type": "text", "text": text}]}])

    def _records(self, recs):
        out = []
        for r in recs:
            try:
                raw = extract_json(r["text"])
            except Exception:
                raw = {}
            if isinstance(raw, list):
                raw = next((d for d in raw if isinstance(d, dict)), {})
            price = raw.get("가격") if isinstance(raw, dict) else None
            raw = {k: v for k, v in raw.items() if k != "가격"} if isinstance(raw, dict) else {}
            rec = schema4.normalize_record(raw)
            rec["category"] = raw.get("category") or None
            rec["price_krw"] = _int_price(price)
            rec[schema4.FIELDS[0]] = schema4.krw_text(rec["price_krw"]) if rec["price_krw"] else None
            out.append(rec)
        return out

    def products(self, images, infos, prices_krw, brand_names=None, mime="image/png"):
        """FashionGen 상품: images(bytes), infos(str: 카테고리·성별·영문 설명, 브랜드·제품명 제외),
        prices_krw: 주어진 MSRP 를 원화로 바꾼 판매가 (관측값, 코드가 가격 필드에 넣는다)."""
        recs = self._records(self.cache.chat_many(
            [self._job(b, mime, PROMPT_PRODUCT.format(spec=FIELD_SPEC, info=i)) for b, i in zip(images, infos)]))
        for k, (r, p) in enumerate(zip(recs, prices_krw)):
            r["price_krw"] = int(p)
            bn = f"{brand_names[k]}, " if brand_names else ""  # A (a)안: 브랜드·제품명은 관측값을 그대로
            r[schema4.FIELDS[0]] = bn + schema4.krw_text(p)
        return recs

    def clothing(self, crops, phrases):
        """Flickr30K Entities clothing 엔티티: crops(JPEG bytes, 박스 표시), phrases(list[str])."""
        return self._records(self.cache.chat_many(
            [self._job(c, "image/jpeg", PROMPT_CLOTHING.format(spec=FIELD_SPEC, phrases=" / ".join(p)))
             for c, p in zip(crops, phrases)]))

    def people(self, crops, phrases):
        recs = self.cache.chat_many([self._job(c, "image/jpeg", PROMPT_PERSON.format(phrases=" / ".join(p)))
                                     for c, p in zip(crops, phrases)])
        out = []
        for r in recs:
            try:
                raw = extract_json(r["text"])
            except Exception:
                raw = {}
            out.append({k: schema4.clean(raw.get(k)) if isinstance(raw, dict) else None
                        for k in ["성별·연령대", "스타일 성향", "활동·상황", "착장 요약"]})
        return out

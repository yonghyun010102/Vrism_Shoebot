"""공통 설정: 경로, OpenRouter 키, 모델 ID."""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")
CACHE = os.path.join(DATA, "cache")
RESULTS = os.path.join(ROOT, "results")

# OpenRouter 키는 저장소에 넣지 않는다. 환경 변수로 준다 (캐시 재생 --offline 평가에는 필요 없음).
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "<YOUR_OPENROUTER_API_KEY>")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

LLM_FAST = "anthropic/claude-haiku-5.5"  # M1 질의 구조화, 실험 A val 질의 생성
VLM = "anthropic/claude-sonnet-5.5"      # M2 상품 레코드, 실험 B 프로필·질의 생성·자동 검수 (이미지 입력)
USD_KRW = 1400  # FashionGen MSRP(USD) → 원화 판매가 환산 고정값

EMBED_MODEL = ("Qwen/Qwen3-VL-Embedding-8B", "2c4565515e0f265c6511776e7193b22c0968ddc7")
DOC_INSTRUCTION = "Represent the user's input."  # 질의·상품 공통 (Qwen3-VL-Embedding instruction)

LLM_CONCURRENCY = int(os.environ.get("VRIZM_LLM_CONC", "8"))

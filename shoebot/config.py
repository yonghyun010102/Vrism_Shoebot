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

# 데이터 생성(번역·합성·판정)용 로컬 모델: vLLM 서버(.venv-vllm, scripts/serve_local_llm.sh)의 served-model-name.
# 이름에 HF revision 을 넣어 캐시 키에 모델 버전이 남게 한다.
LOCAL_LLM = "Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0"
LOCAL_CONCURRENCY = int(os.environ.get("VRIZM_LOCAL_CONC", "96"))

# 멀티턴 상태 추적기(IHDec 적용) 로컬 모델: 순수 트랜스포머(Qwen3ForCausalLM). Qwen3.8-27B는 선형 어텐션
# 혼합 구조라 IHDec 의 어텐션 열 차단(역할 제거)을 쓸 수 없다.
TRACKER_LLM = ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218")
HF_MODELS_DIR = os.environ.get("VRIZM_HF_MODELS", os.path.expanduser("~/hf_models"))  # 리비전 고정 로컬 사본

# 임베딩 인코더 후보 (백본 비교·학습). 8B 가 최종 채택.
EMBED_MODELS = {
    "8B": EMBED_MODEL,
    "2B": ("Qwen/Qwen3-VL-Embedding-2B", "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda"),
}
KALM_MODEL = ("HIT-TMG/KaLM-embedding-multilingual-mini-instruct-v1", "a47218f99a6a455ee1f935ee49f501368ab17c2a")  # 1차년도 백본 (텍스트 전용, prompt 없음)
FASHIONCLIP_MODEL = ("patrickjohncyh/fashion-clip", "7e3ba62ce16b379a1ab479346b66f192e76f51b7")  # CLIP ViT 계열 대표 (영문 텍스트 인코더)

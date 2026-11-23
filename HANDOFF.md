# 인수인계: Vrism Shoebot 2차년도 실험 (2026-11-23 기준)

다음 Claude Code 세션과 연구자가 새 서버에서 이어서 작업하기 위한 문서입니다.
이 저장소의 코드가 "최종 채택본"이고, 이전 서버에만 남은 자료와 지금까지의 결정 이력은 이 문서에 적었습니다.

**지금 상태 (2026-11-24 갱신):** 최종 시스템이 두 목표를 모두 넘었습니다. 이어서 연구자 지시로, 사업계획서에 있지만 빠졌던 항목
(Recall@K·MRR@K, 백본 비교, 한국어 캡션·대화 fine-tuning, 개인화 데이터 합성·Personalization score, 멀티턴 + IHDec, GuideCQR)을
B300 서버에서 모두 구현해 같은 평가셋에서 비교했습니다. 내용과 결과는 **11장**과 `docs/plan_alignment.md`에 있습니다.

---

## 1. 과제와 목표

KEIT 과제(중앙대, 실제 서비스 "슈봇 2.0" 신발 추천)의 2차년도 정량 목표 2개를 벤치마크 실험으로 달성하고 증빙하는 일입니다.
결과는 단계 보고서의 [추진 실적]과 공인시험(현장 입회 검증)에 그대로 쓰입니다. 그래서 **재현 가능성과 출력 로그**가 가장 중요합니다.

| 실험 | 지표 | 목표 | 데이터 |
| --- | --- | --- | --- |
| A. Multimodal 추천(검색) 정확도 | T2I·I2T R@10 평균 | ≥ 0.8 (1차년도 실적 0.7169) | FashionGen 운동화 219개 (1차년도와 같은 부분집합) |
| B. 사용자 선호도 기반 검색 정확도 | T2I R@10, 평균 검색 시간 | ≥ 0.9, ≤ 30초 | Flickr30K 1K test (이미지 1,000장이 후보 풀) |

- Recall@10 = (1/N) Σ 1[정답 ∈ Top-10] (1차년도와 같은 정의).
- 연구자 지시: **A는 T2I가 주 지표이고 I2T는 추가 성능**으로 보고합니다. **B는 T2I가 주 지표**입니다.
- 검색 시간 = 질의 입력 → 파싱 → 인코딩 → 검색 → Top-10 반환. 인덱스 구축·상품 데이터 생성은 제외합니다. GPU 이름을 로그에 남깁니다(제안서 기준 장비는 A6000).
- 원래 지시문은 "슈봇 구성요소(M1~M4)가 들어간 설정에서" 목표를 넘겨야 보고서에 쓸 수 있다고 정했습니다.

## 2. 반드시 지킬 원칙 (연구자 지시)

- **가중치·하이퍼파라미터는 val에서만 고릅니다.** test는 학습, few-shot, 선택에 쓰지 않습니다. 후보는 3~5개 안에서만 고르고 그리드 서치는 하지 않습니다.
- **다중 시드, 신뢰구간, 유의성 검정, 부트스트랩은 하지 않습니다.** 설정마다 한 번만 돌립니다.
- **숫자는 손으로 고치지 않습니다.** 모든 숫자는 로그와 metrics.json에서 나와야 합니다. 로그는 경로 가리기 같은 편집만 허용됩니다.
- **질의는 검색 결과를 보고 고르거나 지우지 않습니다.** 필터는 생성 단계의 규칙과 자동 검수로만 합니다.
- **모든 LLM·VLM 호출은 캐시합니다.** 재실행 때 API를 다시 부르지 않고 같은 숫자가 나와야 합니다(슈봇의 "판정 동결" 원칙).
- **1차년도 코드와 숫자(0.7169)는 바꾸지 않습니다.** 0.7169는 다시 돌리지 않고 노트북 출력 로그 값을 인용합니다. 1차년도 파싱 결과가 캐시돼 있지 않아 다시 부르면 값이 달라질 수 있기 때문입니다.
- **정한 행 외의 ablation은 실행하지 않습니다.** 필요해 보이면 아이디어로만 기록합니다.
- **환경은 작업 전용 venv/conda로 만듭니다.** 공유·고정된 conda env에 설치하지 않습니다.
- **OpenRouter 키는 저장소에 넣지 않습니다.** 환경 변수 `OPENROUTER_API_KEY`로 줍니다. 이전 서버에서는 연구자 지시로 코드에 하드코딩했지만, 공개 저장소에서는 가렸습니다.
- **소통:** 연구자는 한국어로, 쉬운 말과 숫자 중심 보고를 선호합니다. 지나치게 보수적으로 멈추지 말고 진행하되, 비용이 크거나 되돌리기 어려운 일은 먼저 묻습니다.

## 3. 1차년도 파이프라인 (기준점)

| 항목 | 내용 |
| --- | --- |
| 0.7169 진입점 | `year1/sneakers_recommendation_final.ipynb` 출력 로그 `Recall@10 (parsed query 기반): 0.7169` |
| 질의 | `sneakers_with_synthetic_queries.xlsx`의 한국어 합성 질의 219개 (상품당 1개, 노션 기록상 GPT-5.1로 생성) |
| 파싱 | `anthropic/claude-sonnet-4.5`가 6슬롯(용도·난이도·기능·사용자특성·가격·기타)으로 파싱. few-shot 6개는 등산화 질의(`Rq_train.json`/`K_train.json`)에서 text-embedding-3-large 유사도로 고름 |
| 임베딩·검색 | `HIT-TMG/KaLM-embedding-multilingual-mini-instruct-v1`, L2 정규화 + FAISS `IndexFlatIP` |
| 검색 대상 | 한국어 상품 텍스트 219개(브랜드·카테고리·이름·성별 + Gemini 2.5 Flash 번역 설명). **텍스트↔텍스트 검색이고 이미지는 안 씀** |
| Top-10 이후 | `google/gemini-2.5-pro`가 Top-10 중 3개 추천 (지표에는 미포함) |
| 참고값 | 파싱 없이 원문 질의 + KaLM = T2I 0.7763 (`year1/sneakers_recommendation.ipynb`) |

- 태그 필터는 FashionGen 경로에 없습니다. K-Village 등산화 데모(`year1/shoes_recommendation/`)에만 있습니다.
- 1차년도 노트북 세 곳에 API 키가 평문으로 있습니다. **`year1/` 폴더는 GitHub에 올리면 안 됩니다.**

## 4. 최종 2차년도 시스템 (이 저장소)

| 구성 | 내용 |
| --- | --- |
| 인코더 | `Qwen/Qwen3-VL-Embedding-8B` @ `2c4565515e0f265c6511776e7193b22c0968ddc7`, **텍스트 모드**, bf16, 배치 16, instruction "Represent the user's input." |
| M1 질의 구조화 (온라인) | `anthropic/claude-haiku-5.5`, temperature 0, few-shot 없음. 질의 → 4필드 JSON + `price_range` [하한, 상한] 원 |
| M2 상품 레코드 (오프라인) | `anthropic/claude-sonnet-5.5`, 추론 low. 상품 사진 + 텍스트 단서 → 4필드 레코드. 사진으로 알 수 없는 착용감·기능·가격은 추정해 채움 |
| 4필드 | 가격(B) 또는 브랜드·가격(A) / 핏·착용감 / 기능·용도 / 스타일·외형 |
| 필드 점수 | w_f = p_f^α · c_f (p_f = 빈도표 비율, c_f = 관측 1 / M2 추정 γ). 질의·상품 모두 값이 있는 필드만 가중 평균한 코사인 |
| 가격 (B) | 상품 판매가 하나 vs 질의 예산 범위. 범위 안 1점, 벗어나면 1 − 2·min(1, 거리/넘어선 경계값) |
| 하이브리드 | λ·cos(원문 질의, 레코드 전체 텍스트) + (1−λ)·필드 점수 |
| 선택값 | A: α=0, γ=0.5, λ=0.5 / B: α=0, γ=0.5, λ=0.75 (모두 val에서 선택) |
| M3·M4 | 쓰지 않음 (연구자 지시로 현 단계 제외) |

최종 숫자 (RTX 6000 Ada, `logs/final_eval.log`):

| 실험 | 최종 행 | T2I | I2T | 평균 | 시간 |
| --- | --- | --- | --- | --- | --- |
| A | s4 하이브리드 | 0.9909 | 0.9817 | 0.9863 | – |
| B | e3 하이브리드 | 0.9075 | 0.9089 | 0.9082 | 평균 1.04초, 최대 1.74초 |

- **B의 검색 시간 내역:** M1 API 0.98초(최초 호출 실측값을 캐시에서 재생), 인코딩 0.05초, 점수 계산 0.005초입니다.
- **같은 8B 안에서 프레임워크가 더한 몫:** A는 원문 기준선 0.9726(1차년도 상품 텍스트 대상)보다 +1.4%p, B는 e0 0.8938보다 +1.4%p입니다.

### 1차년도 대비 무엇이 바뀌었나

| 항목 | 1차년도 | 2차년도 최종 |
| --- | --- | --- |
| 질의 구조화 | Sonnet 4.5, 6슬롯(등산화 중심), few-shot | Haiku 5.5, 4필드(사용자 니즈 빈도표 기반, 의류 전반), few-shot 없음 |
| 상품 표현 | 브랜드·이름·번역 설명을 이은 텍스트 1개 | M2가 사진으로 만든 4필드 레코드 (관측/추정 구분) + 레코드 전체 텍스트 |
| 데이터 증강 | 없음 | M2 image2text (사진 → 외형, 알 수 없는 속성은 추정) |
| 검색 | 텍스트 하나끼리 코사인 | 필드별 코사인의 가중 평균 + 가격 수치 비교 + 원문 유사도 하이브리드 |
| 임베딩 | KaLM mini | Qwen3-VL-Embedding-8B (텍스트 모드) |
| 평가 | T2I만 | T2I + I2T (+ B는 검색 시간, 신발 질의만 자른 값) |

연구자는 2차년도 변화를 이렇게 요약했습니다. "① 데이터·질의 구조화가 단순화됐고 ② 사진 정보로 데이터를 증강하고 ③ DB에서 검색한다."

### 4필드 스키마의 근거

연구자가 준 "신발 커뮤니티 사용자 니즈 속성 빈도표(619건)"를 의류 전반으로 넓혀 묶었습니다.

| 필드 | 묶은 속성 (빈도) |
| --- | --- |
| 가격 / 브랜드·가격 | 예산/가격 107 (A는 브랜드 382, 특정 제품명 188 추가) |
| 핏·착용감 | 발볼 141, 사이즈 55, 착용감 55, 아치 지지 17, 발등 높이 15 |
| 기능·용도 | 쿠션 100, 등산 난이도 49, 사용자 유형 31, 방수 28, 무게 27, 접지력 25 |
| 스타일·외형 | 스타일/디자인 22 |

빈도 사전 p_f는 B가 [0.159, 0.421, 0.387, 0.033], A가 [0.545, 0.228, 0.209, 0.018]입니다.
**α > 0(빈도표를 가중치로 쓰기)은 A·B 어느 val에서도 선택되지 않았습니다.** 가중 방법 중 효과가 확인된 것은 출처 가중 γ뿐입니다.

## 5. 결정 이력 (왜 지금 모양이 됐나)

| 시점 | 단계 | 내용과 결과 | 계기 |
| --- | --- | --- | --- |
| 11-17 | 착수 | 지시문(M1 6슬롯 프로필, M2 설명문, M3 재정렬, M4 미세조정 순서)대로 계획. 1차년도 파일을 `year1/`로 이동. 노션의 2B/8B 예비 표는 코드가 없어 재현하지 않기로 함 | 연구자 지시 |
| 11-17 | A, 이미지 검색 | 8B 이미지 검색: 원문 0.9429, +M1 0.9772, +M1+M2 0.9749, 2B+M1+M2 0.9247 (평균) | 지시문 5행 |
| 11-17 | A, 1차년도 세팅 | 연구자: "1차년도 세팅을 그대로 2차년도에 접목해야지." KaLM 텍스트 검색 + 모듈: 원문 0.7306 → +M1 0.7237 → +M2 0.7420 → +M3(K=50) **0.8128** | 이미지 검색은 과제 정의가 달라짐 |
| 11-17 | B, Flickr30K 캡션 기반 | 이미지+캡션으로 속성 추출 → 영어 문장 → 한국어 번역 → 검수. 8B T2I 0.3235 → +M1 0.3297 → +M2 0.4416. KaLM 0.12~0.14. CLIP 기준선은 연구자 지시로 생략 | 목표에 크게 미달 |
| 11-19 | 재설계 | 연구자 지시: Flickr30K Entities로 교체(옷 구절만 사용, 사람 구절로 사용자 프로필), 질의·상품 모두 4필드로 구조화, 빈도표 기반 가중 방법 구현, M3 보류 | 캡션이 다양하고 의류 도메인 구분이 없음 |
| 11-19 | v2 | B 8B 하이브리드 0.9948 (원문만 0.9959), KaLM 0.9595. A 8B 0.9795, KaLM 0.7169 | 질의가 레코드를 베껴 너무 쉬움 |
| 11-19 | v3 | 연구자 지시: 브랜드 제외, 가격·사이즈는 범위로 말함, KaLM 대신 2B. 가격 숫자 비교 도입, 예산 경계 10% 규칙. B 2B 0.9850 / 8B 0.9908. **A 2B 0.7329 실패** (브랜드 제거 탓, 1차년도 질의가 브랜드를 말함) | – |
| 11-20 | v4 | 연구자 지시: A는 (a)안(실제 상품의 브랜드·제품명 유지), B 가격은 "상품 고정가 + 질의 범위", 질의에 "지금 입고 있는"·사진 언급 금지, 짧고 함축적으로, 필드 일부만. A 2B 0.9498 / 8B 0.9863, B 2B 0.9764 / 8B 0.9843 | 여전히 쉬움(원문만 0.96~0.98) |
| 11-20 | v5 (최종) | 연구자 지시: B 질의는 옷 사진만 보고 외형을 쓰게. 외형 어휘 겹침 0.131 → 0.036. B 2B 0.8470(미달), **8B 0.9075** | 연구자가 8B로 확정 |
| 11-21 | 보고서 | Claude Docs "슈봇 2차년도 추천 시스템 최종 보고서" 작성 (아래 8장 링크) | – |
| 11-22 | 공개 | 최종 경로만 남겨 이 저장소에 올림. 정리 코드로 처음부터 다시 돌려 모든 행이 같음을 확인 | 연구자 지시 |

## 6. 저장소 구조와 실행

```
shoebot/                      config, llm_cache, schema4, m1_struct4, m2_struct4, encoder, metrics
exp_a_fashiongen/             download_fashiongen_val.sh, prepare_data.py, make_val_queries.py, run.py
exp_b_flickr_entities/        download_flickr.sh, extract_entities.py, build_queries.py, run.py
data/                         메타·질의셋·상품 DB·LLM 캐시 (이미지 없음)
results/final_eval_20261122_212126/   설정별 JSONL, metrics.json, run.log
logs/final_eval.log           증빙 로그 (Ada)
logs/supplementary_blackwell.log      다른 GPU에서의 결과 (9장 참고)
run_all_eval.sh               캐시 재생 평가 (API 불필요, GPU 1장, Ada에서 약 10분)
```

### 새 서버 설정 순서

```bash
git clone https://github.com/yonghyun010102/Vrism_Shoebot.git && cd Vrism_Shoebot
python -m venv .venv && source .venv/bin/activate        # 작업 전용 환경 (Python 3.12 사용)
pip install -r requirements.txt                          # torch 2.10.0 + CUDA 12.9 빌드 기준
huggingface-cli download Qwen/Qwen3-VL-Embedding-8B --revision 2c4565515e0f265c6511776e7193b22c0968ddc7
bash exp_a_fashiongen/download_fashiongen_val.sh && python exp_a_fashiongen/prepare_data.py   # h5 약 수 GB
bash exp_b_flickr_entities/download_flickr.sh            # Flickr30K zip 약 4GB + Entities 주석
bash run_all_eval.sh                                     # 또는 sbatch ... run_all_eval.sh
```

- **결과 확인:** `logs/final_eval.log`와 숫자가 같아야 합니다. 마지막 두 줄이 `exp_a_s4_hybrid ... mean=0.9863`과 `exp_b_e3_hybrid: T2I=0.9075`입니다.
- **설치 주의:** `requirements.txt`의 torch 줄은 CUDA 버전에 맞는 인덱스(예: `--index-url https://download.pytorch.org/whl/cu129`)로 설치해야 할 수 있습니다.
- **Qwen3-VL-Embedding 로드 방식:** 모델 저장소 안의 `scripts/qwen3_vl_embedding.py`를 그대로 불러 씁니다. `transformers` 버전이 많이 다르면 로드가 깨질 수 있습니다.
- **캐시 재생:** `--offline`에서 캐시에 없는 호출이 나오면 오류로 멈춥니다. 질의셋이나 프롬프트를 바꾸면 그 호출은 새로 API를 불러야 합니다.
- **새 데이터 생성:** `OPENROUTER_API_KEY`를 환경 변수로 주고 `make_val_queries.py`, `build_queries.py`를 실행합니다. 캐시 키는 sha256(모델, 메시지, 파라미터)이고 모듈 이름은 키에 들어가지 않습니다.

### OpenRouter 사용 메모

- 모델 ID는 `anthropic/claude-haiku-5.5`, `anthropic/claude-sonnet-5.5`입니다. 실제 응답 모델은 `claude-sonnet-5.5-20260928`이었습니다.
- Haiku는 `reasoning: false`로 부릅니다. 기본값이면 보이지 않는 추론에 출력 토큰을 다 써서 본문이 비는 경우가 있었습니다(첫 실행 219개 중 117개). Sonnet은 `reasoning: low`입니다.
- OpenRouter 배치 API는 base64 이미지를 거부합니다. 그래서 동시 8개 동기 호출로 대신했습니다.
- Sonnet이 JSON을 낸 뒤 스스로 고친 JSON을 덧붙이는 경우가 있습니다. `build_queries.py`의 `last_json()`이 마지막 JSON을 씁니다.
- 키 잔액은 11-17 기준 약 $290이었습니다. 지금까지 캐시에 남은 전체 사용량은 Sonnet 12,004회(입력 8.6M·출력 3.2M 토큰), Haiku 26,756회(입력 32.8M·출력 3.2M 토큰)입니다.

## 7. 이전 서버에만 있는 것 (GitHub에 없음)

이전 서버 경로는 `~/vrizm_report`(작업 폴더)와 `~/vrizm_release/Vrism_Shoebot`(이 저장소의 로컬 사본)입니다.

| 자료 | 이전 서버 경로 | 크기 | 필요할 때 |
| --- | --- | --- | --- |
| 1차년도 코드·데이터 (API 키 평문 포함) | `~/vrizm_report/year1/` | 13MB | 0.7169 경로 확인, 1차년도 상품 텍스트 기준선(s0) 재현 |
| 착수 조사·아이디어 메모 | `~/vrizm_report/docs/seed_survey.md`, `ideas.md` | 작음 | 1차년도 세부 확인 |
| 전 버전 결과 (v1~v5, 2B·KaLM, M3 포함) | `~/vrizm_report/results/` | 수십 MB | 5장 숫자의 원본, 보고서의 2B·KaLM·s0 수치 근거 |
| 전 버전 코드 (M1 6슬롯, M2 설명문, M3 재정렬, 1차년도 세팅 트랙 등) | `~/vrizm_report/year2/` | 작음 | 지운 경로를 되살릴 때 |
| 전체 LLM 캐시 (모든 버전) | `~/vrizm_report/data/cache/*.jsonl` | 약 150MB (임베딩 캐시 제외) | 옛 설정을 API 없이 재현할 때 |
| 임베딩 캐시 | `~/vrizm_report/data/cache/emb/` | 1.8GB | 필요 없음 (다시 계산) |
| 원본 데이터 | `~/vrizm_report/data/raw/` | 6.1GB | 다운로드 스크립트로 다시 받으면 됨 |
| 1차년도 Flickr30K 캡션 기반 B 질의(v1) | `~/vrizm_report/data/flickr_pref/` | 3MB | 이력 확인용 |

같은 내용을 한 파일로 묶어 두었습니다: 이전 서버 `~/vrizm_handoff_extras.tar.gz`
(year1, docs, year2 옛 코드, results, 전체 LLM 캐시. 원본 데이터와 임베딩 캐시는 제외. **API 키가 들어 있으니 비공개로만 옮기세요.**)

```bash
scp <이전서버>:~/vrizm_handoff_extras.tar.gz . && tar xzf vrizm_handoff_extras.tar.gz   # → vrizm_report/...
```

이전 서버 환경은 Slurm `gpu` 파티션(ada01–03: RTX 6000 Ada, a6k01: RTX A6000, p5k01: RTX PRO 5000 Blackwell)이었습니다.
작업당 CPU는 8개 이하, 전체 15개 이하로 제한돼 있었습니다.

## 8. 관련 문서

- **최종 보고서 (Claude Docs):** https://claude.ai/artifact/ARkXDDcJ6dVucRJqtTFkz7
  - 시스템 구성도, 구성요소 상세, A·B 결과와 val 선택 과정, 설계 변경 이력, 한계, 재현 방법이 있습니다.
- **노션 "실험 파이프라인" 페이지:** 원래 B 질의 구축 설계와 2B/8B 예비 표가 있습니다. 예비 표는 코드가 없어 쓰지 않았습니다.
- **원래 지시문:** 디렉터리 구조, 5행 비교표, `run_all_eval.sh` 요구(A6000 한 장, 30분 이내, API 없이), 진행 보고 시점을 정했습니다. 이후 연구자 지시로 바뀐 부분은 5장에 있습니다.

## 9. 알려진 문제와 다음 작업 후보

연구자가 고칠 목록을 줄 예정입니다. 아래는 지금까지 드러난 것입니다.

1. **B의 여유가 작고 GPU에 따라 흔들립니다.** 목표보다 0.75%p 높고, 질의 7개 차이입니다. RTX PRO 5000 Blackwell에서는 임베딩 수치 차이로 val의 λ 선택이 0.75에서 0.5로 바뀌어 e3가 T2I 0.9087 / I2T 0.8948이 됩니다. **새 서버 GPU에서 먼저 `run_all_eval.sh`를 돌려 숫자를 확인하세요.** 공인시험 장비(A6000 예정)에서 다시 재야 할 수 있습니다.
2. **B v5 질의 50개의 사람 검수를 아직 안 했습니다.** `build_queries.py`가 `data/flickr_pref_entities/test/human_review_50.html`(사진 포함, git 제외)과 `.csv`를 만듭니다.
3. **같은 모델이 같은 사진을 두 번 읽습니다.** 상품 레코드와 질의를 모두 Sonnet 5.5가 같은 옷 사진으로 만들었습니다. 두 읽기가 어긋난 경우도 있습니다(질의 "빨간색 흰색 투톤 야구모자"인데 레코드는 "블랙과 옐로우"). 어긋난 비율은 아직 재지 않았습니다.
4. **B 판매가는 M2 추정값입니다.** 42가지 값에 몰려 있고(29,000원에 246개), 예산 범위 하나에 상품 중앙값 34%가 들어갑니다. 예산이 있는 질의는 876개 중 131개(15%)입니다.
5. **A는 1차년도 합성 질의를 그대로 씁니다.** 브랜드를 많이 말해서 브랜드 필드가 강한 단서가 됩니다. 또 질의 속 예산이 MSRP×1,400과 자주 어긋나(예산이 있는 207개 중 91개만 판매가 포함) A는 가격을 텍스트로 비교합니다.
6. **보고서에는 있지만 저장소에는 근거가 없는 숫자가 있습니다.** s0(1차년도 상품 텍스트 기준선, 8B 0.9726), 2B·KaLM 비교 수치입니다. 근거는 이전 서버 `results/`에 있습니다(7장). 보고서에 계속 쓸 거면 해당 경로를 되살리거나 로그를 같이 보관해야 합니다.
7. **프레임워크 몫이 작습니다.** 1차년도 대비 향상의 대부분은 인코더 교체(KaLM → 8B)에서 왔습니다. 같은 인코더 안에서는 A·B 모두 +1.4%p입니다. 원래 지시문은 "백본 교체가 아니라 프레임워크에서 개선을 보여야 한다"고 했으므로, 보고서 서술에서 주의가 필요합니다.
8. **빈도표 가중(α)이 효과가 없습니다.** 연구자가 요청한 "빈도표 기반 가중 메소드" 중 α 부분은 val에서 한 번도 선택되지 않았습니다.
9. **M1 시간은 캐시 재생입니다.** 현장에서 API를 실제로 부르는 `--live` 모드는 없습니다. 원래 지시문의 `run_all_eval.sh` 요구는 "API 없이"였지만, 공인시험에서 현장 측정을 원하면 추가해야 합니다.
10. **공개 저장소 라이선스:** MIT LICENSE가 있지만, `data/`의 FashionGen·Flickr30K 파생 텍스트는 원 데이터셋 이용 조건을 따릅니다. 이 점을 README에 아직 적지 않았습니다.
11. **온라인 경로와 일괄 계산의 순위가 조금 다릅니다.** 질의를 하나씩 인코딩할 때와 배치로 인코딩할 때 수치가 미세하게 달라서입니다. 보고 숫자는 시간을 잰 온라인 경로 기준입니다(B 8B e3: 온라인 0.9075, 일괄 0.9064).

## 10. 새 세션 시작 체크리스트

1. 이 문서와 `README.md`를 읽습니다.
2. 연구자에게 고칠 목록을 받습니다.
3. 새 서버의 GPU 종류와 Slurm 등 작업 규칙(CPU 제한 등)을 확인합니다.
4. 위 설정 순서대로 환경을 만들고 `run_all_eval.sh`로 숫자를 재현합니다. GPU가 Ada가 아니면 1번 문제(λ 선택 변화)를 먼저 보고합니다.
5. 옛 결과나 1차년도 자료가 필요하면 `vrizm_handoff_extras.tar.gz`를 받아 저장소 **밖**에 풉니다.
6. 코드를 바꾸면 로그의 `code_hash`가 바뀝니다. 증빙 로그는 바꾼 코드로 다시 만듭니다.

## 11. 계획서 항목 보강 (2026-11-23 ~ 11-24, B300 서버)

연구자 지시: "사업계획서에 적힌 것은 다 반영하고, 현재 구현 버전이 제일 좋다는 것을 입증한다 (더 좋은 것이 나오면 실서비스에서는 변형해 쓴다고 정리)."
노션 "1단계 개발 내용"의 "→ 시행 필요" 항목과 "1단계 실적"의 "방법 변경 / 2단계 이관" 항목이 대상입니다. 결과 정리는 `docs/plan_alignment.md`,
숫자 표는 `docs/plan_alignment_results.md`(자동 생성)입니다.

### 서버와 환경
- GPU: NVIDIA B300 SXM6 275GB × 8 (연구자 배정 GPU 4·5·6만 사용). Slurm 없음. pip·venv·conda가 없어 연구자가 `~/miniforge3`을 설치했습니다.
- 작업 환경: 저장소 안 conda prefix 두 개. `.venv`(학습·평가, torch 2.10.0+cu130, transformers 5.8.0), `.venv-vllm`(vLLM 0.34.0, 데이터 생성용 서버).
- 모델: Qwen3-VL-Embedding-8B·2B, KaLM, FashionCLIP은 HF 캐시(리비전 고정, `shoebot/config.py`). Qwen3.8-27B·Qwen3-8B는 `~/hf_models/`에 리비전 고정 사본.
- OpenRouter 키: tar의 1차년도 노트북에서 꺼내 저장소 밖 `~/.vrizm_secrets`(600)에 둡니다. 키 2개 중 1개는 한도 소진, 쓰는 키의 11-23 잔액은 약 $15.5였습니다.
  이번 작업의 Haiku 5.5 사용량은 B-P 1,108회($0.21), B-MT 9,551회($1.86), GuideCQR 행 5,556회($0.61), 합계 약 $2.7입니다. Sonnet 신규 호출은 없습니다.

### 바뀐 공통 코드
- `shoebot/metrics.py`: `gold_ranks`, `rank_metrics` (R@1·5·10·50, MRR@1·5·10). 모든 행의 metrics.json에 `T2I`, `I2T` 사전이 추가됨. R@10 계산 순서는 기존과 같습니다.
- `shoebot/encoder.py`: `make_encoder("8B"|"2B"|"kalm"|"fashionclip"|"8B+lora:<경로>")`, 이미지 모드 `encode_images`. 8B 기본 동작과 캐시 키는 그대로입니다.
- `shoebot/llm_cache.py`: `backend="local"`(vLLM OpenAI 호환 서버 여러 개 라운드로빈), `cached()`(로컬 HF 생성·구조화 출력 호출도 같은 캐시 형식).
  OpenRouter 호출의 캐시 키는 바뀌지 않았습니다 (기존 캐시가 그대로 재생됨).
- `exp_a_fashiongen/run.py`, `exp_b_flickr_entities/run.py`: `--encoder` 인자, R@K·MRR 출력.
- `exp_b_flickr_entities/extract_entities.py`: ROOT 경로 버그 수정 (예전 폴더 구조 기준으로 두 단계 위를 잡고 있었음).

### 새 실험 폴더
| 폴더 | 내용 | 실행 |
| --- | --- | --- |
| `exp_backbones/` | 이미지 모드 원문 검색 (FashionCLIP, 2B, 8B, 8B+FT-1, 8B+FT-2) | `run.py --encoder ...` |
| `exp_finetune/` | FashionRec 준비·번역·역번역 필터·LoRA 학습 (FT-1, FT-2), 로컬 vLLM 서버 | `run_ft.sh data|translate|train` |
| `exp_bp_personal/` | B-P: 개인화 이력 합성·판정, Haiku 선호 파싱, p0/p1 평가, Personalization score | `build_history.py`, `pref_parse.py`, `run.py` |
| `exp_bmt_multiturn/` | B-MT: 3턴 대화 합성·판정, 필드 메모리 추적기, IHDec 포팅, GuideCQR, mt0~mt7 평가 | `run_bmt.sh build|validate|online|offline` |
| `exp_summary/` | 요약 표 자동 생성, FashionRec↔FashionGen 사진 거의-중복 진단 | `make_summary.py`, `check_overlap.py` |
| `run_supp_eval.sh` | 신규 행 전부 캐시 재생 (API·로컬 LLM 호출 없음, FT 행은 `checkpoints/` 필요) | `PY=.venv/bin/python bash run_supp_eval.sh` |

### 데이터 (저장소)
- `data/flickr_pref_entities/{test,val}/history.jsonl`: B-P 합성 이력 (test 845/876, val 263/268 통과)
- `data/flickr_pref_entities/{test,val}/dialogs.jsonl`: B-MT 3턴 대화 (test 782/876, val 240/268 통과, 정정 대화 약 30%)
- `data/cache/bp_*.jsonl`, `data/cache/bmt_*.jsonl`: 합성·판정(Qwen3.8-27B)과 평가용 출력(Haiku, Qwen3-8B·IHDec) 캐시
- 저장소 밖(크기 때문에 git 제외): `data/fashionrec_ft/*.jsonl`(번역·학습 쌍), `data/cache/ft_*.jsonl`(번역 캐시, 약 120MB), `checkpoints/ft1·ft2`(LoRA), `data/raw/fashionrec/`

### 결정 이력 (11-23 ~ 11-24)
| 시점 | 내용 | 계기 |
| --- | --- | --- |
| 11-23 | 평가셋 C(FashionRec 개인화)를 만들려다 취소. FashionRec은 학습 데이터로만 쓰고, 개인화는 B 질의 + 합성 이력(B-P)으로 평가 | 연구자 결정 |
| 11-23 | CLIP류 백본은 FashionCLIP 하나만. M2 신규 호출은 0회 (필요하면 gemini-3.8-flash) | 연구자 지시 |
| 11-23 | 데이터 생성(번역·합성·판정)은 로컬 Qwen3.8-27B를 GPU 한 장에 여러 개 띄워 처리 | 연구자 지시 (API 잔액 부족) |
| 11-23 | IHDec은 Qwen3-8B에 적용 | Qwen3.8-27B는 선형 어텐션 혼합 구조라 어텐션 열 차단 불가 |
| 11-23 | B-MT 정정 대화 프롬프트를 한 번 수정 (val 정정 대화 17%만 남아서). 검색 결과는 보지 않음 | 생성 품질 |
| 11-24 | B-MT mt3(Haiku 메모리) 재실행: 첫 실행 출력 27%가 JSON 아님 → 구조화 출력으로 수정. 첫 값 0.8350은 `logs/supp/bmt/run_online_v1_mt3_jsonobject.log` | test에서 발견한 형식 버그 |
| 11-24 | FT-1이 A에서 현재 최종보다 높게 나와 누설 진단 (같은 사진 0개, 같은 모델 상품 일부 — 향상은 닮지 않은 상품에서 나옴) | 검증 |
| 11-24 | GuideCQR(본 연구진 SCIE)을 B-MT 행(mt6, mt7)으로 추가, OCR Head 논문은 retrieval head 근거로 인용 | 연구자 지시 |

### 알려진 문제 (추가)
1. B300에서 B의 λ 선택이 0.5가 됩니다 (9장 1번과 같은 현상). B T2I는 0.9075 그대로, I2T 0.8917, 평균 0.8996. 노션 "1단계 실적"은 B를 평균 0.9082로 적고 있어, 평균으로 보고하면 B300에서는 0.04%p 미달입니다.
2. B-P·B-MT 합성 데이터의 사람 검수(각 30개, `*_review_30.html`)를 아직 하지 않았습니다. 생성과 판정이 같은 모델입니다.
3. IHDec은 bf16에서 배치 구성에 따라 충돌 판정이 조금 흔들립니다 (역할 영향력과 수치 잡음의 크기가 비슷). 숫자는 캐시로 고정됩니다.
4. 증빙 로그의 code_hash는 실행 시점 코드 기준입니다. 코드를 바꾸면 `run_all_eval.sh`와 `run_supp_eval.sh`를 둘 다 다시 돌립니다.

# Vrism Shoebot — 2차년도 추천 시스템

KEIT 과제 2차년도 정량 목표를 위한 패션 상품 추천(검색) 시스템의 최종 코드와 평가 로그입니다.
질의와 상품을 같은 4필드로 구조화해 필드끼리 비교하고, 그 점수를 원문 질의 유사도와 섞어 Top-10을 고릅니다.

## 결과

| 실험 | 목표 | 결과 | 판정 |
| --- | --- | --- | --- |
| A. FashionGen 운동화 219개 | T2I·I2T 평균 R@10 ≥ 0.8 | 평균 0.9863 (T2I 0.9909 / I2T 0.9817) | 달성 |
| B. Flickr30K Entities test 1,000장, 선호 질의 876개 | T2I R@10 ≥ 0.9, 평균 검색 시간 ≤ 30초 | T2I 0.9075 (I2T 0.9089), 평균 1.04초 | 달성 |

증빙 로그: [`logs/final_eval.log`](logs/final_eval.log) (이 저장소의 코드 그대로, NVIDIA RTX 6000 Ada 1장, 캐시 재생).
설정별 결과(질의별 Top-10 JSONL, metrics.json, run.log)는 [`results/`](results/)에 있습니다.

### 단계별 결과 (test, Qwen3-VL-Embedding-8B)

실험 A

| 행 | 설정 | T2I | I2T | 평균 |
| --- | --- | --- | --- | --- |
| s1 | 원문 질의 ↔ M2 상품 레코드 전체 | 0.9817 | 0.9863 | 0.9840 |
| s2 | 4필드, 균등 가중 (α=0, γ=1) | 0.9224 | 0.8082 | 0.8653 |
| s3 | 4필드, 가중 (α=0, γ=0.5) | 0.9589 | 0.8402 | 0.8995 |
| **s4** | **하이브리드 (λ=0.5) — 최종** | **0.9909** | **0.9817** | **0.9863** |

실험 B

| 행 | 설정 | T2I | I2T | 신발 T2I (33개) | 평균 시간 |
| --- | --- | --- | --- | --- | --- |
| e0 | 원문 질의 ↔ 상품 레코드 전체 | 0.8938 | 0.8964 | 0.9394 | 0.05초 |
| e1 | 4필드, 균등 가중 (α=0, γ=1) | 0.8333 | 0.5871 | 0.8788 | 1.04초 |
| e2 | 4필드, 가중 (α=0, γ=0.5) | 0.8413 | 0.7912 | 0.8788 | 1.04초 |
| **e3** | **하이브리드 (λ=0.75) — 최종** | **0.9075** | **0.9089** | **0.9394** | **1.04초** |

α·γ·λ는 매 실행 val에서만 고릅니다 (A: val 317개 평균 R@10, B: val 268개 T2I). test로 고른 값은 없습니다.

## 시스템 구성

```
오프라인 (상품당 한 번)
  상품 사진 + 상품 정보 ─▶ M2 (Claude Sonnet 5.5) ─▶ 4필드 상품 레코드 ─▶ Qwen3-VL-Embedding-8B ─▶ 상품 DB
                                                                          (필드별 임베딩, 레코드 전체 임베딩, 판매가)
온라인 (질의마다, 평균 1.04초)
  사용자 질의(텍스트) ─▶ M1 (Claude Haiku 5.5) ─▶ 4필드 + 예산 범위 ─▶ 8B 인코딩 ─▶ 필드 가중 점수
                     └──────────── 원문 그대로 8B 인코딩 ─────────────────────────▶ + λ × 원문 유사도 ─▶ Top-10
```

### 4필드 스키마

신발 커뮤니티 사용자 니즈 속성 빈도표(619건)의 속성을 의류 전반으로 넓혀 네 필드로 묶었습니다.

| 필드 | 내용 |
| --- | --- |
| 가격 (B) / 브랜드·가격 (A) | 상품: 판매가. 질의: 예산 범위. A는 실제 상품 정보의 브랜드·제품명도 포함 |
| 핏·착용감 | 핏, 사이즈 범위, 기장, 신축성, 편안함 |
| 기능·용도 | 소재 기능(방수·보온·통기·경량·쿠션·그립), 활동·상황, 대상 사용자 |
| 스타일·외형 | 아이템 종류, 색상, 패턴, 형태, 디테일, 스타일 무드 |

### 점수

- 필드 가중치: w_f = p_f^α · c_f. p_f는 빈도표 비율, c_f는 관측 필드 1 / M2 추정 필드 γ.
- 필드 점수: 질의와 상품에 모두 값이 있는 필드만 모아 w_f 가중 평균한 코사인 유사도.
- 가격(B): 예산 범위 [lo, hi] 안이면 1, 벗어나면 1 − 2·min(1, 거리 / 넘어선 경계값).
- 최종 점수: λ · cos(원문 질의, 레코드 전체) + (1 − λ) · 필드 점수.
- B는 사진 한 장에 옷이 여러 개이므로 사진 점수 = 사진 속 옷 점수의 최댓값.

### 모듈

| 모듈 | 파일 | 역할 | 모델 |
| --- | --- | --- | --- |
| M1 | `shoebot/m1_struct4.py` | 질의 → 4필드 + price_range | anthropic/claude-haiku-5.5 (OpenRouter) |
| M2 | `shoebot/m2_struct4.py` | 상품 사진·정보 → 4필드 레코드, B 사용자 프로필 | anthropic/claude-sonnet-5.5 (OpenRouter) |
| 인코더 | `shoebot/encoder.py` | 필드·레코드·질의 임베딩 | Qwen/Qwen3-VL-Embedding-8B @2c45655 (텍스트 모드) |
| 점수 | `shoebot/schema4.py` | 스키마, 가중치, 가격 수치 비교, 필드 점수 | – |
| 캐시 | `shoebot/llm_cache.py` | LLM·VLM 응답 캐시 (키 = sha256(모델, 메시지, 파라미터)) | – |

## 데이터

| 경로 | 내용 |
| --- | --- |
| `data/fashiongen/test/meta.json` | 실험 A test: 1차년도 운동화 219개와 한국어 합성 질의 |
| `data/fashiongen/val/meta.json` | 실험 A val: 운동화 외 신발 317개와 생성 질의 (`make_val_queries.py`) |
| `data/flickr30k_entities/{test,val}/meta.json` | Flickr30K Entities 캡션·엔티티·박스 (`extract_entities.py`) |
| `data/flickr_pref_entities/{test,val}/` | 실험 B 상품 DB(`items.json`), 질의(`queries.jsonl`), 통계, 사람 검수 50개(CSV) |
| `data/cache/*.jsonl` | 최종 파이프라인이 쓰는 LLM·VLM 응답 캐시 (이미지는 해시로만 기록) |

이미지는 저장소에 넣지 않았습니다. 아래 스크립트로 원본에서 받습니다.

### 실험 B 질의셋

질의는 "사용자가 이 옷을 찾으려고 검색창에 칠 문장"을 흉내 냅니다.

1. 착용자가 연결된 옷을 사진당 최대 2개 고릅니다 (1,067개).
2. 외형 특징 수(1~3개)와 비외형 조건(예산·사이즈·핏·착용감·기능·용도·대상)을 빈도표 비율로 뽑습니다. 조건이 0개일 수 있습니다.
3. Sonnet 5.5가 옷 사진(빨간 테두리)과 사용자 프로필, 뽑힌 비외형 필드만 보고 8~40자 질의를 씁니다.
   외형은 상품 레코드가 아니라 사진에서만 가져오므로 질의와 DB가 같은 어휘를 공유하지 않습니다.
4. 코드 검사(예산 범위가 판매가 포함, 길이, 사진·착장 언급 금지)와 자동 검수(사진 + 레코드)를 통과한 876개를 씁니다.

예: "남자아이 초록 반팔티 여름에 안 답답한 걸로", "흰색 메쉬 끈 테니스화, 발에 감기듯 가벼운 착용감"

## 실행

```bash
pip install -r requirements.txt
huggingface-cli download Qwen/Qwen3-VL-Embedding-8B --revision 2c4565515e0f265c6511776e7193b22c0968ddc7

# 1. 이미지 준비
bash exp_a_fashiongen/download_fashiongen_val.sh && python exp_a_fashiongen/prepare_data.py
bash exp_b_flickr_entities/download_flickr.sh

# 2. 평가 (캐시 재생, API 키 불필요, GPU 1장)
bash run_all_eval.sh
```

질의셋과 레코드를 새로 만들려면 OpenRouter 키가 필요합니다. 키는 코드에 넣지 말고 환경 변수로 줍니다.

```bash
export OPENROUTER_API_KEY=...
python exp_a_fashiongen/make_val_queries.py
python exp_b_flickr_entities/build_queries.py --split test
python exp_b_flickr_entities/build_queries.py --split val --n_images 300
```

캐시에 같은 호출이 있으면 API를 부르지 않습니다. 저장소의 캐시로 위 세 명령을 돌리면 들어 있는 질의셋이 그대로 다시 만들어집니다.

## 사업계획서 항목 보강 실험 (2026-11-24, B300)

사업계획서에 있지만 최종 시스템에서 빠졌던 항목을 모두 구현해 같은 평가셋에서 비교했습니다.
정리는 [`docs/plan_alignment.md`](docs/plan_alignment.md), 숫자 표(metrics.json에서 자동 생성)는 [`docs/plan_alignment_results.md`](docs/plan_alignment_results.md)에 있습니다.

| 계획서 항목 | 폴더 |
| --- | --- |
| Recall@K(K=50까지)·MRR@K(1·5·10) | 모든 실행 스크립트 (`shoebot/metrics.py`) |
| CLIP·ViT·다국어 백본 비교 (FashionCLIP, Qwen3-VL-Embedding 2B·8B, KaLM) | `exp_backbones/`, `exp_a_fashiongen/run.py --encoder`, `exp_b_flickr_entities/run.py --encoder` |
| FashionRec 캡션 한국어 역번역 fine-tuning (FT-1), 멀티모달 대화 fine-tuning (FT-2) | `exp_finetune/` |
| 개인화 데이터 합성·Text 파싱, Personalization score (B-P) | `exp_bp_personal/` |
| 멀티턴 피드백(필드 메모리) + IHDec, GuideCQR 질의 재구성 (B-MT) | `exp_bmt_multiturn/` |

```bash
PY=.venv/bin/python bash run_supp_eval.sh   # 신규 행 전부, 캐시 재생 (API·로컬 LLM 호출 없음). FT 행은 checkpoints/ (exp_finetune/run_ft.sh) 필요
```

## 재현성과 주의점

- **GPU에 따른 차이:** 같은 코드라도 GPU 종류에 따라 임베딩 수치가 미세하게 달라집니다.
  위 표와 `logs/final_eval.log`는 RTX 6000 Ada에서 임베딩 캐시 없이 처음부터 계산한 결과입니다.
  RTX PRO 5000 Blackwell에서는 B의 val 선택이 λ=0.5로 바뀌어 e3가 T2I 0.9087 / I2T 0.8948이었습니다
  ([`logs/supplementary_blackwell.log`](logs/supplementary_blackwell.log)). A는 같았습니다.
- **B의 여유는 작습니다.** 목표보다 0.75%p 높고, 질의 7개 차이입니다.
- **B 질의는 합성입니다.** Sonnet 5.5가 사진을 보고 썼고, 상품 레코드도 같은 모델이 같은 사진으로 만들었습니다.
- **B 판매가는 M2 추정값입니다.** 1,334개 옷에서 42가지 값에 몰려 있어 가격만으로는 정답이 좁혀지지 않습니다.
- **검색 시간:** M1 API 시간은 캐시에 저장된 최초 호출 실측값(평균 0.98초)이고, 인코딩·점수 계산은 실행 시 실측입니다.
- **온라인 경로:** T2I는 질의를 하나씩 인코딩하는 온라인 경로의 Top-10으로 계산합니다. 일괄 인코딩과는 순위가 조금 다를 수 있습니다.

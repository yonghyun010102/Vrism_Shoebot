#!/bin/bash
# 계획서 항목 보강 실험(신규 행 전부)의 캐시 재생 재평가. API·로컬 LLM 호출 없음 (캐시에 없으면 오류로 멈춤).
# 기존 최종 8행(run_all_eval.sh)과 같은 저장소 코드·같은 GPU 종류에서 돌려 비교한다.
#   필요: data/cache/*.jsonl (LLM 출력 캐시), checkpoints/ft1, checkpoints/ft2 (LoRA 어댑터, exp_finetune/train.py 산출물)
#
#   PY=.venv/bin/python CUDA_VISIBLE_DEVICES=4 bash run_supp_eval.sh
#
# 출력: results/supp_eval_<시각>/, results/supp_eval_<시각>.log
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$ROOT"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
PY="${PY:-python}"
STAMP=$(date +%Y%m%d_%H%M%S)
OUT="$ROOT/results/supp_eval_$STAMP"
LOG="$ROOT/results/supp_eval_$STAMP.log"
mkdir -p "$OUT"
{
  echo "=== Vrism Shoebot 계획서 항목 보강 실험 재평가 ($STAMP) ==="
  echo "host: $(hostname)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader -i "${CUDA_VISIBLE_DEVICES:-0}" || echo "no nvidia-smi"
  echo "--- Y1 백본 비교 (이미지 모드 원문 검색: 질의 텍스트 ↔ 상품·사진 이미지) + Y1·Y2 fine-tuning 인코더 (img_ft1, img_ft2) ---"
  for E in fashionclip 2B 8B "8B+lora:checkpoints/ft1" "8B+lora:checkpoints/ft2"; do
    "$PY" exp_backbones/run.py --encoder "$E" --out "$OUT/backbones"
  done
  echo "--- Y1 백본 비교 (텍스트 모드): 현재 파이프라인을 2B·KaLM(1차년도 백본) 인코더로 (α·γ·λ val 재선택) ---"
  for E in 2B kalm; do
    "$PY" exp_a_fashiongen/run.py --offline --encoder "$E" --out "$OUT/textenc/exp_a"
    "$PY" exp_b_flickr_entities/run.py --offline --encoder "$E" --out "$OUT/textenc/exp_b"
  done
  echo "--- hyb_ft2: FT-2 인코더를 현재 하이브리드 파이프라인에 (α·γ·λ val 재선택) ---"
  "$PY" exp_a_fashiongen/run.py --offline --encoder "8B+lora:checkpoints/ft2" --out "$OUT/ft"
  "$PY" exp_b_flickr_entities/run.py --offline --encoder "8B+lora:checkpoints/ft2" --out "$OUT/ft"
  echo "--- Y2 개인화 B-P: B 질의 + 합성 이력 (p0 = e3, p1 = e3 + μ·이력 선호), Personalization score ---"
  "$PY" exp_bp_personal/run.py --offline --out "$OUT/bp"
  echo "--- Y2 멀티턴 B-MT: 3턴 대화 (mt0~mt2 현재 파이프라인, mt3~mt5 필드 메모리, mt5 = IHDec) ---"
  "$PY" exp_bmt_multiturn/run.py --offline --out "$OUT/bmt"
  echo "--- 진단: FashionRec 학습 사진 ↔ FashionGen 평가 사진 거의-중복 (FashionCLIP cos) ---"
  "$PY" exp_summary/check_overlap.py --out "$OUT/overlap" | grep -v "Loading weights"
  echo "=== RESULT 줄 모음 ==="
  grep -rh "^RESULT" "$OUT" --include="*.run.log" | sort -u
  echo "=== 끝: $(date) ==="
} 2>&1 | grep -vE "Loading weights|it/s\]" | tee "$LOG"
echo "log: $LOG"

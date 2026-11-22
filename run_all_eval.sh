#!/bin/bash
# 최종 시스템(Qwen3-VL-Embedding-8B + M1 + M2 + 4필드 가중 + 하이브리드) 재평가.
# LLM·VLM 응답은 data/cache/ 의 캐시를 재생한다(--offline: API 호출 없음, 캐시에 없으면 오류로 멈춤).
# α·γ·λ 는 매 실행 val 에서 다시 고른다. 출력: results/final_eval_<시각>/, results/final_eval_<시각>.log
#
#   bash run_all_eval.sh                                        # GPU 노드에서 직접 실행
#   sbatch -p gpu --gres=gpu:1 -c 8 --mem=64G run_all_eval.sh   # Slurm (저장소 루트에서 제출)
#
# 시간: 로컬 단계(질의 인코딩·점수 계산)는 현장 실측. M1 API 시간은 캐시에 저장된 최초 호출 실측값을 더한다.
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$ROOT"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY="${PY:-python}"
STAMP=$(date +%Y%m%d_%H%M%S)
OUT="$ROOT/results/final_eval_$STAMP"
LOG="$ROOT/results/final_eval_$STAMP.log"
mkdir -p "$OUT"
{
  echo "=== Vrism Shoebot 2차년도 최종 재평가 ($STAMP) ==="
  echo "host: $(hostname)  slurm_job: ${SLURM_JOB_ID:--}"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "no nvidia-smi"
  echo "--- 실험 A: FashionGen 운동화 219 (목표: T2I·I2T 평균 R@10 >= 0.8) ---"
  "$PY" exp_a_fashiongen/run.py --offline --out "$OUT/exp_a"
  echo "--- 실험 B: Flickr30K Entities test 1,000장, 질의 876개 (목표: T2I R@10 >= 0.9, 평균 검색 시간 <= 30초) ---"
  "$PY" exp_b_flickr_entities/run.py --offline --out "$OUT/exp_b"
  echo "=== 최종 행 ==="
  grep -h "RESULT exp_a_s4_hybrid\|RESULT exp_b_e3_hybrid" "$OUT"/exp_a/*.run.log "$OUT"/exp_b/*.run.log | sort -u
  echo "=== 끝: $(date) ==="
} 2>&1 | grep -vE "Loading weights|it/s\]" | tee "$LOG"
echo "log: $LOG"

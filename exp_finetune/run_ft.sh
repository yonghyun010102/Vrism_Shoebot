#!/bin/bash
# Y1 "FashionRec 캡션 한국어 backtranslation → fine-tuning"(FT-1) + Y2 "멀티모달 대화 데이터 fine-tuning"(FT-2) 전체 절차.
# 학습 산출물(checkpoints/ft1, checkpoints/ft2)은 git 에 없다. run_supp_eval.sh 의 FT 행은 이 스크립트로 만든 어댑터를 쓴다.
#
#   bash exp_finetune/run_ft.sh data        # FashionRec 표본·이미지 준비 (HF Anony100/FashionRec 원본 필요, data/raw/fashionrec)
#   bash exp_finetune/run_ft.sh translate   # 로컬 Qwen3.8-27B (vLLM, GPU 1장에 인스턴스 2개)로 번역·역번역·대화 번역 + 왕복 필터
#   bash exp_finetune/run_ft.sh train       # FT-1 → 확인 → FT-2 → 확인 (GPU 1장, 각 약 16분·21분 @B300)
#
# 번역 호출은 data/cache/ft_translate*.jsonl, ft_backtranslate.jsonl 에 캐시된다. 캐시가 있으면 translate 단계는
# `--offline` 으로 서버 없이 같은 출력 파일을 다시 만든다. 학습 하이퍼파라미터는 train.py 의 HP 에 고정 (조정 안 함).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PY:-.venv/bin/python}"
GPU="${GPU:-6}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" PYTHONUNBUFFERED=1
mkdir -p logs/supp/ft
case "${1:?data|translate|train}" in
  data)
    "$PY" exp_finetune/prepare_fashionrec.py --stage meta
    "$PY" exp_finetune/prepare_fashionrec.py --stage images --workers 32
    ;;
  translate)
    if [ "${OFFLINE:-0}" = "1" ]; then
      CUDA_VISIBLE_DEVICES=$GPU "$PY" exp_finetune/translate.py --stage all --offline
    else
      bash exp_finetune/serve_local_llm.sh "$GPU" 2 8011
      export VRIZM_LOCAL_URLS=http://127.0.0.1:8011/v1,http://127.0.0.1:8012/v1
      for S in captions back dialogs; do "$PY" exp_finetune/translate.py --stage $S --workers 192; done
      echo "번역 끝. vLLM 서버(:8011, :8012)를 PID 로 종료한 뒤 filter 를 돌린다."
      CUDA_VISIBLE_DEVICES=$GPU "$PY" exp_finetune/translate.py --stage filter --offline
    fi
    ;;
  train)
    CUDA_VISIBLE_DEVICES=$GPU "$PY" exp_finetune/train.py --stage ft1 2>&1 | tee logs/supp/ft/train_ft1.stdout
    CUDA_VISIBLE_DEVICES=$GPU "$PY" exp_finetune/sanity_check.py checkpoints/ft1
    CUDA_VISIBLE_DEVICES=$GPU "$PY" exp_finetune/train.py --stage ft2 2>&1 | tee logs/supp/ft/train_ft2.stdout
    CUDA_VISIBLE_DEVICES=$GPU "$PY" exp_finetune/sanity_check.py checkpoints/ft2
    ;;
esac

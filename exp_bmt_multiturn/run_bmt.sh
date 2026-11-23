#!/bin/bash
# B-MT 멀티턴 트랙 전체 재현 순서 (GPU 1장, 로컬 vLLM 서버 + OpenRouter 키 필요. 평가 재생은 --offline 으로 API·모델 호출 0).
#   1) 대화 생성·판정 (로컬 Qwen3.8-27B vLLM):  VRIZM_LOCAL_URLS=$(cat logs/vllm/READY) VRIZM_LOCAL_CONC=64
#   2) IHDec 포팅 검증 (공식 recipe 파일 경로 필요)
#   3) 평가 (온라인: M1·Haiku 메모리 = OpenRouter, Qwen3-8B = 로컬 HF) → 4) 같은 명령을 --offline 으로 다시 돌려 숫자 일치 확인
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MODE=${1:-offline}   # offline | online | build | validate
export HF_HUB_OFFLINE=1
mkdir -p logs/supp/bmt
case "$MODE" in
  build)
    $PY -u exp_bmt_multiturn/build_dialogues.py --split val  | tee logs/supp/bmt/build_dialogues_val.log
    $PY -u exp_bmt_multiturn/build_dialogues.py --split test | tee logs/supp/bmt/build_dialogues_test.log ;;
  validate)
    # curl -sSfL https://raw.githubusercontent.com/nxcolelxu/IHDec/main/torchtune/recipes/ihdec.py -o <dir>/ihdec.py
    $PY -u -I exp_bmt_multiturn/validate_ihdec.py --official "${OFFICIAL:?OFFICIAL=<공식 ihdec.py 경로>}" --n 8 \
      | tee logs/supp/bmt/validate_ihdec.log ;;
  online)
    $PY -u exp_bmt_multiturn/run.py --out results/supp/bmt | tee logs/supp/bmt/run_online.log ;;
  offline)
    $PY -u exp_bmt_multiturn/run.py --offline --out results/supp/bmt_offline | tee logs/supp/bmt/run_offline.log ;;
esac

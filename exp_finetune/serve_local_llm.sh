#!/bin/bash
# 데이터 생성(번역·역번역·합성·판정)용 로컬 LLM 서버: Qwen/Qwen3.8-27B @ 37561816 (bf16), vLLM, OpenAI 호환 API.
# GPU 한 장에 인스턴스 여러 개를 띄운다 (연구자 지시). 인스턴스마다 포트 하나.
#
#   bash exp_finetune/serve_local_llm.sh <GPU번호> <인스턴스 수> <시작 포트>
#   예) bash exp_finetune/serve_local_llm.sh 5 2 8001   → GPU5 에 :8001, :8002
#       bash exp_finetune/serve_local_llm.sh 6 2 8003   → GPU6 에 :8003, :8004
#   export VRIZM_LOCAL_URLS=http://127.0.0.1:8001/v1,http://127.0.0.1:8002/v1,http://127.0.0.1:8003/v1,http://127.0.0.1:8004/v1
#
# 이미지 입력은 쓰지 않으므로 멀티모달 입력을 끈다(--limit-mm-per-prompt 0). served-model-name 에 리비전을 넣어
# 캐시 키(shoebot/llm_cache.py)에 모델 버전이 남게 한다 (config.LOCAL_LLM 과 같아야 함).
set -euo pipefail
GPU=${1:?gpu}; N=${2:-2}; PORT0=${3:-8001}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="${VRIZM_HF_MODELS:-$HOME/hf_models}/Qwen_Qwen3.8-27B"
NAME="Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0"
UTIL=$(python3 -c "print(round(0.92 / $N, 3))")
# FlashInfer JIT 이 ninja·nvcc 를 PATH 에서 찾는다 (환경을 activate 하지 않고 실행하므로 직접 넣는다)
export PATH="$ROOT/.venv-vllm/bin:${CUDA_HOME:-/usr/local/cuda-13.0}/bin:$PATH"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
mkdir -p "$ROOT/logs/vllm"
for i in $(seq 0 $((N - 1))); do
  PORT=$((PORT0 + i))
  CUDA_VISIBLE_DEVICES=$GPU nohup "$ROOT/.venv-vllm/bin/vllm" serve "$MODEL_DIR" \
    --served-model-name "$NAME" --port "$PORT" --host 127.0.0.1 \
    --dtype bfloat16 --gpu-memory-utilization "$UTIL" --max-model-len 16384 --max-num-seqs 256 \
    --limit-mm-per-prompt '{"image": 0, "video": 0}' --seed 0 \
    > "$ROOT/logs/vllm/gpu${GPU}_port${PORT}.log" 2>&1 &
  PID=$!
  echo "GPU$GPU :$PORT pid $PID (util $UTIL)"
  # 같은 GPU 에서 메모리 프로파일링·JIT 컴파일이 겹치지 않게, 앞 인스턴스가 응답할 때까지 기다린 뒤 다음을 띄운다
  until curl -s -m 5 "http://127.0.0.1:$PORT/v1/models" | grep -q "Qwen3.8"; do
    if ! kill -0 "$PID" 2>/dev/null; then echo "FAILED :$PORT (see logs/vllm/gpu${GPU}_port${PORT}.log)"; exit 1; fi
    sleep 10
  done
  echo "READY :$PORT"
done

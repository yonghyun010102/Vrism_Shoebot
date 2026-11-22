#!/bin/bash
# FashionGen 원본 validation h5 (256x256). 실험 A test(1차년도 219개)·val 상품 이미지의 출처. 출처: HF hieupth/fashiongen
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
huggingface-cli download hieupth/fashiongen fashiongen_256_256_validation.h5 --repo-type dataset \
    --local-dir "$ROOT/data/raw/fashiongen_hf"

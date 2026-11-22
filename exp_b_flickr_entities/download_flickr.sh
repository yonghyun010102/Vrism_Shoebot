#!/bin/bash
# Flickr30K 이미지 + Flickr30K Entities 주석 다운로드 → extract_entities.py 로 test/val(각 1,000장) 추출.
#   이미지: HF nlphuji/flickr30k (revision 2b239befc81b6e3f035ce6bd52f5f4d60f5625f7)
#   주석·분할: https://github.com/BryanPlummer/flickr30k_entities (annotations.zip, test.txt, val.txt)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
mkdir -p "$RAW/flickr30k_hf" "$RAW/flickr30k_entities"
huggingface-cli download nlphuji/flickr30k flickr30k-images.zip --repo-type dataset \
    --revision 2b239befc81b6e3f035ce6bd52f5f4d60f5625f7 --local-dir "$RAW/flickr30k_hf"
[ -d "$RAW/flickr30k_entities/repo" ] || git clone --depth 1 https://github.com/BryanPlummer/flickr30k_entities "$RAW/flickr30k_entities/repo"
unzip -qo "$RAW/flickr30k_entities/repo/annotations.zip" -d "$RAW/flickr30k_entities/ann"
python "$ROOT/exp_b_flickr_entities/extract_entities.py"

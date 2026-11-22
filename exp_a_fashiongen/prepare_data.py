"""실험 A 이미지 준비: FashionGen 원본 validation h5 에서 상품 이미지를 꺼낸다.

data/fashiongen/{test,val}/meta.json 은 저장소에 들어 있다 (텍스트만).
  test: 1차년도 운동화 219개와 한국어 합성 질의. h5_row = FashionGen validation h5 의 행 번호.
  val : 같은 h5 의 운동화 외 신발(department == SHOES, category != SNEAKERS) 317개, 상품당 첫 포즈.
        (validation h5 의 SNEAKERS 상품은 정확히 219개이고 전부 test 와 같아서, 겹치지 않는 신발을 val 로 쓴다.)
        질의는 make_val_queries.py 가 만든다.
→ data/fashiongen/{test,val}/images/{product_id}.png

  bash exp_a_fashiongen/download_fashiongen_val.sh   # h5 다운로드
  python exp_a_fashiongen/prepare_data.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shoebot import config  # noqa: E402

OUT = os.path.join(config.DATA, "fashiongen")
H5 = os.path.join(config.DATA, "raw", "fashiongen_hf", "fashiongen_256_256_validation.h5")


def main():
    import h5py
    from PIL import Image
    h = h5py.File(H5, "r")
    for split in ["test", "val"]:
        meta = json.load(open(os.path.join(OUT, split, "meta.json"), encoding="utf-8"))
        os.makedirs(os.path.join(OUT, split, "images"), exist_ok=True)
        for m in meta:
            row = m["h5_row"]
            assert str(int(h["input_productID"][row][0])) == m["product_id"], (split, m["product_id"], row)
            Image.fromarray(h["input_image"][row]).save(os.path.join(OUT, split, "images", m["product_id"] + ".png"))
        print(split, len(meta), "images")


if __name__ == "__main__":
    main()

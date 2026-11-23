"""진단: FashionRec 학습 사진(FT-1·FT-2)과 평가 상품 사진(FashionGen test·val)의 거의-중복 쌍 찾기.

FashionGen 은 SSENSE 상품 사진이고, FashionRec 의 Polyvore 는 여러 쇼핑몰(SSENSE 포함) 상품을 모은 데이터라
같은 상품 사진이 학습에 들어갔을 수 있다. FashionCLIP 이미지 임베딩 코사인으로 평가 사진마다 가장 가까운 학습 사진을 찾는다.
결과를 보고 무엇을 고르는 단계가 아니다 (누설 여부 확인용).

  CUDA_VISIBLE_DEVICES=5 HF_HUB_OFFLINE=1 python exp_summary/check_overlap.py
출력: <--out>/overlap.json, overlap_top.html (상위 쌍 사진 나란히). 기본 --out results/supp/overlap
"""
import base64
import glob
import io
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shoebot import config  # noqa: E402
from shoebot.encoder import make_encoder  # noqa: E402

OUT = os.path.join(config.RESULTS, "supp", "overlap")
THRESH = (0.90, 0.95, 0.97)


def used_ids():
    ft1, ft2 = set(), set()
    p = os.path.join(config.DATA, "fashionrec_ft", "captions_ko.jsonl")
    for line in open(p, encoding="utf-8"):
        ft1.add(json.loads(line)["item_id"])
    p = os.path.join(config.DATA, "fashionrec_ft", "ft2_pairs.jsonl")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            ft2.add(r.get("target_item_id") or r.get("item_id") or r.get("pos_item_id"))
    return ft1, ft2 - {None}


def thumb(path):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    im.thumbnail((160, 160))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    out = ap.parse_args().out
    os.makedirs(out, exist_ok=True)
    enc = make_encoder("fashionclip", batch_size=256)
    ev = []
    for split in ["test", "val"]:
        meta = json.load(open(os.path.join(config.DATA, "fashiongen", split, "meta.json"), encoding="utf-8"))
        ev += [(split, m["product_id"], os.path.join(config.DATA, "fashiongen", split, "images", m["product_id"] + ".png"))
               for m in meta]
    tr = sorted(glob.glob(os.path.join(config.DATA, "raw", "fashionrec", "images", "*.jpg")))
    ft1, ft2 = used_ids()
    tr_ids = [os.path.basename(p)[:-4] for p in tr]
    E = enc.encode_images([p for _, _, p in ev], keys=[f"{s}/{i}" for s, i, _ in ev], cache_name="overlap_fashiongen")
    T = enc.encode_images(tr, keys=tr_ids, cache_name="overlap_fashionrec")
    S = E @ T.T
    j = S.argmax(1)
    best = S[np.arange(len(ev)), j]
    rows = []
    for k, (split, pid, path) in enumerate(ev):
        tid = tr_ids[j[k]]
        rows.append({"split": split, "product_id": pid, "nearest_fashionrec": tid, "cos": float(best[k]),
                     "in_ft1": tid in ft1, "in_ft2": tid in ft2})
    summ = {"encoder": enc.describe(), "n_eval": len(ev), "n_train_images": len(tr), "n_ft1_ids": len(ft1),
            "n_ft2_ids": len(ft2)}
    for split in ["test", "val"]:
        b = np.array([r["cos"] for r in rows if r["split"] == split])
        summ[split] = {"n": int(len(b)), "cos_mean": float(b.mean()), "cos_p50": float(np.median(b)),
                       "cos_max": float(b.max()),
                       **{f"n_cos>={t}": int((b >= t).sum()) for t in THRESH},
                       **{f"n_cos>={t}_used_in_training": int(sum(1 for r in rows if r["split"] == split and r["cos"] >= t
                                                                  and (r["in_ft1"] or r["in_ft2"]))) for t in THRESH}}
    json.dump({"summary": summ, "rows": rows}, open(os.path.join(out, "overlap.json"), "w"), ensure_ascii=False, indent=1)
    top = sorted(rows, key=lambda r: -r["cos"])[:40]
    html = ["<html><meta charset='utf-8'><body><h3>FashionGen 평가 사진 ↔ 가장 가까운 FashionRec 학습 사진 (FashionCLIP cos 상위 40)</h3><table>"]
    for r in top:
        ep = os.path.join(config.DATA, "fashiongen", r["split"], "images", r["product_id"] + ".png")
        tp = os.path.join(config.DATA, "raw", "fashionrec", "images", r["nearest_fashionrec"] + ".jpg")
        html.append(f"<tr><td><img src='{thumb(ep)}'></td><td><img src='{thumb(tp)}'></td><td>{r['split']} {r['product_id']}<br>"
                    f"cos {r['cos']:.4f}<br>FT-1 사용 {r['in_ft1']} / FT-2 사용 {r['in_ft2']}</td></tr>")
    html.append("</table></body></html>")
    open(os.path.join(out, "overlap_top.html"), "w", encoding="utf-8").write("\n".join(html))
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

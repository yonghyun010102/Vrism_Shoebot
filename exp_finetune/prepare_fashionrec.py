"""FT 학습 데이터 준비: FashionRec(HF Anony100/FashionRec) 상품 캡션·이미지 + 추천 대화 2개 샤드.

1) 상품 캡션 표본: items_full.parquet 에서 영어 캡션(gen_description, 데이터셋 저자가 이미지로 만든 설명)이
   비어 있지 않은 상품 중 30,000개를 random.Random(0) 으로 뽑는다 (item_id 정렬 후 sample).
2) 대화: basic_recommendation/train/000.tar, personalized_recommendation/train/000.tar (WebDataset,
   NNNNNNN.json + NNNNNNN.jpg). json 의 human 턴(영어), target_items, partial_outfit 을 정리하고,
   jpg(부분 코디 사진)는 긴 변 ≤384px JPEG q90 으로 data/raw/fashionrec/dialog_images/<샤드>/<key>.jpg 에 저장.
3) 이미지: item_images.tar.gz 를 한 번 스트리밍으로 읽어(mode "r|gz") 1)의 표본 + 2)의 목표 상품 이미지만 꺼내
   긴 변 ≤384px, JPEG q90 으로 data/raw/fashionrec/images/<item_id>.jpg 에 저장 (data/raw 는 git 제외).
   투명 배경(RGBA 등)은 흰 배경에 합성.
4) 출력:
   --stage meta   (1·2, 이미지 tar 불필요 → 번역을 먼저 시작할 수 있다)
     data/fashionrec_ft/caption_sample.jsonl  표본 30,000개 (item_id, description_en, category, source)
     data/fashionrec_ft/dialogs_en.jsonl      dialog_id, shard, human_turns_en, targets[{item_id, description_en,
                                              category, subcategory}], partial_outfit_ids, partial_image, history_ids
   --stage images (3, 이미지를 찾은 상품만)
     data/fashionrec_ft/items.jsonl           item_id, description_en, category, image, in_caption_sample, is_dialog_target
   data/fashionrec_ft/prepare_stats.json
   --follow: tar.gz 가 아직 내려받는 중이면 파일 끝에서 기다렸다가 이어 읽는다 (다운로드 로그에 done 이 찍히고
             더 늘지 않으면 끝). 결과는 다 받은 뒤 한 번에 읽은 것과 같다.

  python exp_finetune/prepare_fashionrec.py --stage meta
  python exp_finetune/prepare_fashionrec.py --stage images [--follow] [--workers 32]
"""
import argparse
import io
import json
import os
import random
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shoebot import config  # noqa: E402

RAW = os.path.join(config.DATA, "raw", "fashionrec")
OUT = os.path.join(config.DATA, "fashionrec_ft")
IMG_DIR = os.path.join(RAW, "images")
DLG_IMG_DIR = os.path.join(RAW, "dialog_images")
SHARDS = {"basic": os.path.join(RAW, "data", "basic_recommendation", "train", "000.tar"),
          "personalized": os.path.join(RAW, "data", "personalized_recommendation", "train", "000.tar")}
MAX_SIDE = 384
SEED = 0


def resize_save(args):
    """(bytes, out_path) → (out_path, ok, size). 긴 변 ≤ MAX_SIDE, 흰 배경 합성, JPEG q90."""
    data, out = args
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.BICUBIC)
        tmp = out + ".tmp"
        im.save(tmp, "JPEG", quality=90)
        os.replace(tmp, out)
        return out, True, im.size
    except Exception as e:  # 손상 이미지
        return out, False, str(e)[:100]


def load_dialogs():
    dialogs = []
    for shard, path in SHARDS.items():
        t = tarfile.open(path)
        members = {m.name: m for m in t.getmembers()}
        keys = sorted(n[:-5] for n in members if n.endswith(".json"))
        for k in keys:
            d = json.load(t.extractfile(members[k + ".json"]))
            jpg = members.get(k + ".jpg")
            dialogs.append({
                "dialog_id": f"{shard}/{k}", "shard": shard, "key": k, "source": d.get("source"),
                "human_turns_en": [c["value"] for c in d["conversation"] if c["from"] == "human"],
                "n_gpt_turns": sum(1 for c in d["conversation"] if c["from"] == "gpt"),
                "targets": [{"item_id": x["item_id"], "description_en": x.get("description", ""),
                             "category": x.get("category", ""), "subcategory": x.get("subcategory", "")}
                            for x in d["target_items"]],
                "partial_outfit_ids": [x["item_id"] for x in d.get("partial_outfit", [])],
                "history_ids": [x["item_id"] for x in d.get("history", [])] if shard == "personalized" else None,
                "_jpg": t.extractfile(jpg).read() if jpg is not None else None,
            })
        t.close()
    return dialogs


class FollowFile:
    """내려받는 중인 파일을 순차로 읽는다. 끝에 닿으면 파일이 커지길 기다리고, 다운로드 로그에 'done' 이 있고
    더 커지지 않으면 EOF."""

    def __init__(self, path, done_log, poll=10.0):
        self.f = open(path, "rb")
        self.path, self.done_log, self.poll = path, done_log, poll

    def _done(self):
        try:
            return "done" in open(self.done_log).read()
        except OSError:
            return False

    def read(self, n=-1):
        while True:
            b = self.f.read(n)
            if b or n == 0:
                return b
            if self._done() and self.f.tell() >= os.path.getsize(self.path):
                return b""
            time.sleep(self.poll)

    def close(self):
        self.f.close()


def stage_meta(a):
    import pandas as pd
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)

    df = pd.read_parquet(os.path.join(RAW, "meta", "items_full.parquet"),
                         columns=["item_id", "source", "ori_category", "gen_description"])
    for c in ("item_id", "source", "ori_category", "gen_description"):
        df[c] = df[c].fillna("").astype(str).str.strip()
    nonempty = df[df["gen_description"] != ""]
    pool = sorted(nonempty["item_id"].astype(str).tolist())
    sample = set(random.Random(SEED).sample(pool, a.n))
    meta = {r.item_id: r for r in nonempty.itertuples()}
    print(f"items_full: {len(df)} rows, non-empty English caption {len(pool)}, sampled {len(sample)}", flush=True)

    dialogs = load_dialogs()
    tgt_info = {}
    for d in dialogs:
        for x in d["targets"]:
            tgt_info.setdefault(x["item_id"], x)
    print(f"dialogs: {len(dialogs)} ({sum(d['shard'] == 'basic' for d in dialogs)} basic), "
          f"unique target items {len(tgt_info)}", flush=True)

    cat_of = lambda iid: ((tgt_info.get(iid) and "/".join(x for x in (tgt_info[iid]["category"], tgt_info[iid]["subcategory"]) if x))  # noqa: E731
                          or meta[iid].ori_category or "")
    with open(os.path.join(OUT, "caption_sample.jsonl"), "w", encoding="utf-8") as f:
        for iid in sorted(sample):
            f.write(json.dumps({"item_id": iid, "description_en": meta[iid].gen_description, "category": cat_of(iid),
                                "source": meta[iid].source}, ensure_ascii=False) + "\n")
    with ProcessPoolExecutor(a.workers) as ex:
        # 대화 부분 코디 사진
        jobs = []
        for d in dialogs:
            if d["_jpg"] is not None:
                p = os.path.join(DLG_IMG_DIR, d["shard"], d["key"] + ".jpg")
                os.makedirs(os.path.dirname(p), exist_ok=True)
                jobs.append((d["_jpg"], p))
        dlg_ok = {p for p, ok, _ in ex.map(resize_save, jobs, chunksize=64) if ok}
        for d in dialogs:
            p = os.path.join(DLG_IMG_DIR, d["shard"], d["key"] + ".jpg")
            d["partial_image"] = os.path.relpath(p, config.ROOT) if p in dlg_ok else None
            d.pop("_jpg")
        print(f"dialog partial-outfit images saved: {len(dlg_ok)} / {len(dialogs)} ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(OUT, "dialogs_en.jsonl"), "w", encoding="utf-8") as f:
        for d in dialogs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    st = {"items_full_rows": int(len(df)), "nonempty_caption": len(pool), "caption_sample": len(sample),
          "dialogs": len(dialogs), "dialogs_by_shard": {s: sum(d["shard"] == s for d in dialogs) for s in SHARDS},
          "dialog_partial_images": len(dlg_ok), "dialog_target_items": len(tgt_info), "seed": SEED,
          "max_side": MAX_SIDE, "meta_elapsed_sec": round(time.time() - t0, 1)}
    json.dump(st, open(os.path.join(OUT, "prepare_stats.json"), "w"), indent=1)
    print(json.dumps(st, indent=1))


def stage_images(a):
    t0 = time.time()
    os.makedirs(IMG_DIR, exist_ok=True)
    sample = {json.loads(l)["item_id"]: json.loads(l) for l in open(os.path.join(OUT, "caption_sample.jsonl"), encoding="utf-8")}
    dialogs = [json.loads(l) for l in open(os.path.join(OUT, "dialogs_en.jsonl"), encoding="utf-8")]
    tgt_info = {}
    for d in dialogs:
        for x in d["targets"]:
            tgt_info.setdefault(x["item_id"], x)
    need = set(sample) | set(tgt_info)
    with ProcessPoolExecutor(a.workers) as ex:
        # 상품 이미지: tar.gz 한 번 스트리밍
        found, failed, n_members = {}, {}, 0
        futs = []
        src = os.path.join(RAW, "data", "item_images.tar.gz")
        fobj = FollowFile(src, os.path.join(config.ROOT, "logs", "setup", "dl_fashionrec.log")) if a.follow else open(src, "rb")
        tar = tarfile.open(fileobj=fobj, mode="r|gz")
        for m in tar:
            if not m.isfile():
                continue
            n_members += 1
            stem = os.path.splitext(os.path.basename(m.name))[0]
            if stem in need and stem not in found:
                found[stem] = None
                futs.append((stem, ex.submit(resize_save, (tar.extractfile(m).read(),
                                                           os.path.join(IMG_DIR, stem + ".jpg")))))
            if n_members % 20000 == 0:
                print(f"  tar members {n_members}, matched {len(found)} ({time.time() - t0:.0f}s)", flush=True)
        tar.close()
        for stem, f in futs:
            _, ok, info = f.result()
            if ok:
                found[stem] = info
            else:
                failed[stem] = info
                found.pop(stem)
    print(f"tar members {n_members}; images saved {len(found)} of needed {len(need)}; failed {len(failed)} "
          f"({time.time() - t0:.0f}s)", flush=True)

    items = []
    for iid in sorted(need):
        if iid not in found:
            continue
        r, ti = sample.get(iid), tgt_info.get(iid)
        cat = (ti and "/".join(x for x in (ti["category"], ti["subcategory"]) if x)) or (r["category"] if r else "")
        items.append({"item_id": iid, "description_en": r["description_en"] if r else ti["description_en"],
                      "category": cat or "", "source": r["source"] if r else None,
                      "image": os.path.relpath(os.path.join(IMG_DIR, iid + ".jpg"), config.ROOT),
                      "in_caption_sample": iid in sample, "is_dialog_target": iid in tgt_info})
    with open(os.path.join(OUT, "items.jsonl"), "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    st = json.load(open(os.path.join(OUT, "prepare_stats.json")))
    st.update({"caption_sample_with_image": sum(it["in_caption_sample"] for it in items),
               "dialog_target_items_with_image": sum(it["is_dialog_target"] for it in items),
               "images_needed": len(need), "images_saved": len(found), "images_failed": len(failed),
               "tar_members": n_members, "images_elapsed_sec": round(time.time() - t0, 1)})
    json.dump(st, open(os.path.join(OUT, "prepare_stats.json"), "w"), indent=1)
    print(json.dumps(st, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["meta", "images"])
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--follow", action="store_true")
    a = ap.parse_args()
    stage_meta(a) if a.stage == "meta" else stage_images(a)


if __name__ == "__main__":
    main()

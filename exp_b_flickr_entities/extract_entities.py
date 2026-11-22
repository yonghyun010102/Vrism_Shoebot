"""Flickr30K Entities 공식 test/val 분할(각 1,000장) 이미지·캡션·엔티티 주석 추출 → data/flickr30k_entities/{split}/

엔티티: 캡션 구절 [/EN#id/type phrase] 를 id 별로 모은다 (type: people, clothing, bodyparts, ...).
박스: Annotations/*.xml 의 object(name=id) bndbox.
착용자 연결(clothing → people): (1) 옷 박스가 사람 박스 안에 들어가는 비율(포함률) 최대인 사람, 포함률 ≥ 0.5
                                (2) 박스가 없거나 (1) 실패 시, 같은 문장에서 옷 구절 바로 앞의 사람 구절(문장 다수결)
  python extract_entities.py
"""
import collections, json, os, re, zipfile
import xml.etree.ElementTree as ET

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(ROOT, "data", "raw")
ENT = os.path.join(RAW, "flickr30k_entities")
OUT = os.path.join(ROOT, "data", "flickr30k_entities")
PH = re.compile(r"\[/EN#(\d+)/(\S+) ([^\]]+)\]")


def parse_sent(line):
    """반환: (평문 캡션, [(id, types, phrase, 문장 내 시작 위치)])"""
    plain, ents, pos = "", [], 0
    for m in PH.finditer(line):
        plain += line[pos:m.start()]
        ents.append((m.group(1), m.group(2).split("/"), m.group(3), len(plain)))
        plain += m.group(3)
        pos = m.end()
    plain += line[pos:]
    return plain.strip(), ents


def boxes(xml_path):
    b = collections.defaultdict(list)
    for o in ET.parse(xml_path).getroot().findall("object"):
        bb = o.find("bndbox")
        if bb is None:
            continue
        box = [int(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]
        for n in o.findall("name"):
            b[n.text].append(box)
    return b


def contain(c, p):
    ix = max(0, min(c[2], p[2]) - max(c[0], p[0])); iy = max(0, min(c[3], p[3]) - max(c[1], p[1]))
    a = (c[2] - c[0]) * (c[3] - c[1])
    return ix * iy / a if a > 0 else 0.0


def main():
    z = zipfile.ZipFile(os.path.join(RAW, "flickr30k_hf", "flickr30k-images.zip"))
    names = {os.path.basename(n): n for n in z.namelist() if n.endswith(".jpg")}
    for split in ["test", "val"]:
        ids = [l.strip() for l in open(os.path.join(ENT, "repo", f"{split}.txt")) if l.strip()]
        os.makedirs(os.path.join(OUT, split, "images"), exist_ok=True)
        meta, stat = [], collections.Counter()
        for iid in ids:
            fn = iid + ".jpg"
            dst = os.path.join(OUT, split, "images", fn)
            if not os.path.exists(dst):
                open(dst, "wb").write(z.read(names[fn]))
            caps, ents = [], {}
            sent_wearer = collections.defaultdict(collections.Counter)
            for line in open(os.path.join(ENT, "ann", "Sentences", iid + ".txt"), encoding="utf-8"):
                plain, es = parse_sent(line.strip())
                caps.append(plain)
                last_person = None
                for eid, types, phrase, _ in es:
                    e = ents.setdefault(eid, {"id": eid, "types": types, "phrases": []})
                    if phrase not in e["phrases"]:
                        e["phrases"].append(phrase)
                    if "people" in types and eid != "0":
                        last_person = eid
                    if "clothing" in types and last_person:
                        sent_wearer[eid][last_person] += 1
            bx = boxes(os.path.join(ENT, "ann", "Annotations", iid + ".xml"))
            for e in ents.values():
                e["boxes"] = bx.get(e["id"], [])
            people = [e for e in ents.values() if "people" in e["types"] and e["id"] != "0"]
            for e in ents.values():
                if "clothing" not in e["types"] or e["id"] == "0":
                    continue
                best, bs = None, 0.0
                for p in people:
                    s = max((contain(c, pb) for c in e["boxes"] for pb in p["boxes"]), default=0.0)
                    if s > bs:
                        best, bs = p["id"], s
                if best and bs >= 0.5:
                    e["wearer"], e["wearer_by"] = best, f"box_contain={bs:.2f}"
                elif sent_wearer[e["id"]]:
                    e["wearer"], e["wearer_by"] = sent_wearer[e["id"]].most_common(1)[0][0], "sentence"
                else:
                    e["wearer"], e["wearer_by"] = None, None
                stat["clothing"] += 1
                stat["clothing_with_box"] += bool(e["boxes"])
                stat["wearer_" + (e["wearer_by"] or "none").split("=")[0]] += 1
            stat["images_with_clothing"] += any("clothing" in e["types"] for e in ents.values())
            meta.append({"image_id": iid, "filename": fn, "captions": caps,
                         "entities": [e for e in ents.values() if e["id"] != "0"]})
        json.dump(meta, open(os.path.join(OUT, split, "meta.json"), "w"), ensure_ascii=False, indent=1)
        print(split, len(meta), dict(stat))


if __name__ == "__main__":
    main()

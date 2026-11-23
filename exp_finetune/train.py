"""LoRA 대조학습: Qwen3-VL-Embedding-8B @2c45655 의 마지막 토큰 임베딩(= retrieval head 경로).

공식 임베더(모델 저장소 scripts/qwen3_vl_embedding.py 의 Qwen3VLEmbedder)를 shoebot/encoder.py 와 똑같이 불러오고,
그 format_model_input / _preprocess_inputs / _pooling_last 를 그대로 써서 학습 입력 = 평가 입력 형식이 되게 한다.
instruction 은 질의·문서 모두 config.DOC_INSTRUCTION. 출력 임베딩은 L2 정규화.

고정 설정 (조정하지 않음):
  LoRA: language model 의 q,k,v,o,gate,up,down (비전 타워 고정), r=32, alpha=64, dropout 0.05
  손실: 대칭 InfoNCE (in-batch negative), 온도 0.05. 같은 배치 안에 같은 상품이 두 번 나오면 그 칸은 negative 에서 뺀다.
  배치 128, gradient checkpointing, AdamW lr 1e-4 (torch 기본 betas·eps·weight_decay 0.01), cosine + warmup 5%,
  bf16 (autocast; LoRA 가중치는 fp32), seed 0, 1 epoch, 마지막 미달 배치는 버림.

  --stage ft1: (한국어 캡션 텍스트 → 상품 이미지), data/fashionrec_ft/captions_ko.jsonl
  --stage ft2: FT-1 어댑터에서 이어서 (대화 질의 → 목표 상품 이미지), data/fashionrec_ft/dialogs_ko.jsonl
      질의 = 그 목표를 요청한 데까지의 한국어 human 턴 (basic: 목표 i 에 턴 1..i, personalized: 턴 1), 줄바꿈으로 이음.
      고정 50% (random.Random(0)) 질의에는 부분 코디 사진을 같이 넣는다 (질의 쪽 멀티모달).
  어댑터 저장: checkpoints/ft1/, checkpoints/ft2/ → make_encoder("8B+lora:checkpoints/ft1") 로 불러진다.
  로그: logs/supp/ft/train_ft{1,2}.log (code_hash, GPU 이름, loss 곡선, 걸린 시간)

  CUDA_VISIBLE_DEVICES=6 HF_HUB_OFFLINE=1 python exp_finetune/train.py --stage ft1
"""
import argparse
import importlib.util
import json
import math
import os
import platform
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shoebot import config  # noqa: E402
from shoebot.metrics import code_hash, gpu_name  # noqa: E402

FT = os.path.join(config.DATA, "fashionrec_ft")
CKPT = os.path.join(config.ROOT, "checkpoints")
LOGDIR = os.path.join(config.ROOT, "logs", "supp", "ft")
HP = dict(lora_r=32, lora_alpha=64, lora_dropout=0.05,
          lora_targets=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
          temperature=0.05, batch_size=128, lr=1e-4, weight_decay=0.01, warmup_frac=0.05, epochs=1, seed=0,
          dtype="bf16", grad_checkpointing=True, query_image_frac_ft2=0.5)
# language model 의 선형층만 (비전 타워의 attn.qkv/proj, mlp.linear_fc* 와 merger 는 제외)
TARGET_RE = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"


class Log:
    """RunLog 와 같은 머리말(시작 시각, code_hash, host·GPU)을 쓰는 학습 로그."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "w", encoding="utf-8")
        self.log(f"start_time: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
        self.log(f"code_hash: {code_hash()}")
        self.log(f"host: {platform.node()}  gpu: {gpu_name()}  CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '-')}")

    def log(self, msg):
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()

    def close(self):
        self.log(f"end_time: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
        self.f.close()


def load_embedder():
    """shoebot/encoder.py TextEncoder 와 같은 방식으로 공식 Qwen3VLEmbedder 를 불러온다."""
    repo, rev = config.EMBED_MODELS["8B"]
    path = snapshot_download(repo, revision=rev, local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1")
    spec = importlib.util.spec_from_file_location("qwen3_vl_embedding", os.path.join(path, "scripts", "qwen3_vl_embedding.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    emb = mod.Qwen3VLEmbedder(model_name_or_path=path, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    return mod, emb, path


def cpu_featurizer(mod, emb):
    """DataLoader 워커용: 같은 Qwen3VLEmbedder 클래스의 인스턴스를 모델 없이 만든다 (format_model_input·
    _preprocess_inputs 가 그대로 같은 코드·같은 설정으로 돈다)."""
    fe = mod.Qwen3VLEmbedder.__new__(mod.Qwen3VLEmbedder)
    for k in ("max_length", "min_pixels", "max_pixels", "total_pixels", "fps", "num_frames", "max_frames",
              "default_instruction", "processor"):
        setattr(fe, k, getattr(emb, k))
    return fe


def _img(p):
    from PIL import Image
    return Image.open(os.path.join(config.ROOT, p)).convert("RGB")  # encoder._load_image 와 같은 변환


class Collate:
    def __init__(self, fe):
        self.fe = fe

    def conv(self, text=None, image=None):
        return self.fe.format_model_input(text=text, image=_img(image) if image else None,
                                          instruction=config.DOC_INSTRUCTION)

    def __call__(self, batch):
        q = self.fe._preprocess_inputs([self.conv(b["q_text"], b.get("q_image")) for b in batch])
        d = self.fe._preprocess_inputs([self.conv(None, b["d_image"]) for b in batch])
        return dict(q), dict(d), [b["item_id"] for b in batch]


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def ft1_pairs():
    rows = read_jsonl(os.path.join(FT, "captions_ko.jsonl"))
    return [{"q_text": r["description_ko"], "d_image": r["image"], "item_id": r["item_id"]} for r in rows], {
        "source": "captions_ko.jsonl", "pairs": len(rows)}


def ft2_pairs():
    items = {r["item_id"]: r for r in read_jsonl(os.path.join(FT, "items.jsonl"))}
    pairs, skipped = [], {"basic_turn_target_mismatch": 0, "target_without_image": 0}
    for d in read_jsonl(os.path.join(FT, "dialogs_ko.jsonl")):
        turns, tg = d["human_turns_ko"], d["targets"]
        if d["shard"] == "basic":
            if len(turns) != len(tg):  # gpt 턴 i 가 target i 를 추천하는 구조가 아니면 제외
                skipped["basic_turn_target_mismatch"] += 1
                continue
            plan = [(i, "\n".join(turns[:i + 1])) for i in range(len(tg))]
        else:
            plan = [(0, turns[0])]
        for i, text in plan:
            iid = tg[i]["item_id"]
            if iid not in items:
                skipped["target_without_image"] += 1
                continue
            pairs.append({"dialog_id": d["dialog_id"], "target_idx": i, "q_text": text,
                          "partial_image": d.get("partial_image"), "d_image": items[iid]["image"], "item_id": iid})
    cand = [k for k, p in enumerate(pairs) if p["partial_image"]]
    with_img = set(random.Random(HP["seed"]).sample(cand, int(round(HP["query_image_frac_ft2"] * len(pairs)))))
    for k, p in enumerate(pairs):
        if k in with_img:
            p["q_image"] = p["partial_image"]
    info = {"source": "dialogs_ko.jsonl", "pairs": len(pairs), "pairs_basic": sum(p["dialog_id"].startswith("basic") for p in pairs),
            "pairs_personalized": sum(p["dialog_id"].startswith("personalized") for p in pairs),
            "pairs_with_query_image": len(with_img), "unique_target_items": len({p["item_id"] for p in pairs}),
            "skipped": skipped}
    with open(os.path.join(FT, "ft2_pairs.jsonl"), "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    return pairs, info


def embed(model, inputs, dev):
    inputs = {k: v.to(dev, non_blocking=True) for k, v in inputs.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(**inputs)
    e = POOL["fn"](out.last_hidden_state, inputs["attention_mask"])  # 공식 _pooling_last (마지막 유효 토큰)
    return F.normalize(e.float(), p=2, dim=-1)


POOL = {}  # load_embedder 후 Qwen3VLEmbedder._pooling_last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["ft1", "ft2"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=0, help="디버그용 (0 = 1 epoch 전부)")
    ap.add_argument("--batch-size", type=int, default=HP["batch_size"], help="OOM 일 때만 64")
    ap.add_argument("--out", default=None)
    ap.add_argument("--debug-pairs", default=None, help="디버그용 쌍 JSONL (q_text, d_image, item_id[, q_image])")
    a = ap.parse_args()
    hp = dict(HP, batch_size=a.batch_size)
    out_dir = a.out or os.path.join(CKPT, a.stage)
    dbg = "_debug" if (a.max_steps or a.debug_pairs) else ""
    L = Log(os.path.join(LOGDIR, f"train_{a.stage}{dbg}.log"))
    random.seed(hp["seed"])
    np.random.seed(hp["seed"])
    torch.manual_seed(hp["seed"])
    torch.cuda.manual_seed_all(hp["seed"])

    if a.debug_pairs:
        pairs = read_jsonl(a.debug_pairs)
        info = {"source": a.debug_pairs, "pairs": len(pairs), "debug": True}
    else:
        pairs, info = ft1_pairs() if a.stage == "ft1" else ft2_pairs()
    L.log(f"data: {json.dumps(info, ensure_ascii=False)}")
    t_load = time.time()
    mod, emb, path = load_embedder()
    POOL["fn"] = mod.Qwen3VLEmbedder._pooling_last
    L.log(f"base: {config.EMBED_MODELS['8B'][0]}@{os.path.basename(path)} instruction={config.DOC_INSTRUCTION!r} "
          f"(load {time.time() - t_load:.1f}s)")
    base = emb.model
    base.config.use_cache = False
    if hp["grad_checkpointing"]:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    from peft import LoraConfig, PeftModel, get_peft_model
    if a.stage == "ft1":
        cfg = LoraConfig(r=hp["lora_r"], lora_alpha=hp["lora_alpha"], lora_dropout=hp["lora_dropout"], bias="none",
                         target_modules=TARGET_RE)
        model = get_peft_model(base, cfg)
        init_from = None
    else:
        init_from = os.path.relpath(os.path.join(CKPT, "ft1" if not dbg else "debug_ft1"), config.ROOT)
        model = PeftModel.from_pretrained(base, os.path.join(config.ROOT, init_from), is_trainable=True)
    lora_names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert lora_names and all("lora_" in n and "language_model" in n for n in lora_names), lora_names[:5]
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    L.log(f"LoRA: init_from={init_from} trainable {n_tr:,} / {n_all:,} params, {len(lora_names)} tensors, "
          f"example {lora_names[0]}, dtype {dict(model.named_parameters())[lora_names[0]].dtype}")
    L.log(f"hyperparameters (fixed): {json.dumps(hp)}")
    dev = base.device

    g = torch.Generator()
    g.manual_seed(hp["seed"])
    dl = torch.utils.data.DataLoader(pairs, batch_size=hp["batch_size"], shuffle=True, drop_last=True, generator=g,
                                     num_workers=a.workers, collate_fn=Collate(cpu_featurizer(mod, emb)),
                                     prefetch_factor=4 if a.workers else None, persistent_workers=False)
    steps = len(dl) * hp["epochs"]
    if a.max_steps:
        steps = min(steps, a.max_steps)
    warm = math.ceil(hp["warmup_frac"] * steps)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=hp["weight_decay"])
    from transformers import get_cosine_schedule_with_warmup
    sch = get_cosine_schedule_with_warmup(opt, warm, steps)
    L.log(f"steps {steps} (pairs {len(pairs)}, batch {hp['batch_size']}, dropped last {len(pairs) % hp['batch_size']}), "
          f"warmup {warm}")

    model.train()
    t0 = time.time()
    curve = []
    step = 0
    for ep in range(hp["epochs"]):
        for q_in, d_in, ids in dl:
            if step >= steps:
                break
            q = embed(model, q_in, dev)
            d = embed(model, d_in, dev)
            logits = q @ d.T / hp["temperature"]
            same = torch.tensor([[x == y for y in ids] for x in ids], device=dev)
            eye = torch.eye(len(ids), dtype=torch.bool, device=dev)
            logits = logits.masked_fill(same & ~eye, float("-inf"))  # 같은 상품 중복은 negative 에서 제외
            tgt = torch.arange(len(ids), device=dev)
            loss = (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt)) / 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, float("inf"))  # 기록만 (clip 안 함)
            opt.step()
            sch.step()
            step += 1
            with torch.no_grad():
                acc = (logits.argmax(1) == tgt).float().mean().item()
            curve.append({"step": step, "loss": loss.item(), "acc_q2d": acc, "lr": sch.get_last_lr()[0],
                          "grad_norm": float(gn), "dup_pairs": int((same & ~eye).sum().item() // 2),
                          "q_tokens": int(q_in["input_ids"].shape[1]), "elapsed": time.time() - t0})
            if step == 1 or step % 5 == 0 or step == steps:
                c = curve[-1]
                L.log(f"step {step}/{steps} loss {c['loss']:.4f} acc {c['acc_q2d']:.3f} lr {c['lr']:.2e} "
                      f"gnorm {c['grad_norm']:.3f} dup {c['dup_pairs']} qlen {c['q_tokens']} "
                      f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GB {c['elapsed']:.0f}s")
    wall = time.time() - t0
    last = curve[-10:]
    L.log(f"done: {step} steps, wall {wall:.0f}s ({wall / 60:.1f} min), first loss {curve[0]['loss']:.4f}, "
          f"final loss {curve[-1]['loss']:.4f}, mean of last 10 {np.mean([c['loss'] for c in last]):.4f}, "
          f"peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")

    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    # 저장·불러오기 확인용: 학습 직후(병합 전, eval 모드) 고정 입력 8개의 임베딩
    model.eval()
    fe = cpu_featurizer(mod, emb)
    sp = pairs[:4]
    conv = [Collate(fe).conv(p["q_text"], p.get("q_image")) for p in sp] + [Collate(fe).conv(None, p["d_image"]) for p in sp]
    with torch.no_grad():
        se = torch.cat([embed(model, dict(fe._preprocess_inputs([c])), dev) for c in conv]).cpu().numpy()
    np.save(os.path.join(out_dir, "sanity_emb.npy"), se)
    json.dump({"inputs": [{"q_text": p["q_text"], "q_image": p.get("q_image")} for p in sp] +
                         [{"d_image": p["d_image"]} for p in sp]},
              open(os.path.join(out_dir, "sanity_inputs.json"), "w"), ensure_ascii=False, indent=1)
    json.dump({"stage": a.stage, "base": f"{config.EMBED_MODELS['8B'][0]}@{config.EMBED_MODELS['8B'][1]}",
               "init_from": init_from, "hp": hp, "data": info, "steps": step, "wall_sec": wall,
               "final_loss": curve[-1]["loss"], "last10_mean_loss": float(np.mean([c["loss"] for c in last])),
               "code_hash": code_hash(), "gpu": gpu_name(), "target_modules_regex": TARGET_RE},
              open(os.path.join(out_dir, "train_info.json"), "w"), ensure_ascii=False, indent=1)
    json.dump(curve, open(os.path.join(LOGDIR, f"train_{a.stage}{dbg}_curve.json"), "w"))
    L.log(f"saved adapter → {os.path.relpath(out_dir, config.ROOT)}")
    L.close()


if __name__ == "__main__":
    main()

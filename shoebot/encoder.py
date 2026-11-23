"""인코더: Qwen/Qwen3-VL-Embedding-8B (최종, 텍스트 모드) + 백본 비교·학습용 후보 + 4필드 레코드 임베딩.

모델 저장소에 들어 있는 공식 scripts/qwen3_vl_embedding.py 의 Qwen3VLEmbedder 를 그대로 불러 쓴다
(last-token pooling + L2 정규화, bf16, sdpa). 질의·상품 모두 같은 instruction(config.DOC_INSTRUCTION).
임베딩은 data/cache/emb/ 에 입력 해시로 캐시한다 (없으면 계산해서 저장).

make_encoder(name):
  "8B" (기본·최종) | "2B"           : Qwen3-VL-Embedding, 텍스트 모드 encode() + 이미지 모드 encode_images()
  "8B+lora:<adapter 경로>"          : 8B 에 학습한 LoRA 어댑터를 합쳐서 (exp_finetune/train.py 산출물)
  "kalm"                            : 1차년도 백본 KaLM (텍스트 전용, 1차년도와 같이 prompt 없음)
  "fashionclip"                     : FashionCLIP (CLIP ViT-B/32 패션 미세조정, 영문 텍스트 인코더, 77토큰)
"""
import hashlib
import importlib.util
import json
import os
import time

import numpy as np
import torch
from huggingface_hub import snapshot_download

from . import config, schema4


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class _Cached:
    """encode()/encode_images() 의 npy 캐시와 시간 측정 공통부. 하위 클래스는 _raw(texts), _raw_images(imgs)."""
    kind = "base"

    def _cache_path(self, cache_name, payload):
        key = hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()[:16]
        return os.path.join(self.cache_dir, f"{cache_name}.{self.kind}.{key}.npy")

    def encode(self, texts, cache_name=None):
        if not texts:
            return np.zeros((0, 1), dtype="float32")
        if cache_name:
            p = self._cache_path(cache_name, [self.kind, texts])
            if os.path.exists(p):
                return np.load(p)
            e = self._raw(texts)
            np.save(p, e)
            return e
        return self._raw(texts)

    def encode_images(self, images, keys, cache_name=None):
        """images: 파일 경로 또는 PIL 이미지 목록. keys: 캐시 키용 문자열(이미지 ID·박스 등) 목록."""
        if cache_name:
            p = self._cache_path(cache_name, [self.kind, "image", keys])
            if os.path.exists(p):
                return np.load(p)
            e = self._raw_images(images)
            np.save(p, e)
            return e
        return self._raw_images(images)

    def encode_timed(self, texts):
        """온라인 질의 인코딩 + 소요시간 (GPU 동기화 포함)."""
        _sync()
        t0 = time.perf_counter()
        e = self._raw(texts)
        _sync()
        return e, time.perf_counter() - t0


def _load_image(x):
    from PIL import Image
    return Image.open(x).convert("RGB") if isinstance(x, str) else x.convert("RGB")


class TextEncoder(_Cached):
    """Qwen3-VL-Embedding (이름은 기존 코드 호환을 위해 TextEncoder 그대로). kind 가 캐시 파일 이름·키에 들어간다."""

    def __init__(self, model="8B", batch_size=16, lora=None):
        repo, rev = config.EMBED_MODELS[model]
        self.repo = repo
        self.kind = model if not lora else f"{model}+{os.path.basename(os.path.normpath(lora))}"
        self.path = snapshot_download(repo, revision=rev, local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1")
        self.revision = os.path.basename(self.path)
        spec = importlib.util.spec_from_file_location(
            "qwen3_vl_embedding", os.path.join(self.path, "scripts", "qwen3_vl_embedding.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        t0 = time.perf_counter()
        self.model = mod.Qwen3VLEmbedder(model_name_or_path=self.path, torch_dtype=torch.bfloat16,
                                         attn_implementation="sdpa")
        self.lora = lora
        if lora:
            from peft import PeftModel
            self.model.model = PeftModel.from_pretrained(self.model.model, lora).merge_and_unload()
            self.model.model.eval()
        self.load_sec = time.perf_counter() - t0
        self.batch_size = batch_size
        self.cache_dir = os.path.join(config.CACHE, "emb")
        os.makedirs(self.cache_dir, exist_ok=True)

    def describe(self):
        extra = f", lora={self.lora}" if self.lora else ""
        return f"{self.repo}@{self.revision} (bf16, batch={self.batch_size}{extra}, load {self.load_sec:.1f}s)"

    @torch.no_grad()
    def _raw(self, texts):
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = [{"instruction": config.DOC_INSTRUCTION, "text": t} for t in texts[i:i + self.batch_size]]
            out.append(self.model.process(batch).float().cpu().numpy())
        return np.concatenate(out, 0) if out else np.zeros((0, 1), "float32")

    @torch.no_grad()
    def _raw_images(self, images):
        out = []
        for i in range(0, len(images), self.batch_size):
            batch = [{"instruction": config.DOC_INSTRUCTION, "image": _load_image(x)} for x in images[i:i + self.batch_size]]
            out.append(self.model.process(batch).float().cpu().numpy())
        return np.concatenate(out, 0) if out else np.zeros((0, 1), "float32")


class KalmEncoder(_Cached):
    """1차년도 백본. sentence-transformers, prompt 없음(1차년도와 같음), L2 정규화. 텍스트 전용."""
    kind = "kalm"

    def __init__(self, batch_size=64):
        from sentence_transformers import SentenceTransformer
        repo, rev = config.KALM_MODEL
        t0 = time.perf_counter()
        self.m = SentenceTransformer(repo, revision=rev, device="cuda" if torch.cuda.is_available() else "cpu")
        self.load_sec = time.perf_counter() - t0
        self.repo, self.revision, self.batch_size = repo, rev, batch_size
        self.cache_dir = os.path.join(config.CACHE, "emb")
        os.makedirs(self.cache_dir, exist_ok=True)

    def describe(self):
        return f"{self.repo}@{self.revision} (no prompt = 1차년도, batch={self.batch_size}, load {self.load_sec:.1f}s)"

    def _raw(self, texts):
        return self.m.encode(texts, batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True,
                             show_progress_bar=False).astype("float32")

    def _raw_images(self, images):
        raise ValueError("KaLM 은 텍스트 전용")


class ClipEncoder(_Cached):
    """FashionCLIP (transformers CLIPModel). 텍스트는 77토큰에서 자른다. 이미지·텍스트 모두 L2 정규화."""
    kind = "fashionclip"

    def __init__(self, batch_size=64):
        from transformers import CLIPModel, CLIPProcessor
        repo, rev = config.FASHIONCLIP_MODEL
        t0 = time.perf_counter()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.m = CLIPModel.from_pretrained(repo, revision=rev).to(dev).eval()
        self.p = CLIPProcessor.from_pretrained(repo, revision=rev)
        self.dev = dev
        self.load_sec = time.perf_counter() - t0
        self.repo, self.revision, self.batch_size = repo, rev, batch_size
        self.cache_dir = os.path.join(config.CACHE, "emb")
        os.makedirs(self.cache_dir, exist_ok=True)

    def describe(self):
        return f"{self.repo}@{self.revision} (fp32, text max 77 tokens, batch={self.batch_size}, load {self.load_sec:.1f}s)"

    @torch.no_grad()
    def _raw(self, texts):
        out = []
        for i in range(0, len(texts), self.batch_size):
            x = self.p(text=texts[i:i + self.batch_size], return_tensors="pt", padding=True, truncation=True,
                       max_length=77).to(self.dev)
            e = self.m.get_text_features(**x)
            e = getattr(e, "pooler_output", e)
            out.append(torch.nn.functional.normalize(e, dim=-1).float().cpu().numpy())
        return np.concatenate(out, 0)

    @torch.no_grad()
    def _raw_images(self, images):
        out = []
        for i in range(0, len(images), self.batch_size):
            x = self.p(images=[_load_image(v) for v in images[i:i + self.batch_size]], return_tensors="pt").to(self.dev)
            e = self.m.get_image_features(**x)
            e = getattr(e, "pooler_output", e)
            out.append(torch.nn.functional.normalize(e, dim=-1).float().cpu().numpy())
        return np.concatenate(out, 0)


def make_encoder(name="8B", batch_size=None):
    if name == "kalm":
        return KalmEncoder(**({"batch_size": batch_size} if batch_size else {}))
    if name == "fashionclip":
        return ClipEncoder(**({"batch_size": batch_size} if batch_size else {}))
    if "+lora:" in name:
        base, path = name.split("+lora:", 1)
        return TextEncoder(base, lora=path, **({"batch_size": batch_size} if batch_size else {}))
    return TextEncoder(name, **({"batch_size": batch_size} if batch_size else {}))


def encode_records(enc, records, cache_name=None):
    """records: list of {필드: str|None} → (emb [N,4,D], mask [N,4])."""
    texts, where = [], []
    mask = np.zeros((len(records), len(schema4.FIELDS)), dtype=bool)
    for i, r in enumerate(records):
        for k, f in enumerate(schema4.FIELDS):
            if r.get(f):
                texts.append(schema4.field_text(f, r[f]))
                where.append((i, k))
                mask[i, k] = True
    E = enc.encode(texts, cache_name=cache_name)
    out = np.zeros((len(records), len(schema4.FIELDS), E.shape[1]), dtype="float32")
    for (i, k), e in zip(where, E):
        out[i, k] = e
    return out, mask

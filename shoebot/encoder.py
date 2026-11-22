"""텍스트 인코더: Qwen/Qwen3-VL-Embedding-8B (텍스트 모드) + 4필드 레코드 임베딩.

모델 저장소에 들어 있는 공식 scripts/qwen3_vl_embedding.py 의 Qwen3VLEmbedder 를 그대로 불러 쓴다
(last-token pooling + L2 정규화, bf16, sdpa). 질의·상품 모두 같은 instruction(config.DOC_INSTRUCTION).
임베딩은 data/cache/emb/ 에 입력 텍스트 해시로 캐시한다 (없으면 계산해서 저장).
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


class TextEncoder:
    kind = "8B"  # 캐시 파일 이름·키에 들어간다

    def __init__(self, batch_size=16):
        repo, rev = config.EMBED_MODEL
        self.repo = repo
        self.path = snapshot_download(repo, revision=rev, local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1")
        self.revision = os.path.basename(self.path)
        spec = importlib.util.spec_from_file_location(
            "qwen3_vl_embedding", os.path.join(self.path, "scripts", "qwen3_vl_embedding.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        t0 = time.perf_counter()
        self.model = mod.Qwen3VLEmbedder(model_name_or_path=self.path, torch_dtype=torch.bfloat16,
                                         attn_implementation="sdpa")
        self.load_sec = time.perf_counter() - t0
        self.batch_size = batch_size
        self.cache_dir = os.path.join(config.CACHE, "emb")
        os.makedirs(self.cache_dir, exist_ok=True)

    def describe(self):
        return f"{self.repo}@{self.revision} (bf16, batch={self.batch_size}, load {self.load_sec:.1f}s)"

    @torch.no_grad()
    def _raw(self, texts):
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = [{"instruction": config.DOC_INSTRUCTION, "text": t} for t in texts[i:i + self.batch_size]]
            out.append(self.model.process(batch).float().cpu().numpy())
        return np.concatenate(out, 0) if out else np.zeros((0, 1), "float32")

    def encode(self, texts, cache_name=None):
        if not texts:
            return np.zeros((0, 1), dtype="float32")
        if cache_name:
            key = hashlib.sha256(json.dumps([self.kind, texts], ensure_ascii=False).encode()).hexdigest()[:16]
            p = os.path.join(self.cache_dir, f"{cache_name}.{self.kind}.{key}.npy")
            if os.path.exists(p):
                return np.load(p)
            e = self._raw(texts)
            np.save(p, e)
            return e
        return self._raw(texts)

    def encode_timed(self, texts):
        """온라인 질의 인코딩 + 소요시간 (GPU 동기화 포함)."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        e = self._raw(texts)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return e, time.perf_counter() - t0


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

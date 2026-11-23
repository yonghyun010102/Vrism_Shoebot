"""IHDec (arXiv 2606.29960, 공식 코드 github.com/nxcolelxu/IHDec `torchtune/recipes/ihdec.py`) 의
Hugging Face transformers 포팅 — Qwen3-8B (Qwen3ForCausalLM, bf16) 멀티턴 메모리 추적기(mt4·mt5)용.

알고리즘 (공식 `_generate_qwen_single` + `_derive_influence_and_delta` 그대로, delta_interval=1):
  매 디코딩 스텝 t 에서 같은 토큰열에 대해
    P_full                : 전체 맥락
    P_{-R}                : 역할 R 의 메시지 구간 열(key column)을 어텐션에서 막은 분포 (R ∈ {sys, usr, asst})
    P_{-S}, S ⊂ {usr, asst}: 낮은 역할들의 모든 부분집합 조합 (β > 0 일 때만; 공식 코드와 같음)
  영향력 I(R) = JSD(P_full ‖ P_{-R}), 우선순위 sys > usr > asst
  CS(H) = {H 보다 낮은 L : I(L) > I(H)}, 비어 있지 않은 H 마다 Δ_H = log P(·|−CS(H)) − log P(·|−H)
  (공식 코드의 흡수 규칙: CS(H) 가 H 아래 모든 역할이고 2개 이상이면, 그 역할들의 Δ 는 따로 더하지 않음)
  Δ = ΣΔ_H / (‖ΣΔ_H‖₂ + 1e-8),  logit = log P_full + β·0.97^t·Δ,  greedy(argmax).

역할 구간: 공식 `_find_role_positions_chatml` 그대로 — `<|im_start|>ROLE\\n 내용 <|im_end|>` 전체(헤더·끝 토큰 포함).
마지막 생성 헤더(`<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`)는 막지 않는다.

공식 코드와 다른 점 (결과 수식은 같음):
  - 여러 대화를 한 배치로 처리한다 (왼쪽 패딩 + 행별 position_ids + 행별 4D 가산 마스크). 공식은 대화 1개씩.
    full 분기(배치 = 대화 수)와 변형 분기(배치 = 대화 × 변형 수)는 공식처럼 별도 KV 캐시·별도 forward 로 돌린다.
    그래서 β=0 의 토큰열은 같은 묶음의 일반 greedy(full 분기만)와 비트 단위로 같다.
  - 막힌 열을 가진 질의 행도 자기 자신(대각)은 보게 한다 (전부 막힌 행의 NaN 방지). 막힌 토큰의 은닉 상태는
    이후 어떤 질의도 읽지 않으므로 결과에 영향 없음.
  - JSD 를 배치로 한 번에 계산한다 (합산 순서 차이로 1e-7 수준 차이 가능).
  - 스텝별 통계(활성 여부 = CS 하나라도 비어 있지 않음, 역할별 평균 영향력)를 모은다.
"""
import os
import sys
import time
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, FrozenSet, List, Optional

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shoebot import config  # noqa: E402

DECAY = 0.97
MODEL_ID = f"{config.TRACKER_LLM[0]}@{config.TRACKER_LLM[1]}"  # 캐시 키에 들어가는 모델 이름(리비전 포함)


def model_dir():
    return os.path.join(config.HF_MODELS_DIR, config.TRACKER_LLM[0].replace("/", "_"))


# ---------------------------------------------------------------------------
# 공식 코드에서 그대로 옮긴 부분 (역할 위치, 변형 계획)
# ---------------------------------------------------------------------------

def find_role_positions_chatml(token_ids, im_start_id, im_end_id, role_toks_map):
    """공식 `_find_role_positions_chatml` 그대로. ChatML: <|im_start|>ROLE\\nCONTENT<|im_end|>"""
    result = {name: [] for name in role_toks_map}
    ids = token_ids
    n = len(ids)
    i = 0
    while i < n:
        if ids[i] != im_start_id:
            i += 1
            continue
        matched_role = next((name for name, rtoks in role_toks_map.items()
                             if ids[i + 1: i + 1 + len(rtoks)] == rtoks), None)
        k = i + 1
        while k < n and ids[k] != im_end_id:
            k += 1
        if k >= n:
            break  # generation header — no im_end yet
        if matched_role is not None:
            result[matched_role].extend(range(i, k + 1))
        i = k + 1
    return result


@dataclass
class VariantPlan:
    tiers: List[str]
    combo_roles: List[str]
    idx_sys: Optional[int]
    idx_combo: Dict[FrozenSet[str], int]
    block_lists: List[List[int]]


def build_variant_plan(has_sys, has_asst, role_pos, skip_delta):
    """공식 `_build_variant_plan` 그대로 (ipython 역할은 없음)."""
    block_lists, idx_sys = [], None
    if has_sys:
        idx_sys = len(block_lists)
        block_lists.append(role_pos.get("system", []))
    role_positions = {"usr": role_pos.get("user", [])}
    tiers = (["sys"] if has_sys else []) + ["usr"]
    if has_asst and role_pos.get("assistant"):
        role_positions["asst"] = role_pos["assistant"]
        tiers.append("asst")
    combo_roles = [r for r in tiers if r != "sys"]
    idx_combo = {}
    max_combo_size = 1 if skip_delta else len(combo_roles)
    for r in range(1, max_combo_size + 1):
        for subset in combinations(combo_roles, r):
            positions = []
            for role in subset:
                positions += role_positions[role]
            idx_combo[frozenset(subset)] = len(block_lists)
            block_lists.append(positions)
    return VariantPlan(tiers, combo_roles, idx_sys, idx_combo, block_lists)


def conflict_sets(tiers, inf):
    """공식: cs(H) = H 보다 낮은 역할 중 영향력이 H 보다 큰 것."""
    return {H: {r for r in tiers[i + 1:] if inf[r] > inf[H]} for i, H in enumerate(tiers[:-1])}


def delta_terms(tiers, cs):
    """공식 `_derive_influence_and_delta` 의 Δ_H 누적 순서·흡수 규칙 그대로. 반환: [(CS 집합, H)]."""
    out, absorbed = [], set()
    for i, H in enumerate(tiers[:-1]):
        if H in absorbed or not cs[H]:
            continue
        lower_full = set(tiers[i + 1:])
        out.append((frozenset(cs[H]), H))
        if cs[H] == lower_full and len(lower_full) > 1:
            absorbed |= cs[H]
    return out


def jsd_rows(lp, lq):
    """공식 `_jsd` 를 행별로: lp, lq [K, V] (log-prob, float32) → [K]."""
    p, q = lp.exp(), lq.exp()
    log_m = (0.5 * (p + q)).clamp(min=1e-40).log()
    return 0.5 * ((p * (lp - log_m)).sum(-1) + (q * (lq - log_m)).sum(-1))


# ---------------------------------------------------------------------------
# 어텐션: 4D 마스크가 있을 때 GQA 를 KV 복제(repeat_kv) 없이 계산
# ---------------------------------------------------------------------------

def sdpa_grouped(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
    """HF sdpa 는 마스크가 있으면 KV 를 헤드 수만큼 복제(repeat_kv)한다 (배치 디코딩 시간의 약 75%).
    같은 KV 헤드를 쓰는 질의 헤드 g 개를 질의 위치 축으로 접어서 [B, Hkv, g·q, D] 로 한 번에 계산한다.
    헤드별 어텐션은 독립이고 마스크는 헤드마다 같으므로 수식상 repeat_kv 와 같다 (bf16 커널 차이만 있음).
    마스크가 없으면(일반 forward) HF 기본 sdpa 그대로."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    if attention_mask is None:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                                      is_causal=is_causal, **kwargs)
    B, H, q, D = query.shape
    hkv = key.shape[1]
    g = H // hkv
    qg = query.reshape(B, hkv, g * q, D)  # 질의 헤드 h = kv·g + j (repeat_kv 와 같은 대응), 축 순서 (j, 위치)
    m = attention_mask
    if q > 1:
        m = m[:, :, None].expand(B, m.shape[1], g, q, m.shape[-1]).reshape(B, m.shape[1], g * q, m.shape[-1])
    out = F.scaled_dot_product_attention(qg, key, value, attn_mask=m, dropout_p=0.0, scale=scaling)
    return out.reshape(B, H, q, D).transpose(1, 2).contiguous(), None


def register_attention():
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    AttentionInterface.register("sdpa_grouped", sdpa_grouped)
    AttentionMaskInterface.register("sdpa_grouped", sdpa_mask)


# ---------------------------------------------------------------------------
# 디코더
# ---------------------------------------------------------------------------

class IHDecQwen:
    def __init__(self, path=None, device="cuda", dtype=torch.bfloat16, attn="sdpa_grouped"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if attn == "sdpa_grouped":
            register_attention()
        self.attn = attn
        path = path or model_dir()
        t0 = time.perf_counter()
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, device_map=device,
                                                          attn_implementation=attn).eval()
        self.load_sec = time.perf_counter() - t0
        self.dev = next(self.model.parameters()).device
        self.dtype = dtype
        self.neg = torch.finfo(dtype).min
        tk = self.tok
        stop = {tk.eos_token_id} if tk.eos_token_id is not None else set()
        for name in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
            tid = tk.convert_tokens_to_ids(name)
            if tid is not None and tid != tk.unk_token_id:
                stop.add(tid)
        self.stop = stop
        self.pad_id = tk.pad_token_id if tk.pad_token_id is not None else tk.eos_token_id
        self.im_start = tk.convert_tokens_to_ids("<|im_start|>")
        self.im_end = tk.convert_tokens_to_ids("<|im_end|>")
        self.role_toks = {n: tk.encode(n, add_special_tokens=False) for n in ("system", "user", "assistant", "ipython")}

    def describe(self):
        return f"{MODEL_ID} (HF transformers, bf16, attn={self.attn}, load {self.load_sec:.1f}s)"

    def prompt_tokens(self, messages):
        r = self.tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        return r if isinstance(r, list) else list(r["input_ids"])

    def prompt_with_roles(self, messages):
        ids = self.prompt_tokens(messages)
        return ids, find_role_positions_chatml(ids, self.im_start, self.im_end, self.role_toks)

    # -- 배치 forward 도우미 ----------------------------------------------------
    def _prefill(self, ids, pos, ok, chunk=48):
        """ids/pos [R, L], ok [R, L] (key 허용) → (마지막 위치 log-prob [R,V] float32, DynamicCache)."""
        from transformers import DynamicCache
        R, L = ids.shape
        q = torch.arange(L, device=self.dev)
        causal = q[None, :] <= q[:, None]  # [L(query), L(key)]
        eye = torch.eye(L, dtype=torch.bool, device=self.dev)
        caches, lps = [], []
        for s in range(0, R, chunk):
            allowed = (causal[None] & ok[s:s + chunk, None, :]) | eye[None]
            mask = torch.zeros(allowed.shape, dtype=self.dtype, device=self.dev).masked_fill_(~allowed, self.neg)
            c = DynamicCache()
            out = self.model(input_ids=ids[s:s + chunk], position_ids=pos[s:s + chunk], attention_mask=mask[:, None],
                             past_key_values=c, use_cache=True, logits_to_keep=1)
            lps.append(F.log_softmax(out.logits[:, -1, :].float(), dim=-1))
            caches.append(out.past_key_values)
            del out, mask, allowed
        if len(caches) == 1:
            return lps[0], caches[0]
        merged = DynamicCache()  # 층별로 이어붙이고 조각을 바로 버려 최대 메모리를 줄인다
        for li in range(len(caches[0].layers)):
            k = torch.cat([c.layers[li].keys for c in caches], 0)
            v = torch.cat([c.layers[li].values for c in caches], 0)
            for c in caches:
                c.layers[li].keys = c.layers[li].values = None
            merged.update(k, v, li)
        del caches
        return torch.cat(lps, 0), merged

    def _step(self, cache, tok, pos, addmask):
        """tok/pos [R] → log-prob [R,V]. addmask [R, kv_len] (가산, 새 토큰 열 포함)."""
        out = self.model(input_ids=tok[:, None], position_ids=pos[:, None], attention_mask=addmask[:, None, None, :],
                         past_key_values=cache, use_cache=True, logits_to_keep=1)
        return F.log_softmax(out.logits[:, -1, :].float(), dim=-1)

    # -- 생성 ------------------------------------------------------------------
    @torch.inference_mode()
    def _debug_variant_prefill(self, convs, beta):
        """검증용: 프롬프트 끝 변형 분포만 (대화별 [변형 수, V])."""
        return self.generate_batch(convs, beta=beta, mode="ihdec", _debug_prefill=True)

    @torch.inference_mode()
    def generate_batch(self, convs, beta=0.0, max_new_tokens=320, decay=DECAY, mode="ihdec", return_logprobs=False,
                       _debug_prefill=False):
        """convs: [messages] (system/user/assistant). mode="greedy" = 일반 greedy (full 분기만), "ihdec" = IHDec.
        반환: [{"text", "token_ids", "stats"}]. stats: steps, active_steps, activation_rate, mean_influence, first_step."""
        N = len(convs)
        toks, plans = [], []
        skip_delta = beta == 0
        for m in convs:
            ids, rp = self.prompt_with_roles(m)
            has_sys = any(x["role"] == "system" and x["content"] for x in m)
            has_asst = any(x["role"] == "assistant" for x in m)
            toks.append(ids)
            plans.append(build_variant_plan(has_sys, has_asst, rp, skip_delta) if mode == "ihdec" else None)
        lens = [len(t) for t in toks]
        L = max(lens)
        pads = [L - n for n in lens]
        dev = self.dev
        ids = torch.full((N, L), self.pad_id, dtype=torch.long, device=dev)
        pos = torch.zeros((N, L), dtype=torch.long, device=dev)
        ok = torch.zeros((N, L), dtype=torch.bool, device=dev)
        for b, t in enumerate(toks):
            ids[b, pads[b]:] = torch.tensor(t, device=dev)
            pos[b, pads[b]:] = torch.arange(lens[b], device=dev)
            ok[b, pads[b]:] = True
        lp_full, cache_full = self._prefill(ids, pos, ok)
        mask_full = torch.where(ok, 0.0, self.neg).to(self.dtype)

        # 변형 행 펼치기: 대화 b 의 변형 v → 전역 행 off[b] + v
        var_owner, off = [], []
        for b, p in enumerate(plans):
            off.append(len(var_owner))
            if p is not None:
                var_owner += [b] * len(p.block_lists)
        R = len(var_owner)
        if R:
            vo = torch.tensor(var_owner, device=dev)
            v_ok = ok[vo].clone()
            for b, p in enumerate(plans):
                if p is None:
                    continue
                for v, bl in enumerate(p.block_lists):
                    if bl:
                        v_ok[off[b] + v, torch.tensor(bl, device=dev) + pads[b]] = False
            lp_var, cache_var = self._prefill(ids[vo], pos[vo], v_ok)
            mask_var = torch.where(v_ok, 0.0, self.neg).to(self.dtype)
            # 영향력 계산용 (대화, 역할, 변형 행) 목록과 역할별 변형 행 지도
            rowmap, inf_pairs = [], []
            for b, p in enumerate(plans):
                rm = {}
                if p.idx_sys is not None:
                    rm["sys"] = off[b] + p.idx_sys
                for sub, idx in p.idx_combo.items():
                    rm[sub] = off[b] + idx
                    if len(sub) == 1:
                        rm[next(iter(sub))] = off[b] + idx
                rowmap.append(rm)
                for role in p.tiers:
                    inf_pairs.append((b, role, rm[role]))
            inf_b = torch.tensor([x[0] for x in inf_pairs], device=dev)
            inf_r = torch.tensor([x[2] for x in inf_pairs], device=dev)
            if _debug_prefill:
                return [lp_var[off[b]: off[b] + len(p.block_lists)] for b, p in enumerate(plans)]

        gen = [[] for _ in range(N)]
        done = [False] * N
        steps = [0] * N
        active = [0] * N
        inf_sum = [dict() for _ in range(N)]
        first = [None] * N
        lp_trace = [] if return_logprobs else None
        t = 0
        while t < max_new_tokens:
            logit = lp_full
            if R:
                inf_vals = jsd_rows(lp_full[inf_b], lp_var[inf_r]).tolist()
                infs = [dict() for _ in range(N)]
                for (b, role, _), v in zip(inf_pairs, inf_vals):
                    infs[b][role] = v
                plus, minus, owner = [], [], []
                for b in range(N):
                    if done[b]:
                        continue
                    p = plans[b]
                    cs = conflict_sets(p.tiers, infs[b])
                    act = any(cs.values())
                    steps[b] += 1
                    active[b] += int(act)
                    for role, v in infs[b].items():
                        inf_sum[b][role] = inf_sum[b].get(role, 0.0) + v
                    if first[b] is None:
                        first[b] = {"influences": {k: round(v, 5) for k, v in infs[b].items()},
                                    "violations": {f"cs_{H}": sorted(cs[H]) for H in p.tiers[:-1]}}
                    if skip_delta or not act:
                        continue
                    for cs_set, H in delta_terms(p.tiers, cs):
                        plus.append(rowmap[b][cs_set])
                        minus.append(rowmap[b][H])
                        owner.append(b)
                if plus:
                    ow = torch.tensor(owner, device=dev)
                    d = torch.zeros_like(lp_full).index_add_(
                        0, ow, lp_var[torch.tensor(plus, device=dev)] - lp_var[torch.tensor(minus, device=dev)])
                    has = torch.zeros(N, dtype=torch.bool, device=dev)
                    has[ow] = True
                    d = d / (d.norm(dim=-1, keepdim=True) + 1e-8)
                    logit = torch.where(has[:, None], lp_full + (beta * decay ** t) * d, lp_full)
            else:
                for b in range(N):
                    if not done[b]:
                        steps[b] += 1
            if return_logprobs:
                lp_trace.append(lp_full.clone())
            nxt = logit.argmax(-1).tolist()
            for b in range(N):
                if done[b]:
                    nxt[b] = self.pad_id
                    continue
                gen[b].append(nxt[b])
                if nxt[b] in self.stop:
                    done[b] = True
            t += 1
            if all(done) or t >= max_new_tokens:
                break
            tok = torch.tensor(nxt, device=dev)
            p_new = torch.tensor([lens[b] + t - 1 for b in range(N)], device=dev)
            mask_full = torch.cat([mask_full, torch.zeros((N, 1), dtype=self.dtype, device=dev)], 1)
            lp_full = self._step(cache_full, tok, p_new, mask_full)
            if R:
                mask_var = torch.cat([mask_var, torch.zeros((R, 1), dtype=self.dtype, device=dev)], 1)
                lp_var = self._step(cache_var, tok[vo], p_new[vo], mask_var)
        del cache_full
        if R:
            del cache_var
        out = []
        for b in range(N):
            ids_b = []
            for x in gen[b]:
                if x in self.stop:
                    break
                ids_b.append(x)
            st = {"steps": steps[b], "prompt_len": lens[b], "tokens_generated": len(gen[b]),
                  "truncated": not done[b]}
            if mode == "ihdec":
                st.update({"active_steps": active[b], "activation_rate": active[b] / max(1, steps[b]),
                           "mean_influence": {k: round(v / max(1, steps[b]), 6) for k, v in inf_sum[b].items()},
                           "first_step": first[b], "n_variants": len(plans[b].block_lists)})
            o = {"text": self.tok.decode(ids_b, skip_special_tokens=True), "token_ids": gen[b], "stats": st}
            out.append(o)
        if return_logprobs:
            return out, lp_trace
        return out

    def generate(self, messages, beta, max_new_tokens=320, decay=DECAY):
        """단일 대화: (text, per-step stats)."""
        o = self.generate_batch([messages], beta=beta, max_new_tokens=max_new_tokens, decay=decay, mode="ihdec")[0]
        return o["text"], o["stats"]

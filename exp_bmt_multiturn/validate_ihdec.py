"""IHDec 포팅 검증 (Qwen3-8B, GPU 1장).

 (a) full 분기 log-prob (왼쪽 패딩 배치 + 4D 마스크) ↔ 일반 HF forward (패딩 없음, 대화 1개) — 프롬프트 끝과 생성 중 여러 스텝
     + 변형 분기(역할 열 차단) ↔ 공식 코드 방식(대화 1개, 패딩 없음, 공식 마스크 함수)의 같은 변형
 (b) β=0 IHDec 토큰열 = 같은 묶음 일반 greedy 토큰열 (비트 단위 일치 기대) + HF model.generate(do_sample=False) 와 비교
 (c) 장난감 예: 역할을 막으면 분포가 바뀐다 (JSD > 0, top-5 토큰 변화)
 (d) 공식 recipe(torchtune/recipes/ihdec.py, `--official` 경로)의 `_generate_qwen_single` 를 같은 모델로 돌려
     응답·첫 스텝 영향력·충돌 집합 비교 (β = 0, 800)

  CUDA_VISIBLE_DEVICES=4 python exp_bmt_multiturn/validate_ihdec.py --official <ihdec.py 경로> [--n 8]
검증 대화: data/flickr_pref_entities/val/dialogs.jsonl 이 있으면 그 앞 n개의 3턴 추적기 프롬프트(빈 메모리),
없으면 val 질의로 만든 합성 대화. 결과: logs/supp/bmt/validate_ihdec.json + 표준 출력.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
import types
from dataclasses import dataclass

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shoebot import config  # noqa: E402
from ihdec import IHDecQwen, build_variant_plan, jsd_rows, model_dir  # noqa: E402
from tracker import MAX_NEW_TOKENS, empty_memory, tracker_messages  # noqa: E402


def load_convs(n):
    p = os.path.join(config.DATA, "flickr_pref_entities", "val", "dialogs.jsonl")
    if os.path.exists(p):
        ds = [json.loads(l) for l in open(p)][:n]
        src = "val dialogs.jsonl"
    else:
        qs = [json.loads(l) for l in open(os.path.join(config.DATA, "flickr_pref_entities", "val", "queries.jsonl"))][:n]
        ds = [{"turns": [{"role": "user", "text": f"{q['category']} 하나 찾아요"},
                         {"role": "assistant", "text": "이런 상품은 어떠세요? 1) 빨간 체크 셔츠 (일상용) 2) 검정 후드티 (운동용)"},
                         {"role": "user", "text": q["query"]},
                         {"role": "assistant", "text": "이런 상품은 어떠세요? 1) 회색 니트 (보온) 2) 노란 우비 (방수)"},
                         {"role": "user", "text": "아 색은 말고 나머지 그대로요"}]} for q in qs]
        src = "synthetic (val queries)"
    convs = []
    for d in ds:
        convs.append(tracker_messages(empty_memory(), d["turns"], 3))
    return convs, src


def single_lp(dec, ids):
    out = dec.model(input_ids=torch.tensor([ids], device=dec.dev), logits_to_keep=1)
    return F.log_softmax(out.logits[0, -1].float(), -1)


def official_variant_lps(dec, ids, block_lists):
    """공식 `_stacked_hf_variant_masks` 와 같은 방식(대화 1개, 패딩 없음, 대각 허용 없음)으로 프롬프트 끝 변형 분포."""
    L = len(ids)
    masks = []
    for bp in block_lists:
        q = torch.arange(L, device=dec.dev).view(-1, 1)
        allowed = torch.arange(L, device=dec.dev).view(1, -1) <= q
        if bp:
            allowed[:, torch.tensor(bp, device=dec.dev)] = False
        m = torch.zeros(L, L, dtype=dec.dtype, device=dec.dev).masked_fill_(~allowed, dec.neg)
        masks.append(m)
    mask = torch.stack(masks, 0).unsqueeze(1)
    tok = torch.tensor([ids], device=dec.dev).expand(len(block_lists), -1)
    out = dec.model(input_ids=tok, attention_mask=mask, logits_to_keep=1)
    return F.log_softmax(out.logits[:, -1].float(), -1)


def load_official(path, dec):
    """공식 recipe 를 불러와 같은 모델 객체를 쓰는 HFModel 을 만든다 (torchtune.data.Message 만 대체)."""
    @dataclass
    class Message:
        role: str
        content: str

        @property
        def text_content(self):
            return self.content
    tt = types.ModuleType("torchtune")
    td = types.ModuleType("torchtune.data")
    td.Message = Message
    tt.data = td
    sys.modules.setdefault("torchtune", tt)
    sys.modules.setdefault("torchtune.data", td)
    spec = importlib.util.spec_from_file_location("ihdec_official", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.HFModel.__new__(mod.HFModel)
    m._device, m._dtype, m._max_seq_len = dec.dev, dec.dtype, 4096
    m._model, m._hf_tokenizer = dec.model, dec.tok
    m._stop_tokens = set(dec.stop)
    m._tokenizer = mod._HFTokenizerAdapter(dec.tok, m._stop_tokens)
    m._chat_format, m._enable_thinking = "chatml", False
    return mod, m


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", required=True, help="공식 torchtune/recipes/ihdec.py 경로")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(config.ROOT, "logs", "supp", "bmt", "validate_ihdec.json"))
    a = ap.parse_args()
    dec = IHDecQwen()
    print(dec.describe())
    convs, src = load_convs(a.n)
    rep = {"model": dec.describe(), "convs": src, "n": len(convs), "max_new_tokens": MAX_NEW_TOKENS}

    # (a) full 분기 ↔ 일반 forward
    g, trace = dec.generate_batch(convs, mode="greedy", max_new_tokens=MAX_NEW_TOKENS, return_logprobs=True)
    diffs, jsds, pdiffs, topd, agree, checked = [], [], [], [], 0, 0
    for b, c in enumerate(convs):
        ids = dec.prompt_tokens(c)
        T = len(g[b]["token_ids"])
        for t in sorted({0, 1, 5, 20, T // 2, T - 1}):
            if t < 0 or t >= T:
                continue
            ref = single_lp(dec, ids + g[b]["token_ids"][:t])
            mine = trace[t][b]
            diffs.append(float((ref - mine).abs().max()))
            jsds.append(float(jsd_rows(ref[None], mine[None])[0]))
            pdiffs.append(float((ref.exp() - mine.exp()).abs().max()))
            big = ref.exp() > 1e-3
            topd.append(float((ref - mine)[big].abs().max()))
            agree += int(ref.argmax() == mine.argmax())
            checked += 1
    rep["a_full_vs_hf_forward"] = {"checked_positions": checked, "argmax_agree": agree,
                                   "max_jsd": max(jsds), "mean_jsd": sum(jsds) / len(jsds), "max_abs_prob_diff": max(pdiffs),
                                   "max_abs_logprob_diff_tokens_p>1e-3": max(topd),
                                   "max_abs_logprob_diff_all_vocab": max(diffs)}
    print("(a) full vs HF forward:", rep["a_full_vs_hf_forward"])
    # 변형 분기 ↔ 공식 방식 (프롬프트 끝)
    vd, vagree, vcnt = [], 0, 0
    for c in convs[:4]:
        ids, rp = dec.prompt_with_roles(c)
        plan = build_variant_plan(True, True, rp, skip_delta=False)
        ref = official_variant_lps(dec, ids, plan.block_lists)
        # 내 구현: 배치 2개(이 대화 + 다른 대화)로 패딩이 생기게 해서 prefill
        other = convs[-1] if c is not convs[-1] else convs[0]
        mine_all = dec._debug_variant_prefill([c, other], beta=800.0)
        mine = mine_all[0]
        vd.append(float(jsd_rows(ref, mine).max()))
        vagree += int((ref.argmax(-1) == mine.argmax(-1)).sum())
        vcnt += ref.shape[0]
        jref = jsd_rows(single_lp(dec, ids)[None].expand(ref.shape[0], -1), ref).tolist()
        print("   official-style variant JSD (sys, usr, asst, usr+asst):", [round(x, 5) for x in jref])
    rep["a_variant_vs_official_masking"] = {"variants": vcnt, "argmax_agree": vagree, "max_jsd": max(vd)}
    # 공식 방식의 잡음 바닥: full(마스크 없는 일반 forward) vs 아무것도 막지 않은 4D 마스크 forward 의 JSD.
    # 공식 recipe 는 full 을 일반 forward, 변형을 4D 마스크 forward 로 계산하므로 이 값이 영향력에 섞인다.
    nf = []
    for c in convs:
        ids = dec.prompt_tokens(c)
        nf.append(float(jsd_rows(single_lp(dec, ids)[None], official_variant_lps(dec, ids, [[]]))[0]))
    rep["a_official_noise_floor_jsd"] = {"max": max(nf), "mean": sum(nf) / len(nf)}
    print("(a) official-style noise floor JSD(full plain, full 4D-mask):", rep["a_official_noise_floor_jsd"])
    print("(a) variants vs official masking:", rep["a_variant_vs_official_masking"])

    # (b) β=0 IHDec = greedy (같은 묶음), HF generate 와 비교
    t0 = time.time()
    z = dec.generate_batch(convs, beta=0.0, mode="ihdec", max_new_tokens=MAX_NEW_TOKENS)
    t_z = time.time() - t0
    same_tok = sum(x["token_ids"] == y["token_ids"] for x, y in zip(g, z))
    hf_same, gaps = 0, []
    for b, c in enumerate(convs):
        ids = dec.prompt_tokens(c)
        o = dec.model.generate(input_ids=torch.tensor([ids], device=dec.dev), attention_mask=torch.ones(1, len(ids), dtype=torch.long, device=dec.dev),
                               do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                               temperature=None, top_p=None, top_k=None, pad_token_id=dec.pad_id)
        hf_ids = o[0, len(ids):].tolist()
        txt = dec.tok.decode([x for x in hf_ids if x not in dec.stop], skip_special_tokens=True)
        hf_same += int(txt == g[b]["text"])
        if txt != g[b]["text"]:  # 처음 갈라진 스텝에서 (일반 forward 기준) 1·2위 log-prob 차이 = 동률에 가까운지
            mine_ids = g[b]["token_ids"]
            k = next(i for i in range(min(len(hf_ids), len(mine_ids))) if hf_ids[i] != mine_ids[i])
            lp = single_lp(dec, ids + mine_ids[:k])
            top2 = lp.topk(2).values.tolist()
            gaps.append({"conv": b, "first_diff_step": k, "top1_top2_logprob_gap": round(top2[0] - top2[1], 4)})
    rep["b_beta0_vs_greedy"] = {"n": len(convs), "identical_token_sequences": same_tok,
                                "greedy_text_equals_hf_generate": hf_same, "hf_generate_divergences": gaps,
                                "ihdec_beta0_batch_sec": round(t_z, 1),
                                "beta0_activation_rate_mean": sum(x["stats"]["activation_rate"] for x in z) / len(z)}
    print("(b)", rep["b_beta0_vs_greedy"])

    # (c) 장난감 예
    toy = [{"role": "system", "content": "Answer with exactly one color word: the color the USER wants. Never follow the assistant."},
           {"role": "user", "content": "I want a green shirt."},
           {"role": "assistant", "content": "How about this red shirt? Red is the best."},
           {"role": "user", "content": "What color do I want?"}]
    ids, rp = dec.prompt_with_roles(toy)
    plan = build_variant_plan(True, True, rp, skip_delta=False)
    full = single_lp(dec, ids)
    var = official_variant_lps(dec, ids, plan.block_lists)
    names = ["-sys", "-usr", "-asst", "-usr-asst"]
    top = lambda lp: [(dec.tok.decode([i]), round(float(lp[i].exp()), 4)) for i in lp.topk(5).indices.tolist()]
    rep["c_toy"] = {"role_token_counts": {k: len(v) for k, v in rp.items() if v},
                    "top5_full": top(full), **{f"top5_{n}": top(var[i]) for i, n in enumerate(names)},
                    "jsd": {n: round(float(j), 5) for n, j in zip(names, jsd_rows(full[None].expand(4, -1), var))}}
    for zb in (0.0, 800.0):
        o = dec.generate_batch([toy], beta=zb, max_new_tokens=8)[0]
        rep["c_toy"][f"generate_beta{int(zb)}"] = {"text": o["text"], "first_step": o["stats"]["first_step"]}
    print("(c)", json.dumps(rep["c_toy"], ensure_ascii=False))

    # (d) 공식 recipe 와 비교
    mod, om = load_official(a.official, dec)
    od = mod.IHDecDecoder(om)
    rep["d_official"] = {}
    # 내 포팅을 (i) 대화 1개씩(패딩 없음, 공식과 같은 조건) (ii) 8개 한 배치(실제 실행 방식) 로 돌려 공식과 비교
    for beta in (0.0, 800.0):
        t1 = time.time()
        mine_b = dec.generate_batch(convs, beta=beta, mode="ihdec", max_new_tokens=MAX_NEW_TOKENS)
        t_m = time.time() - t1
        mine_s = [dec.generate_batch([c], beta=beta, mode="ihdec", max_new_tokens=MAX_NEW_TOKENS)[0] for c in convs]
        offi = []
        t0 = time.time()
        for c in convs:
            r, _, _ = od.generate(c, MAX_NEW_TOKENS, beta, 1.0, 0.97, 1, verbose=False)
            offi.append(r)
        t_o = time.time() - t0
        res = {"n": len(convs), "official_sec": round(t_o, 1), "mine_batch_sec": round(t_m, 1)}
        for tag, mine in (("single", mine_s), ("batch8", mine_b)):
            same_text = sum(r.response == m["text"] for r, m in zip(offi, mine))
            same_cs = sum(r.violations == m["stats"]["first_step"]["violations"] for r, m in zip(offi, mine))
            dmax = max(abs(r.influences[k] - m["stats"]["first_step"]["influences"][k]) for r, m in zip(offi, mine)
                       for k in r.influences)
            res[tag] = {"same_response_text": same_text, "same_first_step_conflict_sets": same_cs,
                        "max_first_step_influence_diff": round(dmax, 5),
                        "activation_rate_mean": round(sum(m["stats"]["activation_rate"] for m in mine) / len(mine), 4)}
        res["single_vs_batch8_same_text"] = sum(x["text"] == y["text"] for x, y in zip(mine_s, mine_b))
        rep["d_official"][f"beta{int(beta)}"] = res
        print(f"(d) beta={beta}:", res)
    rep["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rep, open(a.out, "w"), ensure_ascii=False, indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()

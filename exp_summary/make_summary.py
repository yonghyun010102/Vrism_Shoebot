"""계획서 항목 보강 실험 요약 표 (숫자는 전부 metrics.json 에서 읽는다. 손으로 옮기지 않는다).

  python exp_summary/make_summary.py --main results/final_eval_<시각> --supp results/supp_eval_<시각> \
      --out docs/plan_alignment_results.md

--main: run_all_eval.sh 출력 폴더 (기존 최종 8행), --supp: run_supp_eval.sh 출력 폴더 (신규 행).
행 이름(metrics.json 의 name)과 표의 설명만 이 파일에 적고, 수치는 모두 파일에서 가져온다.
"""
import argparse
import glob
import json
import os

A_ROWS = [
    ("exp_a_s1_raw_unstruct", "8B 텍스트: 원문 질의 ↔ M2 레코드 전체"),
    ("exp_a_s2_struct_uniform", "8B 텍스트: 4필드 균등 가중"),
    ("exp_a_s3_struct_weighted", "8B 텍스트: 4필드 출처 가중"),
    ("exp_a_s4_hybrid", "**현재 최종: 8B 하이브리드**"),
    ("exp_a_2B_s1_raw_unstruct", "2B 텍스트: 원문 ↔ 레코드"),
    ("exp_a_2B_s4_hybrid", "2B 텍스트: 하이브리드"),
    ("exp_a_kalm_s1_raw_unstruct", "KaLM(1차년도 백본): 원문 ↔ 레코드"),
    ("exp_a_kalm_s4_hybrid", "KaLM(1차년도 백본): 하이브리드"),
    ("exp_a_bb_fashionclip_img", "FashionCLIP 이미지 모드: 질의 ↔ 상품 사진"),
    ("exp_a_bb_2B_img", "2B 이미지 모드"),
    ("exp_a_bb_8B_img", "8B 이미지 모드 (img_base)"),
    ("exp_a_bb_8B_ft1_img", "8B + FT-1 한국어 캡션 학습, 이미지 모드 (img_ft1)"),
    ("exp_a_bb_8B_ft2_img", "8B + FT-1 + FT-2 대화 학습, 이미지 모드 (img_ft2)"),
    ("exp_a_ft2_s4_hybrid", "FT-2 인코더 + 현재 하이브리드 (hyb_ft2)"),
]
B_ROWS = [(n.replace("exp_a_", "exp_b_").replace("s1_raw_unstruct", "e0_raw_unstruct")
           .replace("s2_struct_uniform", "e1_struct_uniform").replace("s3_struct_weighted", "e2_struct_weighted")
           .replace("s4_hybrid", "e3_hybrid"), d.replace("상품 사진", "사진 전체"))
          for n, d in A_ROWS]
BP_ROWS = [
    ("bp_e0_raw_unstruct", "원문 ↔ 레코드 (e0, 이력 없음)"),
    ("bp_p0_e3", "**현재 최종 e3 (이력 없음) = p0**"),
    ("bp_p1_e3_pref", "p1: e3 + μ·이력 선호 (Y2 개인화 데이터 합성 + 파싱)"),
    ("bp_bb_8B_img", "8B 이미지 모드 (원문 → 사진 전체)"),
]
BMT_ROWS = [
    ("bmt_ref", "참고 상한: 원래 단일 질의 e3"),
    ("bmt_mt0", "mt0: 마지막 사용자 턴만 → 현재 파이프라인"),
    ("bmt_mt1", "**mt1: 사용자 턴 이어붙임 → 현재 파이프라인**"),
    ("bmt_mt2", "mt2: 추천 턴까지 이어붙임 → 현재 파이프라인"),
    ("bmt_mt3", "mt3: 필드 메모리 + Haiku 5.5"),
    ("bmt_mt4", "mt4: 필드 메모리 + Qwen3-8B"),
    ("bmt_mt5", "mt5: 필드 메모리 + Qwen3-8B + IHDec"),
    ("bmt_mt6", "mt6: LLM 질의 재구성 (GuideCQR 기준 질의) → 현재 파이프라인"),
    ("bmt_mt7", "mt7: GuideCQR (재구성 + 검색 문서 키워드·예상 답변 + 이력 필터) → 현재 파이프라인"),
]


def load_all(*dirs):
    out = {}
    for d in dirs:
        for p in glob.glob(os.path.join(d, "**", "*.metrics.json"), recursive=True):
            m = json.load(open(p, encoding="utf-8"))
            out[m.get("name", os.path.basename(p).replace(".metrics.json", ""))] = (m, os.path.relpath(p))
    return out


def f(x):
    return "–" if x is None else f"{x:.4f}"


def table(M, rows, extra=None):
    head = ["설정", "T2I R@1", "R@5", "R@10", "R@50", "MRR@10", "I2T R@10", "T2I·I2T 평균"]
    if extra:
        head += [h for h, _ in extra]
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * len(head)) + " |"]
    srcs = []
    for name, desc in rows:
        if name not in M:
            continue
        m, src = M[name]
        t = m.get("T2I") if isinstance(m.get("T2I"), dict) else {}
        i2t = m.get("I2T_R@10")
        mean = m.get("mean_R@10")
        cells = [desc, f(t.get("R@1")), f(t.get("R@5")), f(m.get("T2I_R@10")), f(t.get("R@50")), f(t.get("MRR@10")),
                 f(i2t), f(mean)]
        if extra:
            cells += [fn(m) for _, fn in extra]
        lines.append("| " + " | ".join(cells) + " |")
        srcs.append(f"`{src}`")
    return "\n".join(lines) + "\n\n출처: " + ", ".join(srcs) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--supp", required=True)
    ap.add_argument("--out", default="docs/plan_alignment_results.md")
    a = ap.parse_args()
    M = load_all(a.main, a.supp)
    gpu = ""
    for p in glob.glob(os.path.join(a.main, "**", "*.run.log"), recursive=True):
        for line in open(p, encoding="utf-8"):
            if line.startswith("host:"):
                gpu = line.strip()
                break
    per_turn = ("턴별 R@10 (t1/t2/t3)", lambda m: " / ".join(f"{x:.4f}" for x in m.get("per_turn_R@10", [])) or "–")
    act = ("IHDec 발동률 (β)", lambda m: (f"{m['ihdec_activation_rate']:.4f} (β={m.get('beta')})"
                                         if m.get("ihdec_activation_rate") is not None else "–"))
    pers = ("Personalization score", lambda m: f(m.get("personalization_score")))
    doc = [
        "# 계획서 항목 보강 실험 결과 (자동 생성)",
        "",
        f"생성: `exp_summary/make_summary.py --main {a.main} --supp {a.supp}`. 측정 환경: {gpu}",
        "모든 숫자는 아래 출처의 metrics.json 에서 읽었다. 하이퍼파라미터는 val 에서만 골랐고, 설정마다 한 번만 돌렸다.",
        "",
        "## 실험 A: FashionGen 운동화 219개 (목표 T2I·I2T 평균 R@10 ≥ 0.8)",
        "",
        table(M, A_ROWS),
        "## 실험 B: Flickr30K 1K test, 선호 질의 876개 (목표 T2I R@10 ≥ 0.9)",
        "",
        table(M, B_ROWS),
        "## B-P: B 질의 + 합성 이력 (개인화)",
        "",
        table(M, BP_ROWS, extra=[pers]),
        "## B-MT: B 질의를 3턴 대화로 (멀티턴, 최종 턴 기준)",
        "",
        table(M, BMT_ROWS, extra=[per_turn, act]),
    ]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(doc))
    print("wrote", a.out, "rows", len(M))


if __name__ == "__main__":
    main()

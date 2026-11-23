# 계획서 항목 보강 실험 결과 (자동 생성)

생성: `exp_summary/make_summary.py --main results/final_eval_20261124_010739 --supp results/supp_eval_20261124_010744`. 측정 환경: host: cloud-hfRIOw  gpu: NVIDIA B300 SXM6 PC  slurm_job: -
모든 숫자는 아래 출처의 metrics.json 에서 읽었다. 하이퍼파라미터는 val 에서만 골랐고, 설정마다 한 번만 돌렸다.

## 실험 A: FashionGen 운동화 219개 (목표 T2I·I2T 평균 R@10 ≥ 0.8)

| 설정 | T2I R@1 | R@5 | R@10 | R@50 | MRR@10 | I2T R@10 | T2I·I2T 평균 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8B 텍스트: 원문 질의 ↔ M2 레코드 전체 | 0.8174 | 0.9452 | 0.9863 | 0.9954 | 0.8800 | 0.9863 | 0.9863 |
| 8B 텍스트: 4필드 균등 가중 | 0.5936 | 0.8219 | 0.9224 | 0.9817 | 0.6976 | 0.8219 | 0.8721 |
| 8B 텍스트: 4필드 출처 가중 | 0.7123 | 0.8950 | 0.9635 | 0.9863 | 0.7930 | 0.8356 | 0.8995 |
| **현재 최종: 8B 하이브리드** | 0.7991 | 0.9726 | 0.9909 | 0.9954 | 0.8758 | 0.9817 | 0.9863 |
| 2B 텍스트: 원문 ↔ 레코드 | 0.7078 | 0.8995 | 0.9498 | 0.9863 | 0.7923 | 0.9543 | 0.9521 |
| 2B 텍스트: 하이브리드 | 0.7352 | 0.8858 | 0.9498 | 0.9954 | 0.8079 | 0.9406 | 0.9452 |
| KaLM(1차년도 백본): 원문 ↔ 레코드 | 0.5114 | 0.7169 | 0.8219 | 0.9726 | 0.6028 | 0.7671 | 0.7945 |
| KaLM(1차년도 백본): 하이브리드 | 0.4749 | 0.7123 | 0.7854 | 0.9452 | 0.5733 | 0.7260 | 0.7557 |
| FashionCLIP 이미지 모드: 질의 ↔ 상품 사진 | 0.0046 | 0.0457 | 0.1096 | 0.3151 | 0.0239 | 0.1279 | 0.1187 |
| 2B 이미지 모드 | 0.4658 | 0.7489 | 0.8584 | 0.9954 | 0.5913 | 0.8904 | 0.8744 |
| 8B 이미지 모드 (img_base) | 0.6393 | 0.9224 | 0.9680 | 1.0000 | 0.7592 | 0.9087 | 0.9384 |
| 8B + FT-1 한국어 캡션 학습, 이미지 모드 (img_ft1) | 0.7626 | 0.9543 | 0.9954 | 1.0000 | 0.8491 | 0.9863 | 0.9909 |
| 8B + FT-1 + FT-2 대화 학습, 이미지 모드 (img_ft2) | 0.7489 | 0.9635 | 0.9817 | 1.0000 | 0.8457 | 0.9954 | 0.9886 |
| FT-2 인코더 + 현재 하이브리드 (hyb_ft2) | 0.8676 | 0.9726 | 0.9817 | 1.0000 | 0.9152 | 0.9863 | 0.9840 |

출처: `results/final_eval_20261124_010739/exp_a/exp_a_s1_raw_unstruct.metrics.json`, `results/final_eval_20261124_010739/exp_a/exp_a_s2_struct_uniform.metrics.json`, `results/final_eval_20261124_010739/exp_a/exp_a_s3_struct_weighted.metrics.json`, `results/final_eval_20261124_010739/exp_a/exp_a_s4_hybrid.metrics.json`, `results/supp_eval_20261124_010744/textenc/exp_a/exp_a_2B_s1_raw_unstruct.metrics.json`, `results/supp_eval_20261124_010744/textenc/exp_a/exp_a_2B_s4_hybrid.metrics.json`, `results/supp_eval_20261124_010744/textenc/exp_a/exp_a_kalm_s1_raw_unstruct.metrics.json`, `results/supp_eval_20261124_010744/textenc/exp_a/exp_a_kalm_s4_hybrid.metrics.json`, `results/supp_eval_20261124_010744/backbones/exp_a_bb_fashionclip_img.metrics.json`, `results/supp_eval_20261124_010744/backbones/exp_a_bb_2B_img.metrics.json`, `results/supp_eval_20261124_010744/backbones/exp_a_bb_8B_img.metrics.json`, `results/supp_eval_20261124_010744/backbones/exp_a_bb_8B_ft1_img.metrics.json`, `results/supp_eval_20261124_010744/backbones/exp_a_bb_8B_ft2_img.metrics.json`, `results/supp_eval_20261124_010744/ft/exp_a_ft2_s4_hybrid.metrics.json`

## 실험 B: Flickr30K 1K test, 선호 질의 876개 (목표 T2I R@10 ≥ 0.9)

| 설정 | T2I R@1 | R@5 | R@10 | R@50 | MRR@10 | I2T R@10 | T2I·I2T 평균 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8B 텍스트: 원문 질의 ↔ M2 레코드 전체 | 0.5753 | 0.8333 | 0.8893 | 0.9772 | 0.6837 | 0.8995 | 0.8944 |
| 8B 텍스트: 4필드 균등 가중 | 0.4007 | 0.6963 | 0.8345 | 0.9783 | 0.5297 | 0.5824 | 0.7084 |
| 8B 텍스트: 4필드 출처 가중 | 0.4212 | 0.6906 | 0.8390 | 0.9749 | 0.5429 | 0.7959 | 0.8175 |
| **현재 최종: 8B 하이브리드** | 0.5890 | 0.8425 | 0.9075 | 0.9806 | 0.6937 | 0.8917 | 0.8996 |
| 2B 텍스트: 원문 ↔ 레코드 | 0.4874 | 0.7409 | 0.8265 | 0.9543 | 0.5971 | 0.7017 | 0.7641 |
| 2B 텍스트: 하이브리드 | 0.4989 | 0.7705 | 0.8482 | 0.9578 | 0.6169 | 0.7724 | 0.8103 |
| KaLM(1차년도 백본): 원문 ↔ 레코드 | 0.1815 | 0.4384 | 0.5537 | 0.7911 | 0.2923 | 0.3030 | 0.4283 |
| KaLM(1차년도 백본): 하이브리드 | 0.2295 | 0.4874 | 0.5879 | 0.8345 | 0.3357 | 0.4192 | 0.5035 |
| FashionCLIP 이미지 모드: 질의 ↔ 사진 전체 | 0.0011 | 0.0137 | 0.0251 | 0.0719 | 0.0066 | 0.0204 | 0.0228 |
| 2B 이미지 모드 | 0.1473 | 0.3037 | 0.3801 | 0.6233 | 0.2110 | 0.5196 | 0.4499 |
| 8B 이미지 모드 (img_base) | 0.2123 | 0.3973 | 0.4817 | 0.6667 | 0.2925 | 0.5887 | 0.5352 |
| 8B + FT-1 한국어 캡션 학습, 이미지 모드 (img_ft1) | 0.2317 | 0.4361 | 0.5297 | 0.7317 | 0.3210 | 0.6515 | 0.5906 |
| 8B + FT-1 + FT-2 대화 학습, 이미지 모드 (img_ft2) | 0.1838 | 0.3642 | 0.4589 | 0.6621 | 0.2629 | 0.5636 | 0.5112 |
| FT-2 인코더 + 현재 하이브리드 (hyb_ft2) | 0.5868 | 0.8527 | 0.8984 | 0.9783 | 0.6983 | 0.9089 | 0.9037 |

출처: `results/final_eval_20261124_010739/exp_b/exp_b_e0_raw_unstruct.metrics.json`, `results/final_eval_20261124_010739/exp_b/exp_b_e1_struct_uniform.metrics.json`, `results/final_eval_20261124_010739/exp_b/exp_b_e2_struct_weighted.metrics.json`, `results/final_eval_20261124_010739/exp_b/exp_b_e3_hybrid.metrics.json`, `results/supp_eval_20261124_010744/textenc/exp_b/exp_b_2B_e0_raw_unstruct.metrics.json`, `results/supp_eval_20261124_010744/textenc/exp_b/exp_b_2B_e3_hybrid.metrics.json`, `results/supp_eval_20261124_010744/textenc/exp_b/exp_b_kalm_e0_raw_unstruct.metrics.json`, `results/supp_eval_20261124_010744/textenc/exp_b/exp_b_kalm_e3_hybrid.metrics.json`, `results/supp_eval_20261124_010744/backbones/exp_b_bb_fashionclip_img.metrics.json`, `results/supp_eval_20261124_010744/backbones/exp_b_bb_2B_img.metrics.json`, `results/supp_eval_20261124_010744/backbones/exp_b_bb_8B_img.metrics.json`, `results/supp_eval_20261124_010744/backbones/exp_b_bb_8B_ft1_img.metrics.json`, `results/supp_eval_20261124_010744/backbones/exp_b_bb_8B_ft2_img.metrics.json`, `results/supp_eval_20261124_010744/ft/exp_b_ft2_e3_hybrid.metrics.json`

## B-P: B 질의 + 합성 이력 (개인화)

| 설정 | T2I R@1 | R@5 | R@10 | R@50 | MRR@10 | I2T R@10 | T2I·I2T 평균 | Personalization score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 원문 ↔ 레코드 (e0, 이력 없음) | 0.5776 | 0.8333 | 0.8916 | 0.9772 | 0.6852 | 0.8995 | 0.8955 | 0.2723 |
| **현재 최종 e3 (이력 없음) = p0** | 0.5913 | 0.8425 | 0.9075 | 0.9806 | 0.6948 | 0.8917 | 0.8996 | 0.2730 |
| p1: e3 + μ·이력 선호 (Y2 개인화 데이터 합성 + 파싱) | 0.6039 | 0.8550 | 0.9212 | 0.9817 | 0.7138 | 0.8885 | 0.9049 | 0.2781 |
| 8B 이미지 모드 (원문 → 사진 전체) | 0.2123 | 0.3973 | 0.4817 | 0.6667 | 0.2925 | 0.5887 | 0.5352 | 0.2458 |

출처: `results/supp_eval_20261124_010744/bp/bp_e0_raw_unstruct.metrics.json`, `results/supp_eval_20261124_010744/bp/bp_p0_e3.metrics.json`, `results/supp_eval_20261124_010744/bp/bp_p1_e3_pref.metrics.json`, `results/supp_eval_20261124_010744/bp/bp_bb_8B_img.metrics.json`

## B-MT: B 질의를 3턴 대화로 (멀티턴, 최종 턴 기준)

| 설정 | T2I R@1 | R@5 | R@10 | R@50 | MRR@10 | I2T R@10 | T2I·I2T 평균 | 턴별 R@10 (t1/t2/t3) | IHDec 발동률 (β) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 참고 상한: 원래 단일 질의 e3 | 0.5857 | 0.8402 | 0.9054 | 0.9783 | 0.6907 | – | – | 0.9054 | – |
| mt0: 마지막 사용자 턴만 → 현재 파이프라인 | 0.1240 | 0.2724 | 0.3427 | 0.5844 | 0.1874 | – | – | 0.4425 / 0.3747 / 0.3427 | – |
| **mt1: 사용자 턴 이어붙임 → 현재 파이프라인** | 0.5601 | 0.8095 | 0.8977 | 0.9757 | 0.6690 | – | – | 0.4425 / 0.7263 / 0.8977 | – |
| mt2: 추천 턴까지 이어붙임 → 현재 파이프라인 | 0.3517 | 0.6368 | 0.7391 | 0.9233 | 0.4679 | – | – | 0.4425 / 0.5652 / 0.7391 | – |
| mt3: 필드 메모리 + Haiku 5.5 | 0.5652 | 0.8146 | 0.8964 | 0.9783 | 0.6712 | – | – | 0.4488 / 0.7263 / 0.8964 | – |
| mt4: 필드 메모리 + Qwen3-8B | 0.5064 | 0.7673 | 0.8517 | 0.9629 | 0.6133 | – | – | 0.4284 / 0.6701 / 0.8517 | – |
| mt5: 필드 메모리 + Qwen3-8B + IHDec | 0.5179 | 0.7711 | 0.8619 | 0.9693 | 0.6223 | – | – | 0.4271 / 0.6816 / 0.8619 | 0.3525 (β=800) |
| mt6: LLM 질의 재구성 (GuideCQR 기준 질의) → 현재 파이프라인 | 0.5307 | 0.8120 | 0.8734 | 0.9783 | 0.6463 | – | – | 0.4591 / 0.6765 / 0.8734 | – |
| mt7: GuideCQR (재구성 + 검색 문서 키워드·예상 답변 + 이력 필터) → 현재 파이프라인 | 0.5230 | 0.8056 | 0.8670 | 0.9744 | 0.6388 | – | – | 0.4412 / 0.6675 / 0.8670 | – |

출처: `results/supp_eval_20261124_010744/bmt/bmt_ref.metrics.json`, `results/supp_eval_20261124_010744/bmt/bmt_mt0.metrics.json`, `results/supp_eval_20261124_010744/bmt/bmt_mt1.metrics.json`, `results/supp_eval_20261124_010744/bmt/bmt_mt2.metrics.json`, `results/supp_eval_20261124_010744/bmt/bmt_mt3.metrics.json`, `results/supp_eval_20261124_010744/bmt/bmt_mt4.metrics.json`, `results/supp_eval_20261124_010744/bmt/bmt_mt5.metrics.json`, `results/supp_eval_20261124_010744/bmt/bmt_mt6.metrics.json`, `results/supp_eval_20261124_010744/bmt/bmt_mt7.metrics.json`

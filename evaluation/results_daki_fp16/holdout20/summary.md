# Evaluation Report (`Qwen/Qwen3.5-9B`, quantize=`none`, max_tokens=`2000`)

## Normal Cohort (Tests 1-3 + RAG + Appendix E)
| Metric | Value |
| --- | ---: |
| `n` | 24 |
| `test1_pass_rate` | 0.5833 |
| `test1_mean_words` | 244.625 |
| `test2_e5_recall` | 0.3762 |
| `test2_e5_gold_ceiling` | 0.2564 |
| `test2_e5_recall_nodiab` | 0.3703 |
| `test2_e5_diab_delta` | 0.0 |
| `test2_onto_recall` | 0.5254 |
| `test2_onto_grounded` | 0.9642 |
| `test2_polarity_fidelity` | 0.9794 |
| `test2_chrf_pp` | 40.3817 |
| `test2_stemmed_r1` | 0.5699 |
| `test3_det_pass_rate` | 0.0833 |
| `test3_valid_note_id` | 0.5417 |
| `test3_date_accuracy` | 0.9795 |
| `test3_cited_sent_rate` | 0.2168 |
| `test3_numeric_grounding` | 0.9954 |
| `test3_cite_margin` | -0.0025 |
| `test3_cite_top2_hit` | 0.5471 |
| `normal_det_fp_rate` | 0.0 |
| `normal_sys_fp_rate` | 0.25 |
| `normal_llm_fp_rate` | 0.125 |
| `rag_extract_json_valid` | 0.75 |
| `rag_extract_truncated` | 0.25 |
| `rag_stop_eq_last_rate` | 0.0 |
| `rag_retrieval_hit` | 0.75 |
| `rag_step4_json_valid` | 0.75 |
| `rag_step4_unknown_src` | 113 |
| `rag_diab_query_rate` | 0.5291 |
| `rag_diab_strip_jaccard` | 0.6407 |

## Requirement 4 Adversarial Summary (Tests 4, 5, 6)
| Test | N | Det Verifier | System Flags | LLM Summary |
| --- | ---: | ---: | ---: | ---: |
| test4 | 0 | 0/0 | 0/0 | 0/0 |
| test5 | 0 | 0/0 | 0/0 | 0/0 |
| test6 | 0 | 0/0 | 0/0 | 0/0 |

- **Test 5 Dual-Rule Boundary Self-Checks:** `{'0_annual_flagged': True, '1_annual_47m_flagged': True, '2_annual_73m_flagged': True, '3_annual_25m_gap_flagged': True, '3_annual_12m_gap_supported': True, '5_annual_26m_gap_supported': True}`

## Uncached Runtime (ms)
| Step | Median | P95 | Mean |
| --- | ---: | ---: | ---: |
| `patient_load_ms` | 0.1 | 2.2 | 0.8 |
| `lab_flags_ms` | 2.7 | 4.6 | 3.1 |
| `summary_ms` | 45748.4 | 62308.8 | 46762.2 |
| `extract_ms` | 74435.8 | 114770.4 | 79499.9 |
| `retrieval_ms` | 183.9 | 1777.0 | 513.5 |
| `assessment_ms` | 137321.1 | 261632.8 | 131097.5 |
| `total_ms` | 247581.6 | 430351.3 | 258086.4 |

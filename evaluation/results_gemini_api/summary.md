# Evaluation Report (`gemini-4-neon`, quantize=`api(LOW)`, max_tokens=`16384`)

## Normal Cohort (Tests 1-3 + RAG + Appendix E)
| Metric | Value |
| --- | ---: |
| `n` | 8 |
| `test1_pass_rate` | 0.0 |
| `test1_mean_words` | 263.375 |
| `test2_e5_recall` | 0.4775 |
| `test2_e5_gold_ceiling` | 0.2683 |
| `test2_e5_recall_nodiab` | 0.4844 |
| `test2_e5_diab_delta` | -0.0001 |
| `test2_onto_recall` | 0.6101 |
| `test2_onto_grounded` | 0.9359 |
| `test2_polarity_fidelity` | 0.9304 |
| `test2_chrf_pp` | 47.0962 |
| `test2_stemmed_r1` | 0.6967 |
| `test3_det_pass_rate` | 0.0 |
| `test3_valid_note_id` | 1.0 |
| `test3_date_accuracy` | 0.6327 |
| `test3_cited_sent_rate` | 0.6148 |
| `test3_numeric_grounding` | 1.0 |
| `test3_cite_margin` | -0.0006 |
| `test3_cite_top2_hit` | 0.5975 |
| `normal_det_fp_rate` | 0.0 |
| `normal_sys_fp_rate` | 0.5 |
| `normal_llm_fp_rate` | 0.5 |
| `rag_extract_json_valid` | 1.0 |
| `rag_extract_truncated` | 0.0 |
| `rag_stop_eq_last_rate` | 0.0 |
| `rag_retrieval_hit` | 1.0 |
| `rag_step4_json_valid` | 1.0 |
| `rag_step4_unknown_src` | 0 |
| `rag_diab_query_rate` | 0.9323 |
| `rag_diab_strip_jaccard` | 0.5947 |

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
| `patient_load_ms` | 0.1 | 0.3 | 0.1 |
| `lab_flags_ms` | 6.0 | 19.3 | 8.2 |
| `summary_ms` | 25516.1 | 30294.3 | 25057.9 |
| `extract_ms` | 26095.5 | 28785.6 | 24267.3 |
| `retrieval_ms` | 553.8 | 762.1 | 506.1 |
| `assessment_ms` | 174568.4 | 264673.1 | 173181.2 |
| `total_ms` | 230450.1 | 319988.9 | 223385.6 |

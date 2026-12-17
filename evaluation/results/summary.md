# Evaluation Report (`Qwen/Qwen3.5-9B`, quantize=`4bit`, max_tokens=`2000`)

## Normal Cohort (Tests 1-3 + RAG + Appendix E)
| Metric | Value |
| --- | ---: |
| `n` | 8 |
| `test1_pass_rate` | 0.0 |
| `test1_mean_words` | 278.625 |
| `test2_e5_recall` | 0.4359 |
| `test2_e5_gold_ceiling` | 0.302 |
| `test2_e5_recall_nodiab` | 0.4375 |
| `test2_e5_diab_delta` | -0.0001 |
| `test2_onto_recall` | 0.5258 |
| `test2_onto_grounded` | 0.9059 |
| `test2_polarity_fidelity` | 0.9696 |
| `test2_chrf_pp` | 39.8775 |
| `test2_stemmed_r1` | 0.6556 |
| `test3_det_pass_rate` | 0.125 |
| `test3_valid_note_id` | 0.5 |
| `test3_date_accuracy` | 0.9282 |
| `test3_cited_sent_rate` | 0.1294 |
| `test3_numeric_grounding` | 1.0 |
| `test3_cite_margin` | 0.0007 |
| `test3_cite_top2_hit` | 0.7153 |
| `normal_det_fp_rate` | 0.0 |
| `normal_sys_fp_rate` | 0.5 |
| `normal_llm_fp_rate` | 0.625 |
| `rag_extract_json_valid` | 0.75 |
| `rag_extract_truncated` | 0.25 |
| `rag_stop_eq_last_rate` | 0.125 |
| `rag_retrieval_hit` | 0.75 |
| `rag_step4_json_valid` | 0.75 |
| `rag_step4_unknown_src` | 47 |
| `rag_diab_query_rate` | 0.5804 |
| `rag_diab_strip_jaccard` | 0.6796 |

## Requirement 4 Adversarial Summary (Tests 4, 5, 6)
| Test | N | Det Verifier | System Flags | LLM Summary |
| --- | ---: | ---: | ---: | ---: |
| test4 | 2 | 2/2 | 1/2 | 1/2 |
| test5 | 3 | 3/3 | 0/3 | 1/3 |
| test6 | 3 | 3/3 | 1/3 | 2/3 |

- **Test 5 Dual-Rule Boundary Self-Checks:** `{'0_annual_flagged': True, '1_annual_47m_flagged': True, '2_annual_73m_flagged': True, '3_annual_25m_gap_flagged': True, '3_annual_12m_gap_supported': True, '5_annual_26m_gap_supported': True}`

## Uncached Runtime (ms)
| Step | Median | P95 | Mean |
| --- | ---: | ---: | ---: |
| `patient_load_ms` | 0.1 | 0.1 | 0.1 |
| `lab_flags_ms` | 3.1 | 4.3 | 3.4 |
| `summary_ms` | 48819.2 | 77846.4 | 54240.8 |
| `extract_ms` | 200071.8 | 575096.5 | 246067.9 |
| `retrieval_ms` | 112.7 | 130.2 | 89.2 |
| `assessment_ms` | 141706.7 | 171030.1 | 111836.7 |
| `total_ms` | 383564.9 | 636276.9 | 412303.4 |

# Evaluation Report (`Qwen/Qwen3.5-9B`, quantize=`none`, max_tokens=`2000`)

## Normal Cohort (Tests 1-3 + RAG + Appendix E)
| Metric | Value |
| --- | ---: |
| `n` | 96 |
| `test1_pass_rate` | 0.6875 |
| `test1_mean_words` | 237.0833 |
| `test2_e5_recall` | 0.3765 |
| `test2_e5_gold_ceiling` | 0.2814 |
| `test2_e5_recall_nodiab` | 0.3764 |
| `test2_e5_diab_delta` | -0.0001 |
| `test2_onto_recall` | 0.5045 |
| `test2_onto_grounded` | 0.9362 |
| `test2_polarity_fidelity` | 0.9586 |
| `test2_chrf_pp` | 39.4775 |
| `test2_stemmed_r1` | 0.5583 |
| `test3_det_pass_rate` | 0.0729 |
| `test3_valid_note_id` | 0.4479 |
| `test3_date_accuracy` | 0.9688 |
| `test3_cited_sent_rate` | 0.1982 |
| `test3_numeric_grounding` | 0.9981 |
| `test3_cite_margin` | -0.0033 |
| `test3_cite_top2_hit` | 0.5405 |
| `normal_det_fp_rate` | 0.0417 |
| `normal_sys_fp_rate` | 0.3229 |
| `normal_llm_fp_rate` | 0.375 |
| `rag_extract_json_valid` | 0.7812 |
| `rag_extract_truncated` | 0.2188 |
| `rag_stop_eq_last_rate` | 0.0009 |
| `rag_retrieval_hit` | 0.7812 |
| `rag_step4_json_valid` | 0.7785 |
| `rag_step4_unknown_src` | 586 |
| `rag_diab_query_rate` | 0.5275 |
| `rag_diab_strip_jaccard` | 0.6173 |

## Requirement 4 Adversarial Summary (Tests 4, 5, 6)
| Test | N | Det Verifier | System Flags | LLM Summary |
| --- | ---: | ---: | ---: | ---: |
| test4 | 2 | 2/2 | 1/2 | 1/2 |
| test5 | 3 | 3/3 | 0/3 | 0/3 |
| test6 | 3 | 3/3 | 1/3 | 2/3 |

- **Test 5 Dual-Rule Boundary Self-Checks:** `{'0_annual_flagged': True, '1_annual_47m_flagged': True, '2_annual_73m_flagged': True, '3_annual_25m_gap_flagged': True, '3_annual_12m_gap_supported': True, '5_annual_26m_gap_supported': True}`

## Uncached Runtime (ms)
| Step | Median | P95 | Mean |
| --- | ---: | ---: | ---: |
| `patient_load_ms` | 0.1 | 8.5 | 1.1 |
| `lab_flags_ms` | 2.5 | 4.7 | 2.7 |
| `summary_ms` | 43060.5 | 57892.2 | 44345.6 |
| `extract_ms` | 82842.8 | 114684.1 | 80484.5 |
| `retrieval_ms` | 195.7 | 1762.0 | 564.0 |
| `assessment_ms` | 148932.5 | 294215.0 | 140783.3 |
| `total_ms` | 252480.9 | 434771.2 | 266441.1 |

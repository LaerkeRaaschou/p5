"""Data loading, schema conversion, and pipeline runner for automated evaluation."""
from __future__ import annotations

import copy
import json
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from hydra import compose, initialize_config_dir
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DIR = Path(__file__).resolve().parent
REPO_ROOT = DIR.parent
SYSTEM_DIR = REPO_ROOT / "system"
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "data-analysis"

SUMMARY_GT_FACETS = (
    "key_turning_points",
    "important_comorbidities",
    "diabetes_complications",
    "treatments_stopped_or_failed",
    "reasons_for_failure_or_discontinuation",
    "important_adherence_factors",
    "unresolved_problems_at_last_followup",
    "major_acute_events",
)

if str(SYSTEM_DIR) not in sys.path:
    sys.path.insert(0, str(SYSTEM_DIR))

from helperfunctions import add_runtime_fields, load_retrievers, retrieve
from inference import LLM
from prompts import (
    build_check_prompt,
    build_extract_prompt,
    build_lab_flags,
    build_summary_prompt,
    parse_check_response,
    parse_extract_response,
)


def resolve_data_dir(data_dir: Path | None = None) -> Path:
    return Path(data_dir) if data_dir else DEFAULT_DATA_DIR


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_ground_truth(data_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    path = resolve_data_dir(data_dir) / "longitudinal_ground_truth.jsonl"
    out: dict[str, dict[str, Any]] = {}
    for rec in load_jsonl(path):
        # Support both singular and plural field names across dataset files
        rec.setdefault("reasons_for_failure_or_discontinuation", rec.get("reason_for_failure_or_discontinuation", []))
        rec.setdefault("important_adherence_factors", rec.get("important_adherence_or_behavioral_factors", []))
        out[rec["patient_id"]] = rec
    return out


def load_patients(split: str = "test80", data_dir: Path | None = None) -> list[dict[str, Any]]:
    files = {
        "test80": "test_set_80.jsonl",
        "holdout20": "holdout_set_20.jsonl",
        "all": "patients.jsonl",
        "adversarial": "req_test_mini_set.jsonl",
    }
    return load_jsonl(resolve_data_dir(data_dir) / files[split])


def base_patient_id(pid: str) -> str:
    parts = pid.split("_")
    return "_".join(parts[:3]) if len(parts) >= 3 and parts[0] == "SYN" else pid


def select_stratified(
    patients: list[dict[str, Any]],
    gt_by_id: dict[str, dict[str, Any]],
    per_stratum: int = 1,
    patient_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    if patient_ids:
        by_id = {p["patient_id"]: p for p in patients}
        return [by_id[i] for i in patient_ids if i in by_id]
    if per_stratum <= 0:
        return list(patients)
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for p in patients:
        dt = p.get("diabetes_type") or (p.get("patient_profile") or {}).get("diabetes_type", "UNK")
        traj = gt_by_id.get(p["patient_id"], {}).get("overall_trajectory", "unknown")
        strata[(dt, traj)].append(p)
    return [x for k in sorted(strata) for x in sorted(strata[k], key=lambda r: r["patient_id"])[:per_stratum]]


def to_journal_doc(raw: dict[str, Any]) -> dict[str, Any]:
    """Convert notes-schema records in memory to the journal layout expected by system/."""
    if "journal" in raw:
        return add_runtime_fields(copy.deepcopy(raw))
    profile = {
        k: raw.get(k)
        for k in (
            "diabetes_type",
            "sex",
            "birth_year",
            "age_at_first_record",
            "diabetes_onset_year",
            "diabetes_duration_at_first_record_years",
            "height_cm",
        )
    }
    journal = []
    for n in sorted(raw.get("notes") or [], key=lambda x: x["date"]):
        labs = {
            lb["code"]: {
                "value": lb["value"] if lb.get("value") is not None else lb.get("result_text"),
                "unit": lb.get("unit"),
                "name": lb.get("name"),
            }
            for lb in (n.get("labs") or [])
        }
        journal.append({
            "note_id": n.get("note_id"),
            "date": n["date"],
            "note_type": n.get("note_type", ""),
            "is_annual_review": bool(n.get("is_annual_review")),
            "vitals": copy.deepcopy(n.get("vitals")),
            "journal_text": n.get("text", ""),
            "labs": labs,
        })
    return add_runtime_fields({
        "patient_id": raw["patient_id"],
        "patient_profile": profile,
        "golden_set_metadata": raw.get("golden_set_metadata"),
        "journal": journal,
    })


class _TrackedLLM:
    """Wrapper around system/inference.py (fp16) or 4-bit NF4 for smaller GPUs."""

    def __init__(
        self,
        model_path: str,
        max_new_tokens: int,
        prefill_chunk_size: int | None,
        quantize: str = "4bit",
        device: str | None = None,
    ):
        self.model_name = model_path
        self.max_new_tokens = max_new_tokens
        self.prefill_chunk_size = prefill_chunk_size
        self.quantize = quantize
        self.last_tokens: dict[str, Any] = {}
        if quantize == "none":
            self._inner = LLM(
                model_path,
                max_new_tokens=max_new_tokens,
                prefill_chunk_size=prefill_chunk_size,
                device=device,
            )
            self.tokenizer = self._inner.tokenizer
            self.model = self._inner.model
        else:
            self._inner = None
            compute = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                quantization_config=qcfg,
                device_map="auto",
                dtype=compute,
                use_kernels=False,
            )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        prompt = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        p_tok = int(inputs.input_ids.shape[1])
        gen_kw: dict[str, Any] = {"max_new_tokens": self.max_new_tokens, "do_sample": False}
        if self.prefill_chunk_size:
            gen_kw["prefill_chunk_size"] = self.prefill_chunk_size
        with torch.inference_mode():
            try:
                out = self.model.generate(**inputs, **gen_kw)
            except TypeError:
                gen_kw.pop("prefill_chunk_size", None)
                out = self.model.generate(**inputs, **gen_kw)
            new_toks = out.detach().cpu()[0][p_tok:]
            del out, inputs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        c_tok = int(new_toks.shape[0])
        self.last_tokens = {"prompt": p_tok, "completion": c_tok, "truncated": c_tok >= self.max_new_tokens}
        return self.tokenizer.decode(new_toks, skip_special_tokens=True)


class _TrackedGeminiLLM:
    """Wrapper around system/gemini_llm.py that also records token usage."""

    def __init__(self, model_name: str, max_new_tokens: int, thinking_level: str = "LOW"):
        from gemini_llm import GeminiLLM

        self._inner = GeminiLLM(
            model_name=model_name, max_new_tokens=max_new_tokens, thinking_level=thinking_level
        )
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.thinking_level = thinking_level
        self.last_tokens: dict[str, Any] = {}

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        text = self._inner.generate(system_prompt, user_prompt)
        meta = self._inner.last_metadata or {}
        usage = meta.get("usage") or {}
        finish = str(meta.get("finish_reason") or "")
        self.last_tokens = {
            "prompt": usage.get("prompt_tokens"),
            "thoughts": usage.get("thoughts_tokens"),
            "completion": usage.get("output_tokens"),
            "cached": usage.get("cached_tokens"),
            "finish_reason": finish,
            "truncated": "MAX_TOKENS" in finish.upper(),
        }
        return text


class PipelineRunner:
    """Run the system prompts, lab checks, hybrid retrieval, and LLM generation steps."""

    def __init__(
        self,
        cache_dir: Path,
        model_override: str | None = None,
        max_new_tokens: int | None = None,
        quantize: str = "4bit",
        with_rag: bool = True,
        max_items_assess: int | None = None,
        provider: str = "local",
        thinking_level: str | None = None,
    ):
        overrides = ["llm=api"] if provider == "gemini" else []
        with initialize_config_dir(config_dir=str(SYSTEM_DIR / "cfg"), version_base=None):
            self.cfg = compose(config_name="config", overrides=overrides)
        self.provider = provider
        self.model_name = model_override or str(self.cfg.llm.model)
        self.max_new_tokens = max_new_tokens or int(self.cfg.llm.max_new_tokens)
        self.thinking_level = thinking_level or str(self.cfg.llm.get("thinking_level", "LOW"))
        self.quantize = f"api({self.thinking_level})" if provider == "gemini" else quantize
        self.with_rag = with_rag
        self.max_items_assess = max_items_assess
        self.retrievers: dict[str, Any] = {}
        if with_rag:
            # Copy the guideline index so ChromaDB never writes into system/db
            db_copy = cache_dir / "_db_copy"
            if not db_copy.exists():
                shutil.copytree(SYSTEM_DIR / "db", db_copy)
            self.cfg.retriever.datapath = str(db_copy)
            for dt in ("t1d", "t2d"):
                self.retrievers[dt] = load_retrievers(self.cfg, dt, "cpu")
        if provider == "gemini":
            self.llm: Any = _TrackedGeminiLLM(self.model_name, self.max_new_tokens, self.thinking_level)
        else:
            self.llm = _TrackedLLM(
                self.model_name,
                self.max_new_tokens,
                self.cfg.llm.get("prefill_chunk_size", 1024),
                quantize=quantize,
            )

    def run_patient(self, raw_patient: dict[str, Any], run_rag: bool | None = None) -> dict[str, Any]:
        timings: dict[str, float] = {}
        t0 = time.perf_counter()

        t = time.perf_counter()
        doc = to_journal_doc(raw_patient)
        timings["patient_load_ms"] = round((time.perf_counter() - t) * 1000, 2)

        t = time.perf_counter()
        flags = build_lab_flags(doc)
        timings["lab_flags_ms"] = round((time.perf_counter() - t) * 1000, 2)

        t = time.perf_counter()
        sys_p, usr_p = build_summary_prompt(
            doc, flags, template=self.cfg.summary.prompt, max_words=self.cfg.summary.length
        )
        summary = self.llm.generate(sys_p, usr_p)
        sum_toks = dict(self.llm.last_tokens)
        timings["summary_ms"] = round((time.perf_counter() - t) * 1000, 2)

        do_rag = self.with_rag if run_rag is None else (run_rag and self.with_rag)
        ext_info: dict[str, Any] = {"items": [], "dropped": [], "flag": None, "raw": None, "tokens": {}}
        assessments = []
        bias_checks = []

        if do_rag:
            dt = str(doc.get("diabetes_type") or "t2d").lower()
            bm, dense = self.retrievers[dt]

            t = time.perf_counter()
            esys, eusr = build_extract_prompt(doc, flags, with_query=bool(self.cfg.extract.with_query))
            parsed = parse_extract_response(
                self.llm.generate(esys, eusr), doc, with_query=bool(self.cfg.extract.with_query)
            )
            ext_info = {
                "items": parsed["items"],
                "dropped": [[str(x), r] for x, r in parsed["dropped"]],
                "flag": parsed["flag"],
                "raw": parsed["raw"],
                "tokens": dict(self.llm.last_tokens),
            }
            timings["extract_ms"] = round((time.perf_counter() - t) * 1000, 2)

            ret_ms = 0.0
            assess_ms = 0.0
            items_to_check = (
                parsed["items"][:self.max_items_assess] if self.max_items_assess else parsed["items"]
            )
            for item in items_to_check:
                t = time.perf_counter()
                hits = retrieve(self.cfg, item["query"], bm, dense)
                ret_ms += (time.perf_counter() - t) * 1000
                chunks_meta = [
                    {"id": c.id, "url": c.url, "heading_path": c.heading_path, "text": c.text, "score": float(s)}
                    for c, s in hits
                ]
                # Check if removing "diabetes" from the query changes the top-5 chunks
                q = item["query"]
                if re.search(r"\bdiabetes\b", q, re.IGNORECASE):
                    q_nod = re.sub(
                        r"\b(?:ved\s+|hos\s+)?(?:type\s*[12][- ]?)?diabetes(?:\s+mellitus)?\b",
                        "",
                        q,
                        flags=re.IGNORECASE,
                    )
                    q_nod = re.sub(r"\s{2,}", " ", q_nod).strip(" ,.-")
                    if q_nod:
                        orig = {c.id for c, _ in hits}
                        alt = {c.id for c, _ in retrieve(self.cfg, q_nod, bm, dense)}
                        bias_checks.append({
                            "item": item["name"],
                            "orig_query": q,
                            "stripped_query": q_nod,
                            "jaccard": round(len(orig & alt) / len(orig | alt), 4) if (orig | alt) else 1.0,
                        })

                t = time.perf_counter()
                csys, cusr = build_check_prompt(item, doc, flags, hits)
                chk = parse_check_response(self.llm.generate(csys, cusr), hits)
                assess_ms += (time.perf_counter() - t) * 1000
                assessments.append({
                    "item": item,
                    "chunks": chunks_meta,
                    "assessment": chk,
                    "tokens": dict(self.llm.last_tokens),
                })

            timings["retrieval_ms"] = round(ret_ms, 2)
            timings["assessment_ms"] = round(assess_ms, 2)

        timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "patient_id": doc["patient_id"],
            "model": self.model_name,
            "quantize": self.quantize,
            "max_new_tokens": self.max_new_tokens,
            "system_lab_flags": flags,
            "summary": summary,
            "summary_tokens": sum_toks,
            "extract": ext_info,
            "assessments": assessments,
            "diabetes_bias_checks": bias_checks,
            "timings_ms": timings,
        }

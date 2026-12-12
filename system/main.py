import hydra
from pydantic import BaseModel
from pathlib import Path
from datetime import date
from contextlib import asynccontextmanager
from omegaconf import DictConfig
from hydra import compose, initialize
from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.responses import HTMLResponse, Response, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import torch

from helperfunctions import load_sample, load_patient, index_patients, get_patient, get_labs, get_journal, retrieve, plot_lab, load_retrievers, length_of_summary
from helperfunctions import timed
from inference import LLM
from prompts import (build_lab_flags, build_summary_prompt, build_extract_prompt,
                     parse_extract_response, build_check_prompt, parse_check_response)
from labs import LAB_HISTORY, REFERENCE, labs_as_of

import logging
import math
if torch.backends.mps.is_available():
    torch.mps.empty_cache()
log = logging.getLogger("uvicorn.error")   # shows up in the uvicorn console

def make_llm(cfg):
    if cfg.llm.get("provider", "local") == "gemini":
        from gemini_llm import GeminiLLM          # only imported when used
        return GeminiLLM(cfg.llm.model, cfg.llm.max_new_tokens,
                         thinking_level=cfg.llm.get("thinking_level", "LOW"))
    return LLM(cfg.llm.model, cfg.llm.max_new_tokens,
               prefill_chunk_size=cfg.llm.get("prefill_chunk_size", 1024),
               device=cfg.llm.get("device"))

# Load configs, pass to other functions called
@asynccontextmanager
async def lifespan(app: FastAPI):
    timings = {}
    with timed(timings, "startup"):
        with timed(timings, "config_load"):
            with initialize(config_path="cfg", version_base=None):
                cfg = compose(config_name="config")
        app.state.cfg = cfg
        app.state.patients = index_patients(cfg)                # {file name: path to journal}
        app.state.default_patient = Path(cfg.patient.path).stem  # e.g. "sample"
        log.info("Patients: %s (default %s)", ", ".join(app.state.patients), app.state.default_patient)
        app.state.retrievers = {}
        for diabetes_type in ("t1d", "t2d"):       # BM25 + Dense
            with timed(timings, f"retriever_load_{diabetes_type}"):
                app.state.retrievers[diabetes_type] = load_retrievers(cfg, diabetes_type, cfg.retriever.dense.device)

        app.state.linker = None
        if cfg.use_ontology:
            with timed(timings, "ontology_load"):
                from clinical_preprocess.module_1b_linker import DanskKliniskEntitetsLinker   # import only when used
                app.state.linker = DanskKliniskEntitetsLinker(
                    base_dir / "clinical_preprocess/ontologi_data/dansk_med_ontologi.json")
        app.state.entity_cache = {}

        app.state.llm, app.state.llm_error = None, None
        try:
            with timed(timings, "llm_load"):
                app.state.llm = make_llm(cfg)
        except Exception as e:                  # the page still works without the model
            log.exception("Could not load the LLM")
            app.state.llm_error = f"Sprogmodellen kunne ikke indlæses: {e}"
        app.state.summary_cache = {}
        app.state.problem_cache = {}            # step 3.c - extracted problem list per patient
        app.state.check_cache = {}              # step 4   - verdict per problem + chunks

    log.info("Startup timings: %s", server_timing(timings))
    yield


app = FastAPI(lifespan=lifespan)

# Get configs
def get_cfg(request: Request) -> DictConfig:
    return request.app.state.cfg

# Set paths
base_dir = Path(__file__).resolve().parent
app.mount("/static", StaticFiles(directory=base_dir / "static"), name="static") # Set path to style and images
templates = Jinja2Templates(directory=base_dir / "templates") # Set path to html file

# Render markdown (incl. tables) in templates: {{ text | markdown }}
# html=False escapes raw HTML in the source text; breaks=True keeps single line breaks
from markdown_it import MarkdownIt
from markupsafe import Markup, escape

md = MarkdownIt("commonmark", {"html": False, "breaks": True}).enable("table")

def render_markdown(text):
    return Markup(md.render(text or ""))

templates.env.filters["markdown"] = render_markdown

def server_timing(timings):   # shows up in the browser's DevTools → Network → Timing
    return ", ".join(f"{k};dur={v:.1f}" for k, v in timings.items())


class PatientTiming(BaseModel):
    patient_to_both_ms: float


@app.post("/timing/patient", status_code=204)
def report_patient_timing(timing: PatientTiming):
    duration = timing.patient_to_both_ms
    if not math.isfinite(duration) or duration < 0:
        raise HTTPException(status_code=422, detail="Invalid patient timing")
    log.info("Patient total: %s", server_timing({"patient-to-both": duration}))
    return Response(status_code=204)


def get_doc(request: Request, patient_id: str, with_entities: bool = True):
    """Journal for the file name in the URL (/patient/3 -> 3.json). Unknown name -> 404."""
    state = request.app.state
    path = state.patients.get(patient_id)
    if path is None:
        raise HTTPException(status_code=404,
                            detail=f"Ukendt patient: {patient_id}. Mulige: {', '.join(state.patients)}")
    doc = load_patient(path, state.linker, state.entity_cache) if with_entities else load_patient(path)
    doc["source"] = patient_id          # file name, used in the cache key
    return doc


# Front page: go to the default patient (cfg.patient.path)
@app.get("/")
def index(request: Request):
    return RedirectResponse(url=f"/patient/{request.app.state.default_patient}")


# When receiving a get request, load open dashboard for one patient
@app.get("/patient/{patient_id}", response_class=HTMLResponse)
def read_item(request: Request, patient_id: str, lab_date: date | None = None, test: str | None = None,
              cfg: DictConfig = Depends(get_cfg)):
    timings = {}
    with timed(timings, "patient_page"):
        with timed(timings, "patient_load"):
            doc = get_doc(request, patient_id, with_entities=False)
        with timed(timings, "lab_overview"):
            labs = get_labs(cfg, doc, as_of=lab_date.isoformat() if lab_date else None)
        with timed(timings, "render"):
            response = templates.TemplateResponse(
                request=request,
                name="main.html",
                context={
                    "patient_id": patient_id,
                    "patient": get_patient(cfg, doc),
                    "labs": labs,
                    "journal": get_journal(doc),
                    "test": test,
                    "history": labs["history"].get(test) if test else None,
                },
            )
    response.headers["Server-Timing"] = server_timing(timings)
    return response

def doc_key(doc):
    """Cache key: file name + newest note date. The file name (not patient_id) keeps two test
    files with the same patient_id from sharing a cached summary."""
    return (doc.get("source", doc["patient_id"]), max(n["date"] for n in doc["journal"]))


def get_problems(state, cfg, doc, flags, timings):
    """Step 3.c: problem list from a separate LLM call (cached per patient + strategy)."""
    with_query = cfg.extract.with_query
    key = (*doc_key(doc), with_query)
    if key not in state.problem_cache:
        with timed(timings, "problem_extract"):
            system, user = build_extract_prompt(doc, flags, template=cfg.extract.prompt,
                                                with_query=with_query)
            parsed = parse_extract_response(state.llm.generate(system, user), doc, with_query=with_query)
        for item, reason in parsed["dropped"]:
            log.info("Dropped extracted item (%s): %s", reason, item)
        if parsed["raw"] is not None:           # unreadable answer: don't cache, so a reload retries
            log.warning("Unreadable problem list from the LLM: %r", parsed["raw"][:500])
            return parsed
        state.problem_cache[key] = parsed
    else:
        timings["problem_cache_hit"] = 0
    return state.problem_cache[key]


def check_problem(state, doc, flags, item, chunks, timings):
    """Step 4: guideline check of one problem against its retrieved chunks (cached)."""
    if not chunks:
        return {"vurdering": "ikke_dækket", "kilder": [], "flag": "insufficient_data",
                "begrundelse": "Ingen relevante uddrag fra retningslinjerne blev fundet."}
    key = (*doc_key(doc), item["kind"], item["name"], tuple(c.id for c, _ in chunks))
    if key not in state.check_cache:
        with timed(timings, "assessment"):
            system, user = build_check_prompt(item, doc, flags, chunks)   # only the item's notes
            state.check_cache[key] = parse_check_response(state.llm.generate(system, user), chunks)
    else:
        timings["assessment_cache_hit"] = 0
    return state.check_cache[key]


@app.get("/patient/{patient_id}/part/guideline", response_class=HTMLResponse)
def guideline_part(request: Request, patient_id: str, cfg: DictConfig = Depends(get_cfg)):
    state = request.app.state
    if state.llm is None: # Is the model loaded correctly, else send error but not crash
        msg = state.llm_error or "Sprogmodellen indlæses stadig – prøv igen om lidt."
        return HTMLResponse(f"<em>{escape(msg)}</em>", status_code=503)

    timings = {}
    with timed(timings, "guideline"):
        with timed(timings, "patient_load"):
            doc = get_doc(request, patient_id)
        bm, dense = state.retrievers[doc["patient_profile"]["diabetes_type"].lower()]
        with timed(timings, "lab_flags"):
            flags = build_lab_flags(doc)

        parsed = get_problems(state, cfg, doc, flags, timings)
        problems = []
        for item in parsed["items"]:
            with timed(timings, "retrieval"):
                chunks = retrieve(cfg, item["query"], bm, dense, timings)  # one query per problem
            check = check_problem(state, doc, flags, item, chunks, timings) if cfg.extract.check else None
            problems.append({"item": item, "chunks": chunks, "check": check})

        error = ("Problemlisten fra sprogmodellen kunne ikke læses – genindlæs for at prøve igen."
                 if parsed["raw"] is not None else None)
        with timed(timings, "render"):
            response = templates.TemplateResponse(request=request, name="parts/guideline.html",
                                                  context={"problems": problems, "error": error,
                                                           "model": state.llm.model_name},
                                                            status_code=502 if error else 200)
    breakdown = server_timing(timings)
    response.headers["Server-Timing"] = breakdown
    log.info("Guideline timings (status %d): %s", response.status_code, breakdown)
    return response


@app.get("/patient/{patient_id}/part/summary", response_class=HTMLResponse)
def summary_part(request: Request, patient_id: str, cfg: DictConfig = Depends(get_cfg)):
    llm = request.app.state.llm
    if llm is None:
        msg = request.app.state.llm_error or "Sprogmodellen indlæses stadig – prøv igen om lidt."
        return HTMLResponse(f"<em>{escape(msg)}</em>", status_code=503)

    timings = {}
    with timed(timings, "summary"):
        with timed(timings, "patient_load"):
            doc = get_doc(request, patient_id)
        key = doc_key(doc)
        cache = request.app.state.summary_cache
        if key not in cache:
            with timed(timings, "lab_flags"):
                flags = build_lab_flags(doc)
            with timed(timings, "summary_prompt"):
                system, user = build_summary_prompt(doc, flags, template=cfg.summary.prompt,
                                                    max_words=cfg.summary.length)
            with timed(timings, "summary_generate"):
                cache[key] = llm.generate(system, user)
        else:
            timings["summary_cache_hit"] = 0
        summary = cache[key]
        with timed(timings, "render"):
            response = templates.TemplateResponse(request=request, name="parts/summary.html",
                                                  context={"summary": summary,"word_count": length_of_summary(summary), 
                                                           "max_words": cfg.summary.length, "model": llm.model_name})
        breakdown = server_timing(timings)
        response.headers["Server-Timing"] = breakdown
        log.info("Summary timings (status %d): %s", response.status_code, breakdown)
        return response

# Lab history chart shown in the popup: <img src="/patient/{id}/lab_plot/{test}?selected=...">
@app.get("/patient/{patient_id}/lab_plot/{test}")
def lab_plot(request: Request, patient_id: str, test: str, selected: str | None = None,
             cfg: DictConfig = Depends(get_cfg)):
    doc = get_doc(request, patient_id, with_entities=False)
    hist = get_labs(cfg, doc)["history"].get(test)
    if hist is None:
        raise HTTPException(status_code=404, detail=f"Unknown test: {test}")
    png = plot_lab(hist, selected)
    if png is None:
        raise HTTPException(status_code=404, detail="No numeric values to plot")
    return Response(content=png, media_type="image/png")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port = 8000)

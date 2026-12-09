import hydra
from pydantic import BaseModel
from pathlib import Path
from datetime import date
from contextlib import asynccontextmanager
from omegaconf import DictConfig
from hydra import compose, initialize
from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import torch

from helperfunctions import load_sample, get_patient, get_labs, get_journal, retrieve, plot_lab, load_retrievers, length_of_summary
from inference import LLM
from prompts import (build_lab_flags, build_summary_prompt, build_extract_prompt,
                     parse_extract_response, build_check_prompt, parse_check_response)
from labs import LAB_HISTORY, REFERENCE, labs_as_of

import time, json, logging
from contextlib import contextmanager
torch.mps.empty_cache()
log = logging.getLogger("uvicorn.error")   # shows up in the uvicorn console

# Load configs, pass to other functions called
@asynccontextmanager
async def lifespan(app: FastAPI):
    with initialize(config_path="cfg", version_base=None):
        cfg = compose(config_name="config")
    app.state.cfg = cfg
    app.state.retrievers = {t: load_retrievers(cfg, t, cfg.retriever.dense.device) for t in ("t1d", "t2d")}  # BM25 + Dense

    app.state.linker = None
    if cfg.use_ontology:
        from clinical_preprocess.module_1b_linker import DanskKliniskEntitetsLinker   # import only when used
        app.state.linker = DanskKliniskEntitetsLinker(
            base_dir / "clinical_preprocess/ontologi_data/dansk_med_ontologi.json")
    app.state.entity_cache = {}

    app.state.llm, app.state.llm_error = None, None
    try:
        app.state.llm = LLM(cfg.llm.model, cfg.llm.max_new_tokens,
                            prefill_chunk_size=cfg.llm.get("prefill_chunk_size", 1024), device=cfg.llm.device)
    except Exception as e:                      # the page still works without the model
        log.exception("Could not load the LLM")
        app.state.llm_error = f"Sprogmodellen kunne ikke indlæses: {e}"
    app.state.summary_cache = {}
    app.state.problem_cache = {}                # step 3.c - extracted problem list per patient
    app.state.check_cache = {}                  # step 4   - verdict per problem + chunks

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
from markupsafe import Markup

md = MarkdownIt("commonmark", {"html": False, "breaks": True}).enable("table")

def render_markdown(text):
    return Markup(md.render(text or ""))

templates.env.filters["markdown"] = render_markdown

@contextmanager
def timed(timings: dict, name: str):
    t0 = time.perf_counter()
    yield
    timings[name] = round((time.perf_counter() - t0) * 1000, 1)   # ms

def server_timing(timings):   # shows up in the browser's DevTools → Network → Timing
    return ", ".join(f"{k};dur={v}" for k, v in timings.items())

# When receiving a get request, load open dashboard
@app.get("/", response_class=HTMLResponse)
def read_item(request: Request, lab_date: date | None = None, test: str | None = None,
              cfg: DictConfig = Depends(get_cfg)):
    doc = load_sample(cfg)
    diabetes_type = doc["diabetes_type"].lower()
    labs = get_labs(cfg, doc, as_of=lab_date.isoformat() if lab_date else None)
    return templates.TemplateResponse(
        request=request, 
        name="main.html", 
        context={
        "patient": get_patient(cfg, doc), 
        "labs": labs, 
        "journal": get_journal(doc),
        "test": test, 
        "history": labs["history"].get(test) if test else None,
    })

def doc_key(doc):
    """Cache key: a patient's journal only changes when a new note is added."""
    return (doc["patient_id"], max(n["date"] for n in doc["notes"]))


def get_problems(state, cfg, doc, flags):
    """Step 3.c: problem list from a separate LLM call (cached per patient + strategy)."""
    with_query = cfg.extract.with_query
    key = (*doc_key(doc), with_query)
    if key not in state.problem_cache:
        system, user = build_extract_prompt(doc, flags, template=cfg.extract.prompt,
                                            with_query=with_query)
        parsed = parse_extract_response(state.llm.generate(system, user), doc, with_query=with_query)
        for item, reason in parsed["dropped"]:
            log.info("Dropped extracted item (%s): %s", reason, item)
        if parsed["raw"] is not None:           # unreadable answer: don't cache, so a reload retries
            log.warning("Unreadable problem list from the LLM: %r", parsed["raw"][:500])
            return parsed
        state.problem_cache[key] = parsed
    return state.problem_cache[key]


def check_problem(state, doc, flags, item, chunks):
    """Step 4: guideline check of one problem against its retrieved chunks (cached)."""
    if not chunks:
        return {"vurdering": "ikke_dækket", "kilder": [], "flag": "insufficient_data",
                "begrundelse": "Ingen relevante uddrag fra retningslinjerne blev fundet."}
    key = (*doc_key(doc), item["kind"], item["name"], tuple(c.id for c, _ in chunks))
    if key not in state.check_cache:
        system, user = build_check_prompt(item, doc, flags, chunks)   # only the item's notes
        state.check_cache[key] = parse_check_response(state.llm.generate(system, user), chunks)
    return state.check_cache[key]


@app.get("/part/guideline", response_class=HTMLResponse)
def guideline_part(request: Request, cfg: DictConfig = Depends(get_cfg)):
    state = request.app.state
    if state.llm is None: # Is the model loaded correctly, else send error but not crash
        msg = state.llm_error or "Sprogmodellen indlæses stadig – prøv igen om lidt."
        return HTMLResponse(f"<em>{msg}</em>")

    doc = load_sample(cfg, state.linker, state.entity_cache)
    bm, dense = state.retrievers[doc["diabetes_type"].lower()]
    flags = build_lab_flags(doc)

    parsed = get_problems(state, cfg, doc, flags)
    problems = []
    for item in parsed["items"]:
        chunks = retrieve(cfg, item["query"], bm, dense)          # one query per problem
        check = check_problem(state, doc, flags, item, chunks) if cfg.extract.check else None
        problems.append({"item": item, "chunks": chunks, "check": check})

    error = ("Problemlisten fra sprogmodellen kunne ikke læses – genindlæs for at prøve igen."
             if parsed["raw"] is not None else None)
    return templates.TemplateResponse(request=request, name="parts/guideline.html",
                                      context={"problems": problems, "error": error})


@app.get("/part/summary", response_class=HTMLResponse)
def summary_part(request: Request, cfg: DictConfig = Depends(get_cfg)):
    llm = request.app.state.llm
    if llm is None:
        msg = request.app.state.llm_error or "Sprogmodellen indlæses stadig – prøv igen om lidt."
        return HTMLResponse(f"<em>{msg}</em>")

    doc = load_sample(cfg, request.app.state.linker, request.app.state.entity_cache)
    key = doc_key(doc)
    cache = request.app.state.summary_cache
    if key not in cache:
        flags = build_lab_flags(doc)
        system, user = build_summary_prompt(doc, flags, template=cfg.summary.prompt,
                                            max_words=cfg.summary.length)
        cache[key] = llm.generate(system, user)
    summary = cache[key]
    return templates.TemplateResponse(request=request, name="parts/summary.html",
                                      context={"summary": summary,
                                               "word_count": length_of_summary(summary),
                                               "max_words": cfg.summary.length,
        },)

# Lab history chart shown in the popup: <img src="/lab_plot/{test}?selected=...">
@app.get("/lab_plot/{test}")
def lab_plot(test: str, selected: str | None = None, cfg: DictConfig = Depends(get_cfg)):
    doc = load_sample(cfg)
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
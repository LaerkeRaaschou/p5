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

from code.system.helperfunctions import load_sample, get_patient, get_labs, get_journal, retrieve, plot_lab, load_retrievers
from code.system.inference import LLM
from code.system.prompts import build_lab_flags, build_summary_prompt
from code.system.labs import LAB_HISTORY, REFERENCE, labs_as_of

import time, json, logging
from contextlib import contextmanager


# Load configs, pass to other functions called
@asynccontextmanager
async def lifespan(app: FastAPI):
    with initialize(config_path="cfg", version_base=None):
        cfg = compose(config_name="config")
    app.state.cfg = cfg
    app.state.retrievers = {t: load_retrievers(cfg, t) for t in ("t1d", "t2d")}  # BM25 + Dense

    app.state.linker = None
    if cfg.use_ontology:
        from code.system.clinical_preprocess.module_1b_linker import DanskKliniskEntitetsLinker   # import only when used
        app.state.linker = DanskKliniskEntitetsLinker(
            base_dir / "clinical_preprocess/ontologi_data/dansk_med_ontologi.json")
    app.state.entity_cache = {}

    app.state.llm = LLM(cfg.llm.model, cfg.llm.max_new_tokens)
    app.state.summary_cache = {}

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

@app.get("/part/guideline", response_class=HTMLResponse)
def guideline_part(request: Request, cfg: DictConfig = Depends(get_cfg)):
    doc = load_sample(cfg, request.app.state.linker, request.app.state.entity_cache)
    dtype = doc["diabetes_type"].lower()
    query = "behandling af forhøjet hba1c"            # later: build_query(...)
    bm, dense = request.app.state.retrievers[dtype]
    chunks = retrieve(cfg, query, bm, dense)  # retrieve fills in its sub-timings
    resp = templates.TemplateResponse(request=request, name="parts/guideline.html",
                                      context={"guideline": chunks})
    return resp


@app.get("/part/summary", response_class=HTMLResponse)
def summary_part(request: Request, cfg: DictConfig = Depends(get_cfg)):
    llm = request.app.state.llm
    if llm is None:
        msg = request.app.state.llm_error or "Sprogmodellen indlæses stadig – prøv igen om lidt."
        return HTMLResponse(f"<em>{msg}</em>")

    doc = load_sample(cfg, request.app.state.linker, request.app.state.entity_cache)
    key = (doc["patient_id"], max(n["date"] for n in doc["notes"]))
    cache = request.app.state.summary_cache
    if key not in cache:
        flags = build_lab_flags(doc)
        system, user = build_summary_prompt(doc, flags, template=cfg.summary.prompt,
                                            max_words=cfg.summary.length)
        cache[key] = llm.generate(system, user)
    return templates.TemplateResponse(request=request, name="parts/summary.html",
                                      context={"summary": cache[key]})

# Lab history chart shown in the popup: <img src="/lab_plot/{test}?selected=...">
@app.get("/lab_plot/{test}")
def lab_plot(test: str, selected: str | None = None, cfg: DictConfig = Depends(get_cfg)):
    doc = doc = load_sample(cfg)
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
from fastapi import FastAPI, Request
from pydantic import BaseModel
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pathlib import Path

from helperfunctions import get_patient, get_summary, get_prediction, get_labs, get_journal, get_hba1c

app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

@app.get("/", response_class=HTMLResponse)
async def read_item(request: Request):
    patient = get_patient()
    summary = get_summary()
    labs = get_labs()
    prediction = get_prediction()
    journal = get_journal()
    hba1c = get_hba1c()

    return templates.TemplateResponse(
        request=request,
        name="main.html",
        context={
            "patient": patient,
            "summary": summary,
            "labs": labs,
            "prediction": prediction,
            "journal": journal,
            "hba1c":hba1c,
        },
    )
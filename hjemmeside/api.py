from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pathlib import Path
from datetime import date

from helperfunctions import get_patient, get_summary, get_prediction, get_labs, get_journal, get_hba1c, plot_lab_history
from labs import LAB_HISTORY, REFERENCE, labs_as_of


app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

@app.get("/", response_class=HTMLResponse)
async def read_item(request: Request, lab_date: date | None = None, test: str | None = None):
    patient = get_patient()
    summary = get_summary()
    labs = get_labs(as_of=lab_date.isoformat() if lab_date else None)
    prediction = get_prediction()
    journal = get_journal()
    hba1c = get_hba1c()
    history = labs["history"].get(test) if test else None  # opens the popup

    return templates.TemplateResponse(
        request=request,
        name="main.html",
        context={
            "patient": patient,
            "summary": summary,
            "labs": labs,
            "prediction": prediction,
            "journal": journal,
            "hba1c": hba1c,
            "test": test,
            "history": history,
        },
    )


@app.get("/lab_plot/{test}")
async def lab_plot(test: str, selected: str | None = None):
    if test not in REFERENCE:
        raise HTTPException(status_code=404)
    return Response(plot_lab_history(test, selected), media_type="image/png")

#uvicorn main:app --reload
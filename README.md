# Traceable LLM Support for Summarizing Diabetes Records and Checking them Against National Guidelines
Project of: Anne, Lærke, Nicky & Stoyan

> **Note:** This is a student research project. All patient data is synthetic.
> The system is not validated for clinical use and must not be used for real patient care.

This is the code base of a 5th semester project with focus on NLP and LLMs. In this project LLMs are used together with RAG to summarize patient health records and check the current problems of the diabetes patients against national guidelines. 

The file structure is:
```text
├── data                    # Synthetic generated patient data
├── data_analysis           # Analysis of patient, dates and text variation
├── db                      # Knowledge base for RAG
├── deployment              # Deployment specific scripts
├── evaluation              # Evaluation of the entire system
├── hyperparameter_tests    # Test of embedder and set threshold based on this
├── system                  # All code needed to locally deployed system
├── .gitignore
├── README.md
└── requirements.txt
```

## System

```text
system/                # All code needed to locally deployed system
├── cfg/                 # Hydra config files
├── clinical_preprocess/ # Ontology normalization
├── data/                # Data available from the website
├── db/                  # Knowledge base: bm25 and dense embedding
├── prompt/              # Collection of prompts for the prompting of LLM
├── static/              # Style and images for website
├── templates/           # HTML templates for the website
├── gemini_llm.py       # Inference script for use of gemini
├── helperfunctions.py  # Loading functions called by the API to collect data for the website
├── inference.py        # Inference script for the local model
├── labs.py             # Loading and processing of labs
├── main.py             # Local host using FastAPI
├── prompts.py          # Restructures and combines prompts for the LLM
├── requirements.txt
└── retriever.py        # Hybrid retriever
```

## Getting started

### Requirements
- Python 3.12
- (GPU / RAM requirements for the local model, if any)

### Installation
```bash
git clone https://github.com/laerkeraaschou/p5.git <repo>
cd <repo>
pip install -r requirements.txt
```

### Configuration
Settings are managed with Hydra in `system/cfg/`.

### Run
```bash
cd system
uvicorn main:app --reload
```
Then open http://localhost:8000
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from matcher import rank_jobs, mean_average_precision_at_k

app = FastAPI(
    title="Resume–Job Matcher",
    description="Embedding-based resume ranking using Sentence Transformers",
    version="1.0.0",
)


# ── Request / Response models ──────────────────────────────────────────────

class Job(BaseModel):
    id: str
    title: str
    description: str
    skills: list[str] = []

class MatchRequest(BaseModel):
    resume: str
    resume_skills: list[str] = []
    jobs: list[Job]
    top_k: int = 5
    include_baseline: bool = False  # also return TF-IDF scores for comparison

class EvalQuery(BaseModel):
    resume: str
    resume_skills: list[str] = []
    jobs: list[Job]
    relevant_job_ids: list[str]

class EvalRequest(BaseModel):
    queries: list[EvalQuery]
    k: int = 3


# ── Endpoints ──────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/match")
def match(req: MatchRequest):
    if not req.jobs:
        raise HTTPException(status_code=400, detail="Provide at least one job.")
    if not req.resume.strip():
        raise HTTPException(status_code=400, detail="Resume text is required.")

    jobs_dicts = [j.model_dump() for j in req.jobs]

    ranked = rank_jobs(req.resume, jobs_dicts, req.resume_skills)
    result = {"ranked_jobs": ranked[: req.top_k], "method": "sentence_transformer"}

    if req.include_baseline:
        baseline = rank_jobs(req.resume, jobs_dicts, req.resume_skills, use_baseline=True)
        result["baseline_ranked_jobs"] = baseline[: req.top_k]

    return result


@app.post("/evaluate")
def evaluate(req: EvalRequest):
    """Compute MAP@K for sentence transformer vs TF-IDF baseline."""
    if not req.queries:
        raise HTTPException(status_code=400, detail="Provide at least one query.")

    queries_dicts = [
        {
            "resume": q.resume,
            "resume_skills": q.resume_skills,
            "jobs": [j.model_dump() for j in q.jobs],
            "relevant_job_ids": q.relevant_job_ids,
        }
        for q in req.queries
    ]

    metrics = mean_average_precision_at_k(queries_dicts, k=req.k)
    return metrics

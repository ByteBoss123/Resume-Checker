---
title: Resume Job Matcher
emoji: 🎯
colorFrom: green
colorTo: teal
sdk: docker
pinned: false
---

# Resume–Job Matcher

A FastAPI service that ranks job postings against a resume. Each job's score blends text similarity between the
resume and the job description (70%) with the share of the job's listed skills that the resume covers (30%).
Packaged for Hugging Face Spaces (the front matter above is the Space config).

## How it ranks

| Ranker | Text similarity | Skill overlap |
|---|---|---|
| Default | `all-MiniLM-L6-v2` sentence embeddings, cosine similarity | 30% weight |
| Baseline (`include_baseline`) | TF-IDF cosine similarity | 30% weight, same as default |

Both rankers use the same skill-overlap term, so comparing them isolates what the embeddings add. (An earlier
version gave the skill term only to the embedding ranker, which made it look better than it was.)

## Endpoints

- `POST /match`: resume text, resume skills and a list of jobs; returns the top-k jobs with the semantic score,
  skill score and matched skills, optionally alongside the TF-IDF ranking.
- `POST /evaluate`: queries with known relevant job ids; returns MAP@k for both rankers.
- `GET /health`

## Evaluation status

`/evaluate` computes MAP@k correctly (unit-tested), but this repo does not include a labeled resume-to-job dataset,
so no accuracy figure is claimed here. `scripts_smoke_test.py` sends one hand-written example to a running server
as a smoke check, not an evaluation.

## Run

```
pip install -r requirements.txt
uvicorn main:app --port 8000      # or: docker build -t matcher . && docker run -p 7860:7860 matcher
python -m pytest -q tests         # 4 offline tests; the embedding model is stubbed
```

"""Offline tests: scoring, ranking and metrics, with the embedding model replaced by a stub."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matcher  # noqa: E402

JOBS = [
    {"id": "nlp", "description": "deploy NLP transformer models with Python and Docker", "skills": ["Python", "NLP", "Docker"]},
    {"id": "web", "description": "build REST APIs in Python with PostgreSQL", "skills": ["Python", "PostgreSQL"]},
    {"id": "acct", "description": "prepare quarterly financial statements and audits", "skills": ["Excel", "GAAP"]},
]
RESUME = "NLP engineer: trained transformer models in Python, deployed with Docker"


def test_skill_overlap_is_case_insensitive_share_of_job_skills():
    assert matcher.skill_overlap_score(["python", "NLP"], ["Python", "NLP", "Docker"]) == pytest.approx(2 / 3)
    assert matcher.skill_overlap_score(["Python"], []) == 0.0


def test_average_precision_at_k():
    assert matcher.average_precision_at_k(["a", "b", "c"], {"a"}, 3) == 1.0
    assert matcher.average_precision_at_k(["b", "a", "c"], {"a"}, 3) == 0.5
    assert matcher.average_precision_at_k(["b", "c", "d"], {"a"}, 3) == 0.0
    assert matcher.average_precision_at_k(["a", "x", "b"], {"a", "b"}, 3) == pytest.approx((1 + 2 / 3) / 2)


def test_tfidf_baseline_ranks_relevant_job_first():
    ranked = matcher.rank_jobs(RESUME, JOBS, ["Python", "NLP", "Docker"], use_baseline=True)
    assert ranked[0]["id"] == "nlp" and ranked[-1]["id"] == "acct"


def test_embedding_ranker_blends_semantic_and_skill_scores(monkeypatch):
    vecs = {RESUME: [1, 0], JOBS[0]["description"]: [1, 0], JOBS[1]["description"]: [0.6, 0.8], JOBS[2]["description"]: [0, 1]}
    monkeypatch.setattr(matcher, "embed", lambda texts: np.array([vecs[t] for t in texts], dtype=float))
    ranked = matcher.rank_jobs(RESUME, JOBS, ["Python", "NLP", "Docker"])
    assert [r["id"] for r in ranked] == ["nlp", "web", "acct"]
    assert ranked[0]["score"] == pytest.approx(0.7 * 1.0 + 0.3 * 1.0)

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

_model = None


def embed(texts: list[str]) -> np.ndarray:
    # Loaded on first use so the scoring and metric functions can be tested without the model download
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model.encode(texts, normalize_embeddings=True)


def skill_overlap_score(resume_skills: list[str], job_skills: list[str]) -> float:
    if not job_skills:
        return 0.0
    resume_set = set(s.lower() for s in resume_skills)
    job_set = set(s.lower() for s in job_skills)
    matched = resume_set & job_set
    return len(matched) / len(job_set)


def tfidf_scores(resume: str, job_texts: list[str]) -> np.ndarray:
    """Baseline TF-IDF ranker for comparison / MAP@3 evaluation."""
    vectorizer = TfidfVectorizer()
    all_texts = [resume] + job_texts
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    resume_vec = tfidf_matrix[0]
    job_vecs = tfidf_matrix[1:]
    scores = cosine_similarity(resume_vec, job_vecs)[0]
    return scores


def rank_jobs(
    resume: str,
    jobs: list[dict],
    resume_skills: list[str],
    use_baseline: bool = False,
) -> list[dict]:
    """
    Rank jobs against a resume.
    use_baseline=True returns TF-IDF ranking for comparison.
    """
    job_texts = [j["description"] for j in jobs]

    if use_baseline:
        # Same 70/30 blend with skill overlap as the embedding ranker, so a comparison isolates
        # the text-similarity method rather than crediting embeddings for the skill signal too
        scores = tfidf_scores(resume, job_texts)
        return sorted(
            [{**j, "score": round(0.7 * float(scores[i]) + 0.3 * skill_overlap_score(resume_skills, j.get("skills", [])), 4),
              "text_score": round(float(scores[i]), 4), "method": "tfidf"} for i, j in enumerate(jobs)],
            key=lambda x: x["score"],
            reverse=True,
        )

    # Semantic embeddings
    resume_emb = embed([resume])
    job_embs = embed(job_texts)
    semantic_scores = cosine_similarity(resume_emb, job_embs)[0]

    results = []
    for i, job in enumerate(jobs):
        skill_score = skill_overlap_score(resume_skills, job.get("skills", []))
        # 70% semantic similarity + 30% structured skill alignment
        final_score = 0.7 * float(semantic_scores[i]) + 0.3 * skill_score
        results.append({
            **job,
            "score": round(final_score, 4),
            "semantic_score": round(float(semantic_scores[i]), 4),
            "skill_score": round(skill_score, 4),
            "matched_skills": list(
                set(s.lower() for s in resume_skills) & set(s.lower() for s in job.get("skills", []))
            ),
            "method": "sentence_transformer",
        })

    return sorted(results, key=lambda x: x["score"], reverse=True)


def average_precision_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int = 3) -> float:
    """Compute Average Precision@K for a single query."""
    hits = 0
    score = 0.0
    for i, job_id in enumerate(ranked_ids[:k]):
        if job_id in relevant_ids:
            hits += 1
            score += hits / (i + 1)
    return score / min(len(relevant_ids), k) if relevant_ids else 0.0


def mean_average_precision_at_k(queries: list[dict], k: int = 3) -> dict:
    """
    Compute MAP@K for both models.
    Each query: { resume, resume_skills, jobs, relevant_job_ids }
    """
    st_aps, tfidf_aps = [], []

    for q in queries:
        relevant = set(q["relevant_job_ids"])

        st_ranked = rank_jobs(q["resume"], q["jobs"], q["resume_skills"])
        st_ids = [j["id"] for j in st_ranked]
        st_aps.append(average_precision_at_k(st_ids, relevant, k))

        tfidf_ranked = rank_jobs(q["resume"], q["jobs"], q["resume_skills"], use_baseline=True)
        tfidf_ids = [j["id"] for j in tfidf_ranked]
        tfidf_aps.append(average_precision_at_k(tfidf_ids, relevant, k))

    map_st = round(float(np.mean(st_aps)), 4)
    map_tfidf = round(float(np.mean(tfidf_aps)), 4)
    improvement = round((map_st - map_tfidf) / map_tfidf * 100, 2) if map_tfidf else 0.0

    return {
        f"MAP@{k}_sentence_transformer": map_st,
        f"MAP@{k}_tfidf_baseline": map_tfidf,
        "improvement_pct": improvement,
        "num_queries": len(queries),
    }

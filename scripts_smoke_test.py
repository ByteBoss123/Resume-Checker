"""
Quick smoke test — run this locally to verify the matcher works
before deploying.

Usage:
    python test_sample.py
"""
import requests, json

BASE = "http://localhost:8000"

payload = {
    "resume": """
        Software engineer with 3 years of experience in machine learning and NLP.
        Built recommendation systems using Python, PyTorch, and Hugging Face Transformers.
        Deployed models via FastAPI and Docker. Strong background in data preprocessing,
        model evaluation, and A/B testing.
    """,
    "resume_skills": ["Python", "PyTorch", "NLP", "FastAPI", "Docker", "Transformers"],
    "top_k": 3,
    "include_baseline": True,
    "jobs": [
        {
            "id": "j1",
            "title": "ML Engineer — NLP Platform",
            "description": "Build and deploy NLP models for our search and recommendation platform. Work with transformers, embeddings, and large-scale inference pipelines.",
            "skills": ["Python", "Transformers", "NLP", "Docker"],
        },
        {
            "id": "j2",
            "title": "Data Scientist — Recommendations",
            "description": "Develop collaborative filtering and content-based recommendation systems. Experience with A/B testing and metrics frameworks required.",
            "skills": ["Python", "Scikit-learn", "A/B Testing", "SQL"],
        },
        {
            "id": "j3",
            "title": "Backend Engineer — Python",
            "description": "Build REST APIs and microservices. Strong Python and FastAPI skills required. No ML experience needed.",
            "skills": ["Python", "FastAPI", "PostgreSQL", "Redis"],
        },
        {
            "id": "j4",
            "title": "Computer Vision Engineer",
            "description": "Work on object detection and image segmentation models using PyTorch and CUDA.",
            "skills": ["Python", "PyTorch", "OpenCV", "CUDA"],
        },
    ],
}

print("── /health ──────────────────────────────")
r = requests.get(f"{BASE}/health")
print(r.json())

print("\n── /match ───────────────────────────────")
r = requests.post(f"{BASE}/match", json=payload)
data = r.json()
for rank, job in enumerate(data["ranked_jobs"], 1):
    print(f"#{rank} {job['title']}")
    print(f"   score={job['score']}  semantic={job['semantic_score']}  skill={job['skill_score']}")
    print(f"   matched skills: {job['matched_skills']}")

print("\n── /match baseline comparison ───────────")
for rank, job in enumerate(data["baseline_ranked_jobs"], 1):
    print(f"#{rank} {job['title']}  tfidf={job['score']}")

print("\n── /evaluate (MAP@3) ────────────────────")
eval_payload = {
    "queries": [
        {
            "resume": payload["resume"],
            "resume_skills": payload["resume_skills"],
            "jobs": payload["jobs"],
            "relevant_job_ids": ["j1", "j2"],  # ground truth
        }
    ],
    "k": 3,
}
r = requests.post(f"{BASE}/evaluate", json=eval_payload)
print(json.dumps(r.json(), indent=2))

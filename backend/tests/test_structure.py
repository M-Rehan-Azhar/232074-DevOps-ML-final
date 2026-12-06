"""Smoke test that needs no model: the deliverable files exist."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_project_files_exist():
    for rel in ["backend/app.py", "backend/Dockerfile", "backend/.dockerignore",
                "frontend/package.json", "frontend/Dockerfile", "frontend/nginx.conf",
                "frontend/.dockerignore", "compose.yaml", ".github/workflows/ci.yml",
                "README.md", ".gitignore"]:
        assert (ROOT / rel).exists(), rel


def test_model_artifacts_are_pickle_free():
    models = ROOT / "backend/models"
    assert (models / "model_card.json").exists()
    assert not list(models.glob("*.pkl")) and not list(models.glob("*.joblib"))

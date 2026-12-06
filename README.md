# Social Media Virality Studio -- Reach-Adjusted Virality (RAV)

**Muhammad Rehan Azhar · 232074 · DevOps Lab 13 (Full-stack + Docker + GitHub Actions) and research project**

Static demo on GitHub Pages: https://m-rehan-azhar.github.io/232074-DevOps-ML-final/

An Angular 22 + Flask 3.1 application that serves two calibrated CatBoost models,
packaged with Docker and Docker Compose and checked on every push by GitHub Actions
(lint → tests → ML quality gate → Docker build → container smoke test).

The research behind it is an audit of a popular way of framing "virality prediction":

| Finding | Evidence (held-out test data) |
|---|---|
| The original "viral" label is a **reach** label | Full 19-feature CatBoost ROC-AUC **0.874** vs **followers-only 0.874** (ΔAUC +0.0001, 95 % CI −0.0002 … +0.0004) |
| The label is biased by **when engagement was measured** | 45 % of posts measured 0–6 h after posting are "viral" vs 17 % at 36–48 h |
| Balanced class weights give **miscalibrated** probabilities | ECE 0.155 → **0.009** (reach) and 0.256 → **0.005** (RAV) after isotonic calibration |
| A what-if posting planner suffers the **optimizer's curse** | Predicted gain from "favourable" settings +5.2 pts, realised −0.8 pts (95 % CI −5.0 … +3.7) |

So the app predicts two things and is honest about both:

* **Raw reach** — top 25 % of `viral_coefficient` across all posts (mostly audience size).
* **Breakout / Reach-Adjusted Virality (RAV)** — beats 75 % of *comparable* posts: same
  platform, same follower decile, same measurement window (300 strata, fitted on training data only).

The posting planner is **evidence-gated**: it only recommends changing a lever (hour, day,
media type, hashtags) whose effect is statistically supported (χ², Bonferroni). In this
dataset none is, so it recommends no change and shows why.

![Prediction view](docs/evidence/ui_prediction.png)

---

## Architecture

![Architecture](research/figures/fig1_architecture.png)

| Service | Image | Port (host:container) | Role |
|---|---|---|---|
| `frontend` | `node:24-alpine` build → `nginx:1.29-alpine` | `4200:80` | Serves the compiled Angular app, proxies `/api/*` to `backend:5000` |
| `backend` | `python:3.12-slim` | `5000:5000` | gunicorn + Flask API, loads pickle-free `.cbm` models + `model_card.json` |

The browser only talks to `localhost:4200`; nginx forwards `/api` inside the Compose
network, so the Docker service name `backend` never has to be resolved by the browser and
no CORS is needed. (Flask-CORS still allows `http://localhost:4200` for the manual's
direct-call style.) The frontend waits for the backend's **health check**
(`depends_on: condition: service_healthy`), not just for the container to start.

### API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` (and `/health`) | liveness, model version |
| GET | `/api/schema` | 17 inputs, allowed categories and ranges |
| GET | `/api/model-card` | test metrics, baselines, data-quality notes |
| POST | `/api/predict` | 17 inputs → reach + RAV probabilities, audience percentile, SHAP explanation |
| POST | `/api/plan` | 17 inputs → evidence-gated posting plan + lever evidence |

Validation rejects missing/extra fields (including the target and any engagement column),
unknown categories, out-of-range numbers and an `is_weekend` that contradicts `day_of_week`.

---

## Run it

### Option A — Docker Compose (recommended)

```powershell
cd E:\DevOps\232074-DevOps-ML-final
docker compose up --build          # first build takes a few minutes
# UI  http://localhost:4200        API http://localhost:5000/api/health
docker compose ps                  # both services "Up (healthy)"
docker compose down
```

### Option B — Local development (three terminals)

Requirements: Python 3.12, Node.js 24 LTS (Angular CLI 22 needs `^22.22.3 || ^24.15.0`), Git.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1    # venv + pip + npm ci + tests
powershell -ExecutionPolicy Bypass -File scripts\run-dev.ps1  # opens Flask and Angular windows
```

or by hand:

```powershell
.\.venv\Scripts\Activate.ps1
python backend\app.py                                   # terminal 1 -> 127.0.0.1:5000
cd frontend; npx ng serve --proxy-config proxy.conf.json # terminal 2 -> localhost:4200
python -m pytest -v backend\tests                       # terminal 3
```

### Tests

```powershell
python -m pytest -v backend\tests     # 17 tests: API, features, ML quality gate
ruff check backend ml
cd frontend; npx ng test --watch=false; npx ng build
```

`backend/tests/test_model_quality.py` is the **ML quality gate**: it scores a frozen
3,000-row slice of the user-disjoint test split and fails CI if ROC-AUC drops more than
0.03 below the model card, if ECE exceeds 0.05, or if the RAV head stops beating a
followers-only baseline.

---

## Reproduce the research

Put `multi_platform_social_sentiment_evolution.csv` (150,000 × 31, SHA-256 starts
`988872342fa34204`) in `data/`, then:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1
```

| Script | Output |
|---|---|
| `ml/experiments.py` | E1 replication, E2 reach-confound ablations + bootstrap, E3 split protocols, E4 exposure bias, E5 RAV learnability, E6 calibration → `research/results/experiments.json` |
| `ml/train.py` | production models, model card, CI evaluation slice, sample payload, `frontend/src/app/feature-schema.ts` |
| `ml/planner_audit.py` | E7 optimizer's-curse audit → `research/results/planner_audit.json` |
| `ml/figures.py` | `research/figures/*.png` |
| `ml/export_demo.py` | pre-computed API responses for the GitHub Pages demo (`frontend/public/demo/*.json`) |

Fixes relative to the original notebook (`notebooks/social_media_virality_final.ipynb`, kept for provenance):

1. user-disjoint split (19 % of random-split test rows came from users also in training);
2. target quantile fitted on training rows only;
3. early stopping on an inner training slice, so validation is clean for calibration and threshold;
4. isotonic calibration + threshold chosen on calibrated validation scores;
5. impossible negative sentiment probabilities (7.5 % of rows) clipped and renormalised;
6. `is_weekend` derived from `day_of_week` instead of trusted as input;
7. pickle-free artifacts (`.cbm` + JSON) — loading a model never executes code.

---

## CI/CD

![CI pipeline](research/figures/fig6_ci_pipeline.png)

`.github/workflows/ci.yml` runs on push / pull request to `main`:

| Job | What it does |
|---|---|
| backend | Python 3.12, `ruff check`, `pytest` (API, features, ML quality gate) |
| frontend | Node 24, `npm ci`, Vitest unit tests, production `ng build` |
| docker | `docker compose build`, `up --wait` on health checks, curl smoke tests through nginx, logs on failure, `down` |

`.github/workflows/pages.yml` publishes the Angular app to **GitHub Pages** on every push to
`main`: https://m-rehan-azhar.github.io/232074-DevOps-ML-final/

GitHub Pages hosts static files only, so the Pages site runs in **static demo mode**: it shows
the model card and real, pre-computed results for the sample post (press **Load sample**), and
explains that live predictions on any input need the Docker Compose stack. One-time setup:
*Settings → Pages → Build and deployment → Source: GitHub Actions*.

What CI does **not** do: push images to a registry, deploy the backend to a server, or prove the model
is useful in the real world. A green check means the code is lint-clean, the tests pass,
the shipped model meets its own model card on held-out data, and both images build and
answer HTTP requests.

## Repository layout

```
232074-DevOps-ML-final/
├── .github/workflows/ci.yml
├── compose.yaml
├── backend/      app.py, virality_model.py, Dockerfile, .dockerignore, requirements*.txt,
│                 models/ (*.cbm, model_card.json), tests/ (+ fixtures/eval_sample.csv)
├── frontend/     Angular 22 app, Dockerfile (multi-stage), nginx.conf, .dockerignore
├── ml/           common.py, train.py, experiments.py, planner_audit.py, figures.py
├── research/     results/*.json, figures/*.png
├── docs/         LAB13_REPORT.md, troubleshooting.md, evidence/
├── scripts/      setup.ps1, run-dev.ps1, reproduce.ps1
├── data/         sample_inputs.csv (full CSV is git-ignored)
└── notebooks/    original notebook (superseded by ml/)
```

## Limitations

* One public, likely synthetic dataset; results may not transfer to real platform data.
* The RAV head is weak (ROC-AUC 0.600) — honestly so: once reach is removed, little
  pre-publication signal is left in this data.
* Flask/gunicorn run without authentication or TLS; this is a local research prototype,
  not a hardened public service.

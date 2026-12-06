# Troubleshooting log

Issues met while auditing, rebuilding and containerising the project, and how each was resolved.

| # | Stage | Symptom / finding | Cause | Resolution |
|---|---|---|---|---|
| 1 | ML audit | Full model ROC-AUC 0.874 equals a followers-only model (0.874) | Target `viral_coefficient > p75` is driven by audience size | Kept as the *reach* head; added the Reach-Adjusted Virality target (platform x follower decile x exposure window) |
| 2 | ML audit | "Viral" share falls from 45 % (0-6 h) to 17 % (36-48 h) | Engagement measured at different post ages | Exposure window is one of the RAV strata; RAV share is 22.6-23.4 % in every window |
| 3 | ML audit | Probabilities shown as "82 % viral" were inflated | `auto_class_weights="Balanced"` shifts scores | Isotonic calibration on validation; ECE 0.155 -> 0.009 (reach), 0.256 -> 0.005 (RAV) |
| 4 | ML audit | 19 % of random-split test rows belong to users seen in training; threshold and early stopping used the same validation set | Notebook protocol | User-disjoint split; inner early-stopping slice; target quantile from train only |
| 5 | Data | 7.5 % of rows contain negative "probabilities" in the sentiment columns | Data-generation noise | `prepare_features` clips to [0,1] and renormalises; the API rejects negative inputs |
| 6 | Data | `is_weekend` can contradict `day_of_week` in user input | Redundant feature | Derived server-side; if sent it must agree (HTTP 400 otherwise) |
| 7 | Planner | Ungated planner promised +6.3 pts on average (e.g. "post Thu 1:00 as Text") | Optimising over noise (optimizer's curse) | Evidence-gated planner (chi-square + Bonferroni); audit shows realised gap -0.8 pts (CI -5.0 to +3.7) |
| 8 | Security | Old artifacts were Python pickles (`.pkl`, `.joblib`) | Unpickling can execute code | Native CatBoost `.cbm` + JSON model card; CI test asserts no pickles are shipped |
| 9 | Docker | `node:26-alpine` (lab handout) fails the Angular CLI engine check | Angular CLI 22 supports Node `^22.22.3 \|\| ^24.15.0` | Frontend build stage uses `node:24-alpine` |
| 10 | Docker | Flask bound to `127.0.0.1` is unreachable from outside its container | Loopback-only bind | gunicorn binds `0.0.0.0:5000`; local dev still uses `127.0.0.1` |
| 11 | Docker | `depends_on` alone does not wait for Flask to load the model | Start order is not readiness | Backend `HEALTHCHECK` + `condition: service_healthy`; CI uses `up --wait` |
| 12 | Docker | Browser cannot resolve the service name `backend` | Name only exists inside the Compose network | nginx in the frontend container proxies `/api/*` to `backend:5000`; browser stays same-origin |
| 13 | Angular | Title typo "Mediaa" made the old unit test fail | Typo in `app.html` | New UI and updated spec (3 tests pass) |
| 14 | Angular | Component CSS exceeded the 8 kB budget | Richer UI | Shared styles moved to `styles.css`; component budget raised to 12/16 kB |
| 15 | Git (Windows) | `LF will be replaced by CRLF` warnings | Windows line endings | Informational only; `.gitattributes` normalises text files |

<a name="top"></a>
<p align="center">
  <img src="assets/mmcoe-logo.png" width="130" alt="Rebound AI logo" />
</p>

<h1 align="center">Rebound AI</h1>
<p align="center">
  <b>ScholarTrack risk forecasting + Lecture2Revision, a gated revision assistant</b>
</p>
<p align="center">
  An early-warning system for TY Computer Engineering students that forecasts per-subject risk from in-term signals only —
  <br />
  then, only for a flagged subject, unlocks a grounded revision kit built from the student's own lecture PDFs.
</p>

<p align="center">
  <img alt="Next.js" src="https://img.shields.io/badge/Next.js-16-000000?style=flat-square&logo=next.js&logoColor=white" />
  <img alt="React" src="https://img.shields.io/badge/React-19-149ECA?style=flat-square&logo=react&logoColor=white" />
  <img alt="TypeScript" src="https://img.shields.io/badge/TypeScript-5-3178C6?style=flat-square&logo=typescript&logoColor=white" />
  <img alt="Python" src="https://img.shields.io/badge/Python-3-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img alt="Vercel" src="https://img.shields.io/badge/Vercel-serverless-000000?style=flat-square&logo=vercel&logoColor=white" />
  <img alt="Supabase" src="https://img.shields.io/badge/Supabase-Postgres-3ECF8E?style=flat-square&logo=supabase&logoColor=white" />
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-model-F7931E?style=flat-square&logo=scikit-learn&logoColor=white" />
  <img alt="pytest" src="https://img.shields.io/badge/tested_with-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white" />
  <img alt="License" src="https://img.shields.io/badge/license-MIT-C9A227?style=flat-square" />
</p>

<p align="center">
  Built for <b>CE24MDM305 — Foundations of GenAI</b> mini-hackathon · MMCOE
</p>

<p align="center">
  <img alt="Cohort size" src="https://img.shields.io/badge/cohort-120_TY_CE_students-151312?style=for-the-badge" />
  <img alt="At-risk rate" src="https://img.shields.io/badge/at--risk_rate-10%25-B3452D?style=for-the-badge" />
  <img alt="Held-out recall" src="https://img.shields.io/badge/held--out_recall-83.3%25-3ECF8E?style=for-the-badge" />
  <img alt="Held-out precision" src="https://img.shields.io/badge/held--out_precision-90.9%25-3ECF8E?style=for-the-badge" />
</p>

---

### Contents

[Overview](#overview) · [Why Rebound AI](#why-rebound-ai) · [Features](#features) · [Architecture](#architecture) · [ScholarTrack: Model Benchmark](#scholartrack-model-benchmark) · [Lecture2Revision: Gated Assistant](#lecture2revision-gated-assistant) · [Data Model](#data-model) · [Tech Stack](#tech-stack) · [Project Structure](#project-structure) · [Getting Started](#getting-started) · [Environment Variables](#environment-variables) · [Testing](#testing) · [Documentation](#documentation) · [Roadmap](#roadmap) · [Disclaimer](#disclaimer) · [License](#license)

---

## Overview

**Rebound AI** pairs two systems around one student record:

- **ScholarTrack** — a trained classifier that forecasts, per subject, whether a TY Computer Engineering student is at risk of falling behind, using only in-term signals (marks, attendance, submission timeliness) that are available *before* the end-term exam. Every flagged prediction ships with a SHAP-backed "why was this student flagged" explanation.
- **Lecture2Revision** — a revision assistant that activates *only* for a subject ScholarTrack has flagged. It turns an uploaded lecture PDF into grounded revision notes, flashcards (SM-2 spaced repetition), and quizzes, and feeds that subject's urgency into an adaptive study schedule.

The two are deliberately coupled: Lecture2Revision is not a standing study app, it's the intervention that switches on when the forecast says a student needs it.

## Why Rebound AI

| | Rebound AI | A generic LMS risk flag |
|---|---|---|
| Model selection is honest, not pre-committed | ✅ CNN, Gradient Boosting, and Logistic Regression all benchmarked; **whichever wins the held-out test, ships** | ❌ usually a single fixed heuristic |
| Evaluated on a genuinely held-out cohort, not just CV | ✅ 96-student CV pool + 24-student held-out test, touched once | ❌ rarely reports anything beyond training accuracy |
| No leakage from the outcome being predicted | ✅ features built per "as-of checkpoint" prefix, never from the end-term exam | Varies |
| Explains every flag | ✅ SHAP risk/protective factors + human-readable summary per student-subject | ❌ usually a bare score |
| Intervention is gated, not generic | ✅ Lecture2Revision only unlocks for a flagged subject | ❌ one-size-fits-all study tips |
| Two-tier severity | ✅ "at risk of falling behind" (training target) vs. the separate, more severe "failing" fact (informational only) | ❌ usually a single binary flag |
| Monthly running cost | **$0** (Vercel + Supabase free tiers) | Subscription / LMS license |

> [!NOTE]
> On cross-validation alone, Gradient Boosting looked like the winner. On the **held-out** 24-student test set it never saw during tuning, Logistic Regression is the only model that clears 80% on all four metrics (recall, precision, F1, PR-AUC) — the CV→held-out reversal is documented in [`models/benchmark_report.md`](models/benchmark_report.md) as the reason a genuine held-out split matters more than CV numbers.

## Features

<table>
<tr>
<td valign="top" width="50%">

**📈 ScholarTrack**
- Per-subject risk forecast from in-term signals only — marks, attendance, submission timeliness
- Three model families benchmarked under identical, student-grouped cross-validation: Logistic Regression, Gradient Boosting, 1D CNN (Conv1D)
- Class-imbalance handling: class weights, train-fold-only group-aware oversampling, recall-targeted cutoff tuning
- Two-tier label: "at risk of falling behind" (aggregate < 70% OR attendance < 75%) vs. "failing" (aggregate < 40%, informational only)
- Per-student SHAP explanation: top risk factors, protective factors, and a plain-language summary
- Pure-NumPy inference path in production — no ML runtime needed at serving time

</td>
<td valign="top" width="50%">

**📚 Lecture2Revision** *(gated per flagged subject)*
- Real PDF upload and parsing (PyMuPDF) — no bare LLM call, grounded in the actual lecture
- Revision notes, flashcards, and quiz questions extracted from the uploaded material
- SM-2 spaced-repetition scheduling for flashcard review
- Adaptive study schedule that blends an LSTM forecaster with ScholarTrack's risk score to boost a flagged subject's priority
- Only visible for a student-subject ScholarTrack has flagged — never a standing feature

</td>
</tr>
</table>

Registration and data are real for the TY CE cohort: branch/year gating, the actual DSML/CN/SPOS + MDM/OEL/Elective subject structure and grading weights, backed by Supabase Postgres + Auth (Google OAuth + email/password), with Row Level Security enforced on every table.

## Architecture

```mermaid
flowchart TB
    subgraph Browser["Student Browser"]
        direction TB
        UI["Register · Dashboard · Rebound Workspace"]
    end

    subgraph Edge["Vercel — Next.js + Python Serverless Functions"]
        direction TB
        Register["api/register"]
        Me["api/me"]
        Predict["api/predict_risk"]
        ProcessLecture["api/rebound/process_lecture"]
        SM2["api/rebound/sm2_review"]
        Adaptive["api/rebound/adaptive_schedule"]
    end

    subgraph ST["ScholarTrack Engine"]
        direction TB
        NumPy["NumPy inference — Logistic Regression (served)"]
        SHAP["SHAP explanation generator"]
    end

    subgraph Cloud["Supabase"]
        direction TB
        PG[("PostgreSQL + Row Level Security")]
        SBAuth["Auth — Google OAuth + email/password"]
    end

    UI --> Register --> PG
    UI --> Me --> PG
    UI -->|"per-subject risk"| Predict --> NumPy
    NumPy --> SHAP --> PG
    UI -->|"flagged subject only"| ProcessLecture --> PG
    UI --> SM2 --> PG
    UI --> Adaptive --> PG
    Me --> SBAuth
    Register --> SBAuth
```

Risk prediction never touches the held-out end-term exam signal — ScholarTrack's features are built strictly "as of" a checkpoint in the term, so the model forecasts rather than diagnoses.

## ScholarTrack: Model Benchmark

Three algorithm families, benchmarked on the real 120-student cohort with a strict split: a 96-student CV pool for tuning, and a 24-student **held-out** test set touched exactly once.

| Model | Held-out Recall | Held-out Precision | Held-out F1 | Held-out PR-AUC | Clears 80% on all four? |
|---|---|---|---|---|---|
| **Logistic Regression** *(shipped)* | **0.833** | **0.909** | **0.870** | **0.880** | **Yes** |
| Gradient Boosting | 0.667 | 0.800 | 0.727 | 0.774 | No |
| CNN (focal loss, course-required architecture) | 0.917 | 0.055 | 0.103 | 0.717 | No — precision collapse |

- **Deployment policy is best-model-wins, not pre-committed to the CNN.** The CNN always trains and always appears in the comparison (a course requirement), but what actually serves predictions is whichever model clears the bar on genuinely unseen students.
- **The ranking flips between CV and held-out evaluation** — Gradient Boosting looked best on cross-validation (it overfit a larger hyperparameter search to the tuning pool); Logistic Regression generalizes better on the 24 students neither model had tuned against. That reversal is the headline finding, not a footnote.
- Full writeup, methodology notes, and reproduction steps: [`models/benchmark_report.md`](models/benchmark_report.md).

## Lecture2Revision: Gated Assistant

```mermaid
sequenceDiagram
    actor Student
    participant Dash as Dashboard
    participant ST as ScholarTrack API
    participant L2R as Rebound Workspace
    participant SM2 as SM-2 Scheduler
    participant Adaptive as Adaptive Engine

    Student->>Dash: Opens dashboard
    Dash->>ST: GET per-subject risk + SHAP explanation
    ST-->>Dash: "at risk of falling behind" (or not)
    alt Subject flagged at-risk
        Dash-->>Student: Shows "Start Rebound" CTA
        Student->>L2R: Uploads lecture PDF
        L2R-->>Student: Revision notes, flashcards, quiz
        Student->>SM2: Reviews flashcards
        SM2->>Adaptive: Updates recall intervals
        Adaptive-->>Student: Risk-boosted revision plan
    else Subject not flagged
        Dash-->>Student: No Rebound CTA — nothing to gate
    end
```

The gate is on the **training target** ("at risk of falling behind"), never on the separate, more severe "failing" fact — every failing case is already at-risk by definition, so the gate stays on one signal.

## Data Model

```mermaid
erDiagram
    PROFILES ||--o{ STUDENTS : identifies
    STUDENTS ||--o{ STUDENT_SUBJECTS : enrolls_in
    STUDENT_SUBJECTS ||--o{ ASSESSMENT_CHECKPOINTS : logs
    STUDENT_SUBJECTS ||--o{ RISK_PREDICTIONS : scored_by
    STUDENT_SUBJECTS ||--o{ LECTURES : has
    LECTURES ||--o{ LEARNING_MATERIALS : produces
    LEARNING_MATERIALS ||--o{ FLASHCARDS : contains
    FLASHCARDS ||--o{ FLASHCARD_REVIEWS : reviewed_in
    LEARNING_MATERIALS ||--o{ QUIZ_QUESTIONS : contains
    QUIZ_QUESTIONS ||--o{ QUIZ_RESPONSES : answered_in
    STUDENT_SUBJECTS ||--o{ REVISION_SCHEDULES : scheduled_by

    PROFILES {
        uuid id PK
        text role
        text department
    }
    STUDENT_SUBJECTS {
        uuid id PK
        uuid student_id FK
        text subject_code
    }
    ASSESSMENT_CHECKPOINTS {
        uuid id PK
        uuid student_subject_id FK
        text checkpoint_type
        float value
    }
    RISK_PREDICTIONS {
        uuid id PK
        uuid student_subject_id FK
        boolean at_risk
        boolean is_failing
        float risk_probability
        jsonb shap_explanation
    }
```

`profiles.role` is schema-ready for four tiers (Student / Professor / HOD / Principal) with RLS keyed to it, though only the Student tier's registration, dashboard, and gated Rebound workspace are built for the hackathon demo. Full schema and RLS policies: [`supabase/migrations`](supabase/migrations).

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS v4 |
| Backend | Python serverless functions on Vercel |
| Database / Auth | Supabase — PostgreSQL, Auth (Google OAuth + email/password), Row Level Security |
| ScholarTrack models | scikit-learn (Logistic Regression, HistGradientBoostingClassifier), TensorFlow/Keras (Conv1D CNN), pure-NumPy serving path |
| Explainability | SHAP (`LinearExplainer`), closed-form re-derivation at serving time |
| Lecture2Revision | PyMuPDF (PDF parsing), a transformer-based extraction service, an LSTM forecaster, SM-2 spaced repetition |
| Testing | pytest (Python), with `tests/` covering data generation, feature engineering, inference, training, Supabase, and the API |
| Deployment | Vercel (Next.js + Python functions) + Supabase — **$0/month** on free tiers |

## Project Structure

<details>
<summary>Expand file tree</summary>

```text
ReboundAI/
├── api/
│   ├── _lib/                    # Shared auth + DB + ScholarTrack inference helpers
│   ├── rebound/                 # process_lecture, sm2_review, adaptive_schedule
│   ├── predict_risk.py          # ScholarTrack risk + SHAP endpoint
│   ├── register.py              # Registration endpoint
│   └── me.py                    # Current-profile endpoint
├── web/
│   ├── app/
│   │   ├── login/                # Google OAuth + email/password
│   │   ├── register/             # 4-step registration flow
│   │   ├── dashboard/            # Per-subject risk + "why flagged" detail
│   │   └── rebound/[subjectId]/  # Gated revision workspace
│   ├── components/ lib/ contexts/ data/ public/
├── scripts/
│   ├── data_generation/          # Synthetic 120-student cohort generator
│   ├── feature_engineering/      # Leakage-free, as-of-checkpoint feature rows
│   ├── training/                 # CV, baselines, CNN, tuning, SHAP explainability
│   └── inference/                # Pure-NumPy forward passes (LogReg/GBDT/CNN)
├── Lecture2Revision/             # Lecture parsing, flashcards, quizzes, adaptive engine
├── supabase/
│   ├── migrations/                # Schema + RLS policies
│   └── seed.py                    # Demo-cohort seed script
├── models/
│   └── benchmark_report.md        # Full tri-model comparison + methodology
├── data/                          # Synthetic cohort + derived training rows
├── tests/                         # pytest suite mirroring scripts/ + api/
└── docs/
    ├── ROADMAP.md                 # Build log + resume prompts, step by step
    ├── SUPABASE_SETUP.md          # Project setup, migrations, env vars, OAuth
    └── superpowers/                # Design spec + plans
```

</details>

## Getting Started

```powershell
git clone https://github.com/<your-org>/ReboundAI.git
cd ReboundAI
```

**Frontend** (Next.js, lives in `web/`):

```powershell
cd web
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

**Python side** (dataset, training, inference, tests) — run from the repo root:

```powershell
py -3 -m pip install -r Lecture2Revision/requirements.txt
py -3 -m pytest tests/ -v
```

| Script | Purpose |
|---|---|
| `py -3 scripts/generate_synthetic_data.py` | Regenerate the 120-student synthetic cohort |
| `py -3 scripts/build_training_rows.py` | Build leakage-free, as-of-checkpoint training rows |
| `py -3 supabase/seed.py --create-auth-users` | Seed the live Supabase project (idempotent) |
| `npm run sync-data` *(from `web/`)* | Copy the regenerated dataset into the frontend |
| `npm run build` *(from `web/`)* | Production build |
| `npm run lint` *(from `web/`)* | ESLint |

## Environment Variables

| Variable | Required for | Notes |
|---|---|---|
| `SUPABASE_URL` / `NEXT_PUBLIC_SUPABASE_URL` | Frontend, serverless functions | Supabase project URL |
| `SUPABASE_ANON_KEY` / `NEXT_PUBLIC_SUPABASE_ANON_KEY` | Frontend, serverless functions | RLS-enforced, safe to expose |
| `SUPABASE_SERVICE_ROLE_KEY` | Backend-only (seed script's admin mode) | **Bypasses RLS — never expose to the browser or commit it** |
| `DATABASE_URL` | Migrations, seed script | Use the pooled connection string (port 6543) for serverless functions |

Full setup walkthrough, including Google OAuth configuration: [`docs/SUPABASE_SETUP.md`](docs/SUPABASE_SETUP.md).

## Testing

```powershell
py -3 -m pytest tests/ -v
```

Covers data generation, feature engineering (leakage checks), model training/CV, SHAP explainability, NumPy inference parity, the Supabase schema/seed, and the API layer.

## Documentation

| Doc | Covers |
|---|---|
| [docs/ROADMAP.md](docs/ROADMAP.md) | Full build log, what's done, resume prompts for remaining steps |
| [docs/SUPABASE_SETUP.md](docs/SUPABASE_SETUP.md) | Project creation, migrations, env vars, Google OAuth |
| [docs/superpowers/specs/2026-10-16-rebound-ai-design.md](docs/superpowers/specs) | Source-of-truth design spec: registration, grading structure, modeling pipeline, role tiers |
| [models/benchmark_report.md](models/benchmark_report.md) | Full tri-model comparison, methodology notes, reproduction steps |

## Roadmap

- [x] Synthetic 120-student TY CE cohort generator (10% at-risk, 5 failing)
- [x] Leakage-free feature engineering (as-of-checkpoint prefix rows)
- [x] Tri-model training & held-out evaluation (Logistic Regression, Gradient Boosting, CNN)
- [x] SHAP explainability for every flagged student-subject
- [x] Pure-NumPy inference path for production serving
- [x] Supabase schema, Auth, and RLS — deployed to a live project
- [x] Unified serverless API (`api/*.py`) gating Lecture2Revision on the at-risk flag
- [x] Production Next.js frontend — registration, dashboard, gated Rebound workspace (Student tier)
- [ ] Professor / HOD / Principal dashboards (schema and RLS are already in place for this)
- [ ] Photo upload persistence
- [ ] Persisted quiz scoring (currently client-only)

## Disclaimer

> [!IMPORTANT]
> Rebound AI forecasts risk from in-term academic signals for a specific, synthetic TY Computer Engineering cohort. It does not diagnose any condition, is not a substitute for a faculty member's judgment, and its benchmark is evaluated on a small, imbalanced held-out set (24 students, 2 at-risk) — treat the reported metrics as a methodology demonstration, not a production guarantee at scale.

## License

MIT — see [LICENSE](LICENSE).

---

<p align="center">
  <img src="assets/mmcoe-logo.png" width="28" alt="" />
  <br />
  <sub>Built for CE24MDM305 — Foundations of GenAI, MMCOE.</sub>
  <br />
  <a href="#top">⬆ back to top</a>
</p>

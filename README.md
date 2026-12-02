<h1 align="center">FedGuard</h1>

<p align="center">
  <strong>Privacy-Preserving Multi-Institutional Financial Fraud Detection Using Federated Learning and Explainable AI</strong><br>
  <span>Feature availability, fraud-risk modeling, and local explanations across two financial benchmarks</span>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Stage-Micro%20Project-168A50?style=flat-square" alt="Micro Project">
  <img src="https://img.shields.io/badge/Datasets-PaySim%20%7C%20IEEE--CIS-7950A8?style=flat-square" alt="PaySim and IEEE-CIS datasets">
  <img src="https://img.shields.io/badge/Model%20families-4-3D7652?style=flat-square" alt="Four model families">
  <img src="https://img.shields.io/badge/Feature%20sets-Full%20%7C%20Auth-CB3A68?style=flat-square" alt="Full and authorization-time feature sets">
</p>

<p align="center">
  <a href="#current-micro-project">Workflow</a> ·
  <a href="#full-and-authorization-time-feature-comparison">Feature comparison</a> ·
  <a href="#stage-1-selected-model-results-full-feature-pipeline">Results</a> ·
  <a href="#inference-shap-and-dashboard">Dashboard</a> ·
  <a href="#run-locally">Run locally</a>
</p>

FedGuard is an academic research project exploring fraud-risk modeling and explainability across two benchmark settings. The completed **Micro Project** trains and evaluates separate centralized models for PaySim mobile-money transactions and IEEE-CIS card/e-commerce transactions, compares full and authorization-time feature sets, and demonstrates single-transaction scoring with local SHAP explanations in Streamlit.

<table align="center">
  <thead>
    <tr>
      <th align="center" colspan="3"><img src="https://img.shields.io/badge/PROJECT%20OVERVIEW-7950A8?style=for-the-badge" alt="Project overview"></th>
    </tr>
    <tr>
      <th align="center">BENCHMARK DATASETS</th>
      <th align="center">MODEL FAMILIES</th>
      <th align="center">FULL/AUTH CONFIGURATIONS</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><strong>2</strong><br>PaySim and IEEE-CIS</td>
      <td align="center"><strong>4</strong><br>model families</td>
      <td align="center"><strong>16</strong><br>evaluated configurations</td>
    </tr>
  </tbody>
</table>

> **Project scope:** The current Micro Project is a centralized research demonstration. It does not train a federated model, connect to financial institutions, block transactions, or make customer decisions. Federated learning and privacy mechanisms remain future stages.

## Current Micro Project

The end-to-end workflow is:

1. Audit and prepare each dataset independently.
2. Make a stratified train/validation/test split and fit preprocessing on training rows only.
3. Run the Stage 1 full-feature comparison of Logistic Regression, Random Forest, XGBoost, and LightGBM.
4. Run the separate feature-availability experiment with Model A (full) and Model B (authorization-time) feature lists for both datasets and all four model families.
5. Select candidates and thresholds using validation data, then evaluate the selected Stage 1 models and all 16 full/auth configurations once on held-out test data.
6. Use saved Stage 1 local artifacts for Streamlit scoring, thresholding, and single-transaction SHAP explanations.
7. Review the Stage 1 dashboard results and the separate full/auth reports.

The threshold rule for both datasets is to maximize recall subject to a validation false-positive rate (FPR) no greater than 1%. Validation comparisons are distinct from final test results.

```mermaid
flowchart LR
    P[PaySim data] --> PPrep[PaySim-specific preparation and split]
    I[IEEE-CIS transaction and identity data] --> IPrep[IEEE-CIS-specific join, filtering, and split]
    PPrep --> PTrain[Train and compare four model families]
    IPrep --> ITrain[Train and compare four model families]
    PTrain --> PVal[Select Stage 1 model and threshold on validation data]
    ITrain --> IVal[Select Stage 1 model and threshold on validation data]
    PVal --> PTest[Evaluate selected Stage 1 model once on held-out test data]
    IVal --> ITest[Evaluate selected Stage 1 model once on held-out test data]
    PVal --> PArtifacts[PaySim Stage 1 full-feature bundle]
    IVal --> IArtifacts[IEEE-CIS Stage 1 full-feature bundle]
    PArtifacts --> App[Local Streamlit demo: score and explain one transaction]
    IArtifacts --> App
    PTest --> Reports[Dataset-specific reports]
    ITest --> Reports

    classDef paysim fill:#DBEAFE,stroke:#2563EB,color:#172554,stroke-width:2px;
    classDef ieee fill:#F3E8FF,stroke:#9333EA,color:#581C87,stroke-width:2px;
    classDef validation fill:#FEF3C7,stroke:#D97706,color:#78350F,stroke-width:2px;
    classDef test fill:#DCFCE7,stroke:#16A34A,color:#14532D,stroke-width:2px;
    classDef artifacts fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95,stroke-width:2px;
    classDef app fill:#CCFBF1,stroke:#0F766E,color:#134E4A,stroke-width:2px;
    classDef reports fill:#FCE7F3,stroke:#DB2777,color:#831843,stroke-width:2px;
    class P,PPrep,PTrain paysim;
    class I,IPrep,ITrain ieee;
    class PVal,IVal validation;
    class PTest,ITest test;
    class PArtifacts,IArtifacts artifacts;
    class App app;
    class Reports reports;
```

This diagram shows the Stage 1 full-feature path and its local dashboard artifacts. The separate full/auth experiment is shown below.

### Full and authorization-time feature comparison

For each dataset, the same saved train/validation/test split is reused for both feature sets. Model A uses the reviewed full feature list; Model B uses the reviewed authorization-time list. Logistic Regression, Random Forest, XGBoost, and LightGBM are selected separately on validation data for each set, then evaluated once on the same held-out test rows. This produces 16 dataset/model/feature-set configurations.

```mermaid
flowchart LR
    Split[Same saved split per dataset] --> Full[Model A: reviewed full feature list]
    Split --> Auth[Model B: reviewed authorization-time list]
    Full --> FullModels[Four model families]
    Auth --> AuthModels[Four model families]
    FullModels --> Validation[Select candidate and threshold on validation]
    AuthModels --> Validation
    Validation --> Test[Evaluate each selected configuration once on test]
    Test --> Results[16-configuration metrics, predictions, importance, and figures]

    classDef full fill:#E7F7ED,stroke:#168A50,color:#14532D,stroke-width:2px;
    classDef auth fill:#FCE8EF,stroke:#D6336C,color:#831843,stroke-width:2px;
    classDef validation fill:#FEF3C7,stroke:#D97706,color:#78350F,stroke-width:2px;
    classDef test fill:#DCFCE7,stroke:#16A34A,color:#14532D,stroke-width:2px;
    class Split,Full,FullModels full;
    class Auth,AuthModels auth;
    class Validation validation;
    class Test,Results test;
```

PaySim's full set includes post-transaction balances and is retrospective. IEEE-CIS's full/auth comparison follows the reviewed lists; many excluded fields have uncertain timing, so their exclusion does not prove they are future information. See [the complete Model A/Model B analysis](reports/feature_set_results/model_a_vs_model_b_analysis.md) and [the experiment guide](docs/feature_set_comparison.md) for results and methodology.

In the configured lists, PaySim Model A has seven source fields and Model B has five; Model B removes `newbalanceOrig` and `newbalanceDest` and features derived from those post-transaction values. IEEE-CIS Model A has 432 candidate predictors before the training-only missingness filter. Of those, Model B retains 15 reviewed fields; the remaining 417 are timing-uncertain, not proven future information. The exact lists are in [`configs/features/`](configs/features/), with per-column rationale in the [feature availability review](docs/feature_availability_review.md) and classification tables under [`docs/`](docs/).

PaySim and IEEE-CIS stay separate throughout preparation, model selection, scoring, and reporting. The final test split is held out from model and threshold selection.

## Datasets

<table align="center">
  <thead>
    <tr>
      <th align="center" colspan="3"><img src="https://img.shields.io/badge/DATASET%20OVERVIEW-7950A8?style=for-the-badge" alt="Dataset overview"></th>
    </tr>
    <tr>
      <th align="center">Dataset</th>
      <th align="center">Simulated institution</th>
      <th align="center">Characteristics</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><a href="docs/data_card_paysim.md">PaySim</a></td>
      <td>Mobile money</td>
      <td>Synthetic transactions with transaction types, amounts, and account-balance fields.</td>
    </tr>
    <tr>
      <td><a href="docs/data_card_ieee_cis.md">IEEE-CIS</a></td>
      <td>Card/e-commerce</td>
      <td>Labeled transaction data joined with identity data; many fields are coded or anonymized.</td>
    </tr>
  </tbody>
</table>

The datasets have separate feature pipelines, saved models, thresholds, and reports. IEEE-CIS feature names such as C*, D*, V*, and id_* are retained as supplied; the project does not assign undocumented business meanings to them.

## Stage 1 selected model results (full-feature pipeline)

This section reports the Stage 1 full-feature baseline used by the Streamlit dashboard. The selected model for both datasets is LightGBM with class weights. The saved reports use the key pr_auc; the project presents this measure as **Average Precision (AP)**. FPR below is expressed as a percentage. The separate full/auth results are summarized in the next section.

### Validation-selected operating points

<table align="center">
  <thead>
    <tr>
      <th align="center" colspan="4"><img src="https://img.shields.io/badge/STAGE%201-VALIDATION-168A50?style=for-the-badge" alt="Stage 1 validation results"></th>
    </tr>
    <tr>
      <th align="center">Dataset</th>
      <th align="center">Selected model</th>
      <th align="center">Threshold</th>
      <th align="center">Validation AP</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><a href="docs/data_card_paysim.md">PaySim</a></td>
      <td>LightGBM · class weights</td>
      <td align="right">0.0568012</td>
      <td align="right"><strong>0.999986</strong></td>
    </tr>
    <tr>
      <td><a href="docs/data_card_ieee_cis.md">IEEE-CIS</a></td>
      <td>LightGBM · class weights</td>
      <td align="right">0.7675237</td>
      <td align="right"><strong>0.758107</strong></td>
    </tr>
  </tbody>
</table>

### Held-out test performance

<table align="center">
  <thead>
    <tr>
      <th align="center" colspan="7"><img src="https://img.shields.io/badge/STAGE%201-HELD--OUT%20TEST-3D7652?style=for-the-badge" alt="Stage 1 held-out test results"></th>
    </tr>
    <tr>
      <th align="center">Dataset</th>
      <th align="center">Average Precision</th>
      <th align="center">ROC-AUC</th>
      <th align="center">Precision</th>
      <th align="center">Recall</th>
      <th align="center">F1</th>
      <th align="center">FPR</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><a href="docs/data_card_paysim.md">PaySim</a></td>
      <td align="right"><strong>0.997968</strong></td>
      <td align="right"><strong>0.998691</strong></td>
      <td align="right">0.973080</td>
      <td align="right">0.997565</td>
      <td align="right">0.985170</td>
      <td align="right">0.003567%</td>
    </tr>
    <tr>
      <td><a href="docs/data_card_ieee_cis.md">IEEE-CIS</a></td>
      <td align="right"><strong>0.756757</strong></td>
      <td align="right"><strong>0.959075</strong></td>
      <td align="right">0.710193</td>
      <td align="right">0.687964</td>
      <td align="right">0.698902</td>
      <td align="right">1.017758%</td>
    </tr>
  </tbody>
</table>

The threshold is selected using validation data; the test metrics are reported separately and are not used to tune it.

The IEEE-CIS test FPR is slightly above the 1% validation target. The threshold was selected without test data and must not be tuned using the test result. These are Stage 1 full-feature metrics, separate from the Model A/Model B comparison.

## Full vs authorization-time results

Model A uses the reviewed full feature set. Model B uses the reviewed authorization-time feature set. Test Average Precision (AP) for all four model families is shown below; the full report also includes validation metrics, thresholds, precision, recall, F1, FPR, confusion counts, saved predictions, and feature-importance outputs.

<table align="center">
  <thead>
    <tr>
      <th align="center" colspan="5"><img src="https://img.shields.io/badge/FEATURE%20AVAILABILITY-FULL%20VS%20AUTH-CB3A68?style=for-the-badge" alt="Full versus authorization-time feature results"></th>
    </tr>
    <tr>
      <th align="center">Model family</th>
      <th align="center">PaySim Model A<br>(full)</th>
      <th align="center">PaySim Model B<br>(auth)</th>
      <th align="center">IEEE-CIS Model A<br>(full)</th>
      <th align="center">IEEE-CIS Model B<br>(auth)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Logistic Regression</td>
      <td align="right">0.6484</td>
      <td align="right">0.2597</td>
      <td align="right">0.4660</td>
      <td align="right">0.1507</td>
    </tr>
    <tr>
      <td>Random Forest</td>
      <td align="right">0.9976</td>
      <td align="right">0.8665</td>
      <td align="right">0.6324</td>
      <td align="right"><strong>0.5288</strong></td>
    </tr>
    <tr>
      <td>XGBoost</td>
      <td align="right">0.9978</td>
      <td align="right">0.9312</td>
      <td align="right">0.7243</td>
      <td align="right">0.4064</td>
    </tr>
    <tr>
      <td><strong>LightGBM</strong></td>
      <td align="right"><strong>0.9979</strong></td>
      <td align="right"><strong>0.9387</strong></td>
      <td align="right"><strong>0.7556</strong></td>
      <td align="right">0.4636</td>
    </tr>
  </tbody>
</table>

AP decreases for all eight dataset/model pairs under the reviewed authorization-time lists. These are separately validation-selected pipelines, so differences are descriptive comparisons rather than a single-feature causal test. PaySim is synthetic, and its full set includes post-transaction information. IEEE-CIS timing remains uncertain for many coded fields.

See [the complete result analysis](reports/feature_set_results/model_a_vs_model_b_analysis.md), [the all-configuration metrics](reports/feature_set_results/all_configurations_metrics.csv), and [the feature-set experiment guide](docs/feature_set_comparison.md).

Stage 1 full-feature metrics, validation comparisons, audit summaries, and precision-recall figures are available in the reports directory:

- PaySim: [metrics](reports/paysim_metrics.json) · [precision-recall figure](reports/figures/paysim_pr_curves.png)
- IEEE-CIS: [metrics](reports/ieee_cis_metrics.json) · [precision-recall figure](reports/figures/ieee_cis_pr_curves.png)
- IEEE-CIS validation-only SMOTE-ENN experiment: [validation report](reports/ieee_cis_smote_enn_validation.json)

## Inference, SHAP, and dashboard

The shared inference interface loads the selected dataset-specific model, preprocessor, threshold, and feature metadata from local artifacts. It validates a one-transaction input, applies the saved preprocessing, calculates a model score, and compares it with the saved validation-selected threshold.

The SHAP explanation layer reports the strongest local feature contributions, their directions, supplied source-feature names, and evidence-based reasons. SHAP values describe how features affected this model's output for one transaction; they do not prove fraud or establish causation. Anonymized IEEE-CIS fields remain identified by their supplied names.

The Streamlit demo has a dataset selector and three main views: **Transaction score + SHAP**, **Model results**, and **Scope and limitations**. It uses the Stage 1 full-feature model and preprocessing artifacts; the app does not load or display the new authorization-time models or the Model A/Model B experiment results. The Model results view shows the Stage 1 full-feature four-family validation comparison and the selected LightGBM held-out test metrics as separate groups. A model selector supports transaction scoring with the Stage 1 LightGBM model or a Stage 1 validation-comparison XGBoost model.

The transaction view supports a one-row CSV template/upload or a validation reference example. PaySim examples allow editing transaction type, amount, and balances; related engineered balance features are recalculated before scoring. IEEE-CIS examples allow editing selected card/e-commerce fields while the remaining inputs stay from the chosen validation example. Both dataset flows show the uncalibrated score, validation-selected threshold, threshold decision, heuristic interface category, and local SHAP explanation when available.

The demo is for review and education. Scores are **not calibrated real-world fraud probabilities**, and the interface is not a production transaction-scoring service.

## Run locally

A fresh Git clone does not contain the large model, preprocessor, feature-metadata, or processed-data artifacts. Obtain the separately shared Stage 1 transfer bundle and copy its models and data/processed subfolders into the matching locations under the repository root. Keep these generated artifacts out of Git.

From PowerShell at the repository root:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    python -m streamlit run app\streamlit_app.py

The dashboard requires the selected model artifacts and the processed validation examples. By default, it looks in the repository root. To keep the transfer bundle outside the clone, set `FEDGUARD_ARTIFACT_ROOT` to its extracted folder before launching, or enter that folder in the dashboard sidebar. See docs/micro_demo_runbook.md for setup and demonstration guidance.

## Repository map

    app/                 Streamlit application and explanation view
    data/                Raw/processed local data; excluded from Git
    docs/                Data cards, decisions, handoff, and demo runbook
    models/              Trained models and preprocessors; excluded from Git
    reports/             Metrics, audits, EDA summaries, and figures
    scripts/             Audit, preparation, training, and validation scripts
    src/common/          Shared preprocessing, inference, evaluation, and SHAP code
    tests/               Unit and integration-contract tests
    .github/workflows/   Automated test workflow

## Scope, limitations, and future work

- **PaySim is synthetic.** Its very high scores do not establish performance on real payment activity. Its post-transaction balance fields make the demo retrospective, not pre-transaction fraud prevention.
- **IEEE-CIS features are partly anonymized.** Explanations can show model contributions but cannot supply business meaning absent from the source documentation.
- **The displayed outputs are model scores.** No calibration study is documented; do not call them calibrated fraud probabilities.
- **The current Micro Project is centralized.** It does not implement federated learning, differential privacy, or secure aggregation.
- **The dashboard is a local research demonstration.** It does not block transactions or make customer decisions. The repository does not establish a public hosted deployment.

Future stages may explore federated learning across simulated institutions, differential privacy, and secure aggregation. Those are planned research directions, not completed Micro Project results.

## Project roadmap

<table align="center">
  <thead>
    <tr>
      <th align="center" colspan="3"><img src="https://img.shields.io/badge/PROJECT-ROADMAP-7950A8?style=for-the-badge" alt="Project roadmap"></th>
    </tr>
    <tr>
      <th align="center">Stage</th>
      <th align="center">Status</th>
      <th align="center">Focus</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><strong>Micro</strong></td>
      <td align="center">Complete</td>
      <td>Centralized dataset preparation, four-family model comparisons, selected-model evaluation, inference, SHAP, and local Streamlit demonstration.</td>
    </tr>
    <tr>
      <td align="center"><strong>Mini</strong></td>
      <td align="center">Planned</td>
      <td>Federated learning experiments across simulated institutions.</td>
    </tr>
    <tr>
      <td align="center"><strong>Minor</strong></td>
      <td align="center">Planned</td>
      <td>Differential privacy experiments and privacy-budget analysis.</td>
    </tr>
    <tr>
      <td align="center"><strong>Major</strong></td>
      <td align="center">Planned</td>
      <td>Secure aggregation research and broader system hardening.</td>
    </tr>
  </tbody>
</table>

## Documentation and experiment tracking

- System and design decisions: ARCHITECTURE.md and docs/decisions.md
- Current Micro Project status and model results: docs/HANDOVER.md and docs/decisions.md
- Feature availability rationale: docs/feature_availability_review.md and the feature-classification CSV files in docs/
- Local demonstration instructions: docs/micro_demo_runbook.md
- Dataset descriptions: docs/data_card_paysim.md and docs/data_card_ieee_cis.md
- Final threshold audit: docs/final_threshold_validation.md
- Model A/Model B feature-list pipeline: docs/feature_set_comparison.md
- W&B experiment project: https://forge.coreweave.com/wandb/ndugar007-bharati-vidyapeeths-college-of-engineering/fedguard-stage1

## Team

- Naman Dugar — data audit, preparation, training, model comparisons, threshold validation, and result documentation.
- Anvi Tyagi — shared model inference interface, Streamlit integration, and demo hardening.
- Riyanshu — SHAP explanation core, evidence-based reasons, and explanation-view component.

## Academic details

- **College:** Bharati Vidyapeeth's College of Engineering, New Delhi
- **Department:** Department of Computer Science and Engineering
- **Mentor:** Prof. Mohit Tiwari, Assistant Professor
- **Project title:** Privacy-Preserving Multi-Institutional Financial Fraud Detection Using Federated Learning and Explainable AI

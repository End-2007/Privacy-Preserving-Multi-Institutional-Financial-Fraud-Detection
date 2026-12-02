# FedGuard — System Architecture

This document describes the implemented FedGuard Micro Project and separates it from planned future stages.

## 1. Scope and trust boundary

The Micro Project is a centralized, local research prototype that trains and scores separate PaySim and IEEE-CIS models. The datasets are public benchmark data used to represent two institution types; the app does not connect to banks, payment networks, or customer accounts. Raw datasets and fitted model artifacts remain local and are excluded from Git.

The longer-term project explores cross-institution fraud detection. Federated learning, differential privacy, secure aggregation, and deployment-grade controls are not implemented in this Micro Project.

## 2. End-to-end flow

Dataset preparation and evaluation use separate pipelines for each dataset. The flow below describes the Stage 1 full-feature pipeline used by the dashboard. A separate full/auth feature-availability experiment evaluates all four model families under both feature policies, as shown after the diagram. Preprocessing and resampling are fit or applied only to training data; validation is used for model and threshold selection, and each reported held-out test configuration is evaluated once afterward.

```mermaid
flowchart TB
    subgraph PaySim[PaySim pipeline]
        PData[PaySim source data] --> PPrep[Clean and engineer PaySim features]
        PPrep --> PSplit[Stratified train, validation, and test split]
        PSplit --> PTrain[Fit preprocessing and compare four model families on training data]
        PTrain --> PSelect[Choose model and threshold on validation data]
        PSelect --> PTest[Evaluate selected model once on held-out test data]
        PSelect --> PBundle[Save PaySim model, preprocessor, threshold, and feature metadata locally]
    end
    subgraph IEEE[IEEE-CIS pipeline]
        IData[Transaction and identity source data] --> IPrep[Left join, filter columns, and prepare IEEE-CIS features]
        IPrep --> ISplit[Stratified train, validation, and test split]
        ISplit --> ITrain[Fit preprocessing and compare four model families on training data]
        ITrain --> ISelect[Choose model and threshold on validation data]
        ISelect --> ITest[Evaluate selected model once on held-out test data]
        ISelect --> IBundle[Save IEEE-CIS model, preprocessor, threshold, and feature metadata locally]
    end
    PTest --> Reports[Dataset-specific evaluation reports]
    ITest --> Reports

    classDef paysim fill:#DBEAFE,stroke:#2563EB,color:#172554,stroke-width:2px;
    classDef ieee fill:#F3E8FF,stroke:#9333EA,color:#581C87,stroke-width:2px;
    classDef validation fill:#FEF3C7,stroke:#D97706,color:#78350F,stroke-width:2px;
    classDef test fill:#DCFCE7,stroke:#16A34A,color:#14532D,stroke-width:2px;
    classDef artifacts fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95,stroke-width:2px;
    classDef reports fill:#FCE7F3,stroke:#DB2777,color:#831843,stroke-width:2px;
    class PData,PPrep,PSplit,PTrain paysim;
    class IData,IPrep,ISplit,ITrain ieee;
    class PSelect,ISelect validation;
    class PTest,ITest test;
    class PBundle,IBundle artifacts;
    class Reports reports;
```

Runtime scoring and explanation path:

```mermaid
flowchart LR
    Input[One transaction row] --> Schema[Validate dataset-specific input]
    Schema --> Transform[Apply saved dataset preprocessor]
    Transform --> Model[Stage 1 LightGBM or comparison XGBoost]
    Model --> Score[Uncalibrated model score]
    Score --> Threshold[Compare with validation-selected threshold]
    Transform --> Explain[TreeSHAP local contributions and evidence-based reasons]
    Model --> Explain
    Score --> View[Streamlit dataset tab]
    Threshold --> View
    Explain --> View
    Bundle[(Local model and metadata bundle)] --> Transform
    Bundle --> Model
    Bundle --> Threshold

    classDef input fill:#DBEAFE,stroke:#2563EB,color:#172554,stroke-width:2px;
    classDef transform fill:#E0F2FE,stroke:#0284C7,color:#0C4A6E,stroke-width:2px;
    classDef model fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95,stroke-width:2px;
    classDef score fill:#FEF3C7,stroke:#D97706,color:#78350F,stroke-width:2px;
    classDef explain fill:#FCE7F3,stroke:#DB2777,color:#831843,stroke-width:2px;
    classDef app fill:#CCFBF1,stroke:#0F766E,color:#134E4A,stroke-width:2px;
    classDef artifacts fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95,stroke-width:2px;
    class Input,Schema input;
    class Transform transform;
    class Model model;
    class Score,Threshold score;
    class Explain explain;
    class View app;
    class Bundle artifacts;
```

The saved bundles, data, and preprocessing artifacts are local and excluded from Git. PaySim and IEEE-CIS have distinct bundles and reports. The application does not send transaction data to a federated service.

**Diagram key:** blue = PaySim or transaction input · purple = IEEE-CIS or saved model artifacts · amber = validation-selected decision · green = held-out test evaluation · teal = Streamlit view · pink = explanation or report.

PaySim and IEEE-CIS retain separate features, preprocessing artifacts, models, thresholds, and reports.

### Full and authorization-time feature comparison

The feature-availability experiment reuses the same saved split for Model A and Model B within each dataset. Model A uses the reviewed full feature list; Model B uses the reviewed authorization-time list. All four model families are selected independently on validation data and evaluated once on the held-out test split, producing 16 dataset/model/feature-set configurations.

PaySim Model A uses seven source fields; Model B uses five and removes both post-transaction balance fields and dependent features. IEEE-CIS Model A starts with 432 candidate predictors before the training-only missingness filter. Model B retains 15 reviewed fields; the remaining 417 are timing-uncertain rather than proven post-event.

Model selection and imbalance strategy are validation-selected independently for each family and feature set. The reported A/B differences compare these selected pipelines; they do not isolate the causal effect of one feature.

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

PaySim's full set includes post-transaction balances, so those results are retrospective. The IEEE-CIS full/auth comparison follows the reviewed lists; timing remains uncertain for many anonymized fields. The complete result set is in [`reports/feature_set_results/model_a_vs_model_b_analysis.md`](reports/feature_set_results/model_a_vs_model_b_analysis.md), with experiment instructions in [`docs/feature_set_comparison.md`](docs/feature_set_comparison.md).

## 3. Dataset preparation

### PaySim

PaySim contains 6,362,620 synthetic mobile-money transactions. The pipeline treats isFraud as the target, excludes account identifiers and the isFlaggedFraud rule flag, handles transaction type as categorical, and derives balance-difference, zero-balance, time, and log-amount features. Post-transaction balance fields make the use retrospective.

### IEEE-CIS

IEEE-CIS has 590,540 labeled transaction rows and 144,233 identity rows. The pipeline left-joins identity data to transactions by TransactionID, adds a has_identity indicator, and excludes TransactionID from predictors. It calculates the greater-than-90%-missingness feature filter on training rows only, then fits imputers and encoders on the training partition. Many feature names are coded or anonymized; explanations retain their supplied names.

Both datasets use stratified train/validation/test splits with 70/15/15 proportions and seed 42. Preprocessors and resampling are fit/applied on training data only. Validation and test retain natural prevalence.

## 4. Imbalance handling and model comparison

The model families are Logistic Regression, Random Forest, XGBoost, and LightGBM. In Stage 1, validation metrics rank the full-feature family candidates; the selected LightGBM model for each dataset is then evaluated once on test. The separate feature-availability experiment also evaluates the validation-selected candidate for each family and feature set on test.

- PaySim compares class weights, capped SMOTE, and capped SMOTE-ENN (117 candidate fits).
- IEEE-CIS compares class weights and capped SMOTE (78 candidate fits).
- The separate IEEE-CIS capped SMOTE-ENN experiment has 39 candidates and is validation-only; it did not improve Average Precision over class weights for any family.

For the Stage 1 full-feature pipeline, the selected model for both datasets is LightGBM with class weights. The full/auth experiment has separate validation-selected candidates and strategies; for example, some Model B configurations use capped SMOTE. Resampling is restricted to training data.

## 5. Threshold and evaluation protocol

For each Stage 1 selected model and each full/auth model-family configuration, the operating threshold is selected on validation data to maximize recall subject to a false-positive rate no greater than 1%. Each threshold is then applied unchanged to its held-out test predictions, evaluated once.

Report Average Precision (AP), ROC-AUC, precision, recall, F1, and FPR. The stored metric key pr_auc represents Average Precision in the reports. Keep validation family comparisons separate from final test results. Do not adjust a threshold or select a model based on test metrics.

## 6. Inference and explanation path

The common inference module loads the dataset-specific selected model, fitted preprocessor, metadata, and feature metadata from local artifacts. It validates the input schema, transforms one row with the saved preprocessor, calculates the model output, and compares it to the saved validation threshold.

The TreeSHAP module explains one selected-model prediction. It ranks the strongest feature contributions, maps transformed features to supplied source names where possible, records the direction and input value, and checks that contributions add to the model raw output within tolerance. Plain-language reasons describe observed feature contributions; they do not establish causation or prove fraud.

SHAP contribution values use the model’s raw-output scale, not probability points. IEEE-CIS anonymized attributes remain labeled as supplied. No probability-calibration study is documented, so outputs must be described as uncalibrated model scores.

## 7. Streamlit interface

The app has separate PaySim and IEEE-CIS tabs and uses the Stage 1 full-feature model and preprocessing artifacts. Its scoring selector supports the Stage 1 LightGBM model and the Stage 1 validation-comparison XGBoost model; it does not load the separate authorization-time model artifacts. It loads a limited set of reference examples from the validation partition. PaySim allows editing transaction type, amount, and balance fields; derived balance features are recalculated before inference. IEEE-CIS allows editing selected transaction/card fields while retaining other fields from the selected reference row.

The Model results view displays the Stage 1 full-feature four-family validation comparison and the selected Stage 1 LightGBM held-out test metrics as separate result groups. It does not display the Model A/Model B full-versus-auth results. The transaction view displays the score, threshold decision, and local explanation when available. The current shell renders SHAP contributions as signed text bars. A reusable Matplotlib explanation component exists separately; it should not be described as the active dashboard chart unless the shell is changed to call it.

## 8. Stage 1 selected model results

The tables in this section report Stage 1 full-feature results used by the Streamlit dashboard. They are separate from the full/auth feature-availability experiment. See [`reports/feature_set_results/model_a_vs_model_b_analysis.md`](reports/feature_set_results/model_a_vs_model_b_analysis.md) for the 16-configuration comparison and [`docs/feature_set_comparison.md`](docs/feature_set_comparison.md) for its methodology.

### Validation-selected operating points

<table align="center">
  <thead>
    <tr>
      <th align="center" colspan="4"><img src="https://img.shields.io/badge/STAGE%201-VALIDATION-168A50?style=for-the-badge" alt="Stage 1 validation results"></th>
    </tr>
    <tr>
      <th align="center">Dataset</th>
      <th align="center">Selected model / strategy</th>
      <th align="center">Threshold</th>
      <th align="center">Validation AP</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><a href="docs/data_card_paysim.md">PaySim</a></td>
      <td>LightGBM / class weights</td>
      <td align="right">0.0568012</td>
      <td align="right"><strong>0.999986</strong></td>
    </tr>
    <tr>
      <td><a href="docs/data_card_ieee_cis.md">IEEE-CIS</a></td>
      <td>LightGBM / class weights</td>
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

**Dataset color key:** PaySim is blue; IEEE-CIS is purple. Validation thresholds and final held-out test metrics are shown separately to make the evaluation boundary explicit.

The validation FPR ceiling is 1%. IEEE-CIS test FPR is 1.017758%; report it as observed rather than tuning against the test result. The dashboard's family comparison is the Stage 1 full-feature validation view. Full/auth held-out results for every family are documented separately in `reports/feature_set_results/`.

## 9. Limitations and planned research

- PaySim is synthetic; its near-perfect metrics do not demonstrate real-world performance.
- PaySim balance-after-transaction fields mean the example is retrospective, not pre-transaction prevention.
- IEEE-CIS has extensive missingness and anonymized attributes, limiting semantic interpretation.
- Scores are not calibrated real-world fraud probabilities.
- The local centralized demo is not a production service and does not make customer decisions.
- Federated learning, differential privacy, secure aggregation, external institution integration, and public hosting remain future work.

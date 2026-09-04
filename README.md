# Temporal Emotion Shift Modelling for Just-in-Time Mindfulness Interventions Using Fine-Grained Affective Signals

This repository contains the software implementation and experimental framework developed for the Master's dissertation:

> **TEMPORAL EMOTION SHIFT MODELLING FOR JUST-IN-TIME MINDFULNESS INTERVENTIONS USING FINE-GRAINED AFFECTIVE SIGNALS**

The research investigates whether changes in fine-grained emotional signals across conversational turns can provide useful information beyond static emotion analysis and support a transparent framework for recommending timely mindfulness interventions.

The project combines fine-grained emotion extraction, temporal emotion modelling, feature engineering, rule-based intervention labelling, classical machine learning, repeated cross-validation, cross-dataset evaluation, sensitivity analysis and statistical testing.

---

## Research Motivation

Many Natural Language Processing approaches analyse individual text messages independently. Although this can identify the emotional state expressed in a message, it does not explicitly represent how emotions change across a sequence of interactions.

This research investigates **temporal emotion shift**, or **emotion drift**, by modelling fine-grained emotional changes across conversational turns.

The main idea is:

```text
Individual Conversation Turns
            |
            v
Fine-Grained Emotion Signals
            |
            v
Temporal Emotion Timeline
            |
            v
Emotion Drift Characteristics
            |
            v
Intervention Recommendation
```

The focus of the research is not clinical diagnosis. Instead, the study evaluates whether engineered temporal emotion signals can support a reproducible computational framework for identifying potential intervention points.

---

## Research Framework

The implemented research pipeline is:

```text
Conversation Datasets
        |
        v
Conversation Loading
        |
        v
Customer Turn Selection
        |
        v
Fine-Grained Emotion Extraction
        |
        v
Conversation Timeline Construction
        |
        v
Emotion Drift Feature Engineering
        |
        v
Rule-Based Label Generation
        |
        v
Repeated Stratified Cross-Validation
        |
        v
Model Training
        |
        v
Performance Evaluation
        |
        +--------------------------+
        |                          |
        v                          v
Feature Importance          Threshold Analysis
        |                          |
        +-------------+------------+
                      |
                      v
            Cross-Dataset Evaluation
                      |
                      v
             Label Sensitivity
                      |
                      v
            Statistical Analysis
                      |
                      v
              Research Findings
```

---

## Research Questions

The experimental framework was designed to investigate three main questions:

1. **How can isolated textual observations be combined to model emotion drift over time?**

2. **Does modelling temporal emotion dynamics improve prediction compared with analysing isolated emotional states?**

3. **Can a rule-based framework use emotion-drift characteristics to generate timely mindfulness intervention recommendations?**

---

## Datasets

Three publicly available task-oriented conversational datasets are used.

The original datasets are not owned or redistributed by this project. Users should obtain them from their respective repositories and comply with their individual licences and terms of use.

### ABCD

The **Action-Based Conversations Dataset (ABCD)** contains human-to-human customer-service conversations covering different customer intents and task-oriented interactions.

Official repository:

https://github.com/asappresearch/abcd

The research extracts customer utterances from the conversations and uses them to construct temporal emotion representations.

Reference:

Chen, D., Chen, H., Yang, Y., Lin, A. and Yu, Z. (2021). *Action-Based Conversations Dataset: A Corpus for Building More In-Depth Task-Oriented Dialogue Systems*. Proceedings of NAACL-HLT 2021, pp. 3002–3017.

---

### MultiWOZ 2.4

**MultiWOZ 2.4** is a corrected version of the MultiWOZ multi-domain task-oriented dialogue dataset.

Official repository:

https://github.com/smartyfh/multiwoz2.4

MultiWOZ conversations are converted into the common conversation representation used by the emotion-drift pipeline.

Reference:

Ye, F., Manotumruksa, J. and Yilmaz, E. (2022). *MultiWOZ 2.4: A Multi-Domain Task-Oriented Dialogue Dataset with Essential Annotation Corrections to Improve State Tracking Evaluation*. Proceedings of SIGDIAL 2022.

---

### Taskmaster

The **Taskmaster** family contains task-oriented conversations covering multiple domains.

Official repository:

https://github.com/google-research-datasets/Taskmaster

The experiments in this research use:

* Taskmaster-1 (TM1)
* Taskmaster-2 (TM2)
* Taskmaster-3 (TM3)
* Taskmaster-4 (TM4)

The conversations are converted into a common representation before emotion extraction and feature engineering.

---

## Fine-Grained Emotion Extraction

Fine-grained emotion signals are extracted from customer utterances using a RoBERTa model trained on the GoEmotions emotion taxonomy.

The implementation uses:

```text
SamLowe/roberta-base-go_emotions
```

The extracted emotion probabilities form multidimensional affective representations for individual conversational turns.

These representations are subsequently organised into conversation timelines so that changes in emotional state can be analysed.

---

## Conversation Timeline Construction

Individual customer utterances are ordered according to their conversational position.

Their corresponding fine-grained emotion vectors are then combined to construct a temporal emotion timeline:

```text
Turn 1       Turn 2       Turn 3              Turn N
   |            |            |                   |
   v            v            v                   v
Emotion      Emotion      Emotion             Emotion
Vector       Vector       Vector              Vector
   |            |            |                   |
   +------------+------------+-------- ... -------+
                            |
                            v
                  Temporal Emotion Timeline
```

The timeline provides the basis for measuring emotion drift and other temporal characteristics.

---

## Feature Engineering

Four feature representations are evaluated.

### Static Features

Static features represent emotional characteristics without explicitly modelling changes across conversational turns.

They provide a baseline against which temporal representations can be evaluated.

### Temporal Features

Temporal features represent how emotional signals evolve across the conversation.

These include engineered measures related to emotion drift and emotional variability.

### Lexical Features

Lexical features capture relevant language characteristics, including indicators associated with distress and coping language.

### Combined Features

The Combined representation integrates:

```text
Static
  +
Temporal
  +
Lexical
  =
Combined
```

Comparing these representations allows the research to investigate whether temporal information provides additional predictive value over static emotion analysis.

---

## Rule-Based Intervention Labels

The public conversational datasets do not contain ground-truth labels identifying when a mindfulness intervention should be delivered.

The research therefore implements a transparent **rule-based synthetic labelling framework**.

The rule considers engineered characteristics including:

```text
Emotion Drift Score
Flow Variability
Distress Count
Coping Count
```

A conversation can be identified as a potential intervention candidate when the predefined emotional conditions are satisfied.

The framework evaluates four label configurations:

| Scenario     | Interpretation                             |
| ------------ | ------------------------------------------ |
| Conservative | Strict intervention conditions             |
| Baseline     | Main experimental configuration            |
| Moderate     | Moderately relaxed intervention conditions |
| Liberal      | More inclusive intervention conditions     |

This enables the effect of label-definition thresholds to be investigated through sensitivity analysis.

---

## Machine Learning Models

Two classical machine-learning algorithms are evaluated:

### Logistic Regression

Provides an interpretable linear baseline and allows the contribution of engineered features to be evaluated without complex model architecture.

### Random Forest

Provides a nonlinear ensemble model capable of modelling interactions between emotion-drift features.

The use of these models keeps the computational requirements relatively low and allows the research to focus on **feature representation and temporal modelling rather than model complexity**.

---

## Experimental Design

Experiments are conducted across:

```text
3 Dataset Groups
       x
4 Feature Sets
       x
2 Machine-Learning Models
```

The datasets are:

```text
ABCD
MultiWOZ 2.4
Taskmaster TM1-TM4
```

The feature sets are:

```text
Static
Temporal
Lexical
Combined
```

The models are:

```text
Logistic Regression
Random Forest
```

---

## Cross-Validation

Model performance is evaluated using **Repeated Stratified Cross-Validation**.

The experimental configuration uses repeated folds to obtain multiple paired performance observations for each dataset, feature-set and model combination.

Stratification is particularly important because the rule-generated intervention labels produce an imbalanced classification problem.

---

## Evaluation Metrics

The project evaluates:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* PR-AUC

Because intervention candidates represent the minority class, **F1 and PR-AUC are particularly important when interpreting model performance**.

Accuracy and ROC-AUC are interpreted carefully because they can appear high under severe class imbalance.

---

## Feature Importance Analysis

Feature-importance analysis is used to investigate which engineered characteristics contribute most strongly to model decisions.

This helps determine whether:

* static emotion characteristics;
* temporal emotion changes;
* lexical indicators; or
* combinations of these signals

provide the strongest contribution to classification.

---

## Threshold Optimisation

The default classification threshold may not provide the most appropriate balance between precision and recall for an imbalanced prediction problem.

Threshold analysis therefore evaluates model behaviour across alternative decision thresholds.

This provides additional information about the trade-off between:

```text
Higher Recall
     vs.
Higher Precision
```

for potential intervention recommendations.

---

## Cross-Dataset Evaluation

Cross-dataset experiments investigate whether patterns learned from one conversational dataset generalise to conversations from another dataset.

This analysis provides evidence about the robustness of the engineered emotion-drift representation across different conversational domains.

---

## Label Sensitivity Analysis

The intervention labels depend on the thresholds used by the synthetic labelling rule.

Four configurations are therefore evaluated:

```text
Conservative
Baseline
Moderate
Liberal
```

Sensitivity analysis examines:

* positive-label prevalence;
* changes in class imbalance;
* F1 performance;
* PR-AUC performance; and
* stability of experimental conclusions.

This analysis is important because there is no externally validated intervention ground truth.

---

## Statistical Analysis

Observed differences between models and feature representations are evaluated statistically rather than relying only on mean performance.

The statistical framework includes:

* paired comparisons;
* statistical significance testing;
* confidence intervals;
* bootstrap analysis; and
* effect-size estimation.

Model comparisons investigate differences between:

```text
Logistic Regression
        vs.
Random Forest
```

Feature comparisons investigate differences between representations such as:

```text
Static   vs. Temporal
Static   vs. Combined
Temporal vs. Combined
Lexical  vs. Combined
```

This provides evidence about whether observed performance differences are consistent across repeated cross-validation observations.

---

## Project Structure

A simplified view of the repository is:

```text
emotiondrift/
|
+-- configs/
|   +-- experiment configuration
|
+-- src/
|   +-- data loading
|   +-- emotion extraction
|   +-- timeline construction
|   +-- feature engineering
|   +-- training
|   +-- evaluation
|   +-- analysis
|   +-- reporting
|
+-- tests/
|   +-- automated tests
|
+-- debugscripts/
|   +-- development and debugging utilities
|
+-- validation/
|   +-- validation utilities
|
+-- profiling/
|   +-- profiling utilities
|
+-- train.py
+-- inference.py
+-- run_experiments.py
+-- run_all_experiments.py
|
+-- generate_cross_validation_report.py
+-- generate_feature_importance.py
+-- generate_threshold_optimization.py
+-- generate_threshold_report.py
+-- generate_cross_dataset.py
+-- generate_cross_dataset_report.py
+-- generate_label_sensitivity.py
+-- generate_label_sensitivity_report.py
+-- generate_statistical_comparisons.py
+-- generate_statistical_comparison_report.py
|
+-- environment.yml
+-- requirements.txt
+-- requirements_pip.txt
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/sudhirswani/emotiondrift.git
cd emotiondrift
```

### 2. Create the Conda environment

```bash
conda env create -f environment.yml
```

### 3. Activate the environment

```bash
conda activate emotiondrift
```

Dependencies can alternatively be installed using the supplied requirements files where appropriate.

---

## Dataset Setup

Obtain the original datasets from:

### ABCD

https://github.com/asappresearch/abcd

### MultiWOZ 2.4

https://github.com/smartyfh/multiwoz2.4

### Taskmaster

https://github.com/google-research-datasets/Taskmaster

A typical local organisation is:

```text
data/
|
+-- raw/
|   +-- ABCD data
|   +-- MultiWOZ data
|   +-- Taskmaster data
|
+-- processed/
|
+-- features/
|
+-- models/
|
+-- reports/
```

The project configuration should be used to specify the actual paths expected by the experiment pipeline.

Raw datasets and large generated experimental artefacts should generally not be committed to Git.

---

## Running Tests

The software was developed using a test-driven approach.

Run the complete automated test suite using:

```bash
pytest -v
```

At the completion of the main research implementation, the project contained more than **270 passing automated tests** covering the major pipeline components.

---

## Training

The project provides the main training entry point:

```bash
python train.py
```

Training configuration should be controlled through the project configuration rather than by modifying experimental logic directly.

---

## Inference

Inference can be performed through:

```bash
python inference.py
```

---

## Running Experiments

The main experiment entry point is:

```bash
python run_experiments.py
```

Individual research analyses can also be executed separately.

For example:

```bash
python generate_feature_importance.py
python generate_threshold_optimization.py
python generate_cross_dataset.py
python generate_label_sensitivity.py
python generate_statistical_comparisons.py
```

---

## Generating Reports

Research reports can be generated using the corresponding reporting scripts:

```bash
python generate_cross_validation_report.py
python generate_threshold_report.py
python generate_cross_dataset_report.py
python generate_label_sensitivity_report.py
python generate_statistical_comparison_report.py
```

Depending on the analysis, these scripts generate:

* CSV results;
* summary tables;
* Markdown reports; and
* research figures.

---

## Experiment Orchestration

Selected research-analysis stages can be executed sequentially through:

```bash
python run_all_experiments.py
```

The orchestrator reads the configured experiment stages and executes the enabled stages sequentially.

A dry run can be performed using:

```bash
python run_all_experiments.py --dry-run
```

This allows the configured pipeline to be inspected without executing the experiments.

The orchestration process also generates a pipeline execution manifest for reproducibility.

---

## Reproducibility

Reproducibility was an important design requirement throughout the implementation.

The project includes:

* configuration-driven experiments;
* fixed random states where applicable;
* repeated stratified cross-validation;
* automated testing;
* independent experimental outputs;
* automated report generation;
* feature-set comparisons;
* model comparisons;
* cross-dataset evaluation;
* label-sensitivity analysis;
* statistical significance testing; and
* experiment execution manifests.

---

## Technologies

The implementation primarily uses:

* Python
* PyTorch
* Hugging Face Transformers
* Scikit-learn
* Pandas
* NumPy
* Matplotlib
* PyTest

---

## Important Research Limitation

The mindfulness-intervention labels used in this research are **synthetically generated**.

They are derived from engineered characteristics including:

```text
Emotion Drift Score
Flow Variability
Distress Count
Coping Count
```

Some of these characteristics are also represented within the features supplied to the classifiers.

Consequently, high classification performance should primarily be interpreted as evidence that the models can **recover the engineered intervention heuristic**.

The results do **not** establish:

* clinical validity;
* mental-health diagnosis;
* validated psychological-risk prediction;
* clinical effectiveness of mindfulness interventions; or
* clinically validated intervention timing.

External validation using longitudinal data containing independently observed outcomes would be required before making such claims.

---

## Ethical and Intended Use

This repository was developed for **academic research**.

It is not intended to replace professional mental-health assessment or treatment.

The software should not be used to:

* diagnose mental-health conditions;
* make clinical decisions;
* assess an individual's psychological safety;
* determine treatment; or
* automatically deliver clinical interventions.

The datasets used by the research consist of task-oriented conversations and are used as experimental sources for investigating temporal emotion modelling.

---

## Citation

If you use this implementation in academic work, please cite the associated Master's dissertation:

```bibtex
@mastersthesis{wani2026temporal,
  author = {Wani, Sudhir},
  title  = {Temporal Emotion Shift Modelling for Just-in-Time Mindfulness Interventions Using Fine-Grained Affective Signals},
  school = {Liverpool John Moores University},
  year   = {2026}
}
```

Please also cite the original datasets and pretrained models where appropriate.

---

## Third-Party Data and Licences

The datasets used by this project remain subject to their respective licences and terms of use.

The repository does not claim ownership of:

* ABCD;
* MultiWOZ 2.4;
* Taskmaster;
* GoEmotions; or
* pretrained Hugging Face models.

Users are responsible for reviewing the licences and usage conditions of these resources before using or redistributing them.

---

## Software Licence

The source code in this repository can be released under the **MIT License**.

A separate `LICENSE` file should be included in the repository if this licensing option is adopted.

The software licence applies only to the original source code in this repository and does not replace or override the licences of third-party datasets, models or libraries.

---

## Author

**Sudhir Wani**

MSc Artificial Intelligence and Machine Learning
Liverpool John Moores University

---

## Repository

https://github.com/sudhirswani/emotiondrift

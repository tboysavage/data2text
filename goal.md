

The core DS4Humans idea is: **start from the stakeholder problem, then decide what question the data can answer.** DS4Humans emphasizes that data science is not about maximizing accuracy by default; it is about using data to solve a stakeholder’s problem. ([DS4Humans][1]) The Data Science Memo format is also designed to communicate a specific takeaway to a stakeholder in about 4–6 pages, beginning with an executive summary and decisions to be made. ([Duke MIDS][2])

# General DS4Humans-style data science memo structure

## 1. Stakeholder and decision context

Define who the memo is for and what decision they need to make.

This keeps the memo from becoming “I explored a dataset” and turns it into “I used data to help someone decide something.”

## 2. Executive Summary / TL;DR

State the main takeaway immediately. Do not hide the conclusion until the end. The DSM guidance says the summary should include the motivating problem, what the project does, how it helps, and the key takeaway. ([Duke MIDS][2])

## 3. Decisions to be made

List the specific decisions the stakeholder should make after reading the memo.

For example:

| Dataset type    | Possible stakeholder decision                    |
| --------------- | ------------------------------------------------ |
| Health data     | Which patients need follow-up?                   |
| Sales data      | Which customers/products/regions need attention? |
| Education data  | Which students/programs need support?            |
| Finance data    | Which transactions/accounts need review?         |
| Operations data | Which process bottlenecks should be prioritized? |
| Survey data     | Which population groups differ meaningfully?     |

## 4. Motivating problem

Explain the real-world issue before describing the dataset.

A DS4Humans memo should not begin with “This dataset has 920 rows.” It should begin with the problem the analysis is trying to help solve.

## 5. Data and measurement

Describe the dataset, unit of observation, outcome variables, key features, and measurement limitations.

This section answers:

| Question                       | Example                                                                           |
| ------------------------------ | --------------------------------------------------------------------------------- |
| What is one row?               | One person, transaction, school, product, county, event, etc.                     |
| What is the outcome?           | Disease status, purchase amount, graduation, churn, emissions, score, delay, etc. |
| What are the predictors?       | Demographics, behaviors, location, time, product features, exposure, etc.         |
| What is missing or suspicious? | Missing values, duplicates, impossible values, biased sample, outdated fields     |

## 6. Data science question

This is the most important DS4Humans section.

The memo should classify the question type:

| Question type          | Use when the memo asks…                      | Typical output                                 |
| ---------------------- | -------------------------------------------- | ---------------------------------------------- |
| **Descriptive**        | What is happening? How do groups differ?     | Tables, plots, summaries                       |
| **Passive-predictive** | Can we predict an unknown or future outcome? | Model, scores, classification, ranking         |
| **Causal**             | What would happen if we changed something?   | Estimated effect, assumptions, research design |

DS4Humans explicitly separates data science questions into descriptive, passive-predictive, and causal questions because the type of question determines the right tools and what counts as a good answer. ([DS4Humans][3])

## 7. Analysis and findings

Present the 2–4 most important findings. Each finding should answer the stakeholder’s question, not just show a chart.

Good format:

> **Finding 1:** [Plain-English claim]
> Evidence: [Figure/table/model output]
> Interpretation: [Why this matters for the stakeholder]

## 8. Model or method, if relevant

Use this section only when the memo uses a model.

For descriptive projects, this may be simple summary statistics or visualization.

For predictive projects, include metrics such as accuracy, recall, precision, specificity, ROC-AUC, RMSE, MAE, or calibration depending on the outcome.

For passive-prediction projects, DS4Humans emphasizes that the key issue is not only accuracy, but how to balance false positives and false negatives in the real-world context. ([DS4Humans][4])

## 9. Validity, uncertainty, and limitations

Explain how much the stakeholder should trust the result.

This should include:

| Validity issue                | What to check                                              |
| ----------------------------- | ---------------------------------------------------------- |
| Data quality                  | Missingness, duplicates, impossible values                 |
| Measurement validity          | Whether variables actually measure the concept of interest |
| Internal validity             | Whether the analysis supports the claim being made         |
| External validity             | Whether results generalize beyond this dataset             |
| Fairness/subgroup performance | Whether results differ across important groups             |
| Causal validity               | Whether causal language is justified                       |

## 10. Recommendation

Give a clear action recommendation.

This should not say only “more research is needed.” It should say what the stakeholder should do now, what they should not do, and what evidence would be needed before going further.

## 11. Appendix

Put technical details here: code, cleaning rules, extra plots, full model results, robustness checks, and data dictionary.

# Dataset-neutral full memo template

```markdown
# Data Science Memo: [Short Descriptive Title]

## Stakeholder
**Primary stakeholder:** [Who will use this analysis?]  
**Stakeholder goal:** [What problem are they trying to solve?]  
**Decision context:** [What decision, action, or judgment does this memo support?]  
**Technical background:** [Non-technical / moderately technical / technical]

---

## Executive Summary / TL;DR

[Start with the real-world problem, not the dataset.]

This memo analyzes [dataset/source/topic] to help [stakeholder] decide [decision]. The analysis focuses on [descriptive / predictive / causal / mixed] questions about [main outcome or phenomenon].

The main finding is that [1–2 sentence takeaway]. This matters because [explain practical implication]. Based on the evidence, I recommend [main recommendation]. However, this recommendation should be interpreted with caution because [main limitation or uncertainty].

---

## Decisions to Be Made

After reading this memo, the stakeholder should decide:

1. [Decision 1: action, policy, business choice, prioritization, or deployment decision]
2. [Decision 2: how to use or not use the analysis]
3. [Decision 3: what additional data, validation, or monitoring is needed]

---

## Motivating Problem

[Describe the substantive problem.]

The stakeholder faces [problem]. This problem matters because [cost, risk, opportunity, fairness issue, operational burden, social impact, etc.]. Data may help by [summarizing patterns / identifying high-risk cases / estimating effects / prioritizing resources / monitoring trends].

This memo does not aim to analyze data for its own sake. It uses the data to answer a question that can help the stakeholder make a better decision.

---

## Data and Measurement

### Dataset Overview

The analysis uses [dataset name/source]. The unit of observation is [one row represents what?].

| Element | Description |
|---|---|
| Unit of observation | [Person, transaction, product, county, event, organization, time period, etc.] |
| Number of observations | [N] |
| Number of variables | [K] |
| Time period | [Dates, if applicable] |
| Population represented | [Who/what is included?] |
| Outcome variable(s) | [Main dependent variable or target] |
| Key explanatory variables | [Important predictors/features/groups] |

### Measurement Choices

The main outcome is defined as:

> **Outcome:** [Outcome name]  
> **Definition:** [How it is measured or constructed]  
> **Interpretation:** [What higher/lower values mean]

Important transformations:

| Variable | Original form | Transformed form | Reason |
|---|---|---|---|
| [Variable 1] | [Original] | [Transformed] | [Why] |
| [Variable 2] | [Original] | [Transformed] | [Why] |

### Data Quality Issues

| Issue | Why it matters | How handled |
|---|---|---|
| Missing values | [Possible bias or loss of information] | [Imputation, exclusion, flagging, sensitivity check] |
| Duplicates | [Could overcount observations] | [Deduplication rule] |
| Outliers/impossible values | [Could distort results] | [Checked, winsorized, removed, retained with explanation] |
| Sample limitations | [May not generalize] | [Discussed under validity] |
| Measurement limitations | [Variable may not capture concept perfectly] | [Caution in interpretation] |

---

## Data Science Question

This memo answers the following question:

> **Main question:** [Write the main data science question in plain English.]

Question type:

| Type | Does this memo answer it? | Explanation |
|---|---|---|
| Descriptive | [Yes/No] | [Does the memo describe patterns, differences, trends, or relationships?] |
| Passive-predictive | [Yes/No] | [Does the memo predict an unknown/future outcome for individual observations?] |
| Causal | [Yes/No] | [Does the memo estimate the effect of an action, treatment, exposure, or intervention?] |

This distinction matters because different question types require different evidence. A descriptive question can be answered with summaries and visualizations. A predictive question requires out-of-sample performance evaluation. A causal question requires a credible research design and assumptions.

---

## Analytical Approach

The analysis proceeds in four steps:

1. **Data validation:** Check missingness, duplicates, impossible values, and variable definitions.
2. **Descriptive analysis:** Summarize the outcome and key variables.
3. **Modeling or estimation:** Use [method/model], if appropriate.
4. **Validity assessment:** Evaluate uncertainty, generalizability, and limitations.

Methods used:

| Method | Purpose | Output |
|---|---|---|
| Summary statistics | Understand basic patterns | Tables, averages, counts |
| Visualization | Compare groups/trends | Bar charts, scatterplots, histograms, line charts |
| Statistical model | Estimate relationships or predictions | Coefficients, predictions, performance metrics |
| Robustness checks | Test sensitivity | Alternative specifications or samples |

---

## Main Findings

## Finding 1: [Plain-English finding]

[Explain the finding in stakeholder language.]

**Evidence:**  
[Insert table, chart, or statistic.]

**Interpretation:**  
[Explain what this means and why it matters.]

**Stakeholder implication:**  
[Explain what the stakeholder should do or think differently because of this finding.]

---

## Finding 2: [Plain-English finding]

[Explain the finding.]

**Evidence:**  
[Insert figure/table/model output.]

**Interpretation:**  
[Explain practical meaning.]

**Stakeholder implication:**  
[Connect to decision.]

---

## Finding 3: [Plain-English finding]

[Explain the finding.]

**Evidence:**  
[Insert figure/table/model output.]

**Interpretation:**  
[Explain practical meaning.]

**Stakeholder implication:**  
[Connect to decision.]

---

## Optional Section: Predictive Model Results

Use this section only if the memo includes prediction.

The model predicts:

> [Outcome being predicted]

Model performance:

| Model | Main metric | Secondary metric | Interpretation |
|---|---:|---:|---|
| Baseline model | [Value] | [Value] | [Naive benchmark] |
| Model 1 | [Value] | [Value] | [Interpretation] |
| Model 2 | [Value] | [Value] | [Interpretation] |

### Error Tradeoff

If the model classifies observations, define the consequences of different mistakes:

| Error type | Meaning in this context | Consequence |
|---|---|---|
| False positive | [Predicted yes, actually no] | [Cost or harm] |
| False negative | [Predicted no, actually yes] | [Cost or harm] |

Threshold comparison:

| Threshold | True positives | False positives | True negatives | False negatives | Practical meaning |
|---:|---:|---:|---:|---:|---|
| Low threshold | ___ | ___ | ___ | ___ | Catches more positives but creates more false alarms |
| Medium threshold | ___ | ___ | ___ | ___ | Balances both error types |
| High threshold | ___ | ___ | ___ | ___ | Creates fewer false alarms but misses more positives |

Recommended threshold: [threshold]  
Reason: [connect to stakeholder priorities]

---

## Optional Section: Causal Interpretation

Use this section only if the memo makes a causal claim.

The causal question is:

> What is the effect of [treatment/action/exposure] on [outcome] for [population]?

| Causal element | Definition |
|---|---|
| Treatment/action | [D] |
| Outcome | [Y] |
| Population | [Who/what is affected] |
| Comparison group | [What is the counterfactual or control group?] |
| Identification strategy | [Experiment, difference-in-differences, matching, fixed effects, regression discontinuity, etc.] |

Key assumptions:

1. [Assumption 1]
2. [Assumption 2]
3. [Assumption 3]

Causal conclusion:

> Under these assumptions, the estimated effect is [effect]. If these assumptions fail, the result should be interpreted as association rather than causation.

---

## Validity, Uncertainty, and Limitations

The main limitations are:

| Concern | Why it matters | Effect on interpretation | Recommended response |
|---|---|---|---|
| Data quality | [Issue] | [How it may bias results] | [Check/fix] |
| Sample coverage | [Issue] | [Generalizability concern] | [Collect/validate on new data] |
| Measurement | [Issue] | [Concept may be imperfectly measured] | [Improve variable definition] |
| Model validity | [Issue] | [Overfitting/calibration/performance concern] | [Cross-validation/test set] |
| Causal validity | [Issue] | [Association may not imply causation] | [Use stronger design] |
| Fairness/subgroups | [Issue] | [Uneven performance or impact] | [Evaluate by group] |

Overall confidence in the findings: [High / Medium / Low]

Reason:

> [Explain confidence level in 2–4 sentences.]

---

## Recommendation

Based on the analysis, I recommend that [stakeholder] should:

1. [Recommended action]
2. [Recommended use of the analysis]
3. [Recommended next validation step]

I do **not** recommend:

1. [Action the stakeholder should avoid]
2. [Overclaim or misuse to avoid]

The most important next step is [specific next step], because [reason].

---

## Appendix

### A. Data Dictionary

| Variable | Meaning | Type | Notes |
|---|---|---|---|
| [Variable] | [Meaning] | [Numeric/categorical/date/text] | [Notes] |

### B. Cleaning Rules

| Step | Rule | Reason |
|---|---|---|
| Missing values | [Rule] | [Reason] |
| Outliers | [Rule] | [Reason] |
| Duplicates | [Rule] | [Reason] |
| Transformations | [Rule] | [Reason] |

### C. Additional Results

[Extra plots, tables, robustness checks, model diagnostics.]

### D. Reproducibility

Code file: [Notebook/script name]  
Data file: [Dataset name]  
Software: [Python/R/version/packages]  
Random seed: [Seed, if applicable]
```

# How to adapt the template to any dataset

Use this rule:

| If your dataset has…      | Your memo should emphasize…                                 |
| ------------------------- | ----------------------------------------------------------- |
| No clear outcome variable | Descriptive patterns, segmentation, anomalies, data quality |
| A clear outcome variable  | Prediction, classification, ranking, or explanation         |
| Time periods              | Trends, seasonality, before/after comparisons               |
| Geographic units          | Maps, regional variation, spatial inequality                |
| Groups or demographics    | Group comparisons and fairness checks                       |
| A treatment/intervention  | Causal framing, assumptions, comparison groups              |
| Business/customer data    | Prioritization, churn, value, targeting, operations         |
| Survey data               | Measurement, representativeness, group differences          |
| Text data                 | Classification, themes, topic summaries, sentiment          |
| Image/audio data          | Labeling, classification, model performance, error analysis |

The most general title should be something like:

> **Data Science Memo: Using [Dataset/Domain] Data to Support [Stakeholder Decision]**

Examples:

| Dataset            | Better memo title                                                |
| ------------------ | ---------------------------------------------------------------- |
| Heart disease data | Using Patient Data to Support Clinical Risk Prioritization       |
| Sales data         | Using Sales Data to Identify Revenue Growth Opportunities        |
| Student data       | Using Education Data to Identify Students Needing Support        |
| Housing data       | Using Housing Data to Understand Price Variation                 |
| Traffic data       | Using Transportation Data to Prioritize Congestion Interventions |
| Survey data        | Using Survey Data to Understand Public Attitudes                 |
| Customer data      | Using Customer Data to Predict Churn and Prioritize Retention    |

So the fully general version is:

> **This memo uses [data] to help [stakeholder] decide [decision] by answering [descriptive / predictive / causal] questions about [outcome or phenomenon].**

[1]: https://ds4humans.com/20_problems_to_questions/10_solving_the_right_problem.html "Solving Problems — Solving Problems With Data"
[2]: https://dukemids.com/data_science_skills/data_science_memos.html "Data Science Memos — Duke MIDS"
[3]: https://ds4humans.com/30_questions/00_solving_problems_by_answering_questions.html?utm_source=chatgpt.com "Idea 2: Solving Problems by Answering Questions"
[4]: https://ds4humans.com/30_questions/24_passive_internal_errors.html?utm_source=chatgpt.com "The Right Way To Be Wrong — Solving Problems With Data"

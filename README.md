# Clinical Trial Registry Analysis: Feasibility and Recruitment

When assessing an investigator site for a clinical trial, knowing how many patients have a particular condition is only part of the answer. Protocol eligibility, competing studies, patient willingness, recruitment timelines and site capacity all affect how many of those patients can be enrolled.

Having worked at investigator sites, I wanted to explore how public registry data could help with the initial feasibility assessment. I also wanted to apply the data analysis and machine learning skills I learnt during my data science bootcamp to a problem within my own field.

This project examines the trial landscape, investigates ways of finding related studies, and tests whether registry characteristics can distinguish completed studies from those with other recorded statuses.

## Data and scope

I used the [chemNLP/clinical-trials-v2 dataset](https://huggingface.co/datasets/chemNLP/clinical-trials-v2), derived from ClinicalTrials.gov, and extracted the first 5,000 XML records from a pinned dataset revision. All 5,000 records have a source snapshot dated **20 September 2023**.

The revised extraction retains the original enrolment and date attributes and stores trial-country, trial-condition and facility information in separate tables. All 5,000 NCT IDs are unique. The sampled records include 5,738 trial-country pairs, 9,425 trial-condition pairs and 18,310 facility entries.

This is an archived convenience sample, not a random selection from the registry or a description of today's trial landscape. In particular, 3,289 studies (65.8%) had a recorded start year of 2022. This sampling concentration affects how the distribution of trial statuses should be interpreted.

## Findings

### 1. Research activity and potential competition for patients

![Most frequently recorded registry statuses](figures/registry_status.png)

A total of 3,121 studies (62.4%) were recorded as recruiting or not yet recruiting. Among the 600 records specifically labelled Phase 2 or Phase 3, 445 (74.2%) were in those two recruitment statuses.

Phase 1 had a larger proportion of studies recorded as completed, although many Phase 2 and Phase 3 studies were still ongoing at the time of the registry snapshot. A comparison of the observed statuses cannot establish that one phase is more likely to complete.

I would use a recruiting or not-yet-recruiting status as an initial filter for potential competition. Two studies in the same therapeutic area may not target the same eligible patients or recruit in the same location at the same time. The aggregate counts therefore need to be narrowed to the intended protocol before they become useful in feasibility.

### 2. Enrolment figures require context

Across 4,925 positive recorded enrolment figures, the median was 78 and the mean was around 3,479. The largest value, 5,341,584, belonged to an observational study.

The revised parser distinguishes anticipated from actual enrolment:

| Study type | Enrolment type | Positive records | Median |
|---|---|---:|---:|
| Interventional | Anticipated | 2,553 | 70 |
| Interventional | Actual | 1,132 | 51 |
| Observational | Anticipated | 723 | 150 |
| Observational | Actual | 348 | 106 |

![Positive enrolment figures by recorded enrolment type](figures/enrollment_distribution.png)

The anticipated and actual figures represent different groups of studies, not paired recruitment targets and achievements. The difference between the interventional medians cannot be interpreted as a recruitment shortfall.

For site-level recruitment planning, I would use historical screening and enrolment rates from comparable protocols, taking into account the number of active sites, patient eligibility and recruitment duration.

### 3. A more focused feasibility question

I used an illustrative Phase 2/3 interventional trial in type 2 diabetes in Malaysia to see how the broad registry landscape could be narrowed down.

An initial search using a small number of condition phrases identified 43 trials. Reviewing the structured condition labels revealed other variants, such as "Diabetes Mellitus, Type 2" and "Type2Diabetes". A broader explicit alias search found 98 records.

| Search stage | Unique studies remaining |
|---|---:|
| Expanded type 2 diabetes condition aliases | 98 |
| Interventional studies | 80 |
| Phase 2, Phase 2/3 or Phase 3 | 10 |
| Recruiting or not yet recruiting | 5 |
| Listed in Malaysia | 0 |

Before applying the Malaysia filter, the five candidate records were listed in China (three), Australia (one) and Egypt (one). All had anticipated enrolment figures. The titles also indicated different study questions, including renal decline and diabetic neuropathy, reinforcing the need to read the individual protocols.

The zero result is specific to this small archived sample. It does not indicate that there are no competing diabetes trials in Malaysia.

Across the entire sample, Malaysia was listed in 23 studies, with 59 facility entries. Of these entries, 32 did not specify a facility-level status. Trial-level recruitment status alone is therefore insufficient to determine whether a particular local site is recruiting.

The search can be reproduced in both Python and SQL using the same condition aliases, phases, recruitment statuses and target country.

### 4. Can study text help find clinically related trials?

I compared traditional TF-IDF retrieval against MiniLM sentence embeddings using 4,980 usable trial summaries. The expanded structured condition matches served as a limited reference set.

| Retrieval method | Matching reference records in top 10 | In top 20 | In top 50 |
|---|---:|---:|---:|
| TF-IDF | 9 | 12 | 30 |
| MiniLM | 8 | 16 | 36 |

Interestingly, only five of the top 20 records overlapped between the two methods. MiniLM recovered more reference records at the larger search depth, while TF-IDF performed slightly better among the first ten.

The condition labels are not a clinician-validated relevance set, and matching a diagnosis is not equivalent to matching a protocol. I would use the two approaches to surface records for review, then check their indications, eligibility requirements, interventions and locations.

I also explored clustering and a separate text-based status classifier in the [NLP notebook](notebooks/02_nlp_text_analytics.ipynb). The clustering showed limited separation, while the text classifier did not outperform a majority-class baseline on accuracy. I have not interpreted sentiment labels or general-purpose named entities as measures of recruitment feasibility.

### 5. Machine learning: recorded status, not future trial completion

I compared statistical and tree-based classifiers to determine whether structured registry fields could distinguish the 1,301 records labelled Completed from the other 3,699 records. The latter include trials that were still recruiting, not only discontinued studies.

An important finding was that all 1,301 completed records had an enrolment type of Actual, while none of the anticipated-enrolment records was completed. A model using enrolment type could learn a feature closely associated with an already-recorded status, without helping to assess a trial before recruitment. I excluded enrolment type from the models.

Using a stratified test set of 1,000 records (260 completed):

| Model | Accuracy | Completed recall | Completed F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Majority class | 74.0% | 0.0% | 0.000 | 0.500 |
| Logistic regression | 56.5% | 73.5% | 0.468 | 0.647 |
| Random forest | 63.7% | 55.0% | 0.441 | 0.660 |
| XGBoost, baseline | 75.0% | 8.8% | 0.155 | 0.700 |
| XGBoost, tuned | 63.6% | 66.5% | 0.487 | 0.708 |

![Model accuracy compared with completed-class recall and F1](figures/structured_model_comparison.png)

Baseline XGBoost correctly identified only 23 of the 260 completed records despite 75.0% accuracy. The tuned model identified 173 completed records but produced 277 false positives. Tuning for ROC-AUC improved discrimination at the expense of classification accuracy and precision.

When the snapshot enrolment figure was removed from the tuned configuration, ROC-AUC fell from 0.7077 to 0.6451. Enrolment was also the strongest variable in the held-out permutation analysis.

These findings show that a model may depend on information that changes as a trial progresses. I would not use the classifier to forecast recruitment or decide whether a proposed study is feasible. A prospective model would require historical snapshots, a defined recruitment outcome, appropriate pre-recruitment features and validation over time.

## Where the registry fits into a feasibility assessment

For an actual protocol, I would repeat a focused search on the current registry. I would then assess the overlapping eligible patient populations, recruitment periods and locations of the relevant studies. The resulting records could help identify potential competition and institutions with research experience.

A site assessment would still require local disease and eligible patient estimates, historical screening and recruitment performance, investigator and staffing capacity, site activation timelines and existing study commitments. Those are not available in this dataset.

## Notebooks

| Notebook | Main question and methods |
|---|---|
| [01 - Data acquisition and EDA](notebooks/01_data_acquisition_and_eda.ipynb) | XML extraction, data quality, phase, enrolment, geography and an illustrative feasibility search |
| [02 - NLP and text analytics](notebooks/02_nlp_text_analytics.ipynb) | Finding related studies; TF-IDF, MiniLM, clustering and text classification |
| [03 - Machine learning](notebooks/03_machine_learning_models.ipynb) | Classification of recorded status; baselines, preprocessing pipelines, cross-validation, XGBoost, sensitivity analysis and SHAP |
| [04 - SQL analytics](notebooks/04_sql_analytics.ipynb) | Relational schema, joins, conditional aggregation, CTEs, window functions and parameterised feasibility queries |
| [SQL query library](notebooks/04_sql_analytics.sql) | Read-only queries used directly in notebook 04 |

The executed notebooks contain the outputs from the revised analysis. Selected result tables are in [outputs/](outputs/), and the pinned source and NCT ID fingerprint are recorded in [the source manifest](outputs/source_manifest.json).

### Reproduce the analysis

The revised workflow was tested with Python 3.12 on CPU. From the repository root (or the extracted project folder):

```bash
python -m pip install -r requirements.txt
```

For a CPU-only PyTorch installation, you can first install the matching CPU wheel using the PyTorch CPU package index. Open the notebooks in Jupyter (e.g. after installing JupyterLab) and run them in order from the repository root or notebooks directory.

Notebook 01 retrieves and verifies the pinned source shard, creates the processed CSV tables and sets the manifest used by the remaining notebooks. The first semantic run of notebook 02 downloads the pinned MiniLM model. Set `RUN_SEMANTIC = False` if you only want to run the lexical baseline; MiniLM results will then be omitted. Notebook 04 creates the local SQLite database.

Generated raw data, processed data, embeddings and the SQLite database are kept in `data/` and are excluded from version control.

---

**Nadia Rozman** | Independent portfolio project, originally developed March 2026

[GitHub](https://github.com/NadiaRozman) · [LinkedIn](https://www.linkedin.com/in/nadia-rozman-4b4887179/)

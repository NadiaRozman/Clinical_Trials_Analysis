# Clinical Trials Analysis: Exploring Registry Data for Feasibility Insights

> **Objective:** To explore what public clinical trial registry data can tell us about the trial landscape, and whether selected study characteristics can distinguish studies currently recorded as completed.
>
> **Short answer:** Registry data provides a useful first view of research activity, but the tuned XGBoost model identified only 16.54% of completed studies in the test set. Its performance is not sufficient to support feasibility decisions.

## Project Overview

Clinical trial feasibility involves assessing whether a proposed study can be conducted successfully, considering factors such as the existing trial landscape, study characteristics, geographical distribution, patient recruitment requirements and operational capacity.

This project explores how publicly available clinical trial registry data can be analysed to identify patterns that may be relevant to clinical trial planning and feasibility assessment.

Using a dataset derived from [ClinicalTrials.gov](https://clinicaltrials.gov/), I examined 5,000 clinical trial records through exploratory data analysis, natural language processing, machine learning and SQL.

The analysis focused on understanding the distribution of registered studies, examining differences in trial characteristics and completion status, and exploring whether selected study characteristics could help distinguish completed studies from those with other registry statuses.

The project also considers the limitations of using registry data for feasibility assessment, particularly when translating broad trial-level information into decisions about individual sites and their recruitment potential.

## Key Questions

The analysis was guided by the following questions:

1. What does the clinical trial landscape look like across study status, phase, study type and geographical location?
2. How do enrollment figures vary, and what does this tell us about the characteristics of studies in the dataset?
3. Are there differences in completion status across trial phases and other study characteristics?
4. Can information from trial summaries be used to explore common themes and classify study descriptions?
5. How well can selected trial characteristics distinguish completed studies from those with other registry statuses?
6. How could these findings contribute to clinical trial feasibility research, and what information would still be needed for site-level assessment?

## Key Findings

### 1. Most records were recruiting or completed studies

Of the 5,000 records analysed, the largest group was currently listed as recruiting, followed by completed studies.

| Registry status | Number of studies | Percentage |
|---|---:|---:|
| Recruiting | 2,386 | 47.72% |
| Completed | 1,301 | 26.02% |
| Not yet recruiting | 735 | 14.70% |
| Active, not recruiting | 295 | 5.90% |
| Enrolling by invitation | 135 | 2.70% |
| Withdrawn | 52 | 1.04% |
| Terminated | 42 | 0.84% |
| Suspended | 21 | 0.42% |
| Withheld | 15 | 0.30% |
| Unknown status | 10 | 0.20% |
| Available | 5 | 0.10% |
| Approved for marketing | 1 | 0.02% |
| No longer available | 1 | 0.02% |
| Temporarily not available | 1 | 0.02% |

Recruiting and not-yet-recruiting studies together account for a substantial proportion of the dataset. This provides a snapshot of studies that were either actively recruiting or preparing to recruit at the time represented by their registry records.

From a feasibility perspective, this type of information can help identify the level of research activity within a particular therapeutic area or geographical market. It can also provide an initial indication of the number of studies that may be competing for similar patient populations.

However, registry status alone does not establish whether two studies are competing for the same patients. That requires further examination of their indications, eligibility criteria, locations and recruitment periods.

### 2. Enrollment figures showed substantial variation

The recorded enrollment figures showed a considerable difference between the mean and median:

| Measure | Enrollment |
|---|---:|
| Median | 78 |
| Mean | 3,479 |
| Maximum | 5,341,584 |

The mean was substantially higher than the median, indicating a highly skewed distribution. A relatively small number of studies with very large enrollment figures increased the average, while the median of 78 provides a more representative measure of the typical study in this dataset.

This distinction matters when interpreting enrollment figures. Using the mean alone would give a misleading impression of the enrollment size of a typical clinical trial.

The dataset did not retain the enrollment type, so the figures cannot be reliably separated into planned and actual enrollment. They should therefore be interpreted as recorded registry values rather than a consistent measure of recruitment performance.

For feasibility assessment, enrollment figures should be considered alongside study phase, design, indication and recruitment duration. A study with several thousand participants may have very different operational requirements from a smaller early-phase study.

### 3. Trial representation varied across phases

A large proportion of the records did not have a clearly specified clinical trial phase. Of the 5,000 records, 3,599 (71.98%) were recorded as unknown or not applicable.

Among the records with a specified phase, Phase 2 and Phase 1 studies were the most represented.

This distribution needs to be interpreted carefully because the dataset includes different study types, and not all registered studies are assigned a conventional clinical development phase.

The SQL analysis also examined the proportion of studies currently recorded as completed across selected phases.

| Trial phase | Total studies | Completed | Percentage completed |
|---|---:|---:|---:|
| Phase 1 | 382 | 126 | 32.98% |
| Phase 4 | 186 | 51 | 27.42% |
| Early Phase 1 | 64 | 11 | 17.19% |
| Phase 2/3 | 46 | 6 | 13.04% |
| Phase 1/2 | 123 | 15 | 12.20% |
| Phase 3 | 216 | 23 | 10.65% |
| Phase 2 | 384 | 35 | 9.11% |

These figures represent the proportion of records currently labelled as completed within each phase in this dataset. They should not be interpreted as the probability that a study will eventually complete.

The differences are useful for describing the dataset, but they do not establish that one phase is more likely to complete than another. Study design, recruitment requirements, duration and other factors would need to be considered before drawing conclusions about trial completion.

### 4. Geographical distribution provides an initial view of research activity

The dataset includes country information for registered studies, allowing geographical patterns in research activity to be explored.

However, country-level counts need to be interpreted carefully. A study conducted across multiple countries may appear in more than one country's count, depending on how its locations are recorded.

Geographical distribution can provide a starting point for understanding where research activity is concentrated. It does not establish patient availability, site capacity or recruitment speed.

For feasibility assessment, country-level registry information would need to be combined with epidemiological data, patient population estimates and site-level recruitment information.

### 5. Trial summaries contain information that can be explored using NLP

The natural language processing analysis examined the brief summaries of clinical trials to explore how text-based information could be used alongside structured registry fields.

The notebook loaded 2,303 records from the processed dataset. The reason for the difference between this number and the 5,000 records used in the initial analysis has not yet been established. After excluding records without a usable brief summary, 2,292 records remained for the text analysis.

The work included:

- **TF-IDF and Logistic Regression:** Used to examine whether text-based features could distinguish completed studies from other registry statuses.
- **Sentence embeddings:** MiniLM embeddings were generated from 500 trial summaries to represent their semantic content and explore similarities between study descriptions.
- **Text clustering:** K-means clustering was applied to the sentence embeddings to group summaries with similar textual characteristics.
- **Zero-shot classification:** BART was tested on a small sample of summaries to explore classification without training a model on labelled examples.
- **Named entity recognition and sentiment analysis:** General-purpose language models were tested to assess their applicability to clinical trial descriptions.

The TF-IDF classification model achieved an accuracy of 65.36% and an ROC-AUC of 0.6906.

These results suggest that trial summaries contain some information associated with registry status, but text classification alone was not sufficiently accurate to make reliable predictions.

The NLP exercises also highlighted an important consideration: general-purpose language models may not recognise clinical terminology and research-specific context accurately. Their outputs need to be evaluated before being used for clinical research applications.

### 6. Machine learning showed limited ability to distinguish completed studies

The machine learning analysis examined whether selected structured trial characteristics could distinguish studies currently labelled as completed from those with other registry statuses.

The dataset contained 4,977 records after removing observations with missing values in the selected modelling features. Completed studies were treated as the positive class, while all other registry statuses were grouped into the comparison class.

Several models were evaluated, including Logistic Regression, Random Forest and XGBoost.

The tuned XGBoost model produced the following results in the original implementation:

| Evaluation metric | Result |
|---|---:|
| Accuracy | 74.60% |
| Precision | 54.43% |
| Recall | 16.54% |
| F1-score | 25.37% |
| ROC-AUC | 0.6822 |

Although the model achieved an accuracy of 74.60%, this needs to be considered in the context of class imbalance. Approximately 73.9% of the modelling dataset belonged to the non-completed class, meaning that accuracy alone does not demonstrate strong predictive performance.

The recall of 16.54% was particularly low. The model identified only a small proportion of the studies that were actually labelled as completed in the test set.

The ROC-AUC of 0.6822 indicates some ability to distinguish between the two classes, but the overall performance was modest.

The findings suggest that the selected registry variables, in their original implementation, do not provide a sufficiently strong basis for identifying completed studies reliably. Subsequent review also identified feature-engineering issues affecting the sponsor and keyword variables. The reported model results have not been rerun following those findings and should be treated as preliminary.

There is also an important distinction between classifying a study's current registry status and predicting its future outcome. This analysis addresses the former. It does not establish whether a newly planned trial will complete successfully.

## Relevance to Clinical Trial Feasibility

The analysis demonstrates several ways in which registry data can contribute to an initial understanding of the clinical trial landscape.

**Understanding the competitive landscape**

Trial status, phase and geographical distribution can help identify where research activity is concentrated. When combined with therapeutic area and recruitment information, these fields can support an initial review of potentially competing studies.

**Understanding enrollment figures**

The wide variation in enrollment figures shows why study-level context matters. They should be assessed in relation to the study design, phase, indication and recruitment period rather than interpreted as standalone measures.

**Identifying patterns across study characteristics**

Comparing trial characteristics and registry status can help generate questions for further investigation. These patterns may be useful during early study planning, but they should not be treated as evidence of future trial success.

**Using structured and unstructured data together**

Registry databases contain both structured fields, such as phase and enrollment, and descriptive text, such as study summaries. Combining these sources may provide a broader view of trial characteristics than relying on either type of information alone.

In practice, registry analysis would be one part of a wider feasibility assessment. Additional information would be required to assess whether an individual investigator site could recruit the required number of eligible participants.

For example, site-level feasibility would also require consideration of:

- The estimated number of patients meeting the protocol's inclusion and exclusion criteria.
- Relevant patient populations and epidemiological data.
- Historical recruitment and enrolment performance at the site.
- Competing studies within the same indication and geographical area.
- Investigator experience, site resources and operational capacity.
- Recruitment timelines and the availability of eligible participants.

Clinical trial registry data can help establish the broader research landscape, but it cannot independently determine a site's actual recruitment potential.

## Data Source and Methodology

**Data source:** ClinicalTrials.gov-derived dataset, available through the Hugging Face dataset `chemNLP/clinical-trials-v2`.

The project retrieved 5,000 records using streaming mode. These were the first 5,000 records retrieved from the stream, rather than a randomly selected sample or a complete extraction of all registry records.

The XML-based records were converted into a structured tabular dataset. The initial parsing produced 30 fields, with an additional normalised phase field added during feature engineering, resulting in a final dataset of 5,000 records and 31 columns.

The processed dataset covered study information such as:

- Trial registration identifiers.
- Study title and brief summary.
- Recruitment status.
- Clinical trial phase.
- Study type.
- Enrollment.
- Lead sponsor and collaborators.
- Study locations and countries.
- Gender eligibility and other study characteristics.

The analysis was organised into four notebooks:

| Notebook | Focus | Main methods |
|---|---|---|
| 01 | Data acquisition and exploratory analysis | Data extraction, XML parsing, cleaning, descriptive statistics and visualisation |
| 02 | NLP and text analytics | TF-IDF, Logistic Regression, sentence embeddings, clustering, zero-shot classification and NLP model evaluation |
| 03 | Machine learning | Feature engineering, classification, model comparison, hyperparameter tuning and evaluation |
| 04 | SQL analytics | SQLite database creation, table joins, aggregation and querying |

## Limitations

Several limitations should be considered when interpreting the results.

**Dataset coverage:** The analysis used 5,000 records retrieved from a streaming dataset. It is not a random sample of all ClinicalTrials.gov registrations and should not be treated as a complete representation of the global clinical trial landscape.

**Registry data quality:** Missing, inconsistent or differently recorded fields may affect comparisons. In particular, a large proportion of records did not have a specified trial phase.

**Enrollment information:** The enrollment type was not retained during data processing. The figures cannot be consistently distinguished as planned or actual enrollment, limiting their interpretation as measures of recruitment performance.

**Sponsor classification:** A case mismatch in the industry sponsor label meant that the machine learning feature was recorded as zero for every study. This prevented the model from distinguishing industry-sponsored studies using that feature.

**Keyword feature engineering:** The original keyword feature treated every non-null value as an indication that keywords were present. Empty strings were therefore incorrectly counted as having keywords, affecting the representation of this variable in the model.

**NLP dataset discrepancy:** The NLP notebook loaded 2,303 records from the processed dataset, compared with the original 5,000 records. The reason for this difference has not yet been investigated.

**Cross-sectional status analysis:** The completion analysis describes the status recorded in the dataset. It does not track the full lifecycle of each study or establish its eventual outcome.

**NLP applicability:** Some NLP exercises used general-purpose models and relatively small samples. Their outputs are exploratory and should not be treated as validated clinical text classification.

**Machine learning limitations:** The classification model showed low recall and modest ROC-AUC. The target also grouped several different registry statuses into one comparison class. The sponsor and keyword feature-engineering issues further limit interpretation of the original results. In addition, registry fields may be updated over time, so the analysis does not establish that all selected features would have been available at the point of initial study planning.

**Site-level feasibility:** Registry data does not provide the patient-level information required to estimate the number of eligible participants available at a specific site. Additional epidemiological, healthcare and site performance data would be necessary.

## Repository Structure

```text
Clinical_Trials_Analysis/
│
├── notebooks/
│   ├── 01_data_acquisition_and_eda.ipynb
│   ├── 02_nlp_text_analytics.ipynb
│   ├── 03_machine_learning_models.ipynb
│   ├── 04_sql_analytics.ipynb
│   └── 04_sql_analytics.sql
│
├── requirements.txt
└── README.md
```

## Tools and Technologies

- **Python:** Data processing, analysis and modelling.
- **Pandas and NumPy:** Data manipulation and numerical analysis.
- **Matplotlib, Seaborn and Plotly:** Exploratory data visualisation.
- **Scikit-learn:** Text processing, classification, clustering and model evaluation.
- **Hugging Face Transformers:** Pre-trained NLP models and text classification.
- **Sentence Transformers:** Semantic representation of trial summaries.
- **XGBoost:** Gradient boosting classification.
- **SQLite:** Relational database creation and SQL analysis.
- **Jupyter Notebook:** Analysis workflow and documentation.

## Key Takeaways

1. **Registry data provides a useful starting point for feasibility research.** Study status, phase, enrollment and geographical information can help describe the existing trial landscape.

2. **Data quality affects the reliability of analysis.** Missing fields, inconsistent labels and feature-engineering issues can influence the findings and model performance.

3. **Current registry status is not a measure of future trial success.** The classification exercise distinguished studies recorded as completed from other statuses, rather than predicting eventual completion.

4. **NLP can complement structured registry analysis.** Trial summaries contain additional descriptive information, although general-purpose models require further evaluation before clinical research use.

5. **Registry-level findings cannot establish site-level recruitment potential.** Patient availability, eligibility criteria, competing studies and site operational capacity require additional data.

## Future Enhancements

- Expand the analysis beyond the initial 5,000 records to examine a broader representation of registered clinical trials.
- Investigate the discrepancy between the 5,000 processed records and the 2,303 records loaded by the NLP notebook.
- Correct the sponsor and keyword feature-engineering issues and reassess the machine learning models.
- Explore registry data over time to distinguish current status classification from prospective outcome prediction.
- Incorporate epidemiological data, healthcare utilisation and historical site recruitment performance to improve the relevance of the analysis to feasibility assessment.
- Develop an interactive dashboard to explore trial activity, study characteristics and geographical distribution.

## Setup & Reproducibility

Clone the repository:

```bash
git clone https://github.com/NadiaRozman/Clinical_Trials_Analysis.git
cd Clinical_Trials_Analysis
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Open the notebooks in Jupyter and run them in numerical order.

The notebooks document the data extraction, preparation, analysis and modelling workflow.

### ✨ Created by Nadia Rozman | March 2026

**🔗 Connect with me**

- GitHub: [@NadiaRozman](https://github.com/NadiaRozman)
- LinkedIn: [Nadia Rozman](https://www.linkedin.com/in/nadia-rozman-4b4887179/)

**⭐ If you found this project helpful, please consider giving it a star!**

---

*Dataset sourced from the Hugging Face `chemNLP/clinical-trials-v2` collection, derived from ClinicalTrials.gov. This project is an independent portfolio analysis using publicly available registry data. Findings are exploratory and should not be interpreted as validated clinical predictions or site-level feasibility assessments.*

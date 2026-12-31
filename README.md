# Clinical Trial Registry Analysis: Feasibility and Recruitment

## Background and objective

One of the challenges in clinical trial feasibility is determining whether a proposed study can recruit the required number of eligible participants within the planned recruitment period. Understanding the existing trial landscape is an important part of this assessment, particularly when other studies may be recruiting from the same patient population.

Having worked at investigator sites, I wanted to explore how publicly available clinical trial registry data could inform the early stages of feasibility and recruitment planning. I was interested in understanding where clinical research was taking place, identifying potentially competing studies, and examining the recruitment requirements of comparable protocols.

Through this project, I applied the data analysis, SQL and machine learning skills I learnt during my data science bootcamp to a practical question within clinical research.

## Data source and scope

I analysed 5,000 clinical trial records from the [chemNLP/clinical-trials-v2 dataset](https://huggingface.co/datasets/chemNLP/clinical-trials-v2), derived from ClinicalTrials.gov.

The extracted dataset contains:

- 5,000 unique clinical trial records
- 5,738 trial-country entries
- 9,425 trial-condition entries
- 18,310 registered facility entries

All records originate from a registry snapshot dated 20 September 2023. As the dataset is an archived sample rather than a representative selection of the entire registry, the findings describe the studies included in this analysis and should not be interpreted as the current global clinical trial landscape.

## Findings

### 1. Understanding ongoing and upcoming clinical research activity

![Distribution of clinical trial recruitment statuses](figures/registry_status.png)

Of the 5,000 studies reviewed, 2,386 were recorded as recruiting and another 735 were not yet recruiting.

This distinction is relevant when assessing potential recruitment competition. Studies already recruiting may be approaching eligible patients, while studies that have not yet started recruitment could compete for the same patient population in the future.

Among the 646 studies classified as Phase 2, Phase 2/3 or Phase 3, 483 were recruiting or not yet recruiting. For a proposed study within a similar phase, these records provide a starting point for identifying potentially competing trials.

However, recruitment status alone is insufficient. Two studies investigating the same condition may have different eligibility requirements, interventions and recruitment periods. Their potential competition depends on whether they are targeting overlapping patient populations in the same geographical area.

The distribution of study start years also showed that most records in the sample originated from 2022. This helped explain why a considerable proportion of studies were still ongoing at the time of the registry snapshot.

### 2. Geographical distribution of clinical research activity

![Clinical trial activity by country](figures/country_activity.png)

The United States and China accounted for the highest numbers of registered studies within the sample, followed by Turkey, France and Egypt.

| Country | Registered studies in the sample |
|---|---:|
| United States | 1,319 |
| China | 582 |
| Turkey | 326 |
| France | 310 |
| Egypt | 221 |
| Malaysia | 23 |

Understanding geographical research activity can help identify countries and institutions with exposure to clinical research. It can also provide an initial indication of where competing studies may be concentrated.

From a feasibility perspective, a country with extensive research activity may have experienced investigators and established clinical research infrastructure. At the same time, it may face greater competition for eligible participants and investigator resources.

Malaysia was represented by 23 studies and 59 registered facility entries. However, 32 of these facility entries did not specify an individual recruitment status.

This is an important consideration in multicentre trials. A study may be recruiting globally while an individual investigator site is still awaiting activation or has already completed recruitment.

Therefore, registered facility information can help identify institutions for further investigation, but local recruitment activity and site capacity would still need to be confirmed.

### 3. Understanding recruitment requirements across studies

![Distribution of recorded clinical trial enrolment](figures/enrollment_distribution.png)

The enrolment requirements varied considerably across the studies analysed.

The largest recorded enrolment exceeded five million participants and belonged to an observational study. In comparison, interventional studies generally involved substantially smaller participant populations.

Among interventional studies, the median anticipated enrolment was 70 participants, while the median recorded actual enrolment was 51 participants.

These figures represent different groups of studies rather than matched recruitment targets and outcomes. As such, the lower actual enrolment figure cannot be interpreted as a recruitment shortfall.

The findings demonstrate why enrolment benchmarks should distinguish between study designs and comparable protocols.

For example, an observational study collecting routine healthcare information may have very different recruitment requirements from an interventional Phase 3 study involving treatment administration, laboratory assessments and scheduled follow-up visits.

When assessing a proposed trial, I would consider the planned enrolment of comparable studies alongside:

- The number of participating investigator sites
- The characteristics of the eligible patient population
- Protocol inclusion and exclusion criteria
- The planned recruitment period
- Existing competing studies

Study-level enrolment figures can provide context for the scale of recruitment, although historical site-level screening and enrolment information would be needed to establish realistic recruitment targets for individual sites.

### 4. Case study: Identifying potentially competing clinical trials

To explore how registry information could be applied to a more focused feasibility assessment, I used an illustrative Phase 2/3 interventional study in type 2 diabetes in Malaysia.

Type 2 diabetes was selected as an example to demonstrate the search process. The same approach can be adapted to other therapeutic indications, study phases and geographical locations.

An initial search identified 43 diabetes-related studies. However, further examination revealed variations in how the condition was recorded, including "Diabetes Mellitus, Type 2" and "Type2Diabetes".

Expanding the search to accommodate these variations identified 98 studies.

I subsequently narrowed the search using criteria relevant to the proposed study.

| Feasibility search criteria | Studies remaining |
|---|---:|
| Type 2 diabetes-related condition | 98 |
| Interventional study | 80 |
| Phase 2, Phase 2/3 or Phase 3 | 10 |
| Recruiting or not yet recruiting | 5 |
| Listed in Malaysia | 0 |

Before applying the geographical filter, five studies remained. Three were listed in China, one in Australia and one in Egypt.

Further examination of these records revealed differences in their clinical objectives and intended patient populations.

For example:

- A study in China investigated treatment in patients with inadequate glycaemic control despite metformin monotherapy, with an anticipated enrolment of 546 participants.
- A study in Australia investigated the use of SGLT2 inhibitors to prevent renal decline in patients with type 2 diabetes, with an anticipated enrolment of 994 participants.
- A study in Egypt focused specifically on patients with diabetic neuropathy, with an anticipated enrolment of 60 participants.

Although these studies involved the same underlying condition, their clinical objectives and intended patient populations differed. They would require further protocol review before being considered directly competing studies.

None of the five candidate studies listed Malaysia within the archived sample. This does not establish that Malaysia has no competing diabetes trials or that recruitment would necessarily be favourable.

The exercise demonstrates how a broad registry search can be narrowed to a manageable list of studies for clinical review. It also highlights the importance of defining the proposed protocol before interpreting the extent of recruitment competition.

The complete list of candidate studies is available in the [feasibility search results](outputs/feasibility_global_candidates.csv).

### 5. Improving the identification of clinically related studies

The condition search highlighted another consideration: clinical studies do not always use consistent terminology when describing diseases and interventions.

Relying solely on a narrow keyword search could result in potentially relevant studies being overlooked.

I therefore explored two text-based search approaches to identify related studies from their titles and descriptions:

- TF-IDF, which identifies similarities based on words and phrases.
- MiniLM sentence embeddings, which identify similarities in the meaning of study descriptions.

![Comparison of study retrieval methods](figures/nlp_retrieval.png)

Interestingly, only five studies appeared in both methods' first 20 search results.

The meaning-based search identified more records from the expanded diabetes condition list among its first 50 results, although neither approach retrieved all relevant condition-matched records.

This suggests that different search approaches may bring different studies into an initial feasibility review.

In practice, combining structured registry information with searches of study titles and descriptions could help identify additional studies that might otherwise be overlooked.

Clinical review would still be required to determine whether the studies have comparable eligibility requirements, interventions and potential recruitment populations.

## Additional exploratory analysis: Machine learning

As an extension of the registry analysis, I investigated whether machine learning models could distinguish completed studies from those with other recorded statuses.

One particularly important observation was that all 1,301 completed studies had actual enrolment recorded, whereas none of the studies with anticipated enrolment was recorded as completed.

This highlighted how registry information can change as a clinical trial progresses.

![Comparison of machine learning models](figures/structured_model_comparison.png)

Although some models achieved higher overall classification accuracy, their ability to correctly identify completed studies varied considerably.

Model performance also declined when recorded enrolment was removed from the analysis, suggesting that information associated with study progress contributed to the classification results.

From a feasibility perspective, this raises an important consideration. Information available after a trial has commenced may be useful for understanding its progress, but it may not be available when planning a new study.

The classification exercise therefore remains exploratory and should not be interpreted as a model for predicting recruitment success.

The detailed model evaluation and methodological considerations are documented in the [machine learning notebook](notebooks/03_machine_learning_models.ipynb).

## Relevance to clinical trial feasibility and recruitment

The main contribution of this project is developing a structured and repeatable approach to reviewing a clinical trial landscape before conducting a detailed feasibility assessment.

The findings demonstrate how registry information could support the following activities:

| Feasibility activity | Application of registry data |
|---|---|
| Trial landscape assessment | Identifying registered research activity by indication, study phase and recruitment status |
| Competitive trial identification | Identifying studies that may recruit from overlapping patient populations |
| Country feasibility | Examining geographical research activity and potentially competing studies |
| Site identification | Identifying institutions associated with relevant clinical research for further assessment |
| Recruitment planning | Understanding enrolment requirements across comparable protocols |
| Risk identification | Recognising potential recruitment competition and gaps in available site-level information |

For an actual feasibility assessment, I would use an up-to-date registry search alongside protocol eligibility requirements, local epidemiological information, investigator experience, historical site performance and direct site feedback.

These additional sources would help establish whether the recruitment opportunities identified through the registry are operationally achievable.

## Future analysis

With access to more comprehensive and longitudinal clinical trial data, I would be interested in extending this project to investigate the following questions:

- Which therapeutic areas face greater potential recruitment competition?
- Which countries and institutions have established experience conducting comparable clinical trials?
- How do restrictive eligibility criteria and protocol complexity influence recruitment performance?
- Which studies achieve their original enrolment targets within the planned recruitment period, and what characteristics are associated with achieving those targets?
- What factors contribute to premature study termination due to recruitment difficulties?

These investigations would require additional information, including historical recruitment targets, actual enrolment, recruitment timelines, site-level screening data and documented reasons for study termination.

## Project notebooks

| Notebook | Description |
|---|---|
| [01 - Data Acquisition and Exploratory Data Analysis](notebooks/01_data_acquisition_and_eda.ipynb) | Investigation of clinical trial characteristics, recruitment status, geographical distribution, enrolment and potential recruitment competition |
| [02 - NLP and Text Analytics](notebooks/02_nlp_text_analytics.ipynb) | Identification of related clinical trials using study descriptions and text retrieval methods |
| [03 - Machine Learning Models](notebooks/03_machine_learning_models.ipynb) | Exploratory classification of recorded study status, model evaluation and interpretation |
| [04 - SQL Analytics](notebooks/04_sql_analytics.ipynb) | Relational database analysis and repeatable feasibility queries |
| [SQL Query Library](notebooks/04_sql_analytics.sql) | SQL queries for investigating trial characteristics, geographical activity and potentially competing studies |

Selected analytical results are available in the [outputs](outputs/) directory, while the study figures are available in the [figures](figures/) directory.

The source dataset revision and extraction details are recorded in the [source manifest](outputs/source_manifest.json).

### Reproducing the analysis

The workflow was tested using Python 3.12 on CPU.

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the notebooks sequentially. Notebook 01 retrieves and processes the pinned source dataset used by the subsequent notebooks. Notebook 02 downloads the MiniLM model for semantic retrieval, while Notebook 04 creates the local SQLite database.

Generated raw data, processed datasets, embeddings and the SQLite database are excluded from version control.

---

**Nadia Rozman** | Independent portfolio project, originally developed March 2026

[GitHub](https://github.com/NadiaRozman) · [LinkedIn](https://www.linkedin.com/in/nadia-rozman-4b4887179/)

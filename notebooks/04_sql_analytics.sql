-- Clinical trial registry analysis: read-only queries
-- Run against data/clinical_trials.db created by Notebook 04.
-- One row per NCT ID in trials; one lead sponsor per NCT ID in sponsors;
-- many countries, conditions and facility entries per trial.
-- Bind :country and :alias1 ... :alias7 for the indication queries.

-- query: status_distribution
SELECT overall_status,
       COUNT(*) AS records,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS share_pct
FROM trials
GROUP BY overall_status
ORDER BY records DESC, overall_status;

-- query: phase_status
SELECT phase,
       COUNT(*) AS records,
       SUM(CASE WHEN overall_status IN ('Recruiting','Not yet recruiting') THEN 1 ELSE 0 END) AS pipeline,
       SUM(CASE WHEN overall_status = 'Completed' THEN 1 ELSE 0 END) AS completed,
       ROUND(100.0 * SUM(CASE WHEN overall_status IN ('Recruiting','Not yet recruiting') THEN 1 ELSE 0 END) / COUNT(*), 1) AS pipeline_pct,
       ROUND(100.0 * SUM(CASE WHEN overall_status = 'Completed' THEN 1 ELSE 0 END) / COUNT(*), 1) AS completed_pct
FROM trials
WHERE phase NOT IN ('Not specified','Not applicable')
GROUP BY phase
ORDER BY records DESC;

-- query: country_activity
SELECT country, COUNT(DISTINCT nct_id) AS unique_trials
FROM trial_countries
GROUP BY country
ORDER BY unique_trials DESC, country;

-- query: sponsor_type
WITH classified AS (
    SELECT t.nct_id, t.overall_status,
           CASE WHEN LOWER(TRIM(s.lead_sponsor_class)) = 'industry' THEN 'Industry'
                WHEN TRIM(s.lead_sponsor_class) = '' OR s.lead_sponsor_class = 'Not specified' THEN 'Not specified'
                ELSE 'Non-industry' END AS sponsor_type
    FROM trials t
    JOIN sponsors s ON t.nct_id = s.nct_id
)
SELECT sponsor_type, COUNT(*) AS records,
       SUM(CASE WHEN overall_status IN ('Recruiting','Not yet recruiting') THEN 1 ELSE 0 END) AS pipeline,
       SUM(CASE WHEN overall_status = 'Completed' THEN 1 ELSE 0 END) AS completed,
       ROUND(100.0 * SUM(CASE WHEN overall_status = 'Completed' THEN 1 ELSE 0 END) / COUNT(*), 2) AS recorded_completed_pct
FROM classified
GROUP BY sponsor_type
ORDER BY records DESC;

-- query: sponsor_portfolios
WITH portfolio AS (
    SELECT s.lead_sponsor, s.lead_sponsor_class,
           COUNT(*) AS records,
           SUM(CASE WHEN t.overall_status IN ('Recruiting','Not yet recruiting') THEN 1 ELSE 0 END) AS pipeline,
           SUM(CASE WHEN t.overall_status = 'Completed' THEN 1 ELSE 0 END) AS completed
    FROM trials t
    JOIN sponsors s ON t.nct_id = s.nct_id
    WHERE TRIM(s.lead_sponsor) != ''
    GROUP BY s.lead_sponsor, s.lead_sponsor_class
    HAVING COUNT(*) >= 10
)
SELECT *,
       RANK() OVER (PARTITION BY lead_sponsor_class ORDER BY records DESC) AS volume_rank_in_class,
       ROUND(100.0 * completed / records, 2) AS recorded_completed_pct
FROM portfolio
ORDER BY records DESC, lead_sponsor
LIMIT 20;

-- query: enrollment_benchmarks
WITH positive AS (
    SELECT study_type, enrollment_type, enrollment,
           ROW_NUMBER() OVER (PARTITION BY study_type,enrollment_type ORDER BY enrollment,nct_id) AS rn,
           COUNT(*) OVER (PARTITION BY study_type,enrollment_type) AS n
    FROM trials
    WHERE enrollment > 0
)
SELECT study_type, enrollment_type, MAX(n) AS records,
       ROUND(AVG(CASE WHEN rn IN ((n+1)/2,(n+2)/2) THEN enrollment END),1) AS median_enrollment,
       ROUND(AVG(enrollment),1) AS mean_enrollment,
       MAX(enrollment) AS max_enrollment
FROM positive
GROUP BY study_type,enrollment_type
ORDER BY records DESC;

-- query: start_year_distribution
WITH counts AS (
    SELECT start_year, COUNT(*) AS records
    FROM trials
    WHERE start_year IS NOT NULL
    GROUP BY start_year
)
SELECT start_year, records,
       SUM(records) OVER (ORDER BY start_year ROWS UNBOUNDED PRECEDING) AS cumulative_records_in_sample
FROM counts
ORDER BY start_year;

-- query: feasibility_funnel
WITH indication AS (
    SELECT DISTINCT nct_id
    FROM trial_conditions
    WHERE condition_key LIKE '%' || :alias1 || '%'
       OR condition_key LIKE '%' || :alias2 || '%'
       OR condition_key LIKE '%' || :alias3 || '%'
       OR condition_key LIKE '%' || :alias4 || '%'
       OR condition_key LIKE '%' || :alias5 || '%'
       OR condition_key LIKE '%' || :alias6 || '%'
       OR condition_key LIKE '%' || :alias7 || '%'
), interventional AS (
    SELECT t.* FROM trials t JOIN indication i USING (nct_id)
    WHERE t.study_type = 'Interventional'
), relevant_phase AS (
    SELECT * FROM interventional
    WHERE phase IN ('Phase 2','Phase 2/Phase 3','Phase 3')
), pipeline AS (
    SELECT * FROM relevant_phase WHERE overall_status IN ('Recruiting','Not yet recruiting')
), local AS (
    SELECT p.* FROM pipeline p
    WHERE EXISTS (
        SELECT 1 FROM trial_countries c
        WHERE c.nct_id = p.nct_id AND LOWER(c.country) = LOWER(:country)
    )
)
SELECT 1 AS step, 'Condition alias matched' AS stage, COUNT(*) AS unique_trials FROM indication
UNION ALL SELECT 2, 'Interventional', COUNT(*) FROM interventional
UNION ALL SELECT 3, 'Phase 2 / 2-3 / 3', COUNT(*) FROM relevant_phase
UNION ALL SELECT 4, 'Recruiting or not yet recruiting', COUNT(*) FROM pipeline
UNION ALL SELECT 5, 'Listed in ' || :country, COUNT(*) FROM local
ORDER BY step;

-- query: potential_competitors
WITH facility_counts AS (
    SELECT nct_id, COUNT(*) AS listed_facility_entries,
           SUM(CASE WHEN facility_status = 'Recruiting' THEN 1 ELSE 0 END) AS entries_marked_recruiting
    FROM trial_sites
    WHERE LOWER(country) = LOWER(:country)
    GROUP BY nct_id
)
SELECT t.nct_id, t.brief_title, t.phase, t.overall_status,
       t.enrollment, t.enrollment_type, t.start_date, t.start_date_type,
       COALESCE(f.listed_facility_entries,0) AS listed_facility_entries,
       COALESCE(f.entries_marked_recruiting,0) AS entries_marked_recruiting
FROM trials t
LEFT JOIN facility_counts f ON f.nct_id = t.nct_id
WHERE t.study_type = 'Interventional'
  AND t.phase IN ('Phase 2','Phase 2/Phase 3','Phase 3')
  AND t.overall_status IN ('Recruiting','Not yet recruiting')
  AND EXISTS (
      SELECT 1 FROM trial_countries c
      WHERE c.nct_id = t.nct_id AND LOWER(c.country) = LOWER(:country)
  )
  AND EXISTS (
      SELECT 1 FROM trial_conditions x
      WHERE x.nct_id = t.nct_id
      AND (x.condition_key LIKE '%' || :alias1 || '%'
        OR x.condition_key LIKE '%' || :alias2 || '%'
        OR x.condition_key LIKE '%' || :alias3 || '%'
        OR x.condition_key LIKE '%' || :alias4 || '%'
        OR x.condition_key LIKE '%' || :alias5 || '%'
        OR x.condition_key LIKE '%' || :alias6 || '%'
        OR x.condition_key LIKE '%' || :alias7 || '%')
  )
ORDER BY t.overall_status, t.nct_id;

-- query: country_location_coverage
SELECT
    (SELECT COUNT(DISTINCT nct_id) FROM trial_countries WHERE LOWER(country)=LOWER(:country)) AS studies_listed_in_country,
    (SELECT COUNT(*) FROM trial_sites WHERE LOWER(country)=LOWER(:country)) AS facility_entries,
    (SELECT COUNT(*) FROM trial_sites WHERE LOWER(country)=LOWER(:country) AND facility_status='Not specified') AS entries_without_status;

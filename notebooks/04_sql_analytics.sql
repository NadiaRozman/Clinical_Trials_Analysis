-- =============================================================================
-- Clinical Trials: SQL Analytics — Standalone Query Library
-- =============================================================================
-- Author  : Nadia Rozman
-- Date    : February 2026
-- Database: SQLite (clinical_trials.db)
-- Tables  : trials, sponsors
--
-- Overview
-- --------
-- This file is the canonical SQL query library for the clinical trials project.
-- It is designed to be read independently of the Jupyter notebook — all queries
-- are self-contained and annotated with the intent behind each pattern.
--
-- The notebook (04_sql_analytics.ipynb) executes these queries and renders
-- the results as interactive charts. This file is for reviewers who want to
-- inspect the SQL logic directly.
--
-- Schema reference
-- ----------------
--   trials   : nct_id (PK), brief_title, overall_status, phase, study_type,
--              enrollment, has_results, start_date, completion_date
--   sponsors : nct_id (FK → trials), lead_sponsor, lead_sponsor_class
--
-- Sections
-- --------
--   1. Basic Aggregations      — GROUP BY, HAVING, conditional aggregation
--   2. Window Functions        — RANK, NTILE, PERCENT_RANK, running totals
--   3. CTEs — Complex Analytics — multi-level CTEs, sponsor scorecard, funnels
--   4. Subqueries & EXISTS     — correlated subqueries, data quality filters
--   5. Data Quality Checks     — null audits, duplicate detection
-- =============================================================================


-- =============================================================================
-- 1. BASIC AGGREGATIONS
-- =============================================================================
-- These queries demonstrate fundamental SQL aggregation patterns:
-- GROUP BY, ORDER BY, conditional aggregation with CASE WHEN, and inline
-- window functions for percentage calculations without subqueries.
-- =============================================================================

-- 1a. Trial count and percentage share by status
-- ------------------------------------------------
-- WHY: The first question when exploring any categorical column is its distribution.
--
-- PATTERN: SUM(COUNT(*)) OVER () computes the grand total in the same pass as
-- the GROUP BY, avoiding the need for a separate subquery or CTE just to get
-- a denominator. This is cleaner and more performant than:
--   COUNT(*) * 100.0 / (SELECT COUNT(*) FROM trials)
--
-- FINDING: ~47% of trials are 'Recruiting' — this is a live registry snapshot,
-- not a historical archive. Completed trials are a minority class, which
-- creates a class imbalance challenge for the ML model in notebook 03.
SELECT
    overall_status,
    COUNT(*)                                                    AS trial_count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2)        AS pct_of_total
FROM trials
GROUP BY overall_status
ORDER BY trial_count DESC;


-- 1b. Completion rate by trial phase
-- ------------------------------------
-- WHY: Phase is the primary structural variable in drug development.
-- Understanding completion rates by phase reveals where trials succeed and fail.
--
-- PATTERN: SUM(CASE WHEN ... THEN 1 ELSE 0 END) is conditional aggregation —
-- it counts rows matching a condition in a single table scan without needing
-- a subquery, self-join, or FILTER clause (which SQLite doesn't support).
-- This is the SQL equivalent of: df.groupby('phase')['is_completed'].mean()
--
-- FINDING: Phase 1 has the highest completion rate (~33%) because these are
-- small, tightly controlled safety studies. Phase 2 has the lowest (~9%) —
-- the well-documented "valley of death" where most drug candidates fail on
-- efficacy before advancing to larger trials.
SELECT
    phase,
    COUNT(*)                                                        AS total_trials,
    SUM(CASE WHEN overall_status = 'Completed' THEN 1 ELSE 0 END)  AS completed,
    ROUND(
        SUM(CASE WHEN overall_status = 'Completed' THEN 1 ELSE 0 END) * 100.0
        / COUNT(*), 2
    )                                                               AS completion_pct
FROM trials
WHERE phase IS NOT NULL AND phase != ''
GROUP BY phase
ORDER BY total_trials DESC;


-- 1c. Enrollment summary statistics by study type
-- -------------------------------------------------
-- WHY: Enrollment size varies enormously between study types — interventional
-- drug trials tend to be smaller and more controlled; observational studies
-- can reach population scale (millions of participants).
--
-- PATTERN: Standard descriptive statistics (AVG, MIN, MAX) per group.
-- Note: median requires a window function in SQL — see section 2c for NTILE
-- as a percentile approximation. True median in SQLite requires NTILE(2) or
-- a more complex expression.
--
-- FINDING: Mean >> median for enrollment (extreme right-skew), motivating the
-- log transformation used as a model feature in notebook 03.
SELECT
    study_type,
    COUNT(*)                        AS n_trials,
    ROUND(AVG(enrollment), 0)       AS avg_enrollment,
    ROUND(MIN(enrollment), 0)       AS min_enrollment,
    ROUND(MAX(enrollment), 0)       AS max_enrollment
FROM trials
WHERE enrollment IS NOT NULL AND enrollment > 0
GROUP BY study_type
ORDER BY n_trials DESC;


-- =============================================================================
-- 2. WINDOW FUNCTIONS
-- =============================================================================
-- Window functions perform calculations across a set of rows related to the
-- current row, without collapsing rows into groups (unlike GROUP BY).
-- They are among the most powerful and underused features in SQL analytics.
--
-- Syntax: function() OVER (PARTITION BY ... ORDER BY ... ROWS/RANGE ...)
--   PARTITION BY  : resets the window for each group (like GROUP BY, but non-collapsing)
--   ORDER BY      : defines the row ordering within each partition
--   ROWS/RANGE    : defines the window frame for aggregate window functions
-- =============================================================================

-- 2a. Rank sponsors by trial count within each sponsor class
-- -----------------------------------------------------------
-- WHY: We want two simultaneous rankings — one within each sponsor class
-- (to find the top industry sponsor, top academic sponsor, etc.) and one
-- globally across all sponsors. Window functions make this a single query.
--
-- PATTERN: Two RANK() calls with different PARTITION BY scopes run in parallel.
-- Without window functions this would require two separate subqueries joined back
-- to the main result.
--
-- NOTE: RANK() assigns the same rank to ties and skips the next rank (1,1,3).
-- Use DENSE_RANK() if you want no gaps (1,1,2), ROW_NUMBER() for strict ordering.
--
-- FINDING: Riphah International University (Pakistan) leads with 70+ trials —
-- reflecting the globalisation of clinical research to lower-cost sites.
SELECT
    lead_sponsor,
    lead_sponsor_class,
    COUNT(*)                                              AS trial_count,
    RANK() OVER (
        PARTITION BY lead_sponsor_class
        ORDER BY COUNT(*) DESC
    )                                                     AS rank_in_class,
    RANK() OVER (ORDER BY COUNT(*) DESC)                  AS overall_rank
FROM sponsors
WHERE lead_sponsor IS NOT NULL
GROUP BY lead_sponsor, lead_sponsor_class
ORDER BY trial_count DESC
LIMIT 30;


-- 2b. Running total of trials registered per year
-- -------------------------------------------------
-- WHY: A cumulative chart shows both the annual registration pace and the
-- accumulated scale of the registry — two different but complementary views.
--
-- PATTERN: SUM() OVER (ORDER BY ... ROWS UNBOUNDED PRECEDING) computes a
-- running total. 'ROWS UNBOUNDED PRECEDING' means "from the first row in
-- the partition up to and including the current row" — the standard frame
-- for a cumulative sum. Without ROWS UNBOUNDED PRECEDING, the default frame
-- is RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW, which handles ties
-- differently and can produce unexpected results.
--
-- The subquery (inline view) pre-aggregates by year before the window function
-- is applied — window functions cannot be used directly inside GROUP BY queries.
--
-- FINDING: Sharp growth post-2005 aligns with FDAAA 801, which made
-- ClinicalTrials.gov registration a legal requirement for most interventional trials.
SELECT
    start_year,
    yearly_count,
    SUM(yearly_count) OVER (ORDER BY start_year ROWS UNBOUNDED PRECEDING) AS cumulative_trials
FROM (
    SELECT
        CAST(strftime('%Y', start_date) AS INTEGER)  AS start_year,
        COUNT(*)                                     AS yearly_count
    FROM trials
    WHERE start_date IS NOT NULL
      AND CAST(strftime('%Y', start_date) AS INTEGER) BETWEEN 1990 AND 2024
    GROUP BY start_year
) yearly
ORDER BY start_year;


-- 2c. Percentile buckets and exact percentile rank for enrollment
-- ---------------------------------------------------------------
-- WHY: Raw enrollment is hard to interpret at scale. Binning into quartiles
-- and computing percentile rank makes it easy to contextualise any trial's
-- relative size without knowing the full distribution.
--
-- PATTERN:
--   NTILE(4)       — divides rows into 4 equal-sized buckets (quartiles).
--                    NTILE(100) would give percentile buckets.
--   PERCENT_RANK() — returns the relative rank as a value between 0.0 and 1.0.
--                    Formula: (rank - 1) / (total rows - 1)
--                    A trial at PERCENT_RANK = 0.95 is larger than 95% of all trials.
--
-- USE CASE: These values could be added as features in the ML model to replace
-- raw enrollment with a more robust, distribution-aware representation.
SELECT
    nct_id,
    brief_title,
    enrollment,
    NTILE(4) OVER (ORDER BY enrollment)           AS enrollment_quartile,
    PERCENT_RANK() OVER (ORDER BY enrollment)     AS enrollment_percentile
FROM trials
WHERE enrollment IS NOT NULL AND enrollment > 0
ORDER BY enrollment DESC
LIMIT 50;


-- =============================================================================
-- 3. CTEs — COMPLEX ANALYTICS
-- =============================================================================
-- A Common Table Expression (CTE) is a named temporary result set defined with
-- WITH ... AS (...). Benefits over subqueries:
--   - Readable: logic reads top-to-bottom like a series of steps
--   - Reusable: a CTE can be referenced multiple times in the same query
--   - Debuggable: each CTE can be run independently for testing
--
-- Multi-level CTEs chain transformations: CTE2 can reference CTE1,
-- CTE3 can reference CTE1 and CTE2, and so on. This is the SQL equivalent
-- of assigning intermediate variables in a Python pipeline.
-- =============================================================================

-- 3a. Sponsor performance scorecard (sponsors with ≥ 10 trials)
-- --------------------------------------------------------------
-- WHY: A useful BI deliverable — a single view of each sponsor's trial volume,
-- completion rate, results reporting rate, and average enrollment. This is the
-- kind of table a clinical operations team would request for portfolio review.
--
-- PATTERN: Two-level CTE:
--   sponsor_metrics : raw aggregation, filtered with HAVING to sponsors of
--                     meaningful scale (≥ 10 trials). HAVING filters on
--                     aggregated values — it runs after GROUP BY, unlike WHERE.
--   ranked          : computes derived rates from the aggregated values and
--                     applies a window function rank. Separating this from
--                     sponsor_metrics avoids repeating the CASE WHEN expressions
--                     inside a window function (which is not valid SQL).
--
-- FINDING: Results reporting rate is near 0% for most top institutions —
-- a real and documented publication bias problem in clinical research.
WITH sponsor_metrics AS (
    SELECT
        s.lead_sponsor,
        s.lead_sponsor_class,
        COUNT(DISTINCT t.nct_id)                                                AS total_trials,
        SUM(CASE WHEN t.overall_status = 'Completed' THEN 1 ELSE 0 END)        AS completed,
        SUM(CASE WHEN t.has_results    = 'Yes'        THEN 1 ELSE 0 END)        AS with_results,
        ROUND(AVG(t.enrollment), 0)                                             AS avg_enrollment
    FROM sponsors s
    JOIN trials t ON s.nct_id = t.nct_id
    WHERE s.lead_sponsor IS NOT NULL
    GROUP BY s.lead_sponsor, s.lead_sponsor_class
    HAVING total_trials >= 10          -- exclude one-off sponsors to reduce noise
),
ranked AS (
    SELECT *,
        ROUND(completed    * 100.0 / total_trials, 2) AS completion_rate,
        ROUND(with_results * 100.0 / total_trials, 2) AS results_rate,
        RANK() OVER (ORDER BY total_trials DESC)       AS trial_rank
    FROM sponsor_metrics
)
SELECT *
FROM ranked
ORDER BY trial_rank
LIMIT 25;


-- 3b. Phase transition funnel — status breakdown within each phase
-- ----------------------------------------------------------------
-- WHY: Rather than just a completion rate, this query shows the full status
-- distribution within each phase — how many are still recruiting, terminated,
-- withdrawn, etc. It reveals where trials "stall" at each development stage.
--
-- PATTERN: Two CTEs decompose the problem cleanly:
--   phase_counts  : raw (phase, status, count) combinations
--   phase_totals  : total trials per phase for the percentage denominator
-- These are then JOINed in the final SELECT to compute within-phase percentages.
-- Separating the totals into a CTE avoids a correlated subquery in the SELECT,
-- which would re-execute for every row.
--
-- FINDING: Phase 2 shows a disproportionately high "Terminated" share —
-- the drug development valley of death, where most candidates fail on efficacy.
WITH phase_counts AS (
    SELECT
        phase,
        overall_status,
        COUNT(*) AS n
    FROM trials
    WHERE phase NOT IN ('', 'N/A')
    GROUP BY phase, overall_status
),
phase_totals AS (
    SELECT phase, SUM(n) AS total
    FROM phase_counts
    GROUP BY phase
)
SELECT
    pc.phase,
    pc.overall_status,
    pc.n,
    pt.total                                        AS phase_total,
    ROUND(pc.n * 100.0 / pt.total, 2)              AS pct_within_phase
FROM phase_counts pc
JOIN phase_totals pt ON pc.phase = pt.phase
ORDER BY pc.phase, pc.n DESC;


-- 3c. Industry vs Non-Industry — head-to-head comparison
-- -------------------------------------------------------
-- WHY: Sponsor type is one of the most important structural variables in
-- clinical research. Industry sponsors have commercial pressure to reach
-- endpoints; academic/government sponsors have different incentive structures.
--
-- PATTERN: The CTE classifies each trial before aggregation, keeping the
-- CASE WHEN logic in one place. Without the CTE, the same CASE WHEN expression
-- would need to appear in both the SELECT list and the GROUP BY clause —
-- a common source of bugs and maintenance headaches.
--
-- FINDING: Industry trials tend to have higher average enrollment but not
-- necessarily higher completion rates — resourcing helps, but commercial
-- decisions to terminate early are also more common in industry.
WITH classified AS (
    SELECT
        t.nct_id,
        t.overall_status,
        t.enrollment,
        CASE WHEN s.lead_sponsor_class = 'INDUSTRY' THEN 'Industry'
             ELSE 'Non-Industry' END AS sponsor_type
    FROM trials t
    JOIN sponsors s ON t.nct_id = s.nct_id
)
SELECT
    sponsor_type,
    COUNT(*)                                                            AS total_trials,
    SUM(CASE WHEN overall_status = 'Completed' THEN 1 ELSE 0 END)      AS completed,
    ROUND(
        SUM(CASE WHEN overall_status = 'Completed' THEN 1 ELSE 0 END) * 100.0
        / COUNT(*), 2
    )                                                                   AS completion_pct,
    ROUND(AVG(enrollment), 0)                                           AS avg_enrollment
FROM classified
GROUP BY sponsor_type;


-- =============================================================================
-- 4. SUBQUERIES & EXISTS
-- =============================================================================
-- Subqueries embed one SELECT inside another. They are useful for:
--   - Computing a value to filter against (scalar subquery in WHERE)
--   - Treating an aggregated result as a table (inline view in FROM)
--   - Existence checks (EXISTS / NOT EXISTS)
--
-- CTEs are generally preferred over subqueries for readability, but subqueries
-- are sometimes more concise for simple, one-off comparisons.
-- =============================================================================

-- 4a. Sponsors above the average trial count for their class
-- -----------------------------------------------------------
-- WHY: Identifies high-activity sponsors relative to their peers —
-- more meaningful than an absolute threshold that treats all classes equally.
--
-- PATTERN: Correlated subquery in WHERE — for each row in the outer query,
-- the subquery re-executes using the outer row's lead_sponsor_class value.
-- This is the SQL equivalent of a group-wise comparison.
--
-- NOTE: Correlated subqueries can be slow on large tables because they run
-- once per outer row. For production use with millions of rows, rewrite as
-- a CTE or window function: AVG(trial_count) OVER (PARTITION BY lead_sponsor_class).
--
-- FINDING: A small number of sponsors dominate each class — the distribution
-- is heavily skewed, with most sponsors registering only 1–2 trials.
SELECT lead_sponsor, lead_sponsor_class, trial_count
FROM (
    -- Inline view: pre-aggregate trial counts per sponsor
    SELECT
        lead_sponsor,
        lead_sponsor_class,
        COUNT(*) AS trial_count
    FROM sponsors
    WHERE lead_sponsor IS NOT NULL
    GROUP BY lead_sponsor, lead_sponsor_class
) s
WHERE trial_count > (
    -- Correlated subquery: average count for sponsors in the same class
    SELECT AVG(inner_count)
    FROM (
        SELECT COUNT(*) AS inner_count
        FROM sponsors s2
        WHERE s2.lead_sponsor_class = s.lead_sponsor_class
        GROUP BY s2.lead_sponsor
    )
)
ORDER BY lead_sponsor_class, trial_count DESC
LIMIT 30;


-- 4b. Completed trials with large enrollment but no results posted
-- ----------------------------------------------------------------
-- WHY: This is a direct data quality and research ethics check.
-- A completed trial with 1,000+ participants that never posted results
-- represents a real publication bias problem — patient exposure without
-- contributing to the evidence base.
--
-- PATTERN: Simple WHERE filter combining multiple conditions.
-- The enrollment > 1000 threshold focuses attention on high-impact cases
-- where the absence of results has the most significant consequences.
--
-- FINDING: These trials exist, and they're real — this is a documented
-- problem in clinical research that regulators have increasingly targeted
-- with mandatory results posting requirements (FDAAA 801, EU CTR).
SELECT
    t.nct_id,
    t.brief_title,
    t.overall_status,
    t.has_results,
    t.enrollment
FROM trials t
WHERE t.overall_status = 'Completed'
  AND t.has_results    = 'No'
  AND t.enrollment     > 1000
ORDER BY t.enrollment DESC
LIMIT 20;


-- =============================================================================
-- 5. DATA QUALITY CHECKS
-- =============================================================================
-- Data quality queries should be run at the start of any analytical project
-- and integrated into pipeline monitoring. These patterns are reusable across
-- any dataset — only the column names and thresholds change.
-- =============================================================================

-- 5a. Null and empty string audit across all key columns
-- -------------------------------------------------------
-- WHY: NULL and empty string ('') are semantically different in SQL but often
-- represent the same real-world condition: "no value was provided". Checking
-- for both in a single query gives a complete picture of missingness.
--
-- PATTERN: One SUM(CASE WHEN ...) expression per column, all in a single
-- SELECT from a single table scan. This is far more efficient than running
-- a separate COUNT(*) WHERE col IS NULL query per column, which would
-- require N separate queries or N self-joins.
--
-- INTERPRETATION: High missing rates on phase (~72%) reflect observational
-- studies that have no phase by design — not a data quality failure.
-- High missing rates on completion_date are expected for active trials.
SELECT
    SUM(CASE WHEN nct_id         IS NULL OR nct_id = ''         THEN 1 ELSE 0 END) AS missing_nct_id,
    SUM(CASE WHEN brief_title    IS NULL OR brief_title = ''    THEN 1 ELSE 0 END) AS missing_title,
    SUM(CASE WHEN overall_status IS NULL OR overall_status = '' THEN 1 ELSE 0 END) AS missing_status,
    SUM(CASE WHEN phase          IS NULL OR phase = ''          THEN 1 ELSE 0 END) AS missing_phase,
    SUM(CASE WHEN enrollment     IS NULL                        THEN 1 ELSE 0 END) AS missing_enrollment,
    COUNT(*)                                                                        AS total_rows
FROM trials;


-- 5b. Duplicate NCT ID detection
-- --------------------------------
-- WHY: nct_id is the primary key of the trials table — duplicates indicate
-- either a data loading bug or an upstream registry issue. Either way, they
-- must be identified and resolved before any aggregation, since COUNT(*) and
-- JOIN operations will silently double-count affected trials.
--
-- PATTERN: GROUP BY primary key + HAVING COUNT(*) > 1 is the standard
-- duplicate detection pattern. Works for single-column and composite keys
-- (just add more columns to GROUP BY).
--
-- EXPECTED RESULT: Zero rows. Any rows returned require investigation.
SELECT nct_id, COUNT(*) AS occurrences
FROM trials
GROUP BY nct_id
HAVING occurrences > 1
ORDER BY occurrences DESC;

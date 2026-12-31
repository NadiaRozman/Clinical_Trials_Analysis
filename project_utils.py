"""Small, shared checks for the four notebooks."""
import hashlib
import json
from pathlib import Path
import pandas as pd

SOURCE_ID = "chemNLP/clinical-trials-v2"
SOURCE_REVISION = "994544379ef88fcd1e9cd775c3f66dfbb13f67fe"
SHARD = "data/train-00000-of-00026.parquet"
SHARD_SHA256 = "5e8e16121414cec90215540d2a1a737607315791a815245c4efbed1dbb5f872c"
SAMPLE_SIZE = 5_000
SEED = 42
ACTIVE_PIPELINE = ["Recruiting", "Not yet recruiting"]
PHASES = ["Early Phase 1", "Phase 1", "Phase 1/Phase 2", "Phase 2", "Phase 2/Phase 3", "Phase 3", "Phase 4"]
INITIAL_CONDITION_ALIASES = ["type 2 diabetes", "type ii diabetes", "t2dm", "type-2 diabetes"]
# These variants were checked against the structured condition labels in this sample.
CONDITION_ALIASES = ["type2diabetes", "typeiidiabetes", "diabetesmellitustype2",
                     "diabetesmellitustypeii", "diabetestype2", "diabetetype2", "t2dm"]
TARGET_COUNTRY = "Malaysia"

def get_root():
    """Run from the root or notebooks directory of this project."""
    path = Path.cwd().resolve()
    if path.name == "notebooks":
        path = path.parent
    if not (path / "project_utils.py").exists():
        raise FileNotFoundError("Start Jupyter in the project directory (or notebooks/).")
    return path

def id_digest(ids):
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode()).hexdigest()

def read_tables(root):
    data = Path(root) / "data"
    with (data / "manifest.json").open(encoding="utf-8") as file:
        manifest = json.load(file)
    trials = pd.read_csv(data / "clinical_trials_processed.csv", keep_default_na=False)
    countries = pd.read_csv(data / "trial_countries.csv", keep_default_na=False)
    conditions = pd.read_csv(data / "trial_conditions.csv", keep_default_na=False)
    sites = pd.read_csv(data / "trial_sites.csv", keep_default_na=False)
    assert len(trials) == manifest["unique_trials"], "Processed trial count does not match manifest"
    assert trials.nct_id.is_unique and trials.nct_id.ne("").all(), "NCT IDs must be unique and present"
    assert id_digest(trials.nct_id) == manifest["nct_id_sha256"], "NCT IDs do not match source manifest"
    for name,frame in [("trial_country_pairs", countries), ("trial_condition_pairs", conditions), ("facility_entries", sites)]:
        assert len(frame) == manifest[name], f"{name}: row count differs from manifest"
    assert conditions.condition_key.equals(condition_key(conditions.condition)), "Condition search key mismatch"

    for child, cols, name in [
        (countries, ["nct_id","country"], "countries"),
        (conditions, ["nct_id","condition"], "conditions"),
        (sites, ["nct_id","location_index"], "locations")]:
        assert not child.duplicated(cols).any(), f"Duplicate {name} keys"
        assert child.nct_id.isin(trials.nct_id).all(), f"Orphan {name} record"
    trials["enrollment"] = pd.to_numeric(trials.enrollment, errors="coerce")
    for col in ["has_keywords", "has_collaborators", "has_results_xml"]:
        trials[col] = pd.to_numeric(trials[col], errors="raise").astype(int)
    return trials, countries, conditions, sites, manifest

def condition_key(series):
    """Compact label for an explicit alias search, preserving the original label elsewhere."""
    return series.str.casefold().str.replace(r"[ ,-]", "", regex=True)

def initial_condition_ids(conditions):
    text = conditions.condition.str.casefold()
    mask = pd.Series(False, index=conditions.index)
    for alias in INITIAL_CONDITION_ALIASES:
        mask |= text.str.contains(alias, regex=False, na=False)
    return set(conditions.loc[mask, "nct_id"])

def condition_ids(conditions, aliases=CONDITION_ALIASES):
    text = condition_key(conditions.condition)
    mask = pd.Series(False, index=conditions.index)
    for alias in aliases:
        mask |= text.str.contains(alias, regex=False, na=False)
    return set(conditions.loc[mask, "nct_id"])

def registry_url(nct_id):
    return f"https://clinicaltrials.gov/study/{nct_id}"

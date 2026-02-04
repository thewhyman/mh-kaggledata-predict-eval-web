import pandas as pd
from src.config import RAW_DATA_PATH

# ---------------------------------------------------------------------------
# Exact raw CSV headers  →  short snake_case names
# Order matches the 63 columns as they appear in the Kaggle CSV.
# ---------------------------------------------------------------------------
_RAW_TO_SHORT = {
    "Are you self-employed?":
        "self_employed",
    "How many employees does your company or organization have?":
        "company_size",
    "Is your employer primarily a tech company/organization?":
        "tech_company",
    "Is your primary role within your company related to tech/IT?":
        "tech_role",
    "Does your employer provide mental health benefits as part of healthcare coverage?":
        "mh_benefits",
    "Do you know the options for mental health care available under your employer-provided coverage?":
        "mh_options_known",
    "Has your employer ever formally discussed mental health (for example, as part of a wellness campaign or other official communication)?":
        "mh_discussed",
    "Does your employer offer resources to learn more about mental health concerns and options for seeking help?":
        "mh_resources",
    "Is your anonymity protected if you choose to take advantage of mental health or substance abuse treatment resources provided by your employer?":
        "mh_anonymity",
    "If a mental health issue prompted you to request a medical leave from work, asking for that leave would be:":
        "mh_medical_leave",
    "Do you think that discussing a mental health disorder with your employer would have negative consequences?":
        "mh_neg_consequences_employer",
    "Do you think that discussing a physical health issue with your employer would have negative consequences?":
        "ph_neg_consequences_employer",
    "Would you feel comfortable discussing a mental health disorder with your coworkers?":
        "mh_comfortable_coworkers",
    "Would you feel comfortable discussing a mental health disorder with your direct supervisor(s)?":
        "mh_comfortable_supervisor",
    "Do you feel that your employer takes mental health as seriously as physical health?":
        "mh_as_serious_as_ph",
    "Have you heard of or observed negative consequences for co-workers who have been open about mental health issues in your workplace?":
        "mh_observed_neg_consequences",
    "Do you have medical coverage (private insurance or state-provided) which includes treatment of \xa0mental health issues?":
        "mh_coverage",
    "Do you know local or online resources to seek help for a mental health disorder?":
        "mh_local_resources",
    "If you have been diagnosed or treated for a mental health disorder, do you ever reveal this to clients or business contacts?":
        "mh_reveal_clients",
    "If you have revealed a mental health issue to a client or business contact, do you believe this has impacted you negatively?":
        "mh_reveal_clients_impact",
    "If you have been diagnosed or treated for a mental health disorder, do you ever reveal this to coworkers or employees?":
        "mh_reveal_coworkers",
    "If you have revealed a mental health issue to a coworker or employee, do you believe this has impacted you negatively?":
        "mh_reveal_coworkers_impact",
    "Do you believe your productivity is ever affected by a mental health issue?":
        "mh_productivity",
    "If yes, what percentage of your work time (time performing primary or secondary job functions) is affected by a mental health issue?":
        "mh_productivity_pct",
    "Do you have previous employers?":
        "previous_employers",
    "Have your previous employers provided mental health benefits?":
        "prev_mh_benefits",
    "Were you aware of the options for mental health care provided by your previous employers?":
        "prev_mh_options_known",
    "Did your previous employers ever formally discuss mental health (as part of a wellness campaign or other official communication)?":
        "prev_mh_discussed",
    "Did your previous employers provide resources to learn more about mental health issues and how to seek help?":
        "prev_mh_resources",
    "Was your anonymity protected if you chose to take advantage of mental health or substance abuse treatment resources with previous employers?":
        "prev_mh_anonymity",
    "Do you think that discussing a mental health disorder with previous employers would have negative consequences?":
        "prev_mh_neg_consequences",
    "Do you think that discussing a physical health issue with previous employers would have negative consequences?":
        "prev_ph_neg_consequences",
    "Would you have been willing to discuss a mental health issue with your previous co-workers?":
        "prev_mh_comfortable_coworkers",
    "Would you have been willing to discuss a mental health issue with your direct supervisor(s)?":
        "prev_mh_comfortable_supervisor",
    "Did you feel that your previous employers took mental health as seriously as physical health?":
        "prev_mh_as_serious_as_ph",
    "Did you hear of or observe negative consequences for co-workers with mental health issues in your previous workplaces?":
        "prev_mh_observed_neg_consequences",
    "Would you be willing to bring up a physical health issue with a potential employer in an interview?":
        "ph_interview",
    "Why or why not?":
        "ph_interview_why",
    "Would you bring up a mental health issue with a potential employer in an interview?":
        "mh_interview",
    # NOTE: The second "Why or why not?" column in the raw CSV has the same
    # header as column 38.  pandas auto-suffixes it as "Why or why not?.1".
    "Why or why not?.1":
        "mh_interview_why",
    "Do you feel that being identified as a person with a mental health issue would hurt your career?":
        "mh_career_hurt",
    "Do you think that team members/co-workers would view you more negatively if they knew you suffered from a mental health issue?":
        "mh_viewed_negatively",
    "How willing would you be to share with friends and family that you have a mental illness?":
        "mh_share_friends_family",
    "Have you observed or experienced an unsupportive or badly handled response to a mental health issue in your current or previous workplace?":
        "mh_unsupportive_response",
    "Have your observations of how another individual who discussed a mental health disorder made you less likely to reveal a mental health issue yourself in your current workplace?":
        "mh_less_likely_reveal",
    "Do you have a family history of mental illness?":
        "mh_family_history",
    "Have you had a mental health disorder in the past?":
        "mh_past",
    "Do you currently have a mental health disorder?":
        "mh_current",
    "If yes, what condition(s) have you been diagnosed with?":
        "mh_current_conditions",
    "If maybe, what condition(s) do you believe you have?":
        "mh_maybe_conditions",
    "Have you been diagnosed with a mental health condition by a medical professional?":
        "mh_diagnosed",
    "If so, what condition(s) were you diagnosed with?":
        "mh_diagnosed_conditions",
    "Have you ever sought treatment for a mental health issue from a mental health professional?":
        "treatment",
    "If you have a mental health issue, do you feel that it interferes with your work when being treated effectively?":
        "mh_interfere_treated",
    "If you have a mental health issue, do you feel that it interferes with your work when NOT being treated effectively?":
        "mh_interfere_not_treated",
    "What is your age?":
        "age",
    "What is your gender?":
        "gender",
    "What country do you live in?":
        "resident_country",
    "What US state or territory do you live in?":
        "resident_state",
    "What country do you work in?":
        "work_country",
    "What US state or territory do you work in?":
        "work_state",
    "Which of the following best describes your work position?":
        "work_position",
    "Do you work remotely?":
        "work_remote",
}


def load_raw_csv(path=RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw Kaggle CSV and rename columns to short names."""
    df = pd.read_csv(path)
    # Only rename columns that exist in the file; ignore extras / missing
    # gracefully so the loader does not crash on slight header variations.
    rename_map = {col: _RAW_TO_SHORT[col] for col in df.columns if col in _RAW_TO_SHORT}
    df = df.rename(columns=rename_map)
    return df

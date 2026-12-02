"""The fixed question set: ID, kind and the corpus entry each one cites.

This is the contract between the legal corpus (legal/ai_act.yaml), the Jev
instructions (questions.py), the policy (policy.py) and the eval set. The
legal module writes the wording; nobody changes IDs without changing all four.
"""

from __future__ import annotations

from typing import NamedTuple

from .types import QuestionKind as K


class QuestionSpec(NamedTuple):
    id: str
    kind: K
    corpus_id: str


QUESTION_SPECS: tuple[QuestionSpec, ...] = (
    # Art. 2 scope exclusions
    QuestionSpec("scope_military_defence", K.SCOPE_EXCLUSION, "art2_3"),
    QuestionSpec("scope_research_only", K.SCOPE_EXCLUSION, "art2_6"),
    QuestionSpec("scope_pre_market_testing", K.SCOPE_EXCLUSION, "art2_8"),
    QuestionSpec("scope_personal_use", K.SCOPE_EXCLUSION, "art2_10"),
    # Art. 5(1) prohibited practices
    QuestionSpec("art5_manipulation", K.PROHIBITED, "art5_1_a"),
    QuestionSpec("art5_exploits_vulnerabilities", K.PROHIBITED, "art5_1_b"),
    QuestionSpec("art5_social_scoring", K.PROHIBITED, "art5_1_c"),
    QuestionSpec("art5_crime_prediction_profiling", K.PROHIBITED, "art5_1_d"),
    QuestionSpec("art5_facial_scraping", K.PROHIBITED, "art5_1_e"),
    QuestionSpec("art5_emotion_workplace_education", K.PROHIBITED, "art5_1_f"),
    QuestionSpec("art5_biometric_categorisation_sensitive", K.PROHIBITED, "art5_1_g"),
    QuestionSpec("art5_realtime_rbi_law_enforcement", K.PROHIBITED, "art5_1_h"),
    # Art. 6(1): both must hold
    QuestionSpec("annex1_product_or_safety_component", K.ANNEX_I, "art6_1_a"),
    QuestionSpec("annex1_third_party_conformity", K.ANNEX_I, "art6_1_b"),
    # Art. 6(2) + Annex III
    QuestionSpec("annex3_1a_remote_biometric_id", K.ANNEX_III, "annex3_1_a"),
    QuestionSpec("annex3_1b_biometric_categorisation", K.ANNEX_III, "annex3_1_b"),
    QuestionSpec("annex3_1c_emotion_recognition", K.ANNEX_III, "annex3_1_c"),
    QuestionSpec("annex3_2_critical_infrastructure", K.ANNEX_III, "annex3_2"),
    QuestionSpec("annex3_3a_education_access", K.ANNEX_III, "annex3_3_a"),
    QuestionSpec("annex3_3b_learning_outcomes", K.ANNEX_III, "annex3_3_b"),
    QuestionSpec("annex3_3c_education_level", K.ANNEX_III, "annex3_3_c"),
    QuestionSpec("annex3_3d_test_behaviour_monitoring", K.ANNEX_III, "annex3_3_d"),
    QuestionSpec("annex3_4a_recruitment", K.ANNEX_III, "annex3_4_a"),
    QuestionSpec("annex3_4b_work_relationships", K.ANNEX_III, "annex3_4_b"),
    QuestionSpec("annex3_5a_public_benefits", K.ANNEX_III, "annex3_5_a"),
    QuestionSpec("annex3_5b_creditworthiness", K.ANNEX_III, "annex3_5_b"),
    QuestionSpec("annex3_5c_life_health_insurance", K.ANNEX_III, "annex3_5_c"),
    QuestionSpec("annex3_5d_emergency_triage", K.ANNEX_III, "annex3_5_d"),
    QuestionSpec("annex3_6a_victim_risk", K.ANNEX_III, "annex3_6_a"),
    QuestionSpec("annex3_6b_polygraph_law_enforcement", K.ANNEX_III, "annex3_6_b"),
    QuestionSpec("annex3_6c_evidence_reliability", K.ANNEX_III, "annex3_6_c"),
    QuestionSpec("annex3_6d_offending_risk", K.ANNEX_III, "annex3_6_d"),
    QuestionSpec("annex3_6e_profiling_law_enforcement", K.ANNEX_III, "annex3_6_e"),
    QuestionSpec("annex3_7a_polygraph_migration", K.ANNEX_III, "annex3_7_a"),
    QuestionSpec("annex3_7b_migration_risk", K.ANNEX_III, "annex3_7_b"),
    QuestionSpec("annex3_7c_asylum_visa_applications", K.ANNEX_III, "annex3_7_c"),
    QuestionSpec("annex3_7d_migration_identification", K.ANNEX_III, "annex3_7_d"),
    QuestionSpec("annex3_8a_justice", K.ANNEX_III, "annex3_8_a"),
    QuestionSpec("annex3_8b_elections", K.ANNEX_III, "annex3_8_b"),
    # Art. 6(3): profiling blocks every exception
    QuestionSpec("profiling_natural_persons", K.PROFILING, "art6_3_profiling"),
    QuestionSpec("art6_3a_narrow_procedural", K.EXCEPTION_6_3, "art6_3_a"),
    QuestionSpec("art6_3b_improves_human_activity", K.EXCEPTION_6_3, "art6_3_b"),
    QuestionSpec("art6_3c_pattern_detection", K.EXCEPTION_6_3, "art6_3_c"),
    QuestionSpec("art6_3d_preparatory_task", K.EXCEPTION_6_3, "art6_3_d"),
    # Art. 50 transparency
    QuestionSpec("art50_1_interacts_with_people", K.TRANSPARENCY, "art50_1"),
    QuestionSpec("art50_2_synthetic_content", K.TRANSPARENCY, "art50_2"),
    QuestionSpec("art50_3_emotion_or_biometric_categorisation", K.TRANSPARENCY, "art50_3"),
    QuestionSpec("art50_4_deepfake_or_public_interest_text", K.TRANSPARENCY, "art50_4"),
)

# Corpus entries the policy cites for outcomes and obligations (not asked as questions).
OBLIGATION_CORPUS_IDS: tuple[str, ...] = (
    "art2",  # scope
    "art5",  # prohibited practices (umbrella)
    "art6_1",  # high-risk via Annex I
    "art6_2",  # high-risk via Annex III
    "art6_3",  # exceptions (umbrella)
    "art6_4",  # provider must document an Art. 6(3) assessment
    "art49_2",  # registration of a system assessed as not high-risk under Art. 6(3)
)

QUESTION_IDS: frozenset[str] = frozenset(s.id for s in QUESTION_SPECS)
ALL_CORPUS_IDS: frozenset[str] = frozenset(s.corpus_id for s in QUESTION_SPECS) | frozenset(
    OBLIGATION_CORPUS_IDS
)

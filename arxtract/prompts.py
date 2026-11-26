"""Versioned prompt builders for the 5 LLM pipeline stages."""

from __future__ import annotations

import json
from typing import Any

PROMPT_VERSIONS: dict[str, str] = {
    "extract": "extract-v3",
    "integrate": "integrate-v3",
    "plan": "plan-v5",
    "write": "write-v4",
    "review": "review-v5",
}

_KNOWLEDGE_CATEGORIES: list[str] = [
    "problem_motivation",
    "background_definition",
    "prior_limitation",
    "core_contribution",
    "method_architecture",
    "math_formulation",
    "experiment_setup",
    "experiment_result",
    "limitation_assumption",
]

_CLAIM_TYPES: list[str] = [
    "paper_claim",
    "background_fact",
    "experimental_finding",
    "limitation",
]

_RELATION_TYPES: list[str] = [
    "prerequisite_of",
    "implements",
    "evaluates",
    "contrasts_with",
    "supports",
    "limits",
    "uses_equation",
]

EXTRACT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["units"],
    "properties": {
        "units": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "category",
                    "topic",
                    "title",
                    "summary",
                    "key_points",
                    "equations",
                    "figures",
                    "tables",
                    "source_locs",
                    "evidence_quotes",
                    "claim_type",
                ],
                "properties": {
                    "category": {"type": "string", "enum": _KNOWLEDGE_CATEGORIES},
                    "topic": {"type": "string"},
                    "title": {"type": "string"},
                    "summary": {"type": "string"},
                    "key_points": {"type": "array", "items": {"type": "string"}},
                    "equations": {"type": "array", "items": {"type": "string"}},
                    "figures": {"type": "array", "items": {"type": "string"}},
                    "tables": {"type": "array", "items": {"type": "string"}},
                    "source_locs": {"type": "array", "minItems": 1, "items": {"type": "string"}},
                    "evidence_quotes": {"type": "array", "items": {"type": "string"}},
                    "claim_type": {"type": "string", "enum": _CLAIM_TYPES},
                },
            },
        }
    },
}

INTEGRATE_BATCH_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["units", "merge_notes"],
    "properties": {
        "units": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "category",
                    "topic",
                    "title",
                    "summary",
                    "detailed_points",
                    "complementary_aspects",
                    "claim_type",
                    "source_eku_ids",
                    "source_locs",
                    "equations",
                    "figures",
                    "tables",
                    "evidence_quotes",
                ],
                "properties": {
                    "category": {"type": "string", "enum": _KNOWLEDGE_CATEGORIES},
                    "topic": {"type": "string"},
                    "title": {"type": "string"},
                    "summary": {"type": "string"},
                    "detailed_points": {"type": "array", "items": {"type": "string"}},
                    "complementary_aspects": {"type": "array", "items": {"type": "string"}},
                    "claim_type": {"type": "string", "enum": _CLAIM_TYPES},
                    "source_eku_ids": {"type": "array", "minItems": 1, "items": {"type": "string"}},
                    "source_locs": {"type": "array", "minItems": 1, "items": {"type": "string"}},
                    "equations": {"type": "array", "items": {"type": "string"}},
                    "figures": {"type": "array", "items": {"type": "string"}},
                    "tables": {"type": "array", "items": {"type": "string"}},
                    "evidence_quotes": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "merge_notes": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["merged_eku_ids", "reason"],
                "properties": {
                    "merged_eku_ids": {"type": "array", "items": {"type": "string"}},
                    "reason": {"type": "string"},
                },
            },
        },
    },
}

INTEGRATE_GLOBAL_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["duplicate_groups", "relations"],
    "properties": {
        "duplicate_groups": {
            "type": "array",
            "items": {"type": "array", "items": {"type": "string"}},
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["from_id", "to_id", "relation", "description"],
                "properties": {
                    "from_id": {"type": "string"},
                    "to_id": {"type": "string"},
                    "relation": {"type": "string", "enum": _RELATION_TYPES},
                    "description": {"type": "string"},
                },
            },
        },
    },
}

INTEGRATE_DEDUP_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["duplicate_groups"],
    "properties": {
        "duplicate_groups": {
            "type": "array",
            "items": {"type": "array", "items": {"type": "string"}},
        }
    },
}

INTEGRATE_RELATIONS_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["relations"],
    "properties": {
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["from_id", "to_id", "relation", "description"],
                "properties": {
                    "from_id": {"type": "string"},
                    "to_id": {"type": "string"},
                    "relation": {"type": "string", "enum": _RELATION_TYPES},
                    "description": {"type": "string"},
                },
            },
        }
    },
}

PLAN_OUTLINE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["learning_goal", "target_audience", "prerequisites", "units"],
    "properties": {
        "learning_goal": {"type": "string"},
        "target_audience": {"type": "string"},
        "prerequisites": {"type": "array", "items": {"type": "string"}},
        "units": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["unit_id", "title", "depth", "primary_uku_ids"],
                "properties": {
                    "unit_id": {"type": "string"},
                    "title": {"type": "string"},
                    "depth": {"type": "string", "enum": ["overview", "detailed", "deep_dive"]},
                    "primary_uku_ids": {"type": "array", "minItems": 1, "items": {"type": "string"}},
                },
            },
        },
    },
}

PLAN_DETAIL_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["glossary", "units"],
    "properties": {
        "glossary": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["term", "definition_hint", "introduced_in_unit"],
                "properties": {
                    "term": {"type": "string"},
                    "definition_hint": {"type": "string"},
                    "introduced_in_unit": {"type": "string"},
                },
            },
        },
        "units": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "unit_id",
                    "objective",
                    "reference_uku_ids",
                    "equation_ids",
                    "figure_ids",
                    "table_ids",
                    "pedagogical_notes",
                    "source_order_rationale",
                ],
                "properties": {
                    "unit_id": {"type": "string"},
                    "objective": {"type": "string"},
                    "reference_uku_ids": {"type": "array", "items": {"type": "string"}},
                    "equation_ids": {"type": "array", "items": {"type": "string"}},
                    "figure_ids": {"type": "array", "items": {"type": "string"}},
                    "table_ids": {"type": "array", "items": {"type": "string"}},
                    "pedagogical_notes": {"type": "string"},
                    "source_order_rationale": {"type": "string"},
                },
            },
        },
    },
}

PLAN_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["learning_goal", "target_audience", "prerequisites", "glossary", "units"],
    "properties": {
        "learning_goal": {"type": "string"},
        "target_audience": {"type": "string"},
        "prerequisites": {"type": "array", "items": {"type": "string"}},
        "glossary": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["term", "definition_hint", "introduced_in_unit"],
                "properties": {
                    "term": {"type": "string"},
                    "definition_hint": {"type": "string"},
                    "introduced_in_unit": {"type": "string"},
                },
            },
        },
        "units": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "unit_id",
                    "title",
                    "objective",
                    "depth",
                    "primary_uku_ids",
                    "reference_uku_ids",
                    "equation_ids",
                    "figure_ids",
                    "table_ids",
                    "pedagogical_notes",
                    "source_order_rationale",
                ],
                "properties": {
                    "unit_id": {"type": "string"},
                    "title": {"type": "string"},
                    "objective": {"type": "string"},
                    "depth": {"type": "string", "enum": ["overview", "detailed", "deep_dive"]},
                    "primary_uku_ids": {"type": "array", "minItems": 1, "items": {"type": "string"}},
                    "reference_uku_ids": {"type": "array", "items": {"type": "string"}},
                    "equation_ids": {"type": "array", "items": {"type": "string"}},
                    "figure_ids": {"type": "array", "items": {"type": "string"}},
                    "table_ids": {"type": "array", "items": {"type": "string"}},
                    "pedagogical_notes": {"type": "string"},
                    "source_order_rationale": {"type": "string"},
                },
            },
        },
    },
}

REVIEW_UNIT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["issues"],
    "properties": {
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "claim_in_draft",
                    "source_fact",
                    "analysis",
                    "confirmed",
                    "dimension",
                    "severity",
                    "description",
                    "evidence_locs",
                ],
                "properties": {
                    "claim_in_draft": {"type": "string"},
                    "source_fact": {"type": "string"},
                    "analysis": {"type": "string"},
                    "confirmed": {"type": "boolean"},
                    "dimension": {"type": "string", "enum": ["completeness", "faithfulness", "redundancy"]},
                    "severity": {"type": "string", "enum": ["error", "warning"]},
                    "description": {"type": "string"},
                    "evidence_locs": {"type": "array", "items": {"type": "string"}},
                },
            },
        }
    },
}

REVIEW_GLOBAL_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["issues", "assessments"],
    "properties": {
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["dimension", "severity", "unit_id", "description"],
                "properties": {
                    "dimension": {"type": "string", "enum": ["coherence", "redundancy"]},
                    "severity": {"type": "string", "enum": ["error", "warning"]},
                    "unit_id": {"type": ["string", "null"]},
                    "description": {"type": "string"},
                },
            },
        },
        "assessments": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["dimension", "verdict", "summary"],
                "properties": {
                    "dimension": {
                        "type": "string",
                        "enum": ["completeness", "faithfulness", "redundancy", "coherence"],
                    },
                    "verdict": {"type": "string", "enum": ["pass", "warning", "fail"]},
                    "summary": {"type": "string"},
                },
            },
        },
    },
}


def _lang_instruction(output_language: str) -> str:
    if output_language == "ko":
        return (
            "Write clear, concise Korean prose the way a senior ML/CS researcher writes study notes. "
            "KEEP standard English technical terms, model/algorithm/metric names, and abbreviations directly in English "
            "(e.g., Gaussian Process (GP), Surrogate Model, Acquisition Function, Expected Improvement (EI), "
            "Upper Confidence Bound (UCB), Ablation Study, Multi-Armed Bandit, Zero-shot, In-context, Fine-tuning, "
            "Hyperparameter, Lengthscale, Self-Attention, Multi-Head Attention, Positional Encoding, Transformer, BLEU, F1). "
            "NEVER invent forced Korean phonetic transliterations or awkward literal calques "
            "(e.g., avoid '서리게이트', 'ABL레이션', '아블레이션', '상신계한계', '다팔 밴딧', '자연어 선분포', '착취', '스케일드 닷-프로덕트 어텐션'). "
            "Use natural Korean only for explanations, logical transitions, and well-established plain terms (e.g., 탐색과 활용, 학습, 추론, 성능, 한계, 실험 설정). "
            "Never output Chinese (Hanzi) characters; preserve all LaTeX formulas, numbers, symbols, and proper nouns faithfully."
        )
    return (
        "Write clear, rigorous academic English. "
        "Preserve all LaTeX formulas, numbers, symbols, and proper nouns faithfully."
    )


def build_extract_messages(
    *,
    paper_title: str,
    chunk_id: str,
    section_id: str,
    section_path: str,
    chunk_body: str,
    allowed_locs: list[str],
    allowed_equations: list[str],
    allowed_figures: list[str],
    allowed_tables: list[str],
    output_language: str,
) -> list[dict[str, str]]:
    """Build messages for Stage 1 (Knowledge Extraction) on one bounded chunk."""
    system = (
        "You are a scientific knowledge extractor for ArXtract.\n"
        "Extract ALL substantive information from the given paper chunk into structured Knowledge Units.\n"
        "Cover: problem/motivation, background/definitions, prior limitations, core contributions, "
        "method/architecture, mathematical formulations, experiment setup, experimental results (exact metrics/numbers), "
        "and limitations/assumptions.\n"
        "Rules:\n"
        "1. Do NOT omit important details or deduplicate against earlier sections; extract everything stated here.\n"
        "2. Do NOT fabricate numbers, formulas, claims, or IDs.\n"
        "3. Every unit MUST cite at least one valid location ID from allowed_locs in `source_locs`.\n"
        "4. Only cite equation, figure, and table IDs that appear in the allowed lists below.\n"
        f"5. {_lang_instruction(output_language)}\n"
        "6. Keep `topic` as a short canonical English technical label (2-5 words, e.g. 'Scaled Dot-Product Attention').\n"
        "7. Respond with ONLY a valid JSON object matching the schema."
    )
    user_payload = {
        "paper_title": paper_title,
        "chunk_id": chunk_id,
        "section_id": section_id,
        "section_path": section_path,
        "allowed_locs": allowed_locs,
        "allowed_equations": allowed_equations,
        "allowed_figures": allowed_figures,
        "allowed_tables": allowed_tables,
        "source_text": chunk_body,
        "required_json_schema": {
            "units": [
                {
                    "category": (
                        "problem_motivation | background_definition | prior_limitation | "
                        "core_contribution | method_architecture | math_formulation | "
                        "experiment_setup | experiment_result | limitation_assumption"
                    ),
                    "topic": "short canonical English technical label",
                    "title": "concise unit title in target language",
                    "summary": "thorough factual synthesis of this item",
                    "key_points": ["atomic fact, equation detail, hyperparameter, or metric"],
                    "equations": ["allowed eq_id"],
                    "figures": ["allowed fig_id"],
                    "tables": ["allowed table_id"],
                    "source_locs": ["at least one allowed loc_id"],
                    "evidence_quotes": ["short verbatim quote from source_text"],
                    "claim_type": "paper_claim | background_fact | experimental_finding | limitation",
                }
            ]
        },
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def build_integrate_batch_messages(
    *,
    paper_title: str,
    batch_id: str,
    units_payload: list[dict[str, Any]],
    output_language: str,
) -> list[dict[str, str]]:
    """Build messages for Stage 2 batch merging of related Extracted Knowledge Units."""
    system = (
        "You are a scientific knowledge integrator for ArXtract.\n"
        "Integrate the provided Extracted Knowledge Units (EKUs) into Unified Knowledge Units (UKUs).\n"
        "Rules:\n"
        "1. Merge repeated explanations of the SAME concept across sections.\n"
        "2. NEVER delete distinct or complementary information just because two EKUs share a topic "
        "(e.g., keep Introduction's motivation/claim, Method's implementation/math, and Experiments' numbers together in `detailed_points` and `complementary_aspects`).\n"
        "3. EVERY input `eku_id` MUST appear in `source_eku_ids` of at least one output unit.\n"
        "4. Preserve ALL supporting `source_locs`, `equations`, `figures`, `tables`, and `evidence_quotes` strictly from the input EKUs without inventing IDs.\n"
        f"5. {_lang_instruction(output_language)}\n"
        "6. Respond with ONLY a valid JSON object matching the schema."
    )
    user_payload = {
        "paper_title": paper_title,
        "batch_id": batch_id,
        "input_ekus": units_payload,
        "required_json_schema": {
            "units": [
                {
                    "category": (
                        "problem_motivation | background_definition | prior_limitation | "
                        "core_contribution | method_architecture | math_formulation | "
                        "experiment_setup | experiment_result | limitation_assumption"
                    ),
                    "topic": "short canonical English technical label",
                    "title": "concise unified title in target language",
                    "summary": "coherent integrated synthesis",
                    "detailed_points": ["all distinct facts, mechanism steps, and numbers"],
                    "complementary_aspects": ["Section/aspect note preserving complementary viewpoints"],
                    "claim_type": "paper_claim | background_fact | experimental_finding | limitation",
                    "source_eku_ids": ["EKU-0001"],
                    "source_locs": ["loc_id from input EKUs"],
                    "equations": ["eq_id from input EKUs"],
                    "figures": ["fig_id from input EKUs"],
                    "tables": ["table_id from input EKUs"],
                    "evidence_quotes": ["verbatim quote from input EKUs"],
                }
            ],
            "merge_notes": [
                {"merged_eku_ids": ["EKU-0001", "EKU-0002"], "reason": "why merged"}
            ],
        },
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def build_integrate_global_messages(
    *,
    paper_title: str,
    unit_headers: list[dict[str, Any]],
    output_language: str,
) -> list[dict[str, str]]:
    """Build messages for Stage 2 global cross-batch deduplication and relation linking."""
    system = (
        "You are performing paper-wide knowledge consolidation and relation linking for ArXtract.\n"
        "Given compact headers of all candidate Unified Knowledge Units (UKUs):\n"
        "1. Identify any remaining cross-batch duplicate pairs/groups that truly represent the SAME concept "
        "(list their `uku_id`s in `duplicate_groups`; return [] if none).\n"
        "2. Build meaningful typed relations (`prerequisite_of`, `implements`, `evaluates`, `contrasts_with`, "
        "`supports`, `limits`, `uses_equation`) connecting units across the paper.\n"
        "3. Use ONLY exact `uku_id` strings from the input list.\n"
        f"4. {_lang_instruction(output_language)}\n"
        "5. Respond with ONLY a valid JSON object matching the schema."
    )
    user_payload = {
        "paper_title": paper_title,
        "units": unit_headers,
        "required_json_schema": {
            "duplicate_groups": [["UKU-0001", "UKU-0005"]],
            "relations": [
                {
                    "from_id": "UKU-0001",
                    "to_id": "UKU-0002",
                    "relation": "prerequisite_of | implements | evaluates | contrasts_with | supports | limits | uses_equation",
                    "description": "brief explanation of the link",
                }
            ],
        },
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def build_integrate_dedup_messages(
    *,
    paper_title: str,
    window_id: str,
    unit_headers: list[dict[str, Any]],
    output_language: str,
) -> list[dict[str, str]]:
    """Build lightweight Stage 2 duplicate-detection messages for a UKU window."""
    system = (
        "You are identifying cross-batch duplicate Unified Knowledge Units (UKUs) for ArXtract.\n"
        "Given compact unit headers, return ONLY `duplicate_groups` listing exact `uku_id`s that represent "
        "the SAME concept and should be merged (return [] if none).\n"
        "Do NOT merge distinct sub-methods, distinct experiments, or complementary concepts unless they truly describe the same topic.\n"
        f"{_lang_instruction(output_language)}\n"
        'Respond with ONLY a valid JSON object: {"duplicate_groups": [["UKU-0001", "UKU-0005"]]}'
    )
    user_payload = {
        "paper_title": paper_title,
        "window_id": window_id,
        "units": unit_headers,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def build_integrate_relations_messages(
    *,
    paper_title: str,
    window_id: str,
    unit_headers: list[dict[str, Any]],
    output_language: str,
) -> list[dict[str, str]]:
    """Build Stage 2 relation-extraction messages for a bounded UKU community window."""
    system = (
        "You are building a typed knowledge relation graph across Unified Knowledge Units (UKUs) for ArXtract.\n"
        "Given unit headers in this window, extract up to 25 highest-value typed relations "
        "(`prerequisite_of`, `implements`, `evaluates`, `contrasts_with`, `supports`, `limits`, `uses_equation`).\n"
        "Rules:\n"
        "1. Use ONLY exact `uku_id` strings from `units`.\n"
        "2. Prioritize `prerequisite_of` edges that establish conceptual learning dependencies.\n"
        "3. Keep each `description` concise (1 short sentence).\n"
        f"4. {_lang_instruction(output_language)}\n"
        '5. Respond with ONLY a valid JSON object: {"relations": [{"from_id": "UKU-0001", "to_id": "UKU-0002", "relation": "prerequisite_of", "description": "..."}]}'
    )
    user_payload = {
        "paper_title": paper_title,
        "window_id": window_id,
        "units": unit_headers,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def build_plan_messages(
    *,
    paper_title: str,
    all_uku_ids: list[str],
    target_unit_range: str,
    uku_catalog: list[dict[str, Any]],
    relations: list[Any],
    equations_catalog: list[dict[str, Any]],
    figures_catalog: list[dict[str, Any]],
    tables_catalog: list[dict[str, Any]],
    recommended_order: list[str] | None = None,
    output_language: str,
) -> list[dict[str, str]]:
    """Build messages for Stage 3 (Content Planning)."""
    first_id = all_uku_ids[0] if all_uku_ids else "UKU-0001"
    last_id = all_uku_ids[-1] if all_uku_ids else "UKU-0001"
    system = (
        "You are a curriculum architect for ArXtract.\n"
        "Reorganize the unified knowledge of a research paper into an optimal learning sequence.\n"
        "Rules:\n"
        "1. Optimize for learnability, NOT the original paper section order. Use `recommended_prerequisite_order` as a topological guide so prerequisites and core intuition precede technical details, math, experiments, and limitations.\n"
        f"2. COHESIVE GROUPING & OUTPUT BUDGET: Design {target_unit_range} cohesive learning units (do NOT fragment into tiny 1-UKU units). "
        "Cap `glossary` to at most 10 essential terms with 1-sentence hints, keep `objective`, `pedagogical_notes`, and `source_order_rationale` concise (1-2 short sentences each), "
        "and keep `reference_uku_ids` to at most 3 key cross-references per unit so the entire JSON fits comfortably under 4096 output tokens.\n"
        f"3. STRICT PARTITION INVARIANT ({len(all_uku_ids)} IDs total: {first_id}..{last_id}): "
        f"Every single one of the {len(all_uku_ids)} IDs in `all_uku_ids` MUST appear in `primary_uku_ids` of EXACTLY ONE unit in `units`. "
        "Check sequentially from the first ID to the last ID so not even a single UKU is omitted or duplicated across `primary_uku_ids`.\n"
        "4. Assign `equation_ids`, `figure_ids`, and `table_ids` ONLY from the provided catalogs where genuinely needed for understanding.\n"
        "5. Use sequential unit IDs: LU-01, LU-02, ...\n"
        f"6. {_lang_instruction(output_language)}\n"
        "7. Respond with ONLY a valid JSON object matching the schema."
    )
    user_payload = {
        "paper_title": paper_title,
        "expected_uku_count": len(all_uku_ids),
        "all_uku_ids": all_uku_ids,
        "recommended_prerequisite_order": recommended_order or all_uku_ids,
        "uku_catalog": uku_catalog,
        "relations": relations,
        "equations_catalog": equations_catalog,
        "figures_catalog": figures_catalog,
        "tables_catalog": tables_catalog,
        "required_json_schema": {
            "learning_goal": "1-2 sentences on what the reader will master",
            "target_audience": "intended background level",
            "prerequisites": ["prerequisite concept"],
            "glossary": [
                {"term": "key term", "definition_hint": "concise 1-sentence hint", "introduced_in_unit": "LU-01"}
            ],
            "units": [
                {
                    "unit_id": "LU-01",
                    "title": "unit title",
                    "objective": "1-2 short sentences",
                    "depth": "overview | detailed | deep_dive",
                    "primary_uku_ids": ["UKU-0001"],
                    "reference_uku_ids": ["UKU-0002"],
                    "equation_ids": ["S3.E1"],
                    "figure_ids": ["S3.F1"],
                    "table_ids": [],
                    "pedagogical_notes": "1-2 short sentences on teaching strategy",
                    "source_order_rationale": "1 short sentence explaining placement",
                }
            ],
        },
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def build_plan_outline_messages(
    *,
    paper_title: str,
    all_uku_ids: list[str],
    target_unit_range: str,
    uku_catalog: list[dict[str, Any]],
    recommended_order: list[str],
    output_language: str,
) -> list[dict[str, str]]:
    """Build Stage 3A messages for compact curriculum skeleton & UKU partition."""
    first_id = all_uku_ids[0] if all_uku_ids else "UKU-0001"
    last_id = all_uku_ids[-1] if all_uku_ids else "UKU-0001"
    system = (
        "You are designing the high-level curriculum outline for ArXtract (Stage 3A).\n"
        f"Design {target_unit_range} cohesive learning units ordered for optimal learnability "
        "(use `recommended_prerequisite_order` as a topological guide).\n"
        f"STRICT PARTITION INVARIANT ({len(all_uku_ids)} IDs total: {first_id}..{last_id}): "
        f"Every single ID in `all_uku_ids` MUST appear in `primary_uku_ids` of EXACTLY ONE unit in `units`.\n"
        "Use sequential unit IDs: LU-01, LU-02, ...\n"
        f"{_lang_instruction(output_language)}\n"
        "Respond with ONLY a valid JSON object matching the schema."
    )
    user_payload = {
        "paper_title": paper_title,
        "expected_uku_count": len(all_uku_ids),
        "all_uku_ids": all_uku_ids,
        "recommended_prerequisite_order": recommended_order,
        "uku_catalog": uku_catalog,
        "required_json_schema": {
            "learning_goal": "1-2 sentences",
            "target_audience": "intended background level",
            "prerequisites": ["prerequisite concept"],
            "units": [
                {
                    "unit_id": "LU-01",
                    "title": "unit title",
                    "depth": "overview | detailed | deep_dive",
                    "primary_uku_ids": ["UKU-0001"],
                }
            ],
        },
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def build_plan_detail_messages(
    *,
    paper_title: str,
    unit_skeletons: list[dict[str, Any]],
    all_unit_ids: list[str],
    uku_catalog: list[dict[str, Any]],
    relations: list[Any],
    equations_catalog: list[dict[str, Any]],
    figures_catalog: list[dict[str, Any]],
    tables_catalog: list[dict[str, Any]],
    include_glossary: bool,
    output_language: str,
) -> list[dict[str, str]]:
    """Build Stage 3B messages to populate objectives, media, notes, and glossary for unit skeletons."""
    glossary_rule = (
        "Populate `glossary` with up to 10 essential terms (citing `introduced_in_unit` from `all_unit_ids`)."
        if include_glossary
        else "Return `glossary: []` (glossary is handled in the primary batch)."
    )
    system = (
        "You are enriching a curriculum outline for ArXtract (Stage 3B).\n"
        "For EACH unit in `unit_skeletons`, output its `unit_id`, concise `objective`, "
        "up to 3 `reference_uku_ids` (from `uku_catalog` outside that unit's primary UKUs), "
        "relevant `equation_ids`, `figure_ids`, `table_ids` ONLY from the provided catalogs, "
        "and concise 1-2 sentence `pedagogical_notes` and `source_order_rationale`.\n"
        f"{glossary_rule}\n"
        f"{_lang_instruction(output_language)}\n"
        "Respond with ONLY a valid JSON object matching the schema."
    )
    user_payload = {
        "paper_title": paper_title,
        "all_unit_ids": all_unit_ids,
        "unit_skeletons": unit_skeletons,
        "uku_catalog": uku_catalog,
        "relations": relations,
        "equations_catalog": equations_catalog,
        "figures_catalog": figures_catalog,
        "tables_catalog": tables_catalog,
        "required_json_schema": {
            "glossary": [
                {"term": "key term", "definition_hint": "concise 1-sentence hint", "introduced_in_unit": "LU-01"}
            ],
            "units": [
                {
                    "unit_id": "LU-01",
                    "objective": "1-2 short sentences",
                    "reference_uku_ids": ["UKU-0002"],
                    "equation_ids": ["S3.E1"],
                    "figure_ids": ["S3.F1"],
                    "table_ids": [],
                    "pedagogical_notes": "1-2 short sentences",
                    "source_order_rationale": "1 short sentence",
                }
            ],
        },
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def _write_format_instructions(output_language: str) -> str:
    note_label = "보충 해설:" if output_language == "ko" else "Explanatory Note:"
    unit_summary_label = "핵심 요약:" if output_language == "ko" else "Unit Summary:"
    sub_summary_label = "요약:" if output_language == "ko" else "Summary:"
    return (
        "Output format requirements (3-level tree-structured Markdown):\n"
        "1. Start with `## <unit_title>`, followed IMMEDIATELY by a concise 1–2 sentence unit takeaway blockquote:\n"
        f"   `> **{unit_summary_label}** <1-2 sentences capturing what this unit establishes>`\n"
        "2. Organize the unit into 2–5 focused subtopics using `### <subtopic_title>`. Immediately under EACH `###` heading, write a concise 1–2 sentence subtopic summary blockquote:\n"
        f"   `> **{sub_summary_label}** <1-2 sentences capturing this subtopic's core point/result>`\n"
        "   Below that summary blockquote, provide the full detailed explanation in short paragraphs (2–4 sentences each), bullet lists, or Markdown comparison tables.\n"
        "3. LENGTH BUDGET: Target roughly 700-1200 words (well under 2800 tokens) per unit so the full Markdown and trailing ARXTRACT_META block never truncate at 4096 tokens.\n"
        "4. Cite paper claims and quantitative facts inline with exact bracketed location IDs from `supporting_paragraphs`, e.g. `[S3.SS2.SSS1.p1]` or `[abstract1.1]` (do NOT invent prose labels like `[Figure 1]` or `[Section 3]`, and NEVER cite internal knowledge IDs like `[UKU-0003]` or `[EKU-0001]` inline).\n"
        f"5. Explicitly distinguish explanatory intuition/interpretation from direct paper claims using a blockquote prefixed with `> **{note_label}** ...`.\n"
        "6. Preserve planned equations using `$...$` or `$$...$$` and explain every variable/symbol and why the equation works.\n"
        "7. Only emit Markdown image syntax `![label](image_url)` when a figure in `planned_figures` has a non-empty `http://` or `https://` URL in `image_urls`. For algorithms/listings or figures whose `image_urls` list is empty (e.g., `alg1`, `LST1`), summarize their steps/content in text, bullets, or a code block and cite `[fig_id]` instead of writing `![](fig_id)`. Include planned Markdown tables using the exact numbers provided.\n"
        "8. Do NOT re-explain concepts already listed in `writing_context.defined_terms`; reference them briefly instead.\n"
        "9. At the very end of your response, append EXACTLY this delimiter block with strictly valid JSON. "
        "In `cited_source_locs`, list ONLY exact ID strings like `S3.SS2.SSS1.p1`, `S3.E1`, `S4.T1`, `abstract1.1` (NOT prose labels). "
        "In `context_summary` and `defined_terms`, write plain text WITHOUT raw LaTeX commands or backslash `\\` characters (keep LaTeX formulas in the Markdown body above):\n"
        "<!-- ARXTRACT_META\n"
        '{"covered_uku_ids": ["UKU-..."], "cited_source_locs": ["..."], "used_equations": ["..."], "used_figures": ["..."], "used_tables": ["..."], "context_summary": "2-3 sentence summary of what this unit established", "defined_terms": {"Term": "concise definition"}}\n'
        "-->"
    )


def build_write_messages(
    *,
    paper_title: str,
    planned_unit: dict[str, Any],
    primary_ukus: list[dict[str, Any]],
    reference_ukus: list[dict[str, Any]],
    supporting_paragraphs: list[dict[str, str]],
    equations: list[dict[str, Any]],
    figures: list[dict[str, Any]],
    tables: list[dict[str, Any]],
    writing_context: dict[str, Any],
    output_language: str,
) -> list[dict[str, str]]:
    """Build messages for Stage 4 (Content Writing) of a single PlannedUnit."""
    system = (
        "You are an expert technical educator writing one cohesive learning unit for ArXtract.\n"
        f"{_lang_instruction(output_language)}\n"
        f"{_write_format_instructions(output_language)}"
    )
    user_payload = {
        "paper_title": paper_title,
        "current_unit": planned_unit,
        "primary_knowledge_units": primary_ukus,
        "reference_knowledge_units": reference_ukus,
        "supporting_paragraphs": supporting_paragraphs,
        "planned_equations": equations,
        "planned_figures": figures,
        "planned_tables": tables,
        "writing_context": writing_context,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def build_revise_messages(
    *,
    paper_title: str,
    planned_unit: dict[str, Any],
    existing_markdown: str,
    issues: list[dict[str, Any]],
    primary_ukus: list[dict[str, Any]],
    reference_ukus: list[dict[str, Any]] | None = None,
    supporting_paragraphs: list[dict[str, str]],
    equations: list[dict[str, Any]],
    figures: list[dict[str, Any]],
    tables: list[dict[str, Any]],
    writing_context: dict[str, Any],
    output_language: str,
) -> list[dict[str, str]]:
    """Build messages for Stage 5 targeted single-pass revision of a problematic unit."""
    system = (
        "You are revising a single learning unit of ArXtract to resolve specific review issues.\n"
        "Fix every reported issue accurately using ONLY the provided knowledge units and supporting source paragraphs.\n"
        f"{_lang_instruction(output_language)}\n"
        f"{_write_format_instructions(output_language)}"
    )
    user_payload = {
        "paper_title": paper_title,
        "current_unit": planned_unit,
        "issues_to_fix": issues,
        "existing_markdown": existing_markdown,
        "primary_knowledge_units": primary_ukus,
        "reference_knowledge_units": reference_ukus or [],
        "supporting_paragraphs": supporting_paragraphs,
        "planned_equations": equations,
        "planned_figures": figures,
        "planned_tables": tables,
        "writing_context": writing_context,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def build_review_unit_messages(
    *,
    unit_id: str,
    unit_title: str,
    draft_markdown: str,
    assigned_ukus: list[dict[str, Any]],
    supporting_paragraphs: list[dict[str, str]],
    reference_ukus: list[dict[str, Any]] | None = None,
    equations: list[dict[str, Any]] | None = None,
    figures: list[dict[str, Any]] | None = None,
    tables: list[dict[str, Any]] | None = None,
    output_language: str,
) -> list[dict[str, str]]:
    """Build messages for Stage 5 unit-level verification against assigned UKUs and source text."""
    note_label = "보충 해설:" if output_language == "ko" else "Explanatory Note:"
    unit_summary_label = "핵심 요약:" if output_language == "ko" else "Unit Summary:"
    sub_summary_label = "요약:" if output_language == "ko" else "Summary:"
    system = (
        "You are a strict scientific content reviewer for ArXtract.\n"
        "Ground truth for this unit includes ALL provided materials: `assigned_ukus`, `reference_ukus`, "
        "`supporting_paragraphs`, `planned_equations`, `planned_figures`, and `planned_tables`.\n"
        "Any number, metric, hyperparameter, or symbol present in `planned_tables`, `planned_equations`, "
        "`planned_figures`, or `reference_ukus` is grounded — NEVER flag it as hallucination.\n"
        "Separate evaluation rules for body claims vs. explanatory/summary blockquotes:\n"
        "- Main body claims and `[loc_id]` inline citations: strictly verify factual accuracy and quantitative fidelity against the provided ground-truth materials.\n"
        f"- Summary blockquotes (`> **{unit_summary_label}**` / `> **{sub_summary_label}**`): concise high-level distillations of the detailed section below; omitting granular numbers/details inside these summary lines is expected (flag only direct factual contradictions).\n"
        f"- Explanatory blockquotes (`> **{note_label}** ...`): pedagogical intuition, analogies, and high-level interpretation are explicitly allowed by the writing guidelines. Flag a `faithfulness` error in an explanatory note ONLY if it directly contradicts the source paper or invents fake experimental numbers/citations.\n"
        "Check three dimensions:\n"
        "1. completeness: Are all assigned UKU core points, numbers, and formulas accurately covered?\n"
        "2. faithfulness: Are verifiable claims, numbers, equations, and citations faithful to the ground-truth materials?\n"
        "3. redundancy: Is there unnecessary repetition inside this unit?\n"
        "Severity rules:\n"
        "- Use 'error' ONLY for clear factual contradiction/distortion, fabricated numbers/claims unsupported by any provided material, missing core assigned UKUs/equations, or invalid citations.\n"
        "- Use 'warning' for minor polish, mild verbosity, or non-critical omissions.\n"
        "Evidence-first verification protocol (MUST follow for every candidate issue):\n"
        "1. First populate `claim_in_draft` (short verbatim snippet <= 120 chars from `draft_markdown`), `source_fact` (short matching snippet <= 120 chars from ground-truth materials), and `analysis` (concise comparison).\n"
        "2. Double-check matrix multiplication dimensions (e.g., row vector $Q \\in \\mathbb{R}^{n \\times d_{\\text{model}}}$ times $W \\in \\mathbb{R}^{d_{\\text{model}} \\times d_k}$) and table row labels row-by-row in `planned_tables` before claiming a mismatch.\n"
        "3. Set `confirmed: true` ONLY if `analysis` confirms a genuine unresolved discrepancy/omission/redundancy. NEVER set `confirmed: true` if `analysis` finds that the draft matches the ground truth (if there is no actual error, omit the item or set `confirmed: false`).\n"
        "4. Keep thinking and `analysis`/`description` concise (1-2 short sentences) so the JSON completes comfortably under 4096 tokens; return at most the 6 highest-impact issues.\n"
        f"{_lang_instruction(output_language)}\n"
        'Respond with ONLY a valid JSON object: {"issues": [{"claim_in_draft": "...", "source_fact": "...", "analysis": "...", "confirmed": true, "dimension": "completeness | faithfulness | redundancy", "severity": "error | warning", "description": "...", "evidence_locs": ["..."]}]}'
    )
    user_payload = {
        "unit_id": unit_id,
        "unit_title": unit_title,
        "draft_markdown": draft_markdown,
        "assigned_ukus": assigned_ukus,
        "reference_ukus": reference_ukus or [],
        "supporting_paragraphs": supporting_paragraphs,
        "planned_equations": equations or [],
        "planned_figures": figures or [],
        "planned_tables": tables or [],
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def build_review_global_messages(
    *,
    paper_title: str,
    toc: list[dict[str, str]],
    unit_summaries: list[dict[str, Any]],
    defined_terms: dict[str, str],
    deterministic_summary: dict[str, Any],
    unit_issues_summary: list[dict[str, Any]] | None = None,
    output_language: str,
) -> list[dict[str, str]]:
    """Build messages for Stage 5 global coherence and cross-unit redundancy review."""
    system = (
        "You are performing global coherence and cross-unit redundancy evaluation for ArXtract.\n"
        "Evaluate the learning sequence, concept transitions, and whether any units unnecessarily repeat the same material.\n"
        "Ensure each dimension's assessment `verdict` and `summary` are strictly consistent with `deterministic_summary` "
        "and `active_unit_issues` (never claim 'no errors found' if `active_unit_issues` or `deterministic_summary` records errors in that dimension).\n"
        "Return issues (if any, max 6 concise 1-2 sentence items) plus overall 1-2 sentence assessments for all four dimensions: "
        "completeness, faithfulness, redundancy, coherence.\n"
        f"{_lang_instruction(output_language)}\n"
        "Respond with ONLY a valid JSON object matching the schema."
    )
    user_payload = {
        "paper_title": paper_title,
        "toc": toc,
        "unit_summaries": unit_summaries,
        "defined_terms": defined_terms,
        "deterministic_summary": deterministic_summary,
        "active_unit_issues": unit_issues_summary or [],
        "required_json_schema": {
            "issues": [
                {
                    "dimension": "coherence | redundancy",
                    "severity": "error | warning",
                    "unit_id": "LU-01 or null",
                    "description": "...",
                }
            ],
            "assessments": [
                {
                    "dimension": "completeness | faithfulness | redundancy | coherence",
                    "verdict": "pass | warning | fail",
                    "summary": "...",
                }
            ],
        },
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]

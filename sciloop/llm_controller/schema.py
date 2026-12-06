"""Action schema (structured output) and a strict structural validator.

`ACTION_SCHEMA` documents every field, including numeric bounds. The API's
structured-output mode does not accept numeric/string-length/array-length
keywords, so `api_schema()` strips them; those bounds, plus everything the
schema cannot express, are enforced in code (`check_structure` here and the
semantic validator in validate_plan.py).
"""
from __future__ import annotations

import copy
import hashlib
import json

from .dsl import ATOM_KINDS, RANKING_KEYS

HYPOTHESIS_TYPES = ("exploit_family", "explore_unqueried_region", "probe_surrogate_weakness",
                    "uncertainty_resolution", "replicate_success")

# Outcome criteria (deterministic, measured on revealed labels of the hypothesis's picks).
CRITERIA = ("hit_rate_at_least", "hit_rate_at_most", "median_residual_below",
            "median_residual_above", "median_abs_residual_at_least")

# Which criteria each hypothesis type may use.
ALLOWED_CRITERIA = {
    "exploit_family": ("hit_rate_at_least",),
    "replicate_success": ("hit_rate_at_least",),
    "explore_unqueried_region": ("hit_rate_at_least", "hit_rate_at_most"),
    "probe_surrogate_weakness": ("median_residual_below", "median_residual_above"),
    "uncertainty_resolution": ("median_abs_residual_at_least",),
}

NULLABLE_NUMBER = {"anyOf": [{"type": "number"}, {"type": "null"}]}
NULLABLE_INT = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
NULLABLE_STRING = {"anyOf": [{"type": "string"}, {"type": "null"}]}
STR_LIST = {"type": "array", "items": {"type": "string"}, "maxItems": 8}

ATOM_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["kind", "values", "low", "high", "negate"],
    "properties": {
        "kind": {"type": "string", "enum": list(ATOM_KINDS)},
        "values": {"type": "array", "items": {"type": "string"}, "maxItems": 50},
        "low": NULLABLE_NUMBER,
        "high": NULLABLE_NUMBER,
        "negate": {"type": "boolean"},
    },
}

FILTER_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["all_of"],
    "properties": {
        "all_of": {
            "type": "array", "maxItems": 8,
            "items": {
                "type": "object", "additionalProperties": False, "required": ["any_of"],
                "properties": {"any_of": {"type": "array", "minItems": 1, "maxItems": 6, "items": ATOM_SCHEMA}},
            },
        },
    },
}

# Machine-readable scope declarations (D10). The audit decides severities from these fields only;
# the free-text claim is never parsed.
#   selection_scope   top_ranked: the hypothesis tests the top of its ranking within the filter
#                     (e.g. "the lowest-mu candidates"); concentration at that edge is the objective.
#                     region: the claim is about the whole filtered/bounded region; picks concentrated
#                     at one edge of it do not represent the region (critical).
#   composition_scope restricted: every element of every pick must belong to allowed_composition
#                     (elements and/or group names); a violation is critical.
#                     inclusive: allowed_composition is the core; additional elements are permitted
#                     and reported. unrestricted: no composition-class claim; allowed_composition empty.
SELECTION_SCOPES = ("top_ranked", "region")
COMPOSITION_SCOPES = ("restricted", "inclusive", "unrestricted")

MAX_HYPOTHESES = 8
HYPOTHESIS_IDS = tuple(f"H{i}" for i in range(1, MAX_HYPOTHESES + 1))   # plan-local ids; ledger ids are R<round>-<id>

HYPOTHESIS_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["id", "type", "claim", "revises", "filter", "ranking", "quota", "accept_overflow",
                 "forecast", "success_criterion", "selection_scope", "composition_scope", "allowed_composition"],
    "properties": {
        "id": {"type": "string", "enum": list(HYPOTHESIS_IDS)},   # enum survives api_schema(): enforced by strict decoding
        "type": {"type": "string", "enum": list(HYPOTHESIS_TYPES)},
        "claim": {"type": "string", "maxLength": 400},
        "revises": NULLABLE_STRING,
        "filter": FILTER_SCHEMA,
        "ranking": {
            "type": "object", "additionalProperties": False, "required": ["key", "k", "max_per_chemsys"],
            "properties": {
                "key": {"type": "string", "enum": list(RANKING_KEYS)},
                "k": NULLABLE_NUMBER,
                "max_per_chemsys": NULLABLE_INT,
            },
        },
        "quota": {"type": "integer", "minimum": 1},
        "accept_overflow": {"type": "boolean"},
        "forecast": {
            "type": "object", "additionalProperties": False, "required": ["hit_rate"],
            "properties": {"hit_rate": {"type": "number", "minimum": 0, "maximum": 1}},
        },
        "success_criterion": {
            "type": "object", "additionalProperties": False, "required": ["metric", "threshold"],
            "properties": {
                "metric": {"type": "string", "enum": list(CRITERIA)},
                "threshold": {"type": "number"},
            },
        },
        "selection_scope": {"type": "string", "enum": list(SELECTION_SCOPES)},
        "composition_scope": {"type": "string", "enum": list(COMPOSITION_SCOPES)},
        "allowed_composition": {"type": "array", "items": {"type": "string"}, "maxItems": 50},
    },
}

LANDSCAPE_KEYS = ("promising_regions", "underexplored_regions", "surrogate_weaknesses",
                  "high_uncertainty_regions", "lessons_from_previous_rounds")

ACTION_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["landscape_assessment", "hypotheses", "notebook"],
    "properties": {
        "landscape_assessment": {
            "type": "object", "additionalProperties": False,
            "required": list(LANDSCAPE_KEYS),
            "properties": {k: STR_LIST for k in LANDSCAPE_KEYS},
        },
        "hypotheses": {"type": "array", "minItems": 1, "maxItems": MAX_HYPOTHESES, "items": HYPOTHESIS_SCHEMA},
        "notebook": {"type": "string", "maxLength": 1800},
    },
}

_UNSUPPORTED = ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
                "minLength", "maxLength", "pattern", "minItems", "maxItems")


def api_schema(schema=ACTION_SCHEMA):
    """Copy with keywords the structured-output API does not accept removed."""
    s = copy.deepcopy(schema)

    def strip(node):
        if isinstance(node, dict):
            for k in _UNSUPPORTED:
                node.pop(k, None)
            for v in node.values():
                strip(v)
        elif isinstance(node, list):
            for v in node:
                strip(v)
    strip(s)
    return s


def schema_sha256(schema=ACTION_SCHEMA) -> str:
    return hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()


# -- structural validator (the subset of JSON Schema used above) --------------
def check_structure(obj, schema=ACTION_SCHEMA, path="$") -> list:
    import re

    errs = []
    if "anyOf" in schema:
        if all(check_structure(obj, s, path) for s in schema["anyOf"]):
            errs.append(f"{path}: matches no allowed alternative")
        return errs
    t = schema.get("type")
    tmap = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}
    if t == "integer":
        ok = isinstance(obj, int) and not isinstance(obj, bool)
    elif t == "number":
        ok = isinstance(obj, (int, float)) and not isinstance(obj, bool)
    else:
        ok = isinstance(obj, tmap[t]) if t else True
    if not ok:
        return [f"{path}: expected {t}"]
    if "enum" in schema and obj not in schema["enum"]:
        errs.append(f"{path}: {obj!r} not in {schema['enum']}")
    if t in ("integer", "number"):
        if "minimum" in schema and obj < schema["minimum"]:
            errs.append(f"{path}: below minimum {schema['minimum']}")
        if "maximum" in schema and obj > schema["maximum"]:
            errs.append(f"{path}: above maximum {schema['maximum']}")
    if t == "string":
        if "maxLength" in schema and len(obj) > schema["maxLength"]:
            errs.append(f"{path}: longer than {schema['maxLength']} characters")
        if "pattern" in schema and not re.fullmatch(schema["pattern"].strip("^$"), obj):
            errs.append(f"{path}: does not match {schema['pattern']}")
    if t == "array":
        if "minItems" in schema and len(obj) < schema["minItems"]:
            errs.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(obj) > schema["maxItems"]:
            errs.append(f"{path}: more than {schema['maxItems']} items")
        for i, v in enumerate(obj):
            errs += check_structure(v, schema["items"], f"{path}[{i}]")
    if t == "object":
        props = schema.get("properties", {})
        missing = [k for k in schema.get("required", []) if k not in obj]
        if missing:
            errs.append(f"{path}: missing {missing}")
        if schema.get("additionalProperties") is False:
            extra = [k for k in obj if k not in props]
            if extra:
                errs.append(f"{path}: unexpected keys {extra}")
        for k, v in obj.items():
            if k in props:
                errs += check_structure(v, props[k], f"{path}.{k}")
    return errs

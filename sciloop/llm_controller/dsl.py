"""Hypothesis filter DSL and ranking keys.

A filter is a conjunction of clauses; each clause is a disjunction of atoms;
any atom may be negated (conjunctive normal form):

    {"all_of": [ {"any_of": [atom, ...]}, ... ]}
    atom = {"kind": <kind>, "values": [str, ...], "low": num|null, "high": num|null, "negate": bool}

This expresses composed metadata conditions and conditional chemical trends,
e.g. "(contains S or Se) and not (contains O) and ternary and mu in [0.1, 0.25]"
or "contains the pair Sn-Rh and a lanthanide, in an unqueried chemical system".
`elements_within` closes the composition: every element of the candidate must be one
of the listed elements or a member of a listed group (e.g. ["alkali", "halogen"] keeps
only compounds made of alkali metals and halogens). Values may mix element symbols and
group names; an element already covered by a listed group is redundant but allowed;
exact duplicates, unknown names and an empty list are rejected like any set atom.
negate=true means "contains at least one element outside the set".
Every atom reads only whitelisted fields (element set, chemical system,
initial prototype, n_sites), surrogate outputs (mu, pool sigma quantile) or
the controller's own query history (which chemical systems were evaluated,
and which had a revealed hit). Evaluation is vectorized and deterministic.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from .candidates import CandidateFrame

# Fixed element groups (no data dependence). Overlaps are intentional.
ELEMENT_GROUPS = {
    "alkali": ["Li", "Na", "K", "Rb", "Cs"],
    "alkaline_earth": ["Be", "Mg", "Ca", "Sr", "Ba"],
    "transition_3d": ["Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"],
    "transition_4d": ["Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd"],
    "transition_5d": ["Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg"],
    "noble_metal": ["Ru", "Rh", "Pd", "Ag", "Os", "Ir", "Pt", "Au"],
    "lanthanide": ["La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"],
    "actinide": ["Ac", "Th", "Pa", "U", "Np", "Pu"],
    "post_transition": ["Al", "Ga", "In", "Tl", "Sn", "Pb", "Bi"],
    "metalloid": ["B", "Si", "Ge", "As", "Sb", "Te"],
    "pnictogen": ["N", "P", "As", "Sb", "Bi"],
    "chalcogen": ["O", "S", "Se", "Te"],
    "halogen": ["F", "Cl", "Br", "I"],
}

SET_KINDS = ("contains_all", "contains_any", "contains_group", "element_pair_any",
             "chemsys_in", "prototype_in", "arity_in", "elements_within")
RANGE_KINDS = ("n_sites_range", "mu_range", "sigma_quantile_range")
FLAG_KINDS = ("unqueried_chemsys", "chemsys_with_revealed_hit")
ATOM_KINDS = SET_KINDS + RANGE_KINDS + FLAG_KINDS

RANKING_KEYS = ("mu_asc", "sigma_desc", "mu_minus_k_sigma", "mu_plus_k_sigma", "random")
K_KEYS = ("mu_minus_k_sigma", "mu_plus_k_sigma")

MAX_CLAUSES = 8
MAX_ATOMS_PER_CLAUSE = 6
MAX_VALUES = 50
K_RANGE = (0.0, 3.0)


@dataclass
class FilterContext:
    """Controller history used by flag atoms (from revealed materials only)."""
    queried_chemsys: set = field(default_factory=set)
    hit_chemsys: set = field(default_factory=set)


@dataclass
class Vocabulary:
    elements: set
    chemsys: set
    prototypes: set

    @classmethod
    def from_frame(cls, frame: CandidateFrame) -> "Vocabulary":
        return cls(elements=frame.element_vocab, chemsys=set(frame.chemsys), prototypes=set(frame.prototype))


def canonical_chemsys(s: str) -> str:
    return "-".join(sorted(p.strip() for p in str(s).split("-") if p.strip()))


# -- validation ---------------------------------------------------------------
def validate_filter(flt, vocab: Vocabulary, where: str = "filter") -> list:
    errs = []
    if not isinstance(flt, dict) or set(flt) != {"all_of"} or not isinstance(flt["all_of"], list):
        return [f"{where}: must be an object with exactly the key 'all_of' (a list of clauses)"]
    clauses = flt["all_of"]
    if len(clauses) > MAX_CLAUSES:
        errs.append(f"{where}: at most {MAX_CLAUSES} clauses")
    for ci, clause in enumerate(clauses):
        w = f"{where}.all_of[{ci}]"
        if not isinstance(clause, dict) or set(clause) != {"any_of"} or not isinstance(clause["any_of"], list):
            errs.append(f"{w}: must be an object with exactly the key 'any_of'")
            continue
        atoms = clause["any_of"]
        if not 1 <= len(atoms) <= MAX_ATOMS_PER_CLAUSE:
            errs.append(f"{w}: 1..{MAX_ATOMS_PER_CLAUSE} atoms required")
        for ai, atom in enumerate(atoms):
            errs += validate_atom(atom, vocab, f"{w}.any_of[{ai}]")
    return errs


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x)


def validate_atom(atom, vocab: Vocabulary, w: str) -> list:
    keys = {"kind", "values", "low", "high", "negate"}
    if not isinstance(atom, dict) or set(atom) != keys:
        return [f"{w}: atom must have exactly the keys {sorted(keys)}"]
    kind, values, low, high = atom["kind"], atom["values"], atom["low"], atom["high"]
    if kind not in ATOM_KINDS:
        return [f"{w}: unknown kind {kind!r}"]
    if not isinstance(atom["negate"], bool):
        return [f"{w}: negate must be boolean"]
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        return [f"{w}: values must be a list of strings"]
    errs = []
    if kind in SET_KINDS:
        if low is not None or high is not None:
            errs.append(f"{w}: {kind} takes values only (low/high must be null)")
        if not 1 <= len(values) <= MAX_VALUES:
            errs.append(f"{w}: {kind} needs 1..{MAX_VALUES} values")
        if len(set(values)) != len(values):
            errs.append(f"{w}: duplicate values")
        if kind in ("contains_all", "contains_any"):
            bad = [v for v in values if v not in vocab.elements]
            if bad:
                errs.append(f"{w}: unknown elements {bad}")
        elif kind == "contains_group":
            bad = [v for v in values if v not in ELEMENT_GROUPS]
            if bad:
                errs.append(f"{w}: unknown element groups {bad}; known {sorted(ELEMENT_GROUPS)}")
        elif kind == "elements_within":
            bad = [v for v in values if v not in ELEMENT_GROUPS and v not in vocab.elements]
            if bad:
                errs.append(f"{w}: elements_within values must be element symbols in the pool or element "
                            f"groups {sorted(ELEMENT_GROUPS)}; unknown {bad}")
        elif kind == "element_pair_any":
            for v in values:
                parts = v.split("-")
                if len(parts) != 2 or parts[0] == parts[1]:
                    errs.append(f"{w}: element pair {v!r} must be two different elements 'A-B'")
                elif not all(p in vocab.elements for p in parts):
                    errs.append(f"{w}: element pair {v!r} has an unknown element")
        elif kind == "chemsys_in":
            bad = [v for v in values if canonical_chemsys(v) not in vocab.chemsys]
            if bad:
                errs.append(f"{w}: chemical systems not in the pool: {bad[:10]}")
        elif kind == "prototype_in":
            bad = [v for v in values if v not in vocab.prototypes]
            if bad:
                errs.append(f"{w}: prototypes not in the pool: {bad[:10]}")
        elif kind == "arity_in":
            bad = [v for v in values if not (v.isdigit() and 1 <= int(v) <= 9)]
            if bad:
                errs.append(f"{w}: arity values must be integers 1..9 as strings, got {bad}")
    elif kind in RANGE_KINDS:
        if values:
            errs.append(f"{w}: {kind} takes low/high only (values must be empty)")
        if low is None and high is None:
            errs.append(f"{w}: {kind} needs low and/or high")
        for name, x in (("low", low), ("high", high)):
            if x is not None and not _is_num(x):
                errs.append(f"{w}: {name} must be a finite number or null")
        if _is_num(low) and _is_num(high) and low > high:
            errs.append(f"{w}: low > high")
        if kind == "sigma_quantile_range":
            for name, x in (("low", low), ("high", high)):
                if _is_num(x) and not 0.0 <= x <= 1.0:
                    errs.append(f"{w}: sigma quantile {name} must be in [0, 1]")
    else:  # flag kinds
        if values or low is not None or high is not None:
            errs.append(f"{w}: {kind} takes no parameters (values empty, low/high null)")
    return errs


def validate_ranking(rk, w: str = "ranking") -> list:
    keys = {"key", "k", "max_per_chemsys"}
    if not isinstance(rk, dict) or set(rk) != keys:
        return [f"{w}: must have exactly the keys {sorted(keys)}"]
    errs = []
    if rk["key"] not in RANKING_KEYS:
        errs.append(f"{w}: unknown key {rk['key']!r}")
    if rk["key"] in K_KEYS:
        if not _is_num(rk["k"]) or not K_RANGE[0] <= rk["k"] <= K_RANGE[1]:
            errs.append(f"{w}: {rk['key']} needs k in [{K_RANGE[0]}, {K_RANGE[1]}]")
    elif rk["k"] is not None:
        errs.append(f"{w}: k must be null for {rk['key']}")
    mpc = rk["max_per_chemsys"]
    if mpc is not None and (isinstance(mpc, bool) or not isinstance(mpc, int) or mpc < 1):
        errs.append(f"{w}: max_per_chemsys must be null or an integer >= 1")
    return errs


# -- evaluation ---------------------------------------------------------------
def allowed_elements(values) -> frozenset:
    """elements_within: element symbols plus every member of each named element group."""
    return frozenset(e for v in values for e in (ELEMENT_GROUPS[v] if v in ELEMENT_GROUPS else (v,)))


def atom_mask(atom, frame: CandidateFrame, ctx: FilterContext) -> np.ndarray:
    kind, values, low, high = atom["kind"], atom["values"], atom["low"], atom["high"]
    n = len(frame)
    if kind == "contains_all":
        m = np.ones(n, bool)
        for e in values:
            m &= frame.element_mask(e)
    elif kind == "contains_any":
        m = np.zeros(n, bool)
        for e in values:
            m |= frame.element_mask(e)
    elif kind == "contains_group":
        m = np.zeros(n, bool)
        for e in sorted({e for g in values for e in ELEMENT_GROUPS[g]}):
            m |= frame.element_mask(e)
    elif kind == "elements_within":
        allowed = allowed_elements(values)
        m = np.fromiter((set(t) <= allowed for t in frame.elements), dtype=bool, count=n)
    elif kind == "element_pair_any":
        m = np.zeros(n, bool)
        for v in values:
            a, b = v.split("-")
            m |= frame.element_mask(a) & frame.element_mask(b)
    elif kind == "chemsys_in":
        m = np.isin(frame.chemsys, [canonical_chemsys(v) for v in values])
    elif kind == "prototype_in":
        m = np.isin(frame.prototype, values)
    elif kind == "arity_in":
        m = np.isin(frame.arity, [int(v) for v in values])
    elif kind in RANGE_KINDS:
        x = {"n_sites_range": frame.n_sites, "mu_range": frame.mu, "sigma_quantile_range": frame.sigma_q}[kind]
        m = np.ones(n, bool)
        if low is not None:
            m &= x >= low
        if high is not None:
            m &= x <= high
    elif kind == "unqueried_chemsys":
        m = ~np.isin(frame.chemsys, sorted(ctx.queried_chemsys))
    elif kind == "chemsys_with_revealed_hit":
        m = np.isin(frame.chemsys, sorted(ctx.hit_chemsys))
    else:
        raise ValueError(f"unknown atom kind {kind!r}")
    return ~m if atom["negate"] else m


def filter_mask(flt, frame: CandidateFrame, ctx: FilterContext) -> np.ndarray:
    m = np.ones(len(frame), bool)
    for clause in flt["all_of"]:
        c = np.zeros(len(frame), bool)
        for atom in clause["any_of"]:
            c |= atom_mask(atom, frame, ctx)
        m &= c
    return m


def ranking_scores(rk, frame: CandidateFrame, rng: np.random.Generator | None) -> np.ndarray:
    """Scores over the whole frame; lower ranks first. `random` draws one U(0,1) per row."""
    key = rk["key"]
    if key == "mu_asc":
        return frame.mu.copy()
    if key == "sigma_desc":
        return -frame.sigma
    if key == "mu_minus_k_sigma":
        return frame.mu - float(rk["k"]) * frame.sigma
    if key == "mu_plus_k_sigma":
        return frame.mu + float(rk["k"]) * frame.sigma
    if key == "random":
        if rng is None:
            raise ValueError("random ranking needs an rng")
        return rng.random(len(frame))
    raise ValueError(f"unknown ranking key {key!r}")


# -- description --------------------------------------------------------------
def canonical_filter(flt) -> dict:
    """Order-independent canonical form (for digests)."""
    clauses = []
    for c in flt["all_of"]:
        atoms = [dict(a, values=sorted(canonical_chemsys(v) if a["kind"] == "chemsys_in" else v
                                       for v in a["values"])) for a in c["any_of"]]
        atoms.sort(key=lambda a: json.dumps(a, sort_keys=True))
        clauses.append({"any_of": atoms})
    clauses.sort(key=lambda c: json.dumps(c, sort_keys=True))
    return {"all_of": clauses}


def filter_digest(flt) -> str:
    return hashlib.sha256(json.dumps(canonical_filter(flt), sort_keys=True).encode()).hexdigest()[:12]


def _atom_text(a) -> str:
    k = a["kind"]
    if k in SET_KINDS:
        s = f"{k}[{','.join(a['values'])}]"
    elif k in RANGE_KINDS:
        lo = "-inf" if a["low"] is None else f"{a['low']:g}"
        hi = "inf" if a["high"] is None else f"{a['high']:g}"
        s = f"{k}[{lo},{hi}]"
    else:
        s = k
    return f"NOT {s}" if a["negate"] else s


def filter_summary(flt) -> str:
    if not flt["all_of"]:
        return "ALL"
    return " AND ".join("(" + " OR ".join(_atom_text(a) for a in c["any_of"]) + ")" for c in flt["all_of"])

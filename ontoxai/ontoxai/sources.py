"""Locate the first author's files and guarantee they are never modified."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
DATA = PROJECT_ROOT / "data"
RESULTS = PROJECT_ROOT / "results"

# Inside the ontology repository (ontoxai/ as a subfolder) the ontologies are one level up;
# as a separate checkout, they are in a sibling folder named Ontologies-.
DEFAULT_SOURCE = (PROJECT_ROOT.parent if (PROJECT_ROOT.parent / "MHv4.ttl").exists()
                  else PROJECT_ROOT.parent / "Ontologies-")


def source_root() -> Path:
    return Path(os.environ.get("ONTOXAI_SOURCE", DEFAULT_SOURCE)).resolve()


@dataclass(frozen=True)
class OntologySpec:
    key: str            # short id used everywhere in this package
    label: str          # display name
    file: str           # file name inside the source repository
    native_query: str | None  # the first author's ranked recommender query, run unchanged
    role: str


ONTOLOGIES: dict[str, OntologySpec] = {
    "manual": OntologySpec(
        "manual", "Manual (MHv4, OntoClean-repaired)", "MHv4.ttl",
        "sparql_approach1_first/recommender_ranked_preview.sparql",
        "Manual ontology. MHv4 reuses the recommender query of the manual approach it was "
        "revised from (Approach 1)."),
    "llm": OntologySpec(
        "llm", "LLM-generated (Approach 2)", "metaheuristics_ontology(LLM-generated-2nd-Approch).ttl",
        "sparql_approach2_llm/recommender_ranked_preview.sparql", "LLM-generated ontology."),
    "hybrid": OntologySpec(
        "hybrid", "Hybrid (Approach 3, LLM-repaired)", "ontology_metaheuristics(3rd-Approach-Hybrid).ttl",
        "sparql_approach3_hybrid/recommender_ranked_preview.sparql", "Hybrid (LLM-repaired) ontology."),
}

CONDITIONS = ("manual", "llm", "hybrid")


def guarded_files() -> list[Path]:
    root = source_root()
    files = sorted(root.glob("*.ttl"))  # every ontology file in her folder, conditions or not
    for folder in ("sparql_approach1_first", "sparql_approach2_llm", "sparql_approach3_hybrid"):
        files.extend(sorted((root / folder).glob("*.sparql")))
    return files


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint() -> dict[str, str]:
    root = source_root()
    return {str(p.relative_to(root)).replace("\\", "/"): sha256(p) for p in guarded_files()}


class SourceModified(RuntimeError):
    pass


class SourceGuard:
    """Context manager: hash the source files on entry, verify unchanged on exit."""

    def __enter__(self) -> "SourceGuard":
        self.before = fingerprint()
        if not self.before:
            raise FileNotFoundError(f"No source files found under {source_root()}")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        after = fingerprint()
        if after != self.before:
            changed = sorted(k for k in set(after) | set(self.before) if after.get(k) != self.before.get(k))
            raise SourceModified(f"Source files changed during the run: {changed}")


def read_query(spec: OntologySpec) -> str:
    assert spec.native_query
    return (source_root() / spec.native_query).read_text(encoding="utf-8")


def load_json(name: str):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def write_result(name: str, payload) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / (name if name.endswith(".json") else name + ".json")
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path

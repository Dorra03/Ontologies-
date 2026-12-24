"""Normalize RDF facts while retaining the original triples supporting each value."""

from collections import deque
from functools import cached_property

from rdflib import Graph, Namespace, RDF, RDFS, URIRef

from .files import DATA, ROOT, read_json, sha256


LEGACY = Namespace("http://www.semanticweb.org/asus/ontologies/2026/6/metaheuristicOntology#")
LLM = Namespace("http://example.org/metaheuristics#")
VARIANTS = {
    "manual": "MHv4.ttl",
    "llm": "metaheuristics_ontology(LLM-generated-2nd-Approch).ttl",
    "hybrid": "ontology_metaheuristics(3rd-Approach-Hybrid).ttl",
}
COMPARISON = ("manual", "llm", "hybrid")
CROSSWALK = DATA / "crosswalk.json"


def evidence(value, derivation, triples):
    return {
        "value": value, "derivation": derivation,
        "triples": [[term.n3() for term in triple] for triple in triples],
    }


class Ontology:
    def __init__(self, variant):
        self.variant = variant
        self.path = ROOT / VARIANTS[variant]
        self.namespace = LLM if variant == "llm" else LEGACY
        self.graph = Graph().parse(self.path, format="turtle")
        self.metadata = {
            "variant": variant, "file": self.path.name, "sha256": sha256(self.path),
            "crosswalk_sha256": sha256(CROSSWALK), "asserted_triples": len(self.graph),
        }

    def _type_path(self, entity, target):
        pending = deque(
            (node, [(entity, RDF.type, node)])
            for node in sorted(self.graph.objects(entity, RDF.type))
            if isinstance(node, URIRef)
        )
        visited = set()
        while pending:
            node, path = pending.popleft()
            if node == target:
                return path
            if node in visited:
                continue
            visited.add(node)
            pending.extend(
                (parent, [*path, (node, RDFS.subClassOf, parent)])
                for parent in sorted(self.graph.objects(node, RDFS.subClassOf))
                if isinstance(parent, URIRef) and parent not in visited
            )
        return []

    def _type_evidence(self, entity, values):
        facts = []
        for value, term in values:
            path = self._type_path(entity, self.namespace[term])
            if path:
                derivation = "asserted" if len(path) == 1 else "named_subclass_path"
                facts.append(evidence(value, derivation, path))
        return facts

    def _property_evidence(self, entity, predicate, values):
        prop = self.namespace[predicate]
        return [
            evidence(value, "asserted", [(entity, prop, self.namespace[term])])
            for value, term in values
            if (entity, prop, self.namespace[term]) in self.graph
        ]

    @cached_property
    def candidates(self):
        candidates = []
        ns = self.namespace
        for row in read_json(CROSSWALK):
            entity = ns[row["llm"] if self.variant == "llm" else row["legacy"]]
            solution = self._type_evidence(entity, [("exact", "ExactAlgorithm")])
            if self.variant == "llm":
                solution += self._type_evidence(entity, [("approximate", "MetaheuristicAlgorithm")])
                search = self._property_evidence(entity, "hasSearchBehavior", [
                    ("trajectory", "TrajectoryBased"), ("population", "PopulationBased"),
                ])
            else:
                solution += self._type_evidence(entity, [("approximate", "ApproximateAlgorithm")])
                if not any(item["value"] == "approximate" for item in solution):
                    for root in ("inspirationSource", "search_behavior"):
                        path = self._type_path(entity, ns[root])
                        if path:
                            solution.append(evidence("approximate", "legacy_catalog_mapping", path))
                search = self._type_evidence(entity, [
                    ("trajectory", "single_Solution_based_search" if self.variant == "manual"
                     else "single_solution_based_search"), ("population", "population_based_search"),
                ])
            handling = self._property_evidence(entity, "supportsConstraintHandling", [
                ("repair", "RepairOperator"), ("penalty", "PenaltyMethod"),
                ("feasibility", "FeasibilityRule"),
            ])
            candidates.append({
                "id": row["id"], "label": row["label"], "iri": str(entity),
                "solution_requirement": solution, "search_preference": search,
                "constraint_handling": handling,
            })
        return candidates

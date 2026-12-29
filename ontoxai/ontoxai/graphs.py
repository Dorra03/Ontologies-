"""Read-only in-memory views of the ontologies with explicit subclass reasoning.

Every inferred type is returned together with the chain of asserted triples that
produces it, so explanations can tag each fact as asserted or inferred.
"""

from __future__ import annotations

import functools
from collections import deque
from dataclasses import dataclass

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS

from .sources import ONTOLOGIES, source_root

MH = Namespace("http://www.semanticweb.org/asus/ontologies/2026/6/metaheuristicOntology#")
A2 = Namespace("http://example.org/metaheuristics#")

PREFIXES = {
    str(MH): "mh:",
    str(A2): "a2:",
    str(RDF): "rdf:",
    str(RDFS): "rdfs:",
    str(OWL): "owl:",
}


def qname(term) -> str:
    if isinstance(term, Literal):
        return f'"{term}"'
    s = str(term)
    for base, pfx in PREFIXES.items():
        if s.startswith(base):
            return pfx + s[len(base):]
    return f"<{s}>"


def frag(term) -> str:
    s = str(term)
    return s.split("#", 1)[1] if "#" in s else s.rsplit("/", 1)[-1]


Triple = tuple[str, str, str]


def t(s, p, o) -> Triple:
    return (qname(s), qname(p), qname(o))


@dataclass
class TypeEvidence:
    cls: URIRef
    triples: tuple[Triple, ...]   # rdf:type assertion followed by subClassOf chain
    inferred: bool


class OntologyGraph:
    def __init__(self, key: str, graph: Graph | None = None):
        self.key = key
        self.spec = ONTOLOGIES[key]
        if graph is None:
            graph = Graph()
            graph.parse(source_root() / self.spec.file, format="turtle")
        self.g = graph
        self.ns = A2 if key == "llm" else MH
        self._parents: dict[URIRef, list[URIRef]] = {}
        for c, p in self.g.subject_objects(RDFS.subClassOf):
            if isinstance(c, URIRef) and isinstance(p, URIRef):
                self._parents.setdefault(c, []).append(p)

    def copy(self) -> "OntologyGraph":
        g = Graph()
        for tr in self.g:
            g.add(tr)
        return OntologyGraph(self.key, g)

    @functools.lru_cache(maxsize=None)
    def superclass_paths(self, cls: URIRef) -> dict[URIRef, tuple[Triple, ...]]:
        """Shortest named subClassOf chain from cls to each superclass (BFS)."""
        out: dict[URIRef, tuple[Triple, ...]] = {cls: ()}
        q = deque([cls])
        while q:
            c = q.popleft()
            for p in self._parents.get(c, []):
                if p not in out:
                    out[p] = out[c] + (t(c, RDFS.subClassOf, p),)
                    q.append(p)
        return out

    def types(self, ind: URIRef) -> dict[URIRef, TypeEvidence]:
        result: dict[URIRef, TypeEvidence] = {}
        for asserted in self.g.objects(ind, RDF.type):
            if not isinstance(asserted, URIRef) or asserted == OWL.NamedIndividual:
                continue
            for sup, chain in self.superclass_paths(asserted).items():
                ev = TypeEvidence(sup, (t(ind, RDF.type, asserted),) + chain, bool(chain))
                if sup not in result or len(ev.triples) < len(result[sup].triples):
                    result[sup] = ev
        return result

    def has_type(self, ind: URIRef, cls: URIRef) -> TypeEvidence | None:
        return self.types(ind).get(cls)

    def values(self, ind: URIRef, prop: URIRef):
        return list(self.g.objects(ind, prop))

    def individuals_by_fragment(self) -> dict[str, URIRef]:
        out: dict[str, URIRef] = {}
        for s in set(self.g.subjects(RDF.type, None)):
            if isinstance(s, URIRef) and (str(s).startswith(str(MH)) or str(s).startswith(str(A2))):
                out.setdefault(frag(s), s)
        return out

    def asserted_triple_count(self) -> int:
        return len(self.g)


@functools.lru_cache(maxsize=None)
def load(key: str) -> OntologyGraph:
    return OntologyGraph(key)

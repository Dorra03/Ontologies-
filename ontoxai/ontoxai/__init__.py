"""ontoxai: a read-only explanation and diagnosis layer over three metaheuristic ontologies.

The package never writes to the source ontology repository. Every run verifies the
SHA-256 of each source file before and after execution (see ``sources.SourceGuard``).
"""

__version__ = "0.1.0"

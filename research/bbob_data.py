"""Read and compare the pinned COCO BBOB 2009 performance tables."""

import re
from collections import Counter
from decimal import Decimal

from .files import sha256


SOURCE = "https://numbbo.github.io/ppdata-archive/bbob/2009/pptables.html"
SNAPSHOT_SHA256 = "3386bb5de9259b269ed28f53eed588b3214db374c539077db64adec2308a84d1"
SUBMISSIONS = {"ga": "GA nicolau", "pso": "PSO el-abd"}
SUBMISSION_PAPERS = {
    "ga": "https://sci2s.ugr.es/sites/default/files/files/TematicWebSites/EAMHCO/contributionsGECCO09/p2473-nicolau.pdf",
    "pso": "https://sci2s.ugr.es/sites/default/files/files/TematicWebSites/EAMHCO/contributionsGECCO09/p2269-elabd.pdf",
}
DIMENSIONS = (2, 3, 5, 10, 20)
TARGETS = ("1e0", "1e-2", "1e-5")
PRIMARY_TARGET = "1e-2"


def load_tables(path):
    if sha256(path) != SNAPSHOT_SHA256:
        raise ValueError("Expected the pinned BBOB 2009 postprocessed table snapshot")

    # These tables omit some closing tr tags, so each row ends at the next row.
    document = path.read_text(encoding="latin-1")
    records = {}
    for table in re.findall(r"<table\b[^>]*>(.*?)</table>", document, re.S):
        function, dimension = map(int, re.search(r"<b>f(\d+), (\d+)-D</b>", table).groups())
        if dimension not in DIMENSIONS:
            continue
        header = re.findall(r'<td style="min-width:100px">([^<]+)<br>', table)
        scores = {}
        for candidate, label in SUBMISSIONS.items():
            row = re.search(rf"<th[^>]*>{label}\s*</th>(.*?)(?=<tr|</tbody>)", table, re.S)
            if row is None:
                raise ValueError(f"Missing {label} for f{function}, dimension {dimension}")
            cells = re.findall(r'<td sorttable_customkey="([^"]+)">(.*?)</td>', row[1], re.S)
            if len(cells) != len(header) + 1:
                raise ValueError(f"Unexpected BBOB target columns for {label}")
            # COCO uses a finite HTML sort sentinel for infinite ERT.
            scores[candidate] = {
                target: None if "&infin;" in display else Decimal(key)
                for target, (key, display) in zip(header, cells)
                if target in TARGETS
            }
        records[function, dimension] = scores
    expected = {(function, dimension) for function in range(1, 25) for dimension in DIMENSIONS}
    if set(records) != expected:
        raise ValueError("Expected all 24 BBOB functions at each common dimension")
    return records


def performance(records):
    counts = {target: Counter() for target in TARGETS}
    comparisons = []
    for (function, dimension), scores in sorted(records.items()):
        for target in TARGETS:
            values = {candidate: row[target] for candidate, row in scores.items()}
            finite = {candidate: value for candidate, value in values.items() if value is not None}
            if not finite:
                outcome = "neither_reached_target"
            elif len(finite) == 2 and len(set(finite.values())) == 1:
                outcome = "tie"
            else:
                outcome = min(finite, key=finite.get)
            counts[target][outcome] += 1
            comparisons.append({
                "function": function, "dimension": dimension, "target": target,
                "normalized_ert": {
                    candidate: float(value) if value is not None else None
                    for candidate, value in values.items()
                },
                "lower_ert": outcome,
            })
    return comparisons, {target: dict(outcomes) for target, outcomes in counts.items()}

"""Audit which published MPLIB1 scheduling variants the current catalog can identify."""

import argparse
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from .files import read_json, sha256
from .ontology import CROSSWALK


RELEASE = "https://github.com/MarioVanhoucke/MPLIB-Multi-Project-Scheduling-Library/releases/tag/v1.0"
WORKBOOK_SHA256 = "67823cc0d7c506726abd94004d18b20f1070f84d712150d8bf35d6dcffec2edf"
PAPER = "https://doi.org/10.1016/j.ejor.2022.09.033"
RESOURCE_BUFFER_PAPER = "https://biblio.ugent.be/publication/01HMBQQ0B57PK36G26VBHZ7NMX"
XML = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
METHODS = {
    "K06": ("GA", "ga"), "H07": ("Restart evolutionary strategy", None),
    "G08": ("GA", "ga"), "C09": ("GA/SA hybrid", None), "S15": ("GA/SA hybrid", None),
    "V15": ("GA", "ga"), "W15-S": ("Learning-based", None), "W15-I": ("Learning-based", None),
    "P16": ("GA", "ga"), "V20": ("GA", "ga"), "B23": ("GA with resource buffers", "ga"),
}
SET_SIZES = {"MPLIB1_Set1": 833, "MPLIB1_Set2": 1463, "MPLIB1_Set3": 2254}


def read_tpm(path):
    if sha256(path) != WORKBOOK_SHA256:
        raise ValueError("Expected the pinned MPLIB1 workbook from release v1.0")
    with ZipFile(path) as workbook:
        shared = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
        strings = ["".join(node.text or "" for node in item.iter(f"{XML}t")) for item in shared]
        with workbook.open("xl/worksheets/sheet2.xml") as tpm:
            for _, row in ET.iterparse(tpm, events=("end",)):
                if row.tag != f"{XML}row":
                    continue
                number = int(row.attrib["r"])
                if number >= 8:
                    cells = {}
                    for cell in row:
                        value = cell.findtext(f"{XML}v")
                        if value is not None:
                            column = cell.attrib["r"].rstrip("0123456789")
                            cells[column] = strings[int(value)] if cell.get("t") == "s" else value
                    if number == 8:
                        columns = {label: key for key, label in cells.items() if label in METHODS}
                        if set(columns) != set(METHODS) or cells.get("F") != "TPM":
                            raise ValueError("Unexpected portfolio or objective on the TPM sheet")
                    elif cells.get("A") in SET_SIZES:
                        values = {key: Decimal(cells[column]) for key, column in columns.items()}
                        yield cells["A"], cells["C"], Decimal(cells["F"]), values
                row.clear()


def run_study(path):
    catalog = {row["id"] for row in read_json(CROSSWALK)}
    mapped = {key: family for key, (_, family) in METHODS.items() if family in catalog}
    stats = defaultdict(Counter)
    winner_counts = Counter()
    observed = set()
    for group, name, reference, values in read_tpm(path):
        if name in observed:
            raise ValueError(f"Duplicate MPLIB1 instance {name}")
        observed.add(name)
        best = min(values.values())
        winners = {key for key, value in values.items() if value == best}
        if reference > best:
            raise ValueError(f"Reference best-known makespan exceeds a reported result for {name}")
        for aggregate in (stats[group], stats["all"]):
            aggregate["instances"] += 1
            aggregate["catalog_mapping_in_published_first_tier"] += bool(winners.intersection(mapped))
            aggregate["all_published_first_tier_methods_unmapped"] += not winners.intersection(mapped)
            aggregate["tied_published_first_tier"] += len(winners) > 1
        winner_counts.update(winners)
    if {group: stats[group]["instances"] for group in SET_SIZES} != SET_SIZES:
        raise ValueError("Unexpected number of MPLIB1 results per set")
    return {
        "release": RELEASE, "workbook_sha256": WORKBOOK_SHA256, "study": PAPER,
        "resource_buffer_ga_study": RESOURCE_BUFFER_PAPER, "objective": "total portfolio makespan",
        "stopping_rule_schedule_generations": 100_000, "crosswalk_sha256": sha256(CROSSWALK),
        "variant_mapping": {
            method: {"category": category, "catalog_candidate": mapped.get(method)}
            for method, (category, _) in METHODS.items()
        },
        "mapped_catalog_families": sorted(set(mapped.values())),
        "published_first_tier_counts_by_variant": {method: winner_counts[method] for method in METHODS},
        "coverage": {group: dict(stats[group]) for group in (*SET_SIZES, "all")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, help="MPLIB1 (Parameters and BKS).xlsx from MPLIB v1.0")
    parser.add_argument("--out", type=Path, help="Write the JSON report")
    args = parser.parse_args()
    try:
        output = json.dumps(run_study(args.workbook), allow_nan=False, indent=2) + "\n"
        if args.out:
            args.out.write_text(output, encoding="utf-8")
        else:
            print(output, end="")
    except (OSError, ValueError) as error:
        parser.exit(2, f"mplib-coverage: {error}\n")


if __name__ == "__main__":
    main()

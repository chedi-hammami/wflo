#!/usr/bin/env python3
"""Reads a wflo CSV on stdin; fails unless every row has the header's number of fields
(csv-module parsing, so quoted commas are honoured) and at least one data row exists."""
import csv, sys
rows = list(csv.reader(sys.stdin))
if len(rows) < 2:
    sys.exit("no data rows")
n = len(rows[0])
bad = [i for i, r in enumerate(rows) if len(r) != n]
if bad:
    sys.exit(f"{len(bad)} malformed rows (expected {n} fields), first at line {bad[0] + 1}: {rows[bad[0]][:3]}...")
print(f"ok: {len(rows) - 1} rows x {n} columns")

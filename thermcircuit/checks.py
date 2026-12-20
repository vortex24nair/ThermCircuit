"""Validity-check log.

Every modelling assumption the tool makes is recorded here with a status:

PASS     the assumption was tested against the geometry/solution and holds
WARN     it holds only approximately, or the applicable correlation is used
         outside its strictly validated conditions
FAIL     the assumption is violated; results that depend on it are not
         trustworthy until the user supplies a value (e.g. an h override)
USER     a user-supplied value that the tool cannot check (emissivity,
         contact conductance, an h override, ...)
ASSUMED  a value only the user can know, and none was given, so a default
         was used.  Treat like FAIL unless the sensitivity study shows it
         does not matter.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

ORDER = {"FAIL": 0, "ASSUMED": 1, "WARN": 2, "USER": 3, "PASS": 4}


@dataclass
class Check:
    category: str          # e.g. "convection", "radiation", "conduction"
    check: str             # short name of the test
    scope: str             # what it applies to, e.g. "patch 12 (heatsink)"
    status: str
    value: float | None = None
    limit: str | None = None
    message: str = ""


@dataclass
class CheckLog:
    items: list[Check] = field(default_factory=list)

    def add(self, category, check, scope, status, value=None, limit=None, message=""):
        assert status in ORDER, status
        if value is not None:
            value = float(value)
        self.items.append(Check(category, check, scope, status, value, limit, message))

    def clear_category(self, *cats):
        self.items = [c for c in self.items if c.category not in cats]

    def counts(self):
        out = {k: 0 for k in ORDER}
        for c in self.items:
            out[c.status] += 1
        return out

    def sorted(self):
        return sorted(self.items, key=lambda c: (ORDER[c.status], c.category, c.check))

    def to_json(self, path):
        with open(path, "w") as f:
            json.dump([asdict(c) for c in self.sorted()], f, indent=1)

    def worst(self):
        if not self.items:
            return "PASS"
        return min((c.status for c in self.items), key=lambda s: ORDER[s])

import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
CACHE = os.environ.get("RISKGATE_CACHE", os.path.join(ROOT, "cache"))
RESULTS = os.environ.get("RISKGATE_RESULTS", os.path.join(ROOT, "results"))
os.makedirs(RESULTS, exist_ok=True)


def save(name, obj):
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(obj, f, indent=1)


def load(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)

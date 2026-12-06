"""Step 1: read the raw archives, pair UIUC measurements with APC tables, save data/processed/.

Run:  uv run python scripts/01_build_dataset.py
Needs the three archives in data/raw/ (see README for download links).
"""
import json

from propcorr import pairing

if __name__ == "__main__":
    result = pairing.build()
    pairing.save(result)
    print(json.dumps(result["inventory"], indent=2))

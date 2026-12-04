"""Write the API's OpenAPI schema to web/openapi.json, the input of the web client's generated types
(`npm run gen:api` in web/ writes web/src/api/schema.d.ts). tests/test_api.py checks both are current.

    python scripts/export_openapi.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "web" / "openapi.json"


def schema() -> str:
    from rootline.api.app import create_app
    return json.dumps(create_app().openapi(), indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    OUT.write_text(schema())
    print(f"wrote {OUT.relative_to(ROOT)}")

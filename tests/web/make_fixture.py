"""Print real Python results for the page tests; runs one seeded local job."""

import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))

from qiskit.providers.basic_provider import BasicSimulator
import ui_bridge

data = {}
for name, example, setting in (
    ("fixed", "cluster4", "none"),
    ("extended", "cluster4", "stabilizers"),
    ("bell", "bell", "none"),
    ("cluster3", "cluster3", "none"),
    ("cluster5", "cluster5", "none"),
):
    config = {"example": example, "settings": setting, "edit": "auto", "shots": 1024}
    data[name] = json.loads(ui_bridge.analyze_json(json.dumps(config)))
data["result"] = json.loads(
    ui_bridge.run_json(BasicSimulator(), json.dumps(data["extended"]["config"]))
)
data["deleted"] = json.loads(
    ui_bridge.analyze_json(json.dumps(data["fixed"]["config"] | {"edit": "delete@0"}))
)
data["custom"] = json.loads(
    ui_bridge.analyze_json(json.dumps(data["fixed"]["config"] | {"settings": "XZZZ"}))
)
print(json.dumps(data, allow_nan=False))

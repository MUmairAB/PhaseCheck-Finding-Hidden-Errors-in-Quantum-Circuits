"""Downloads through Qollab's sendFile: the contract and a JSON run record.

Nothing persists between Qollab runs, so the offered files are a run's only lasting
output. The contract files are read back from the directory export_contract wrote
during this run; they are never shipped project files. The run record also embeds the
reference QPY as base64 in case the platform's sendFile refuses binary data.
"""

import json
from math import isfinite
from pathlib import Path

from phasecheck.export import CONTRACT_FILE, REFERENCE_FILE

RUN_RECORD_FILE = "phasecheck-run.json"


def json_safe(value):
    """Plain JSON types; non-finite floats and unknown objects become text."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if isfinite(value) else repr(value)
    if hasattr(value, "item"):
        # NumPy scalars convert to the matching Python number.
        return json_safe(value.item())
    return repr(value)


def read_written_contract(contract_directory: Path) -> tuple[str, bytes]:
    """The contract JSON and reference QPY that export_contract just wrote."""
    contract_text = (contract_directory / CONTRACT_FILE).read_text()
    reference_bytes = (contract_directory / REFERENCE_FILE).read_bytes()
    return contract_text, reference_bytes


def offer_files(contract_files: tuple[str, bytes] | None, run_record: dict) -> list:
    """Offer contract.json, reference.qpy and the run record, in that order."""
    names = [CONTRACT_FILE, REFERENCE_FILE, RUN_RECORD_FILE]
    try:
        from js import sendFile
    except ImportError as error:
        reason = f"sendFile is unavailable here ({type(error).__name__}: {error})"
        return [{"name": name, "offered": False, "error": reason} for name in names]
    offers = []
    if contract_files is not None:
        contract_text, reference_bytes = contract_files
        offers.append(_send(sendFile, CONTRACT_FILE, "application/json", contract_text))
        offers.append(
            _send(sendFile, REFERENCE_FILE, "application/octet-stream", reference_bytes)
        )
    # The record lists the offers made before it; its own outcome is printed only.
    run_record["export"]["offers_before_this_record"] = list(offers)
    record_text = json.dumps(json_safe(run_record), indent=2, allow_nan=False) + "\n"
    offers.append(_send(sendFile, RUN_RECORD_FILE, "application/json", record_text))
    return offers


def _send(send_file, name: str, content_type: str, data) -> dict:
    try:
        send_file(name, content_type, data)
    except Exception as error:
        return {
            "name": name,
            "offered": False,
            "error": f"{type(error).__name__}: {error}",
        }
    size = len(data.encode("utf-8")) if isinstance(data, str) else len(data)
    return {"name": name, "offered": True, "bytes": size}

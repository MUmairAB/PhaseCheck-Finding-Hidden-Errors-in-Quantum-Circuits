"""Check the local server: pages, Python calls, and refused requests."""

import http.client
import json
from pathlib import Path
import sys
from threading import Thread

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_app  # noqa: E402

CONFIG = {"example": "bell", "settings": "none", "edit": "auto", "shots": 1024}


@pytest.fixture(scope="module")
def server():
    app_server = run_app.create_server(0)
    Thread(target=app_server.serve_forever, daemon=True).start()
    yield app_server
    app_server.shutdown()
    app_server.server_close()


def request(server, method, path, value=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=60)
    body = None if value is None else json.dumps(value)
    connection.request(method, path, body, headers or {})
    response = connection.getresponse()
    content = response.read()
    connection.close()
    return response.status, content


def test_page_and_all_its_files_load(server):
    status, page = request(server, "GET", "/")
    assert status == 200 and b"PhaseCheck" in page
    for path in ["/local.js", *run_app.PAGE_FILES]:
        assert request(server, "GET", path)[0] == 200


def test_bell_check_runs_and_can_be_downloaded(server):
    status, content = request(server, "POST", "/api/run", CONFIG)
    result = json.loads(content)
    assert status == 200
    assert result["verdicts"]["fixed"]["candidate"]["detected"]
    assert not result["verdicts"]["fixed"]["reference"]["detected"]
    status, content = request(
        server, "POST", "/api/download", {"run_id": result["run_id"]}
    )
    assert status == 200 and json.loads(content)["filename"].endswith(".zip")


def test_other_websites_files_and_bad_settings_are_refused(server):
    foreign_origin = {"Origin": "http://example.com"}
    assert request(server, "POST", "/api/run", CONFIG, foreign_origin)[0] == 403
    assert request(server, "GET", "/", headers={"Host": "example.com"})[0] == 403
    assert request(server, "GET", "/ui_bridge.py")[0] == 404
    assert request(server, "GET", "/../LICENSE")[0] == 404
    assert request(server, "POST", "/api/run", CONFIG | {"shots": 0})[0] == 400

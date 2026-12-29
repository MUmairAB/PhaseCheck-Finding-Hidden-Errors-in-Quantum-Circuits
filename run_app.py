"""Run PhaseCheck in the browser with Qiskit's local BasicSimulator."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys

APP_FOLDER = Path(__file__).resolve().parent / "app"
sys.path.insert(0, str(APP_FOLDER))

from qiskit.providers.basic_provider import BasicSimulator  # noqa: E402

import ui_bridge  # noqa: E402

PAGE_FILES = {
    "/main.css": "text/css",
    "/ui.js": "text/javascript",
    "/model.js": "text/javascript",
    "/charts.js": "text/javascript",
    "/guided.js": "text/javascript",
    "/spheres.js": "text/javascript",
}
MAX_REQUEST_BYTES = 4096

# On Qollab, app/main.js calls Python directly. Here the page sends the same calls
# to this server.
LOCAL_SCRIPT = """
import { mountWorkbench } from './ui.js';

async function callPython(route, value = {}) {
  const response = await fetch('/api/' + route, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(value),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}

await mountWorkbench({
  context: 'Local run · Qiskit BasicSimulator',
  info: () => callPython('info'),
  analyze: config => callPython('analyze', config),
  run: config => callPython('run', config),
  download: async run_id => {
    const file = await callPython('download', { run_id });
    const bytes = Uint8Array.from(atob(file.base64), character => character.charCodeAt(0));
    const url = URL.createObjectURL(new Blob([bytes], { type: 'application/zip' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = file.filename;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  },
});
"""

PAGE_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PhaseCheck</title>
<link rel="icon" href="data:,">
<link rel="stylesheet" href="/main.css">
</head>
<body>
{body}
<script type="module" src="/local.js"></script>
</body>
</html>"""


class AppHandler(BaseHTTPRequestHandler):
    def send_content(self, status, content, content_type="application/json"):
        data = content.encode() if isinstance(content, str) else content
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_error_message(self, status, message):
        self.send_content(status, json.dumps({"error": message}))

    def is_local_request(self):
        # Another website open in the browser must not reach this server.
        port = self.server.server_port
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        return host in {f"127.0.0.1:{port}", f"localhost:{port}"} and origin in {
            None,
            f"http://{host}",
        }

    def do_GET(self):
        if not self.is_local_request():
            self.send_error_message(403, "Only local requests are accepted.")
        elif self.path == "/":
            page_body = (APP_FOLDER / "index.html").read_text(encoding="utf-8")
            self.send_content(200, PAGE_TEMPLATE.format(body=page_body), "text/html")
        elif self.path == "/local.js":
            self.send_content(200, LOCAL_SCRIPT, "text/javascript")
        elif self.path in PAGE_FILES:
            content = (APP_FOLDER / self.path[1:]).read_bytes()
            self.send_content(200, content, PAGE_FILES[self.path])
        else:
            self.send_error_message(404, "Not found.")

    def do_POST(self):
        if not self.is_local_request():
            self.send_error_message(403, "Only local requests are accepted.")
            return
        backend = self.server.backend
        python_calls = {
            "/api/info": lambda text: ui_bridge.backend_json(backend),
            "/api/analyze": ui_bridge.analyze_json,
            "/api/run": lambda text: ui_bridge.run_json(backend, text),
            "/api/download": lambda text: ui_bridge.download_json(
                json.loads(text)["run_id"]
            ),
        }
        if self.path not in python_calls:
            self.send_error_message(404, "Not found.")
            return
        try:
            request_bytes = int(self.headers.get("Content-Length", "0"))
            if not 0 < request_bytes <= MAX_REQUEST_BYTES:
                raise ValueError("The request is empty or too large.")
            request_text = self.rfile.read(request_bytes).decode("utf-8")
            self.send_content(200, python_calls[self.path](request_text))
        except (ValueError, KeyError, TypeError) as error:
            self.send_error_message(400, str(error))
        except Exception as error:
            self.send_error_message(500, f"{type(error).__name__}: {error}")

    def log_message(self, *args):
        """Keep the terminal quiet; errors are shown on the page."""


def create_server(port):
    server = HTTPServer(("127.0.0.1", port), AppHandler)
    server.backend = BasicSimulator()
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    arguments = parser.parse_args()

    server = create_server(arguments.port)
    print(f"PhaseCheck is running at http://127.0.0.1:{server.server_port}/")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

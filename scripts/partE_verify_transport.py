import os as _runtime_os
from pathlib import Path as _RuntimePath
_release_root = _RuntimePath(__file__).resolve().parents[1]
_release_logs = _release_root / "logs" / "transport"
_release_logs.mkdir(parents=True, exist_ok=True)
_runtime_os.environ.setdefault('REPRO_EVIDENCE', str(_release_logs))
_runtime_os.environ.setdefault('REPRO_IMAGE', 'order-intelligence')
_runtime_os.environ.setdefault('REPRO_ROOT', str(_release_root))

import ast
import json
import os
import runpy
import socket
import subprocess
import sys
import time
from pathlib import Path

import fastapi.testclient
import httpx
import starlette.testclient

evidence = Path(os.environ.get("EVIDENCE", os.environ.get("REPRO_EVIDENCE", str(_release_logs))))
mode = sys.argv[1]

required = {
    "/",
    "/info",
    "/health",
    "/predict/eta",
    "/predict/cancel-risk",
    "/recommend",
    "/support/triage",
    "/support/ask",
}

with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]

base_url = f"http://127.0.0.1:{port}"

process = None
container = None
successful = set()

original_request = httpx.Client.request

def recorded_request(client, method, url, *args, **kwargs):
    response = original_request(client, method, url, *args, **kwargs)

    address = response.request.url

    if (
        response.is_success
        and address.host == "127.0.0.1"
        and address.port == port
    ):
        successful.add(address.path)

    return response

httpx.Client.request = recorded_request

class NetworkClient(httpx.Client):
    def __init__(self, app=None, *args, **kwargs):
        super().__init__(
            base_url=base_url,
            timeout=120.0,
            trust_env=False,
            follow_redirects=kwargs.get("follow_redirects", True),
            headers=kwargs.get("headers"),
            cookies=kwargs.get("cookies"),
        )
        self.app = app

log = (evidence / f"{mode}_server.log").open("w")

try:
    if mode == "uvicorn":
        process = subprocess.Popen(
            [
                sys.executable,
                "-m", "uvicorn",
                "app.main:app",
                "--host", "127.0.0.1",
                "--port", str(port),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )

    elif mode == "docker":
        container = subprocess.check_output(
            [
                "docker", "run", "-d", "--rm",
                "-p", f"127.0.0.1:{port}:8000",
                "-e", "OMP_NUM_THREADS=2",
                "-e", "TOKENIZERS_PARALLELISM=false",
                os.environ["REPRO_IMAGE"],
            ],
            text=True,
        ).strip()

    else:
        raise ValueError(mode)

    deadline = time.monotonic() + 300

    with httpx.Client(
        base_url=base_url,
        timeout=5.0,
        trust_env=False,
    ) as client:
        while time.monotonic() < deadline:
            if process is not None and process.poll() is not None:
                raise RuntimeError(
                    f"Uvicorn exited: {process.returncode}"
                )

            try:
                response = client.get("/health")

                if response.is_success and response.json() == {"status": "ok"}:
                    print("GET /health:", response.json())
                    break

            except httpx.HTTPError:
                pass

            time.sleep(2)
        else:
            raise RuntimeError("HTTP readiness deadline exceeded")

        schema = client.get("/openapi.json")
        schema.raise_for_status()

        assert required <= set(schema.json()["paths"])

    print(f"[PASS] HTTP readiness: {mode}")

    fastapi.testclient.TestClient = NetworkClient
    starlette.testclient.TestClient = NetworkClient

    path = Path("tests/api_checks.py")
    tree = ast.parse(path.read_text())

    declared_options = {
        argument.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_argument"
        for argument in node.args
        if isinstance(argument, ast.Constant)
        and isinstance(argument.value, str)
    }

    sys.argv = [str(path)]

    for option in ("--base-url", "--url"):
        if option in declared_options:
            sys.argv.extend([option, base_url])
            break

    try:
        runpy.run_path(str(path), run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise

    missing = required - successful

    if missing:
        raise RuntimeError(
            f"Missing successful HTTP evidence: {sorted(missing)}"
        )

    result = {
        "transport": mode,
        "successful_endpoints": sorted(required & successful),
        "status": "passed",
    }

    (evidence / f"{mode}_result.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )

    print(json.dumps(result, indent=2))

finally:
    if process is not None and process.poll() is None:
        process.terminate()

        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    if container:
        subprocess.run(
            ["docker", "logs", container],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )

        subprocess.run(
            ["docker", "rm", "-f", container],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )

    log.close()

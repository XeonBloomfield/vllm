# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from pathlib import Path

from fastapi import Request
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from vllm.entrypoints.openai.api_server import build_app
from vllm.entrypoints.openai.cli_args import make_arg_parser
from vllm.entrypoints.openai.engine.protocol import RequestResponseMetadata
from vllm.utils.argparse_utils import FlexibleArgumentParser


def _build_serve_parser() -> FlexibleArgumentParser:
    parser = FlexibleArgumentParser()
    subparsers = parser.add_subparsers()
    serve_parser = subparsers.add_parser("serve")
    make_arg_parser(serve_parser)
    return serve_parser


def _build_test_app(output_dir: Path):
    args = _build_serve_parser().parse_args(
        ["--request-response-output-dir", str(output_dir)]
    )
    app = build_app(args, supported_tasks=())

    @app.post("/echo")
    async def echo(payload: dict):
        return payload

    @app.get("/stream")
    async def stream(request: Request):
        request.state.request_metadata = RequestResponseMetadata(
            request_id="stream-request",
            final_response={"message": "hello"},
        )

        async def generate():
            yield b'data: {"message":"hello"}\n\n'
            yield b"data: [DONE]\n\n"

        return StreamingResponse(generate(), media_type="text/event-stream")

    return app


def _load_artifacts(output_dir: Path) -> list[dict]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(output_dir.glob("*.json"))
    ]


def test_request_response_artifacts_for_json(tmp_path: Path):
    output_dir = tmp_path / "output"
    app = _build_test_app(output_dir)

    with TestClient(app) as client:
        response = client.post(
            "/echo?trace_id=123",
            json={"prompt": "hello"},
            headers={"Authorization": "Bearer secret-token"},
        )

    assert response.status_code == 200
    assert response.json() == {"prompt": "hello"}

    [artifact] = _load_artifacts(output_dir)
    assert artifact["timestamp"].endswith("Z")
    assert artifact["request"]["method"] == "POST"
    assert artifact["request"]["path"] == "/echo"
    assert artifact["request"]["query"] == "trace_id=123"
    assert artifact["request"]["headers"]["authorization"] == "<redacted>"
    assert artifact["request"]["body"] == {
        "kind": "json",
        "data": {"prompt": "hello"},
    }
    assert artifact["response"]["status_code"] == 200
    assert artifact["response"]["body"] == {
        "kind": "json",
        "data": {"prompt": "hello"},
    }


def test_request_response_artifacts_for_streaming(tmp_path: Path):
    output_dir = tmp_path / "output"
    app = _build_test_app(output_dir)

    with TestClient(app) as client:
        with client.stream("GET", "/stream") as response:
            body = b"".join(response.iter_bytes())

    assert response.status_code == 200
    assert body == b'data: {"message":"hello"}\n\ndata: [DONE]\n\n'

    [artifact] = _load_artifacts(output_dir)
    assert artifact["request"]["method"] == "GET"
    assert artifact["request"]["body"] is None
    assert artifact["response"]["status_code"] == 200
    assert artifact["response"]["body"] == {
        "kind": "json",
        "data": {"message": "hello"},
    }

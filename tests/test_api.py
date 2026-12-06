"""Offline page, upload, schema, history and model-unavailable integration tests."""

from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api import create_app
from backend.schemas import Prediction


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/architecture",
        "/about",
        "/statistics",
        "/history",
        "/docs",
        "/openapi.json",
        "/api/model-info",
        "/api/training-history",
        "/api/health",
        "/api/metrics",
        "/api/history",
    ],
)
def test_routes(client, path):
    assert client.get(path).status_code == 200


def test_recognition_and_history(client, drawing):
    assert client.get("/api/health").json()["model_ready"]
    assert not client.get("/api/metrics").json()["evaluated"]
    r = client.post(
        "/api/predict", files={"file": ("digit.png", drawing, "image/png")}, data={"source": "canvas"}
    )
    assert r.status_code == 200
    record = Prediction.model_validate(r.json())
    rows = client.get("/api/history").json()["items"]
    assert rows[0]["id"] == record.id and rows[0]["input_source"] == "canvas"
    assert client.delete("/api/history").status_code == 400
    assert client.delete("/api/history/" + str(record.id)).json()["deleted"] == 1
    assert client.delete("/api/history/" + str(record.id)).status_code == 404
    client.post("/api/predict", files={"file": ("digit.png", drawing, "image/png")})
    assert client.delete("/api/history?confirm=true").json()["deleted"] == 1


def test_invalid_requests(client, drawing):
    for content, code in [
        (b"broken", 415),
        (drawing[: len(drawing) // 2], 422),
    ]:
        assert (
            client.post("/api/predict", files={"file": ("digit.png", content, "image/png")}).status_code
            == code
        )
    assert client.post("/api/predict").status_code == 422
    assert (
        client.post("/api/predict", files={"file": ("x.png", drawing)}, data={"source": "other"}).status_code
        == 422
    )
    assert client.get("/api/history?digit=12").status_code == 422
    assert client.get("/api/history").json()["total"] == 0


@pytest.mark.parametrize(("fmt", "endpoint"), [("JPEG", "/api/predict"), ("PNG", "/api/feature-maps")])
def test_high_resolution_digit(client, drawing, fmt, endpoint):
    buf = BytesIO()
    with Image.open(BytesIO(drawing)) as image:
        image.convert("L").resize((6000, 4000)).save(buf, format=fmt)
    buf.seek(0)
    reply = client.post(endpoint, files={"file": ("digit." + fmt.lower(), buf, "image/" + fmt.lower())})
    assert reply.status_code == 200, reply.text
    if fmt == "JPEG":
        assert len(reply.json()["probabilities"]) == 10
    else:
        assert len(reply.json()["blocks"]) == 2


@pytest.mark.parametrize("endpoint", ["/api/predict", "/api/feature-maps"])
def test_large_png_upload(client, drawing, endpoint):
    with Image.open(BytesIO(drawing)) as image:
        large = image.convert("RGB").resize((1536, 1536))
    with BytesIO() as file:
        large.save(file, format="PNG", compress_level=0)
        assert file.tell() > 5 * 1024**2
        file.seek(0)
        reply = client.post(endpoint, files={"file": ("digit.png", file, "image/png")})
    assert reply.status_code == 200, reply.text


@pytest.mark.parametrize("corrupt", [False, True])
def test_unavailable(tmp_path, drawing, corrupt):
    if corrupt:
        (tmp_path / "best_model.pth").write_bytes(b"corrupt checkpoint")
    with TestClient(create_app(tmp_path, tmp_path, tmp_path / "db.sqlite")) as client:
        assert client.get("/api/health").json() == {"model_ready": False, "status": "Model Not Available"}
        assert client.post("/api/predict", files={"file": ("x.png", drawing)}).status_code == 503
        assert client.get("/api/history").json()["total"] == 0

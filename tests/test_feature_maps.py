"""Verify both convolutional stages are input-dependent and leave history intact."""

from io import BytesIO

from PIL import Image, ImageOps


def test_activations(client, drawing):
    def maps(data):
        reply = client.post("/api/feature-maps", files={"file": ("input.png", data, "image/png")})
        assert reply.status_code == 200
        return reply.json()["blocks"]

    a = maps(drawing)
    mirrored = BytesIO()
    ImageOps.mirror(Image.open(BytesIO(drawing))).save(mirrored, format="PNG")
    b = maps(mirrored.getvalue())
    assert [(v["channels"], v["width"], v["height"]) for v in a] == [(16, 28, 28), (32, 14, 14)]
    assert all(left["image"] != right["image"] for left, right in zip(a, b, strict=True))
    assert client.get("/api/history").json()["total"] == 0

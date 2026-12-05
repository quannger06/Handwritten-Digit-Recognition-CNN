"""Compare the deployed JavaScript forward pass with PyTorch on the same input pixels."""

import json
import subprocess

import numpy as np
import torch

from src import config as c
from src.dataset import load_mnist_dataset, normalize_batch
from src.predict import load_model

NODE_CHECK = """
const fs = require('node:fs');
const cnn = require('./frontend/pages/model.js');
const manifest = JSON.parse(fs.readFileSync('models/browser/manifest.json','utf8'));
const bytes = fs.readFileSync('models/browser/weights.f32');
const forward = cnn.create(manifest,bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength));
const inputs = JSON.parse(fs.readFileSync(0,'utf8'));
process.stdout.write(JSON.stringify(inputs.map(image=>forward(image).probabilities)));
"""


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    data = load_mnist_dataset(train=False)
    indices = torch.cat([torch.where(data.targets == digit)[0][:10] for digit in range(10)])
    pixels = data.data[indices]
    net = load_model()
    expected = net(normalize_batch(pixels.unsqueeze(1))).softmax(1).numpy()
    reply = subprocess.run(
        ["node", "-e", NODE_CHECK],
        cwd=c.ROOT,
        input=json.dumps(pixels.flatten(1).tolist()),
        text=True,
        capture_output=True,
        check=True,
    )
    actual = np.array(json.loads(reply.stdout))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-5)
    np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
    print(
        f"Same predicted class on all {len(pixels)} shared inputs. Maximum score difference {abs(actual - expected).max():.8g}."
    )


if __name__ == "__main__":
    main()

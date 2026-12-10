"""Exercise the notebook's prediction code with tiny generated CPU inputs."""

import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms


NOTEBOOK = Path(__file__).resolve().parents[1] / "segmentation-2025.ipynb"


def prediction_function():
    import os

    namespace = {"os": os, "torch": torch, "cv2": cv2, "np": np, "Image": Image, "tf": transforms}
    for cell in json.loads(NOTEBOOK.read_text())["cells"]:
        source = "".join(cell["source"])
        if source.startswith("def make_folder(") and "def get_predictions(" in source:
            exec(compile(ast.parse(source), str(NOTEBOOK), "exec"), namespace)
            return namespace["get_predictions"]
    raise AssertionError("Notebook prediction cell not found")


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Conv2d(3, 2, kernel_size=1)
        self.grad_modes = []

    def forward(self, image):
        self.grad_modes.append(torch.is_grad_enabled())
        return {"out": self.layer(image)}


class NotebookEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.images = self.root / "testing" / "image"
        self.labels = self.root / "testing" / "label"
        self.images.mkdir(parents=True)
        self.labels.mkdir()
        np.savetxt(self.root / "colors.txt", np.arange(6), fmt="%d")
        pixels = np.zeros((4, 6), dtype=np.uint8)
        self.assertTrue(cv2.imwrite(str(self.images / "scene.png"), pixels))
        self.assertTrue(cv2.imwrite(str(self.labels / "scene.png"), pixels))
        self.output = self.root / "predictions"
        self.output.mkdir()
        self.predict = prediction_function()
        self.model = TinyModel().eval()

    def test_prediction_writes_fresh_masks_without_autograd(self):
        gray, color = self.predict(self.model, self.root, "cpu", self.output)
        self.assertEqual(self.model.grad_modes, [False])
        self.assertEqual({p.name for p in Path(gray).iterdir()}, {"scene.png"})
        self.assertEqual({p.name for p in Path(color).iterdir()}, {"scene.png"})
        self.assertEqual(cv2.imread(str(Path(gray) / "scene.png"), cv2.IMREAD_GRAYSCALE).shape, (4, 6))
        with self.assertRaises(FileExistsError):
            self.predict(self.model, self.root, "cpu", self.output)

    def test_missing_image_is_rejected_before_scoring(self):
        (self.images / "scene.png").rename(self.images / "other.png")
        with self.assertRaisesRegex(ValueError, "Missing images.*scene.png.*Missing labels.*other.png"):
            self.predict(self.model, self.root, "cpu", self.output)
        self.assertEqual(list(self.output.iterdir()), [])
        self.assertEqual(self.model.grad_modes, [])

    def test_mask_write_failure_aborts_evaluation(self):
        with patch.object(cv2, "imwrite", return_value=False):
            with self.assertRaisesRegex(OSError, "Cannot write evaluation mask"):
                self.predict(self.model, self.root, "cpu", self.output)


if __name__ == "__main__":
    unittest.main()

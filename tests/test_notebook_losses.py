"""Check the notebook's alternative losses on labels that contain the 255 "unlabeled" value."""

import json
from pathlib import Path
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F


NOTEBOOK = Path(__file__).resolve().parents[1] / "segmentation-2025.ipynb"
IGNORE = 255


def loss_classes():
    """Execute only the loss class definitions from the notebook's loss cell."""
    for cell in json.loads(NOTEBOOK.read_text())["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and "class DiceLoss(" in source:
            definitions = source.split("# Foe Cross Entropy Loss:")[0]
            namespace = {"nn": nn, "F": F, "torch": torch, "device": "cpu"}
            exec(compile(definitions, str(NOTEBOOK), "exec"), namespace)
            return namespace
    raise AssertionError("Notebook loss cell not found")


class NotebookLossTests(unittest.TestCase):
    def setUp(self):
        self.losses = loss_classes()
        generator = torch.Generator().manual_seed(0)
        self.logits = torch.randn(2, 19, 4, 6, generator=generator)
        self.targets = torch.randint(0, 19, (2, 4, 6), generator=generator)
        self.targets[:, 0, :] = IGNORE
        self.targets[1, :, 0] = IGNORE

    def valid_only(self, sample):
        """Pack one sample's labeled pixels into a 1-row image with no ignored pixels."""
        mask = self.targets[sample] != IGNORE
        logits = self.logits[sample][:, mask].reshape(1, 19, 1, -1)
        targets = self.targets[sample][mask].reshape(1, 1, -1)
        return logits, targets

    def test_dice_and_hybrid_accept_unlabeled_pixels(self):
        for name in ("DiceLoss", "HybridLoss"):
            with self.subTest(loss=name):
                value = self.losses[name]()(self.logits, self.targets)
                self.assertTrue(torch.isfinite(value))

    def test_dice_ignores_logits_at_unlabeled_pixels(self):
        dice = self.losses["DiceLoss"]()
        changed = self.logits.clone()
        changed[self.targets.unsqueeze(1).expand_as(changed) == IGNORE] = 50.0
        self.assertTrue(torch.allclose(dice(self.logits, self.targets), dice(changed, self.targets)))

    def test_dice_matches_loss_on_labeled_pixels_only(self):
        dice = self.losses["DiceLoss"]()
        for sample in range(2):
            with self.subTest(sample=sample):
                logits, targets = self.valid_only(sample)
                masked = dice(self.logits[sample:sample + 1], self.targets[sample:sample + 1])
                self.assertTrue(torch.allclose(masked, dice(logits, targets)))

    def test_focal_averages_over_labeled_pixels(self):
        focal = self.losses["FocalLoss"](gamma=1.5)
        logits, targets = self.valid_only(1)
        self.assertTrue(torch.allclose(focal(self.logits[1:], self.targets[1:]), focal(logits, targets)))

    def test_focal_all_unlabeled_batch_is_zero(self):
        targets = torch.full((1, 4, 6), IGNORE)
        value = self.losses["FocalLoss"]()(self.logits[:1], targets)
        self.assertEqual(value.item(), 0.0)


if __name__ == "__main__":
    unittest.main()

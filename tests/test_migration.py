import os
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import torch

from camera_lab.data import Clips
from camera_lab.model import reference
from camera_lab.parity import fixture, replay
from cann.fusion import temporal_fusion


class Migration(unittest.TestCase):
    def check_fusion(self, fusion):
        torch.manual_seed(11)
        for h, w in ((1, 1), (16, 16), (13, 23)):
            x = torch.randn(2, 3, 3, h, w, requires_grad=True)
            weights = torch.randn(2, 3, h, w, requires_grad=True)
            dy = torch.randn(2, 3, w, h).transpose(-1, -2)
            golden = reference(x, weights)
            actual = fusion(x, weights)
            torch.testing.assert_close(actual, golden)
            expected_grads = torch.autograd.grad(golden, (x, weights), dy)
            for a, b in zip(torch.autograd.grad(actual, (x, weights), dy), expected_grads):
                torch.testing.assert_close(a, b)

    def test_cann_expression(self):
        self.check_fusion(temporal_fusion)

    @unittest.skipUnless(os.getenv("TRITON_INTERPRET") == "1", "enable Triton CPU interpreter")
    def test_cuda_kernel_logic(self):
        from cuda.fusion import temporal_fusion
        self.check_fusion(temporal_fusion)

    def test_training_step(self):
        case = fixture()
        golden = replay(case, torch.device("cpu"), reference)
        actual = replay(case, torch.device("cpu"), temporal_fusion)
        for key in golden:
            torch.testing.assert_close(actual[key], golden[key], atol=1e-5, rtol=1e-4)
        self.assertGreater(actual["delta/detail.weight"].abs().max().item(), 0)

    def test_real_triplet_center_and_crop(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "train"
            path.mkdir()
            clean = torch.rand(5, 3, 15, 19)
            torch.save({"noisy": clean / 2, "clean": clean}, path / "clip.pt")
            frames, target = Clips(root, "train", 11).sample(12)
            torch.testing.assert_close(2 * frames[1], target)
            self.assertEqual(tuple(target.shape), (3, 11, 11))

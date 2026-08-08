import random
import unittest

import torch

from src.losses import PCGrad


class PCGradModeTests(unittest.TestCase):
    def _run(self, mode):
        parameter = torch.nn.Parameter(torch.zeros(2))
        optimizer = torch.optim.SGD([parameter], lr=0.1)
        wrapper = PCGrad(optimizer, mode=mode)
        mse = parameter[0]
        physical = -parameter[0] + parameter[1]
        random.seed(0)
        wrapper.pc_backward([mse, physical])
        return parameter.grad.detach().clone()

    def test_mse_anchor_keeps_mse_and_projects_physics(self):
        gradient = self._run("mse_anchor")
        torch.testing.assert_close(gradient, torch.tensor([1.0, 1.0]))

    def test_pairwise_projects_both_conflicting_objectives(self):
        gradient = self._run("pairwise")
        torch.testing.assert_close(gradient, torch.tensor([0.5, 1.5]))

    def test_invalid_mode_is_rejected(self):
        parameter = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.SGD([parameter], lr=0.1)
        with self.assertRaises(ValueError):
            PCGrad(optimizer, mode="unknown")


if __name__ == "__main__":
    unittest.main()

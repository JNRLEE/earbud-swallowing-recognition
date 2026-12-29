import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is an optional dependency")
class ModelTests(unittest.TestCase):
    def test_parameter_count_and_default_lengths(self):
        from earbud_swallowing.model import SwallowCNN
        torch.set_num_threads(1)
        model = SwallowCNN().eval()
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 98163)
        inputs = torch.zeros(2, 1, 64, 400)
        with torch.no_grad():
            inferred = model(inputs)
            explicit = model(inputs, torch.tensor([400, 400]))
        self.assertEqual(inferred.shape, (2, 3))
        torch.testing.assert_close(inferred, explicit, rtol=0, atol=0)

    def test_invalid_input(self):
        from earbud_swallowing.model import SwallowCNN
        model = SwallowCNN().eval()
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 1, 32, 400))
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 1, 64, 15))


if __name__ == "__main__":
    unittest.main()

import inspect
import unittest

import torch

from model.smio import SummaryModulatedInteractionOperator


class TestSummaryModulatedInteractionOperator(unittest.TestCase):
    def _make_module(self, dim=16, rank=4, eta=0.10):
        torch.manual_seed(7)
        module = SummaryModulatedInteractionOperator(
            embed_dim=dim,
            rank=rank,
            eta=eta,
            dropout=0.0,
        )
        module.eval()
        return module

    def test_shape_matches_image_tokens(self):
        module = self._make_module()
        image_tokens = torch.randn(2, 5, 16)
        summary_global = torch.randn(2, 16)

        output = module(image_tokens, summary_global)

        self.assertEqual(output.shape, image_tokens.shape)

    def test_eta_zero_is_identity(self):
        module = self._make_module(eta=0.0)
        image_tokens = torch.randn(2, 5, 16)
        summary_global = torch.randn(2, 16)

        output = module(image_tokens, summary_global)

        self.assertTrue(torch.allclose(output, image_tokens, atol=0.0, rtol=0.0))

    def test_gradients_reach_all_direction_sets(self):
        module = self._make_module()
        module.train()
        image_tokens = torch.randn(3, 6, 16, requires_grad=True)
        summary_global = torch.randn(3, 16, requires_grad=True)
        probe = torch.randn_like(image_tokens)

        loss = (module(image_tokens, summary_global) * probe).sum()
        loss.backward()

        for name in (
            "source_directions",
            "target_directions",
            "summary_directions",
        ):
            grad = getattr(module, name).grad
            self.assertIsNotNone(grad, name)
            self.assertGreater(grad.abs().sum().item(), 0.0, name)

    def test_same_image_different_summaries_change_output(self):
        module = self._make_module()
        image_tokens = torch.randn(2, 5, 16)
        summary_a = torch.randn(2, 16)
        summary_b = summary_a + torch.randn(2, 16) * 3.0

        output_a = module(image_tokens, summary_a)
        output_b = module(image_tokens, summary_b)

        self.assertFalse(torch.allclose(output_a, output_b, atol=1e-7, rtol=1e-7))

    def test_static_low_rank_ignores_summary(self):
        module = self._make_module()
        image_tokens = torch.randn(2, 5, 16)
        summary_a = torch.randn(2, 16)
        summary_b = summary_a + torch.randn(2, 16) * 3.0

        output_a = module(image_tokens, summary_a, static_modulation=True)
        output_b = module(image_tokens, summary_b, static_modulation=True)

        self.assertTrue(torch.allclose(output_a, output_b, atol=0.0, rtol=0.0))

    def test_caption_does_not_enter_smio(self):
        module = self._make_module()
        signature = inspect.signature(module.forward)
        self.assertNotIn("caption", signature.parameters)
        self.assertNotIn("text", signature.parameters)

        image_tokens = torch.randn(2, 5, 16)
        summary_global = torch.randn(2, 16)
        caption_a = torch.randint(0, 100, (2, 77))
        caption_b = torch.randint(0, 100, (2, 77))

        output_a = module(image_tokens, summary_global)
        _ = caption_a, caption_b
        output_b = module(image_tokens, summary_global)

        self.assertTrue(torch.allclose(output_a, output_b, atol=0.0, rtol=0.0))

    def test_output_and_stats_are_finite(self):
        module = self._make_module()
        image_tokens = torch.randn(2, 5, 16)
        summary_global = torch.randn(2, 16)

        output, stats = module(image_tokens, summary_global, return_stats=True)

        self.assertFalse(torch.isnan(output).any())
        self.assertFalse(torch.isinf(output).any())
        for value in stats.values():
            self.assertTrue(torch.isfinite(value).all())

    def test_visual_evidence_safety_when_source_projection_is_zero(self):
        module = self._make_module(dim=16, rank=4, eta=0.30)
        constraints = torch.cat(
            [
                module.source_directions.detach().float(),
                torch.ones(1, module.embed_dim),
            ],
            dim=0,
        )
        _, _, vh = torch.linalg.svd(constraints, full_matrices=True)
        visual_token = vh[-1]
        visual_token = visual_token / visual_token.std(unbiased=False).clamp_min(1e-8)
        image_tokens = visual_token.view(1, 1, -1).repeat(2, 5, 1)
        summary_global = torch.randn(2, 16) * 100.0

        output = module(image_tokens, summary_global)
        update = output - image_tokens

        self.assertLess(update.abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()

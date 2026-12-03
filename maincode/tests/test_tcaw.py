import math
import unittest

import torch

from model import objectives
from model.tcaw import (
    bhattacharyya_overlap,
    build_text_content_mask,
    compute_tcaw_alpha,
    cawl_relative_alpha_gate,
    htcaw_weighted_loss,
    jensen_shannon_consistency,
    masked_softmax,
    normalize_batch_weight,
    tcaw_weighted_loss,
)


class TestTCAW(unittest.TestCase):
    def test_masked_softmax_masks_invalid_and_normalizes(self) -> None:
        logits = torch.tensor(
            [
                [[1.0, 2.0, 3.0], [0.5, 0.0, -1.0]],
                [[2.0, 1.0, 0.0], [1.0, 1.0, 1.0]],
            ]
        )
        mask = torch.tensor([[True, True, False], [True, False, False]])

        probs = masked_softmax(logits, mask, dim=-1)

        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(2, 2), atol=1e-6))
        self.assertTrue(torch.equal(probs[:, :, 2], torch.zeros_like(probs[:, :, 2])))
        self.assertTrue(torch.equal(probs[1, :, 1], torch.zeros_like(probs[1, :, 1])))

    def test_masked_softmax_raises_on_all_masked_row(self) -> None:
        logits = torch.randn(2, 3)
        mask = torch.tensor([[True, False, True], [False, False, False]])

        with self.assertRaisesRegex(ValueError, "all-masked"):
            masked_softmax(logits, mask, dim=-1)

    @unittest.skipIf(not hasattr(torch, "autocast"), "torch.autocast unavailable")
    def test_masked_softmax_no_nan_under_autocast(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
        logits = torch.randn(3, 4, device=device)
        mask = torch.tensor(
            [
                [True, True, False, False],
                [True, False, False, False],
                [True, True, True, False],
            ],
            device=device,
        )

        with torch.autocast(device_type=device.type, dtype=dtype):
            probs = masked_softmax(logits, mask, dim=-1)

        self.assertTrue(torch.isfinite(probs).all())
        self.assertTrue(
            torch.allclose(probs.sum(dim=-1), torch.ones(3, device=device), atol=1e-5)
        )

    def test_text_content_mask_excludes_padding_bos_and_eos(self) -> None:
        token_ids = torch.tensor(
            [
                [49406, 10, 20, 49407, 0],
                [49406, 5, 49407, 0, 0],
            ]
        )

        mask = build_text_content_mask(token_ids)

        expected = torch.tensor(
            [
                [False, True, True, False, False],
                [False, True, False, False, False],
            ]
        )
        self.assertTrue(torch.equal(mask, expected))

    def test_text_content_mask_raises_for_empty_content(self) -> None:
        token_ids = torch.tensor([[49406, 49407, 0]])

        with self.assertRaisesRegex(ValueError, "No valid content tokens"):
            build_text_content_mask(token_ids)

    def test_identical_paths_have_zero_jsd_and_unit_confidence(self) -> None:
        p_direct = torch.tensor([[[0.7, 0.3, 0.0], [0.2, 0.8, 0.0]]])
        p_indirect = p_direct.clone()
        query_mask = torch.tensor([[True, True, False]])

        result = jensen_shannon_consistency(p_direct, p_indirect, query_mask)

        self.assertTrue(torch.all(result["jsd"] < 1e-6))
        self.assertTrue(
            torch.allclose(result["token_confidence"], torch.ones(1, 2), atol=1e-6)
        )

    def test_inconsistent_paths_reduce_token_confidence(self) -> None:
        query_mask = torch.tensor([[True, True]])
        identical = jensen_shannon_consistency(
            torch.tensor([[[1.0, 0.0]]]),
            torch.tensor([[[1.0, 0.0]]]),
            query_mask,
        )
        inconsistent = jensen_shannon_consistency(
            torch.tensor([[[1.0, 0.0]]]),
            torch.tensor([[[0.0, 1.0]]]),
            query_mask,
        )

        self.assertGreater(inconsistent["jsd"].item(), identical["jsd"].item())
        self.assertLess(
            inconsistent["token_confidence"].item(),
            identical["token_confidence"].item(),
        )
        self.assertTrue(math.isclose(inconsistent["jsd"].item(), math.log(2.0), rel_tol=1e-5))

    def test_bhattacharyya_overlap_prefers_identical_paths(self) -> None:
        query_mask = torch.tensor([[True, True]])
        identical = bhattacharyya_overlap(
            torch.tensor([[[0.8, 0.2]]]),
            torch.tensor([[[0.8, 0.2]]]),
            query_mask,
        )
        inconsistent = bhattacharyya_overlap(
            torch.tensor([[[1.0, 0.0]]]),
            torch.tensor([[[0.0, 1.0]]]),
            query_mask,
        )

        self.assertTrue(torch.allclose(identical, torch.ones_like(identical), atol=1e-6))
        self.assertLess(inconsistent.item(), identical.item())

    def test_normalize_batch_weight_sums_to_one(self) -> None:
        weight = normalize_batch_weight(torch.tensor([0.25, 0.25, 0.5]))

        self.assertTrue(torch.allclose(weight.sum(), torch.tensor(1.0), atol=1e-6))
        self.assertTrue(torch.all(weight >= 0))

    def test_normalize_batch_weight_sanitizes_nonfinite_and_all_zero(self) -> None:
        finite = normalize_batch_weight(torch.tensor([float("nan"), float("inf"), -1.0, 0.5]))
        uniform = normalize_batch_weight(torch.zeros(4))

        self.assertTrue(torch.isfinite(finite).all())
        self.assertTrue(torch.allclose(finite.sum(), torch.tensor(1.0), atol=1e-6))
        self.assertTrue(torch.allclose(uniform, torch.full((4,), 0.25), atol=1e-6))

    def test_summary_image_grounding_confidence_is_higher_than_hallucination(self) -> None:
        summary = torch.tensor([[[1.0, 0.0]]])
        query = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
        grounded_image = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
        hallucinated_image = torch.tensor([[[0.0, 0.0], [0.0, 1.0], [0.0, 1.0]]])
        summary_mask = torch.tensor([[True]])
        query_mask = torch.tensor([[True, True]])
        image_mask = torch.tensor([[False, True, True]])

        grounded = compute_tcaw_alpha(
            summary,
            query,
            grounded_image,
            summary_mask,
            query_mask,
            image_mask,
            tau=0.07,
            confidence_mode="hybrid_bc",
        )
        hallucinated = compute_tcaw_alpha(
            summary,
            query,
            hallucinated_image,
            summary_mask,
            query_mask,
            image_mask,
            tau=0.07,
            confidence_mode="hybrid_bc",
        )

        self.assertGreater(grounded["alpha"].item(), 0.95)
        self.assertLess(hallucinated["alpha"].item(), grounded["alpha"].item())

    def test_tcaw_shapes(self) -> None:
        batch_size, ns, nt, nv, dim = 2, 3, 4, 5, 6
        summary = torch.randn(batch_size, ns, dim)
        query = torch.randn(batch_size, nt, dim)
        image = torch.randn(batch_size, nv, dim)
        summary_mask = torch.tensor([[True, True, False], [True, False, True]])
        query_mask = torch.tensor([[True, True, True, False], [True, False, True, False]])
        image_mask = torch.tensor([[False, True, True, True, False], [False, True, True, False, True]])

        result = compute_tcaw_alpha(
            summary,
            query,
            image,
            summary_mask,
            query_mask,
            image_mask,
            tau=0.07,
            confidence_mode="hybrid_bc",
        )

        self.assertEqual(result["P_st"].shape, (batch_size, ns, nt))
        self.assertEqual(result["P_sv"].shape, (batch_size, ns, nv))
        self.assertEqual(result["P_vt"].shape, (batch_size, nv, nt))
        self.assertEqual(result["P_st_indirect"].shape, (batch_size, ns, nt))
        self.assertEqual(result["token_confidence"].shape, (batch_size, ns))
        self.assertEqual(result["token_bc"].shape, (batch_size, ns))
        self.assertEqual(result["alpha"].shape, (batch_size,))

    def test_tcaw_sanitizes_nonfinite_token_features(self) -> None:
        torch.manual_seed(5)
        batch_size, ns, nt, nv, dim = 2, 3, 4, 5, 6
        summary = torch.randn(batch_size, ns, dim)
        query = torch.randn(batch_size, nt, dim)
        image = torch.randn(batch_size, nv, dim)
        summary[0, 0, 0] = float("nan")
        query[0, 1, 1] = float("inf")
        image[1, 2, 2] = float("-inf")
        summary_mask = torch.ones(batch_size, ns, dtype=torch.bool)
        query_mask = torch.ones(batch_size, nt, dtype=torch.bool)
        image_mask = torch.ones(batch_size, nv, dtype=torch.bool)
        image_mask[:, 0] = False

        result = compute_tcaw_alpha(
            summary,
            query,
            image,
            summary_mask,
            query_mask,
            image_mask,
            tau=0.07,
            confidence_mode="hybrid_bc",
        )

        for key in ("P_st", "P_sv", "P_vt", "P_st_indirect", "token_confidence", "alpha", "alpha_tilde"):
            self.assertTrue(torch.isfinite(result[key]).all())
        self.assertTrue(torch.allclose(result["alpha_tilde"].sum(), torch.tensor(1.0), atol=1e-6))

    def test_tcaw_gradients_flow_to_all_token_inputs(self) -> None:
        batch_size, ns, nt, nv, dim = 2, 3, 4, 5, 6
        summary = torch.randn(batch_size, ns, dim, requires_grad=True)
        query = torch.randn(batch_size, nt, dim, requires_grad=True)
        image = torch.randn(batch_size, nv, dim, requires_grad=True)
        summary_mask = torch.ones(batch_size, ns, dtype=torch.bool)
        query_mask = torch.ones(batch_size, nt, dtype=torch.bool)
        image_mask = torch.ones(batch_size, nv, dtype=torch.bool)
        image_mask[:, 0] = False

        result = compute_tcaw_alpha(
            summary,
            query,
            image,
            summary_mask,
            query_mask,
            image_mask,
            tau=0.07,
            confidence_mode="triangular_jsd",
        )
        loss = result["alpha"].sum() + result["jsd"].sum()
        loss.backward()

        for grad in (summary.grad, query.grad, image.grad):
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)

    def test_hybrid_bc_detaches_sample_alpha(self) -> None:
        summary = torch.randn(2, 3, 4, requires_grad=True)
        query = torch.randn(2, 4, 4, requires_grad=True)
        image = torch.randn(2, 5, 4, requires_grad=True)
        summary_mask = torch.ones(2, 3, dtype=torch.bool)
        query_mask = torch.ones(2, 4, dtype=torch.bool)
        image_mask = torch.ones(2, 5, dtype=torch.bool)
        image_mask[:, 0] = False

        result = compute_tcaw_alpha(
            summary,
            query,
            image,
            summary_mask,
            query_mask,
            image_mask,
            tau=0.07,
            confidence_mode="hybrid_bc",
        )

        self.assertFalse(result["alpha"].requires_grad)
        self.assertTrue(result["token_confidence"].requires_grad)

    def test_cawl_component_helper_matches_existing_disabled_path(self) -> None:
        torch.manual_seed(7)
        batch_size, dim = 4, 8
        c_feats = torch.randn(batch_size, dim)
        t_feats = torch.randn(batch_size, dim)
        i_feats = torch.randn(batch_size, dim)
        pid = torch.arange(batch_size)

        baseline_per_sample, baseline_diag = objectives.compute_gate_infonce_per_from_feats(
            c_feats,
            t_feats,
            i_feats,
            pid=pid,
            logit_scale_pivot=50.0,
            logit_scale_ti=50.0,
            gamma=1.0,
            symmetric_ti=True,
            clip_w=(0.2, 5.0),
        )
        components = objectives.compute_gate_infonce_components_from_feats(
            c_feats,
            t_feats,
            i_feats,
            pid=pid,
            logit_scale_pivot=50.0,
            logit_scale_ti=50.0,
            gamma=1.0,
            symmetric_ti=True,
            clip_w=(0.2, 5.0),
        )

        self.assertTrue(
            torch.allclose(components["baseline_per_sample"], baseline_per_sample, atol=1e-6)
        )
        self.assertTrue(torch.allclose(components["diag_t2v"], baseline_diag, atol=1e-6))

    def test_tcaw_weighted_loss_uses_ceca_cawl_weighting(self) -> None:
        batch_size = 64
        loss_s2t = torch.ones(batch_size)
        loss_s2v = torch.ones(batch_size)
        loss_t2v = torch.ones(batch_size)
        alpha = torch.full((batch_size,), 0.5)

        loss = tcaw_weighted_loss(loss_s2t, loss_s2v, loss_t2v, alpha)

        self.assertTrue(torch.allclose(loss, torch.tensor(1.5)))

    def test_tcaw_weighted_loss_allows_cawl_weights_above_one(self) -> None:
        loss_s2t = torch.tensor([1.0])
        loss_s2v = torch.tensor([1.0])
        loss_t2v = torch.tensor([0.25])
        alpha = torch.tensor([2.0])

        loss = tcaw_weighted_loss(loss_s2t, loss_s2v, loss_t2v, alpha)

        self.assertTrue(torch.allclose(loss, torch.tensor(3.75)))

    def test_htcaw_weighted_loss_uses_normalized_weight_without_gate_floor(self) -> None:
        loss_s2t = torch.tensor([1.0, 3.0])
        loss_s2v = torch.tensor([1.0, 1.0])
        loss_t2v = torch.tensor([2.0, 4.0])
        weight = torch.tensor([0.25, 0.75])

        loss = htcaw_weighted_loss(loss_s2t, loss_s2v, loss_t2v, weight)
        expected = (
            weight * (loss_s2t + loss_s2v) + (1.0 - weight) * loss_t2v
        ).mean()

        self.assertTrue(torch.allclose(loss, expected))

    def test_cawl_relative_gate_preserves_low_uniform_confidence(self) -> None:
        alpha = torch.full((8,), 0.005)

        gate = cawl_relative_alpha_gate(alpha)

        self.assertTrue(torch.allclose(gate, torch.ones(8), atol=1e-6))

    def test_cawl_relative_gate_uses_ceca_clip_range(self) -> None:
        alpha = torch.tensor([0.0, 0.25, 1.0, 4.0])

        gate = cawl_relative_alpha_gate(alpha)

        self.assertTrue(torch.all(gate >= 0.2))
        self.assertTrue(torch.all(gate <= 5.0))
        self.assertTrue(torch.allclose(gate[0], torch.tensor(0.2)))

    def test_padding_invariance_for_invalid_tokens(self) -> None:
        torch.manual_seed(11)
        batch_size, ns, nt, nv, dim = 2, 2, 3, 4, 5
        summary = torch.randn(batch_size, ns, dim)
        query = torch.randn(batch_size, nt, dim)
        image = torch.randn(batch_size, nv, dim)
        summary_mask = torch.tensor([[True, False], [True, True]])
        query_mask = torch.tensor([[True, True, False], [True, False, True]])
        image_mask = torch.tensor([[False, True, True, False], [False, True, False, True]])

        base = compute_tcaw_alpha(
            summary,
            query,
            image,
            summary_mask,
            query_mask,
            image_mask,
            tau=0.09,
            confidence_mode="hybrid_bc",
        )

        padded_summary = torch.cat([summary, torch.randn(batch_size, 2, dim)], dim=1)
        padded_query = torch.cat([query, torch.randn(batch_size, 2, dim)], dim=1)
        padded_image = torch.cat([image, torch.randn(batch_size, 2, dim)], dim=1)
        padded_summary_mask = torch.cat(
            [summary_mask, torch.zeros(batch_size, 2, dtype=torch.bool)], dim=1
        )
        padded_query_mask = torch.cat(
            [query_mask, torch.zeros(batch_size, 2, dtype=torch.bool)], dim=1
        )
        padded_image_mask = torch.cat(
            [image_mask, torch.zeros(batch_size, 2, dtype=torch.bool)], dim=1
        )

        padded = compute_tcaw_alpha(
            padded_summary,
            padded_query,
            padded_image,
            padded_summary_mask,
            padded_query_mask,
            padded_image_mask,
            tau=0.09,
            confidence_mode="hybrid_bc",
        )

        self.assertTrue(torch.allclose(base["alpha"], padded["alpha"], atol=1e-6))
        self.assertTrue(torch.allclose(base["token_bc"], padded["token_bc"][:, :ns], atol=1e-6))


if __name__ == "__main__":
    unittest.main()

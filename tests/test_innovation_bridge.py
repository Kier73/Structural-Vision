import unittest

from structural_vision.innovation_bridge import evaluate_innovation_candidates


class InnovationBridgeTests(unittest.TestCase):
    def test_candidate_innovation_matches_existing_lean_contract(self):
        results = evaluate_innovation_candidates(
            [[1, 0, 0]],
            [
                {"candidate_id": "duplicate", "row": [2, 0, 0], "cost": 1},
                {"candidate_id": "new-axis", "row": [0, 1, 0], "cost": 2},
            ],
        )
        self.assertFalse(results[0]["innovative"])
        self.assertTrue(results[1]["innovative"])
        self.assertEqual(results[1]["rank_gain"], 1)
        self.assertIsNotNone(results[1]["witness"])

    def test_witness_annihilates_prior_rows_but_not_candidate(self):
        prior = [[1, 1, 0], [0, 1, 1]]
        candidate = [1, 0, 0]
        result = evaluate_innovation_candidates(
            prior, [{"candidate_id": "c", "row": candidate, "cost": 1}]
        )[0]
        witness = [float(value) for value in result["witness"]]
        self.assertTrue(all(abs(sum(a*b for a, b in zip(row, witness))) < 1e-12 for row in prior))
        self.assertNotAlmostEqual(sum(a*b for a, b in zip(candidate, witness)), 0.0)

    def test_cost_is_metadata_not_a_claim_of_global_optimality(self):
        result = evaluate_innovation_candidates(
            [[1, 0]], [{"candidate_id": "cheap", "row": [0, 1], "cost": 0.5}]
        )[0]
        self.assertEqual(result["selection_score"], 2.0)
        self.assertIn("finite feature rows", result["claim_scope"])

    def test_invalid_candidates_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_innovation_candidates([[1, 0]], [{"candidate_id": "x", "row": [1], "cost": 1}])


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np

from portal_bim.core.ifc_writer import _build_placement


class PlacementTests(unittest.TestCase):
    def test_placement_is_right_handed_and_orthonormal(self):
        for direction in (
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (1.0, 2.0, 3.0),
        ):
            with self.subTest(direction=direction):
                matrix = _build_placement(direction, (4.0, 5.0, 6.0))
                rotation = matrix[:3, :3]
                expected_direction = np.asarray(direction) / np.linalg.norm(direction)

                np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
                np.testing.assert_allclose(rotation[:, 2], expected_direction, atol=1e-12)
                np.testing.assert_allclose(matrix[:3, 3], (4.0, 5.0, 6.0))
                self.assertAlmostEqual(np.linalg.det(rotation), 1.0)


if __name__ == "__main__":
    unittest.main()

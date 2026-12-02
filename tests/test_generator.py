import random
import unittest

from portal_bim.config import C_SECTION_TABLE, H_SECTION_TABLE, PortalFrameParams
from portal_bim.core.generator import _member_geometry_key, compute_members, generate_params


def make_params():
    return PortalFrameParams(
        span=20.0,
        eave_height=6.0,
        ridge_height=8.0,
        roof_slope=0.2,
        bay_spacing=6.0,
        n_bays=2,
        column_section=H_SECTION_TABLE[0],
        rafter_section=H_SECTION_TABLE[1],
        purlin_section=C_SECTION_TABLE[0],
        n_purlins_per_slope=4,
    )


class GeneratorInvariantTests(unittest.TestCase):
    def test_random_samples_have_no_duplicate_members(self):
        for seed in range(200):
            with self.subTest(seed=seed):
                random.seed(seed)
                params = generate_params()
                members = compute_members(params)
                keys = [_member_geometry_key(member) for member in members]
                self.assertEqual(len(keys), len(set(keys)))

                expected_count = (
                    (2 * params.n_purlins_per_slope + 9) * params.n_bays + 24
                )
                self.assertEqual(len(members), expected_count)

    def test_roof_has_one_ridge_and_two_eave_purlins_per_bay(self):
        params = make_params()
        members = compute_members(params)
        longitudinal_purlins = [
            member
            for member in members
            if member.type == "purlin" and member.start[0] != member.end[0]
        ]

        ridge = [
            member
            for member in longitudinal_purlins
            if member.start[1] == params.ridge_height
            and member.start[2] == 0.0
            and member.end[2] == 0.0
        ]
        eaves = [
            member
            for member in longitudinal_purlins
            if member.start[1] == params.eave_height
            and abs(member.start[2]) == params.span / 2
            and member.start[2] == member.end[2]
        ]

        self.assertEqual(len(ridge), params.n_bays)
        self.assertEqual(len(eaves), 2 * params.n_bays)

    def test_each_gable_has_a_full_width_top_girt(self):
        params = make_params()
        members = compute_members(params)
        half_span = params.span / 2
        end_positions = {0.0, params.n_bays * params.bay_spacing}

        top_girts = [
            member
            for member in members
            if member.type == "purlin"
            and member.start[0] == member.end[0]
            and member.start[0] in end_positions
            and member.start[1] == params.eave_height
            and member.end[1] == params.eave_height
            and {member.start[2], member.end[2]} == {-half_span, half_span}
        ]

        self.assertEqual(len(top_girts), 2)

    def test_members_have_stable_unique_ids_and_roles(self):
        params = make_params()
        first = compute_members(params)
        second = compute_members(params)

        first_ids = [member.member_id for member in first]
        second_ids = [member.member_id for member in second]
        roles = {member.role for member in first}

        self.assertEqual(first_ids, second_ids)
        self.assertEqual(len(first_ids), len(set(first_ids)))
        self.assertTrue(all(first_ids))
        self.assertEqual(
            roles,
            {
                "main_column",
                "rafter",
                "eave_purlin",
                "roof_purlin",
                "ridge_purlin",
                "wall_girt",
                "gable_girt",
                "door_jamb",
                "door_header",
            },
        )

    def test_generated_slope_matches_final_geometry(self):
        for seed in range(200):
            with self.subTest(seed=seed):
                random.seed(seed)
                params = generate_params()
                actual_slope = (
                    (params.ridge_height - params.eave_height)
                    / (params.span / 2)
                )
                self.assertAlmostEqual(actual_slope, params.roof_slope, places=12)


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import portal_bim.drawing.draw as draw
from portal_bim.config import C_SECTION_TABLE, H_SECTION_TABLE, Member, PortalFrameParams
from portal_bim.core.generator import compute_members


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


class ProjectionTests(unittest.TestCase):
    def test_member_projection_for_all_views(self):
        member = Member(
            type="rafter",
            start=[1.0, 2.0, 3.0],
            end=[4.0, 5.0, 6.0],
            section_name="test",
        )

        self.assertEqual(draw._project_member(member, "plan"), ((1.0, 3.0), (4.0, 6.0)))
        self.assertEqual(draw._project_member(member, "front"), ((3.0, 2.0), (6.0, 5.0)))
        self.assertEqual(draw._project_member(member, "side"), ((1.0, 2.0), (4.0, 5.0)))

    def test_every_view_projects_every_member(self):
        params = make_params()
        members = compute_members(params)

        with tempfile.TemporaryDirectory() as directory:
            for view in ("plan", "front", "side"):
                output = Path(directory) / "{}.png".format(view)
                with patch(
                    "portal_bim.drawing.draw._project_member", wraps=draw._project_member
                ) as project_member:
                    draw._draw_view(members, output, view)
                self.assertEqual(project_member.call_count, len(members))

    def test_all_images_have_fixed_dimensions(self):
        params = make_params()
        members = compute_members(params)

        with tempfile.TemporaryDirectory() as directory:
            draw.draw_all(members, params, directory)
            for filename in (
                "plan.png",
                "front_elevation.png",
                "side_elevation.png",
            ):
                with Image.open(Path(directory) / filename) as image:
                    self.assertEqual(image.size, draw.IMAGE_SIZE)


if __name__ == "__main__":
    unittest.main()

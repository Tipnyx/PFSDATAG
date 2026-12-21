"""Small synthetic sheets exercise the adapter without a local dataset."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evidence import data


def _sheet(view):
    vertical = view == "plan"
    # Both plan and front measure A-B. Plan's structural order is reversed
    # in the mathematical (upward positive) image coordinate frame.
    axis = 1 if vertical else 0
    value = "6000"

    def pt(x, y):
        return [y, x] if vertical else [x, y]

    def line(width, a, b):
        return {"layer": "annotation", "kind": "line", "width": width,
                "points": [pt(*a), pt(*b)]}

    primitives = [
        line(0.32, (20, 60), (20, 85)),
        line(0.32, (80, 60), (80, 85)),
        line(0.4, (15, 80), (85, 80)),
        line(0.8, (17.5, 83), (22.5, 77)),
        line(0.8, (77.5, 83), (82.5, 77)),
        {"kind": "text", "layer": "annotation", "point": pt(50, 72),
         "text": value, "size": 10, "rotation": 90 if vertical else 0},
    ]
    labels = ["1", "2"] if view == "side" else ["A", "B"]
    for x, label in zip((20, 80), labels):
        primitives.append({"kind": "line", "layer": "axes",
                           "points": [pt(x, 12), pt(x, 89)]})
        primitives.append({"kind": "text", "layer": "axes", "point": pt(x, 95), "text": label})
    dim = {"source": "bay_spacing_0" if view == "side" else "span", "axis": axis,
           "id": "D001", "displayed_text": value, "text_position_sheet": pt(50, 72),
           "endpoints_view_m": [pt(0, 0), pt(6, 0)]}
    return {"primitives": primitives, "dimensions": [dim], "sheet_size": [100, 100],
            "image_size_px": [300, 300], "view_to_pixel": [[30, 0, 60],
             [0, 30 if vertical else -30, 60 if vertical else 150], [0, 0, 1]]}


class TestGivenElements(unittest.TestCase):
    def test_reversed_measurement_preserves_canonical_pair(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "sample_0005"
            (root / "engineering").mkdir(parents=True)
            sheets = {v: _sheet(v) for v in ("plan", "front", "side")}
            annotation = {"sample_id": 5, "style": "engineering_compact_v1", "sheets": sheets}
            model = {"sample_id": 5, "members": [], "params": {"eave_height": 4},
                     "layout": {"frame_positions_m": [0, 6], "transverse_axes_m": [0, 6]}}
            (root / "detail_model.json").write_text(json.dumps(model), encoding="utf-8")
            path = root / "engineering" / "annotations.json"
            path.write_text(json.dumps(annotation), encoding="utf-8")
            public, truth = data.load_sample(root)

            self.assertIsNone(public["views"]["plan"]["alpha"])
            for v, label_order in (("plan", ["B", "A"]), ("front", ["A", "B"]), ("side", ["1", "2"])):
                view = public["views"][v]
                dim = view["dims"][0]
                gt = truth[v][dim["id"]]
                self.assertEqual(gt["original"], "D001")
                self.assertEqual(gt["value"], 6000)
                refs = {r["id"]: r for r in view["refs"]}
                self.assertEqual([refs[r]["label"] for r in gt["pair"]], label_order)
                self.assertEqual(gt["key"][2:], sorted(label_order))
                self.assertEqual([refs[r]["x"] for r in gt["pair"]], [dim["a"], dim["b"]])
                self.assertFalse(set(dim).intersection({"source", "member_ids", "pair", "key", "original"}))

            # Replacing the supervision label cannot change the public payload.
            sheets["front"]["dimensions"][0].update(source="ambiguous", id="D999")
            path.write_text(json.dumps(annotation), encoding="utf-8")
            again, other = data.load_sample(root)
            self.assertEqual(public, again)
            self.assertIsNone(next(iter(other["front"].values()))["pair"])


if __name__ == "__main__":
    unittest.main()

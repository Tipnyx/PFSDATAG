import json
import tempfile
import unittest
from pathlib import Path

import ifcopenshell
from ifcopenshell.util.element import get_material, get_psets, get_type

from portal_bim.cli.generate_data import build_parser, generate_dataset
from portal_bim.core.ifc_writer import MEMBER_PSET, TYPE_PSET


class DatasetGenerationTests(unittest.TestCase):
    def test_one_sample_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "dataset"
            metadata = generate_dataset(1, output, seed=123)

            self.assertEqual(len(metadata), 1)
            sample_dir = output / "sample_0000"
            for filename in (
                "plan.png",
                "front_elevation.png",
                "side_elevation.png",
                "model.ifc",
            ):
                self.assertTrue((sample_dir / filename).is_file())

            with (output / "metadata.json").open(encoding="utf-8") as file:
                written_metadata = json.load(file)
            self.assertEqual(written_metadata, metadata)

            params = metadata[0]["params"]
            actual_slope = (
                (params["ridge_height"] - params["eave_height"])
                / (params["span"] / 2)
            )
            self.assertAlmostEqual(actual_slope, params["roof_slope"], places=12)

            member_keys = {
                (
                    member["type"],
                    member["section"],
                    tuple(member["start"]),
                    tuple(member["end"]),
                )
                for member in metadata[0]["members"]
            }
            self.assertEqual(len(member_keys), len(metadata[0]["members"]))

            model = ifcopenshell.open(str(sample_dir / "model.ifc"))
            products = [
                product
                for ifc_class in ("IfcColumn", "IfcBeam", "IfcMember")
                for product in model.by_type(ifc_class)
            ]
            product_count = len(products)
            self.assertEqual(product_count, len(metadata[0]["members"]))

            metadata_by_id = {
                member["id"]: member
                for member in metadata[0]["members"]
            }
            products_by_id = {product.Tag: product for product in products}
            self.assertEqual(set(products_by_id), set(metadata_by_id))

            length_units = [
                unit
                for unit in model.by_type("IfcProject")[0].UnitsInContext.Units
                if unit.UnitType == "LENGTHUNIT"
            ]
            self.assertEqual(len(length_units), 1)
            self.assertEqual(length_units[0].Name, "METRE")
            self.assertIsNone(length_units[0].Prefix)

            type_ids_by_key = {}
            for member_id, member in metadata_by_id.items():
                product = products_by_id[member_id]
                self.assertEqual(product.GlobalId, member["ifc_guid"])
                self.assertEqual(product.ObjectType, member["role"])

                pset = get_psets(product)[MEMBER_PSET]
                self.assertEqual(pset["MemberId"], member_id)
                self.assertEqual(pset["Role"], member["role"])
                self.assertEqual(pset["SectionName"], member["section"])

                type_object = get_type(product)
                self.assertIsNotNone(type_object)
                type_pset = get_psets(type_object)[TYPE_PSET]
                self.assertEqual(type_pset["Role"], member["role"])
                self.assertEqual(
                    type_pset["SectionName"], member["section"]
                )
                type_key = (
                    member["type"],
                    member["role"],
                    member["section"],
                )
                type_ids_by_key.setdefault(type_key, set()).add(
                    type_object.id()
                )

                material = get_material(product)
                self.assertIsNotNone(material)
                self.assertEqual(material.Name, "Structural Steel")

            self.assertTrue(
                all(len(type_ids) == 1 for type_ids in type_ids_by_key.values())
            )

            connections = model.by_type("IfcRelConnectsElements")
            self.assertTrue(connections)
            connected_ids = {
                product.Tag
                for connection in connections
                for product in (
                    connection.RelatingElement,
                    connection.RelatedElement,
                )
            }
            self.assertEqual(connected_ids, set(metadata_by_id))

    def test_cli_rejects_non_positive_count(self):
        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["0"])


if __name__ == "__main__":
    unittest.main()

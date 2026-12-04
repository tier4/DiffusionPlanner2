"""Match the offline map placement to Autoware's native Lanelet2 projectors."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from diffusion_planner.data.scene_h5 import _load_map


@unittest.skipUnless(
    find_spec("autoware_lanelet2_extension_python") and find_spec("t4scene"),
    "requires the DP2 rosbag conversion workspace",
)
class MapProjectionTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.map_path = Path(directory.name) / "lanelet2_map.osm"

    def write_point(self, lat=35.01, lon=139.01):
        self.map_path.write_text(
            f'<osm version="0.6"><node id="1" lat="{lat}" lon="{lon}">'
            '<tag k="ele" v="20"/><tag k="local_x" v="3"/>'
            '<tag k="local_y" v="4"/></node></osm>'
        )

    def check_point(self, expected):
        from lanelet2.core import BasicPoint2d, BoundingBox2d

        layer = _load_map(self.map_path).lanelet_map.pointLayer
        point = layer[1]
        np.testing.assert_allclose(
            [point.x, point.y, point.z], expected, rtol=0, atol=1e-6
        )
        x, y, _ = expected
        box = BoundingBox2d(
            BasicPoint2d(x - 0.001, y - 0.001), BasicPoint2d(x + 0.001, y + 0.001)
        )
        self.assertEqual([p.id for p in layer.search(box)], [1])

    def test_configured_projectors(self):
        self.write_point()
        # Reference positions from Autoware's C++ projectors for this OSM node.
        cases = (
            ("LocalCartesianUTM", None, [934.81583157, 1090.95786817, 20.0]),
            ("LocalCartesian", None, [912.77347656, 1109.45583362, 19.83793652]),
            ("TransverseMercator", None, [912.40550934, 1109.00857138, 20.0]),
            ("TransverseMercator", 0.5, [456.38531188, 554.72617992, 20.0]),
            ("local", None, [3.0, 4.0, 20.0]),
        )
        for kind, scale, expected in cases:
            with self.subTest(kind=kind, scale=scale):
                config = {
                    "projector_type": kind,
                    "vertical_datum": "WGS84",
                    "map_origin": {
                        "latitude": 35.0,
                        "longitude": 139.0,
                        "altitude": 50.0,
                    },
                }
                if scale is not None:
                    config["scale_factor"] = scale
                self.map_path.with_name("map_projector_info.yaml").write_text(
                    yaml.safe_dump(config)
                )
                self.check_point(expected)

    def test_legacy_map_uses_gps_even_with_local_tags(self):
        self.write_point()
        self.check_point([18418.72221612, 75961.59259897, 20.0])
        self.write_point(lat=0.0, lon=0.0)
        self.check_point([3.0, 4.0, 20.0])

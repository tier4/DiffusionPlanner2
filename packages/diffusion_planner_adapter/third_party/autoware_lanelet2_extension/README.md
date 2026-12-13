# Bundled Autoware regulatory elements

The regulatory element headers (`include/autoware_lanelet2_extension/regulatory_elements/`)
and their sources (`lib/`) from
[autoware_lanelet2_extension](https://github.com/autowarefoundation/autoware_lanelet2_extension)
1.2.0 (commit `4a3420d8cc19906e7739618f8a1686400f79b4ac`), unmodified, under the Apache
License 2.0 in `LICENSE`. The rest of the extension needs ROS and is not included.

Autoware maps contain regulatory elements such as `crosswalk` and `road_marking` that
stock Lanelet2 rejects, so the native map decoder fails without these types.
`CMakeLists.txt` builds them against the bundled Lanelet2 in `../lanelet2`. The adapter
uses it only together with that bundled Lanelet2 and links it so that it is always
loaded. Like the ROS extension, it replaces the stock `traffic_light` type with
`AutowareTrafficLight`, which derives from `lanelet::TrafficLight`.

To update, copy the same files from a newer checkout and update the commit above.

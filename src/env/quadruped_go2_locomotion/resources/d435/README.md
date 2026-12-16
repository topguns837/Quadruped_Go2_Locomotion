# Intel RealSense D435 model

`d435.usd` is generated from `realsense2_description/meshes/d435.dae` in
[IntelRealSense/realsense-ros](https://github.com/IntelRealSense/realsense-ros) (branch `ros2-master`), which is
Copyright Intel Corporation and licensed under the Apache License 2.0. It was modified: transformed into the depth frame,
split into named meshes, given materials and converted to USD by `src/env/tools/convert_d435_mesh.py`.

Origin: the depth origin (left imager). +X is the viewing direction, +Y left, +Z up. Units: metres.

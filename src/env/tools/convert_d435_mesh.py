# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Build resources/d435/d435.usd from Intel's D435 mesh.

Source: ``realsense2_description/meshes/d435.dae`` from github.com/IntelRealSense/realsense-ros (Apache-2.0). The mesh
is moved into the depth frame (origin at the left imager, +X viewing direction, +Z up) with the offset Intel's own
``_d435.urdf.xacro`` uses for it, so nothing is aligned by eye. Needs ``pxr`` and numpy:

    python convert_d435_mesh.py path/to/d435.dae path/to/d435.usd
"""

import sys
import xml.etree.ElementTree as ET

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

# <origin xyz="0.0043 -0.0175 0" rpy="pi/2 0 pi/2"/> of the mesh in Intel's camera_link (= the depth frame)
ROTATION = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
TRANSLATION = np.array([0.0043, -0.0175, 0.0])

# Geometry ids in the .dae, identified by where they land in the depth frame. Everything not listed is a dark detail.
PARTS = {"ID77": "housing", "ID71": "left_imager", "ID29": "right_imager", "ID89": "colour_imager"}
MATERIALS = {  # name: (diffuse, metallic, roughness)
    "aluminium": ((0.62, 0.63, 0.65), 0.9, 0.35),
    "glass": ((0.02, 0.02, 0.03), 0.2, 0.08),
}


def read_geometries(dae_path: str):
    """Yield ``(name, points (N, 3) in the depth frame, triangle vertex indices (M, 3))``."""
    root = ET.parse(dae_path).getroot()
    ns = {"c": root.tag.split("}")[0][1:]}
    for geometry in root.findall(".//c:geometry", ns):
        gid = geometry.get("id")
        triangles = geometry.find(".//c:triangles", ns)
        inputs = triangles.findall("c:input", ns)
        stride = 1 + max(int(i.get("offset")) for i in inputs)
        indices = np.fromstring(triangles.findtext("c:p", namespaces=ns), dtype=np.int64, sep=" ")[::stride]
        points = np.fromstring(geometry.find(".//c:float_array", ns).text, sep=" ").reshape(-1, 3)
        yield PARTS.get(gid, f"detail_{gid}"), points @ ROTATION.T + TRANSLATION, indices.reshape(-1, 3)


def make_material(stage, name: str):
    colour, metallic, roughness = MATERIALS[name]
    material = UsdShade.Material.Define(stage, f"/D435/Looks/{name}")
    shader = UsdShade.Shader.Define(stage, f"/D435/Looks/{name}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def main(dae_path: str, usd_path: str) -> None:
    stage = Usd.Stage.CreateNew(usd_path)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/D435")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, "/D435/Looks")
    materials = {name: make_material(stage, name) for name in MATERIALS}
    for name, points, faces in read_geometries(dae_path):
        mesh = UsdGeom.Mesh.Define(stage, f"/D435/{name}")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype(np.int32).ravel()))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([points.min(0), points.max(0)]).astype(np.float32)))
        material = materials["aluminium" if name == "housing" else "glass"]
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

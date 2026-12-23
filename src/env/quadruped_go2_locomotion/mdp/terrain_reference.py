# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The ground under the robots, as tables: heights, standable surface, sharp edges and what kind of tile each point is.

Built once per env from the terrain mesh (ray-cast from above on a 5 cm grid, cell centres), then every reward looks heights up
instead of ray-casting. The maths is in ``terrain_relative.py``; this file only reads the simulator. It is used by the Rough
task's rewards, curriculum and command limits; the flat task never builds one.
"""

from __future__ import annotations

import numpy as np
import torch

import omni.usd
from pxr import UsdGeom

from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh

from ..terrains import terrain_config as tc
from . import terrain_relative as tr

RES = 0.05
"""Height-map cell size (m)."""
EDGE_SHAPES = ("steps", "blocks_kerbs", "gaps")
GAP_SHAPES = ("gaps",)
PATCH = dict(length=0.6, width=0.4, nx=7, ny=5)
_CAST_CHUNK = 1_000_000


def _terrain_mesh(prim_path: str):
    """World-frame vertices and faces of the terrain prim (read like Isaac Lab's ray caster does)."""
    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath(prim_path)
    mesh = next(p for p in [root, *root.GetAllChildren()] if p.GetTypeName() == "Mesh")
    geom = UsdGeom.Mesh(mesh)
    points = np.asarray(geom.GetPointsAttr().Get())
    m = np.array(omni.usd.get_world_transform_matrix(geom)).T
    points = points @ m[:3, :3].T + m[:3, 3]
    return points, np.asarray(geom.GetFaceVertexIndicesAttr().Get())


class TerrainReference:
    """Height tables of one env's terrain plus the per-step plane under each robot."""

    def __init__(self, env):
        terrain = env.scene.terrain
        self.device = env.device
        mix = tc.load(env.cfg.terrain_config)
        self.mix = mix
        size = mix.size_m
        origins = terrain.terrain_origins  # (rows, cols, 3): the spawn point of every tile
        self.rows, self.cols = origins.shape[:2]
        self.size = size
        self.tile_origin = origins[0, 0, :2] - size / 2  # world xy of the lower corner of tile (0, 0)
        self.shapes = [c.shape for c in mix.columns]

        nx, ny = int(self.rows * size / RES), int(self.cols * size / RES)
        self.origin = self.tile_origin.clone()
        points, faces = _terrain_mesh(terrain.terrain_prim_paths[0])
        wp_mesh = convert_to_warp_mesh(points, faces.reshape(-1), device=self.device)
        cx = self.origin[0] + (torch.arange(nx, device=self.device) + 0.5) * RES
        cy = self.origin[1] + (torch.arange(ny, device=self.device) + 0.5) * RES
        ground = torch.zeros(nx, ny, device=self.device)
        top = float(points[:, 2].max()) + 5.0
        for lo in range(0, nx, max(_CAST_CHUNK // ny, 1)):
            hi = min(lo + max(_CAST_CHUNK // ny, 1), nx)
            gx, gy = torch.meshgrid(cx[lo:hi], cy, indexing="ij")
            starts = torch.stack([gx, gy, torch.full_like(gx, top)], dim=-1).reshape(-1, 3)
            dirs = torch.zeros_like(starts)
            dirs[:, 2] = -1.0
            hit = raycast_mesh(starts, dirs, wp_mesh)[0][:, 2].reshape(hi - lo, ny)
            ground[lo:hi] = torch.where(torch.isfinite(hit), hit, torch.zeros_like(hit))

        # per-cell tile masks from the per-column shapes
        per_cell = int(round(size / RES))
        col_gap = torch.tensor([s in GAP_SHAPES for s in self.shapes], device=self.device)
        col_edge = torch.tensor([s in EDGE_SHAPES for s in self.shapes], device=self.device)
        col_flat = torch.tensor([s == "flat" for s in self.shapes], device=self.device)
        up = lambda v: v.repeat_interleave(per_cell)[None, :].expand(nx, -1)  # noqa: E731
        self.ground = ground
        self.surface = tr.fill_gaps(ground, up(col_gap))
        self.edge = tr.edge_map(ground, up(col_edge), RES)
        self.col_flat = col_flat
        self.col_gap = col_gap
        self.offsets = tr.patch_offsets(**PATCH).to(self.device)
        self.hm_offsets = tr.patch_offsets(*tr.HEIGHTMAP_SHAPE).to(self.device)  # the critic's heightmap window
        self._plane_step = -1
        self._plane = None

    # -- tile lookups ---------------------------------------------------------------------------------------------
    def tile_index(self, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(row, col) of the tile under world points ``xy`` (N, 2), clamped to the grid."""
        idx = torch.floor((xy - self.tile_origin) / self.size).long()
        return idx[:, 0].clamp(0, self.rows - 1), idx[:, 1].clamp(0, self.cols - 1)

    def on_flat(self, xy: torch.Tensor) -> torch.Tensor:
        """True where the tile under ``xy`` is a flat one."""
        return self.col_flat[self.tile_index(xy)[1]]

    def on_gap(self, xy: torch.Tensor) -> torch.Tensor:
        """True where the tile under ``xy`` (..., 2) is a gaps tile (any row)."""
        lead = xy.shape[:-1]
        return self.col_gap[self.tile_index(xy.reshape(-1, 2))[1]].reshape(lead)

    # -- per-step plane under the base --------------------------------------------------------------------------
    def plane(self, env, base_xy: torch.Tensor, yaw: torch.Tensor):
        """Plane height, slopes ahead/left and flat flag for every robot; computed once per control step."""
        step = int(env.common_step_counter)
        if self._plane_step != step or self._plane[0].shape[0] != base_xy.shape[0]:
            pts = tr.rotate_offsets(self.offsets, yaw) + base_xy[:, None, :]
            z = tr.lookup_height(self.surface, self.origin, RES, pts)
            self._plane = (*tr.fit_plane(self.offsets, z), self.on_flat(base_xy))
            self._plane_step = step
        return self._plane


def get(env) -> TerrainReference:
    """The env's cached ``TerrainReference`` (built on first use)."""
    ref = getattr(env, "_terrain_reference", None)
    if ref is None:
        ref = env._terrain_reference = TerrainReference(env)
    return ref

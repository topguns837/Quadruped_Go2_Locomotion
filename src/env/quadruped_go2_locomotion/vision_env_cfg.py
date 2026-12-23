# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Locomotion with a forward depth camera: the blind task plus one camera built from ``env.depth``.

``env.depth`` holds the sensor settings (defaults: ``src/common/sensors/d435_front.yaml``; a profile's ``perception:``
block and Hydra overrides change them). The camera config itself is derived from those values by :func:`finalize_cfg`,
which the environment calls when it is created, because ``__post_init__`` runs before Hydra applies the overrides.
"""

from __future__ import annotations

import os
import sys

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCameraCfg, TiledCameraCfg
from isaaclab.sensors.ray_caster.patterns import PinholeCameraPatternCfg
from isaaclab.utils import configclass

from . import mdp
from .rough_env_cfg import QuadrupedLocomotionRoughEnvCfg, QuadrupedLocomotionRoughEnvCfg_PLAY, finalize_terrain
from .mdp.camera_math import mount_quat

# sensor files and their loader are shared with sim2sim and deploy
_COMMON = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))), "common")
if _COMMON not in sys.path:
    sys.path.append(_COMMON)
import sensor_config  # noqa: E402

_DEFAULTS = sensor_config.load_sensor("d435_front")
_MODEL_USD = os.path.join(os.path.dirname(os.path.realpath(__file__)), "resources", "d435", "d435.usd")
# The renderer's near plane. NOT the sensor's minimum range: a large near plane shifts the camera forward.
_RENDER_NEAR = 0.01
# The renderer sees past the sensor's maximum range; the range limit is applied to the image later.
_RENDER_FAR = 10.0


@configclass
class MountCfg:
    x: float = _DEFAULTS["mount"]["x"]
    y: float = _DEFAULTS["mount"]["y"]
    z: float = _DEFAULTS["mount"]["z"]
    roll_deg: float = _DEFAULTS["mount"]["roll_deg"]
    pitch_deg: float = _DEFAULTS["mount"]["pitch_deg"]
    yaw_deg: float = _DEFAULTS["mount"]["yaw_deg"]


@configclass
class IntrinsicsCfg:
    width: int = _DEFAULTS["intrinsics"]["width"]
    height: int = _DEFAULTS["intrinsics"]["height"]
    fx: float = _DEFAULTS["intrinsics"]["fx"]
    fy: float = _DEFAULTS["intrinsics"]["fy"]
    cx: float = _DEFAULTS["intrinsics"]["cx"]
    cy: float = _DEFAULTS["intrinsics"]["cy"]


@configclass
class ImageCfg:
    width: int = _DEFAULTS["image"]["width"]
    height: int = _DEFAULTS["image"]["height"]


@configclass
class RangeCfg:
    near: float = _DEFAULTS["range"]["near"]
    far: float = _DEFAULTS["range"]["far"]


@configclass
class TimingCfg:
    fps: float = _DEFAULTS["timing"]["fps"]
    latency_ms: list[float] = list(_DEFAULTS["timing"]["latency_ms"])


@configclass
class NoiseCfg:
    disparity_px: float = _DEFAULTS["noise"]["disparity_px"]
    baseline_m: float = _DEFAULTS["noise"]["baseline_m"]
    subpixel_steps: int = _DEFAULTS["noise"]["subpixel_steps"]
    dropout_1m: float = _DEFAULTS["noise"]["dropout_1m"]
    dropout_exp: float = _DEFAULTS["noise"]["dropout_exp"]
    dropout_scale: list[float] = list(_DEFAULTS["noise"]["dropout_scale"])
    noise_corr_px: float = _DEFAULTS["noise"]["noise_corr_px"]
    dead_patch_prob: float = _DEFAULTS["noise"]["dead_patch_prob"]
    dead_patch_coverage: list[float] = list(_DEFAULTS["noise"]["dead_patch_coverage"])
    dead_patch_hold_s: list[float] = list(_DEFAULTS["noise"]["dead_patch_hold_s"])
    occlusion_margin_px: float = _DEFAULTS["noise"]["occlusion_margin_px"]
    shadow_max_width_px: int = _DEFAULTS["noise"]["shadow_max_width_px"]


@configclass
class DepthCfg:
    sensor: str = "d435_front"
    backend: str = "raycast"
    # Draw the D435 on the robot. Visual only; always on in Play, off in training.
    show_model: bool = False
    # Draw where the camera's rays hit the ground (ray-cast backend). Off everywhere: it costs ~25% of the sim speed. Debug only.
    show_rays: bool = False
    # Also render colour (RTX backend only; the ray-cast backend cannot). For the live camera window. Off in training.
    show_rgb: bool = False
    # Make the depth the policy sees look like a D435's (mdp/depth_sensor.py). On in training; Play and eval turn it off.
    add_noise: bool = True
    # What the actor's ``depth`` group holds: "raw" = the image flattened to H*W metres (a CNN in the policy reads it), "defm" =
    # the 192 features of the frozen DeFM EfficientNet-B0 computed inside the observation term (needs agent.policy.encoder=features).
    encoder: str = "raw"
    mount: MountCfg = MountCfg()
    intrinsics: IntrinsicsCfg = IntrinsicsCfg()
    image: ImageCfg = ImageCfg()
    range: RangeCfg = RangeCfg()
    timing: TimingCfg = TimingCfg()
    noise: NoiseCfg = NoiseCfg()


def build_camera_cfg(depth: DepthCfg) -> RayCasterCameraCfg | TiledCameraCfg:
    """The Isaac Lab sensor config for ``depth``. Both backends get the same pose, lens and image size."""
    m = depth.mount
    pos, rot = (m.x, m.y, m.z), mount_quat(m.roll_deg, m.pitch_deg, m.yaw_deg)
    width, height = depth.image.width, depth.image.height
    matrix = sensor_config.intrinsic_matrix(depth.intrinsics.to_dict(), width, height)
    if depth.backend == "raycast":
        return RayCasterCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base",
            mesh_prim_paths=["/World/ground"],
            offset=RayCasterCameraCfg.OffsetCfg(pos=pos, rot=rot, convention="world"),
            data_types=["distance_to_image_plane"],
            debug_vis=depth.show_rays,
            max_distance=_RENDER_FAR,
            pattern_cfg=PinholeCameraPatternCfg.from_intrinsic_matrix(matrix, width=width, height=height),
        )
    if depth.backend == "rtx":
        data_types = ["distance_to_image_plane"] + (["rgb"] if depth.show_rgb else [])
        return TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base/depth_camera",
            offset=TiledCameraCfg.OffsetCfg(pos=pos, rot=rot, convention="world"),
            data_types=data_types,
            spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                matrix, width=width, height=height, clipping_range=(_RENDER_NEAR, _RENDER_FAR)
            ),
            width=width,
            height=height,
            update_latest_camera_pose=True,
        )
    raise ValueError(f"env.depth.backend must be raycast or rtx (got {depth.backend!r})")


@configclass
class DepthObsCfg(ObsGroup):
    """Actor-only ``depth`` group: the sensor image, flattened to ``H*W`` metres per env (0 = no reading). One frame, no history:
    the actor's GRU carries what it saw. The D435 noise is inside the term, so group corruption stays off. The depth actor-critic
    (``agents/actor_critic_depth.py``) is the only thing that reads it, via ``agent.obs_groups.policy: [policy, depth]``."""

    depth = ObsTerm(func=mdp.DepthImageFlat, params={"sensor_cfg": SceneEntityCfg("depth_camera")})

    def __post_init__(self):
        self.concatenate_terms = True
        self.enable_corruption = False


@configclass
class DefmDepthObsCfg(DepthObsCfg):
    """``depth`` group of 192 frozen-DeFM features per env (``env.depth.encoder: defm``)."""

    depth = ObsTerm(func=mdp.DefmDepthFeature, params={"sensor_cfg": SceneEntityCfg("depth_camera")})


def finalize_cfg(env_cfg):
    """Derive the camera, and its model if shown, from ``env_cfg.depth``, and add the ``depth`` observation group.
    Idempotent; returns ``env_cfg``."""
    camera = build_camera_cfg(env_cfg.depth)
    if getattr(env_cfg.observations, "depth", None) is None:
        if env_cfg.depth.encoder not in ("raw", "defm"):
            raise ValueError(f"env.depth.encoder must be 'raw' or 'defm' (got {env_cfg.depth.encoder!r})")
        env_cfg.observations.depth = DefmDepthObsCfg() if env_cfg.depth.encoder == "defm" else DepthObsCfg()
    env_cfg.scene.depth_camera = camera
    env_cfg.scene.depth_camera_model = None
    if env_cfg.depth.show_model:
        env_cfg.scene.depth_camera_model = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base/d435_model",
            spawn=sim_utils.UsdFileCfg(usd_path=_MODEL_USD),
            init_state=AssetBaseCfg.InitialStateCfg(pos=camera.offset.pos, rot=camera.offset.rot),
        )
    return env_cfg


class VisionEnv(ManagerBasedRLEnv):
    """``ManagerBasedRLEnv`` that builds its camera and terrain from the final (post-override) config.

    Doing it here covers every way the task is created: train, play, the agents in tools/ and tests.
    """

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(finalize_terrain(finalize_cfg(cfg)), render_mode=render_mode, **kwargs)


@configclass
class QuadrupedLocomotionVisionEnvCfg(QuadrupedLocomotionRoughEnvCfg):
    depth: DepthCfg = DepthCfg()


@configclass
class QuadrupedLocomotionVisionEnvCfg_PLAY(QuadrupedLocomotionRoughEnvCfg_PLAY):
    depth: DepthCfg = DepthCfg(show_model=True, show_rays=False, show_rgb=True, add_noise=False)

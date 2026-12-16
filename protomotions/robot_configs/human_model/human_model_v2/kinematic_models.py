"""Kinematic MJCF per motion-pack model id (2026-12-08, human_model_v4.2).

Motion packs record human_model_metadata.model_id and the SHA-256 of the MJCF they were retargeted on. A pack is checked
against the MJCF of ITS model id: human_model_v2 packs against human_model_v2.xml (unchanged, every existing pack keeps
passing), human_model_v4_2 packs (re-retargeted later) against human_model_v4_2.xml. Both MJCFs have the same bodies,
joints and order; v4.2 differs in the foot contact geoms and the joint limits (human_model_v4_2/build_assets.py).
"""
from ..common.paths import PACKAGE_ROOT

KINEMATIC_MJCF = {
    "human_model_v2": "human_model_v2/assets/human_model_v2.xml",
    "human_model_v4_2": "human_model_v4_2/assets/human_model_v4_2.xml",
    "human_model_v5_0": "human_model_v5_0/assets/human_model_v5_0.xml",
    "human_model_v5_1": "human_model_v5_1/assets/human_model_v5_1.xml",     # candidate; packs are v5.0 (same kinematics)
    "human_model_v5_2": "human_model_v5_2/assets/human_model_v5_2.xml",     # candidate; packs are v5.0 (same kinematics)
    "human_model_v5_3": "human_model_v5_3/assets/human_model_v5_3.xml",     # v5.2 + K7 command lag; packs are v5.0 (same kinematics)
}


def kinematic_mjcf(model_id="human_model_v2"):
    if model_id not in KINEMATIC_MJCF:
        raise ValueError(f"No kinematic MJCF for motion model {model_id!r} (known: {sorted(KINEMATIC_MJCF)})")
    return PACKAGE_ROOT / KINEMATIC_MJCF[model_id]

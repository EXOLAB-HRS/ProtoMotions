"""v42 candidate training prep (2026-12-08): label check, reward curriculum, settle cap, asset provenance, contact CoP."""
import hashlib
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from protomotions.envs.obs.cadence_label_check import CadenceLabelMismatch, check_cadence_labels
from protomotions.envs.reward_curriculum import RewardCurriculum, RewardCurriculumConfig


# ---- cadence label / law consistency ---------------------------------------------------------------------------------

def _labels(tmp_path, pack_bytes=b"pack", slope=0.81, intercept=0.791, rng=(0.8, 1.35), min_speed=0.3,
            normalisation="none (rho = f / f0(v))", relabel=None):
    pack = tmp_path / "pack.pt"
    pack.write_bytes(pack_bytes)
    v = torch.tensor([0.4, 1.0, 1.4, float("nan"), 1.2])
    f = torch.tensor([1.30, 1.75, 1.90, float("nan"), 2.80])
    raw = f / (slope * v + intercept)
    labels = torch.where(raw.isnan(), torch.ones_like(raw), raw.clamp(*rng))
    if relabel is not None:
        labels = relabel(labels)
    data = dict(labels=labels, raw_rho=raw, step_speed=v, pack_sha256=hashlib.sha256(pack_bytes).hexdigest(),
                pack_frames=5, slope=slope, intercept=intercept, rho_range=rng, min_speed=min_speed,
                normalisation=normalisation, raw_median=float(raw[~raw.isnan()].median()))
    path = tmp_path / "labels.pt"
    torch.save(data, path)
    return path, pack


def test_label_check_passes_on_matching_file(tmp_path):
    path, pack = _labels(tmp_path)
    out = check_cadence_labels(path, pack, 0.81, 0.791, (0.8, 1.35), 0.3, pack_frames=5)
    assert out["slope"] == pytest.approx(0.81)


@pytest.mark.parametrize("kw, reward, match", [
    (dict(slope=0.583, intercept=1.108), {}, "law"),
    (dict(normalisation=""), {}, "normalisation"),
    (dict(rng=(0.8, 1.25)), {}, "range"),
    (dict(min_speed=0.5), {}, "min speed"),
    (dict(relabel=lambda x: x / 1.08), {}, "data"),
])
def test_label_check_fails_loudly(tmp_path, kw, reward, match):
    path, pack = _labels(tmp_path, **kw)
    with pytest.raises(CadenceLabelMismatch, match=match):
        check_cadence_labels(path, pack, 0.81, 0.791, (0.8, 1.35), 0.3)


def test_label_check_missing_range_or_data_fails(tmp_path):
    path, pack = _labels(tmp_path)
    data = torch.load(path, weights_only=False)
    no_range = dict(data); no_range.pop("rho_range")
    torch.save(no_range, path)
    with pytest.raises(CadenceLabelMismatch, match="no finite rho_range"):
        check_cadence_labels(path, pack, 0.81, 0.791, (0.8, 1.35), 0.3)
    all_ones = {k: v for k, v in data.items() if k not in ("raw_rho", "step_speed")}
    all_ones["labels"] = torch.ones_like(data["labels"])
    torch.save(all_ones, path)
    check_cadence_labels(path, pack, 0.81, 0.791, (0.8, 1.35), 0.3)          # metadata only: passes without the flag
    with pytest.raises(CadenceLabelMismatch, match="refit cannot run"):
        check_cadence_labels(path, pack, 0.81, 0.791, (0.8, 1.35), 0.3, require_data=True)
    with_data = dict(data); with_data["labels"] = torch.ones_like(data["labels"])
    torch.save(with_data, path)
    with pytest.raises(CadenceLabelMismatch, match="data"):
        check_cadence_labels(path, pack, 0.81, 0.791, (0.8, 1.35), 0.3, require_data=True)


def test_label_check_fails_on_other_pack(tmp_path):
    path, _ = _labels(tmp_path)
    other = tmp_path / "other.pt"
    other.write_bytes(b"another pack")
    with pytest.raises(CadenceLabelMismatch, match="pack"):
        check_cadence_labels(path, other, 0.81, 0.791, (0.8, 1.35), 0.3)


def test_label_check_min_speed_can_only_warn(tmp_path):
    path, pack = _labels(tmp_path, min_speed=0.5)
    out = check_cadence_labels(path, pack, 0.81, 0.791, (0.8, 1.35), 0.3, allow_min_speed_mismatch=True)
    assert any("min speed" in n for n in out["notes"])


# ---- reward curriculum --------------------------------------------------------------------------------------------------

def _components():
    names = dict(heading_rew=0.3, human_gait_prior=0.25, vic_moment_prior=1.0, vic_upper_prior=0.3,
                 head_roll_stability=0.15, head_angular_stability=0.15)
    return {k: NS(static_params={"weight": w}) for k, w in names.items()}


def _stats(n=2000, ratio=0.9, stepping=0.9):
    return torch.tensor([n, ratio * n, n, n, stepping * n], dtype=torch.float)


def _w(rc):
    return {k: v.static_params["weight"] for k, v in rc.items()}


def test_curriculum_stage1_scales_only_stage2_terms_and_never_mutates_config():
    rc = _components()
    before = _w(rc)
    c = RewardCurriculum(RewardCurriculumConfig(stage2_terms=("human_gait_prior", "vic_moment_prior"), mode="epoch",
                                                switch_epoch=10), rc)
    assert c.weight_scale() == {"human_gait_prior": 0.0, "vic_moment_prior": 0.0}
    for e in range(1, 12):
        c.on_epoch_end(e, None)
    assert c.weight_scale() == {"human_gait_prior": 1.0, "vic_moment_prior": 1.0}
    assert _w(rc) == before                      # configured (= target) weights untouched in every stage


def test_combine_rewards_applies_weight_scale():
    from protomotions.envs.base_env.utils import combine_rewards
    from protomotions.envs.mdp_component import MdpComponent
    rc = {k: MdpComponent(compute_func=torch.ones_like, dynamic_vars={}, static_params=dict(v.static_params))
          for k, v in _components().items()}
    raw = {k: torch.ones(2) for k in rc}
    full, _ = combine_rewards(raw, rc, num_envs=2)
    scaled, log = combine_rewards(raw, rc, num_envs=2, weight_scale={"vic_moment_prior": 0.0, "human_gait_prior": 0.5})
    torch.testing.assert_close(full - scaled, torch.full((2,), 1.0 + 0.125))
    assert "scaled_r/vic_moment_prior" not in log and "raw_r/vic_moment_prior" in log


def test_curriculum_epoch_switch_with_ramp_and_resume():
    rc = _components()
    c = RewardCurriculum(RewardCurriculumConfig(stage2_terms=("vic_moment_prior",), mode="epoch", switch_epoch=10,
                                                ramp_epochs=4), rc)
    for e in range(1, 10):
        c.on_epoch_end(e, None)
    assert c.stage == 1 and c.weight_scale()["vic_moment_prior"] == 0
    c.on_epoch_end(10, None)
    assert c.stage == 2 and c.weight_scale()["vic_moment_prior"] == pytest.approx(0.25)
    c.on_epoch_end(11, None)
    assert c.weight_scale()["vic_moment_prior"] == pytest.approx(0.5)
    c2 = RewardCurriculum(c.config, _components())
    c2.load_state_dict(c.state_dict())
    assert c2.stage == 2 and c2.weight_scale()["vic_moment_prior"] == pytest.approx(0.5)
    c.on_epoch_end(20, None)
    assert c.weight_scale()["vic_moment_prior"] == pytest.approx(1.0)


def test_curriculum_refuses_zero_stage2_target():
    rc = _components()
    rc["human_gait_prior"].static_params["weight"] = 0.0     # e.g. a config saved by the first (weight-zeroing) version
    with pytest.raises(ValueError, match="target weights must be > 0"):
        RewardCurriculum(RewardCurriculumConfig(stage2_terms=("human_gait_prior",), mode="epoch", switch_epoch=1), rc)


def test_curriculum_survives_save_configs_and_resume(tmp_path):
    """Fresh run: env built (curriculum created) BEFORE the configs are saved, as train_agent.py does (save_configs
    after env creation); resume: configs read back from resolved_configs.pt / .yaml, stage from the env checkpoint."""
    import dataclasses
    import yaml
    from protomotions.envs.base_env.config import EnvConfig
    from protomotions.envs.base_env.env import BaseEnv
    from protomotions.envs.base_env.utils import combine_rewards
    from protomotions.envs.mdp_component import MdpComponent
    from protomotions.envs.rewards.locomotion_quality import head_angular_stability
    from protomotions.utils.config_utils import clean_dict_for_storage

    def term(w):
        return MdpComponent(compute_func=head_angular_stability, dynamic_vars={}, static_params={"weight": w, "body_index": 0})

    targets = dict(heading_rew=0.3, human_gait_prior=0.25, vic_moment_prior=1.0, vic_upper_prior=0.3,
                   head_roll_stability=0.15, head_angular_stability=0.15)
    cur = RewardCurriculumConfig(stage2_terms=("human_gait_prior", "vic_moment_prior"), mode="epoch", switch_epoch=3,
                                 ramp_epochs=2)
    env_cfg = EnvConfig(reward_components={k: term(w) for k, w in targets.items()}, reward_curriculum=cur)

    # fresh run: BaseEnv.__init__ creates the curriculum, then train_agent.save_configs pickles / dumps env_config
    env = NS(motion_manager=None, _reward_curriculum=RewardCurriculum(env_cfg.reward_curriculum, env_cfg.reward_components))
    torch.save({"env": env_cfg}, tmp_path / "resolved_configs.pt")
    (tmp_path / "resolved_configs.yaml").write_text(yaml.dump({"env": clean_dict_for_storage(dataclasses.asdict(env_cfg))}))
    for e in range(1, 5):
        env._reward_curriculum.on_epoch_end(e, None)          # switch at 3, ramp 2 -> scale 1.0 at epoch 4
    torch.save(BaseEnv.get_state_dict(env), tmp_path / "env_pack.ckpt")

    saved = yaml.safe_load((tmp_path / "resolved_configs.yaml").read_text())["env"]
    assert {k: float(saved["reward_components"][k]["weight"]) for k in cur.stage2_terms} == \
        {"human_gait_prior": 0.25, "vic_moment_prior": 1.0}
    assert all(t in str(saved["reward_curriculum"]["stage2_terms"]) for t in cur.stage2_terms)   # tuples dump as text

    # resume: config from the SAVED resolved_configs.pt, stage from the env checkpoint
    env_cfg2 = torch.load(tmp_path / "resolved_configs.pt", weights_only=False)["env"]
    assert {k: env_cfg2.reward_components[k].static_params["weight"] for k in cur.stage2_terms} == \
        {"human_gait_prior": 0.25, "vic_moment_prior": 1.0}
    env2 = NS(motion_manager=None, _reward_curriculum=RewardCurriculum(env_cfg2.reward_curriculum, env_cfg2.reward_components))
    assert env2._reward_curriculum.stage == 1
    BaseEnv.load_state_dict(env2, torch.load(tmp_path / "env_pack.ckpt", weights_only=False))
    c2 = env2._reward_curriculum
    assert c2.stage == 2 and c2.switch_epoch == 3
    c2.on_epoch_end(5, None)
    raw = {k: torch.ones(1) for k in targets}
    total, log = combine_rewards(raw, env_cfg2.reward_components, num_envs=1, weight_scale=c2.weight_scale())
    torch.testing.assert_close(total, torch.tensor([sum(targets.values())]))   # all stage-2 terms at full target
    torch.testing.assert_close(log["scaled_r/vic_moment_prior"], torch.tensor([1.0]))


def test_curriculum_protects_arm_and_head_terms():
    with pytest.raises(ValueError, match="arm / head"):
        RewardCurriculum(RewardCurriculumConfig(stage2_terms=("vic_upper_prior",), mode="epoch", switch_epoch=1),
                         _components())
    rc = _components()
    rc["head_roll_stability"].static_params["weight"] = 0.0
    with pytest.raises(ValueError, match="head_roll_stability"):
        RewardCurriculum(RewardCurriculumConfig(stage2_terms=("human_gait_prior",), mode="epoch", switch_epoch=1), rc)
    with pytest.raises(ValueError, match="not in reward_components"):
        RewardCurriculum(RewardCurriculumConfig(stage2_terms=("nope",), mode="epoch", switch_epoch=1), _components())


def test_env_config_default_has_no_curriculum():
    from protomotions.envs.base_env.config import EnvConfig
    import dataclasses
    assert {f.name: f.default for f in dataclasses.fields(EnvConfig)}["reward_curriculum"] is None


# ---- speed-transition settle cap ----------------------------------------------------------------------------------------

def _steering(settle_max):
    from protomotions.envs.control.continuous_steering import ContinuousSteering, ContinuousSteeringConfig
    n = 4
    root = torch.zeros(n, 3)
    env = NS(num_envs=n, device="cpu", dt=1 / 30, progress_buf=torch.zeros(n, dtype=torch.long),
             simulator=NS(get_root_state=lambda: NS(root_pos=root, root_vel=torch.zeros(n, 3))))
    c = ContinuousSteering(ContinuousSteeringConfig(tar_speed_min=0.2, tar_speed_max=1.6, heading_change_steps_min=900,
                                                    heading_change_steps_max=901, fixed_fraction=0.0, turn_fraction=0.0,
                                                    stop_probability=0.0, transition_hold_seconds=1.0,
                                                    transition_settle_band=0.1, transition_settle_max_seconds=settle_max),
                           env)
    c.reset(torch.arange(n))
    c._goal_speed[:] = 1.0
    c._tar_speed[:] = 0.0
    c._acceleration[:] = 0.5
    trans = []
    for _ in range(300):                                  # standing still for 10 s
        env.progress_buf += 1
        c.step()
        trans.append(c._speed_transition[0].item())
    return trans


def test_settle_cap_ends_transition_for_a_policy_that_never_reaches_speed():
    old = _steering(None)
    assert all(old[5:])                                   # ramp 2 s + hold 1 s, then unsettled for ever
    capped = _steering(2.0)
    first_off = capped.index(False, 5)
    assert 30 * (2 + 1 + 2) - 3 <= first_off <= 30 * (2 + 1 + 2) + 3
    assert not any(capped[first_off:])


# ---- composed USD layer-stack provenance ---------------------------------------------------------------------------------

def _stack(tmp_path, base_text="#usda 1.0\n(\n)\ndef Xform \"a\" {}\n"):
    (tmp_path / "v2").mkdir(exist_ok=True)
    (tmp_path / "v35").mkdir(exist_ok=True)
    (tmp_path / "v2" / "base.usda").write_text(base_text)
    (tmp_path / "v35" / "top.usda").write_text('#usda 1.0\n(\n    subLayers = [\n        @../v2/base.usda@\n    ]\n)\n'
                                               '# a comment with @../missing.usda@ is ignored\nover "a" {}\n')
    return tmp_path / "v35" / "top.usda"


def test_stack_sha_sees_sublayer_changes(tmp_path, monkeypatch):
    from protomotions.robot_configs.human_model.common.asset_provenance import record_asset_provenance, layer_stack
    top = _stack(tmp_path)
    assert [a for a, _, _ in layer_stack(top)] == ["top.usda", "../v2/base.usda"]
    monkeypatch.delenv("HC_ASSET_SHA_MODE", raising=False)
    root_mode, stack_mode = NS(), NS()
    record_asset_provenance(root_mode, NS(), top)
    assert root_mode._human_model_asset_sha256 == hashlib.sha256(top.read_bytes()).hexdigest()   # old value
    record_asset_provenance(stack_mode, NS(human_model_asset_sha_mode="stack"), top)
    before = stack_mode._human_model_asset_sha256
    (tmp_path / "v2" / "base.usda").write_text('#usda 1.0\n(\n)\ndef Xform "a" { double x = 1 }\n')
    root2, stack2 = NS(), NS()
    record_asset_provenance(root2, NS(), top)
    record_asset_provenance(stack2, NS(human_model_asset_sha_mode="stack"), top)
    assert root2._human_model_asset_sha256 == root_mode._human_model_asset_sha256      # root hash blind to the change
    assert stack2._human_model_asset_sha256 != before
    assert len(stack2._human_model_asset_layers) == 2


def test_stack_sha_env_flag_and_expected_usd(tmp_path, monkeypatch):
    from protomotions.robot_configs.human_model.common.asset_provenance import record_asset_provenance
    top = _stack(tmp_path)
    monkeypatch.setenv("HC_ASSET_SHA_MODE", "stack")
    out = NS()
    record_asset_provenance(out, NS(), top)
    assert out._human_model_asset_sha_mode == "stack"
    other = tmp_path / "other.usda"
    other.write_text("#usda 1.0\n")
    with pytest.raises(ValueError, match="expects"):
        record_asset_provenance(NS(), NS(human_model_expected_usd=str(other)), top)
    record_asset_provenance(NS(), NS(human_model_expected_usd=str(top)), top)


def test_stack_sha_missing_sublayer_raises(tmp_path):
    from protomotions.robot_configs.human_model.common.asset_provenance import layer_stack
    top = _stack(tmp_path)
    (tmp_path / "v2" / "base.usda").unlink()
    with pytest.raises(FileNotFoundError):
        layer_stack(top)


def test_stack_of_the_committed_v35_asset_has_three_layers():
    from protomotions.robot_configs.human_model.common.asset_provenance import layer_stack
    root = Path(__file__).resolve().parents[1] / "robot_configs/human_model/human_model_v3_5/assets/human_model_v3_5.usda"
    names = [p.name for _, p, _ in layer_stack(root)]
    assert names == ["human_model_v3_5.usda", "human_model_v3_1.usda", "human_model_v2.usda"]


# ---- contact-point CoP helper --------------------------------------------------------------------------------------------

def test_contact_cop_uses_contact_points_not_body_origins():
    from protomotions.envs.control.vic_steering import contact_cop_w
    # sensor rows: 0 = heel + metatarsal sphere on one body, 1 = no contact, 2 = one point; filter 0 only.
    force = torch.tensor([[300.], [100.], [50.], [0.]])
    point = torch.tensor([[0.00, 0., 0.], [0.18, 0., 0.], [1.0, 2.0, 0.], [9., 9., 9.]])
    cnt = torch.tensor([[2], [0], [1]])
    start = torch.tensor([[0], [2], [2]])
    view = NS(get_contact_data=lambda dt: (force, point, None, None, cnt, start))
    fsum, cop = contact_cop_w(NS(contact_physx_view=view), 1 / 240)
    torch.testing.assert_close(fsum, torch.tensor([400., 0., 50.]))
    torch.testing.assert_close(cop[0], torch.tensor([0.045, 0., 0.]))
    assert cop[1].isnan().all()
    torch.testing.assert_close(cop[2], torch.tensor([1.0, 2.0, 0.]))


def test_contact_points_lists_each_point_with_its_owner():
    from protomotions.envs.control.vic_steering import contact_points_w
    force = torch.tensor([[300.], [100.], [50.]])
    point = torch.tensor([[0.00, 0., 0.], [0.18, 0., 0.], [1.0, 2.0, 0.]])
    view = NS(get_contact_data=lambda dt: (force, point, None, None, torch.tensor([[2], [0], [1]]),
                                           torch.tensor([[0], [2], [2]])))
    owner, f, p = contact_points_w(NS(contact_physx_view=view), 1 / 240)
    assert owner.tolist() == [0, 0, 2] and f.tolist() == [300., 100., 50.]
    torch.testing.assert_close(p, point)

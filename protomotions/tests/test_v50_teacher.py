"""human_model_v5.0 walking teacher (2026-12-09): command-keyed AMP weight, curriculum stop, reward gate, contact rows."""
import csv
from types import SimpleNamespace as NS

import pytest
import torch

from protomotions.agents.amp.agent import AMP
from protomotions.agents.utils.replay_buffer import ReplayBuffer
from protomotions.envs.control import human_target_steering as H
from protomotions.envs.reward_curriculum import RewardCurriculum, RewardCurriculumConfig

SPEEDS, RHOS = ("0.3-0.5", "0.5-0.8", "0.8-1.0", "1.0-1.2", "1.2-1.4", "1.4-1.6"), ("0.8-0.95", "0.95-1.05", "1.05-1.2", "1.2-1.35")


def _cells(path):
    rows = [dict(speed=s, rho=r, yaw="straight", amp_w=0.2 + 0.1 * i + 0.01 * j) for i, s in enumerate(SPEEDS) for j, r in enumerate(RHOS)]
    rows += [dict(speed=s, rho="all", yaw="turn 0.25-0.75", amp_w=0.2 + 0.05 * i) for i, s in enumerate(SPEEDS)]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, ["speed", "rho", "yaw", "amp_w"])
        w.writeheader()
        w.writerows(rows)
    return rows


def test_amp_weight_at_cell_centres(tmp_path):
    rows = _cells(tmp_path / "c.csv")
    s, t = H.amp_weight_table(str(tmp_path / "c.csv"))
    k = 0
    for v in H.AMP_V[1:]:
        for r in H.AMP_RHO:
            got = H.amp_weight(torch.tensor([v]), torch.tensor([r]), torch.zeros(1), s, t)
            assert float(got) == pytest.approx(rows[k]["amp_w"], abs=1e-5)
            k += 1
    for i, v in enumerate(H.AMP_V[1:]):
        assert float(H.amp_weight(torch.tensor([v]), torch.ones(1), torch.tensor([-0.5]), s, t)) == pytest.approx(0.2 + 0.05 * i, abs=1e-5)
    assert float(H.amp_weight(torch.zeros(1), torch.ones(1), torch.zeros(1), s, t)) == 1.0


def test_region_style_reward():
    a = NS(_region_mean=None)
    r = torch.tensor([1.0, 3.0, 10.0, 10.0])
    out = AMP.region_style_reward(a, r, torch.tensor([[1.0, 1], [1.0, 1], [0.2, 1], [0.2, 0]]))
    assert out.tolist() == pytest.approx([1.0, 3.0, 0.2 * 10 + 0.8 * 2.0, 0.0])       # m = 2: mean of the w >= 0.5 samples
    b = NS(_region_mean=torch.tensor(5.0))
    assert torch.equal(AMP.region_style_reward(b, r, torch.ones(4, 2)), r)            # w = 1: unchanged reward


def test_weight_travels_with_replay_sample():
    params = NS(discriminator_replay_keep_prob=0.01, discriminator_replay_fix=True)
    agent = NS(amp_replay_buffer=ReplayBuffer(500, torch.device("cpu")), device="cpu", config=NS(amp_parameters=params))
    for _ in range(4):
        x = torch.rand(300, 1)
        AMP.update_disc_replay_buffer(agent, {"obs": x, "amp_region": torch.cat([2 * x, x], 1)})
    s = agent.amp_replay_buffer.sample(200)
    assert torch.allclose(s["amp_region"][:, :1], 2 * s["obs"])


def test_curriculum_stops_instead_of_forcing_stage_2():
    terms = {"a": {"weight": 1.0}}
    cur = RewardCurriculum(RewardCurriculumConfig(stage2_terms=("a",), min_epoch=2, max_epoch=5, fail_at_max_epoch=True, patience=2,
                                                  protected_terms=()), terms)
    standing = torch.tensor([5000.0, 0.0, 5000.0, 0.0, 0.0])
    for e in range(1, 5):
        cur.on_epoch_end(e, standing)
    assert cur.stage == 1
    with pytest.raises(RuntimeError, match="not met by epoch 5"):
        cur.on_epoch_end(5, standing)
    assert cur.stage == 1 and cur.weight_scale()["a"] == 0.0


def test_gate():
    c = NS(_startup=torch.tensor([0, 1, 0, 0, 0], dtype=torch.bool), _no_steps=torch.tensor([0, 0, 0, 1, 0], dtype=torch.bool),
           _match=torch.tensor([0.5, 0.8, 1.0, 1.0, 0.0]), _walk=torch.tensor([1, 1, 1, 1, 0], dtype=torch.bool))
    valid = torch.tensor([[1, 1], [0, 0], [0, 0], [1, 1], [0, 0]], dtype=torch.bool)
    got = H.HumanTargetSteering.gate(c, torch.full((5, 2), 0.6), valid)
    assert got.tolist() == pytest.approx([0.3, 0.8, 0.0, 0.0, 1.0])      # walking, start-up, lost phase, no steps, stop command


def test_contact_rows_match_the_compact_buffer():
    pytest.importorskip("carb")
    from protomotions.simulator.isaaclab import simulator as S
    count, start = torch.tensor([[2], [0], [3]]), torch.tensor([[0], [2], [2]])
    row, ok = S.IsaacLabSimulator._contact_rows(count, start, 5, 4)
    assert [row[i][ok[i]].tolist() for i in range(3)] == [[0, 1], [], [2, 3, 4]]

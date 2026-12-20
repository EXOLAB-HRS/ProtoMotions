# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Active strength envelope and conservative/dissipative passive joint forces.

All tensors use common DOF order and SI units (rad, rad/s, Nm). The original
controller's PD gains are deliberately not used as passive tissue stiffness.
"""

import math
import json
from pathlib import Path
from .paths import v1_resource, PACKAGE_ROOT, PROTOMOTIONS_ROOT, WORKSPACE_ROOT, ASSET_ROOT

import torch

from .profile import validate_profile, validate_pose_strength_model


def fatigue_compartment_step(state, target, *, fatigue_rate, recovery_rate, dt, tracking_rate=10.0, rest_multiplier=1.0):
    """Candidate 3-compartment source ODE; state order is resting/active/fatigued.

    Fractions sum to one; rates are per second. Frey-Law2012 Appendix Eq1-6
    supplies this recruitment/decay law, not a locomotion controller. This
    numerical component is used by the opt-in HumanJointModel fatigue path.
    SSP RK2 with bounded Euler substeps preserves nonnegative compartments.
    Optional Looft2018 rest augmentation applies only at target == 0 and to
    both sides of fatigued-to-resting transfer. Default 1 retains original 3CC.
    """
    if not state.is_floating_point() or state.ndim < 1 or state.shape[-1] != 3:
        raise ValueError('floating state [...,3] required')
    target = torch.as_tensor(target,device=state.device,dtype=state.dtype)
    if target.shape != state.shape[:-1]:
        raise ValueError('target must match the state batch shape')
    if (not torch.isfinite(state).all() or (state < 0).any()
            or not torch.allclose(state.sum(-1),torch.ones_like(target),atol=1e-6,rtol=0)
            or not torch.isfinite(target).all() or (target < 0).any() or (target > 1).any()):
        raise ValueError('unit-sum nonnegative state and target in [0,1] required')
    if (not all(math.isfinite(x) for x in (fatigue_rate,recovery_rate,tracking_rate,dt,rest_multiplier))
            or min(fatigue_rate,recovery_rate) < 0 or tracking_rate <= 0 or dt <= 0 or rest_multiplier < 1):
        raise ValueError('nonnegative finite fatigue/recovery, positive tracking rate/dt and rest multiplier >= 1 required')
    effective_recovery = recovery_rate*torch.where(target == 0, torch.full_like(target, rest_multiplier), torch.ones_like(target))
    count = max(1,math.ceil(dt*(tracking_rate+fatigue_rate+recovery_rate*rest_multiplier)/.9))
    h = dt/count

    def flow(value):
        resting,active,fatigued = value.unbind(-1)
        difference = target-active
        recruitment = tracking_rate*torch.where(difference > 0,
                                                 torch.minimum(difference,resting),difference)
        fatigue = fatigue_rate*active
        recovery = effective_recovery*fatigued
        return torch.stack((-recruitment+recovery,recruitment-fatigue,fatigue-recovery),-1)

    result = state
    for _ in range(count):
        first = result+h*flow(result)
        result = .5*result+.5*(first+h*flow(first))
    # Remove only floating-point mass drift; do not clip negative states.
    return result/result.sum(-1,keepdim=True)


class HumanJointModel:
    def __init__(self, profile, dof_names, device="cpu", dtype=torch.float32, *, features=(), strength_cohort='equal_sex', strength_reference_size=None, active_strength_scale=None, fatigue_regions=None, fatigue_rest_multiplier=1.0, passive_joint_parameters=None, pose_strength_model=None, passive_exponentials=None, limit_damping=None, knee_plantarflexion_coupling=None, command_lag_s=None):
        validate_profile(profile)
        # human_model_v5.3 K7 (2026-12-16): referent-command lag time constant (s); None = off (v5.2 torques). filter_command.
        if command_lag_s is not None:
            command_lag_s = float(command_lag_s)
            if not (math.isfinite(command_lag_s) and command_lag_s > 0):
                raise ValueError('command_lag_s must be a positive finite time constant in s, or None')
        self.command_lag_s = command_lag_s
        self.command_lag_stages = 2   # K7: command_lag_s is the time constant of each of two cascaded first-order stages
        self._lag_command = None      # [..., DOF] filtered referent command c_f (rad, stage 2), allocated on first use
        self._lag_stage1 = self._lag_input = self._lag_clip = None
        self._lag_fresh = None        # [..., 1] bool: next filter call starts c_f at the pre-clipped command
        self._lag_exact = None        # [..., DOF] bool: both stages equal c_sat exactly in exact arithmetic (fresh, then riding)
        self._lag_pin = None          # [..., DOF] bool, output: clipped toward a zero cap with c_f = c_sat (request exactly 0)
        self.features = frozenset(features)
        if (not math.isfinite(fatigue_rest_multiplier) or fatigue_rest_multiplier < 1
                or (fatigue_rest_multiplier != 1 and "fatigue" not in self.features)):
            raise ValueError("fatigue rest multiplier >= 1 requires fatigue when nondefault")
        self.fatigue_rest_multiplier = float(fatigue_rest_multiplier)
        if {'activation','fatigue'} <= self.features:
            raise ValueError('fatigue includes recruitment dynamics; do not combine with activation')
        if bool(fatigue_regions) != ('fatigue' in self.features):
            raise ValueError('fatigue requires an explicit nonempty fatigue_regions mapping')
        if strength_reference_size is None:
            strength_reference_size = profile.get('strength_reference_size')
        if strength_reference_size is not None:
            if ('strength' not in self.features and not profile.get('active_strength_model')) or len(strength_reference_size) != 2:
                raise ValueError('strength_reference_size requires a strength model and (mass_kg, height_m)')
            strength_reference_size = tuple(float(x) for x in strength_reference_size)
            if not all(math.isfinite(x) and x > 0 for x in strength_reference_size):
                raise ValueError('strength reference mass and height must be positive finite values')
        self.strength_reference_size = strength_reference_size
        if strength_cohort not in ('equal_sex','male','female'):
            raise ValueError('strength_cohort must be equal_sex, male, or female')
        if strength_cohort != 'equal_sex' and 'strength' not in self.features:
            raise ValueError('source cohort selection requires strength')
        self.strength_cohort = strength_cohort
        if self.features - {"strength", "activation", "passive_fit", "strength_coupling", "wrist_damping", "fatigue"}:
            raise ValueError(f"Unknown human-model candidate features: {self.features}")
        if 'strength_coupling' in self.features and 'strength' not in self.features:
            raise ValueError('strength_coupling requires strength')
        if self.features and profile["id"] in ("human_model_v2", "human_model_v3"):
            raise ValueError("v1 optional force candidates have not been calibrated on v2 axes")
        if self.features:
            self.candidate_parameters = json.loads(v1_resource("candidate_parameters.json").read_text())
        if set(dof_names) != set(profile["joints"]) or len(set(dof_names)) != len(dof_names):
            raise ValueError("Human profile requires its exact named joint set")
        self.names = list(dof_names)
        self.fatigue_regions = dict(fatigue_regions or {})
        self._fatigue = None
        self._fatigue_groups = []
        self._fatigue_mask = torch.zeros(len(self.names),device=device,dtype=torch.bool)
        if self.fatigue_regions:
            regions = self.candidate_parameters['fatigue']['regions']
            if any(name not in self.names or region not in regions for name,region in self.fatigue_regions.items()):
                raise ValueError('fatigue_regions requires known DOFs and source regions')
            for region in sorted(set(self.fatigue_regions.values())):
                indices = [self.names.index(name) for name,r in self.fatigue_regions.items() if r == region]
                self._fatigue_mask[indices] = True
                self._fatigue_groups.append((indices,regions[region]))
        self.profile_id = profile["id"]
        rows = [profile["joints"][n] for n in self.names]

        def tensor(values):
            return torch.tensor(values, device=device, dtype=dtype)

        # Anderson source rows are young male then young female. This selects
        # source curves only: body mass/inertia and other joint data do not change.
        self.strength_cohort_weights = tensor({'equal_sex':[.5,.5], 'male':[1.,0.], 'female':[0.,1.]}[strength_cohort])
        self.lower = tensor([r["rom_deg"][0] for r in rows]) * math.pi / 180
        self.upper = tensor([r["rom_deg"][1] for r in rows]) * math.pi / 180
        self.negative = tensor([r["active_nm"][0] for r in rows])
        self.positive = tensor([r["active_nm"][1] for r in rows])
        self.active_strength_scale = torch.ones((len(self.names),2),device=device,dtype=dtype)
        for name, values in (active_strength_scale or {}).items():
            if name not in self.names or len(values)!=2 or not all(math.isfinite(v) and v>=0 for v in values):
                raise ValueError('active_strength_scale requires known DOFs and finite nonnegative [negative, positive] factors')
            self.active_strength_scale[self.names.index(name)] = tensor(values)
        self.negative *= self.active_strength_scale[:,0]
        self.positive *= self.active_strength_scale[:,1]
        self.rest = tensor([r["rest_deg"] for r in rows]) * math.pi / 180
        self.k_negative = tensor([r["stiffness_nm_per_rad"][0] for r in rows])
        self.k_positive = tensor([r["stiffness_nm_per_rad"][1] for r in rows])
        self.damping = tensor([r["damping_nms_per_rad"] for r in rows])
        # human_model_v5.4 K10 (2026-12-17): short-range damper (short_range_torque). Profile joint fields
        # short_range_damping_nms_per_rad / short_range_window_deg; absent = 0 = element absent (v5.0-v5.3: zeros, unused).
        # has_short_range is a Python bool fixed here: with it False no force path touches the element (v5.3 bit for bit).
        self.short_range_b = tensor([float(r.get("short_range_damping_nms_per_rad", 0.0)) for r in rows])
        self.short_range_zmax = tensor([math.radians(float(r.get("short_range_window_deg", 0.0))) for r in rows])
        self.has_short_range = any(float(r.get("short_range_damping_nms_per_rad", 0.0)) > 0 for r in rows)
        self._sr_z = None             # [..., DOF] bristle displacement z (rad), allocated on first use (static buffer)
        # human_model_v4.2 (proposal 12-08): one-sided limit damping, active only past theta0 on `side` of the axis
        # (knee hyperextension stop). Gate ramps 0 -> 1 over ramp_deg; dissipative, capped like damping. The switch
        # is a Python bool fixed here, so the force path (also CUDA-graph captured) has no tensor -> host sync.
        self.limit_damping_b = torch.zeros(len(self.names), device=device, dtype=dtype)
        self.limit_damping_q0 = torch.zeros(len(self.names), device=device, dtype=dtype)
        self.limit_damping_sign = torch.zeros(len(self.names), device=device, dtype=dtype)
        self.limit_damping_ramp = torch.ones(len(self.names), device=device, dtype=dtype)
        self.has_limit_damping = False
        for name, row in (limit_damping or {}).items():
            if name not in self.names or set(row) != {'theta0_deg', 'side', 'damping_nms_per_rad', 'ramp_deg'} or row['side'] not in ('lower', 'upper'):
                raise ValueError('limit_damping requires {theta0_deg, side, damping_nms_per_rad, ramp_deg} per known DOF')
            if not (math.isfinite(row['damping_nms_per_rad']) and row['damping_nms_per_rad'] >= 0 and row['ramp_deg'] > 0):
                raise ValueError('limit_damping must be finite, nonnegative, ramp > 0')
            i = self.names.index(name)
            self.limit_damping_b[i] = row['damping_nms_per_rad']
            self.limit_damping_q0[i] = math.radians(row['theta0_deg'])
            self.limit_damping_sign[i] = -1.0 if row['side'] == 'lower' else 1.0
            self.limit_damping_ramp[i] = math.radians(row['ramp_deg'])
            self.has_limit_damping = self.has_limit_damping or row['damping_nms_per_rad'] > 0
        # Explicit, checkpoint-serialized candidates. Reuse the conservative
        # spring, dissipative damper, energy audit and backend force budget.
        # No candidate file or environment-dependent coefficients are loaded.
        for name, row in (passive_joint_parameters or {}).items():
            if name not in self.names or set(row) != {'stiffness_nm_per_rad', 'damping_nms_per_rad'}:
                raise ValueError('passive_joint_parameters requires named stiffness/damping pairs')
            stiffness = row['stiffness_nm_per_rad']
            damping = row['damping_nms_per_rad']
            if (len(stiffness) != 2 or not all(math.isfinite(v) and v >= 0 for v in (*stiffness, damping))):
                raise ValueError('passive stiffness/damping must be finite and nonnegative')
            i = self.names.index(name)
            self.k_negative[i], self.k_positive[i] = stiffness
            self.damping[i] = damping
        if 'wrist_damping' in self.features:
            wrist = self.candidate_parameters['wrist_damping']
            # VI is a slope versus cycles/s. A velocity damper's quadrature
            # torque/angle amplitude is B * 2*pi*f, hence B = VI/(2*pi).
            slope = .5 * (wrist['reported_vi_female'] + wrist['reported_vi_male'])
            for name in wrist['joint_names']:
                self.damping[self.names.index(name)] = slope / (2 * math.pi)
        # human_model_v3.3 (2026-11-02): an explicit, checkpoint-serialized exponential set replaces the profile's.
        components = (passive_exponentials if passive_exponentials is not None else
                      self.candidate_parameters["passive_fit"]["passive_exponentials"]
                      if "passive_fit" in self.features else profile["passive_exponentials"])
        self.passive_component_names = [c['name'] for c in components]
        self.a = tensor([[c["coeff_per_rad"].get(n, 0) for n in self.names] for c in components])
        self.offset = tensor([c["offset"] for c in components])
        self.energy_scale = tensor([c["energy_scale_j"] for c in components])
        numerical = profile["numerics"]
        # Tangent continuation of each convex energy keeps extrapolated forces
        # bounded WITHOUT clipping coupled joint torques independently.
        self.exp_cap = numerical["exponential_force_cap_nm"]
        # human_model_v5.1 candidate (2026-12-12, J3): optional per-component exponent ceiling "exp_argument_max". Past it the
        # component energy continues along its tangent (constant torque), like the global force cap. Components without
        # the key keep the global ceiling; when no component has it the force path below is the unchanged v5.0 code.
        ceilings = [c.get("exp_argument_max") for c in components]
        self.has_component_ceiling = any(t is not None for t in ceilings)
        if self.has_component_ceiling:
            if not all(t is None or math.isfinite(t) for t in ceilings):
                raise ValueError("exp_argument_max must be finite")
            self.z_max = tensor([math.log(self.exp_cap) if t is None else min(float(t), math.log(self.exp_cap))
                                 for t in ceilings])
        self.spring_cap = numerical["linear_spring_force_cap_nm"]
        self.damping_cap = numerical["damping_force_cap_nm"]
        # For this parameterization energy_scale * primary beta == 1.
        component_bound = self.exp_cap * self.energy_scale[:, None] * self.a.abs()
        self.backend_limit = torch.maximum(self.negative, self.positive) + component_bound.sum(0)
        self.backend_limit += (self.k_negative + self.k_positive > 0) * self.spring_cap
        self.backend_limit += (self.damping > 0) * self.damping_cap
        self.backend_limit += (self.limit_damping_b > 0) * self.damping_cap
        self.backend_limit += (self.short_range_b > 0) * self.damping_cap     # K10: clipped at damping_cap on its own
        # Engines need a positive motor ceiling even for near-locked passive axes.
        self.backend_limit = self.backend_limit.clamp_min(0.01)
        self._activation = None
        self._strength_rows = []
        self._pose_strength_rows = []
        if self.features:
            params = self.candidate_parameters
            self.activation_rise_s = params["activation"]["rise_s"]
            self.activation_fall_s = params["activation"]["fall_s"]
        strength = profile.get("active_strength_model")
        if "strength" in self.features:
            strength = self.candidate_parameters["strength"]
        if strength is not None:
            scales = tensor([r["mass_kg"] * r["height_m"] * strength["gravity_m_s2"] for r in strength["cohorts"]])
            if self.strength_reference_size is not None:
                mass,height = self.strength_reference_size
                scales.fill_(mass*height*strength['gravity_m_s2'])
            for row in strength["directions"].values():
                coefficients = tensor(row["coefficients"])
                coefficients[:, 0] *= scales
                for side in ("L", "R"):
                    i = self.names.index(f"{side}_{row['joint']}")
                    self._strength_rows.append((i, row, coefficients))
                    # The concentric rational function <= 1 for these data.
                    bound = (self.strength_cohort_weights * coefficients[:, 0] * (1 + coefficients[:, 5] * row["eccentric_limit_rad_s"])).sum()
                    bound *= self.active_strength_scale[i, int(row['sign']>0)]
                    if 'strength_coupling' in self.features and row['joint']=='Ankle_y' and row['sign']>0:
                        coupling=params['strength_coupling']
                        bound*=math.exp(-coupling['beta_per_rad']*(coupling['knee_domain_rad'][0]-coupling['reference_knee_rad']))
                    previous = torch.maximum(self.negative[i], self.positive[i])
                    self.backend_limit[i] += (bound - previous).clamp_min(0)
        pose_strength = pose_strength_model if pose_strength_model is not None else profile.get("pose_strength_model")
        if pose_strength is not None:
            validate_pose_strength_model(pose_strength, profile)
            for row in pose_strength["curves"]:
                joint = self.names.index(row["joint"])
                conditioning = [self.names.index(name) for name in row["conditioning_joints"]]
                weights = tensor(row["conditioning_weights"])
                angles = tensor(row["angles_rad"])
                torques = tensor(row["torques_nm"])
                direction = int(row["direction"] == "positive")
                torques = torques * self.active_strength_scale[joint, direction]
                self._pose_strength_rows.append((joint, conditioning, weights, direction, angles, torques))
                (self.positive if direction else self.negative)[joint] = torques.max()
                self.backend_limit[joint] = torch.maximum(self.backend_limit[joint], torques.max())
        # human_model_v5.1 candidate (2026-12-12, J1): knee-dependent plantarflexion cap without the v1 'features'
        # path (features switch the strength model and disable the implicit-PD / CUDA-graph force paths).
        # PF cap x exp(-beta (knee - reference)), knee held inside knee_domain_rad. None = off (v5.0 behaviour).
        self.kpf_coupling = None
        if knee_plantarflexion_coupling is not None:
            c = dict(knee_plantarflexion_coupling)
            if (set(c) - {"source", "note"}) != {"beta_per_rad", "reference_knee_rad", "knee_domain_rad"} \
                    or not (math.isfinite(c["beta_per_rad"]) and c["beta_per_rad"] >= 0) or len(c["knee_domain_rad"]) != 2:
                raise ValueError("knee_plantarflexion_coupling needs beta_per_rad >= 0, reference_knee_rad, knee_domain_rad")
            if 'strength_coupling' in self.features:
                raise ValueError("knee_plantarflexion_coupling and the strength_coupling feature are exclusive")
            self.kpf_coupling = c
            gain = math.exp(-c["beta_per_rad"] * (c["knee_domain_rad"][0] - c["reference_knee_rad"]))
            for side in ("L", "R"):
                i = self.names.index(f"{side}_Ankle_y")
                bound = torch.maximum(self.positive[i], self.negative[i]).clone()
                for j, row, coefficients in self._strength_rows:
                    if j == i and row["sign"] > 0:
                        bound = torch.maximum(bound, (self.strength_cohort_weights * coefficients[:, 0] * (
                            1 + coefficients[:, 5] * row["eccentric_limit_rad_s"])).sum() * self.active_strength_scale[i, 1])
                self.backend_limit[i] += (bound * gain - bound).clamp_min(0)
        self._packed_strength = None
        self.see = None   # human_model_v4.0 ankle series elastic element, set by integration.prepare_simulator

    def _pack_strength_rows(self):
        """Stack the per-row strength tables once so strength_caps runs as a few batched ops.

        Same formulas and coefficients as strength_caps_reference; rows keep their
        write order (curve rows, then pose rows; a later row for the same joint and
        direction wins) and every row's extrapolation flag is still OR-ed in.
        """
        def last_writer(keys):
            seen, keep = set(), [False] * len(keys)
            for n in range(len(keys) - 1, -1, -1):
                if keys[n] not in seen:
                    seen.add(keys[n]); keep[n] = True
            return keep
        device, dtype = self.negative.device, self.negative.dtype
        pack = {}
        if self._strength_rows:
            rows = self._strength_rows
            f = lambda values: torch.tensor(values, device=device, dtype=dtype)
            direction = [int(r["sign"] > 0) for _, r, _ in rows]
            pack["curve"] = dict(
                index=torch.tensor([i for i, _, _ in rows], device=device),
                direction=torch.tensor(direction, device=device, dtype=torch.bool),
                clinical=f([r["clinical_angle_sign"] for _, r, _ in rows]),
                sign=f([r["sign"] for _, r, _ in rows]),
                lo=f([r["angle_domain_rad"][0] for _, r, _ in rows]),
                hi=f([r["angle_domain_rad"][1] for _, r, _ in rows]),
                vmin=f([-r["eccentric_limit_rad_s"] for _, r, _ in rows]),
                vmax=f([r["concentric_limit_rad_s"] for _, r, _ in rows]),
                coefficients=torch.stack([c for _, _, c in rows]).to(device=device, dtype=dtype),
                scale=torch.stack([self.active_strength_scale[i, d] for (i, _, _), d in zip(rows, direction)]),
                keep=torch.tensor(last_writer([(i, d) for (i, _, _), d in zip(rows, direction)]), device=device))
        if self._pose_strength_rows:
            rows = self._pose_strength_rows
            width = max(len(r[1]) for r in rows)
            length = max(len(r[4]) for r in rows)
            index = torch.zeros(len(rows), width, dtype=torch.long, device=device)
            weights = torch.zeros(len(rows), width, device=device, dtype=dtype)
            angles = torch.full((len(rows), length), float("inf"), device=device, dtype=dtype)
            torques = torch.zeros(len(rows), length, device=device, dtype=dtype)
            count = torch.tensor([len(r[4]) for r in rows], device=device)
            for n, (_, conditioning, w, _, a, t) in enumerate(rows):
                index[n, :len(conditioning)] = torch.tensor(conditioning, device=device)
                weights[n, :len(conditioning)] = w
                angles[n, :len(a)] = a
                torques[n, :len(t)] = t
                torques[n, len(t):] = t[-1]
            pack["pose"] = dict(
                joint=torch.tensor([r[0] for r in rows], device=device),
                direction=torch.tensor([bool(r[3]) for r in rows], device=device),
                index=index, weights=weights, angles=angles, torques=torques, count=count,
                first=angles[:, 0].clone(), last=angles.gather(1, (count - 1)[:, None])[:, 0],
                keep=torch.tensor(last_writer([(r[0], r[3]) for r in rows]), device=device))
        for group in pack.values():
            joint = group["index"] if "joint" not in group else group["joint"]
            keep, direction = group["keep"].tolist(), group["direction"].tolist()
            for name, positive_side in (("positive", True), ("negative", False)):
                rows = [n for n, (k, d) in enumerate(zip(keep, direction)) if k and d == positive_side]
                group[f"{name}_rows"] = torch.tensor(rows, dtype=torch.long, device=device)
                group[f"{name}_joints"] = joint[group[f"{name}_rows"]]
            group["flag_slot"] = (joint * 2 + group["direction"].long())
        self._packed_strength = pack
        return pack

    @staticmethod
    def _write_rows(negative, positive, outside, group, joint, value, flag, directional_domain):
        """Last-writer assignment of row values; OR of every row's flag.

        Target rows and joints are integer indices fixed at pack time, so no
        boolean-mask indexing or host synchronization happens per substep.
        """
        for caps, name in ((positive, "positive"), (negative, "negative")):
            if group[f"{name}_rows"].numel():
                caps[..., group[f"{name}_joints"]] = value[..., group[f"{name}_rows"]]
        if directional_domain:
            flat = outside.view(*outside.shape[:-2], -1)
            counts = torch.zeros_like(flat, dtype=value.dtype)
            counts.index_add_(-1, group["flag_slot"], flag.to(value.dtype))
            flat |= counts > 0
        else:
            counts = torch.zeros_like(outside, dtype=value.dtype)
            counts.index_add_(-1, joint, flag.to(value.dtype))
            outside |= counts > 0

    def strength_caps(self, q, qd, *, directional_domain=False):
        """Caps and extrapolation flags for enabled candidates; stateless.

        Batched over joints (one op per stage instead of a Python loop over rows).
        Equal to strength_caps_reference; see tests/test_human_model_strength_caps_vectorized.py.
        """
        pack = self._packed_strength if self._packed_strength is not None else self._pack_strength_rows()
        negative = self.negative.expand_as(q).clone()
        positive = self.positive.expand_as(q).clone()
        outside = (torch.zeros((*q.shape, 2), device=q.device, dtype=torch.bool)
                   if directional_domain else torch.zeros_like(q, dtype=torch.bool))
        if "curve" in pack:
            p = pack["curve"]
            angle = q[..., p["index"]] * p["clinical"]
            velocity = qd[..., p["index"]] * p["sign"]  # positive mechanical work = concentric
            flag = (angle < p["lo"]) | (angle > p["hi"]) | (velocity < p["vmin"]) | (velocity > p["vmax"])
            angle = torch.maximum(torch.minimum(angle, p["hi"]), p["lo"]).unsqueeze(-1)
            velocity = torch.maximum(torch.minimum(velocity, p["vmax"]), p["vmin"]).unsqueeze(-1)
            c = p["coefficients"]
            speed = velocity.abs()
            numerator = 2*c[..., 3]*c[..., 4] + speed*(c[..., 4] - 3*c[..., 3])
            denominator = 2*c[..., 3]*c[..., 4] + speed*(2*c[..., 4] - 4*c[..., 3])
            magnitude = c[..., 0] * torch.cos(c[..., 1]*(angle - c[..., 2])).clamp_min(0)
            magnitude *= (numerator / denominator).clamp_min(0)
            magnitude *= 1 + c[..., 5] * (-velocity).clamp_min(0)
            value = (magnitude * self.strength_cohort_weights).sum(-1) * p["scale"]
            self._write_rows(negative, positive, outside, p, p["index"], value, flag, directional_domain)
        if "pose" in pack:
            p = pack["pose"]
            value = (q[..., p["index"]] * p["weights"]).sum(-1)
            flag = (value < p["first"]) | (value > p["last"])
            clamped = torch.maximum(torch.minimum(value, p["last"]), p["first"])
            rows = clamped.shape[-1]
            flat = clamped.reshape(-1, rows).T.contiguous()
            upper = torch.searchsorted(p["angles"], flat, right=True)
            upper = torch.minimum(upper, (p["count"] - 1)[:, None]).clamp_min(1)
            lower = upper - 1
            angle0, angle1 = p["angles"].gather(1, lower), p["angles"].gather(1, upper)
            torque0, torque1 = p["torques"].gather(1, lower), p["torques"].gather(1, upper)
            magnitude = torque0 + (torque1 - torque0) * (flat - angle0) / (angle1 - angle0)
            magnitude = magnitude.T.reshape(clamped.shape)
            self._write_rows(negative, positive, outside, p, p["joint"], magnitude, flag, directional_domain)
        return self._strength_coupling(q, qd, negative, positive, outside, directional_domain)

    def strength_caps_reference(self, q, qd, *, directional_domain=False):
        """Original per-row loop; kept as the equivalence reference for strength_caps.

        Optional flags have shape [..., DOF, 2] in negative/positive torque
        order. Default flags retain the conservative OR across directions.
        A false flag does not establish biological coverage of omitted features.
        """
        negative = self.negative.expand_as(q).clone()
        positive = self.positive.expand_as(q).clone()
        outside = (torch.zeros((*q.shape, 2), device=q.device, dtype=torch.bool)
                   if directional_domain else torch.zeros_like(q, dtype=torch.bool))
        for i, row, c in self._strength_rows:
            angle = q[..., i] * row["clinical_angle_sign"]
            velocity = qd[..., i] * row["sign"]  # positive mechanical work = concentric
            lo, hi = row["angle_domain_rad"]
            vmin, vmax = -row["eccentric_limit_rad_s"], row["concentric_limit_rad_s"]
            flag = (angle < lo) | (angle > hi) | (velocity < vmin) | (velocity > vmax)
            if directional_domain:
                outside[..., i, int(row['sign'] > 0)] |= flag
            else:
                outside[..., i] |= flag
            angle = angle.clamp(lo, hi).unsqueeze(-1)
            velocity = velocity.clamp(vmin, vmax).unsqueeze(-1)
            speed = velocity.abs()
            numerator = 2*c[:, 3]*c[:, 4] + speed*(c[:, 4] - 3*c[:, 3])
            denominator = 2*c[:, 3]*c[:, 4] + speed*(2*c[:, 4] - 4*c[:, 3])
            magnitude = c[:, 0] * torch.cos(c[:, 1]*(angle - c[:, 2])).clamp_min(0)
            magnitude *= (numerator / denominator).clamp_min(0)
            magnitude *= 1 + c[:, 5] * (-velocity).clamp_min(0)
            target = positive if row["sign"] > 0 else negative
            target[..., i] = (magnitude * self.strength_cohort_weights).sum(-1) * self.active_strength_scale[i,int(row['sign']>0)]
        for i, conditioning, weights, direction, angles, torques in self._pose_strength_rows:
            value = (q[..., conditioning] * weights).sum(-1)
            flag = (value < angles[0]) | (value > angles[-1])
            clamped = value.clamp(angles[0], angles[-1])
            upper_index = torch.searchsorted(angles, clamped.contiguous(), right=True).clamp(1, len(angles) - 1)
            lower_index = upper_index - 1
            angle0 = angles[lower_index]
            angle1 = angles[upper_index]
            torque0 = torques[lower_index]
            torque1 = torques[upper_index]
            magnitude = torque0 + (torque1 - torque0) * (clamped - angle0) / (angle1 - angle0)
            target = positive if direction else negative
            target[..., i] = magnitude
            if directional_domain:
                outside[..., i, direction] |= flag
            else:
                outside[..., i] |= flag
        return self._strength_coupling(q, qd, negative, positive, outside, directional_domain)

    def _strength_coupling(self, q, qd, negative, positive, outside, directional_domain):
        if 'strength_coupling' in self.features:
            coupling=self.candidate_parameters['strength_coupling']
            lo,hi=coupling['knee_domain_rad']
            for side in ('L','R'):
                knee=self.names.index(f'{side}_Knee_y');ankle=self.names.index(f'{side}_Ankle_y')
                angle=q[...,knee]
                positive[...,ankle]*=torch.exp(-coupling['beta_per_rad']*(angle.clamp(lo,hi)-coupling['reference_knee_rad']))
                # Identified only at isometric conditions; dynamic separability
                # is an explicit candidate assumption, not measured validation.
                flag=(angle<lo)|(angle>hi)|(qd[...,ankle].abs()>1e-6)|(qd[...,knee].abs()>1e-6)
                if directional_domain:
                    outside[...,ankle,1] |= flag  # Only plantarflexion uses this coupling.
                else:
                    outside[...,ankle] |= flag
        elif self.kpf_coupling is not None:
            c = self.kpf_coupling
            lo, hi = c["knee_domain_rad"]
            for side in ('L', 'R'):
                knee = self.names.index(f'{side}_Knee_y'); ankle = self.names.index(f'{side}_Ankle_y')
                angle = q[..., knee]
                positive[..., ankle] = positive[..., ankle] * torch.exp(
                    -c["beta_per_rad"] * (angle.clamp(lo, hi) - c["reference_knee_rad"]))
                flag = (angle < lo) | (angle > hi)       # knee outside the measured range (factor held at the edge)
                if directional_domain:
                    outside[..., ankle, 1] |= flag
                else:
                    outside[..., ankle] |= flag
        return negative, positive, outside

    def reset(self, env_ids=None):
        """Clear candidate activation at episode boundaries, including partial reset."""
        if getattr(self, "see", None) is not None:
            self.see.reset(env_ids)
        if getattr(self, "_lag_fresh", None) is not None:      # K7: c_f restarts at the first command after the reset
            if env_ids is None:
                self._lag_fresh.fill_(True)
            else:
                self._lag_fresh[env_ids] = True
        if getattr(self, "_sr_z", None) is not None:          # K10: the bristle restarts at z = 0 (in place: graph buffer)
            if env_ids is None:
                self._sr_z.zero_()
            else:
                self._sr_z[env_ids] = 0
        if self._activation is not None:
            if env_ids is None:
                self._activation.zero_()
            else:
                self._activation[env_ids] = 0
        if self._fatigue is not None:
            if env_ids is None:
                self._fatigue.zero_()
                self._fatigue[...,0] = 1
            else:
                self._fatigue[env_ids] = 0
                self._fatigue[env_ids,...,0] = 1

    def pd_reference(self, q, command):
        """Angle the PD law acts on, for the K7 pre-clip: q, with the SEE (ankle) columns replaced by the engaged CE angle
        (series_elastic.pd_reference_angle). Pass the result as filter_command's q on SEE models."""
        return q if self.see is None else self.see.pd_reference_angle(q, command)

    def pd_reference_velocity(self, qd):
        """Velocity of pd_reference: qd, with the SEE columns at the engaged CE velocity (series_elastic.cap_velocity)."""
        return qd if self.see is None else self.see.cap_velocity(qd)

    def _lag_alloc(self, command, q=None):
        """K7 filter state: stage 1, stage 2 (= c_f, the drive target), last input c_sat and its clip direction, fresh flag."""
        if self._lag_command is None or self._lag_command.shape != command.shape:
            self._lag_stage1 = command.detach().clone()
            self._lag_command = command.detach().clone()
            self._lag_input = command.detach().clone()
            self._lag_clip = torch.zeros_like(command)
            self._lag_fresh = torch.ones((*command.shape[:-1], 1), device=command.device, dtype=torch.bool)
            self._lag_exact = torch.zeros_like(command, dtype=torch.bool)
            self._lag_pin = torch.zeros_like(command, dtype=torch.bool)

    def _lag_state(self):
        return (self._lag_stage1, self._lag_command, self._lag_input, self._lag_clip, self._lag_fresh, self._lag_exact, self._lag_pin)

    def filter_command(self, command, q, qd, kp, kd, negative, positive, dt):
        """human_model_v5.3 K7 referent-command lag: one physics substep of the filtered PD target (rad).

        Pre-clip (target that just saturates the drive): raw = kp (command - q) - kd qd;
            c_sat = command                                             where -negative <= raw <= positive (or kp == 0),
            c_sat = q + (clip(raw, -negative, positive) + kd qd) / kp   where raw is clipped (kp (c_sat - q) - kd qd = cap).
        Two identical first-order stages with time constant T = command_lag_s (command_lag_stages = 2, critically damped;
        exact zero-order-hold update), stage 2 = c_f = the returned drive target. Step response from rest:
        cap (1 - (1 + t/T) e^(-t/T)), peak slope cap / (e T) at t = T.
        Saturation: on a substep clipped in the same direction as the previous one, both stages first move by the change of
        c_sat (which then depends only on q, qd and the cap), so the filter acts on the remaining deficit only: on non-SEE
        joints a converged saturated drive stays exactly at the cap whatever the joint motion or cap change (no kp T qd
        deficit, no sign flip). On SEE (ankle) columns the pre-clip is taken at the CE reference with the previous substep's
        tendon stretch and K9 applies its own cap, so the tendon torque can stay below the cap (review 2026-12-17: up to
        ~19.7 N m after a -8 rad/s velocity step);
        unsaturated, the lag acts on the command only and kp / kd act at once about c_f. States never jump (torque continuous
        across the boundary) and never hold more than the saturating target (no wind-up on a reversal).
        State per environment and DOF; after construction or reset(env_ids) both stages start at c_sat of the first command
        (no transient from the previous episode). command_lag_s None: command returned unchanged, no state touched (v5.2).
        q / qd: the angle / velocity the PD law acts on: joint, except SEE columns (pd_reference / pd_reference_velocity),
        else the tendon stretch would hold the ankle below its cap. dt: physics substep (s, Python float). In place, so it runs
        inside the captured CUDA graph (static state buffers). The pre-clip uses only kp, kd and the caps: the VIC feed-forward,
        beta-prior gaps (kgap / bgap) and the joint reflex are ignored, and lag combined with any of them is untested.
        Drive-limit side (2026-12-17): _lag_pin marks DOFs clipped toward a cap that is 0 while c_f = c_sat holds exactly in
        exact arithmetic (fresh start, then every step riding the same clip direction): there the filtered request is exactly
        0 and its computed sign is rounding, so the implicit paths take the clip direction (held limit 0) instead. Not
        pinned: a saturation toward a zero cap entered from a running filter (the request then approaches 0 from the
        opposite side; known limitation, test_k7_zero_cap_from_running_filter_characterization). On SEE columns the pin
        has no effect (their drive limit is 0)."""
        if self.command_lag_s is None:
            return command
        kp, kd = kp.expand_as(command), kd.expand_as(command)
        self._lag_alloc(command)
        raw = kp * (command - q) - kd * qd
        active = kp > 0
        direction = torch.where(active & (raw > positive), torch.ones_like(raw),
                                torch.where(active & (raw < -negative), -torch.ones_like(raw), torch.zeros_like(raw)))
        clipped = direction != 0
        drive = torch.maximum(torch.minimum(raw, positive), -negative)
        c_sat = torch.where(clipped, q + (drive + kd * qd) / kp.clamp_min(torch.finfo(command.dtype).tiny), command)
        fresh = self._lag_fresh
        riding = clipped & (direction == self._lag_clip)
        ride = torch.where(riding, c_sat - self._lag_input, torch.zeros_like(c_sat))
        exact = fresh | (self._lag_exact & riding)        # riding keeps both stage deficits; fresh sets them to 0
        self._lag_pin.copy_(exact & clipped & (torch.where(direction > 0, positive, negative) <= 0))
        self._lag_exact.copy_(exact)
        s1 = torch.where(fresh, c_sat, self._lag_stage1 + ride)
        s2 = torch.where(fresh, c_sat, self._lag_command + ride)
        x = float(dt) / self.command_lag_s                                # Python floats: no host sync in graph capture
        decay = math.exp(-x)
        self._lag_command.copy_(c_sat + (s2 - c_sat) * decay + (s1 - c_sat) * (x * decay))
        self._lag_stage1.copy_(c_sat + (s1 - c_sat) * decay)
        self._lag_input.copy_(c_sat)
        self._lag_clip.copy_(direction)
        fresh.fill_(False)
        return self._lag_command

    def limit_active(self, requested):
        return torch.maximum(torch.minimum(requested, self.positive), -self.negative)

    def elastic_torque(self, q):
        z = q @ self.a.T + self.offset
        if self.has_component_ceiling:
            f = torch.exp(torch.minimum(z, self.z_max))
        else:
            f = torch.exp(z.clamp(max=math.log(self.exp_cap)))
        coupled = -(f * self.energy_scale) @ self.a
        displacement = q - self.rest
        k = torch.where(displacement < 0, self.k_negative, self.k_positive)
        spring = (k * displacement).clamp(-self.spring_cap, self.spring_cap)
        return coupled - spring

    def limit_damping_coeff(self, q):
        """One-sided limit damping coefficient [..., DOF] (N m s/rad): gate(q) * B; zeros when not configured."""
        gate = (self.limit_damping_sign * (q - self.limit_damping_q0) / self.limit_damping_ramp).clamp(0.0, 1.0)
        return gate * self.limit_damping_b

    def damping_torque(self, qd, q=None):
        # Saturation preserves dissipation: tau_d * qd <= 0 for every axis.
        out = -(self.damping * qd).clamp(-self.damping_cap, self.damping_cap)
        if q is not None and self.has_limit_damping:          # Python bool: no host sync inside graph capture
            out = out - (self.limit_damping_coeff(q) * qd).clamp(-self.damping_cap, self.damping_cap)
        return out

    @property
    def short_range_z(self):
        """K10 state z [..., DOF] (rad), None before the first substep."""
        return self._sr_z

    def _sr_alloc(self, like):
        if self._sr_z is None or self._sr_z.shape != like.shape:
            self._sr_z = torch.zeros_like(like)

    def short_range_torque(self, qd, dt):
        """human_model_v5.4 K10 short-range damper: one physics substep (in place on the state, so it runs inside the captured
        CUDA graph). Per DOF, qd in the model's own (common) DOF order and sign, dt the substep (s, Python float):
            z_trial = z + qd dt;  z_new = clip(z_trial, -z_max, +z_max);  tau_sr = -b_short (z_new - z) / dt;  z = z_new
        tau_sr opposes the motion while the bristle follows (inside the window tau_sr = -b_short qd), 0 while it slides at +-z_max;
        on a reversal it acts again over 2 z_max of travel. |tau_sr| <= b_short |qd| and tau_sr qd <= 0 (dissipative). z = 0 at
        allocation and after reset(env_ids). tau_sr is clipped at numerics damping_force_cap_nm on its own (decision 2026-12-17,
        backend_limit accounts for it): the viscous and limit-damping terms keep their own clip unchanged. Equal number for number
        (float64) to the reference class SRD (human-plant-v2 output/261217/e01 scripts/knee_short_range_damper_proto.py) while
        b_short |z_new - z| / dt <= damping_force_cap_nm (|qd| <= 20.7 rad/s at the knee). Only the simulator substep paths call
        it (_apply_implicit, _graph_body_implicit, apply / _graph_body through _torque_components(short_range=True)); torques()
        stays stateless."""
        self._sr_alloc(qd)
        z = self._sr_z
        z_new = torch.maximum(torch.minimum(z + qd * dt, self.short_range_zmax), -self.short_range_zmax)
        tau = -self.short_range_b * ((z_new - z) / dt)
        z.copy_(z_new)
        return tau.clamp(-self.damping_cap, self.damping_cap)

    def _damping_substep(self, qd, q, dt):
        """Joint damping torque of one simulator substep: damping_torque (v5.3, unchanged) + K10 tau_sr when configured."""
        damping = self.damping_torque(qd, q)
        if self.has_short_range:                               # Python bool: off = no extra op (v5.3 bit for bit)
            damping = damping + self.short_range_torque(qd, dt)
        return damping

    def passive_torque(self, q, qd):
        return self.elastic_torque(q) + self.damping_torque(qd, q)

    def passive_guard_flags(self, q, qd):
        """Report force-affecting numerical guard use; not anatomical validity.

        Call for an assay/recorder as needed; no extra work in the force loop.
        Exponential flags are per coupled energy component, others per DOF.
        """
        if q.shape != qd.shape or q.shape[-1] != len(self.names):
            raise ValueError('q and qd must share [..., dof] shape')
        displacement=q-self.rest
        k=torch.where(displacement<0,self.k_negative,self.k_positive)
        return {
            'exponential':((q@self.a.T+self.offset)>=(self.z_max if self.has_component_ceiling else math.log(self.exp_cap)))&(self.energy_scale>0),
            'spring':(k*displacement).abs()>=self.spring_cap,
            'damping':(self.damping*qd).abs()>=self.damping_cap,
            'limit_damping':(self.limit_damping_coeff(q)*qd).abs()>=self.damping_cap,
        }

    def passive_impedance(self, q, qd):
        """Local tissue tangent: delta_tau = -K @ delta_q - B * delta_qd.

        K includes off-diagonal coupling; B is diagonal. Neither includes engine
        limit/contact reactions, controller PD gains, or active co-contraction.
        At piecewise-law corners the returned branch derivative is diagnostic
        only: differentiable is false. This is a model prediction, not a measured
        human impedance or evidence that unimplemented resistance is zero.
        """
        if q.shape != qd.shape or q.shape[-1] != len(self.names):
            raise ValueError('q and qd must share [..., dof] shape')
        z = q @ self.a.T + self.offset
        if self.has_component_ceiling:
            threshold = self.z_max
            weight = self.energy_scale * torch.exp(torch.minimum(z, threshold)) * (z < threshold)
        else:
            threshold = math.log(self.exp_cap)
            weight = self.energy_scale * torch.exp(z.clamp(max=threshold)) * (z < threshold)
        stiffness = torch.einsum('...c,ci,cj->...ij', weight, self.a, self.a)
        displacement = q - self.rest
        k = torch.where(displacement < 0, self.k_negative, self.k_positive)
        spring_load = k * displacement
        stiffness = stiffness + torch.diag_embed(k * (spring_load.abs() < self.spring_cap))
        damping_load = self.damping * qd
        damping = self.damping.expand_as(qd) * (damping_load.abs() < self.damping_cap)
        if self.has_limit_damping:
            limit_b = self.limit_damping_coeff(q)
            damping = damping + limit_b * ((limit_b * qd).abs() < self.damping_cap)
        tolerance = 32 * torch.finfo(q.dtype).eps
        if self.has_component_ceiling:
            corners = ((z - threshold).abs() <= tolerance * (1 + threshold.abs())).any(-1)
        else:
            corners = ((z - threshold).abs() <= tolerance * (1 + abs(threshold))).any(-1)
        corners |= ((displacement.abs() <= tolerance) & (self.k_negative != self.k_positive)).any(-1)
        corners |= ((spring_load.abs() - self.spring_cap).abs() <= tolerance * (1 + self.spring_cap)).any(-1)
        corners |= ((damping_load.abs() - self.damping_cap).abs() <= tolerance * (1 + self.damping_cap)).any(-1)
        return {'stiffness_nm_per_rad': stiffness, 'damping_nms_per_rad': damping,
                'differentiable': ~corners}

    def potential_energy(self, q):
        """Analytic energy for auditing passivity, including extrapolation guards."""
        z = q @ self.a.T + self.offset
        if self.has_component_ceiling:
            e = torch.exp(torch.minimum(z, self.z_max)) + torch.exp(self.z_max) * (z - self.z_max).clamp_min(0)
        else:
            threshold = math.log(self.exp_cap)
            e = torch.exp(z.clamp(max=threshold)) + self.exp_cap * (z - threshold).clamp_min(0)
        displacement = q - self.rest
        k = torch.where(displacement < 0, self.k_negative, self.k_positive)
        transition = self.spring_cap / k.clamp_min(torch.finfo(q.dtype).eps)
        absolute = displacement.abs()
        limited = torch.minimum(absolute, transition)
        spring_e = 0.5 * k * limited.square() + self.spring_cap * (absolute - transition).clamp_min(0)
        return (e * self.energy_scale).sum(-1) + spring_e.sum(-1)

    def torques(self, requested, q, qd, *, dt=None, coactivation=None):
        """Return total, active and passive separately; strength caps active only.

        Optional coactivation [..., DOF] in [0,1] recruits an equal opposing
        torque from the remaining directional capacity. It requires activation
        or a mapped fatigue axis. With fatigue, strength_caps remains the fresh
        envelope; the physical-step diagnostic caps include fatigue reduction.
        This joint-level allocation is not muscle force or a calibrated active
        stiffness law. Omission preserves the original net-command behavior.
        """
        return self._torque_components(requested, q, qd, dt=dt, coactivation=coactivation)[:3]

    def _torque_components(self, requested, q, qd, *, dt=None, coactivation=None, short_range=False):
        """Compute a single physical step and retain its exact diagnostic terms.

        short_range=True (simulator substep paths apply / _graph_body only): add the K10 short-range damper to the damping term
        and advance its state; requires dt."""
        if requested.shape != q.shape or qd.shape != q.shape or q.shape[-1] != len(self.names):
            raise ValueError("requested, q and qd must share [..., dof] shape")
        if coactivation is not None:
            if not {'activation','fatigue'} & self.features:
                raise ValueError('coactivation requires an activation or fatigue candidate')
            coactivation = torch.as_tensor(coactivation, device=q.device, dtype=q.dtype)
            if (coactivation.shape != q.shape or not torch.isfinite(coactivation).all()
                    or (coactivation < 0).any() or (coactivation > 1).any()):
                raise ValueError('coactivation must have matching [..., dof] shape and finite values in [0,1]')
            if 'fatigue' in self.features and (coactivation[...,~self._fatigue_mask] != 0).any():
                raise ValueError('coactivation under fatigue requires mapped axes')
        negative, positive, outside = self.strength_caps(q, qd)
        active = torch.maximum(torch.minimum(requested, positive), -negative)
        if {'activation','fatigue'} & self.features:
            if dt is None or not math.isfinite(dt) or dt <= 0:
                raise ValueError("activation requires positive physical-substep dt")
            if 'activation' in self.features and self._activation is None:
                self._activation = torch.zeros((*q.shape, 2), device=q.device, dtype=q.dtype)
            if 'activation' in self.features and self._activation.shape != (*q.shape, 2):
                raise ValueError("activation batch changed; use a new model instance")
            caps = torch.stack((negative, positive), -1)
            effort = torch.stack(((-active).clamp_min(0), active.clamp_min(0)), -1)
            if coactivation is not None:
                # Equal Nm, not equal normalized activation: asymmetric caps
                # must not create an unintended steady net torque.
                shared_headroom = (caps - effort).amin(-1).clamp_min(0)
                effort = effort + (coactivation * shared_headroom).unsqueeze(-1)
            target = torch.where(caps > 0, effort / caps.clamp_min(torch.finfo(q.dtype).eps), 0)
            if 'fatigue' in self.features:
                if self._fatigue is None:
                    self._fatigue = torch.zeros((*q.shape,2,3),device=q.device,dtype=q.dtype)
                    self._fatigue[...,0] = 1
                if self._fatigue.shape != (*q.shape,2,3):
                    raise ValueError('fatigue batch changed; use a new model instance')
                updated = self._fatigue.clone()
                for indices,params in self._fatigue_groups:
                    updated[...,indices,:,:] = fatigue_compartment_step(
                        self._fatigue[...,indices,:,:],target[...,indices,:],dt=dt,
                        fatigue_rate=params['fatigue_rate_per_s'],recovery_rate=params['recovery_rate_per_s'],
                        tracking_rate=self.candidate_parameters['fatigue']['tracking_rate_per_s'],
                        rest_multiplier=self.fatigue_rest_multiplier)
                self._fatigue = updated
                fatigue_active = updated[...,1,1]*positive-updated[...,0,1]*negative
                active = torch.where(self._fatigue_mask,fatigue_active,active)
                negative = negative*(1-updated[...,0,2])
                positive = positive*(1-updated[...,1,2])
            else:
                tau = torch.where(target > self._activation,
                                  torch.full_like(target, self.activation_rise_s),
                                  torch.full_like(target, self.activation_fall_s))
                self._activation = target + (self._activation - target) * torch.exp(-dt / tau)
                active = self._activation[..., 1] * positive - self._activation[..., 0] * negative
        elastic = self.elastic_torque(q)
        damping = self._damping_substep(qd, q, dt) if short_range else self.damping_torque(qd, q)
        passive = elastic + damping
        return active + passive, active, passive, elastic, damping, negative, positive, outside

    def _apply_implicit(self, simulator, command, mode):
        """Experimental PhysX implicit PD (HC_HUMAN_IMPLICIT_PD=1; see isaaclab scene.py).

        The drive (policy Kp/Kd, target = command) is solved inside the physics step.
        Its force limit is the active strength cap in the direction of the PD torque
        estimated at the start of the substep; passive torque is a feed-forward effort.
        This is a different plant from the explicit model and is for low-rate tests only.
        """
        from protomotions.robot_configs.base import ControlType
        if mode not in (ControlType.BUILT_IN_PD, ControlType.PROPORTIONAL) or self.features:
            raise ValueError("Implicit human PD supports stateless PD-command models only")
        state = simulator._get_simulator_dof_state().convert_to_common(simulator.data_conversion)
        q, qd = state.dof_pos, state.dof_vel
        requested = simulator._common_p_gains * (command - q) - simulator._common_d_gains * qd
        side = requested                        # drive-limit side: sign of the (filtered) request, v5.2 rule
        negative, positive, outside = self._caps_at_ce(q, qd)
        if self.command_lag_s is not None:     # v5.3 K7: drive target (and SEE / VIC target) = filtered referent command
            command = self.filter_command(command, self.pd_reference(q, command), self.pd_reference_velocity(qd), simulator._common_p_gains,
                                          simulator._common_d_gains, negative, positive, 1.0 / simulator.config.sim.fps)
            requested = simulator._common_p_gains * (command - q) - simulator._common_d_gains * qd
            # pinned at a zero cap the request is exactly 0 and its sign rounding: clip direction (limit 0), 2026-12-17
            side = torch.where(self._lag_pin, self._lag_clip, requested)
            simulator.human_lag_command = command
        cap = torch.where(side >= 0, positive, negative).clamp_min(0)
        elastic, damping = self.elastic_torque(q), self._damping_substep(qd, q, 1.0 / simulator.config.sim.fps)  # + K10 (v5.4)
        passive = elastic + damping
        active = torch.maximum(torch.minimum(requested, positive), -negative)  # estimate, for logging
        ff = None
        if getattr(simulator, "vic_ff_prior", None) is not None:
            prior = _vic_prior_substep(simulator.vic_ff_prior, getattr(simulator, "vic_prior_kgap", None),
                                       getattr(simulator, "vic_prior_bgap", None), command, q, qd)
            ff, cap, active = _vic_feedforward(prior, simulator.vic_ff_res_target,
                                               simulator.vic_ff_res, simulator.vic_ff_coeff,
                                               requested, negative, positive,
                                               getattr(simulator, "vic_ff_reflex", None), side=side)
            passive = passive + ff
        if self.see is not None:
            cap, active, passive = self._see_substep(
                q, qd, command, simulator._common_p_gains, simulator._common_d_gains, ff,
                getattr(simulator, "vic_prior_kgap", None), getattr(simulator, "vic_prior_bgap", None),
                negative, positive, cap, active, passive, elastic + damping, 1.0 / simulator.config.sim.fps)
            simulator.human_see_ce_power, simulator.human_see_mask = self.see.ce_power_full, self.see.mask
            if getattr(self.see, "srs", None) is not None:   # candidate 2026-12-20: active short-range stiffness, its own record
                simulator.human_see_srs_torques = self.see.srs_torque_full   # (also inside active / passive of the SEE columns)
        simulator.human_requested_torques = requested
        simulator.human_active_torques = active
        simulator.human_passive_torques = passive
        simulator.human_elastic_torques = elastic
        simulator.human_damping_torques = damping
        # v4.0: the SEE columns of active and passive both hold the tendon torque (passive = explicit effort); count it once
        simulator.human_applied_torques = active + passive if self.see is None else \
            passive + active.index_fill(1, self.see.idx, 0.0)
        simulator.human_negative_caps, simulator.human_positive_caps = negative, positive
        simulator.human_strength_outside_domain = outside
        callback = getattr(simulator, "human_model_trace_callback", None)
        if callback is not None:
            callback(simulator, state)
        to_sim = simulator.data_conversion.dof_convert_to_sim
        self._write_implicit(simulator, cap[..., to_sim], command[..., to_sim], passive[..., to_sim])

    def _caps_at_ce(self, q, qd, ce_velocity=None):
        """Strength caps with the SEE columns at the CE velocity (v4.0). human_model_v5.3 K9 (see.cap_semi_implicit): on the SEE
        columns the eccentric side of the force-velocity curve is floored at the isometric cap. The packed strength table
        (Anderson 2007 form) falls below isometric when lengthening (ankle plantarflexion: 154.1 N m at 0, 151.9 at -0.1 rad/s,
        140.3 at the eccentric limit), the opposite of muscle (eccentric force >= isometric, Katz 1939); with the CE held at
        its cap that falling branch is negative damping and the tendon runs away. No new constant: max(cap(v), cap(0))."""
        if self.see is None:
            return self.strength_caps(q, qd)
        v = self.see.cap_velocity(qd) if ce_velocity is None else ce_velocity
        negative, positive, outside = self.strength_caps(q, v)
        if getattr(self.see, "cap_semi_implicit", False):
            i = self.see.idx
            v0 = v.index_fill(1, i, 0.0)
            negative_iso, positive_iso, _ = self.strength_caps(q, v0)
            vi = v[:, i]
            positive = positive.index_copy(1, i, torch.where(vi < 0, torch.maximum(positive[:, i], positive_iso[:, i]), positive[:, i]))
            negative = negative.index_copy(1, i, torch.where(vi > 0, torch.maximum(negative[:, i], negative_iso[:, i]), negative[:, i]))
        return negative, positive, outside

    def _see_substep(self, q, qd, command, kp, kd, ff, kgap, bgap, negative, positive, cap, active, passive, tissue, dt):
        """human_model_v4.0: route the ankle (SEE joints) active torque through the series elastic element.

        The policy's PD target / gains and feed-forward act on the hidden CE angle of each channel (common/
        series_elastic.py); the PhysX drive of the SEE joints gets a zero force limit, and the tendon torque is added
        to the explicit effort with the passive tissue torque. A beta-prior gap (kgap / bgap) moves to the CE state.
        Returns (drive cap, active joint torque, explicit effort) with the SEE columns replaced.
        """
        i = self.see.idx
        kp, kd = kp.expand_as(q), kd.expand_as(q)      # fixed PD keeps [DOF] gains; the VIC path already has [N, DOF]
        ff_ce = torch.zeros_like(q) if ff is None else ff
        kp_ce, kd_ce = kp, kd
        if kgap is not None:
            kp_ce, kd_ce = kp + kgap, kd + bgap
            ff_ce = ff_ce - (kgap * (command - q) - bgap * qd)
        cap_lin = None
        if getattr(self.see, "cap_semi_implicit", False):
            # human_model_v5.3 K9: strength cap at THIS substep's CE velocity. The caps above use the previous substep's CE
            # velocity; with the CE at its cap that explicit force-velocity feedback chattered (period 2 at 240 Hz). A trial
            # step (no state written) gives the new CE velocity, the caps are evaluated there too, and the step is re-solved
            # with each cap linear in the CE velocity between the two points (secant; closed form in channel_step). Slopes
            # keep the force-velocity sign (cap falls with shortening), so the cap acts as extra CE damping, never negative.
            v_ref = self.see.cap_velocity(qd)
            self.see.substep(q, qd, command, kp_ce, kd_ce, ff_ce, negative, positive, dt, commit=False)
            v_new = self.see.cap_velocity(qd, trial=True)
            negative_new, positive_new, _ = self._caps_at_ce(q, qd, v_new)
            dv = v_new - v_ref
            moved = dv.abs() > torch.finfo(dv.dtype).eps * (1 + v_ref.abs())
            dv = torch.where(moved, dv, torch.ones_like(dv))
            cap_lin = dict(pos_slope=torch.where(moved, (positive_new - positive) / dv, torch.zeros_like(dv)).clamp(max=0),
                           neg_slope=torch.where(moved, (negative_new - negative) / dv, torch.zeros_like(dv)).clamp(min=0),
                           v_ref=v_ref)
        tau = self.see.substep(q, qd, command, kp_ce, kd_ce, ff_ce, negative, positive, dt, cap_lin=cap_lin)
        if cap_lin is not None:          # report the caps in force (diagnostics: human_*_caps)
            negative.index_copy_(1, i, self._see_cap_columns(self.see.neg_name if hasattr(self.see, "neg_name") else None, negative[:, i], False))
            positive.index_copy_(1, i, self._see_cap_columns(self.see.pos_name if hasattr(self.see, "pos_name") else None, positive[:, i], True))
        cap = cap.index_fill(1, i, 0.0)
        active = active.index_copy(1, i, tau)
        passive = passive.index_copy(1, i, tissue[:, i] + tau)
        return cap, active, passive

    def _see_cap_columns(self, name, fallback, positive_side):
        """K9: caps in force at the SEE columns (series_elastic cap_used), group by group; fallback where none."""
        groups = getattr(self.see, "groups", [self.see])
        cols = [g.cap_used.get(g.pos_name if positive_side else g.neg_name) for g in groups]
        if any(c is None for c in cols):
            return fallback
        return torch.cat(cols, -1)

    def _write_implicit(self, simulator, cap_sim, command_sim, passive_sim):
        """Drive limit, target and feed-forward effort for one substep.

        Same values as Articulation.write_joint_effort_limit_to_sim, but the PhysX
        max-force API is fed from a reused pinned host buffer and cached indices
        instead of a fresh .cpu() copy of the limits and env indices every substep.
        """
        robot = simulator._robot
        host = getattr(self, "_implicit_host", None)
        if host is None or host[0].shape != cap_sim.shape:
            buf = torch.empty(cap_sim.shape, dtype=cap_sim.dtype, pin_memory=cap_sim.is_cuda)
            host = self._implicit_host = (buf, robot._ALL_INDICES.cpu())
        # HC_HUMAN_IMPLICIT_CAP_EVERY=control (candidate, a further plant change): write the
        # limit only on the first substep of each control step (state at the control step).
        # The PhysX max-force write is a host API call and costs about as much as a substep.
        import os
        self._implicit_calls = getattr(self, "_implicit_calls", -1) + 1
        if (os.environ.get("HC_HUMAN_IMPLICIT_CAP_EVERY", "substep") != "control"
                or self._implicit_calls % simulator.decimation == 0):
            robot._data.joint_effort_limits.copy_(cap_sim)
            host[0].copy_(cap_sim)  # blocking device->host copy: PhysX reads the host buffer
            robot.root_physx_view.set_dof_max_forces(host[0], indices=host[1])
        robot.set_joint_position_target(command_sim)
        simulator._apply_simulator_torques(passive_sim)

    def _graph_eligible(self, simulator, mode):
        """CUDA-graph fast path: Isaac Lab, CUDA, stateless model, PD command, no trace callback."""
        from protomotions.robot_configs.base import ControlType
        import os
        robot = getattr(simulator, "_robot", None)
        return (os.environ.get("PROTOMOTIONS_HUMAN_MODEL_CUDA_GRAPH", "1") != "0"
                and not self.features and self.negative.is_cuda
                and mode in (ControlType.BUILT_IN_PD, ControlType.PROPORTIONAL)
                and robot is not None and hasattr(robot, "data")
                and getattr(simulator, "human_model_trace_callback", None) is None)

    def _graph_body(self):
        """One physics substep of the stateless human model on static buffers (captured once)."""
        g = self._graph_io
        q = g["q_sim"][:, g["to_common"]]
        qd = g["qd_sim"][:, g["to_common"]]
        requested = g["p_gains"] * (g["command"] - q)
        requested -= g["d_gains"] * qd
        if self.command_lag_s is not None:     # v5.3 K7 (same code path as the eager explicit / implicit paths)
            negative, positive, _ = self.strength_caps(q, qd)
            command = self.filter_command(g["command"], q, qd, g["p_gains"], g["d_gains"], negative, positive, g["dt"])
            requested = g["p_gains"] * (command - q)
            requested -= g["d_gains"] * qd
        total, active, passive, elastic, damping, negative, positive, outside = self._torque_components(
            requested, q, qd, dt=g["dt"], short_range=True)
        return dict(requested=requested, total=total, active=active, passive=passive, elastic=elastic,
                    damping=damping, negative=negative, positive=positive, outside=outside,
                    torque_sim=total[..., g["to_sim"]],
                    finite=torch.isfinite(g["q_sim"]).all() & torch.isfinite(g["qd_sim"]).all())

    def _graph_body_implicit(self):
        """Implicit-PD substep compute on static buffers (same kernels as _apply_implicit)."""
        g = self._graph_io
        q = g["q_sim"][:, g["to_common"]]
        qd = g["qd_sim"][:, g["to_common"]]
        requested = g["p_gains"] * (g["command"] - q) - g["d_gains"] * qd
        side = requested                       # drive-limit side as in _apply_implicit
        negative, positive, outside = self._caps_at_ce(q, qd)
        command = g["command"]
        if self.command_lag_s is not None:     # v5.3 K7 (same code path as _apply_implicit)
            command = self.filter_command(command, self.pd_reference(q, command), self.pd_reference_velocity(qd), g["p_gains"], g["d_gains"],
                                          negative, positive, g["dt"])
            requested = g["p_gains"] * (command - q) - g["d_gains"] * qd
            side = torch.where(self._lag_pin, self._lag_clip, requested)
        cap = torch.where(side >= 0, positive, negative).clamp_min(0)
        elastic, damping = self.elastic_torque(q), self._damping_substep(qd, q, g["dt"])   # + K10 (v5.4), as _apply_implicit
        passive = elastic + damping
        active = torch.maximum(torch.minimum(requested, positive), -negative)
        ff = None
        if g.get("ff_prior") is not None:
            prior = _vic_prior_substep(g["ff_prior"], g.get("prior_kgap"), g.get("prior_bgap"), command, q, qd)
            ff, cap, active = _vic_feedforward(prior, g["ff_res_t"], g["ff_res"], g["ff_c"],
                                               requested, negative, positive, g.get("ff_reflex"), side=side)
            passive = passive + ff
        if self.see is not None:
            cap, active, passive = self._see_substep(
                q, qd, command, g["p_gains"], g["d_gains"], ff, g.get("prior_kgap"), g.get("prior_bgap"),
                negative, positive, cap, active, passive, elastic + damping, g["dt"])
        total = active + passive if self.see is None else passive + active.index_fill(1, self.see.idx, 0.0)
        return dict(requested=requested, total=total, active=active, passive=passive,
                    elastic=elastic, damping=damping, negative=negative, positive=positive, outside=outside,
                    cap_sim=cap[..., g["to_sim"]], command_sim=command[..., g["to_sim"]],
                    torque_sim=passive[..., g["to_sim"]],
                    finite=torch.isfinite(g["q_sim"]).all() & torch.isfinite(g["qd_sim"]).all())

    def _apply_graphed(self, simulator, command, implicit=False):
        """Replay the captured substep; identical kernels and inputs to the eager path.

        Re-captures when the gain tensors or batch shape change. A non-finite state
        falls back to the eager path, which raises the usual per-field error.
        """
        data = simulator._robot.data
        conv = simulator.data_conversion
        vic_ff = getattr(simulator, "vic_ff_prior", None)
        reflex = getattr(simulator, "vic_ff_reflex", None)
        key = (simulator._common_p_gains.data_ptr(), simulator._common_d_gains.data_ptr(),
               tuple(data.joint_pos.shape), float(simulator.config.sim.fps), implicit,
               None if vic_ff is None else vic_ff.data_ptr())
        if reflex is not None:            # joint reflex (candidate, 2026-10-28): its buffer is a graph input
            key = key + (reflex.data_ptr(),)
        kgap = getattr(simulator, "vic_prior_kgap", None)
        if kgap is not None:              # substep beta prior (v4_prior_substep, candidate 2026-11-01): graph inputs
            key = key + (kgap.data_ptr(), simulator.vic_prior_bgap.data_ptr())
        body = self._graph_body_implicit if implicit else self._graph_body
        if getattr(self, "_graph_key", None) != key:
            self._graph_io = dict(
                q_sim=data.joint_pos.clone(), qd_sim=data.joint_vel.clone(), command=command.clone(),
                p_gains=simulator._common_p_gains, d_gains=simulator._common_d_gains,
                to_common=conv.dof_convert_to_common, to_sim=conv.dof_convert_to_sim,
                dt=1.0 / simulator.config.sim.fps)
            if vic_ff is not None:
                self._graph_io.update(ff_prior=vic_ff, ff_res_t=simulator.vic_ff_res_target,
                                      ff_res=simulator.vic_ff_res, ff_c=simulator.vic_ff_coeff)
                if reflex is not None:
                    self._graph_io["ff_reflex"] = reflex
                if kgap is not None:
                    self._graph_io.update(prior_kgap=kgap, prior_bgap=simulator.vic_prior_bgap)
            if self._packed_strength is None:
                self._pack_strength_rows()
            see_state = self.see.state_dict() if self.see is not None else None
            lag_state = None
            if self.command_lag_s is not None:     # v5.3 K7: allocate c_f before capture (static buffer), keep it through warm-up
                self._lag_alloc(command)
                lag_state = [x.clone() for x in self._lag_state()]
            sr_state = None
            if self.has_short_range:               # v5.4 K10: allocate z before capture (static buffer), keep it through warm-up
                self._sr_alloc(command)
                sr_state = self._sr_z.clone()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    body()
            torch.cuda.current_stream().wait_stream(stream)
            if see_state is not None:     # warm-up must not advance the tendon / CE state
                self.see.load_state_dict(see_state)
            if lag_state is not None:     # nor the K7 filtered command
                for x, saved in zip(self._lag_state(), lag_state):
                    x.copy_(saved)
            if sr_state is not None:      # nor the K10 bristle displacement
                self._sr_z.copy_(sr_state)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._graph_out = body()
            self._graph_key = key
            # 2026-12-08 (v42 review): make the capture visible in the run log (once per capture key).
            import logging
            logging.getLogger(__name__).info(
                "[human_model] CUDA graph captured (%s path, %d envs, %.0f Hz, see=%s, limit_damping=%s, short_range=%s)",
                "implicit" if implicit else "explicit", int(data.joint_pos.shape[0]), float(simulator.config.sim.fps),
                self.see is not None, self.has_limit_damping, self.has_short_range)
        g = self._graph_io
        g["q_sim"].copy_(data.joint_pos)
        g["qd_sim"].copy_(data.joint_vel)
        g["command"].copy_(command)
        self._graph.replay()
        out = self._graph_out
        if not bool(out["finite"]):
            return False
        # Static buffers: valid for the current substep, overwritten by the next one.
        simulator.human_requested_torques = out["requested"]
        simulator.human_active_torques = out["active"]
        simulator.human_passive_torques = out["passive"]
        simulator.human_elastic_torques = out["elastic"]
        simulator.human_damping_torques = out["damping"]
        simulator.human_applied_torques = out["total"]
        simulator.human_negative_caps, simulator.human_positive_caps = out["negative"], out["positive"]
        simulator.human_strength_outside_domain = out["outside"]
        if self.see is not None:
            simulator.human_see_ce_power, simulator.human_see_mask = self.see.ce_power_full, self.see.mask
            if getattr(self.see, "srs", None) is not None:   # candidate 2026-12-20 (static buffer, as ce_power_full)
                simulator.human_see_srs_torques = self.see.srs_torque_full
        if self.command_lag_s is not None:
            simulator.human_lag_command = self._lag_command
        if implicit:
            self._write_implicit(simulator, out["cap_sim"], out["command_sim"], out["torque_sim"])
        else:
            simulator._apply_simulator_torques(out["torque_sim"])
        return True

    def apply(self, simulator):
        from protomotions.robot_configs.base import ControlType

        command = simulator._common_actions
        randomization = simulator._domain_randomization
        if randomization is not None and "action_noise" in randomization:
            command = command.clone()
            noise = randomization["action_noise"]
            command[..., noise["dof_indices"]] += noise["action_noise"]
        mode = simulator.robot_config.control.control_type
        import os
        reflex = getattr(simulator, "joint_reflex", None)
        if reflex is not None:
            # Joint stretch reflex (candidate, 2026-10-28, off unless enabled): delayed sensor -> torque in
            # simulator.vic_ff_reflex, added to the VIC feed-forward of this substep (implicit-PD path only).
            reflex.substep(simulator)
        if os.environ.get("HC_HUMAN_IMPLICIT_PD", "0") == "1":
            if self._graph_eligible(simulator, mode) and self._apply_graphed(simulator, command, implicit=True):
                return
            return self._apply_implicit(simulator, command, mode)
        if self.see is not None:
            raise RuntimeError("series_elastic (human_model_v4.0) needs HC_HUMAN_IMPLICIT_PD=1")
        if self._graph_eligible(simulator, mode) and self._apply_graphed(simulator, command):
            return
        state = simulator._get_simulator_dof_state().convert_to_common(simulator.data_conversion)
        # robot_config retains the checkpoint's action semantics. Only backend
        # drives switch to torque so active and passive can be added separately.
        if mode in (ControlType.BUILT_IN_PD, ControlType.PROPORTIONAL):
            requested = simulator._common_p_gains * (command - state.dof_pos)
            requested -= simulator._common_d_gains * state.dof_vel
            if self.command_lag_s is not None:     # v5.3 K7 on the explicit path: same filter, caps at this state
                negative, positive, _ = self.strength_caps(state.dof_pos, state.dof_vel)
                command = self.filter_command(command, state.dof_pos, state.dof_vel, simulator._common_p_gains,
                                              simulator._common_d_gains, negative, positive, 1.0 / simulator.config.sim.fps)
                requested = simulator._common_p_gains * (command - state.dof_pos)
                requested -= simulator._common_d_gains * state.dof_vel
                simulator.human_lag_command = command
        elif mode == ControlType.TORQUE:
            if self.command_lag_s is not None:
                raise ValueError("command_lag_s (v5.3 K7) filters a PD target; torque commands are not supported")
            requested = command
        else:
            raise ValueError(f"Unsupported human model command mode: {mode}")
        total, active, passive, elastic, damping, negative, positive, outside = self._torque_components(
            requested, state.dof_pos, state.dof_vel, dt=1.0 / simulator.config.sim.fps, short_range=True)
        simulator.human_requested_torques = requested
        simulator.human_active_torques = active
        simulator.human_passive_torques = passive
        simulator.human_elastic_torques = elastic
        simulator.human_damping_torques = damping
        simulator.human_applied_torques = total
        simulator.human_negative_caps, simulator.human_positive_caps, simulator.human_strength_outside_domain = negative, positive, outside
        # A recorder can consume every substep without retaining unbounded GPU tensors.
        callback = getattr(simulator, "human_model_trace_callback", None)
        if callback is not None:
            callback(simulator, state)
        simulator._apply_simulator_torques(total[..., simulator.data_conversion.dof_convert_to_sim])


def _vic_prior_substep(ff_prior, kgap, bgap, command, q, qd):
    """vic_tc v4 beta prior evaluated at this physics substep (v4_prior_substep, candidate 2026-11-01).

    Without it the prior beta [(k_old - k_p) e - (b_old - k_d) qd] is computed once per control step and held for all
    substeps, so beta = 1 is not equivalent to the fixed PD (the gap acts as a 33 ms delayed feedback). With it the
    steering writes the gain gaps kgap = beta (k_old - k_p), bgap = beta (b_old - k_d) and the torque uses this
    substep's error and velocity (explicit, on top of the implicit drive). ff_prior then holds only any other term.
    """
    if kgap is None:
        return ff_prior
    return ff_prior + kgap * (command - q) - bgap * qd


def _vic_feedforward(ff_prior, ff_res_target, ff_res, coeff, requested, negative, positive, reflex=None, side=None):
    """vic_tc_v1 feed-forward torque for one physics substep (candidate, 2026-10-22).

    ff_res follows its control-step target through a first-order lowpass (in place, so it also
    runs inside the captured CUDA graph). The feed-forward torque is clipped to the strength caps
    and the PD drive keeps only the remaining headroom in the direction of its request, so
    feed-forward + PD stays within the active caps. Returns (ff, drive cap, active estimate).
    side: tensor whose sign picks the headroom direction (default requested; with the v5.3 K7 lag the implicit paths pass
    the clip direction where the filter is pinned at a zero cap, HumanJointModel.filter_command _lag_pin).
    """
    side = requested if side is None else side
    ff_res.add_(coeff * (ff_res_target - ff_res))
    total = ff_prior + ff_res
    if reflex is not None:                 # joint stretch reflex torque of this substep (joint_reflex.py)
        total = total + reflex
    ff = torch.maximum(torch.minimum(total, positive), -negative)
    cap = torch.where(side >= 0, positive - ff, negative + ff).clamp_min(0)
    active = torch.maximum(torch.minimum(requested + ff, positive), -negative)
    return ff, cap, active

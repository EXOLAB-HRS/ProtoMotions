# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Joint-level series elastic element (SEE) of the ankle: Achilles (plantarflexion) and tibialis anterior (dorsiflexion).

human_model_v4.0 (candidate, 2026-11-14, user: "joint level plant에 tendon넣은거를 v4.0이라고 하고 일단 모델은 만들어두자").
Off unless human_model_parameters["series_elastic"] is set (human_model_v4_0/model_config.py).

Per SEE joint (L/R Ankle_y; plant sign + = plantarflexion) there are two antagonist channels c (PF: s = +1, DF: s = -1),
each a massless contractile element (CE) with a hidden CE angle phi_c in series with a tension-only tendon:

    D_c   = s (phi_c - q)                               tendon stretch in joint-angle units (rad), D = delta / r
    T(D)  = 0                    D <= 0                 tendon force as joint torque (N m): quadratic toe region,
          = k D^2 / (2 D_toe)    0 < D < D_toe          then linear (C1 at D_toe); k = k_tendon * r^2
          = k (D - D_toe / 2)    D >= D_toe
    u(x, xd) = Kp (q_tgt - x) - Kd xd + ff               the policy's (VIC) active law, now evaluated at the CE
    a_c   = clip(s u(phi_c, phid_c), 0, cap_c)           CE torque, tension only, strength cap of channel c
    a_c   = T(D_c) + c_T Dd_c                            massless CE: CE force = tendon force (+ tendon damping c_T)
    tau_joint = sum_c s a_c                              applied to the joint as an explicit effort

phi_c is advanced by backward Euler (phid = (phi - phi_prev) / dt) with q held at the substep start; the scalar
equation is monotone in D and is solved in closed form (piecewise: unsaturated / at cap / CE silent), so the step is
unconditionally stable on the CE side and graph-capturable (no data-dependent control flow). The joint only sees the
tendon (stiffness <= k) as an explicit torque. A silent CE (u <= 0 for its channel, no tendon damping) gives D = 0,
i.e. the CE follows the joint with the tendon just taut at zero force (no slack take-up delay).

Strength caps (Anderson 2007 Hill-type, active_strength_scale of v3.6) are evaluated at the joint angle and at the
CE velocity of the engaged channel (previous substep), not the joint velocity: an isokinetic dynamometer measures the
torque-velocity curve at constant torque, where tendon length is constant and CE velocity = joint velocity; in walking
push-off the tendon recoils and the CE is much slower than the joint (Hof 2002, Fukunaga 2001, Lichtwark & Wilson 2006).
This keeps the idea of the 2026-11-06 audit draft (share/human_model_audit_261106 tendon_v4_0.py: cap at
qd_ce = qd + tau_dot / k_T) but takes qd_ce from the integrated CE state instead of a low-passed torque derivative.

Limit k -> inf (D_toe = 0, c_T = 0): phi -> q and tau_joint -> clip(u(q, qd), -N, P), the v3.6 active torque.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, Optional, Sequence

import torch
from torch import Tensor


@dataclass(frozen=True)
class TendonChannel:
    """One tension-only SEE channel in joint units. sign +1 = plantarflexor (Achilles), -1 = dorsiflexor (TA)."""
    sign: float
    k_nm_per_rad: float          # linear-region rotational stiffness k_tendon * r^2
    toe_rad: float               # end of the toe region in stretch angle (eps_toe * L_slack / r)
    damping_nms_per_rad: float   # tendon damping c_T (hysteresis stand-in)
    moment_arm_m: float          # only for reporting (strain, elongation, force)
    slack_length_m: float        # only for reporting (strain)

    def validate(self):
        if self.sign not in (1.0, -1.0):
            raise ValueError("tendon channel sign must be +1 or -1")
        for name in ("k_nm_per_rad", "moment_arm_m", "slack_length_m"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"tendon {name} must be positive")
        for name in ("toe_rad", "damping_nms_per_rad"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v >= 0):
                raise ValueError(f"tendon {name} must be >= 0")


def tendon_torque(D: Tensor, k, toe) -> Tensor:
    """T(D) >= 0 (N m) for stretch D (rad); k, toe broadcastable."""
    Dp = D.clamp_min(0)
    toe_t = max(float(toe), 1e-12)   # python scalar (CUDA-graph capture safe)
    quad = k * Dp * Dp / (2 * toe_t)
    lin = k * (Dp - toe_t / 2)
    return torch.where(Dp < toe_t, quad, lin)


def tendon_energy(D: Tensor, k, toe) -> Tensor:
    """Elastic energy (J) stored at stretch D: integral of tendon_torque."""
    Dp = D.clamp_min(0)
    toe_t = max(float(toe), 1e-12)   # python scalar (CUDA-graph capture safe)
    cubic = k * Dp ** 3 / (6 * toe_t)
    lin = k * toe_t ** 2 / 6 + k * ((Dp * Dp - toe_t * toe_t) / 2 - toe_t * (Dp - toe_t) / 2)
    return torch.where(Dp < toe_t, cubic, lin)


def tendon_stretch(torque: Tensor, k, toe) -> Tensor:
    """Inverse of tendon_torque for torque >= 0."""
    F = torque.clamp_min(0)
    toe_t = max(float(toe), 1e-12)   # python scalar (CUDA-graph capture safe)
    f_toe = k * toe_t / 2
    return torch.where(F < f_toe, torch.sqrt(2 * F * toe_t / k), F / k + toe_t / 2)


def _solve(c: Tensor, a: Tensor, k, toe) -> Tensor:
    """Root D >= 0 of c - a D = T(D) (a >= 0); D = 0 when c <= 0. Closed form per branch."""
    toe_t = max(float(toe), 1e-12)   # python scalar: a host->device tensor copy is not allowed inside CUDA-graph capture
    cp = c.clamp_min(0)
    lin = (cp + k * toe_t / 2) / (a + k)
    disc = torch.sqrt(a * a + 2 * k * cp / toe_t)
    quad = 2 * cp / (a + disc).clamp_min(1e-12)
    g_toe = cp - a * toe_t - k * toe_t / 2            # sign of c - aD - T(D) at D = toe
    return torch.where(g_toe >= 0, lin, quad)


def channel_step(c: Tensor, a1: Tensor, cap: Tensor, D_prev: Tensor, dt: float, ch: TendonChannel, cap_slope=None):
    """One backward-Euler step of a channel. c = s u(phi = q, phid = (q - phi_prev)/dt); a1 = Kp + Kd / dt.

    Solves clip(c - a1 D, 0, cap) = T(D) + c_T (D - D_prev) / dt for D >= 0 (left side non-increasing, right side
    increasing in D: one root). Returns (D, CE torque a >= 0 = tendon force as joint torque magnitude).
    cap_slope (human_model_v5.3 K9, None = off): the cap is linear in this step's stretch, cap(D) = cap + cap_slope D with
    cap_slope <= 0 (force-velocity: CE velocity is linear in D within the step), so the cap branch stays one closed-form
    root: cap + h D_prev - (h - cap_slope) D = T(D).
    """
    k, toe, cT = ch.k_nm_per_rad, ch.toe_rad, ch.damping_nms_per_rad
    h = cT / dt
    zero = torch.zeros_like(c)
    D_free = _solve(c + h * D_prev, a1 + h, k, toe)              # CE between 0 and cap
    if cap_slope is None:
        D_cap = _solve(cap + h * D_prev, zero + h, k, toe)       # CE at its cap
        cap_cap, cap_at = cap, lambda D: cap
    else:
        D_cap = _solve(cap + h * D_prev, h - cap_slope, k, toe)  # CE at its (velocity-dependent) cap, semi-implicit
        cap_at = lambda D: cap + cap_slope * D                   # noqa: E731
        cap_cap = cap_at(D_cap)
    D_off = _solve(h * D_prev, zero + h, k, toe)                 # CE silent (tendon damping only)
    use_cap = (c - a1 * D_cap) >= cap_cap
    use_off = (c - a1 * D_off) <= 0
    if cap_slope is not None:
        # K9: the linear cap can reach 0 inside the step (cap near 0 at high CE velocity). The cap is non-increasing in D, so
        # if it is <= 0 already at the silent root the CE gives no force: the silent root is the solution (tendon force
        # balance T(D) + c_T (D - D_prev) / dt = 0 = CE force), not a cap root with a negative cap.
        no_cap = cap_at(D_off) <= 0
        use_cap = use_cap & ~no_cap
        use_off = use_off | no_cap
    D = torch.where(use_cap, D_cap, torch.where(use_off, D_off, D_free))
    a = (c - a1 * D).clamp(min=0).minimum(cap_at(D).clamp_min(0))
    return D, a


class SeriesElasticAnkle:
    """Stateful SEE for a set of joints sharing two channels; buffers are updated in place (CUDA-graph safe).

    joints: DOF names (plant order index resolved against dof_names). channels: two named channels, one with sign +1
    (positive-torque muscle group, e.g. "PF" Achilles, "FLEX" hamstrings) and one with sign -1 ("DF", "EXT"). The name
    is historical (ankle first, 2026-11-14); knee groups use the same class through SeriesElasticJoints.
    """

    def __init__(self, config: Dict, dof_names: Sequence[str], num_envs: int, device, dtype=torch.float32):
        self.config = config
        self.joints = list(config["joints"])
        self.idx = torch.tensor([list(dof_names).index(j) for j in self.joints], device=device, dtype=torch.long)
        self.channels = {name: TendonChannel(**ch) for name, ch in config["channels"].items()}
        for ch in self.channels.values():
            ch.validate()
        signs = sorted(ch.sign for ch in self.channels.values())
        if signs != [-1.0, 1.0]:
            raise ValueError("a SEE group needs exactly two channels, one with sign +1 and one with sign -1")
        # pos: channel pulling the joint toward + (ankle PF, knee flexors); neg: toward - (ankle DF, knee extensors).
        self.pos_name = next(n for n, ch in self.channels.items() if ch.sign == 1.0)
        self.neg_name = next(n for n, ch in self.channels.items() if ch.sign == -1.0)
        self.cap_at_ce_velocity = bool(config.get("cap_at_ce_velocity", True))
        # human_model_v5.3 K9 (absent = off: v4.0-v5.2): strength cap at this substep's CE velocity (semi-implicit, see
        # HumanJointModel._see_substep) instead of the previous substep's, which chattered at the cap.
        self.cap_semi_implicit = bool(config.get("cap_semi_implicit", False)) and self.cap_at_ce_velocity
        n, j = num_envs, len(self.joints)
        z = lambda: torch.zeros((n, j), device=device, dtype=dtype)
        self.phi = {c: z() for c in self.channels}        # CE angle per channel (rad, joint frame)
        self.phid = {c: z() for c in self.channels}       # CE velocity of the last substep (rad/s)
        self.D = {c: z() for c in self.channels}          # tendon stretch (rad) of the last substep
        self.force = {c: z() for c in self.channels}      # CE = tendon torque magnitude (N m)
        self.fresh = torch.ones((n, 1), device=device, dtype=torch.bool)
        self.mask = torch.zeros(len(dof_names), device=device, dtype=torch.bool)
        self.mask[self.idx] = True
        # Full-width diagnostics for rewards / recorders (zeros outside the SEE joints).
        self.ce_power_full = torch.zeros((n, len(dof_names)), device=device, dtype=dtype)
        self.tendon_energy = z()
        # Candidate 2026-12-20 (joint_val_v3 D7; absent = off, every path and buffer as before): active short-range stiffness,
        # a joint-level elastic element whose stiffness is proportional to the tonic channel forces (_short_range_stiffness).
        self.srs = config.get("active_short_range_stiffness")
        self.srs_kmax = None          # numerical guard set by check_explicit_stability (None: no guard)
        if self.srs is not None:
            slopes = self.srs["slope_per_rad"]
            if set(slopes) != set(self.channels) or not all(math.isfinite(float(v)) and float(v) >= 0 for v in slopes.values()):
                raise ValueError("active_short_range_stiffness needs a finite slope >= 0 for each channel")
            w, tr = float(self.srs["window_rad"]), float(self.srs["relax_time_constant_s"])
            if not (math.isfinite(w) and w > 0 and math.isfinite(tr) and tr > 0):
                raise ValueError("active_short_range_stiffness window_rad and relax_time_constant_s must be positive")
            self.srs_slope = {c: float(slopes[c]) for c in self.channels}
            self.srs_window, self.srs_relax_s = w, tr
            self.srs_z = z()                                   # element displacement z = q - anchor (rad)
            self.srs_q = z()                                   # joint angle of the last substep (rad)
            self.srs_stiffness = z()                           # K of the last substep (N m/rad)
            self.srs_torque = z()                              # tau_a of the last substep (N m, plant sign, after the cap)
            self.srs_power = z()                               # tau_a qd (W): muscle power of the term
            self.srs_energy = z()                              # 1/2 K z^2 (J), diagnostic
            self.srs_torque_full = torch.zeros((n, len(dof_names)), device=device, dtype=dtype)

    # ---- state ----
    def reset(self, env_ids=None):
        if env_ids is None:
            self.fresh.fill_(True)
        else:
            self.fresh[env_ids] = True

    def state_dict(self):
        out = {f"{k}_{c}": v[c].clone() for k, v in (("phi", self.phi), ("phid", self.phid), ("D", self.D),
                                                     ("force", self.force)) for c in self.channels} | {
            "fresh": self.fresh.clone()}
        if self.srs is not None:
            out["srs_z"], out["srs_q"] = self.srs_z.clone(), self.srs_q.clone()
        return out

    def load_state_dict(self, s):
        for k, v in (("phi", self.phi), ("phid", self.phid), ("D", self.D), ("force", self.force)):
            for c in self.channels:
                v[c].copy_(s[f"{k}_{c}"])
        self.fresh.copy_(s["fresh"])
        if self.srs is not None:
            self.srs_z.copy_(s["srs_z"]); self.srs_q.copy_(s["srs_q"])

    def tonic_force(self, name: str, q_anchor: Tensor, tgt: Tensor, kp: Tensor, ff: Tensor, cap: Tensor) -> Tensor:
        """Static force (N m, >= 0) of channel `name` with the joint held at q_anchor under this substep's target, CE gain and
        feed-forward: the root of clip(s (kp (tgt - phi) + ff), 0, cap) = T(D), phi = q_anchor + s D (no velocity terms, no
        tendon damping). It is the force the command holds at that posture: the 'mean torque' of a tonic contraction."""
        ch = self.channels[name]; s = ch.sign
        c = s * (kp * (tgt - q_anchor) + ff)
        D = _solve(c, kp, ch.k_nm_per_rad, ch.toe_rad)
        Dc = _solve(cap, torch.zeros_like(cap), ch.k_nm_per_rad, ch.toe_rad)            # at the cap
        D = torch.where(c - kp * Dc >= cap, Dc, D)
        return (c - kp * D).clamp(min=0).minimum(cap.clamp_min(0))

    def _short_range_stiffness(self, qj: Tensor, qdj: Tensor, tgt: Tensor, kp: Tensor, ff: Tensor, caps, tau_see: Tensor,
                               dt: float) -> Tensor:
        """Candidate 2026-12-20 (revision 2): active short-range stiffness, one substep, all at this substep's joint state q_k.
            z_k   = clip(r z_{k-1} + (q_k - q_{k-1}), -w, +w),  r = exp(-dt / tau_r)   (fresh: z = 0, q_{k-1} = q_k)
            F_c   = tonic_force(c, q_k - z_k, ...)       static force of channel c at the anchor q_k - z_k
            K_k   = min(sum_c alpha_c F_c, guard) ;  tau_raw = -K_k z_k
            tau_a = clip(tau_see + tau_raw, -cap_neg, +cap_pos) - tau_see     (tendon + element within the strength cap)
        A spring in parallel with the joint whose stiffness rises with the tonic active force (Hunter & Kearney 1982: K rises
        linearly with MEAN torque). Its anchor follows the joint (i) at once beyond +-w (slides: the source measured +-w only)
        and (ii) with time constant tau_r below the lowest frequency of the source's stimulus, so nothing is latched: after a
        movement z decays as r^n and the term vanishes at rest. Relaxed (kp = 0) or command at the anchor: F_c = 0, no term.
        A command that tracks the joint while z != 0 holds kp |z| about the anchor: |tau_a| <= alpha kp z^2 <= alpha kp w^2,
        decaying with z. The term does not act on the CE / tendon state; it is muscle effort (the caller adds it to the active
        torque), its power tau_a qd is booked in ce_power_full and kept apart in srs_power / srs_torque."""
        q_prev = torch.where(self.fresh, qj, self.srs_q)
        z_prev = torch.where(self.fresh, torch.zeros_like(self.srs_z), self.srs_z)
        w = torch.full_like(z_prev, self.srs_window)
        z_new = torch.maximum(torch.minimum(math.exp(-dt / self.srs_relax_s) * z_prev + (qj - q_prev), w), -w)
        anchor = qj - z_new
        K = sum(self.srs_slope[c] * self.tonic_force(c, anchor, tgt, kp, ff, caps[c]) for c in self.channels)
        if self.srs_kmax is not None:                          # numerical guard (explicit coupling), not anatomical
            K = K.clamp(max=self.srs_kmax)
        pos, neg = caps[self.pos_name].clamp_min(0), caps[self.neg_name].clamp_min(0)
        tau = torch.maximum(torch.minimum(tau_see - K * z_new, pos), -neg) - tau_see
        self.srs_z.copy_(z_new)
        self.srs_q.copy_(qj)
        self.srs_stiffness.copy_(K)
        self.srs_torque.copy_(tau)
        self.srs_power.copy_(tau * qdj)
        self.srs_energy.copy_(0.5 * K * z_new * z_new)
        self.srs_torque_full[:, self.idx] = tau
        return tau

    def cap_velocity(self, qd: Tensor, trial: bool = False) -> Tensor:
        """Joint velocities with SEE columns replaced by the engaged channel's CE velocity (for strength caps).
        trial (K9): from the last substep(commit=False) instead of the committed state."""
        if not self.cap_at_ce_velocity:
            return qd
        qj = qd[:, self.idx]
        P, Nn = self.pos_name, self.neg_name
        force, phid = (self._trial["force"], self._trial["phid"]) if trial else (self.force, self.phid)
        pf_on, df_on = force[P] > 0, force[Nn] > 0
        ce = torch.where(pf_on, phid[P], torch.where(df_on, phid[Nn], qj))
        if not trial:
            ce = torch.where(self.fresh, qj, ce)
        out = qd.clone()
        out[:, self.idx] = ce
        return out

    def pd_reference_angle(self, q: Tensor, target: Tensor) -> Tensor:
        """q with the SEE columns replaced by the CE angle the PD law acts on (human_model_v5.3 K7 pre-clip reference): the
        channel the target pulls toward, at this substep's joint angle with the last substep's tendon stretch
        (phi_c = q + s D_c; fresh: q). The policy's PD law is evaluated at the CE, so a target that saturates the CE cap is
        phi + cap / kp, not q + cap / kp (the tendon stretch D would otherwise cap the tendon torque at cap - kp D)."""
        qj, tj = q[:, self.idx], target[:, self.idx]
        P, Nn = self.pos_name, self.neg_name
        ref = torch.where(tj >= qj, qj + self.D[P], qj - self.D[Nn])
        ref = torch.where(self.fresh, qj, ref)
        out = q.clone()
        out[:, self.idx] = ref
        return out

    # ---- one physics substep ----
    def substep(self, q: Tensor, qd: Tensor, target: Tensor, kp: Tensor, kd: Tensor, ff: Tensor,
                negative: Tensor, positive: Tensor, dt: float, *, cap_lin=None, commit: bool = True):
        """All tensors [N, ndof] (plant order). Returns (joint torque [N, nsee], tendon torque per channel dict).

        kp / kd: the CE gains (policy VIC gains, plus any beta-prior gaps); ff: state-independent feed-forward
        (VIC ff_res + reflex + static prior). negative / positive: strength caps (>= 0) for the SEE columns.
        cap_lin (K9): dict(pos_slope, neg_slope, v_ref) [N, ndof]: caps linear in the CE velocity v of each channel,
        cap_c(v) = cap_c + slope_c (v - v_ref); v = (q + s D - phi_prev) / dt is linear in D (channel_step cap_slope).
        commit False (K9 trial): nothing is written to the state; the results are kept in self._trial.
        """
        i = self.idx
        qj, qdj, tgt = q[:, i], qd[:, i], target[:, i]
        kpj, kdj, ffj = kp[:, i], kd[:, i], ff[:, i]
        caps = {self.pos_name: positive[:, i], self.neg_name: negative[:, i]}
        if cap_lin is not None:
            slopes = {self.pos_name: cap_lin["pos_slope"][:, i], self.neg_name: cap_lin["neg_slope"][:, i]}
            v_ref = cap_lin["v_ref"][:, i]
        a1 = kpj + kdj / dt
        tau = torch.zeros_like(qj)
        new = {k: {} for k in ("phi", "phid", "D", "force", "cap")}
        for name, ch in self.channels.items():
            s = ch.sign
            phi_prev = torch.where(self.fresh, qj, self.phi[name])
            D_prev = torch.where(self.fresh, torch.zeros_like(qj), self.D[name])
            u = kpj * (tgt - qj) - kdj * (qj - phi_prev) / dt + ffj      # u at phi = q, backward-Euler velocity
            if cap_lin is None:
                D, a = channel_step(s * u, a1, caps[name], D_prev, dt, ch)
            else:
                g = slopes[name]
                cap0 = caps[name] + g * ((qj - phi_prev) / dt - v_ref)   # cap at D = 0 of this step
                D, a = channel_step(s * u, a1, cap0, D_prev, dt, ch, cap_slope=g * s / dt)
                new["cap"][name] = (cap0 + g * s / dt * D).clamp_min(0)
            phi = qj + s * D
            new["phi"][name], new["phid"][name], new["D"][name], new["force"][name] = phi, (phi - phi_prev) / dt, D, a
            tau = tau + s * a
        if not commit:
            self._trial = new
            return tau
        for name in self.channels:
            self.phid[name].copy_(new["phid"][name])
            self.phi[name].copy_(new["phi"][name])
            self.D[name].copy_(new["D"][name])
            self.force[name].copy_(new["force"][name])
        self.cap_used = new["cap"]                                 # K9: caps in force at this substep's CE velocity
        if self.srs is not None:                                   # candidate 2026-12-20 (Python bool: off = no extra op)
            caps_used = {c: new["cap"][c] for c in self.channels} if cap_lin is not None else caps   # caps in force (K9)
            tau = tau + self._short_range_stiffness(qj, qdj, tgt, kpj, ffj, caps_used, tau, dt)
        self.fresh.fill_(False)
        # CE (muscle) mechanical power and tendon energy, for metabolic proxies and recorders.
        ce_power = sum(ch.sign * self.force[n] * self.phid[n] for n, ch in self.channels.items())
        if self.srs is not None:                                   # candidate: the element is muscle effort, its power too
            ce_power = ce_power + self.srs_power
        self.ce_power_full[:, i] = ce_power
        self.tendon_energy.copy_(sum(tendon_energy(self.D[n], ch.k_nm_per_rad, ch.toe_rad)
                                     for n, ch in self.channels.items()))
        return tau

    def diagnostics(self):
        """Per channel stretch (rad), elongation (m), strain (-), force (N) and CE angle / velocity."""
        out = {}
        for n, ch in self.channels.items():
            out[n] = dict(D_rad=self.D[n], elongation_m=self.D[n] * ch.moment_arm_m,
                          strain=self.D[n] * ch.moment_arm_m / ch.slack_length_m,
                          force_n=self.force[n] / ch.moment_arm_m, phi=self.phi[n], phid=self.phid[n])
        return out


class SeriesElasticJoints:
    """Several SEE groups (each a SeriesElasticAnkle-type group with its own two channels), e.g. ankle + knee.

    human_model_v4.0 rev 2026-11-24 (user: "아킬레스건과 다른 관절들도 이런 tendon이 주요한 관절 있으면 이를 고려해서").
    config = {"groups": [{"joints": [...], "channels": {...}}, ...], "cap_at_ce_velocity": bool}. Exposes the same
    interface as a single group (idx, mask, reset, state_dict, cap_velocity, substep, ce_power_full, tendon_energy).
    """

    def __init__(self, config: Dict, dof_names: Sequence[str], num_envs: int, device, dtype=torch.float32):
        self.config = config
        cap = bool(config.get("cap_at_ce_velocity", True))
        semi = bool(config.get("cap_semi_implicit", False))
        self.groups = [SeriesElasticAnkle(dict(g, cap_at_ce_velocity=cap, cap_semi_implicit=semi), dof_names, num_envs, device, dtype)
                       for g in config["groups"]]
        self.cap_semi_implicit = self.groups[0].cap_semi_implicit
        self.joints = [j for g in self.groups for j in g.joints]
        if len(set(self.joints)) != len(self.joints):
            raise ValueError("a joint may belong to one SEE group only")
        self.idx = torch.cat([g.idx for g in self.groups])
        self.mask = torch.zeros(len(dof_names), device=device, dtype=torch.bool)
        self.mask[self.idx] = True
        self.ce_power_full = torch.zeros((num_envs, len(dof_names)), device=device, dtype=dtype)
        self.tendon_energy = torch.zeros((num_envs, len(self.joints)), device=device, dtype=dtype)
        self.cap_at_ce_velocity = cap

    def reset(self, env_ids=None):
        for g in self.groups:
            g.reset(env_ids)

    def state_dict(self):
        return {f"g{n}_{k}": v for n, g in enumerate(self.groups) for k, v in g.state_dict().items()}

    def load_state_dict(self, s):
        for n, g in enumerate(self.groups):
            g.load_state_dict({k[len(f"g{n}_"):]: v for k, v in s.items() if k.startswith(f"g{n}_")})

    def cap_velocity(self, qd: Tensor, trial: bool = False) -> Tensor:
        for g in self.groups:
            qd = g.cap_velocity(qd, trial)
        return qd

    def pd_reference_angle(self, q, target):
        for g in self.groups:
            q = g.pd_reference_angle(q, target)
        return q

    def substep(self, q, qd, target, kp, kd, ff, negative, positive, dt, *, cap_lin=None, commit=True):
        taus = [g.substep(q, qd, target, kp, kd, ff, negative, positive, dt, cap_lin=cap_lin, commit=commit) for g in self.groups]
        if not commit:
            return torch.cat(taus, -1)
        self.ce_power_full.zero_()
        for g in self.groups:
            self.ce_power_full[:, g.idx] = g.ce_power_full[:, g.idx]
        self.tendon_energy.copy_(torch.cat([g.tendon_energy for g in self.groups], -1))
        return torch.cat(taus, -1)

    def diagnostics(self):
        return {f"{'/'.join(g.joints)}:{c}": v for g in self.groups for c, v in g.diagnostics().items()}


def build(config: Optional[Dict], dof_names, num_envs, device, dtype=torch.float32):
    if not config:
        return None
    if "groups" in config:
        return SeriesElasticJoints(config, dof_names, num_envs, device, dtype)
    return SeriesElasticAnkle(config, dof_names, num_envs, device, dtype)


def channel_from_tendon(sign, k_tendon_n_per_m, moment_arm_m, slack_length_m, toe_strain, damping_nms_per_rad):
    """Convert tendon-level numbers to a joint-level channel: k = k_tendon r^2, D_toe = eps_toe L / r."""
    return asdict(TendonChannel(sign=float(sign), k_nm_per_rad=float(k_tendon_n_per_m) * moment_arm_m ** 2,
                                toe_rad=float(toe_strain) * slack_length_m / moment_arm_m,
                                damping_nms_per_rad=float(damping_nms_per_rad), moment_arm_m=float(moment_arm_m),
                                slack_length_m=float(slack_length_m)))


def check_explicit_stability(see: SeriesElasticAnkle, control_info, fps: float, safety: float = 0.5):
    """The joint sees the tendon as an explicit torque: require k <= safety * I (2 fps)^2 and c_T / (I fps) <= 0.5.

    I is a lower bound of the joint-space inertia: the joint armature (0.02 kg m^2 on the human ankle; the foot adds
    ~0.01 about the ankle axis). Raises if a channel is too stiff for the physics rate.
    """
    if hasattr(see, "groups"):
        for g in see.groups:
            check_explicit_stability(g, control_info, fps, safety)
        return
    for j in see.joints:
        arm = getattr(control_info[j], "armature", None)
        if arm is None or not arm > 0:
            raise ValueError(f"series_elastic needs a positive armature on {j} for the stability bound")
        for name, ch in see.channels.items():
            k_max = safety * arm * (2.0 * fps) ** 2
            if ch.k_nm_per_rad > k_max or ch.damping_nms_per_rad / (arm * fps) > 0.5:
                raise ValueError(f"series_elastic {name} on {j}: k {ch.k_nm_per_rad:.0f} N m/rad (limit {k_max:.0f}) / "
                                 f"c_T {ch.damping_nms_per_rad:.2f} too stiff for {fps:.0f} Hz explicit coupling")
    if getattr(see, "srs", None) is not None:
        # candidate 2026-12-20: the active short-range stiffness is a second explicit spring on the joint; keep the sum with
        # the stiffest tendon inside the same bound (smallest armature of the group). Numerical guard, reported as such.
        arm = min(float(control_info[j].armature) for j in see.joints)
        k_left = safety * arm * (2.0 * fps) ** 2 - max(ch.k_nm_per_rad for ch in see.channels.values())
        if not k_left > 0:
            raise ValueError("series_elastic: no stability margin left for active_short_range_stiffness")
        see.srs_kmax = k_left

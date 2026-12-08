"""human_model_v4.2 sphere-contact foot: design rule and parameters (the ONE place the foot geometry is set).

Copied from output/261208/e02_sphere_foot_candidate/scripts/foot_design.py (reviewed 12-08; same rule, same defaults).
build_assets.py reads R_HEEL, R_MET, R_TOE, OBLIQ, ANKLE_BOX_RAISE, TOE_BOX_RAISE, TOE_BOX_TRIM_REAR and MET_MODE from here,
writes every v4.2 USD / MJCF and records them in assets/build_manifest.json. To tweak the foot (e.g. raise the boxes above
the 40 mm combined contact offset), change a constant here and rerun build_assets.py; nothing else holds foot numbers.

All positions are in the BODY frame of L/R_Ankle or L/R_Toe (MJCF convention = USD body frame; at the zero pose every body
frame is axis-aligned with the world: x forward, y left, z up). The design is derived from the current (fixed, 12-06) box
foot in the MJCF so that it follows the box exactly, including the left/right differences of the boxes.

Rule (per foot, 6 spheres; layout of OpenCap / Falisse et al. 2019 mapped onto this model's two foot bodies):
  Ankle body (calcaneus + metatarsals up to the MTP joint)
    heel_med, heel_lat   r = R_HEEL. Rear extremity = box rear face, outer extremities = box medial / lateral faces,
                         bottom = box sole plane. Two heel spheres instead of OpenCap's single s1 so the heel keeps a
                         medio-lateral base at heel strike (the subtalar joint is free +-20 deg).
    met_med, met_lat     1st / 5th metatarsal heads (OpenCap s2 / s3). Default met_mode "mtp": each sphere is CONCENTRIC with
                         the MTP joint axis (centre on the L/R_Toe_y axis line through the toe-body origin), radius = height
                         of that axis above the sole (L 14.5 mm, R 17.1 mm), side extremities = box sides. Rotating the toe
                         joint then leaves these spheres in place, so at heel rise the forefoot rolls on the MT heads with
                         no lift-off (continuous forefoot rocker); OpenSim ToyLanding puts its ball_big_toe sphere (r 20 mm)
                         ~5 mm from the toes origin in the same way. met_mode "opencap": r = R_MET, met_med front extremity
                         = ankle-box front face, met_lat set back by OBLIQ x ML distance (OpenCap s2 -> s3: 15.4 mm back
                         over 80.4 mm, 0.19); these spheres sit 30-40 mm behind the MTP axis and lift at heel rise.
  Toe body
    toe_med, toe_lat     r = R_TOE (hallux / lateral toes, OpenCap s5 / s6). toe_med front extremity = toe-box front face,
                         same side / bottom rule, toe_lat set back by OBLIQ x ML distance (OpenCap s5 -> s6: 0.19).
  Boxes (kept as colliders for foot-foot / foot-shank self-collision and extreme poses; visual boxes are not changed):
    ankle box  bottom face raised by R_HEEL (30 mm, above the 20 mm PhysX contact_offset), other faces unchanged.
    toe box    (rev 12-08 after review) bottom face raised by TOE_BOX_RAISE = 25 mm (> 20 mm contact_offset, so a flat foot
               creates no zero-force box-ground pairs) and rear face trimmed to the MTP joint origin (toe-frame x = 0). The
               15 mm raise / untrimmed box reached the ground at 17-18 deg of toe extension with the ankle body flat (the
               medial rear corner is ~50 mm from the oblique MTP axis); 25 mm + trim moves that to 47-48 deg
               (scratch check in README). Top, sides and front unchanged (toe-top self-collision cover kept).
Sphere bottoms are exactly on the old box sole plane, so the flat-foot sole plane, foot length (heel rear to toe front) and
heel rear position are unchanged by construction; the contact points move inward by the radii (reported by the checks).
"""
import xml.etree.ElementTree as ET
import numpy as np

R_HEEL, R_MET, R_TOE = 0.030, 0.020, 0.015     # sphere radii (m); R_MET is used only by MET_MODE "opencap"
OBLIQ = 0.19                                     # lateral sphere set-back per medio-lateral distance (OpenCap s5 -> s6)
MET_MODE = "mtp"                                 # met spheres concentric with the MTP axis (reviewed choice)
ANKLE_BOX_RAISE = None                           # ankle-box sole raise (m); None = the largest ankle sphere radius (30 mm)
TOE_BOX_RAISE = 0.025                            # toe-box sole raise (m), at least the largest toe sphere radius
TOE_BOX_TRIM_REAR = True                         # toe-box rear face cut back to the MTP joint origin (toe x = 0)
ORDER = ("heel_med", "heel_lat", "met_med", "met_lat", "toe_med", "toe_lat")


def toe_axis(xml_path):
    root = ET.parse(xml_path).getroot()
    return {s: np.fromstring([j for j in root.iter("joint") if j.get("name") == f"{s}_Toe_y"][0].get("axis"), sep=" ") for s in "LR"}


def box_geoms(xml_path):
    """Return {side: {'Ankle': (pos, half), 'Toe': (pos, half), 'toe_pos_in_ankle': p}} from the MJCF (box per body)."""
    root = ET.parse(xml_path).getroot()
    bodies = {b.get("name"): b for b in root.iter("body")}
    out = {}
    for s in "LR":
        d = {}
        for part in ("Ankle", "Toe"):
            g = [g for g in bodies[f"{s}_{part}"].findall("geom") if g.get("type") == "box"][0]
            d[part] = (np.fromstring(g.get("pos"), sep=" "), np.fromstring(g.get("size"), sep=" "))
        d["toe_pos_in_ankle"] = np.fromstring(bodies[f"{s}_Toe"].get("pos"), sep=" ")
        out[s] = d
    return out


def design(xml_path, r_heel=R_HEEL, r_met=R_MET, r_toe=R_TOE, obliq=OBLIQ, raise_box=True, met_mode=MET_MODE,
           toe_box_raise=TOE_BOX_RAISE, toe_box_trim_rear=TOE_BOX_TRIM_REAR, ankle_box_raise=ANKLE_BOX_RAISE):
    """Spheres and raised boxes per side. Returns dict side -> {'spheres': [...], 'boxes': {...}, 'sole': {...}}."""
    boxes = box_geoms(xml_path); axes = toe_axis(xml_path)
    res = {}
    for s in "LR":
        med = -1.0 if s == "L" else 1.0          # medial direction in y (left foot: medial = -y; right foot: medial = +y)
        sph, rb, sole = [], {}, {}
        for part, pairs in (("Ankle", (("heel", r_heel, "rear"), ("met", r_met, "front"))), ("Toe", (("toe", r_toe, "front"),))):
            c, h = boxes[s][part]
            xr, xf = c[0] - h[0], c[0] + h[0]
            zs = c[2] - h[2]
            y_med, y_lat = c[1] + med * h[1], c[1] - med * h[1]
            sole[part] = zs
            for name, r, end in pairs:
                ym, yl = y_med - med * r, y_lat + med * r            # centres r inside the medial / lateral faces
                z = zs + r
                if name == "met" and met_mode == "mtp":              # concentric with the MTP axis
                    t = boxes[s]["toe_pos_in_ankle"]; ax = axes[s]
                    assert abs(ax[2]) < 1e-9
                    r = float(t[2] - zs); z = t[2]
                    ym, yl = y_med - med * r, y_lat + med * r
                    xm, xl = (t[0] + (y - t[1]) * ax[0] / ax[1] for y in (ym, yl))
                    sph.append(dict(body=f"{s}_{part}", name=f"{name}_med", r=r, pos=[xm, ym, z]))
                    sph.append(dict(body=f"{s}_{part}", name=f"{name}_lat", r=r, pos=[xl, yl, z]))
                    continue
                if end == "rear":                                    # both heel spheres touch the rear face
                    xm = xl = xr + r
                else:                                                # medial touches the front face, lateral set back
                    xm = xf - r
                    xl = xm - obliq * abs(ym - yl)
                sph.append(dict(body=f"{s}_{part}", name=f"{name}_med", r=r, pos=[xm, ym, z]))
                sph.append(dict(body=f"{s}_{part}", name=f"{name}_lat", r=r, pos=[xl, yl, z]))
            dz = max(x["r"] for x in sph if x["body"] == f"{s}_{part}") if raise_box else 0.0
            if part == "Ankle" and raise_box and ankle_box_raise is not None:
                dz = max(dz, ankle_box_raise)
            x0, x1 = c[0] - h[0], c[0] + h[0]
            if part == "Toe" and raise_box:
                dz = max(dz, toe_box_raise)
                if toe_box_trim_rear:
                    x0 = max(x0, 0.0)                                # rear face at the MTP joint origin
            rb[part] = dict(pos=[(x0 + x1) / 2, c[1], c[2] + dz / 2], half=[(x1 - x0) / 2, h[1], h[2] - dz / 2], raised_by=dz,
                            rear_trimmed_to=x0 if x0 != c[0] - h[0] else None, orig_pos=c.tolist(), orig_half=h.tolist())
        res[s] = dict(spheres=sph, boxes=rb, sole_z_body=sole, toe_pos_in_ankle=boxes[s]["toe_pos_in_ankle"].tolist())
    return res

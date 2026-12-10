"""Motion/character library adapter. All Quaternius 'Universal' packs share ONE skeleton (identical rest pose, verified to
1e-6) but UAL1 names the bones DEF-* (Rigify style) and UAL2/mannequins name them UE5 style (pelvis, thigh_l...).
We keep the DEF-* names as the project standard and rename UE channels on load, so every clip of every pack drives every
character. Hard-fails if a rest-pose mismatch is found (then a real retarget would be needed, never a silent wrong pose)."""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
UAL1 = os.path.join(ROOT, "assets", "ual", "Animation Library[Standard]", "Godot", "AnimationLibrary_Godot_Standard.glb")
UAL2_DIR = os.path.join(ROOT, "assets", "ual2", "Universal Animation Library 2 [Standard]")
UAL2 = os.path.join(UAL2_DIR, "Unreal-Godot", "UAL2_Standard.glb")
FEMALE = os.path.join(UAL2_DIR, "Female Mannequin", "Unreal-Godot", "Mannequin_F.glb")
LIBRARIES = [UAL2]                      # extra clip packs (UAL1 is the base, loaded by the director)

_FIXED = {"pelvis": "DEF-hips", "spine_01": "DEF-spine.001", "spine_02": "DEF-spine.002", "spine_03": "DEF-spine.003",
          "neck_01": "DEF-neck", "Head": "DEF-head", "root": "root"}
_LIMB = {"clavicle": "shoulder", "upperarm": "upper_arm", "lowerarm": "forearm", "hand": "hand", "thigh": "thigh",
         "calf": "shin", "foot": "foot", "ball": "toe"}


def ue_to_def(n):
    """UE5-style bone name -> DEF-* name; None for bones the DEF rig does not have (finger leaf bones, IK helpers)."""
    if n in _FIXED:
        return _FIXED[n]
    m = re.match(r"(index|middle|ring|pinky)_0([123])_([lr])$", n)
    if m:
        return f"DEF-f_{m.group(1)}.0{m.group(2)}.{m.group(3).upper()}"
    m = re.match(r"thumb_0([123])_([lr])$", n)
    if m:
        return f"DEF-thumb.0{m.group(1)}.{m.group(2).upper()}"
    m = re.match(r"(clavicle|upperarm|lowerarm|hand|thigh|calf|foot|ball)_([lr])$", n)
    if m:
        return f"DEF-{_LIMB[m.group(1)]}.{m.group(2).upper()}"
    return None


def rename_path(path):
    """pose.bones["thigh_l"].rotation_quaternion -> pose.bones["DEF-thigh.L"].rotation_quaternion (None = drop channel)."""
    m = re.match(r'pose\.bones\["([^"]+)"\](.*)$', path)
    if not m:
        return path
    nn = ue_to_def(m.group(1))
    return None if nn is None else f'pose.bones["{nn}"]{m.group(2)}'


def check_same_rig(src_arm, dst_arm, tol=1e-3, pos_tol=None):
    """Every DEF bone must exist (under its UE name) in src with an identical rest ORIENTATION (and, unless pos_tol is
    given for a different body shape, identical rest position)."""
    miss, worst = [], 0.0
    inv = {}
    for b in src_arm.data.bones:
        d = ue_to_def(b.name)
        if d:
            inv[d] = b
    for b in dst_arm.data.bones:
        if b.name not in inv:
            miss.append(b.name); continue
        ma, mb = b.matrix_local, inv[b.name].matrix_local
        n = 3 if pos_tol is not None else 4
        worst = max(worst, max(abs(ma[i][j] - mb[i][j]) for i in range(3) for j in range(n)))
        if pos_tol is not None:
            worst_pos = max(abs(ma[i][3] - mb[i][3]) for i in range(3))
            if worst_pos > pos_tol:
                miss.append(f"{b.name} moved {worst_pos:.2f} m")
    if miss or worst > tol:
        raise RuntimeError(f"clip pack rig does not match the DEF rig (missing {miss[:5]}, worst rest diff {worst:.4f}); a real retarget is required")
    return worst


def import_pack(bpy, path, dst_arm, clip_cls):
    """Import a clip pack glb, return {clip_name: Clip with DEF-named channels}; removes the imported rig/mesh again."""
    before, before_a = set(bpy.data.objects), set(bpy.data.actions)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    arm = next(o for o in new if o.type == "ARMATURE")
    check_same_rig(arm, dst_arm)
    out = {}
    for a in [a for a in bpy.data.actions if a not in before_a]:
        if a.name.startswith("A_TPose"):
            continue
        c = clip_cls(a)
        c.fc = {(rename_path(p), i): f for (p, i), f in c.fc.items() if rename_path(p) is not None}
        if not c.fc:
            raise RuntimeError(f"clip {a.name}: no channel maps onto the DEF rig")
        out[a.name] = c
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    return out


class Adapted:
    """A Clip seen through a body with slightly different rest orientations (female shoulders): the same armature-space
    motion is reproduced by conjugating each local rotation with the constant rest difference D (q' = D q D^-1)."""
    def __init__(self, clip, adapt):
        self.clip, self.adapt = clip, adapt
        self.start, self.end, self.len, self.fc = clip.start, clip.end, clip.len, clip.fc

    def sample(self, t, loop):
        s = self.clip.sample(t, loop)
        from mathutils import Quaternion
        for bone, (D, Di) in self.adapt.items():
            p = f'pose.bones["{bone}"].rotation_quaternion'
            if (p, 0) in s:
                q = D @ Quaternion([s[(p, i)] for i in range(4)]) @ Di
                for i in range(4):
                    s[(p, i)] = q[i]
        return s


def rest_adapter(male_arm, other_arm, min_deg=0.3):
    """{DEF bone: (D, D^-1)} for bones whose rest orientation differs between the base (male) rig and another body."""
    import math
    inv = {ue_to_def(b.name) or b.name: b for b in other_arm.data.bones}
    out = {}
    for b in male_arm.data.bones:
        o = inv.get(b.name)
        if o is None:
            continue
        rm, ro = b.matrix_local.to_quaternion(), o.matrix_local.to_quaternion()
        D = ro.inverted() @ rm
        ang = 2 * math.degrees(math.acos(min(1.0, abs(D.w))))
        if ang > min_deg:
            out[b.name] = (D, D.inverted())
    return out


def import_female(bpy, dst_arm):
    """Female mannequin (UE bone names) renamed onto the DEF names so it is driven by the same clips (via Adapted).
    Returns (arm, mesh, new_objs, adapt)."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=FEMALE)
    for o in [o for o in bpy.data.objects if o not in before and o.name.startswith("Icosphere")]:
        bpy.data.objects.remove(o, do_unlink=True)
    new = [o for o in bpy.data.objects if o not in before]
    arm = next(o for o in new if o.type == "ARMATURE")
    mesh = next(o for o in new if o.type == "MESH" and len(o.vertex_groups) > 0)
    check_same_rig(arm, dst_arm, tol=0.2, pos_tol=0.25)  # different body proportions, near-identical bone orientations
    adapt = rest_adapter(dst_arm, arm)                   # computed from the UE names, before renaming
    for b in list(arm.data.bones):
        nn = ue_to_def(b.name)
        if nn and nn != b.name:
            b.name = nn
    for vg in mesh.vertex_groups:                       # vertex groups follow bone renames in Blender; enforce it anyway
        nn = ue_to_def(vg.name)
        if nn and nn != vg.name:
            vg.name = nn
    bad = [vg.name for vg in mesh.vertex_groups if vg.name not in arm.data.bones]
    if bad:
        raise RuntimeError(f"female mannequin: vertex groups without bones after rename: {bad[:5]}")
    return arm, mesh, new, adapt

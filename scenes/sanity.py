"""Self-correcting sanity helpers shared by director (auto-fix at build) and qa (hard gate).
Facing is MEASURED from the rig (toe minus foot), never assumed."""
import math
from mathutils import Vector

AX = {"+X": (1, 0), "-X": (-1, 0), "+Y": (0, 1), "-Y": (0, -1)}

def facing_world(arm):
    """Horizontal world direction the character is facing (toes relative to feet), or None if degenerate."""
    v = Vector((0, 0, 0))
    for s in "LR":
        f = arm.matrix_world @ arm.pose.bones[f"DEF-foot.{s}"].head
        t = arm.matrix_world @ arm.pose.bones[f"DEF-toe.{s}"].head
        v += t - f
    v.z = 0
    return v.normalized() if v.length > 1e-5 else None

def facing_local(bpy, sc, arm, root, frame=1):
    sc.frame_set(frame); bpy.context.view_layer.update()
    v = facing_world(arm)
    if v is None:
        raise RuntimeError("cannot measure character facing (toes degenerate)")
    v = root.matrix_world.inverted().to_3x3() @ v
    v.z = 0
    return v.normalized()

def ride_yaw(bpy, sc, arm, root, prop_axis, extra_deg=0.0):
    """Root yaw (radians, in the prop's local frame) that makes the character face the prop's forward."""
    cf = facing_local(bpy, sc, arm, root)
    pf = AX[prop_axis]
    return math.atan2(pf[1], pf[0]) - math.atan2(cf.y, cf.x) + math.radians(extra_deg)

def prop_bbox(obj):
    pts = []
    stack = [obj]
    while stack:
        o = stack.pop(); stack.extend(o.children)
        if o.type == "MESH":
            pts += [o.matrix_world @ Vector(c) for c in o.bound_box]
    if not pts:
        raise RuntimeError(f"prop {obj.name} has no mesh")
    return (Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
            Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))))


def ground_snap(bpy, top, z_expect=0.0, snap=True, tol=0.02, hard=0.05):
    """Prop must rest at z_expect. Auto-snap if off (snap=True); hard-fail if still off by > hard."""
    bpy.context.view_layer.update()
    lo, _ = prop_bbox(top)
    d = lo.z - z_expect
    if abs(d) > tol and snap:
        top.location.z -= d
        bpy.context.view_layer.update()
        lo, _ = prop_bbox(top); d = lo.z - z_expect
    if abs(d) > hard:
        raise RuntimeError(f"prop {top.name!r} {'floats' if d > 0 else 'sinks'} {abs(d):.2f} m and could not be grounded")
    return d

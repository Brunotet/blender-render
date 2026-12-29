"""Dump the rest skeleton of the character rig (bone heads, tails, rest matrices, parents) and the names of the library clips, as JSON.
The motion synthesiser (scenes/motion_synth.py) retargets agent-authored poses onto exactly this skeleton, offline, with numpy only.
    python scenes/rigdump.py out.json          (needs bpy; run by the `frames` workflow)"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bpy
import mocap

GLB = os.path.join(HERE, "..", "assets", "ual", "Animation Library[Standard]", "Godot", "AnimationLibrary_Godot_Standard.glb")


def main(out):
    bpy.ops.import_scene.gltf(filepath=GLB)
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if len(arms) != 1:
        sys.exit(f"FATAL: expected one armature in the library file, found {len(arms)}")
    arm = arms[0]
    rest = mocap.rest_from_armature(arm)
    res = dict(armature=arm.name, scale=list(arm.scale), bones=rest, bone_names=[b.name for b in arm.data.bones],
               actions=sorted(a.name for a in bpy.data.actions),
               hands={b.name: dict(head=list(b.head_local), tail=list(b.tail_local)) for b in arm.data.bones if "hand" in b.name.lower() or "palm" in b.name.lower()})
    with open(out, "w") as f:
        json.dump(res, f)
    print(f"rest skeleton: {len(rest)} bones, {len(res['actions'])} actions -> {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "rig_rest.json")

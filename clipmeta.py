"""Clip analyser: reads every library clip (Quaternius UAL1 + UAL2, all CC0), poses the rig frame by frame and measures WHEN
things happen, so sound and camera effects can be placed on the real motion instead of on a guessed rhythm.
  plants : seconds (clip time) at which a foot lands (heel strike / toe-down)
  hits   : seconds at which a strike, impact or release happens (hand speed peak, body hit, ground impact, throw)
  len    : clip length in seconds, loop: bool
Output scenes/clipmeta.json (library is fixed data, regenerate only when a pack is added):
  ../venv/bin/python clipmeta.py          (needs bpy; runs offline)
Hard-fails when a clip cannot be analysed (never writes a partial table)."""
import json, math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scenes"))
OUT = os.path.join(HERE, "scenes", "clipmeta.json")
FPS = 30.0

STRIKE = re.compile(r"punch|jab|cross|hook|sword|melee|slash|kick|throw|shoot|spell|attack|chop|swing|hit|slam|smash", re.I)
REACT = re.compile(r"^Hit_|Knockback|Shield_Break|Death", re.I)


def _set_pose(arm, sample):
    for (path, i), v in sample.items():
        m = re.match(r'pose\.bones\["([^"]+)"\]\.(\w+)$', path)
        if not m:
            continue
        pb = arm.pose.bones.get(m.group(1))
        if pb is None:
            continue
        getattr(pb, m.group(2))[i] = v


def analyse(bpy, arm, clip, name):
    sec = clip.len / float(bpy.context.scene.render.fps)          # clip frames -> seconds (glTF import keeps seconds at the scene fps)
    n = max(3, int(round(sec * FPS)) + 1)
    ts = [clip.start + (clip.len * k / (n - 1)) for k in range(n)]
    feet = [arm.pose.bones.get(b) for b in ("DEF-foot.L", "DEF-foot.R")]
    toes = [arm.pose.bones.get(b) for b in ("DEF-toe.L", "DEF-toe.R")]
    hands = [arm.pose.bones.get(b) for b in ("DEF-hand.L", "DEF-hand.R")]
    hips = arm.pose.bones.get("DEF-hips")
    if None in feet or None in hands or hips is None:
        raise RuntimeError(f"{name}: rig bones missing for analysis")
    zs = [[], []]; hp = [[], []]; hz = []
    for t in ts:
        _set_pose(arm, clip.sample(t, False))
        bpy.context.view_layer.update()
        for k in (0, 1):
            p = toes[k].head if toes[k] is not None else feet[k].tail
            zs[k].append(p.z)
            hp[k].append((hands[k].tail.x, hands[k].tail.y, hands[k].tail.z))
        hz.append(hips.head.z)
    dt = sec / (n - 1)
    plants = []
    for k in (0, 1):
        z = zs[k]
        lo, hi = min(z), max(z)
        if hi - lo < 0.07:
            continue                                   # foot never leaves the floor: not a stepping clip
        thr = lo + 0.045
        prev_air, last = False, -9.0
        for i, v in enumerate(z):
            air = v > thr
            if prev_air and not air:
                tt = i * dt
                if tt - last > 0.16:
                    plants.append(round(tt, 3)); last = tt
            prev_air = air
    plants.sort()
    hits = []
    speed = []
    for k in (0, 1):
        sp = [0.0]
        for i in range(1, n):
            sp.append(math.dist(hp[k][i], hp[k][i - 1]) / dt)
        speed.append(sp)
    if REACT.search(name):
        if name.startswith("Death"):
            j = min(range(n), key=lambda i: hz[i])
            hits.append(round(j * dt, 3))
        else:
            hits.append(round(min(0.12, sec * 0.2), 3))
    elif STRIKE.search(name):
        both = [max(speed[0][i], speed[1][i]) for i in range(n)]
        top = max(both)
        if top > 2.0:
            last = -9.0
            for i in range(1, n - 1):
                if both[i] >= 0.6 * top and both[i] >= both[i - 1] and both[i] >= both[i + 1] and i * dt - last > 0.25:
                    hits.append(round(i * dt, 3)); last = i * dt
    if (STRIKE.search(name) or re.search(r"Shield_OneShot|Shield_Dash|NinjaJump_Start", name)) and not hits:
        hits.append(round(sec * 0.3, 3))                 # a strike with no clear hand-speed peak (pistol, spell): early in the clip
    if re.search(r"Land|Roll|Slide_Exit|ClimbUp", name) and not plants:
        hits.append(round(min(0.25, sec * 0.3), 3))
    return dict(len=round(sec, 3), plants=plants, hits=hits)


def main():
    import bpy
    import clipbank, posebake
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not os.path.exists(clipbank.UAL1):
        raise FileNotFoundError(clipbank.UAL1)
    before, before_a = set(bpy.data.objects), set(bpy.data.actions)
    bpy.ops.import_scene.gltf(filepath=clipbank.UAL1)
    arm = next(o for o in bpy.data.objects if o not in before and o.type == "ARMATURE")
    clips = {a.name: posebake.Clip(a) for a in bpy.data.actions if a not in before_a and a.name != "A_TPose"}
    for pack in clipbank.LIBRARIES:
        clips.update(clipbank.import_pack(bpy, pack, arm, posebake.Clip))
    for n_, c_ in clips.items():
        if n_.endswith("_RM"):
            c_.fc = {k: f for k, f in c_.fc.items() if k[0] != 'pose.bones["root"].location'}
    arm.rotation_mode = "XYZ"
    out = {}
    for name, c in sorted(clips.items()):
        m = analyse(bpy, arm, c, name)
        m["loop"] = name.endswith("_Loop")
        out[name] = m
    if not out:
        raise RuntimeError("no clips analysed")
    json.dump(out, open(OUT, "w"), indent=0, sort_keys=True)
    stepping = sum(1 for v in out.values() if v["plants"])
    striking = sum(1 for v in out.values() if v["hits"])
    print(f"clipmeta: {len(out)} clips, {stepping} with footfalls, {striking} with impacts -> {OUT}")


if __name__ == "__main__":
    main()

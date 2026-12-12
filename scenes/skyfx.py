"""Time-of-day for the whole video: every shot may name a "time" (day, overcast, sunrise, dusk, night) and the world sky,
sun/moon lamp, exposure and warm practical lights switch at the shot cut (keyframed, one frame step, no blending).
Skies: CC0 HDRI (assets/sky, provenance-gated, see sky.py) or fully procedural (Nishita physical sky for low sun, a star/moon
night sky) so any time of day works without extra downloads. Night is dark blue but readable (moon key + exposure lift)."""
import copy
import math
import numpy as np

PRESETS = {
    "day":      dict(sky=dict(type="hdri", name="clear_day"), strength=1.0, exposure=0.0,
                     sun=dict(elev=52, az=35, color=(1.0, 0.96, 0.88), energy=3.2)),
    "overcast": dict(sky=dict(type="hdri", name="overcast"), strength=1.1, exposure=0.1,
                     sun=dict(elev=60, az=35, color=(0.9, 0.93, 1.0), energy=0.7)),
    "sunrise":  dict(sky=dict(type="nishita", elev=7, az=100), strength=0.6, exposure=0.0,
                     sun=dict(elev=7, az=100, color=(1.0, 0.55, 0.26), energy=7.0)),
    "dusk":     dict(sky=dict(type="nishita", elev=4, az=255), strength=0.7, exposure=0.1,
                     sun=dict(elev=4, az=255, color=(1.0, 0.45, 0.22), energy=6.0)),
    "night":    dict(sky=dict(type="night", elev=38, az=215), strength=1.0, exposure=0.5,
                     sun=dict(elev=38, az=215, color=(0.38, 0.52, 1.0), energy=0.5)),
}
ALIASES = {"dawn": "sunrise", "morning": "sunrise", "noon": "day", "afternoon": "day", "sunset": "dusk", "evening": "dusk",
           "twilight": "dusk", "midnight": "night", "clear": "day", "daylight": "day", "cloudy": "overcast"}


def resolve(name):
    n = ALIASES.get(str(name).lower(), str(name).lower())
    if n not in PRESETS:
        raise ValueError(f"unknown time of day {name!r} (have {sorted(PRESETS)} + aliases {sorted(ALIASES)})")
    return n


def sun_vec(elev, az):
    e, a = math.radians(elev), math.radians(az)
    return (math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e))   # az clockwise from +Y, as Blender's sky node


def _link(nt, a, b):
    nt.links.new(a, b)


def _night(nt, elev, az):
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nrm = nt.nodes.new("ShaderNodeVectorMath"); nrm.operation = "NORMALIZE"; _link(nt, tc.outputs["Generated"], nrm.inputs[0])
    sep = nt.nodes.new("ShaderNodeSeparateXYZ"); _link(nt, nrm.outputs[0], sep.inputs[0])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0; ramp.color_ramp.elements[0].color = (0.018, 0.028, 0.070, 1)
    ramp.color_ramp.elements[1].position = 1.0; ramp.color_ramp.elements[1].color = (0.002, 0.004, 0.018, 1)
    e = ramp.color_ramp.elements.new(0.3); e.color = (0.007, 0.013, 0.040, 1)
    clampz = nt.nodes.new("ShaderNodeClamp"); _link(nt, sep.outputs["Z"], clampz.inputs[0])
    _link(nt, clampz.outputs[0], ramp.inputs[0])
    # stars
    nz = nt.nodes.new("ShaderNodeTexNoise"); nz.noise_dimensions = "3D"; nz.inputs["Scale"].default_value = 420.0
    nz.inputs["Detail"].default_value = 0.0; nz.inputs["Roughness"].default_value = 0.5
    _link(nt, nrm.outputs[0], nz.inputs["Vector"])
    st = nt.nodes.new("ShaderNodeMapRange"); st.inputs["From Min"].default_value = 0.845; st.inputs["From Max"].default_value = 0.865
    _link(nt, nz.outputs["Fac"], st.inputs["Value"])
    fade = nt.nodes.new("ShaderNodeMapRange"); fade.inputs["From Min"].default_value = 0.02; fade.inputs["From Max"].default_value = 0.30
    _link(nt, sep.outputs["Z"], fade.inputs["Value"])
    sm = nt.nodes.new("ShaderNodeMath"); sm.operation = "MULTIPLY"; _link(nt, st.outputs[0], sm.inputs[0]); _link(nt, fade.outputs[0], sm.inputs[1])
    sb = nt.nodes.new("ShaderNodeMath"); sb.operation = "MULTIPLY"; sb.inputs[1].default_value = 1.4; _link(nt, sm.outputs[0], sb.inputs[0])
    # moon disc + halo
    mv = sun_vec(elev, az)
    dot = nt.nodes.new("ShaderNodeVectorMath"); dot.operation = "DOT_PRODUCT"; dot.inputs[1].default_value = mv
    _link(nt, nrm.outputs[0], dot.inputs[0])
    r = math.radians(2.4)
    disc = nt.nodes.new("ShaderNodeMapRange"); disc.inputs["From Min"].default_value = math.cos(r * 1.25); disc.inputs["From Max"].default_value = math.cos(r)
    _link(nt, dot.outputs["Value"], disc.inputs["Value"])
    dm = nt.nodes.new("ShaderNodeMath"); dm.operation = "MULTIPLY"; dm.inputs[1].default_value = 14.0; _link(nt, disc.outputs[0], dm.inputs[0])
    pos = nt.nodes.new("ShaderNodeMath"); pos.operation = "MAXIMUM"; pos.inputs[1].default_value = 0.0; _link(nt, dot.outputs["Value"], pos.inputs[0])
    hp = nt.nodes.new("ShaderNodeMath"); hp.operation = "POWER"; hp.inputs[1].default_value = 90.0; _link(nt, pos.outputs[0], hp.inputs[0])
    hm = nt.nodes.new("ShaderNodeMath"); hm.operation = "MULTIPLY"; hm.inputs[1].default_value = 0.6; _link(nt, hp.outputs[0], hm.inputs[0])
    msum = nt.nodes.new("ShaderNodeMath"); msum.operation = "ADD"; _link(nt, dm.outputs[0], msum.inputs[0]); _link(nt, hm.outputs[0], msum.inputs[1])
    tot = nt.nodes.new("ShaderNodeMath"); tot.operation = "ADD"; _link(nt, msum.outputs[0], tot.inputs[0]); _link(nt, sb.outputs[0], tot.inputs[1])
    glow = nt.nodes.new("ShaderNodeMix"); glow.data_type = "RGBA"; glow.blend_type = "ADD"; glow.inputs[0].default_value = 1.0
    _link(nt, ramp.outputs["Color"], glow.inputs[6])
    col = nt.nodes.new("ShaderNodeMix"); col.data_type = "RGBA"; col.blend_type = "MULTIPLY"; col.inputs[0].default_value = 1.0
    col.inputs[7].default_value = (0.86, 0.92, 1.0, 1.0); _link(nt, tot.outputs[0], col.inputs[6])
    _link(nt, col.outputs[2], glow.inputs[7])
    return glow.outputs[2]


def _nishita(nt, elev, az):
    sk = nt.nodes.new("ShaderNodeTexSky"); sk.sky_type = "SINGLE_SCATTERING"
    sk.sun_elevation = math.radians(elev); sk.sun_rotation = math.radians(az)
    sk.sun_disc = True; sk.sun_intensity = 1.0; sk.altitude = 0.0
    for nm, v in (("aerosol_density", 2.5), ("dust_density", 2.5)):    # more aerosol = warmer, redder horizon glow (property name differs by Blender version)
        if hasattr(sk, nm):
            setattr(sk, nm, v)
    return sk.outputs[0]


def _hdri(bpy, nt, name, rot, root):
    import sky as _sky
    path, _prov = _sky.check(name, root)
    env = nt.nodes.new("ShaderNodeTexEnvironment"); env.image = bpy.data.images.load(path)
    tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value[2] = math.radians(rot)
    _link(nt, tc.outputs["Generated"], mp.inputs["Vector"]); _link(nt, mp.outputs["Vector"], env.inputs["Vector"])
    return env.outputs["Color"]


def _key(owner, prop, frame, value, idx=None):
    if idx is None:
        setattr(owner, prop, value); owner.keyframe_insert(prop, frame=frame)
    else:
        getattr(owner, prop)[idx] = value; owner.keyframe_insert(prop, index=idx, frame=frame)


def build(bpy, sc, shots, lights=(), root="assets/sky"):
    """shots: [{"f0":int,"f1":int,"time":name or None}] -> world + sun lamp + practical lights keyed per shot.
    Returns {"times":[...], "sun": lamp object}."""
    resolved = []
    for sh in shots:
        n = resolve(sh.get("time") or "day")
        env = copy.deepcopy(PRESETS[n])
        if "sun_az" in sh or "sun_elev" in sh:               # per-shot sun position (the story compiler picks it over the lowest horizon)
            az, el = float(sh.get("sun_az", env["sun"]["az"])), float(sh.get("sun_elev", env["sun"]["elev"]))
            env["sun"].update(az=az, elev=el)
            if env["sky"]["type"] == "nishita":              # the glow stays low on the horizon (real dawn colours); only the key lamp may stand higher to clear a rim
                env["sky"] = dict(env["sky"], az=az)
            elif env["sky"]["type"] == "night":
                env["sky"] = dict(env["sky"], az=az, elev=el)
        resolved.append(dict(sh, name=n, env=env))
    keys, order = {}, []
    for r in resolved:                                     # unique skies (hdri by name; procedural by params)
        k = tuple(sorted(r["env"]["sky"].items()))
        if k not in keys:
            keys[k] = len(order); order.append(r["env"]["sky"])
        r["sky_i"] = keys[k]
    w = bpy.data.worlds.new("world_tod"); w.use_nodes = True
    nt = w.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld"); bg = nt.nodes.new("ShaderNodeBackground")
    cols = []
    for s in order:
        if s["type"] == "hdri": cols.append(_hdri(bpy, nt, s["name"], s.get("rot", 0.0), root))
        elif s["type"] == "nishita": cols.append(_nishita(nt, s["elev"], s["az"]))
        elif s["type"] == "night": cols.append(_night(nt, s["elev"], s["az"]))
        else: raise ValueError(f"unknown sky type {s['type']!r}")
    chain, mixes = cols[0], []
    for i in range(1, len(cols)):
        m = nt.nodes.new("ShaderNodeMix"); m.data_type = "RGBA"; m.blend_type = "MIX"; m.inputs[0].default_value = 0.0
        _link(nt, chain, m.inputs[6]); _link(nt, cols[i], m.inputs[7]); chain = m.outputs[2]; mixes.append((i, m))
    _link(nt, chain, bg.inputs["Color"]); _link(nt, bg.outputs["Background"], out.inputs["Surface"])
    sc.world = w
    bpy.ops.object.light_add(type="SUN")
    sun = bpy.context.object; sun.name = "sun_key"; sun.data.angle = math.radians(2.5)
    sun.rotation_mode = "XYZ"
    for r in resolved:
        e, sp = r["env"], r["env"]["sun"]
        d = -__import__("mathutils").Vector(sun_vec(sp["elev"], sp["az"]))
        rot = d.to_track_quat("-Z", "Y").to_euler()
        for f in (r["f0"], r["f1"]):
            for i, m in mixes:
                m.inputs[0].default_value = 1.0 if r["sky_i"] == i else 0.0; m.inputs[0].keyframe_insert("default_value", frame=f)
            bg.inputs["Strength"].default_value = e["strength"] * r.get("strength", 1.0); bg.inputs["Strength"].keyframe_insert("default_value", frame=f)
            sun.rotation_euler = rot; sun.keyframe_insert("rotation_euler", frame=f)
            sun.data.color = sp["color"]; sun.data.keyframe_insert("color", frame=f)
            sun.data.energy = sp["energy"]; sun.data.keyframe_insert("energy", frame=f)
            sc.view_settings.exposure = e["exposure"] + r.get("exposure", 0.0); sc.view_settings.keyframe_insert("exposure", frame=f)
    objs = []
    for li, L in enumerate(lights):                         # practical lights (lanterns, windows, fires) on only in listed times
        ld = bpy.data.lights.new(f"practical{li}", "POINT"); ld.shadow_soft_size = L.get("radius", 0.25)
        lo = bpy.data.objects.new(f"practical{li}", ld); sc.collection.objects.link(lo); lo.location = L["pos"]
        ld.color = L.get("color", (1.0, 0.68, 0.38))
        on = {resolve(t) for t in L.get("times", ["night", "dusk"])}
        for r in resolved:
            for f in (r["f0"], r["f1"]):
                ld.energy = L.get("energy", 300.0) if r["name"] in on else 0.0
                ld.keyframe_insert("energy", frame=f)
        objs.append(lo)
    return dict(times=[r["name"] for r in resolved], sun=sun, lights=objs)

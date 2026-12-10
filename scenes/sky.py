"""World lighting from a CC0 HDRI (assets/sky/<name>.hdr, fetched by fetch_sky.py). Hard-fails if the file or its
CC0 provenance entry is missing; never falls back silently."""
import json, math, os

def check(name, root="assets/sky"):
    """-> (absolute hdr path, provenance). Hard-fails when the file or its CC0 provenance is missing."""
    path = os.path.join(root, name + ".hdr")
    if not os.path.exists(path):
        raise FileNotFoundError(f"sky {name!r}: {path} missing - run fetch_sky.py")
    prov = json.load(open(os.path.join(root, "PROVENANCE.json"))).get(name)
    if not prov or prov.get("license") != "CC0-1.0":
        raise RuntimeError(f"sky {name!r}: no CC0 provenance entry in {root}/PROVENANCE.json")
    return os.path.abspath(path), prov

def apply(bpy, sc, name, strength=1.0, rotation_deg=0.0, root="assets/sky"):
    path, prov = check(name, root)
    w = bpy.data.worlds.new("sky_" + name); w.use_nodes = True
    nt = w.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld"); bg = nt.nodes.new("ShaderNodeBackground")
    env = nt.nodes.new("ShaderNodeTexEnvironment"); env.image = bpy.data.images.load(path)
    tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value[2] = math.radians(rotation_deg)
    bg.inputs["Strength"].default_value = strength
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"]); nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    sc.world = w
    return prov

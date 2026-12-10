"""Blender terrain mesh from scenes/terrain_core.Terrain: vertex-coloured by slope/height (grass, dirt, rock strata, snow)
with procedural micro-detail. Built from numpy arrays (fast), smooth shaded, hard-fails on NaN heights."""
import math
import numpy as np
import terrain_core as tc

PAL = dict(grass=(0.16, 0.33, 0.09), grass2=(0.26, 0.42, 0.12), dirt=(0.30, 0.21, 0.13),
           rock=(0.40, 0.36, 0.32), rock2=(0.27, 0.25, 0.24), snow=(0.92, 0.94, 0.97))


def colors(T, X, Y, Z):
    e = T.size / (X.shape[0] - 1)
    gy, gx = np.gradient(Z, e)
    slope = np.hypot(gx, gy)
    base = Z.min() if T.kind in ("valley", "cliff_valley") else 0.0
    zr = Z - np.percentile(Z, 20)
    n1 = tc.fbm(X / 7, Y / 7, T.seed + 40, 3); n2 = tc.fbm(X / 31, Y / 31, T.seed + 41, 3)
    P = {k: np.array(v)[None, None, :] for k, v in PAL.items()}
    grass = P["grass"] + (P["grass2"] - P["grass"]) * ((n1 * 0.5 + 0.5)[..., None])
    strata = (0.5 + 0.5 * np.sin(Z * 0.33 + n2 * 5.0 + n1 * 1.5))[..., None]
    rock = P["rock"] + (P["rock2"] - P["rock"]) * strata
    w_rock = tc.smoothstep(0.75, 1.35, slope + 0.2 * n2)[..., None]
    w_dirt = (tc.smoothstep(0.42, 0.85, slope + 0.15 * n1) * (1 - w_rock[..., 0]))[..., None]
    col = grass * (1 - w_rock - w_dirt) + P["dirt"] * w_dirt + rock * w_rock
    if T.s.get("snow", True):
        top = np.percentile(Z, 99.0)
        line = top - 0.30 * (top - np.percentile(Z, 20))
        w_snow = (tc.smoothstep(line, line + 0.12 * (top - line + 1), Z + n2 * 3.0) * (1 - tc.smoothstep(1.1, 1.6, slope)))[..., None]
        col = col * (1 - w_snow) + P["snow"] * w_snow
    return np.clip(col, 0, 1)


def build(bpy, spec):
    T = tc.Terrain(spec)
    n = int(T.s["res"])
    xs = np.linspace(-T.size / 2, T.size / 2, n)
    X, Y = np.meshgrid(xs, xs)
    Z = T.h(X, Y)
    if not np.isfinite(Z).all():
        raise RuntimeError("terrain: non-finite heights")
    col = colors(T, X, Y, Z)
    me = bpy.data.meshes.new("terrain")
    nv = n * n
    me.vertices.add(nv)
    me.vertices.foreach_set("co", np.stack([X, Y, Z], -1).astype(np.float32).ravel())
    idx = np.arange(nv).reshape(n, n)
    quads = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
    nq = len(quads)
    me.loops.add(nq * 4); me.polygons.add(nq)
    me.loops.foreach_set("vertex_index", quads.ravel().astype(np.int32))
    me.polygons.foreach_set("loop_start", (np.arange(nq) * 4).astype(np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(nq, dtype=bool))
    me.update(calc_edges=True)
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    rgba = np.concatenate([col.reshape(-1, 3), np.ones((nv, 1))], 1).astype(np.float32)
    ca.data.foreach_set("color", rgba.ravel())
    ob = bpy.data.objects.new("terrain", me)
    bpy.context.scene.collection.objects.link(ob)

    mat = bpy.data.materials.new("terrain_mat"); mat.use_nodes = True
    nt = mat.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
    vc = nt.nodes.new("ShaderNodeVertexColor"); vc.layer_name = "Col"
    tx = nt.nodes.new("ShaderNodeTexCoord"); nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 0.9; nz.inputs["Detail"].default_value = 8.0
    mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 0.35
    bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.35
    nt.links.new(tx.outputs["Object"], nz.inputs["Vector"])
    nt.links.new(vc.outputs["Color"], mix.inputs[6]); nt.links.new(nz.outputs["Color"], mix.inputs[7])
    nt.links.new(mix.outputs[2], bs.inputs["Base Color"])
    nt.links.new(nz.outputs["Fac"], bump.inputs["Height"]); nt.links.new(bump.outputs["Normal"], bs.inputs["Normal"])
    bs.inputs["Roughness"].default_value = 0.95
    nt.links.new(bs.outputs["BSDF"], out.inputs["Surface"])
    me.materials.append(mat)
    ob["terrain_spec"] = __import__("json").dumps(T.spec())
    return T, ob

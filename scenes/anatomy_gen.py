"""Swap hand-built organs for GPU-generated GLBs (gen/organs/manifest.json). Hard-fails on any problem.
The procedural organ is built only to measure the target box (never rendered), then the GLB is fitted into it."""
import json, os, math
from mathutils import Vector, Matrix

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
GEN = os.environ.get("ORGAN_GLB_DIR", os.path.join(ROOT, "gen", "organs"))

def _box(objs):
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi

def _drop(bpy, objs):
    for o in objs:
        me = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        if me.users == 0:
            bpy.data.meshes.remove(me)

def _import(bpy, path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"{path}: no mesh in GLB")
    for o in meshes:
        o.parent = None
    for o in new:
        if o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    for c in list(o.users_collection):
        c.objects.unlink(o)
    bpy.context.scene.collection.objects.link(o)
    return o


def _fill_unseen(me, mirror):
    """Image-to-3D leaves unseen sides near-white/grey. Repaint those vertices from the nearest
    well-coloured vertex (optionally across the x mirror plane for symmetric organs)."""
    from mathutils import kdtree
    ca = me.color_attributes.active_color if me.color_attributes else None
    if ca is None:
        return 0
    corner = ca.domain == "CORNER"
    nv = len(me.vertices)
    col = [None] * nv
    if corner:
        for l in me.loops:
            col[l.vertex_index] = tuple(ca.data[l.index].color)
    else:
        for i in range(nv):
            col[i] = tuple(ca.data[i].color)
    def sat(c):
        return max(c[:3]) - min(c[:3])
    good = [i for i in range(nv) if sat(col[i]) >= 0.18]
    bad = [i for i in range(nv) if sat(col[i]) < 0.18]
    if len(good) < 50 or not bad:
        return 0
    kd = kdtree.KDTree(len(good))
    for k, i in enumerate(good):
        kd.insert(me.vertices[i].co, k)
    kd.balance()
    xs = [v.co.x for v in me.vertices]
    cx = (min(xs) + max(xs)) / 2
    new = {}
    for i in bad:
        co = me.vertices[i].co.copy()
        if mirror:
            co.x = 2 * cx - co.x
        _, k, _ = kd.find(co)
        new[i] = col[good[k]]
    if corner:
        for l in me.loops:
            if l.vertex_index in new:
                ca.data[l.index].color = new[l.vertex_index]
    else:
        for i, c in new.items():
            ca.data[i].color = c
    return len(new)

def glb_builder(path, protos, rot, mirror=False, holder=None):
    def build(bpy):
        proxies = [o for p in protos for o in p(bpy)]
        lo, hi = _box(proxies)
        _drop(bpy, proxies)
        if holder:
            _TARGET[holder] = (lo.copy(), hi.copy())
        o = _import(bpy, path)
        me = o.data
        me.transform(o.matrix_world)          # bake import transform (Y-up -> Z-up already applied by importer)
        o.matrix_world = Matrix.Identity(4)
        if any(rot):
            me.transform(Matrix.Rotation(math.radians(rot[2]), 4, "Z") @ Matrix.Rotation(math.radians(rot[1]), 4, "Y") @ Matrix.Rotation(math.radians(rot[0]), 4, "X"))
        vs = [v.co for v in me.vertices]
        glo = Vector((min(v.x for v in vs), min(v.y for v in vs), min(v.z for v in vs)))
        ghi = Vector((max(v.x for v in vs), max(v.y for v in vs), max(v.z for v in vs)))
        k = max((hi - lo)) / max(ghi - glo)
        print('[gen]', os.path.basename(path), 'target', tuple(lo), tuple(hi), 'glb', tuple(glo), tuple(ghi), 'k', k, flush=True)
        ctr_g, ctr_t = (glo + ghi) / 2, (lo + hi) / 2
        me.transform(Matrix.Translation(ctr_t) @ Matrix.Scale(k, 4) @ Matrix.Translation(-ctr_g))
        for p in me.polygons:
            p.use_smooth = True
        print('[gen] repainted', os.path.basename(path), _fill_unseen(me, mirror), 'of', len(me.vertices), flush=True)
        me.update()
        bpy.context.view_layer.update()
        print('[gen] bbox ctr', os.path.basename(path), tuple(round(sum(c[i] for c in o.bound_box) / 8, 3) for i in range(3)), flush=True)
        o.name = os.path.basename(path)
        print('[gen] fitted', o.name, len(me.vertices), tuple(o.location), tuple(o.rotation_euler), tuple(o.scale), flush=True)
        return [o]
    return build

DEFAULTS = {
    "brain": dict(holder="brain_l", replaces=["brain_l", "brain_r", "cerebellum", "brainstem"], mirror=True),
    "heart": dict(holder="heart", replaces=["heart", "aorta", "vena_cava"]),
    "kidneys": dict(holder="kidney_l", replaces=["kidney_l", "kidney_r"]),
    "lungs": dict(holder="lung_l", replaces=["lung_l", "lung_r", "trachea"], mirror=True),
}
_TARGET = {}


def apply(an):
    mf = os.path.join(GEN, "manifest.json")
    if not os.path.exists(mf):
        return []
    man = json.load(open(mf))
    done = []
    orig_mat = an.organ_material
    an.organ_material = lambda bpy, name, spec: glb_material(bpy, name, spec) if spec.get("glb") else orig_mat(bpy, name, spec)
    remap = {}
    for name, ent in man.items():
        path = os.path.join(GEN, ent["file"])
        if not os.path.exists(path) or os.path.getsize(path) < 1000:
            raise RuntimeError(f"generated organ {name}: {path} missing/empty")
        d = dict(DEFAULTS.get(name, dict(holder=name, replaces=[name])))
        d.update({k: ent[k] for k in ("holder", "replaces", "mirror") if k in ent})
        holder, replaces = d["holder"], d["replaces"]
        for n in replaces:
            if n not in an.ORGANS:
                raise RuntimeError(f"generated organ {name}: unknown organ {n}")
        bone, spec, _ = an.ORGANS[holder]
        protos = [an.ORGANS[n][2] for n in replaces]
        for n in replaces:
            if n != holder:
                an.ORGANS.pop(n)
                remap[n] = holder
        an.ORGANS[holder] = (bone, dict(spec, glb=True), glb_builder(path, protos, ent.get("rot", [0, 0, 0]), d.get("mirror", False), holder))
        done.append(name)
    _bo = an.build_anatomy
    def _guard(bpy, arm, prefix):
        out = _bo(bpy, arm, prefix)
        bpy.context.view_layer.update()
        for n, objs in out.items():
            if n not in _TARGET:
                continue
            lo, hi = _TARGET[n]
            for o in objs:
                c = sum((o.matrix_world @ Vector(b) for b in o.bound_box), Vector()) / 8
                tol = (hi - lo) * 0.75 + Vector((0.05, 0.05, 0.05))
                ctr = (lo + hi) / 2
                print('[gen] placed', n, tuple(round(x, 3) for x in c), 'target', tuple(round(x, 3) for x in ctr), flush=True)
                if any(abs(c[i] - ctr[i]) > tol[i] for i in range(3)):
                    raise RuntimeError(f"generated organ {n} displaced: world centre {tuple(c)} vs target {tuple(ctr)}")
        return out
    an.build_anatomy = _guard
    for g, lst in list(an.GROUPS.items()):
        new = []
        for n in lst:
            n = remap.get(n, n)
            if n in an.ORGANS and n not in new:
                new.append(n)
        an.GROUPS[g] = new
    an.GROUPS["all"] = sorted(an.ORGANS)
    return done

def glb_material(bpy, name, spec):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    vc = nt.nodes.new("ShaderNodeVertexColor")
    gm = nt.nodes.new("ShaderNodeGamma"); gm.inputs["Gamma"].default_value = 2.2
    nt.links.new(vc.outputs["Color"], gm.inputs["Color"])
    dim = nt.nodes.new("ShaderNodeValue"); dim.name = "DIM"; dim.outputs[0].default_value = 1.0
    g = nt.nodes.new("ShaderNodeCombineColor")
    for i in range(3):
        nt.links.new(dim.outputs[0], g.inputs[i])
    mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"; mx.inputs[0].default_value = 1.0
    nt.links.new(gm.outputs["Color"], mx.inputs[6]); nt.links.new(g.outputs[0], mx.inputs[7])
    nt.links.new(mx.outputs[2], b.inputs["Base Color"])
    em = nt.nodes.new("ShaderNodeMix"); em.data_type = "RGBA"; em.blend_type = "MULTIPLY"; em.inputs[0].default_value = 1.0
    em.inputs[7].default_value = (0.3, 0.3, 0.3, 1)
    nt.links.new(gm.outputs["Color"], em.inputs[6]); nt.links.new(em.outputs[2], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = 0.0
    b.inputs["Roughness"].default_value = spec.get("rough", 0.4)
    b.inputs["Subsurface Weight"].default_value = spec.get("sss", 0.0)
    b.inputs["Coat Weight"].default_value = spec.get("coat", 0.0)
    return m

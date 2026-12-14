"""Person builder: realistic CC0 body (Quaternius Universal Base Characters) + hair + skin + GENERATED clothes + optional magic aura.
Nothing is modelled by hand: garments are cut from the body mesh itself (faces whose skin weights belong to the garment's body
region, pushed out along the normals, with a flare for robes/coats) and copy the body's vertex groups, so they follow every clip.
All functions need bpy; the catalogue they read (scenes/cast.py) is plain data."""
import glob, math, os, random, re

import cast
import clipbank

HERE = os.path.dirname(os.path.abspath(__file__))
UBC_GLOB = os.path.join(HERE, "..", "assets", "ubc", "Universal Base Characters*")

TORSO = r"DEF-(hips|spine\.\d+|shoulder)"
HIPS = r"DEF-hips"
UARM, FARM = r"DEF-upper_arm", r"DEF-forearm"
HAND = r"DEF-(hand|f_|thumb)"
THIGH, SHIN, FOOT = r"DEF-thigh", r"DEF-shin", r"DEF-(foot|toe)"

# garment -> body regions (vertex-group regexes), height window as a fraction of body height (0 sole .. 1 head top),
# offset from the skin in metres (outer layers bigger), flare = (starts below this height fraction, metres at the hem)
PARTS = {
    "tunic":    dict(neck=0.845, g=[TORSO, UARM, THIGH], zmin=0.44, off=0.020, smooth=8),
    "shirt":    dict(neck=0.845, g=[TORSO, UARM, FARM], zmin=0.48, off=0.018, smooth=8),
    "jacket":   dict(neck=0.845, g=[TORSO, UARM, FARM], zmin=0.45, off=0.026, smooth=8),
    "coat":     dict(neck=0.845, g=[TORSO, UARM, FARM, THIGH], zmin=0.30, off=0.030, smooth=8, flare=(0.48, 0.06)),
    "robe":     dict(neck=0.845, g=[TORSO, UARM, FARM, THIGH, SHIN], zmin=0.10, off=0.028, smooth=8, flare=(0.50, 0.13)),
    "dress":    dict(neck=0.845, g=[TORSO, UARM, THIGH, SHIN], zmin=0.22, off=0.020, smooth=8, flare=(0.50, 0.16)),
    "trousers": dict(g=[HIPS, THIGH, SHIN], zmin=0.05, zmax=0.60, off=0.014, smooth=4),
    "boots":    dict(g=[SHIN, FOOT], zmax=0.28, off=0.013, leather=True),
    "shoes":    dict(g=[FOOT], zmax=0.08, off=0.011, leather=True),
    "gloves":   dict(g=[HAND], off=0.008, leather=True),
    "belt":     dict(g=[r"DEF-(hips|spine\.001)"], zmin=0.545, zmax=0.585, off=0.027, leather=True),
}
THRESH = 0.55


def ubc_dir():
    d = sorted(glob.glob(UBC_GLOB))
    if not d:
        raise FileNotFoundError("character pack missing: assets/ubc (run the 'characters' workflow: mode=extract)")
    return d[0]


def _import(bpy, path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    for o in [o for o in new if o.name.startswith("Icosphere")]:
        bpy.data.objects.remove(o, do_unlink=True)
    return [o for o in bpy.data.objects if o not in before]


def _rename_groups(obj):
    for vg in obj.vertex_groups:
        nn = clipbank.ue_to_def(vg.name)
        if nn and nn != vg.name:
            vg.name = nn


def _img_node(mat, bpy):
    for nd in mat.node_tree.nodes:
        if nd.type == "TEX_IMAGE":
            return nd
    return None


def _tint(bpy, mat, rgb, slot="Base Color"):
    """Multiply whatever drives `slot` (texture) by an rgb tint."""
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 1.0
    mix.inputs[7].default_value = tuple(rgb) + (1.0,)
    lk = next((l for l in nt.links if l.to_node == bsdf and l.to_socket.name == slot), None)
    if lk is not None:
        nt.links.new(lk.from_socket, mix.inputs[6])
        nt.links.remove(lk)
    else:
        mix.inputs[6].default_value = tuple(bsdf.inputs[slot].default_value)
    nt.links.new(mix.outputs[2], bsdf.inputs[slot])


def _body_materials(bpy, body, skin_name):
    tex, tint = cast.SKINS[skin_name]
    gender = "female" if "emale" in body.name else "male"
    rel = cast.BODIES[gender]["skins"][tex]
    path = os.path.join(ubc_dir(), rel)
    if not os.path.exists(path):
        raise FileNotFoundError(f"skin texture missing: {path}")
    for si, m0 in enumerate(body.data.materials):
        m = m0.copy(); body.data.materials[si] = m
        nd = _img_node(m, bpy)
        if nd is not None and "Superhero" in (nd.image.name if nd.image else ""):
            nd.image = bpy.data.images.load(path, check_existing=True)
        _tint(bpy, m, tint)


def _hair_pieces(bpy, arm, names, color, rgb_hair):
    out = []
    base = os.path.join(ubc_dir(), "Hairstyles", "Rigged to Head Bone", "glTF (Godot -Unreal)")
    for nm in names:
        p = os.path.join(base, nm + ".gltf")
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        objs = _import(bpy, p)
        h_arm = next(o for o in objs if o.type == "ARMATURE")
        for m in [o for o in objs if o.type == "MESH"]:
            _rename_groups(m)
            for md in m.modifiers:
                if md.type == "ARMATURE":
                    md.object = arm
            m.parent = arm
            m.matrix_parent_inverse = arm.matrix_world.inverted()
            if nm.startswith("Eyebrows"):
                for si, m0 in enumerate(m.data.materials):
                    mm = m0.copy(); m.data.materials[si] = mm
                    _tint(bpy, mm, tuple(0.6 * c for c in rgb_hair))
            else:
                for si, m0 in enumerate(m.data.materials):
                    mm = m0.copy(); m.data.materials[si] = mm
                    _tint(bpy, mm, rgb_hair)
            out.append(m)
        bpy.data.objects.remove(h_arm, do_unlink=True)
    return out


def _cloth_material(bpy, name, rgb, leather=False, glow=None, seed=0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    var = nt.nodes.new("ShaderNodeTexNoise"); var.noise_dimensions = "4D"; var.inputs["Scale"].default_value = 6.0; var.inputs["Detail"].default_value = 3.0
    nt.links.new(tc.outputs["Object"], var.inputs["Vector"])
    var.inputs["W"].default_value = float(seed % 97)
    mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 0.35
    mix.inputs[6].default_value = tuple(rgb) + (1.0,)
    nt.links.new(var.outputs["Color"], mix.inputs[7])
    weave = nt.nodes.new("ShaderNodeTexNoise"); weave.inputs["Scale"].default_value = 260.0 if not leather else 70.0
    weave.inputs["Detail"].default_value = 4.0
    nt.links.new(tc.outputs["Object"], weave.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.25 if not leather else 0.5
    nt.links.new(weave.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.88 if not leather else 0.5
    if "Sheen Weight" in bsdf.inputs and not leather:
        bsdf.inputs["Sheen Weight"].default_value = 0.25
    if glow is not None:                                   # glowing runes: thin bright lines along cell edges
        vor = nt.nodes.new("ShaderNodeTexVoronoi"); vor.feature = "DISTANCE_TO_EDGE"; vor.inputs["Scale"].default_value = 11.0
        nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.006; ramp.color_ramp.elements[0].color = (1, 1, 1, 1)
        ramp.color_ramp.elements[1].position = 0.016; ramp.color_ramp.elements[1].color = (0, 0, 0, 1)
        nt.links.new(vor.outputs["Distance"], ramp.inputs["Fac"])
        em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Color"].default_value = tuple(glow) + (1.0,); em.inputs["Strength"].default_value = 9.0
        add = nt.nodes.new("ShaderNodeAddShader"); mixs = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(ramp.outputs["Color"], mixs.inputs["Fac"])
        nt.links.new(bsdf.outputs["BSDF"], mixs.inputs[1]); nt.links.new(em.outputs["Emission"], mixs.inputs[2])
        nt.links.new(mixs.outputs["Shader"], out.inputs["Surface"])
    else:
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def make_garment(bpy, body, part, name, mat):
    """Cut garment `part` out of `body` (a skinned mesh whose vertex groups use the DEF names). Returns the new object."""
    import bmesh
    spec = PARTS[part]
    bm = bmesh.new(); bm.from_mesh(body.data)
    dl = bm.verts.layers.deform.active
    if dl is None:
        raise RuntimeError("body mesh has no skin weights")
    names = {i: vg.name for i, vg in enumerate(body.vertex_groups)}
    regs = [{i for i, n in names.items() if re.match(rx, n)} for rx in spec["g"]]
    allr = set().union(*regs)
    neckg = {i for i, n in names.items() if re.match(r"DEF-neck", n)}
    zs = [v.co.z for v in bm.verts]
    z0, z1 = min(zs), max(zs)
    H = z1 - z0
    ok = {}
    for v in bm.verts:
        d = v[dl]
        tot = sum(d.values()) or 1.0
        sc = sum(w for gi, w in d.items() if gi in allr) / tot
        zn = (v.co.z - z0) / H
        inside = sc >= THRESH
        if not inside and spec.get("neck"):                   # tops: also cover the neck base up to the collar line, not the neck above it
            inside = (sc + sum(w for gi, w in d.items() if gi in neckg) / tot) >= THRESH and zn <= spec["neck"]
        ok[v.index] = inside and spec.get("zmin", 0.0) <= zn <= spec.get("zmax", 1.0)
    drop = [f for f in bm.faces if not all(ok[v.index] for v in f.verts)]
    bmesh.ops.delete(bm, geom=drop, context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    if not bm.faces:
        bm.free()
        raise RuntimeError(f"garment {part!r} matched no faces on {body.name} (vertex group names: {sorted(names.values())[:8]}...)")
    bm.normal_update()
    fl = spec.get("flare")
    zlow = spec.get("zmin", 0.0)
    skin = {v.index: (v.co.copy(), v.normal.copy()) for v in bm.verts}         # where the skin is, for the clearance guarantee below
    for v in bm.verts:
        zn = (v.co.z - z0) / H
        n = v.normal.copy()
        d = n * spec["off"]
        if fl and zn < fl[0]:
            t = (fl[0] - zn) / max(fl[0] - zlow, 1e-3)
            t = min(1.0, t) ** 1.4
            r = math.hypot(v.co.x, v.co.y) or 1.0
            d.x += v.co.x / r * fl[1] * t
            d.y += v.co.y / r * fl[1] * t
        v.co += d
    if spec.get("smooth"):                                    # round off the muscle/skin detail so it reads as cloth, not spandex
        for _ in range(spec["smooth"]):
            bmesh.ops.smooth_vert(bm, verts=bm.verts, factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        keep = spec["off"] * 0.7                                  # smoothing pulls cloth into convex skin (hips, shoulders): push it back out
        for v in bm.verts:
            c0, n0 = skin[v.index]
            gap = (v.co - c0).dot(n0)
            if gap < keep:
                v.co += n0 * (keep - gap)
        bm.normal_update()
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    me.materials.append(mat)
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    for vg in body.vertex_groups:                              # same names, same order: the copied weights stay valid
        ob.vertex_groups.new(name=vg.name)
    md = ob.modifiers.new("Armature", "ARMATURE")
    arm_mod = next(m for m in body.modifiers if m.type == "ARMATURE")
    md.object = arm_mod.object
    for c in body.users_collection:
        c.objects.link(ob)
    ob.parent = body.parent
    ob.matrix_parent_inverse = body.matrix_parent_inverse.copy()
    ob.matrix_world = body.matrix_world.copy()
    return ob


def build_person(bpy, dst_arm, gender, look, rgb_override=None, seed=0):
    """-> (arm, body_mesh, new_objects, adapt) for a realistic person; the DEF-named armature is driven by the clip library through `adapt`."""
    if gender not in cast.BODIES:
        raise ValueError(f"gender {gender!r} unknown")
    spec = cast.BODIES[gender]
    new = _import(bpy, os.path.join(ubc_dir(), "Base Characters", "Godot - UE", spec["gltf"]))
    arm = next(o for o in new if o.type == "ARMATURE")
    meshes = [o for o in new if o.type == "MESH"]
    body = max(meshes, key=lambda o: len(o.data.vertices))
    clipbank.check_same_rig(arm, dst_arm, tol=0.3, pos_tol=0.3)          # same bones; rest poses differ a little, Adapted() absorbs that
    adapt = clipbank.rest_adapter(dst_arm, arm)
    for b in list(arm.data.bones):
        nn = clipbank.ue_to_def(b.name)
        if nn and nn != b.name:
            b.name = nn
    for m in meshes:
        _rename_groups(m)
    bad = [vg.name for vg in body.vertex_groups if vg.name not in arm.data.bones]
    if bad:
        raise RuntimeError(f"{gender} body: vertex groups without bones after rename: {bad[:5]}")
    rgb_hair = cast.HAIR_COLORS[look["hair_color"]]
    _body_materials(bpy, body, look["skin"])
    for m in meshes:                                                    # eyebrows follow the hair colour
        if m.name.startswith("Eyebrows"):
            for si, m0 in enumerate(m.data.materials):
                mm = m0.copy(); m.data.materials[si] = mm
                _tint(bpy, mm, tuple(0.6 * c for c in rgb_hair))
    hair = cast.HAIR[look["hair"]]
    extra = []
    if hair:
        extra += _hair_pieces(bpy, arm, [hair], look["hair_color"], rgb_hair)
    if look.get("beard"):
        extra += _hair_pieces(bpy, arm, [cast.BEARD], look["hair_color"], rgb_hair)
    garments = []
    o = cast.OUTFITS[look["outfit"]]
    glow = cast.AURA_COLORS[look["aura"]] if look.get("aura") else None
    rgbs = {k: cast.TONES[v] for k, v in look["tones"].items()}
    if rgb_override:
        rgbs.update({k: tuple(v) for k, v in rgb_override.items()})
    for i, (part, slot) in enumerate(o["parts"]):
        leather = PARTS[part].get("leather", False)
        mat = _cloth_material(bpy, f"{part}_{i}", rgbs[slot], leather=leather,
                              glow=glow if (glow and part == "robe") else None, seed=seed + i)
        garments.append(make_garment(bpy, body, part, f"{part}_{i}", mat))
    if glow:                                                           # glowing eyes
        for m in meshes:
            if m.name.startswith("Eyes"):
                for si, m0 in enumerate(m.data.materials):
                    mm = m0.copy(); m.data.materials[si] = mm
                    bsdf = next(n for n in mm.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
                    bsdf.inputs["Emission Color"].default_value = tuple(glow) + (1.0,)
                    bsdf.inputs["Emission Strength"].default_value = 2.0
    return arm, body, new + extra + garments, adapt


def add_aura(bpy, root, body, rgb, n_frames, fps, seed=0):
    """Magic aura for the lead: rim-lit energy shell around the body, a coloured light that pulses, and sparks orbiting the figure."""
    import bmesh
    objs = []
    bm = bmesh.new(); bm.from_mesh(body.data)
    dl = bm.verts.layers.deform.active
    headg = {i for i, vg in enumerate(body.vertex_groups) if vg.name in ("DEF-head", "DEF-neck")}
    nohead = [f for f in bm.faces if sum(sum(w for gi, w in v[dl].items() if gi in headg) for v in f.verts) / len(f.verts) >= 0.4]
    bmesh.ops.delete(bm, geom=nohead, context="FACES")        # the face stays clear: a glowing shell over eyes and mouth looks like a glass mask
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.normal_update()
    for v in bm.verts:
        v.co += v.normal * 0.045
    me = bpy.data.meshes.new("aura_shell"); bm.to_mesh(me); bm.free()
    sh = bpy.data.objects.new("aura_shell", me)
    for vg in body.vertex_groups:
        sh.vertex_groups.new(name=vg.name)
    md = sh.modifiers.new("Armature", "ARMATURE"); md.object = next(m for m in body.modifiers if m.type == "ARMATURE").object
    for c in body.users_collection:
        c.objects.link(sh)
    sh.parent = body.parent; sh.matrix_parent_inverse = body.matrix_parent_inverse.copy(); sh.matrix_world = body.matrix_world.copy()
    mat = bpy.data.materials.new("aura_mat"); mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    lw = nt.nodes.new("ShaderNodeLayerWeight"); lw.inputs["Blend"].default_value = 0.35
    em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Color"].default_value = tuple(rgb) + (1.0,); em.inputs["Strength"].default_value = 3.0
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mx = nt.nodes.new("ShaderNodeMixShader")
    pw = nt.nodes.new("ShaderNodeMath"); pw.operation = "POWER"; pw.inputs[1].default_value = 2.2
    nt.links.new(lw.outputs["Facing"], pw.inputs[0])
    nt.links.new(pw.outputs[0], mx.inputs["Fac"])
    nt.links.new(tr.outputs["BSDF"], mx.inputs[1]); nt.links.new(em.outputs["Emission"], mx.inputs[2])
    nt.links.new(mx.outputs["Shader"], out.inputs["Surface"])
    sh.data.materials.append(mat)
    sh.visible_shadow = False
    objs.append(sh)
    rng = random.Random(seed + 5)
    for k in range(0, n_frames + 1, 8):                                 # slow pulse + flicker
        em.inputs["Strength"].default_value = 2.4 + 1.4 * math.sin(k * 0.11) + rng.uniform(-0.3, 0.3)
        em.inputs["Strength"].keyframe_insert("default_value", frame=1 + k)
    lt = bpy.data.objects.new("aura_light", bpy.data.lights.new("aura_light", "POINT"))
    lt.data.color = rgb; lt.data.energy = 220; lt.data.shadow_soft_size = 0.5
    bpy.context.scene.collection.objects.link(lt)
    lt.parent = root; lt.location = (0, 0, 1.15)
    for k in range(0, n_frames + 1, 8):
        lt.data.energy = 200 + 90 * math.sin(k * 0.11) + rng.uniform(-25, 25)
        lt.data.keyframe_insert("energy", frame=1 + k)
    objs.append(lt)
    sm = bpy.data.materials.new("spark_mat"); sm.use_nodes = True
    snt = sm.node_tree
    for n in list(snt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            snt.nodes.remove(n)
    so = next(n for n in snt.nodes if n.type == "OUTPUT_MATERIAL")
    se = snt.nodes.new("ShaderNodeEmission"); se.inputs["Color"].default_value = tuple(rgb) + (1.0,); se.inputs["Strength"].default_value = 30.0
    snt.links.new(se.outputs["Emission"], so.inputs["Surface"])
    for i in range(14):                                                 # sparks orbit the figure on slow spirals (driver expressions, no keyframes)
        bpy.ops.mesh.primitive_ico_sphere_add(radius=0.022 + 0.012 * rng.random(), subdivisions=1)
        sp = bpy.context.object
        sp.name = f"spark_{i}"; sp.data.materials.append(sm); sp.parent = root
        sp.visible_shadow = False
        ph, rad, w, h0, hv = rng.uniform(0, 6.28), rng.uniform(0.55, 0.95), rng.uniform(0.05, 0.11) * rng.choice((-1, 1)), rng.uniform(0.2, 1.7), rng.uniform(0.15, 0.4)
        for ax, expr in enumerate((f"{rad:.3f}*cos(frame*{w:.4f}+{ph:.3f})", f"{rad:.3f}*sin(frame*{w:.4f}+{ph:.3f})",
                                   f"{h0:.3f}+{hv:.3f}*sin(frame*{w * 0.6:.4f}+{ph * 1.7:.3f})")):
            fc = sp.driver_add("location", ax)
            fc.driver.type = "SCRIPTED"; fc.driver.expression = expr
        objs.append(sp)
    return objs

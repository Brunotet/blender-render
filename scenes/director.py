"""Shot-list director: builds any scene described by a JSON shot list (hand-written or compiled from a story by story/compile.py).
Spec (top level): fps, characters[{id,model:male|female,scale,color,pos,rot_z,anatomy}], shots[{dur,time,camera,actions,narration,voice}],
  props[...], rides[...], terrain{kind,...}, lights[...], sky/sky_strength (legacy single sky), mocap{...}.
Action: {char, clip, at, dur, speed, loop, blend, move:{to:[x,y], mode:walk|fall, turns, face}}.
All clips of all Quaternius Universal packs drive every character (clipbank). Hard-fails on unknown clips/targets, never guesses."""
import difflib, json, math, os, sys, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import motion
GLB = os.path.join(HERE, "..", "assets", "ual", "Animation Library[Standard]", "Godot", "AnimationLibrary_Godot_Standard.glb")
CROSSFADE = 6  # frames of overlapping blend between clips (no pops)
DEFAULT_SHOTS = os.path.join(HERE, "shots", "demo.json")
HIP = 0.9      # metres: tumble pivot (body centre above the feet)
RAMP = 2.5     # metres: smooth gangway outside a platform's edge (a ship's deck) over which a walking character rises onto it

def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x

def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)

def lerp(a, b, k):
    return a + (b - a) * k

def load_spec():
    path = os.environ.get("SHOTS", DEFAULT_SHOTS)
    if not os.path.isabs(path) and not os.path.exists(path):
        path = os.path.join(HERE, "..", path)
    with open(path) as f:
        return json.load(f), path

def validate(spec, clips):
    errs = []
    ids = [c.get("id") for c in spec.get("characters", [])]
    if not ids or len(set(ids)) != len(ids):
        errs.append("characters: need at least one, unique ids")
    for c in spec.get("characters", []):
        if c.get("model", "male") not in ("male", "female"):
            errs.append(f"character {c.get('id')}: model must be male|female")
        if not (0.3 <= c.get("scale", 1.0) <= 1.6):
            errs.append(f"character {c.get('id')}: scale {c.get('scale')} outside 0.3..1.6")
        if c.get("idle", "Idle_Loop") not in clips:
            errs.append(f"character {c.get('id')}: idle clip {c.get('idle')!r} is not in the library")
    if not spec.get("shots"):
        errs.append("shots: empty")
    for i, sh in enumerate(spec.get("shots", [])):
        if not (0.2 <= sh.get("dur", 0) <= 120):
            errs.append(f"shot {i}: dur must be 0.2..120 s")
        cam = sh.get("camera", {})
        tg = cam.get("target", {})
        if "organ" in tg:
            if not next((c for c in spec.get("characters", []) if c.get("id") == tg.get("char") and c.get("anatomy")), None):
                errs.append(f"shot {i}: organ target needs a character with \"anatomy\": true")
            else:
                try:
                    from anatomy import resolve; resolve([tg["organ"]])
                except ValueError as e:
                    errs.append(f"shot {i}: {e}")
        elif tg.get("char") not in ids and "point" not in tg and "prop" not in tg:
            errs.append(f"shot {i}: camera.target needs a valid char or point")
        if "time" in sh:
            try:
                import skyfx; skyfx.resolve(sh["time"])
            except ValueError as e:
                errs.append(f"shot {i}: {e}")
        for a in sh.get("actions", []):
            if a.get("char") not in ids:
                errs.append(f"shot {i}: action char {a.get('char')!r} unknown")
            if a.get("clip") not in clips:
                near = difflib.get_close_matches(str(a.get("clip")), clips, n=3)
                errs.append(f"shot {i}: clip {a.get('clip')!r} is not in the library (closest: {near}) - needs a generator")
            if a.get("at", 0) < 0 or a.get("at", 0) >= sh.get("dur", 0):
                errs.append(f"shot {i}: action 'at' outside the shot")
            mv = a.get("move")
            if mv and mv.get("mode", "walk") not in ("walk", "fall"):
                errs.append(f"shot {i}: move.mode must be walk|fall")
    if errs:
        raise ValueError("Shot list rejected:\n  " + "\n  ".join(errs))

def total_seconds(spec):
    return sum(s["dur"] for s in spec["shots"])

def build(bpy, fps):
    import mathutils
    spec, spec_path = load_spec()
    fps = spec.get("fps", fps)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    sc = bpy.context.scene
    sc.render.fps = fps
    sc.view_settings.view_transform = "Standard"
    if not os.path.exists(GLB):
        raise FileNotFoundError(f"character pack missing: {GLB}")
    import clipbank, posebake, sanity, anatomy, lying

    # ---- clip bank: UAL1 (base) + every extra pack, all renamed onto the DEF-* rig -----------------------------
    b0, a0_ = set(bpy.data.objects), set(bpy.data.actions)
    bpy.ops.import_scene.gltf(filepath=GLB)
    bank_new = [o for o in bpy.data.objects if o not in b0]
    bank_arm = next(o for o in bank_new if o.type == "ARMATURE")
    clips_c = {a_.name: posebake.Clip(a_) for a_ in bpy.data.actions if a_ not in a0_ and a_.name != "A_TPose"}
    for pack in clipbank.LIBRARIES:
        if not os.path.exists(pack):
            raise FileNotFoundError(f"clip pack missing: {pack} (run the fetch-assets workflow)")
        extra = clipbank.import_pack(bpy, pack, bank_arm, posebake.Clip)
        dup = set(extra) & set(clips_c)
        if dup:
            raise RuntimeError(f"clip names collide between packs: {sorted(dup)[:5]}")
        clips_c.update(extra)
    for n_, c_ in clips_c.items():                      # root-motion clips move the whole body: strip it, the director moves the character
        if n_.endswith("_RM"):
            c_.fc = {k: f for k, f in c_.fc.items() if k[0] != 'pose.bones["root"].location'}

    chars = {}
    for n, c in enumerate(spec["characters"]):
        before, before_actions = set(bpy.data.objects), set(bpy.data.actions)
        adapt = None
        if c.get("look"):                                  # realistic person: CC0 body + hair + skin + generated clothes
            import wardrobe
            arm, mesh, new, adapt = wardrobe.build_person(bpy, bank_arm, c.get("model", "male"), c["look"], c.get("rgb"), seed=n)
        elif c.get("model", "male") == "female":
            if not os.path.exists(clipbank.FEMALE):
                raise FileNotFoundError(f"female mannequin missing: {clipbank.FEMALE}")
            arm, mesh, new, adapt = clipbank.import_female(bpy, bank_arm)   # bank_arm = male rest reference, still alive here
        else:
            bpy.ops.import_scene.gltf(filepath=GLB)
            new = [o for o in bpy.data.objects if o not in before]
            for o in [o for o in new if o.name.startswith("Icosphere")]:
                bpy.data.objects.remove(o, do_unlink=True)
            new = [o for o in bpy.data.objects if o not in before]
            arm = next(o for o in new if o.type == "ARMATURE")
            mesh = next(o for o in new if o.type == "MESH")
        for a_ in [a_ for a_ in bpy.data.actions if a_ not in before_actions]:
            bpy.data.actions.remove(a_)
        arm.animation_data_create()
        arm.animation_data.action = None
        for t_ in list(arm.animation_data.nla_tracks):
            arm.animation_data.nla_tracks.remove(t_)
        root = bpy.data.objects.new(f"char_{c['id']}", None)
        sc.collection.objects.link(root)
        for o in new:
            if o.name in bpy.data.objects and o.parent is None:
                o.parent = root
        s_ = c.get("scale", 1.0)
        root.scale = (s_, s_, s_)
        if "color" in c and not c.get("look"):
            mat = mesh.active_material.copy()
            for nd in mat.node_tree.nodes:
                if nd.type == "BSDF_PRINCIPLED":
                    nd.inputs["Base Color"].default_value = tuple(c["color"]) + (1,)
            mesh.active_material = mat
        chars[c["id"]] = dict(root=root, arm=arm, mesh=mesh, cfg=c, adapt=adapt,
                              meshes=[o for o in new if o.name in bpy.data.objects and o.type == "MESH"])
    for o in bank_new:
        if o.name in bpy.data.objects:
            bpy.data.objects.remove(o, do_unlink=True)
    if any(c.get("anatomy") for c in spec["characters"]):
        import anatomy_gen
        anatomy_gen.apply(anatomy)
    for cid, ch in chars.items():
        if ch["cfg"].get("anatomy"):
            ms = ch["mesh"]
            ch["xr"] = []
            for si, m0_ in enumerate(ms.data.materials):
                m2 = m0_.copy(); ms.data.materials[si] = m2
                anatomy.make_body_xray(bpy, m2)
                ch["xr"].append(m2.node_tree.nodes["XR"])
            ch["organs"] = anatomy.build_anatomy(bpy, ch["arm"], f"{cid}")
    mocap_c = {}
    base_ch = next((ch for ch in chars.values() if not ch["adapt"]), next(iter(chars.values())))     # the base (male) rig: `adapt` conjugations are relative to it
    base_adapted = bool(base_ch["adapt"])
    if spec.get("mocap"):   # parked video-to-motion clips (kept for later): {"clip_name": "path/to/motion.json"}
        import mocap
        rest = mocap.rest_from_armature(base_ch["arm"])
        for mn, mp_ in spec["mocap"].items():
            if mn in clips_c:
                raise ValueError(f"mocap clip name {mn!r} collides with a library clip")
            mocap_c[mn] = mocap.load_clip(os.path.join(os.path.dirname(spec_path), mp_) if not os.path.isabs(mp_) else mp_, rest)
    lost_motion = {}
    if spec.get("pose_scripts"):    # agent-designed movements (story/perform.py): pose scripts -> exact FK/IK on THIS rig -> clips that duck-type the library ones
        import motion_synth, mocap
        rig_ = motion_synth.Rig(mocap.rest_from_armature(base_ch["arm"]))
        for pn, ps_ in spec["pose_scripts"].items():
            if pn in clips_c or pn in mocap_c:
                raise ValueError(f"pose script name {pn!r} collides with another clip")
            try:
                mocap_c[pn], _res = motion_synth.clip(ps_, rig_)
            except RuntimeError as e1:                       # the body here is not the reference body: the arm may stop a few cm short of its mark. Second try: clamp it
                try:
                    mocap_c[pn], _res = motion_synth.clip(ps_, rig_, soft=True)
                    print(f"MOTION SOFT {pn}: {str(e1)[:240]}", flush=True)
                except RuntimeError as e2:                   # last resort, for THIS action only: the library clip it replaced (perform.py keeps it as action["lib"])
                    lost_motion[pn] = str(e2)[:240]
                    print(f"MOTION FALLBACK {pn}: {str(e2)[:240]}", flush=True)
    if lost_motion:
        for sh_ in spec["shots"]:
            for a_ in sh_.get("actions", []):
                if a_.get("clip") in lost_motion:
                    if not a_.get("lib"):
                        raise RuntimeError(f"motion {a_['clip']!r} cannot be solved on this rig and has no library clip to fall back on: {lost_motion[a_['clip']]}")
                    a_["clip"] = a_["lib"]
        for pn in lost_motion:
            spec["pose_scripts"].pop(pn, None)
    clips_c.update(mocap_c)
    validate(spec, sorted(clips_c))
    if "Idle_Loop" not in clips_c:
        raise RuntimeError("base clip Idle_Loop missing from the library")

    n_frames = int(round(total_seconds(spec) * fps))
    sc.frame_start, sc.frame_end = 1, n_frames
    for cid, ch in chars.items():                          # magical lead: energy aura, pulsing light, orbiting sparks
        lk = ch["cfg"].get("look") or {}
        if lk.get("aura"):
            import wardrobe, cast
            ch["fx"] = wardrobe.add_aura(bpy, ch["root"], ch["mesh"], cast.AURA_COLORS[lk["aura"]], n_frames, fps, seed=len(cid))

    # ---- terrain (ground function used by movement, camera clearance, qa) -----------------------------------------
    T, _tobj = None, None
    if spec.get("terrain"):
        import terrain as _terrain
        T, _tobj = _terrain.build(bpy, spec["terrain"])
        sc["terrain_spec"] = json.dumps(T.spec())
    G = (lambda x, y: float(T.h(x, y))) if T is not None else (lambda x, y: 0.0)

    def _mesh_ray(p, d, dist):
        """Ray against the terrain MESH that is rendered (world space). Returns the hit point or None."""
        inv = _tobj.matrix_world.inverted()
        hit, loc, _n, _i = _tobj.ray_cast(inv @ p, (inv.to_3x3() @ d).normalized(), distance=dist)
        return (_tobj.matrix_world @ loc) if hit else None

    def Gm(x, y):
        """Height of the rendered terrain mesh: the analytic heightfield G differs from it by metres on steep walls, so a camera
        placed by G alone can end up inside the cliff (a dark, empty frame)."""
        if T is None:
            return 0.0
        h_ = _mesh_ray(mathutils.Vector((x, y, 4000.0)), mathutils.Vector((0, 0, -1)), 8000.0)
        return float(h_.z) if h_ is not None else G(x, y)

    def mesh_clear(p, q, margin):
        """Is the straight line p->q free of terrain mesh (it may touch it within the last `margin` m before q: subjects stand on the ground)?"""
        if T is None:
            return True
        p, q = mathutils.Vector(p), mathutils.Vector(q)
        d = q - p
        if d.length < 1e-6:
            return True
        h_ = _mesh_ray(p, d, d.length)
        return h_ is None or (h_ - p).length >= d.length - margin

    segs = {cid: [] for cid in chars}
    t0 = 0.0
    bounds = set()
    moves = {cid: [] for cid in chars}
    lies = {cid: [] for cid in chars}
    shot_f = []
    nofacing = []                                         # frames where facing-vs-travel means nothing: on-the-spot turns, knock-downs, lying
    cuts, _t = set(), 0.0                                  # first frame of every shot: the camera cuts there, so a pose change on that frame is hidden
    for sh in spec["shots"]:
        cuts.add(1 + int(round(_t * fps))); _t += sh["dur"]
    for sh in spec["shots"]:
        shot_f.append((1 + int(round(t0 * fps)), min(n_frames, int(round((t0 + sh["dur"]) * fps)))))
        for a in sh.get("actions", []):
            start_f = 1 + int(round((t0 + a.get("at", 0)) * fps))
            dur_s = a.get("dur", sh["dur"] - a.get("at", 0))
            dur_f = max(2, int(round(dur_s * fps)))
            xf = min(a.get("blend", CROSSFADE), max(1, dur_f // 2))
            clip = clips_c[a["clip"]]
            if chars[a["char"]]["adapt"] and not (base_adapted and a["clip"] in spec.get("pose_scripts", {})):     # (solved on an adapted rig already: no second conjugation)
                clip = clipbank.Adapted(clip, chars[a["char"]]["adapt"])
            en = float(a.get("energy", spec.get("energy", 1.0)))
            if chars[a["char"]]["cfg"].get("hero"):
                en *= 1.25                                 # the lead plays bigger than the extras
            if a["clip"].startswith(posebake.NO_FACING):
                nofacing.append([start_f - 2, start_f + dur_f + 8])
            en = min(en, posebake.energy_cap(a["clip"]))   # but violent clips are capped so no limb exceeds the speed limit
            xf_in = 0 if start_f in cuts else xf           # starts on a camera cut: be in the new pose on the cut frame itself
            cut_end = next((c for c in sorted(cuts) if c > start_f + 1 and abs(start_f + dur_f - c) <= 1), None)
            if cut_end is not None:                        # ends on a camera cut: hold the pose right up to it and leave exactly there
                dur_f = cut_end - start_f
            xf_out = 0 if cut_end is not None else xf
            segs[a["char"]].append(dict(start=start_f, dur=dur_f, clip=clip, speed=a.get("speed", 1.0), phase=float(a.get("phase", 0.0)),
                                        skip=float(a.get("skip", 0.0)), loop=a.get("loop", a["clip"].endswith("_Loop")), xf=xf, xf_in=xf_in,
                                        xf_out=xf_out, energy=en))
            if a["clip"] in lying.HIPS:                    # on the floor: the root is lifted by the body's thickness (see lying.py)
                lies[a["char"]].append((t0 + a.get("at", 0), t0 + a.get("at", 0) + dur_s, a["clip"], float(a.get("speed", 1.0)), float(a.get("skip", 0.0)),
                                        float(getattr(clips_c[a["clip"]], "len", 0.0) or 1.0)))
            bounds.add(start_f); bounds.add(start_f + dur_f)
            if "move" in a:
                moves[a["char"]].append((t0 + a.get("at", 0), t0 + a.get("at", 0) + dur_s, a["move"]))
        t0 += sh["dur"]
    need, rr = None, None                                 # render job: only pose/camera-fit the shots that overlap its frame range
    if os.environ.get("RENDER_RANGE"):
        rr = [int(v) for v in os.environ["RENDER_RANGE"].split(",")]
        need = set()
        for (fa_, fb_) in shot_f:
            if fb_ >= rr[0] and fa_ <= rr[1]:
                need.update(range(fa_, fb_ + 1))
    for cid, ch in chars.items():
        h = zlib.crc32(cid.encode())                        # everyone not in the lead breathes at their own pace and phase (a crowd must not sway as one)
        ic = clips_c[ch["cfg"].get("idle", "Idle_Loop")]         # everybody who is not the lead rests in an own pose (compile.persona)
        idle = dict(clip=ic, speed=1.0) if ch["cfg"].get("hero") else \
            dict(clip=ic, speed=0.92 + 0.16 * ((h >> 8) % 1000) / 1000.0, phase=(h % 1000) / 1000.0)
        poses = posebake.compose(sorted(segs[cid], key=lambda s: s["start"]), n_frames, idle, need, quirk=posebake.make_quirk(ch["cfg"].get("quirk")))
        posebake.bake(bpy, ch["arm"], poses, f"baked_{cid}")
    sc["clip_boundaries"] = sorted(bounds)
    for cid, ch in chars.items():                           # characters that are not in the story yet / any more are not rendered
        hs = set(ch["cfg"].get("hide_shots", []))
        if hs:
            for si_, (fa_, fb_) in enumerate(shot_f):
                for o in ch["meshes"]:
                    o.hide_render = si_ in hs
                    o.keyframe_insert("hide_render", frame=fa_)

    made = {}
    if spec.get("props"):
        import props
        made = {p.name: p for p in props.apply(bpy, spec, fps, n_frames, ground=G if T is not None else None)}
        for r in spec.get("rides", []):          # character rides a prop (e.g. drives a car)
            if r["prop"] not in made:
                raise ValueError(f"ride: unknown prop {r['prop']!r} (have {sorted(made)})")
            ch = chars[r["char"]]
            ch["root"].animation_data_clear()
            ps = made[r["prop"]].scale.x or 1.0     # prop was resized to fit: undo it so offset/scale are world metres
            pspec = next(p_ for p_ in spec["props"] if p_.get("id") == r["prop"])
            paxis = (pspec.get("drive") or {}).get("fwd_axis", "-Y")
            ch["root"].parent = None; ch["root"].rotation_euler = (0, 0, 0); ch["root"].location = (0, 0, 0); ch["root"].scale = (1, 1, 1)
            yaw = sanity.ride_yaw(bpy, sc, ch["arm"], ch["root"], paxis, r.get("rot_z", 0))
            ch["root"].parent = made[r["prop"]]
            ch["root"].matrix_parent_inverse = ch["root"].matrix_parent_inverse.Identity(4)
            ch["root"].location = tuple(v / ps for v in r.get("offset", [0, 0, 0]))
            ch["root"].rotation_euler = (0, 0, yaw)
            ch["root"].scale = tuple(v / ps for v in r.get("scale", [1, 1, 1]))
            sc["rides"] = json.dumps(json.loads(sc.get("rides", "[]")) + [{"char": ch["root"].name, "prop": r["prop"]}])

    def mat(name, color, rough=0.8):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = color
        b.inputs["Roughness"].default_value = rough
        return m
    if T is None:
        bpy.ops.mesh.primitive_plane_add(size=120)
        fl = mat("floor", (0.5, 0.5, 0.5, 1))
        nt = fl.node_tree
        chk = nt.nodes.new("ShaderNodeTexChecker")
        chk.inputs["Scale"].default_value = 60
        chk.inputs["Color1"].default_value = (0.30, 0.32, 0.38, 1)
        chk.inputs["Color2"].default_value = (0.17, 0.18, 0.23, 1)
        nt.links.new(chk.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
        bpy.context.object.data.materials.append(fl)
    if any("time" in sh for sh in spec["shots"]):       # per-shot time of day: sky + sun/moon + exposure + practical lights
        import skyfx
        env = skyfx.build(bpy, sc, [dict(f0=shot_f[i][0], f1=shot_f[i][1], time=sh.get("time"), **sh.get("env", {}))
                                    for i, sh in enumerate(spec["shots"])], spec.get("lights", []))
        sc["times"] = json.dumps(env["times"])
    else:
        bpy.ops.object.light_add(type="SUN", rotation=(math.radians(50), 0, math.radians(30)))
        bpy.context.object.data.energy = 3
        bpy.context.object.data.angle = math.radians(4)
        w = bpy.data.worlds.new("w")
        w.use_nodes = True
        w.node_tree.nodes["Background"].inputs[0].default_value = (0.45, 0.7, 0.85, 1)
        w.node_tree.nodes["Background"].inputs[1].default_value = 0.8
        sc.world = w
        if spec.get("sky"):   # optional CC0 HDRI (assets/sky, fetch_sky.py); hard-fails if missing
            import sky as _sky
            _sky.apply(bpy, sc, spec["sky"], spec.get("sky_strength", 1.0), spec.get("sky_rotation", 0.0))
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 0.5

    platforms = []                                         # (x, y, r, z): standing surfaces of designed props (a ship's deck): characters inside r stand at z
    for pf in spec.get("platforms", []):
        if pf["prop"] not in made:
            raise ValueError(f"platform: unknown prop {pf['prop']!r} (have {sorted(made)})")
        top_ = made[pf["prop"]]
        if top_.get("fallback_reason"):                    # the designed model failed and a catalogue model stands in (reported by props.place): it has no deck to stand on
            print(f"PLATFORM dropped: {pf['prop']!r} is a catalogue stand-in", flush=True)
            continue
        anc = json.loads(top_.get("anchors") or "{}")
        if pf["anchor"] not in anc:
            raise ValueError(f"platform: prop {pf['prop']!r} has no anchor {pf['anchor']!r} (it has {sorted(anc)})")
        platforms.append((pf["pos"][0], pf["pos"][1], float(pf["r"]), float(top_.get("z_expect", 0.0)) + float(anc[pf["anchor"]][2])))

    # ---- character motion: eased walks along rounded routes (motion.py) and falls (ballistic + tumble, slides down terrain) -----------
    ridden = {r["char"] for r in spec.get("rides", [])}
    free = []                                              # frame ranges where facing/ground rules are suspended (falls, hard cuts)
    for cid, ch in chars.items():
        if cid in ridden:
            continue
        cfg = ch["cfg"]
        px, py, pz = (list(cfg.get("pos", [0, 0, 0])) + [0.0, 0.0, 0.0])[:3]
        lift = cfg.get("lift", 0.0)
        trk = motion.build((px, py, math.radians(cfg.get("rot_z", 0))), moves[cid])
        for ta in trk.places:                                   # a cut is not a speed: qa skips its neighbourhood
            free.append([max(1, int(round(ta * fps))), int(round(ta * fps)) + 6])
        for (ta, tb) in trk.turns:                              # turning on the spot / settling the heading: facing and travel differ for a moment
            nofacing.append([int(ta * fps), int(tb * fps) + 5])
        falls = trk.falls
        for f in range(1, n_frames + 1):
            t = (f - 1) / fps
            x, y, yw = trk.sample(t)
            if T is not None:                                  # stand on the highest ground under the footprint: the uphill foot must not sink into a slope
                fx, fy, lx, ly = math.sin(yw), -math.cos(yw), math.cos(yw), math.sin(yw)
                z = max(G(x, y), G(x + 0.35 * fx, y + 0.35 * fy), G(x - 0.35 * fx, y - 0.35 * fy), G(x + 0.18 * lx, y + 0.18 * ly), G(x - 0.18 * lx, y - 0.18 * ly)) + lift
            else:
                z = pz
            for (qx, qy, qr, qz) in platforms:                  # a gangway: the deck is reached by a smooth ramp over RAMP metres outside its edge, never a pop
                dq = math.hypot(x - qx, y - qy)
                if dq <= qr + RAMP:
                    u_ = min(1.0, (qr + RAMP - dq) / RAMP)
                    z = max(z, z + (qz + lift - z) * (u_ * u_ * (3 - 2 * u_)))
            lk = lying.offset(lies[cid], t) * ch["root"].scale.z          # lying/sliding/rolling: lift by the body's thickness, and follow the ground along its length
            if lk > 0.0 and T is not None:
                fx, fy = math.sin(yw), -math.cos(yw)
                z = max(z, max(G(x + d_ * fx, y + d_ * fy) for d_ in (-0.9, -0.45, 0.45, 0.9)) + lift)
            z += lk
            pitch = 0.0
            for (ta, tb, fx0, fy0, fx1, fy1, turns) in falls:
                if ta <= t <= tb:
                    u = (t - ta) / max(tb - ta, 1e-9)
                    x, y = lerp(fx0, fx1, u), lerp(fy0, fy1, u)
                    zs, ze = G(fx0, fy0), G(fx1, fy1)
                    zc = max(lerp(zs, ze, 0.0) - (zs - ze) * u * u + HIP, G(x, y) + 0.55 + (0.35 if u < 0.98 else 0.0))   # ballistic, never inside the slope
                    pitch = -turns * 2 * math.pi * u
                    ch["root"].rotation_euler = (pitch, 0, yw)
                    bpy.context.view_layer.update()
                    R = ch["root"].rotation_euler.to_matrix()
                    c = mathutils.Vector((x, y, zc)) - R @ mathutils.Vector((0, 0, HIP))
                    x, y, z = c.x, c.y, c.z
            ch["root"].location = (x, y, z)
            ch["root"].rotation_euler = (pitch, 0, yw)
            ch["root"].keyframe_insert("location", frame=f)
            ch["root"].keyframe_insert("rotation_euler", frame=f)
        ch["falls"] = [(1 + int(round(ta * fps)), 1 + int(round(tb * fps))) for (ta, tb, *_r) in falls]
        for (ta, tb, *_r) in falls:
            free.append([max(1, 1 + int(round(ta * fps)) - 4), 1 + int(round(tb * fps)) + int(0.6 * fps)])   # take-off blend + landing settle
    sc["free_frames"] = json.dumps(free)
    sc["nofacing_frames"] = json.dumps(nofacing)

    t_ = 0.0
    for sh in spec["shots"]:
        fa = 1 + int(round(t_ * fps)); fb = min(n_frames, int(round((t_ + sh["dur"]) * fps)))
        t_ += sh["dur"]
        for cid, ch in chars.items():
            if "organs" not in ch:
                continue
            xs = sh.get("xray", {}).get(cid, sh.get("xray", {})) if sh.get("xray") else {}
            body = xs.get("body", [1.0, 1.0]); body = body if isinstance(body, list) else [body, body]
            show = set(anatomy.resolve(xs.get("show", []))); hl = set(anatomy.resolve(xs.get("highlight", [])))
            show |= hl
            dim = xs.get("dim", 0.35)
            for name, objs in ch["organs"].items():
                m0 = objs[0].active_material
                vis = name in show
                for o in objs:
                    o.hide_render = not vis; o.keyframe_insert("hide_render", frame=fa); o.keyframe_insert("hide_render", frame=fb)
                nt = m0.node_tree
                gl = 1.0 if name in hl else 0.0
                dv = 1.0 if (name in hl or not hl) else dim
                for f in (fa, fb):
                    nt.nodes["DIM"].outputs[0].default_value = dv
                    nt.nodes["DIM"].outputs[0].keyframe_insert("default_value", frame=f)
                    nt.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = gl
                    nt.nodes["Principled BSDF"].inputs["Emission Strength"].keyframe_insert("default_value", frame=f)
            for f, bv in ((fa, body[0]), (fb, body[1])):
                for xn in ch["xr"]:
                    xn.outputs[0].default_value = bv
                    xn.outputs[0].keyframe_insert("default_value", frame=f)

    def target_pos(tg):
        if "point" in tg:
            return mathutils.Vector(tg["point"])
        if "prop" in tg:
            if tg["prop"] not in made:
                raise ValueError(f"camera target prop {tg['prop']!r} unknown (have {sorted(made)})")
            return made[tg["prop"]].matrix_world.translation + mathutils.Vector(tg.get("offset", [0, 0, 0]))
        ch = chars[tg["char"]]
        off = mathutils.Vector(tg.get("offset", [0, 0, 0]))
        if "organ" in tg:
            objs = [o for n_ in anatomy.resolve([tg["organ"]]) for o in ch["organs"][n_]]
            return sum((o.matrix_world.translation for o in objs), mathutils.Vector()) / len(objs) + off
        if "bone" in tg:
            pb = ch["arm"].pose.bones[tg["bone"]]
            return ch["arm"].matrix_world @ pb.head + off
        if any(a <= sc.frame_current <= b for a, b in ch.get("falls", [])):      # tumbling: follow the torso, not the root
            return ch["arm"].matrix_world @ ch["arm"].pose.bones["DEF-spine.002"].head + off
        return ch["root"].matrix_world.translation + mathutils.Vector((0, 0, 1.0 * ch["root"].scale.z)) + off

    import random, syncfx
    impacts = [(1 + int(round(t * fps)), k) for t, k in syncfx.impacts(spec)]          # hero strikes and landings (frame, strength)
    shot_t0 = 0.0
    cams = []
    for i, sh in enumerate(spec["shots"]):
        cd = bpy.data.cameras.new(f"cam{i}")
        cd.clip_end = 3000 if T is not None else 400
        co = bpy.data.objects.new(f"cam{i}", cd)
        sc.collection.objects.link(co)
        te = bpy.data.objects.new(f"tgt{i}", None)
        sc.collection.objects.link(te)
        tc = co.constraints.new("TRACK_TO")
        tc.target, tc.track_axis, tc.up_axis = te, "TRACK_NEGATIVE_Z", "UP_Y"
        f0 = 1 + int(round(shot_t0 * fps))
        f1 = min(n_frames, int(round((shot_t0 + sh["dur"]) * fps)))
        m = sc.timeline_markers.new(f"shot{i}", frame=f0)
        m.camera = co
        cams.append((co, te, sh, f0, f1))
        shot_t0 += sh["dur"]
    if cams:
        sc.camera = cams[0][0]
    from bpy_extras.object_utils import world_to_camera_view

    def subject_pts(tg, frame="full"):
        """World points that must fit in frame for this shot's target (None for free-point targets). `frame`: full = head to feet, waist = head to hips,
        bust = head to chest (a real close-up: the face fills the picture and the camera is not pulled back to fit the legs)."""
        if "prop" in tg:
            lo, hi = sanity.prop_bbox(made[tg["prop"]])
            return [mathutils.Vector((x, y, z)) for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z)]
        if "char" in tg and "bone" in tg and "organ" not in tg:      # close-up on a body part: only that part has to fit (not feet to head)
            ch = chars[tg["char"]]
            return [ch["arm"].matrix_world @ ch["arm"].pose.bones[tg["bone"]].head]
        if "char" in tg and "organ" not in tg:
            ch = chars[tg["char"]]; a = ch["arm"]
            if frame in ("bust", "waist"):
                top = a.matrix_world @ a.pose.bones["DEF-head"].head + mathutils.Vector((0, 0, 0.22 * ch["root"].scale.z))      # crown of the head
                low = a.matrix_world @ a.pose.bones["DEF-spine.003" if frame == "bust" else "DEF-hips"].head
                return [top, low]
            return [a.matrix_world @ a.pose.bones[b].head for b in ("DEF-head", "DEF-foot.L", "DEF-foot.R")]
        return None

    # ---- camera obstacles (terrain stories): never sit inside / right next to a solid prop or a practical light, and keep big props out of the sight line
    obst, big, lamps = [], [], []
    if T is not None:
        pad = mathutils.Vector((0.8, 0.8, 0.8))
        for _n, o_ in made.items():
            lo_, hi_ = sanity.prop_bbox(o_)
            if hi_.z - lo_.z > 0.8:
                obst.append((lo_ - pad, hi_ + pad))
            if hi_.z - lo_.z > 1.8 and min(hi_.x - lo_.x, hi_.y - lo_.y) > 2.0:      # huts, towers, big rocks: they hide the subject
                big.append((lo_, hi_))
        lamps = [mathutils.Vector(l["pos"]) for l in spec.get("lights", [])]

    def seg_hits_box(p, q, lo_, hi_):
        """Does the segment p->q cross the box (slab test)? A subject standing inside the box does not count as hidden by it."""
        if all(lo_[i] <= q[i] <= hi_[i] for i in range(3)):
            return False
        t0_, t1_ = 0.0, 1.0
        for i in range(3):
            d_ = q[i] - p[i]
            if abs(d_) < 1e-9:
                if p[i] < lo_[i] or p[i] > hi_[i]:
                    return False
                continue
            ta_, tb_ = (lo_[i] - p[i]) / d_, (hi_[i] - p[i]) / d_
            if ta_ > tb_:
                ta_, tb_ = tb_, ta_
            t0_, t1_ = max(t0_, ta_), min(t1_, tb_)
            if t0_ > t1_:
                return False
        return True

    fit_log = []
    for si, (co, te, sh, f0, f1) in enumerate(cams):
        if rr is not None and not (f1 >= rr[0] and f0 <= rr[1]):
            fit_log.append({"shot": si, "skipped": "outside render range"})
            continue
        cam_path, tgt_path = [], []
        cam = sh["camera"]
        a0 = dict(az=0, dist=6, h=1.5, lens=38); a0.update(cam.get("from", {}))
        a1 = dict(a0); a1.update(cam.get("to", {}))
        is_char = "char" in cam["target"] and "organ" not in cam["target"] and "bone" not in cam["target"]

        def cam_pos(tp, az, dd, hh):
            cx, cy = tp.x + dd * math.sin(az), tp.y - dd * math.cos(az)
            if T is None:
                return mathutils.Vector((cx, cy, hh))
            base = tp.z - ((1.0 + cam["target"].get("offset", [0, 0, 0])[2]) if is_char else 0.0)   # with terrain, h is relative to the subject's feet (aim offset excluded)
            cz = max(base + hh, max(G(cx, cy), Gm(cx, cy)) + 0.8)       # above the rendered mesh, not only the analytic ground
            for _ in range(14):                                  # lift the camera until terrain does not hide the subject
                if T.line_clear((cx, cy, cz), (tp.x, tp.y, tp.z), 0.25) and mesh_clear((cx, cy, cz), (tp.x, tp.y, tp.z), 1.0):
                    break
                cz += 1.5
            return mathutils.Vector((cx, cy, cz))

        def bake(k, daz=0.0):
            for ob in (co, te, co.data):
                ob.animation_data_clear()
            cam_path.clear(); tgt_path.clear()
            for f in range(f0, f1 + 1):
                sc.frame_set(f)
                u = smooth((f - f0) / max(f1 - f0, 1))
                tp = target_pos(cam["target"])
                az = math.radians(lerp(a0["az"], a1["az"], u) + daz)
                dd, hh = lerp(a0["dist"], a1["dist"], u) * k, lerp(a0["h"], a1["h"], u) * (1 + (k - 1) * 0.5)
                co.data.lens = lerp(a0["lens"], a1["lens"], u)
                co.data.keyframe_insert("lens", frame=f)
                te.location = tp
                co.location = cam_pos(tp, az, dd, hh)
                cam_path.append(co.location.copy()); tgt_path.append(tp.copy())
                te.keyframe_insert("location", frame=f)
                co.keyframe_insert("location", frame=f)

        def cam_blocked(sight):
            """Reasons the baked camera path is unusable: inside/next to a prop, next to a practical light (blows out), or (sight) a big prop in front of the subject."""
            for i_, p in enumerate(cam_path):
                if T is not None:                                # the mesh itself: never inside it, never looking through it (same test as qa.py)
                    if p.z < Gm(p.x, p.y) + 0.3:
                        return [(f0 + i_, "camera inside the terrain")]
                    if not mesh_clear(p, tgt_path[i_], 1.0):
                        return [(f0 + i_, "terrain mesh hides the subject")]
                for lo_, hi_ in obst:
                    if lo_.x <= p.x <= hi_.x and lo_.y <= p.y <= hi_.y and lo_.z <= p.z <= hi_.z:
                        return [(f0 + i_, "camera inside a prop")]
                for lp in lamps:
                    if (p - lp).length < 2.5:
                        return [(f0 + i_, "camera next to a practical light")]
                if sight:
                    for lo_, hi_ in big:
                        if seg_hits_box(p, tgt_path[i_], lo_, hi_):
                            return [(f0 + i_, "a prop hides the subject")]
            return []

        def fits():
            bad = []
            tight = cam.get("frame", "full") in ("bust", "waist")           # a real close-up: more samples and room round the head (crouching / climbing poses move the head a lot)
            frs = (f0, f0 + (f1 - f0) // 4, (f0 + f1) // 2, f0 + 3 * (f1 - f0) // 4, f1) if tight else (f0, (f0 + f1) // 2, f1)
            lo_m, hi_m = (0.09, 0.91) if tight else (0.04, 0.96)
            for fr in frs:
                sc.frame_set(fr); bpy.context.view_layer.update()
                pts = subject_pts(cam["target"], cam.get("frame", "full"))
                if pts is None:
                    return []
                for p in pts:
                    c = world_to_camera_view(sc, co, p)
                    if not (lo_m <= c.x <= hi_m and lo_m <= c.y <= hi_m and c.z > 0):
                        bad.append((fr, round(c.x, 2), round(c.y, 2)))
                if T is not None and not (T.line_clear(tuple(co.matrix_world.translation), tuple(target_pos(cam["target"])), 0.1)
                                          and mesh_clear(co.matrix_world.translation, target_pos(cam["target"]), 1.0)):
                    bad.append((fr, "terrain blocks the view"))
            return bad

        sweep = (0, 25, -25, 50, -50, 90, -90, 135, -135, 180) if T is not None else (0,)
        done, relaxed = False, False
        for sight in ((True, False) if T is not None else (False,)):      # first insist on a clear sight line past big props, then (backup) only on clearance
            for k in (1.0, 1.2, 1.45, 1.75, 2.1, 2.5):          # auto-correct: orbit round the subject when terrain/props hide it, pull back until it fits
                for daz in sweep:
                    bake(k, daz)
                    bad = fits() or (cam_blocked(sight) if T is not None else [])
                    if not bad:
                        done = True
                        break
                    if not any(isinstance(b[1], str) for b in bad) and daz:
                        break                                    # framing (not terrain) problem: orbiting will not help, pull back instead
                if done:
                    break
            if done:
                relaxed = not sight and T is not None
                break
        if not done:
            raise RuntimeError(f"shot {si}: subject does not fit in frame / is hidden even at x2.5 distance (e.g. {bad[:3]})")
        fit_log.append({"shot": si, "dist_scale": k, "az_offset": daz, **({"relaxed_sight": True} if relaxed else {})})
        # ---- impact punch: on every hero strike / landing the camera jolts and the lens kicks in (same frames the sound effects use) ----
        for fe, strength in impacts:
            if not f0 <= fe <= f1 or not cam_path:
                continue
            i_ = min(fe - f0, len(cam_path) - 1)
            dist_ = max(2.0, (cam_path[i_] - tgt_path[i_]).length)
            rg = random.Random(fe)
            ax = mathutils.Vector((rg.uniform(-1, 1), rg.uniform(-1, 1), rg.uniform(-0.6, 0.6))).normalized()
            amp = 0.016 * dist_ * strength
            for j in range(10):
                f = fe + j
                if f > f1:
                    break
                dec = math.exp(-j / 2.6)
                co.location = cam_path[f - f0] + ax * amp * dec * math.cos(j * 1.9)
                co.keyframe_insert("location", frame=f)
                u_ = smooth((f - f0) / max(f1 - f0, 1))
                co.data.lens = lerp(a0["lens"], a1["lens"], u_) * (1 + 0.06 * strength * dec)
                co.data.keyframe_insert("lens", frame=f)
    sc["cam_fit"] = json.dumps(fit_log)
    sc["shot_info"] = json.dumps([dict(f0=f0, f1=f1, kind="char" if "char" in sh["camera"]["target"] else "free") for (_c, _t, sh, f0, f1) in cams])
    if os.environ.get("GRADE"):                              # per-shot exposure measured by autograde.py on real preview frames
        import grade
        g = json.load(open(os.environ["GRADE"]))
        if not g.get("ok", False):
            raise RuntimeError(f"GRADE {os.environ['GRADE']} belongs to a failed preview gate; fix the shots it lists first")
        grade.apply_grade(sc, [(f0, f1) for (_c, _t, _sh, f0, f1) in cams], [float(g.get("exposure", {}).get(str(i), 0.0)) for i in range(len(cams))])
    sc.frame_set(1)
    return spec

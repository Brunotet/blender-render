"""Headless Blender frame-range renderer (bpy module, Cycles CPU).

Usage:
  python render.py --start 1 --end 120 --step 2 --out frames
Hard-fails if any expected frame is missing after render.
"""
import argparse
import importlib.util
import os
import sys
import time

import bpy


def load_scene_module(path):
    spec = importlib.util.spec_from_file_location("scene_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", default="scenes/demo.py")
    p.add_argument("--start", type=int, default=None)
    p.add_argument("--end", type=int, default=None)
    p.add_argument("--frames", default="", help="comma list of frame numbers (instead of --start/--end/--step): a handful of frames, for previews")
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--out", required=True)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--fps", type=int, default=24)
    a = p.parse_args()
    pick = sorted({int(x) for x in a.frames.split(",") if x.strip()}) if a.frames else []
    if pick:
        a.start, a.end = pick[0], pick[-1]
    elif a.start is None or a.end is None:
        p.error("give --start and --end, or --frames")

    os.makedirs(a.out, exist_ok=True)
    os.environ["RENDER_RANGE"] = f"{a.start},{a.end}"     # director poses/fits only the shots this job renders
    mod = load_scene_module(a.scene)
    mod.build(bpy, a.fps)

    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = a.samples
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.render.resolution_x = a.width
    sc.render.resolution_y = a.height
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.fps = a.fps
    sc.render.threads_mode = "AUTO"

    frames = pick or list(range(a.start, a.end + 1, a.step))
    t0 = time.time()
    for i, f in enumerate(frames, 1):
        sc.frame_set(f)
        path = os.path.abspath(os.path.join(a.out, f"frame_{f:06d}.png"))
        sc.render.filepath = path
        t = time.time()
        bpy.ops.render.render(write_still=True)
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            sys.exit(f"FATAL: frame {f} was not written: {path}")
        print(f"frame {f} ({i}/{len(frames)}) {time.time() - t:.1f}s", flush=True)

    got = len([x for x in os.listdir(a.out) if x.endswith(".png")])
    if got != len(frames):
        sys.exit(f"FATAL: expected {len(frames)} frames, found {got}")
    print(f"done {len(frames)} frames in {time.time() - t0:.1f}s "
          f"({(time.time() - t0) / len(frames):.1f}s/frame)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Python-side tests for the `python` feature (src/python.rs).

Builds the crate as a Python extension for the interpreter running this script
(`cargo rustc --lib --crate-type cdylib --features pyo3`, PYO3_PYTHON = this
interpreter), imports it as `alice_codec`, checks that every name the module registers is
exported, the RGB -> YCoCg-R transform against the lifting steps written below
(Malvar's YCoCg-R) and its exact inverse, the encoder / decoder round trip, and
that the GIL-released functions give the same answer when called from many
threads at once on shared read-only arrays. Needs numpy.

The extension is built in the debug profile on purpose: debug assertions make
pyo3 abort on a misaligned pyclass (contents aligned above CPython's 16 bytes),
which a release build would run as silent undefined behaviour (src/python.rs
also asserts the alignment of every pyclass at compile time).

Usage: python3 scripts/test_python_bindings.py
Exit 1 when the build fails, when a test fails or when no test ran.
"""

from __future__ import annotations

import importlib.util
import math
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODULE = None  # set by load_module()


def build_extension() -> pathlib.Path:
    env = dict(os.environ)
    env["PYO3_PYTHON"] = sys.executable
    target_dir = pathlib.Path(env.get("CARGO_TARGET_DIR", ROOT / "target"))
    cmd = ["cargo", "rustc", "--lib", "--crate-type", "cdylib", "--features", "python"]
    profile = "debug"
    if sys.platform == "darwin":
        # the interpreter provides the Python symbols at import time; maturin passes the same
        # two arguments (a dependency's build script cannot add link arguments to this cdylib)
        cmd += ["--", "-C", "link-arg=-undefined", "-C", "link-arg=dynamic_lookup"]
    print("+", " ".join(cmd), f"(PYO3_PYTHON={sys.executable})", flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    out = target_dir / profile
    for name in ("libalice_codec.so", "libalice_codec.dylib", "alice_codec.dll"):
        if (out / name).is_file():
            return out / name
    raise SystemExit(f"no extension library found in {out}")


def load_module(lib: pathlib.Path, workdir: pathlib.Path):
    suffix = ".pyd" if sys.platform == "win32" else ".so"
    dest = workdir / f"alice_codec{suffix}"
    shutil.copyfile(lib, dest)
    spec = importlib.util.spec_from_file_location("alice_codec", dest)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {dest}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


from concurrent.futures import ThreadPoolExecutor

import numpy as np

EXPORTED = [
    "FrameEncoder", "FrameDecoder", "EncodedChunk", "rgb_to_ycocg_r_numpy", "ycocg_r_to_rgb_numpy",
    "segment_motion_numpy", "segment_chroma_numpy", "crop_bbox_numpy", "paste_bbox_numpy", "rle_encode_numpy",
    "version",
]
RNG = np.random.default_rng(20261128)


def ycocg_r(r: int, g: int, b: int) -> tuple[int, int, int]:
    """Malvar's lossless YCoCg-R lifting: Co = R - B, t = B + (Co >> 1), Cg = G - t, Y = t + (Cg >> 1)."""
    co = r - b
    t = b + (co >> 1)
    cg = g - t
    return t + (cg >> 1), co, cg


class ExportTests(unittest.TestCase):
    def test_every_registered_name_is_exported(self):
        self.assertEqual([n for n in EXPORTED if not hasattr(MODULE, n)], [])


class ColorTests(unittest.TestCase):
    def test_forward_is_ycocg_r_and_inverse_is_exact(self):
        rgb = RNG.integers(0, 256, size=3 * 4096, dtype=np.uint8)
        rgb[:6] = [0, 0, 0, 255, 255, 255]
        y, co, cg = MODULE.rgb_to_ycocg_r_numpy(rgb)
        px = rgb.reshape(-1, 3).astype(int)
        want = [ycocg_r(*p) for p in px]
        self.assertEqual(list(zip(y.tolist(), co.tolist(), cg.tolist())), want)
        back = MODULE.ycocg_r_to_rgb_numpy(y, co, cg)
        self.assertEqual(back.tolist(), rgb.tolist())

    def test_length_not_a_multiple_of_three_raises(self):
        with self.assertRaises(ValueError):
            MODULE.rgb_to_ycocg_r_numpy(np.zeros(5, dtype=np.uint8))


class PipelineTests(unittest.TestCase):
    def test_encode_decode_round_trip(self):
        w, h = 32, 16
        rgb = RNG.integers(0, 256, size=w * h * 3, dtype=np.uint8)
        chunk = MODULE.FrameEncoder(quality=100).encode(rgb, w, h, 1)
        self.assertEqual((chunk.width, chunk.height, chunk.frames), (w, h, 1))
        again = MODULE.EncodedChunk.from_bytes(bytes(chunk.to_bytes()))
        out = MODULE.FrameDecoder().decode(again)
        self.assertEqual(out.shape, (w * h * 3,))
        err = np.abs(out.astype(int) - rgb.astype(int))
        self.assertLessEqual(int(err.max()), 8, "quality 100 should be near lossless")

    def test_wrong_buffer_size_raises(self):
        with self.assertRaises(ValueError):
            MODULE.FrameEncoder().encode(np.zeros(10, dtype=np.uint8), 4, 4, 1)


class ThreadTests(unittest.TestCase):
    def test_gil_released_calls_agree_across_threads(self):
        h, w = 64, 64
        cur = RNG.integers(0, 256, size=(h, w), dtype=np.uint8)
        ref = cur.copy()
        ref[16:40, 20:44] = 255 - ref[16:40, 20:44]
        rgb = RNG.integers(0, 256, size=3 * w * h, dtype=np.uint8)
        mask, bbox, count = MODULE.segment_motion_numpy(cur, ref)
        serial_mask = (mask.tolist(), list(bbox), count)
        self.assertGreater(count, 0, "the inverted block must be found as motion")
        serial_ycc = [a.tolist() for a in MODULE.rgb_to_ycocg_r_numpy(rgb)]

        def job(i: int):
            if i % 2:
                m, b, c = MODULE.segment_motion_numpy(cur, ref)
                return ("mask", (m.tolist(), list(b), c))
            return ("ycc", [a.tolist() for a in MODULE.rgb_to_ycocg_r_numpy(rgb)])

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(job, range(64)))
        for kind, value in results:
            if kind == "mask":
                self.assertEqual(value, serial_mask)
            else:
                self.assertEqual(value, serial_ycc)


def main() -> int:
    global MODULE
    print(f"python {sys.version.split()[0]} ({sys.executable})", flush=True)
    lib = build_extension()
    with tempfile.TemporaryDirectory() as tmp:
        MODULE = load_module(lib, pathlib.Path(tmp))
        suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.testsRun == 0:
        print("no test ran", file=sys.stderr)
        return 1
    print(f"python bindings: {result.testsRun} tests, {len(result.failures)} failures, {len(result.errors)} errors")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())

"""Apply the pinned b13146 patch sequence before configuring a native build."""
from pathlib import Path
import argparse
import hashlib
import re
import difflib
import subprocess
import tempfile

PATCHES = {'llama-b13146-init-from-user-optional.patch': 'd3d989614084d372cff771ca2a54ab6a7325d7bb72a78d02d0e86d28b1224655', 'ggml-b13146-cuda-graph-key-stapel.patch': '0a7100953b4eb444e17670a6035ddfe8e4626864cd6dc3b28f90c8f1cb7540cc', 'ggml-b13146-cache-fill-registriert.patch': '251f01bc24dc86fd216af822e5e524fc7de99d9238dd64fea6e751612d7f3cff', 'llama-b13146-moe-bypass.patch': '2cf251d714502e7aed92771695fb1b22ea033e6512afe40a1549bef0c9404fd6', 'llama-b13146-mtp-entwurfslaenge.patch': '06b86e22343a5467c857ea050d32d4e32fb505fe7a0fee653be6d4caf37d518e', 'llama-b13146-schicht.patch': 'fac027ea894cf0dd05f94dc7da4c23305ad7226467c7c90920b4fd517039e576'}


def prepare(root, check_only=False):
    base = Path(__file__).resolve().parent / "patches"
    if {p.name for p in base.glob("*.patch")} != set(PATCHES):
        raise ValueError("Incomplete or unexpected patch set")
    paths = []
    touched = set()
    for name, digest in PATCHES.items():
        p = base / name
        raw = p.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(name)
        paths.append(str(p))
        touched.update(re.findall(r"^\+\+\+ b/(\S+)", raw.decode(), re.M))

    def apply(where, items, *flags):
        return subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--whitespace=nowarn", *flags, *items],
                              cwd=where, capture_output=True).returncode == 0

    if not touched or not (root / "common/speculative.cpp").is_file():
        raise ValueError("Missing b13146 source tree")
    with tempfile.TemporaryDirectory() as work:
        for i, path in enumerate(paths):
            patch = Path(work) / Path(path).name
            patch.write_bytes(Path(path).read_bytes().replace(b"\r\n", b"\n"))
            paths[i] = str(patch)
        initial = Path(work) / "initial"
        for rel in touched:
            (initial / rel).parent.mkdir(parents=True, exist_ok=True)
            (initial / rel).write_bytes((root / rel).read_bytes().replace(b"\r\n", b"\n"))
        for count in range(len(paths), -1, -1):
            stage = Path(work) / str(count)
            for rel in touched:
                (stage / rel).parent.mkdir(parents=True, exist_ok=True)
                (stage / rel).write_bytes((initial / rel).read_bytes())
            if not all(apply(stage, [p], "--reverse") for p in reversed(paths[:count])):
                continue
            if not all(apply(stage, [p]) for p in paths):
                continue
            # A matching branch in draft_simple can fool a reverse-apply check for draft_mtp.
            spec = (stage / "common/speculative.cpp").read_bytes()
            if hashlib.sha256(spec).hexdigest() != "bb60150701d938b781bbd302f5c038d5eea7ef8901af178f594103c150964da3":
                continue
            if check_only and count != len(paths):
                raise ValueError("Missing applied patch: " + paths[count])
            if count != len(paths):
                delta = Path(work) / "remaining.patch"
                with delta.open("wb") as stream:
                    for rel in sorted(touched):
                        before = (root / rel).read_bytes()
                        after = (stage / rel).read_bytes()
                        if before.replace(b"\r\n", b"\n") == after:
                            continue
                        stream.writelines(difflib.diff_bytes(difflib.unified_diff,
                            before.splitlines(True), after.splitlines(True),
                            ("a/" + rel).encode(), ("b/" + rel).encode()))
                if not apply(root, [str(delta)]):
                    raise ValueError("Cannot apply remaining patches")
            for rel in touched:
                if (stage / rel).read_bytes() != (root / rel).read_bytes().replace(b"\r\n", b"\n"):
                    raise ValueError("Source mismatch: " + rel)
            for name, digest in PATCHES.items():
                print(name, digest)
            return
    raise ValueError("Incompatible or partially applied patch sequence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    prepare(args.source, args.check)

"""Run the five-qubit checks, keeping builds and candidates out of the source tree."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
FACTORS = ("witness.npz", "square.npz")
LOG = "residues.txt"


def digest(path):
    with path.open("rb") as stream:
        value = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def check_files(folder, names):
    hashes = {}
    for line in (folder / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        checksum, name = line.split()
        hashes[name] = checksum
    for name in names:
        if digest(folder / name) != hashes.get(name):
            raise SystemExit(f"SHA-256 mismatch for {folder / name}")
        print(f"  PASS   SHA-256 of {name}")


def build(name):
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if not compiler:
        raise SystemExit("Install a C++17 compiler or set CXX to its executable.")
    shared = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    command = [compiler, "-O3", "-std=c++17", "-fPIC", shared,
               str(SRC / (name + ".cpp")), "-o", name + ".so"]
    if subprocess.run(command + ["-fopenmp"], capture_output=True).returncode:
        print(f"Building {name}.cpp without OpenMP.")
        subprocess.run(command, check=True)


def save_certificate(folder, rows):
    # Only persist a candidate after the exact check succeeds.
    folder.mkdir(parents=True, exist_ok=False)
    for name in FACTORS:
        shutil.copyfile(name, folder / name)
    (folder / LOG).write_text("".join(f"{p} {r}\n" for p, r in rows), encoding="ascii")
    lines = [f"{digest(folder / name)}  {name}\n" for name in (*FACTORS, LOG)]
    (folder / "SHA256SUMS").write_text("".join(lines), encoding="ascii")
    print(f"Saved verified factors and residues in {folder}")


def main():
    if not __debug__:
        raise SystemExit("Assertions are required. Remove -O/-OO and unset PYTHONOPTIMIZE.")
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--elementary", action="store_true", help="run the rational checks only")
    modes.add_argument("--quick", action="store_true",
                       help="run the rational checks and replay the recorded residues")
    modes.add_argument("--rebuild", nargs="?", const=Path("rebuilt"), type=Path, metavar="DIR",
                       help="generate and verify new factors, then save to a new directory")
    parser.add_argument("--data", type=Path, metavar="DIR",
                        help="read a different certificate directory (default: data/)")
    args = parser.parse_args()
    if args.data and (args.elementary or args.rebuild):
        parser.error("--data is for full or quick verification only")
    data = (args.data or ROOT / "data").resolve()
    output = args.rebuild.resolve() if args.rebuild else None
    if output and output.exists():
        parser.error(f"{output} already exists. Choose a new directory.")

    sys.path.insert(0, str(SRC))
    import elementary

    elementary.check()
    if args.elementary:
        print("Elementary checks only. The matrix certificate has not been verified.")
        return
    if args.quick:
        check_files(data, [LOG])
        lines = (data / LOG).read_text(encoding="ascii").splitlines()
        elementary.compare([tuple(map(int, line.split())) for line in lines])
        print("Quick check only. The 32 residues were read from a file, not recomputed.")
        return
    if sys.platform == "win32":
        parser.error("Use Linux, macOS or Windows Subsystem for Linux for the full check.")
    os.environ.setdefault("OMP_NUM_THREADS", "6")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    here = Path.cwd()
    with TemporaryDirectory(prefix="five_qubit_") as work:
        try:
            os.chdir(work)
            if not output:
                for name in FACTORS:
                    shutil.copyfile(data / name, name)
                # Validate the exact bytes the checker will read.
                shutil.copyfile(data / "SHA256SUMS", "SHA256SUMS")
                check_files(Path.cwd(), FACTORS)
            build("mod")
            if output:
                build("fast")
                print("Searching for candidate factors using floating point.", flush=True)
                subprocess.run([sys.executable, "-u", str(SRC / "generate.py")], check=True)
            print("Recomputing the integer certificate over 32 primes.", flush=True)
            import verify

            rows = verify.check()
            if output:
                save_certificate(output, rows)
            print("PASS   Exact certificate verified. The common gap exceeds 0.00595714 bits.")
        finally:
            os.chdir(here)


if __name__ == "__main__":
    main()

# Holevo nonadditivity: a five-qubit needle in a haystack

This repository accompanies Kun Fang’s paper of the same title. It contains the integer certificate for Proposition 7.1 and the code to verify the computational steps of the proof. Together with the analytic reductions in the paper, these checks establish a common gap greater than **0.00595714 bits** for the Holevo information, minimum output entropy and entanglement of formation.

## Verify the published certificate

Use 64-bit Linux or macOS, Python 3.10 or later, NumPy and a C++17 compiler. On Windows, run the Linux commands in WSL. Leave Python assertions enabled. Remove any `-O` or `-OO` flag and unset `PYTHONOPTIMIZE`.

~~~sh
git clone https://github.com/kunfang00/holevo-nonadditivity.git
cd holevo-nonadditivity
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 run.py
~~~

If you downloaded a ZIP, extract it and enter the directory containing `run.py`. Start with the `python3 -m venv .venv` line above. If your Python environment already has NumPy, you can run `python3 run.py` directly. The verifier works offline after setup.

The default command checks the elementary bounds and the two SHA-256 digests, builds the integer kernel in a temporary directory, and recomputes all 32 residues from the supplied factors. It never reads `data/residues.txt`. The final lines should be

~~~text
  floor(weighted trace / D^2) = 25058419
  PASS   Weighted trace < 2^30 D^2.
PASS   Exact certificate verified. The common gap exceeds 0.00595714 bits.
~~~

The quotient identifies the result in Eq. (75). The proof uses the strict integer inequality $N < 2^{30}D^2$. The verifier needs no floating-point eigensolver, optimizer or tolerance.

The [reference run](verification.txt) used Python 3.12.14, NumPy 2.3.5 and Apple Clang 15 on 64-bit Apple silicon. The serial check took about four minutes. All 32 recomputed residues matched the reference file.

## Other ways to run the code

| Command | What it checks | Requirements |
| --- | --- | --- |
| `python3 run.py --elementary` | The 36 branch pairs, Table 2, four tangents, uniform endpoints and the rational gap estimate | Python standard library |
| `python3 run.py --quick` | The elementary checks and the final integer comparison using the **recorded** residues | Python standard library |
| `python3 run.py --rebuild` | A new candidate found by numerical search, followed by the complete exact check | Same as the full check |
| `python3 run.py --data rebuilt` | A full rerun on the newly saved factors | Same as the full check |

The first two modes skip the matrix computation. Use the default command to verify the certificate in the paper.

The optional rebuild starts from the channel, runs a relaxed Douglas–Rachford iteration and rounds the candidate factors to integers. Only this search uses floating-point linear algebra. The program saves the new factors, residues and checksums to `rebuilt/` **after** the exact test passes. To choose a different output directory, use `python3 run.py --rebuild my-certificate`. The directory must be new. The files in `data/` remain unchanged. Different numerical bases can yield different valid certificates and quotients.

## How the code follows the proof

| Paper | Source | Computation |
| --- | --- | --- |
| Sections 4–6 | [elementary.py](src/elementary.py) | Checks the finite-field identities, coefficient signs, tangent and endpoint bounds, and Eq. (27) using integers and rational numbers. |
| Appendix A | [geometry.py](src/geometry.py) and [verify.py](src/verify.py) | Constructs the 25 representative blocks, their Gram matrices and the channel contribution. |
| Appendix B | [verify.py](src/verify.py) and [mod.cpp](src/mod.cpp) | Applies the projections to the integer factors and computes the partially transposed blocks. |
| Appendix C | [verify.py](src/verify.py), [mod.cpp](src/mod.cpp) and [elementary.py](src/elementary.py) | Evaluates the weighted trace modulo 32 primes and reconstructs the integer by the Chinese remainder theorem. |
| Optional search | [generate.py](src/generate.py) and [fast.cpp](src/fast.cpp) | Produces candidate Gram factors for a new certificate. |

See the [data guide](data/README.md) for the array layout, reference residues and integrity checks. [run.py](run.py) handles compilation and temporary files. Use it from the repository root instead of running the computational modules individually.

## Runtime and checks

- The compiler is selected from `CXX`, `g++` or `c++`. If needed, set `CXX` to a compiler executable, for example `CXX=clang++ python3 run.py`.
- OpenMP is optional. The default is six threads where supported. Use `OMP_NUM_THREADS=2 python3 run.py` to change it. Without OpenMP the native routines run serially.
- The full run reports progress for each prime. Allow several minutes for a serial run. Rebuilding requires additional time and memory.
- Run `python3 -m unittest discover -s tests` for the lightweight package tests. These check the release files and launcher separately from the matrix proof.

## Citation

Kun Fang, *Holevo nonadditivity: a five-qubit needle in a haystack* (2026). When citing a computation, include the repository commit you used. Machine-readable software citation details are in [CITATION.cff](CITATION.cff).

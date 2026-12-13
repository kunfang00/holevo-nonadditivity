# Certificate data

The two NumPy archives contain the integer factors used for Proposition 7.1. Their SHA-256 digests appear in the paper’s *Reproducibility and data availability* section and in [SHA256SUMS](SHA256SUMS). The default verifier checks the files before loading any arrays.

## Inspect the files

Run these commands from the repository root. On Linux use

~~~sh
(cd data && sha256sum -c SHA256SUMS)
~~~

On macOS use

~~~sh
(cd data && shasum -a 256 -c SHA256SUMS)
~~~

To inspect the array shapes and integer types without running the proof, use

~~~python
import numpy as np

for name in ("witness", "square"):
    with np.load(f"data/{name}.npz", allow_pickle=False) as arrays:
        for key in arrays.files:
            a = arrays[key]
            print(name, key, a.shape, a.dtype)
~~~

## Array layout

All indices start at zero.

| File | Key | Type and shape | Meaning |
| --- | --- | --- | --- |
| `witness.npz` | `A` | `int64`, 819 × 819 | Columns used to construct the relative vectors in Appendix B.1, with scale $2^{-32}$. |
| `witness.npz` | `codes` | `int32`, 819 entries | The character label $6s_j+t_j$ for column $j$. |
| `witness.npz` | `U` | `int64`, 5 × 5 | Input columns for the five auxiliary vectors, with scale $2^{-32}$. |
| `witness.npz` | `G0` through `G35` | `int32`, variable dimensions | Block factors for $k=6S+T$. The stored rows are the increasing indices $j$ with $s_j\ne S$ and $t_j\ne T$. The scale in the vector formula is $2^{-20}$. |
| `square.npz` | `L0` through `L24` | `int64`, 2 × n × n | The two slices give $L^{(0)}$ and $L^{(1)}$ in $L_\alpha=2^{-40}(L^{(0)}+\omega L^{(1)})$. The first block has $n=195$ and the other 24 have $n=190$. |

The order of the 25 representatives is `sectors` in [geometry.py](../src/geometry.py). As a check on normalization, Appendix A.3 gives $1500M_0[0,0]=265836$. The integer coefficients of this entry are `(265836, 0, 0, 0, 0)`.

## From the paper to the verifier

In [geometry.py](../src/geometry.py), `flags` uses $(g,h)=(a/b,1/b)$ for the branch $(a,b)$ in Section 2. This map permutes the six points on the conic. `H0` lists the 125 centered quadruples on one coordinate. `N_ORBITS` counts the 819 centered multisets of four positions. The input array `A` in the file is a seed for the projections in Appendix B.1. The moment operator $A$ in Section 7 is computed from the channel.

In [verify.py](../src/verify.py), `z` and `v` represent the images of $\omega$ and $\eta$ modulo a prime $p$. The six entries in `COEF` multiply $p_2,p_3,p_4,p_2^2,p_5,p_2p_3$ in the order of `geometry.cycles`.

| Code | Quantity for representative $\alpha$ |
| --- | --- |
| `T_alpha` | The diagonal Gram matrix $T_\alpha$ in Eq. (46) |
| `moment`, `M_coeff` | Five integer coefficient matrices in ascending powers of $\omega$ for $1500M_\alpha$ in Eq. (60) |
| `evalroot`, `DV` | $D V_\alpha$ from Eq. (70) modulo $p$, with $D$ stored as `DENOM` |
| `scaled_square` | $2^{80} L_\alpha L_\alpha^\dagger$ modulo $p$ |
| `DR` | $D R_\alpha$ in Eq. (71), using `TARGET` divided by 10000 for $541/2-10^{-4}$ |

The reversed indices in Eq. (70) are implemented with $J_{w,-\ell}$. The function `residue` sums the traces of the squares of $D R_\alpha$. The function `weighted` combines the four embeddings to obtain $N$ modulo $p$.

## Residues and reconstruction

[residues.txt](residues.txt) has 32 lines, each containing a prime $p$ and the least nonnegative residue of $N$ modulo $p$. The first and last pairs for the supplied certificate are

~~~text
67108471 55217264
67104031 16067556
~~~

The primes are the 32 largest primes below $2^{26}$ congruent to 1 modulo 30, in descending order. Appendix C bounds $N$ by $0\le N<2^{806}$. The product of the primes exceeds $2^{816}$, so the residues determine $N$ uniquely. With the denominator $D$ from Appendix C.1, integer division gives $\lfloor N/D^2\rfloor=25\,058\,419<2^{30}$.

Use `python3 run.py` to recompute the residues. The optional `--quick` mode accepts the stored residues as inputs and checks the reconstruction only after the elementary checks. The checksum of the log identifies the reference file. It cannot establish that the residues follow from the two factor archives.

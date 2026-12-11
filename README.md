# Code for Universal models for quantum permutation groups

Run the scripts from this directory with Python 3. Install the dependencies with `python3 -m pip install -r requirements.txt`.

For the exact partition-tensor examples in Section 9, run `python3 check_partitions.py` with assertions enabled. Its output is in `checks.txt`. The original documentation and provenance are in `partition-checks.md`.

Run `python3 flatcheck.py` for the convolution and Haar examples and the additional tests in Section 9. The file `flatcheck-output.txt` records the results. The shared module `partitions.py` enumerates partitions.

Run `python3 subgroup_heights.py` for the classical six-point action of Section 3. Its output is in `subgroup_heights-output.txt`.

Run `python3 finite_models.py` for the model spaces of the finite examples of Section 4 (allowed multiplicity vectors, component dimensions, homogeneity and stationarity tests). Its output is in `finite_models-output.txt`.

Run `python3 freeconj.py` for the free product checks of Section 5 (compressions of the regular representation of S_3, and fixed vectors of the generic model of S_3 * S_3 up to degree 4). Its output is in `freeconj-output.txt`.

The other programs (`klein.py`, `modelspace.py`, `weylpoints.py`, `certify.py`, `tangent.py`, `onepoint.py`, `fourpoint.py`, `gap.py`) are described in the text, and their recorded outputs are in the corresponding `-output.txt` files.

## Further programs

Run each command from this directory with assertions enabled. Each program has a corresponding `-output.txt` file. The checks in finite ranges illustrate steps in the proofs. The arguments for all tensor degrees are in the paper.

- `python3 affine.py` checks the affine reflections, the cyclic conjugation, the monomial traces and the small orbit bound of Section 3 for n from 3 through 20. The three heights printed are the formulas proved in the text.
- `python3 weyldense.py` computes the two rational numbers in Theorem 8.9. It uses exact pairs of fractions for the Eisenstein field and imports the Cayley transform from `weylpoints.py`.
- `python3 rational.py` checks the quaternion projections at N = 4 and constructs the completions of Section 11 for N from 5 through 50. Call `rational_point(N)` for the two-dimensional lines and the list of completing character permutations, in zero-based coordinates.
- `python3 primecycles.py` checks the cyclotomic congruence, the changes of Fourier labels, and the Heisenberg group calculation of Section 12 for the sample primes and lengths in its output.
- `python3 colors.py` checks the passage from two generators to conjugate copies, reduction under the sign changes, and transitivity for all reduced three-color patterns through length 7 in Lemma 12.6 and Theorem 12.7.


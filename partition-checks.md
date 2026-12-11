# Partition tensor checks

Companion code for *Flat models and partition tensors* by Banica and GPT.

Run from this folder:

```sh
python3 -m pip install -r requirements.txt
python3 check_partitions.py
```

Python 3 and NumPy are required. Run with assertions enabled (do not use `python -O`).

The checker uses `fractions.Fraction` and NumPy object arrays. It verifies:

- the order-two matrices, pairing values, and commutator difference;
- the order-four two-block coordinate and norm at phases +1 and -1;
- equality of the one-block tensors at these phases in degrees 1 through 4.

These are finite exact checks, not a proof of inner faithfulness or of the all-phase/all-degree statements. No external data or random sampling is used. `checks.txt` records the successful run packaged with this draft.

Provenance: extracted without changing the calculations from `code-models-1/code/check_partitions.py`, associated with Section 3 of `models-2.tex`. The documentation was adapted to this standalone draft.

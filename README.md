# One sigmoid unit · Why does the first update work?

I began [writing about machine learning](https://medium.com/@charliechenyuzhang) in 2018. My goal was to let readers check an explanation with a small experiment. The [archived Colab notebook](medium-ML-nn.ipynb) contains one empty code cell. A later [Python companion](neuron_demo.py) supplies the example below while preserving the original file.

## Work out one step by hand

The four inputs `−2, −1, 1, 2` have labels `0, 0, 1, 1`. With weight and bias both zero, the sigmoid outputs 0.5 everywhere.

| Quantity | First update |
|---|---|
| Prediction errors | `0.5, 0.5, −0.5, −0.5` |
| Mean error | `0`, so the bias stays zero |
| Mean of input × error | `(−1 − 0.5 − 0.5 − 1) / 4 = −0.75` |
| New weight at learning rate 0.2 | `0 − 0.2 × (−0.75) = 0.15` |

The first update already puts positive inputs above 0.5. The script checks two probes between the training points.

| Probe | Initial probability | After 1,000 steps |
|---|---:|---:|
| −0.5 | 0.5000 | 0.0888 |
| +0.5 | 0.5000 | 0.9112 |

These values come from the later demonstration. A single threshold can separate this dataset. Assigning the two inner points one label and the outer points the other gives a counterexample that more steps cannot fix.

<details>
<summary>Run the companion script</summary>

```sh
python3 neuron_demo.py
```

Only the Python standard library is needed. Set `steps=1` in `fit` to compare with the hand calculation. Restore 1,000 steps to reproduce the table. The built-in check verifies which side of 0.5 each probe lands on.

</details>

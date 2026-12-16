# Machine learning notes · A single sigmoid unit

This repository links to the [original article collection](https://medium.com/@charliechenyuzhang). The [archived Colab file](medium-ML-nn.ipynb) contains one empty code cell. Its original experiment cannot be recovered from that file.

## What one neuron can learn

Four synthetic points form a simple classification problem. Inputs −2 and −1 have label 0. Inputs 1 and 2 have label 1. The model starts with zero weight and bias, so its initial probability is 0.5 everywhere.

The gradient update adjusts the weight and bias using all four points. Two additional inputs, −0.5 and +0.5, probe either side of the boundary without repeating a training point.

| Probe | Initial probability | After 1,000 steps |
|---|---:|---:|
| −0.5 | 0.5000 | 0.0888 |
| +0.5 | 0.5000 | 0.9112 |

A new, separate [Python example](neuron_demo.py) shows how a sigmoid unit learns a threshold with gradient descent. It uses four synthetic points and the standard library. The original notebook remains unchanged.

Run the script, then change the number of optimization steps in `fit`. Compare the predicted probabilities at −0.5 and +0.5 as training progresses. The example has no external data or cloud requirements.

## Run the example

```sh
python3 neuron_demo.py
```

The printed values belong to this companion demonstration. For a revealing counterexample, assign the inner points one class and the outer points the other. A single threshold cannot separate those labels, however many optimization steps you take.

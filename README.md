# Machine learning notes • A single sigmoid unit

This repository links to the [original article collection](https://medium.com/@charliechenyuzhang). The [archived Colab file](medium-ML-nn.ipynb) contains one empty code cell. Its original experiment cannot be recovered from that file.

## How it works

A new, separate [Python example](neuron_demo.py) shows how a sigmoid unit learns a threshold with gradient descent. It uses four synthetic points and the standard library. The original notebook remains unchanged.

Run the script, then change the number of optimization steps in `fit`. Compare the predicted probabilities at −0.5 and +0.5 as training progresses. The example has no external data or cloud requirements.

## Offline check

```sh
python3 neuron_demo.py
```

## Results and limits

With the default 1,000 steps, the two probabilities were 0.0888 and 0.9112. These numbers belong only to the new teaching example. They are not results from the original articles.

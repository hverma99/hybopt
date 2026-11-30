# Quickstart

The scripts on this page are in `docs/examples/`, and the test suite runs them, so they work with the
current version of hybopt.

## Minimize a network output

A network is a list of weight matrices and bias vectors, an activation and an input box.
`minimize_output` embeds it with a method from the registry (see [Methods](methods.md)) and minimizes
one output over the box:

```{literalinclude} examples/quickstart.py
:language: python
```

The solution holds the optimal inputs `x`, the minimum `objective`, the solver's lower bound `bound`
and the solved Pyomo model `model`.

## Embed a network in a larger model

`embed` returns a Pyomo block. Attach it to a model and tie the network's inputs and outputs to the
model's own variables:

```{literalinclude} examples/embed_in_model.py
:language: python
```

The block keeps the inputs within the network's box, where the encoding is valid. A model can hold
several networks, each in its own block.

## From data to an optimum

`hybopt.ann` fits a ReLU or tanh network to data, and `hybopt.benchmarks` provides test functions to
sample. `FeedForwardNet.from_torch` turns the trained PyTorch model into a network to embed:

```{literalinclude} examples/surrogate_to_optimum.py
:language: python
```

It prints, for example (the numbers depend on the training):

```text
relative test error: 0.07
surrogate minimum -6.381 at x = [ 0.262 -2.   ]
peaks there: -4.918; its true minimum: -6.551
```

The optimum is exact for the surrogate, not for the function it approximates: with 7% error, the
surrogate puts the minimum somewhere else. More data, a larger network or longer training bring the
two closer. A surrogate saved with `surrogate.save(folder)` loads with `FeedForwardNet.load(folder)`.

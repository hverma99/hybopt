"""From data to an optimum: sample a function, fit a ReLU surrogate, and minimize the surrogate."""

from hybopt.ann import TrainSettings, fit_ann
from hybopt.benchmarks import get_function, sample_dataset
from hybopt.net import FeedForwardNet
from hybopt.solve import minimize_output

peaks = get_function("peaks")
data = sample_dataset(peaks, 2000, seed=0)  # input box = the function's domain, [-2, 2]^2

surrogate = fit_ann(
    data,
    split=(0.7, 0.15, 0.15),
    activation="relu",
    depth=2,
    width=20,
    settings=TrainSettings(epochs=200),  # short training, enough for the example
)
print("relative test error:", round(surrogate.metrics["test"]["rel_rmse"], 3))

net = FeedForwardNet.from_torch(surrogate.model, surrogate.lower_bound, surrogate.upper_bound)
solution = minimize_output(net, "relu.bigm_ia")
print(f"surrogate minimum {solution.objective:.3f} at x = {solution.x.round(3)}")
print(f"peaks there: {peaks(solution.x)[0]:.3f}; its true minimum: {peaks.function_min}")

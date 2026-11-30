"""Minimize the output of a small ReLU network, with each ReLU method."""

from hybopt.net import FeedForwardNet
from hybopt.solve import minimize_output

# y = 2 relu(x - 1) - relu(x) on the input box [-2, 3]; weights are shaped as in torch's nn.Linear
net = FeedForwardNet(
    weights=[[[1.0], [1.0]], [[2.0, -1.0]]],
    biases=[[-1.0, 0.0], [0.0]],
    activation="relu",
    lower_bound=[-2.0],
    upper_bound=[3.0],
)

solution = minimize_output(net, "relu.bigm_ia")  # HiGHS by default
print(f"minimum {solution.objective:.4f} at x = {solution.x}")  # minimum -1.0000 at x = [1.]

# The other ReLU methods change the bounds or the weights, not the optimum
for method in ["relu.bigm_obbt", "relu.bigm_scaled"]:
    print(method, round(minimize_output(net, method).objective, 4))  # -1.0 for both

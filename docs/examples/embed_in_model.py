"""Embed a network in a larger Pyomo model, tied to the model's own variables."""

import pyomo.environ as pyo

from hybopt.embed import embed
from hybopt.net import FeedForwardNet

# y = |x1 - x2| = relu(x1 - x2) + relu(x2 - x1) on the box [-5, 5]^2
net = FeedForwardNet(
    weights=[[[1.0, -1.0], [-1.0, 1.0]], [[1.0, 1.0]]],
    biases=[[0.0, 0.0], [0.0]],
    activation="relu",
    lower_bound=[-5.0, -5.0],
    upper_bound=[5.0, 5.0],
)

m = pyo.ConcreteModel()
m.x = pyo.Var(range(2))
m.y = pyo.Var()
m.nn = embed(net, "relu.bigm_ia", inputs=m.x, outputs=m.y)  # y = net(x), with x in the box
m.budget = pyo.Constraint(expr=m.x[0] + m.x[1] == 2)
m.objective = pyo.Objective(expr=m.y - 0.1 * m.x[0])

pyo.SolverFactory("appsi_highs").solve(m)
x = [pyo.value(m.x[i]) for i in range(2)]
print(f"objective {pyo.value(m.objective):.4f} at x = {x}")  # objective -0.1000 at x = [1.0, 1.0]

# Methods

A method writes a network into a Pyomo block. `minimize_output` and `embed` take it by key, and each
key starts with the activation it is for.

| Key | Network | What it does | Solver |
|---|---|---|---|
| `relu.bigm_ia` | ReLU | Big-M encoding with bounds from interval arithmetic: the baseline. | any MILP solver |
| `relu.bigm_obbt` | ReLU | Big-M with bounds tightened by solving LPs. Big-M coefficients get smaller, and neurons that the tighter bounds show to be always active or always inactive need no binary variable. | any MILP solver; the LPs use Gurobi if installed, else HiGHS |
| `relu.bigm_scaled` | ReLU | Big-M on a network with the same function whose weights and biases have the smallest total absolute value. The LP relaxation is the same as for `relu.bigm_ia`; only the size of the coefficients changes. | any MILP solver |
| `relu.bigm_scaled_obbt` | ReLU | `relu.bigm_obbt` on the scaled network of `relu.bigm_scaled`. The LP relaxation is the same as for `relu.bigm_obbt`; only the size of the coefficients changes. | any MILP solver; the LPs use Gurobi if installed, else HiGHS |
| `tanh.pq` | tanh | A convex piecewise-quadratic relaxation of tanh. `solution.bound` is a valid lower bound on the network's minimum. Options: `tol` (default 0.02), the largest band width per neuron, and `max_pieces` (default 12), the most pieces per neuron. On wide bounds `max_pieces` can stop the refinement before `tol` is met; hybopt then warns, and `solution.model.nn.max_band_width` gives the width reached. | Gurobi (`gurobi_direct`) |

The four ReLU methods are exact: they find the same optimum and differ in how quickly a solver gets
there. They follow Plate et al. (2026).

Options of a method go through `minimize_output` and `embed` as keyword arguments:

```python
solution = minimize_output(net, "tanh.pq", solver="gurobi_direct", tol=0.01)
```

## References

- Plate, C., Hahn, M., Klimek, A., Ganzer, C., Sundmacher, K., and Sager, S. (2026). An analysis of
  optimization problems involving ReLU neural networks. *Optimization and Engineering*.
  <https://doi.org/10.1007/s11081-026-10075-8>

# Piecewise-linear tanh benchmark

The study used the saved weights and the input box in each network's metadata. Each neuron has equally spaced knots between its interval-arithmetic preactivation bounds. Knot heights are exact tanh values. Between knots the activation uses linear interpolation.

## Accuracy on 60 networks

For each trained tanh network, accuracy.csv compares its PWL prediction with its original tanh prediction on the first 64 raw input rows of the corresponding saved dataset. These are deterministic sample errors in raw output units, not worst-case bounds or held-out test metrics. Across the 60 networks, the median of the per-network mean absolute errors was 1.8930 with four segments, 0.8240 with eight and 0.3143 with sixteen. The benchmark functions have different output scales.

## Optimization on three networks

pilot.csv contains 18 Gurobi solves: one saved single-hidden-layer, ten-neuron network per function, three segment counts and two encodings. exact.csv reports three nonlinear Gurobi solves on the same boxes, using tanh(z) = 2 logistic(2z) − 1. All 21 solves reached solver status 2 (optimal within tolerance). The time limit was 3000 seconds and the thread limit was two. Each runtime is one observation on a shared machine.

| Pieces per neuron | Median DCC seconds | Median SOS2 seconds |
|---|---:|---:|
| 4 | 0.131 | 0.063 |
| 8 | 0.202 | 0.121 |
| 16 | 0.545 | 0.145 |

Compare nn_output in pilot.csv with objective in exact.csv to assess the input chosen by PWL. For Peaks, the original NN evaluated at the SOS2 solution improved from −5.50942 (four pieces) to −6.04851 (eight or sixteen). Exact nonlinear optimization found −6.05197. The PWL solver bound applies only to the approximated network.

## Fixed-input correctness

The two-layer, ten-neuron-per-layer Peaks network was fixed at (0.37, −1.21). Both encodings matched an independently evaluated piecewise-linear forward pass within 0.000007 for each of the three segment counts. See fixed/fixed_inputs.csv. These runs exercised native Gurobi. The separate tests/test_pwl_network.py targets the registered Pyomo method.

## Method and error guarantee

On a segment [a,b], let t = (z−a)/(b−a). The activation is constrained to
(1−t)tanh(a) + t tanh(b). DCC uses binary segment selection. SOS2 allows at most
two neighboring knot weights to be nonzero. Both enforce the same interpolant.

The interpolation remainder gives absolute error at most
max|tanh″| (b−a)²/8. Since tanh″(z) = −2 tanh(z)(1−tanh²(z)), its largest
absolute value is 4/(3√3). The resulting single-neuron bound is
(b−a)²/(6√3). Doubling the uniform segment count divides this bound by four.
It applies to one activation at a fixed input. Errors can propagate through
the network weights. The chord lies above tanh on negative intervals and
below it on positive intervals, so the PWL optimization bound does not
certify the exact network minimum.

## Tests for the package implementation

The grid tests cover invalid counts, nested refinement, endpoint preservation,
curvature direction, and the interpolation error estimate on seeded random
intervals. The network integration test fixes two inputs in turn on a saved
two-layer network and minimizes and maximizes its output. It compares both
objectives with independent NumPy interpolation, for 4, 8 and 16 pieces.
DCC has HiGHS and Gurobi cases, and SOS2 uses Gurobi. In the local check the
eight grid tests passed. The integration test could not collect because Pyomo
was unavailable. The native Gurobi benchmark results above are separate.

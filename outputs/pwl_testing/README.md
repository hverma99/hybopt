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

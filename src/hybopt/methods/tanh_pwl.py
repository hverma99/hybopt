"""Embed a tanh network using the project's single-neuron PWL constraint."""

import math

import pyomo.environ as pyo

from hybopt.ann.checks import positive_int
from hybopt.bounds import interval_bounds
from hybopt.pwl import piecewise_linear_tanh
from hybopt.tanh_grid import tanh_grid


def add_pwl(block, net, representation="DCC", segments=8):
    """Use equal-width segments on each neuron’s interval bounds."""
    segments = positive_int(segments, "segments")
    if representation not in ("DCC", "SOS2"):
        raise ValueError("representation must be DCC or SOS2")
    bounds = interval_bounds(net)
    sizes = net.layer_sizes
    block.x = pyo.Var([(k, i) for k, width in enumerate(sizes[:-1]) for i in range(width)])
    block.y = pyo.Var(range(net.n_outputs))
    block.links = pyo.ConstraintList()
    for i in range(net.n_inputs):
        block.x[0, i].setlb(net.lower_bound[i])
        block.x[0, i].setub(net.upper_bound[i])
    for k, (weights, biases) in enumerate(zip(net.weights, net.biases), start=1):
        for i, (row, bias) in enumerate(zip(weights, biases)):
            affine = bias + sum(w * block.x[k - 1, j] for j, w in enumerate(row))
            if k == len(net.weights):
                block.links.add(block.y[i] == affine)
                continue
            lo, hi = (float(bound[i]) for bound in bounds[k - 1])
            output = block.x[k, i]
            if lo == hi:
                output.fix(math.tanh(lo))
                continue
            neuron = pyo.Block(concrete=True)
            block.add_component(f"neuron_{k}_{i}", neuron)
            neuron.z = pyo.Var(bounds=(lo, hi))
            block.links.add(neuron.z == affine)
            points = tanh_grid(lo, hi, segments)
            neuron.curve = piecewise_linear_tanh(neuron.z, output, points,
                                                 representation=representation)

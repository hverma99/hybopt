import re

import pytest

from hybopt.methods import METHODS, get_method
from hybopt.methods.relu import bigm_ia, bigm_obbt, bigm_scaled, bigm_scaled_obbt
from hybopt.methods.tanh import pq
from hybopt.methods.tanh_pwl import add_pwl


def test_registered_methods():
    assert METHODS == {
        "relu.bigm_ia": bigm_ia,
        "relu.bigm_obbt": bigm_obbt,
        "relu.bigm_scaled": bigm_scaled,
        "relu.bigm_scaled_obbt": bigm_scaled_obbt,
        "tanh.pq": pq,
        "tanh.pwl": add_pwl,
    }


def test_get_method():
    assert get_method("relu.bigm_ia", "relu") is bigm_ia
    assert get_method("tanh.pq", "tanh") is pq


@pytest.mark.parametrize("key", ["relu.bigm", "bigm_ia", "", "RELU.BIGM_IA"])
def test_unknown_method(key):
    keys = [
        "relu.bigm_ia",
        "relu.bigm_obbt",
        "relu.bigm_scaled",
        "relu.bigm_scaled_obbt",
        "tanh.pq",
        "tanh.pwl",
    ]
    available = re.escape(str(keys))
    with pytest.raises(KeyError, match=rf"unknown method .*; available: {available}"):
        get_method(key, "relu")


def test_method_for_another_activation():
    with pytest.raises(
        ValueError, match="method 'relu.bigm_ia' is for relu networks, but the network uses tanh"
    ):
        get_method("relu.bigm_ia", "tanh")

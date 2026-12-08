from typing import override

import jax.numpy as jnp
from jax import Array
from jax.scipy.stats import norm, poisson

from wasabi.observation_models.base import NoiseModel


class PoissonNoiseModel(NoiseModel):
    """y ~ Poisson(rate): the variance equals the mean."""

    @override
    def noise_var(self, rate: Array) -> Array:
        return rate

    @override
    def log_prob(self, y: Array, rate: Array) -> Array:
        return poisson.logpmf(y, rate).sum()


class GaussianNoiseModel(NoiseModel):
    """y ~ N(rate, var), with a fixed per-channel (or shared) variance."""

    var: Array

    @override
    def noise_var(self, rate: Array) -> Array:
        return jnp.broadcast_to(self.var, rate.shape)

    @override
    def log_prob(self, y: Array, rate: Array) -> Array:
        return norm.logpdf(y, rate, jnp.sqrt(self.noise_var(rate))).sum()

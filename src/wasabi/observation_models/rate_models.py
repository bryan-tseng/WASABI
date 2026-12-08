from typing import Self, override

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from jax import Array

from wasabi.observation_models.base import RateModel
from wasabi.utils import inv_softplus, polar, softplus


class LinearRateModel(RateModel):
    """rate(x) = link(D x + d), with the identity link.

    D has orthonormal columns (enforced by `project`), which pins the latent scale and
    leaves only an orthogonal ambiguity in the latent basis.
    """

    D: Array
    d: Array

    @classmethod
    def initialize(
        cls,
        num_channels: int,
        state_dim: int,
        key: Array,
        mean_rate: Array | None = None,
        **kwargs,
    ) -> Self:
        """Random orthonormal D, d matched to `mean_rate` when given (else zero)."""
        model = cls(
            D=polar(jr.normal(key, (num_channels, state_dim))),
            d=jnp.zeros(num_channels),
            **kwargs,
        )
        if mean_rate is None:
            return model
        return eqx.tree_at(lambda m: m.d, model, model.inverse_link(mean_rate))

    def link(self, eta: Array) -> Array:
        return eta

    def inverse_link(self, rate: Array) -> Array:
        return rate

    @property
    @override
    def num_channels(self) -> int:
        return self.D.shape[0]

    @override
    def rate(self, x: Array) -> Array:
        return self.link(self.D @ x + self.d)

    @override
    def basis_change(self, old: Self) -> Array:
        return polar(self.D.T @ old.D)

    @override
    def project(self) -> Self:
        return eqx.tree_at(lambda m: m.D, self, polar(self.D))


class SoftplusLinearRateModel(LinearRateModel):
    """rate(x) = softplus(D x + d; beta_emit) + 1e-4."""

    beta_emit: float = eqx.field(static=True, default=1.0)

    @override
    def link(self, eta: Array) -> Array:
        # floor keeps log(rate) and the diag(rate) noise away from zero
        return softplus(eta, self.beta_emit) + 1e-4

    @override
    def inverse_link(self, rate: Array) -> Array:
        return inv_softplus(jnp.clip(rate, 1e-3), self.beta_emit)

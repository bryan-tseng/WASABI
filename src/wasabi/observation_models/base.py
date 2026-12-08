from abc import abstractmethod
from typing import Self

import equinox as eqx
from jax import Array


class RateModel(eqx.Module):
    """The deterministic part of the observation: x_t -> rate(x_t) = E[y_t | x_t].

    Owns every fitted observation parameter, the constraints on them (`project`) and the
    latent basis they define (`basis_change`).
    """

    @property
    @abstractmethod
    def num_channels(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def rate(self, x: Array) -> Array:
        raise NotImplementedError

    @abstractmethod
    def basis_change(self, old: Self) -> Array:
        """M such that latents in `old`'s basis map to this model's basis, x_new = M x_old."""
        raise NotImplementedError

    def project(self) -> Self:
        """Pull parameters back onto their constraint set after a gradient step."""
        return self


class NoiseModel(eqx.Module):
    """The likelihood of y_t given its mean, independent across channels."""

    @abstractmethod
    def noise_var(self, rate: Array) -> Array:
        """Var[y | rate], the diagonal of the EKF measurement covariance."""
        raise NotImplementedError

    @abstractmethod
    def log_prob(self, y: Array, rate: Array) -> Array:
        """log p(y | rate), summed over channels."""
        raise NotImplementedError


class ObservationModel(eqx.Module):
    """y_t | x_t with mean rate_model.rate(x_t) and noise from noise_model.

    The EKF linearizes `rate` and uses diag(noise_var) as the measurement covariance;
    `log_prob` gives the marginal likelihood. Fitted parameters live in the rate model,
    e.g. the refit path "observation.rate_model.D".
    """

    rate_model: RateModel
    noise_model: NoiseModel

    @property
    def num_channels(self) -> int:
        return self.rate_model.num_channels

    def rate(self, x: Array) -> Array:
        return self.rate_model.rate(x)

    def noise_var(self, rate: Array) -> Array:
        return self.noise_model.noise_var(rate)

    def log_prob(self, y: Array, rate: Array) -> Array:
        return self.noise_model.log_prob(y, rate)

    def basis_change(self, old: Self) -> Array:
        return self.rate_model.basis_change(old.rate_model)

    def project(self) -> Self:
        return eqx.tree_at(lambda m: m.rate_model, self, self.rate_model.project())

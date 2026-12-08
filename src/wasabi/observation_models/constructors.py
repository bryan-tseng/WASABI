from jax import Array
import jax.numpy as jnp

from wasabi.observation_models.base import ObservationModel
from wasabi.observation_models.noise_models import GaussianNoiseModel, PoissonNoiseModel
from wasabi.observation_models.rate_models import LinearRateModel, SoftplusLinearRateModel


def SoftplusPoissonObservations(
    num_channels: int,
    state_dim: int,
    key: Array,
    mean_rate: Array | None = None,
    beta_emit: float = 1.0,
) -> ObservationModel:
    """y_t ~ Poisson(softplus(D x_t + d)), D random orthonormal, d matched to `mean_rate`."""
    rate_model = SoftplusLinearRateModel.initialize(
        num_channels, state_dim, key, mean_rate, beta_emit=beta_emit
    )
    return ObservationModel(rate_model, PoissonNoiseModel())


def LinearGaussianObservations(
    num_channels: int,
    state_dim: int,
    key: Array,
    mean: Array | None = None,
    noise_var: float | Array = 1.0,
) -> ObservationModel:
    """y_t ~ N(D x_t + d, noise_var), D random orthonormal, d = `mean` when given."""
    rate_model = LinearRateModel.initialize(num_channels, state_dim, key, mean)
    return ObservationModel(rate_model, GaussianNoiseModel(jnp.asarray(noise_var)))

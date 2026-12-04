from .adam_sampler import AdamSampler
from .adamw_sampler import AdamWSampler
from .base_sampler import BaseSampler
from .bfgs_sampler import BFGSSampler
from .gd_sampler import GDSampler
from .lbfgs_sampler import LBFGSSampler
from .muon_sampler import MuonSampler
from .newton_sampler import NewtonSampler
from .ngd_sampler import NGDSampler
from .svrg_sampler import SVRGSampler


def create_sampler(
    config: dict = None,
    *,
    sampler_name: str = None,
    sampler_params: dict = None,
) -> BaseSampler:
    """Factory that builds a sampler instance from a name and parameters.

    Two calling conventions are supported:
        create_sampler(config={"name": ..., ...})
        create_sampler(sampler_name="gd", sampler_params={...})
    """

    sampler_params = config.get('params', config)
    sampler_name = (sampler_name or config.get('name', 'gd')).lower()

    if sampler_name == 'gd':
        return GDSampler()

    elif sampler_name == 'ngd':
        return NGDSampler(sampler_params.get('mu', 0.3))

    elif sampler_name == 'adam':
        return AdamSampler(
            beta1=sampler_params.get('beta1', 0.9),
            beta2=sampler_params.get('beta2', 0.999),
            epsilon=sampler_params.get('epsilon', 1e-8),
            normalize_velocity=bool(sampler_params.get('normalize_velocity', True)),
            normalization_eps=sampler_params.get('normalization_eps', 1e-8),
        )

    elif sampler_name == 'adamw':
        return AdamWSampler(
            beta1=sampler_params.get('beta1', 0.9),
            beta2=sampler_params.get('beta2', 0.999),
            epsilon=sampler_params.get('epsilon', 1e-8),
            weight_decay=sampler_params.get('weight_decay', 1e-2),
            normalize_velocity=bool(sampler_params.get('normalize_velocity', True)),
            normalization_eps=sampler_params.get('normalization_eps', 1e-8),
        )

    elif sampler_name == 'muon':
        return MuonSampler(mu=sampler_params.get('mu', 0.95),
                           epsilon=sampler_params.get('epsilon', 1e-12))

    elif sampler_name == 'newton':
        return NewtonSampler(
            damping=sampler_params.get('damping', 1e-3),
        )

    elif sampler_name == 'svrg':
        return SVRGSampler(
            epoch_length=int(sampler_params.get('epoch_length', 10)),
        )

    elif sampler_name == 'lbfgs':
        return LBFGSSampler(
            history_size=int(sampler_params.get('history_size', 10)),
            epsilon=sampler_params.get('epsilon', 1e-8),
        )

    elif sampler_name == 'bfgs':
        return BFGSSampler(
            epsilon=sampler_params.get('epsilon', 1e-8),
        )

    else:
        raise ValueError(f"Unknown sampler name: {sampler_name}")

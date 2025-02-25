from datetime import datetime
from dataclasses import asdict, dataclass, is_dataclass
import itertools
from pathlib import Path
import time
from typing import Any, Callable, Optional, Tuple
from functools import wraps

import pyrallis
from rich.progress import Progress, MofNCompleteColumn
import torch
from torch.utils.data import DataLoader
import yaml

import criteria
from models import CNN, RandomTripletDataset
from options import MetricsOptions
from transforms import get_stats, get_transform
from utils import add_suffixe, format_time, merge_dict, set_seed

_metric_dict = dict()

def is_valid_metric(metric):
    return metric in _metric_dict

def list_valid_metrics():
    return list(_metric_dict.keys())

def register_metric(func: Callable):
    assert callable(func)

    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        value = func(*args, **kwargs)
        total_time = time.time() - start_time
        return MetricDict(value, total_time, start_time)

    _metric_dict[func.__name__] = wrapper
    
    return wrapper

# -------------------------------------------------------------------------- #

@dataclass
class MetricDict:
    """Dataclass to add metadata (computation time, execution date)
    to metrics values"""
    value: float
    total_time: float
    timestamp: float
    total_time_str: Optional[str] = None
    date: Optional[str] = None

    def __post_init__(self):
        self.total_time_str = format_time(self.total_time)
        dtime = datetime.fromtimestamp(self.timestamp)
        self.date = dtime.strftime("%Y-%m-%d %H:%M:%S")

class MetricsCollection(dict):
    """Custom dictionnary to enable acces with the attribute syntax
    and easy logging.
    attributes of instances are supposed to be :MetricDict:
    instances."""
    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def add_metric(self, name: str, value: MetricDict) -> None:
        self[name] = value

    def serialize(self, suffixe: Optional[str] = None):
        return {
            add_suffixe(name, suffixe): asdict(metric) 
            if is_dataclass(metric) else metric 
            for name, metric in self.items()
        }
    
    def dump(
        self, 
        path: Path, 
        suffixe: Optional[str] = None, 
        overwrite: bool = False
        ):
        """Dumps a metrics.yaml file containing all metrics in
        specified directory.

        Args:
            path (Path): logging dir.
            suffixe (Optional[str], optional): suffixe to add to the
                metrics. 
                Defaults to None.
            overwrite (bool, optional): If True, overwrite the
                :metrics.yaml: file if it exists. Else, only
                overwrite the conflicted keys.
                Defaults to False.
        """
        if overwrite:
            metrics = self.serialize()
        else:
            try: 
                with open(path / 'metrics.yaml', 'r') as yml:
                    old_metrics = yaml.safe_load(yml)
            except FileNotFoundError:
                old_metrics = {}

            metrics = merge_dict(old_metrics, self.serialize(suffixe))

        with open(path / 'metrics.yaml', 'w') as yml:
            yaml.dump(metrics, yml)
    
# -------------------------------------------------------------------------- #

@torch.no_grad()
def calc_metrics(
        options: MetricsOptions,
        target: torch.Tensor, 
        synth: torch.Tensor, 
        cnn: Optional[CNN] = None,
    ) -> MetricsCollection:
    """Computes metrics.

    Args:
        options (MetricsOptions): metrics options.
        target (torch.Tensor): target image.
        synth (torch.Tensor): synthetic image.
        init (Optional[torch.Tensor], optional): initialized
            synthetic image (niter=0).
            Defaults to None.
        cnn (Optional[CNN], optional): CNN for neural statistics
            extraction.
            Defaults to None.

    Returns:
        MetricsCollection: Metrics.
    """
    set_seed(options.seed)
    metrics_coll = MetricsCollection()
    projections = {
        k:get_transform(target, v) for k,v in options.projections.items()}

    for metric in options.metrics:
        if metric == 'style_distance':
            if target.size(-3) == 3:
                value = style_distance(target, synth, cnn, options)
                metrics_coll.add_metric(metric, value)
        elif metric == 'style_distance_stochastic':
            if target.size(-3) > 3:
                value = style_distance_stochastic(target, synth, cnn, options)
                metrics_coll.add_metric(metric, value)
        elif metric == 'style_distance_projected':
            if target.size(-3) > 3:
                for name, proj in projections.items():                    
                    value = style_distance(
                        proj(target), proj(synth), cnn, options)
                    metrics_coll.add_metric(f'style_distance_{name}', value)
        else:
            value = _metric_dict[metric](target, synth, options)
            metrics_coll.add_metric(metric, value)

    return metrics_coll

# -------------------------------------------------------------------------- #

def common_pixels(init: torch.Tensor, synth: torch.Tensor):
    """Computes common pixels between initial and final synthetic image.
    Used to detect failed synthesis.

    Args:
        synth (torch.Tensor): synthetic image.
        init (Optional[torch.Tensor], optional): initialized
            synthetic image (niter=0).

    Returns:
        Number: number of pixels in common.
    """
    return torch.isclose(init, synth).sum().item()

# ---------------------------------- Style --------------------------------- #

@register_metric
def style_distance(
        target: torch.Tensor, 
        synth: torch.Tensor, 
        cnn: CNN, 
        options: MetricsOptions
    ) -> dict:  
    """Computes 3-channel style distance between target and synthetic
    natural or projected images with CNN.
    Computes style distances using different neural statistics
    (e.g. 'mean', 'gramm', 'covariance', 'swd') given by attribute
    :options.fstyle:.

    Args:
        target (torch.Tensor): target image.
        synth (torch.Tensor): synthetic image.
        cnn (CNN): CNN for neural statistics extraction.
        options (MetricsOptions): metrics options.

    Returns:
        dict: dictionnary containing the style distances.
    """
    target_outputs = cnn(target)
    synth_outputs = cnn(synth)

    results = dict()
    for metric in options.fstyle:
        res = criteria.weighted_feature_distance(
            synth_outputs, target_outputs, metric, 
            weights=cnn.options.layers_weights, contributions=True, 
            sstyle=options.sstyle
        )
        names = [f'{metric}_{i}' for i in range(len(synth_outputs))] \
            + [f'{metric}_total']
        results = {**results, **dict(zip(names, res.squeeze().tolist()))}
    return results

@register_metric
def style_distance_stochastic(
        target: torch.Tensor, 
        synth: torch.Tensor, 
        cnn: CNN, 
        options: MetricsOptions
    ) -> dict:  
    """Computes stochastic style distance between target and
    synthetic multispectral images with CNN.
    Computes style distances using different neural statistics
    (e.g. 'mean', 'gramm', 'covariance', 'swd') given by attribute
    :options.fstyle:.

    Args:
        target (torch.Tensor): target image.
        synth (torch.Tensor): synthetic image.
        cnn (CNN): CNN for neural statistics extraction.
        options (MetricsOptions): metrics options.

    Returns:
        dict: dictionnary containing the style distances.
    """
    # Init random triplet sampler
    random_triplets = RandomTripletDataset(target.shape[-3])
    loader = DataLoader(random_triplets, batch_size=options.bstyle)

    results = torch.zeros(
        len(options.fstyle), 
        len(cnn.options.layers_weights) + 1, 
        device=target.device
    )
    for channels in loader:
        target_outputs = cnn(target[..., channels, :, :].squeeze(0))
        synth_outputs = cnn(synth[..., channels, :, :].squeeze(0))
        for i, metric in enumerate(options.fstyle):
            results[i].add_(
                channels.size(0) 
                * criteria.weighted_feature_distance(
                    synth_outputs, 
                    target_outputs, 
                    metric, 
                    weights=cnn.options.layers_weights, 
                    contributions=True, 
                    sstyle=options.sstyle
                )
            )
    
    names = []
    for metric in options.fstyle:
        names += [f'metric_{i}' for i in range(len(synth_outputs))] 
        names += ['metric_total']
    
    results.div_(len(random_triplets))
    return dict(zip(names, results.flatten().squeeze().tolist()))

# ------------------------------- Distrbutions ----------------------------- #

def distribution_distances(
        target: torch.Tensor, synth: torch.Tensor, nslice: int):
    """Computes distribution distances (band-wise Wasserstein
    distance and SWD) between target and synthetic images.

    Args:
        target (torch.Tensor): target image.
        synth (torch.Tensor): synthetic image.
        nslice (int): Number of slices for SWD

    Returns:
        dict: dictionnary containing the distribution distances.
    """
    return {
        'swd': criteria.sliced_wasserstein_distance(
            target, synth, nslice=nslice).item(),
        **dict(zip(
            [f'band_{i}' for i in range(target.size(-3))],
            criteria.histogram_loss1D(target, synth).sqrt().squeeze().tolist()
        ))
    }

@register_metric
def sliced_wasserstein_distance(
        target: torch.Tensor, synth: torch.Tensor, options: MetricsOptions):
    """Computes Sliced Wasserstein Distance (SWD) between target and
    synthetic images.

    Args:
        target (torch.Tensor): target image.
        synth (torch.Tensor): synthetic image.
        options (MetricsOptions): metrics options.

    Returns:
        Number: SWD
    """
    return criteria.sliced_wasserstein_distance(
        target, synth, nslice=options.nhist, batch_size=options.bhist).item()

@register_metric
def histograms(
        target: torch.Tensor, synth: torch.Tensor, options: MetricsOptions):
    """Computes histogram distances.

    Args:
        target (torch.Tensor): target image.
        synth (torch.Tensor): synthetic image.
        options (MetricsOptions): metrics options.

    Returns:
        dict: dictionnary containing histogram distances.
    """
    return distribution_distances(target, synth, nslice=options.bhist)

@register_metric
def color_statistics(
        target: torch.Tensor, synth: torch.Tensor, options: MetricsOptions):
    """Computes color statistics distances (mean, cov, RX).

    Args:
        target (torch.Tensor): target image.
        synth (torch.Tensor): synthetic image.
        options (MetricsOptions): metrics options.

    Returns:
        dict: dictionnary containing color statistics distances.
    """
    mut, covt = get_stats(target)
    mus, covs = get_stats(synth)
    bure_distance = torch.sqrt(
        torch.dist(mut, mus)**2 + criteria.bure_distance(covt, covs))
    return {
        'mean': torch.dist(mut, mus).item(),
        'covariance': torch.dist(covt, covs).item(),
        'RX': bure_distance.item()
    }

# ----------------------------- Fourier spectra ---------------------------- #

@register_metric
def spectral_radial_distance(
        target: torch.Tensor, synth: torch.Tensor, options: MetricsOptions):
    """Computes L-2 distance on azimuthal spectra (mean and band-wise).

    Args:
        target (torch.Tensor): target image.
        synth (torch.Tensor): synthetic image.
        options (MetricsOptions): metrics options.

    Returns:
        dict: dictionnary containing mean and band-wise radial
            spectral distances.
    """
    names = [f'band_{i}' for i in range(target.size(-3))]
    dist_mean = criteria.spectral_radial_distance(
        target.mean(dim=-3), synth.mean(dim=-3)).sqrt()
    dist_band = criteria.spectral_radial_distance(target, synth).sqrt()
    return {
        'mean': dist_mean.item(), 
        **dict(zip(names, dist_band.squeeze().tolist()))
    }

# -------------------------------- Gradients ------------------------------- #

@register_metric
def gradients_distance(
        target: torch.Tensor, synth: torch.Tensor, options: MetricsOptions):
    """Computes gradients distribution distances (along x and y axis
    and magnitude).

    Args:
        target (torch.Tensor): target image.
        synth (torch.Tensor): synthetic image.
        options (MetricsOptions): metrics options.

    Returns:
        dict: dictionnary containing gradients distances.
    """
    dt_x, dt_y, dt = criteria.image_gradient(target)
    ds_x, ds_y, ds = criteria.image_gradient(synth)
    return {
        'dx': distribution_distances(dt_x, ds_x, nslice=options.bgrad),
        'dy': distribution_distances(dt_y, ds_y, nslice=options.bgrad),
        'dmag': distribution_distances(dt, ds, nslice=options.bgrad),
    }


# ---------------------------------- Main ---------------------------------- #

def load_images(img: Path, device: torch.device) \
        -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    checkpoint: dict = torch.load(
        img / 'checkpoint.pt', weights_only=True, map_location=device)

    return checkpoint['target'], checkpoint['init'], checkpoint['synth']

@pyrallis.wrap()
def main(options: MetricsOptions):
    print(pyrallis.dump(options))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cnn = CNN(options.model).to(device)
    with Progress(*Progress.get_default_columns(), MofNCompleteColumn()) as p:
        imgs = [path for path in options.root.iterdir() if path.is_dir()]
        task = p.add_task('Images', total=len(imgs))
        for img in imgs:
            try:
                target, init, synth = load_images(img, device)
                metrics = MetricsCollection(
                    common_pixels=common_pixels(init, synth))
                metrics.dump(img, overwrite=options.overwrite)

                for name, trsf in options.transforms.items():
                    transform = get_transform(target, trsf)
                    metrics = calc_metrics(
                        options, transform(target), transform(synth), cnn)
                    metrics.dump(img, suffixe=name)
            except FileNotFoundError as e:
                print(e)

            p.advance(task)

if __name__ == '__main__':
    main()
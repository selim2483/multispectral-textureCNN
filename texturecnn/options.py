from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import List, Optional, Union

import pyrallis

from constants import LAYERS
from utils import remove_files

# --------------------------------- Options -------------------------------- #

@dataclass
class LogOptions:
    """Logging options for texture synthesis with CNN"""
    logroot: Path = field(default=Path('.'))
    logname: str = field(default_factory=str, init=False)
    loginterval: int = 1

    @property
    def logdir(self) -> Path :
        return self.logroot / self.logname

@dataclass
class ModelOptions:
    """Model options of the CNN"""
    # Architecture of the CNN (vgg[11,13,16,19], resnet[34,50], 
    # googlenet)
    architecture: str = 'vgg19'
    # Weights of the CNN. 
    # If None, use random initialization. 
    # If 'imagenet', use ImageNet default pretrained weights. 
    # Else, should be the path of the pickle containing the
    # pretrained weights.
    weights: str = 'imagenet'
    # Layers to extract for Gram matrices
    layers: Optional[List[int]] = None
    # Weights $w_l$ of the quadratic differences between Gram matrices 
    layers_weights: Optional[List[float]] = None
    
    def __post_init__(self):
        self.layers = self.layers or LAYERS[self.architecture][0]
        self.layers_weights = (
            self.layers_weights or LAYERS[self.architecture][1])

@dataclass
class Options:
    """CNN Texture Synthesis options"""
    # Path of the target texture. 
    # Can be a list of path or a root path to perform synthesis for
    # multiple target successively 
    imgs: Union[List[Path], Path]
    resolution: Optional[int] = None
    source: Optional[str] = None
    bands: Optional[list] = None
    # Transforms to use.  
    # Use 'stochastic' to use stochastic style distance as objective. 
    # Use 'pca' to perform PCA on the single image and use the 3
    # principal components image.
    # Use path of a previously saved transformation to use it. 
    # Use path of an image to perform color transfer. 
    transforms: list = field(default_factory=lambda: [None])
    nsteps: int = 500
    lossmag: int = 1.
    # Learning rate
    lr: float = 1.
    # Number of triplets drawn at each iterations for stochastic
    # style distance
    nstyle: int = 1
    # Batch size of stochastic style distance
    bstyle: int = 1
    # Magnitude of the noise used for initialization of the
    # synthetic image
    noisemag: float = .1

    model: ModelOptions = field(default_factory=ModelOptions)
    log: LogOptions = field(default_factory=LogOptions)

    def __post_init__(self):
        if isinstance(self.imgs, Path):
            if self.imgs.is_dir():
                self._imgs = self.imgs.iterdir()
            elif self.imgs.is_file():
                self._imgs = iter([self.imgs])
            else:
                raise ValueError(
                    f"Path {self.imgs} does not exists")
        else:
            self._imgs = iter(self.imgs)

        self.model.layers_weights = [
            self.lossmag * w for w in self.model.layers_weights]
        
    def __next__(self):
        # Load new image path
        self.img = next(self._imgs)
        self.log.logname = self.img.stem
        if self.log.logdir.exists():
            remove_files(self.log.logdir)
        else:
            os.makedirs(self.log.logdir)

        with open(self.log.logdir / 'options.yaml', 'w') as yml:
            pyrallis.dump(self, yml)

        print(self.img)
        return self.img

# -------------------------------- Metrics --------------------------------- #

@dataclass
class MetricsOptions:
    """Texture synthesis metrics options"""
    # Root of experiments.
    root:         Path
    # Random seed for reproductibility.
    seed:         int  = 0
    # Overwrites the existing metrics.yaml file.
    overwrite:    bool = True
    # Metrics to compute. Full list available in :metrics.py:.
    metrics:      list = field(default_factory=list)
    # Transformation to perform on images befor computing metrics.
    # Follows the same typing as the :transforms: parameter in 
    # :synthesis.py:
    # Use raw: none to perform no transformation.
    transforms:   dict = field(default_factory=dict)
    # Style distance batch size.
    bstyle:       int  = 1
    # Number of slice for SWD on CNN features.
    sstyle:       int  = 1
    # Neural statistics to use : 'mean', 'gram', 'covariance', 'swd'.
    fstyle:       list = field(
        default_factory=lambda: ['mean', 'gram', 'covariance', 'swd'])
    # Projection to use for the :style_distance_projected: metric.
    projections:  dict = field(default_factory=dict)
    # Number of slices for SWD.
    nhist:        int  = 1000
    # SWD batch size.
    bhist:        int  = 250
    # Number of slices for SWD on gradients images.
    ngrad:        int  = 1000
    # Gradients SWD batch size.
    bgrad:        int  = 250
    
    model:        ModelOptions = field(default_factory=ModelOptions)
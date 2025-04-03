# Multispectral Texture Synthesis Using RGB Convolutionnal Neural Networks

[![arxiv](https://img.shields.io/badge/arxiv-2410.16019-brightgreen)](https://arxiv.org/abs/2410.16019) [![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC_BY--NC_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

Official PyTorch implementation for the paper *Multispectral Texture Synthesis Using RGB Convolutionnal Neural Networks*

### Environment, dependencies and installation

Dependencies, libraries and versions are given in the `pyproject.toml` file.
Straightforward installation can be done using poetry : 
```
git clone https://github.com/selim2483/multispectral-textureCNN.git
cd multispectral-textureCNN
poetry install
```

If poetry is not installed it can be done with pipx:
```
pipx install poetry
```

### Data
#### HyTexiLa

The HyTexiLa dataset used in the paper can be downloaded following the instructions given [here](https://color.univ-lille.fr/datasets)

#### Color palettes
Exemples of natural texture images that served as color palette in the paper can be downloaded with the following CLIs: 
```
texture_imgnames=("bois.png" "briques.png" "mur.png" "tissu.png" "nuages.png" "pebbles.jpg" "wall1003.png")

for fname in "${texture_imgnames[@]}"; do
    wget -c "https://raw.githubusercontent.com/storimaging/Images/main/Textures/$fname""
done
```

### Synthesis

Perform exemplar texture synthesis to generate synthetic image and checkpoints that can be found in the wanted logging directory ```log.logroot\img_name```.
```
poetry run python texturecnn/synthesis.py --config_path config/synthesis.yaml
```

Synthesis parameters can be specified in the config ```.yaml``` file or using CLI.
```
Options:
  CNN Texture Synthesis options

  --imgs List|Path      Path of the target texture. Can be a list of path or a root path to perform synthesis for multiple target successively (default: None)
  --resolution [int]
  --source [str]
  --bands [list]
  --transforms list     Transforms to use. Use 'stochastic' to use stochastic style distance as objective. Use 'pca' to perform PCA on the single image and use the 3 principal components image. Use path of a
                        previously saved transformation to use it. Use path of an image to perform color transfer. (default: [None])
  --nsteps int          
  --lossmag int         
  --lr float            Learning rate (default: 1.0)
  --nstyle int          Number of triplets drawn at each iterations for stochastic style distance (default: 1)
  --bstyle int          Batch size of stochastic style distance (default: 1)
  --noisemag float      Magnitude of the noise used for initialization of the synthetic image (default: 0.1)

ModelOptions ['model']:
  Model options of the CNN

  --model.architecture str
                        Architecture of the CNN (vgg[11,13,16,19], resnet[34,50], googlenet) (default: vgg19)
  --model.weights str   Weights of the CNN. If None, use random initialization. If 'imagenet', use ImageNet default pretrained weights. Else, should be the path of the pickle containing the pretrained weights.
                        (default: imagenet)
  --model.layers [List]
                        Layers to extract for Gram matrices (default: None)
  --model.layers_weights [List]
                        Weights $w_l$ of the quadratic differences between Gram matrices (default: None)

LogOptions ['log']:
  Logging options for texture synthesis with CNN

  --log.logroot Path    
  --log.loginterval int
```

### Evaluation

Evaluate texture synthesis to generate a ```metrics.yaml``` file in the logging directory of the image. It contains the specified metrics and additional metadata (date and computation time).
```
poetry run python texturecnn/metrics.py --config_path config/metrics.yaml
```

Metrics parameters can be specified in the config ```.yaml``` file or using CLI.
```
MetricsOptions:
  Texture synthesis metrics options

  --root Path           Root of experiments. (default: None)
  --seed int            Random seed for reproductibility. (default: 0)
  --overwrite bool      Overwrites the existing metrics.yaml file. (default: True)
  --metrics list        Metrics to compute. Full list available in :metrics.py:. (default: [])
  --transforms dict     Transformation to perform on images befor computing metrics. Follows the same typing as the :transforms: parameter in :synthesis.py: Use raw: none to perform no transformation.
                        (default: {})
  --bstyle int          Style distance batch size. (default: 1)
  --sstyle int          Number of slice for SWD on CNN features. (default: 1)
  --fstyle list         Neural statistics to use : 'mean', 'gram', 'covariance', 'swd'. (default: ['mean', 'gram', 'covariance', 'swd'])
  --projections dict    Projection to use for the :style_distance_projected: metric. (default: {})
  --nhist int           Number of slices for SWD. (default: 1000)
  --bhist int           SWD batch size. (default: 250)
  --ngrad int           Number of slices for SWD on gradients images. (default: 1000)
  --bgrad int           Gradients SWD batch size. (default: 250)

ModelOptions ['model']:
  Model options of the CNN

  --model.architecture str
                        Architecture of the CNN (vgg[11,13,16,19], resnet[34,50], googlenet) (default: vgg19)
  --model.weights str   Weights of the CNN. If None, use random initialization. If 'imagenet', use ImageNet default pretrained weights. Else, should be the path of the pickle containing the pretrained weights.
                        (default: imagenet)
  --model.layers [List]
                        Layers to extract for Gram matrices (default: None)
  --model.layers_weights [List]
                        Weights $w_l$ of the quadratic differences between Gram matrices (default: None)
```
### Acknowledgments
This work was co-financed by ONERA and Agence Innovation Défense (AID).
The implementation of the style loss and the synthesis algorithm from [Gatys et al.](https://arxiv.org/abs/1505.07376) was adapted from [here](https://storimaging.github.io/notebooksImageGeneration/).

### License
This work is under the CC-BY-NC-4.0 license.

### Citation
If you find our project useful for your work please cite:

```
@arcticle{ollivier2024_MStextureCNN,
  title = {Multispectral Texture Synthesis Using RGB Convolutionnal Neural Networks},
  author = {Ollivier, Sélim and Gousseau, Yann and Lefebvre, Sidonie},
  archivePrefix = {arXiv},
  eprint = {2410.16019},
  year={2024}
}
```

---

[Sélim Ollivier](https://scholar.google.com/citations?hl=en&user=vH5iVW8AAAAJ) | [Yann Gousseau](https://scholar.google.com/citations?hl=en&user=iIUyg0gAAAAJ) | [Sidonie Lefebvre](https://scholar.google.com/citations?hl=en&user=5i8mCSwAAAAJ)
# uniAtlas: Training-Free Universal Multimodal Atlas Building

[![arXiv](https://img.shields.io/badge/arXiv-2612.01417-b31b1b.svg)](https://arxiv.org/abs/2612.01417)

uniAtlas builds monomodal and multimodal medical image atlases with the pretrained registration model [MultiGradICON](https://github.com/uncbiag/uniGradICON), without any training or hyperparameter tuning. The multimodal atlases can help create a common coordinate system for your medical imaging pipelines with multiple modalities.

<p align="center"><img src="assets/teaser.png" width="600" alt="uniAtlas builds atlases of brain, lung, abdominal organs and knee from CT and MRI"></p>

## Installation

```bash
git clone https://github.com/ucsdbiag/uniAtlas.git
cd uniAtlas
conda create -n uniatlas python=3.10 -y
conda activate uniatlas
# Install PyTorch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install -e .
```

This installs two commands, `uniatlas-prepare` and `uniatlas-build`. The MultiGradICON weights are downloaded into `~/.cache/uniatlas/` the first time you run `uniatlas-build`. If you already have them, pass `--weights PATH` instead.

## Quick start

### 1. Organize your dataset

Put the images of each modality in their own folder, under `images/`. Segmentations are optional. Put them in `segmentations/` and give each one the same file name as its image. Both NIfTI (`.nii`, `.nii.gz`) and NRRD (`.nrrd`) files work.

```text
dataset/kidney/
├── ct/
│   ├── images/case001.nii.gz
│   └── segmentations/case001.nii.gz
└── mri/
    ├── images/case101.nii.gz
    └── segmentations/case101.nii.gz
```

**Modalities.** uniAtlas builds one atlas per modality folder. You can use any number of folders, such as `ct/`, `t1/` and `t2/`. With a single folder, you get a monomodal atlas. Since every image is registered to the atlas of every modality, the build time grows with both the number of images and the number of modalities.

**Intensity normalization.** The folder name also decides how the images are normalized. MultiGradICON expects inputs in [0, 1], so each image is rescaled before it goes into the network. Folders named `ct`, or with `ct` as a separate word in the name such as `ct_arterial` or `abdomen-ct`, are treated as CT. Their images must be in Hounsfield units, and uniAtlas clips them to [-1000, 1000] HU. All other folders are treated as MRI, and uniAtlas clips their images between the minimum and the 99th percentile. Both commands print how they treat each folder, and `--modality-type` changes it, for example `--modality-type cbct=ct`. This only changes what the network sees. The atlases are built from the original images and keep their intensity range. Where a warped image has no data, it counts as air (-1000 HU) in a CT atlas and as 0 in an MRI atlas.

**Segmentations.** Each image can have one segmentation file. In it, 0 is background and each structure has its own label from 1 to 255. If you segment several structures, keep them together in that file. Use the same label for a structure in every modality, for example 1 for the liver in both CT and MRI. uniAtlas compares segmentations across modalities. During preprocessing, segmentations can be used to crop and center the images. During atlas building, they can guide the registration (`--seg-guidance`) and are combined by majority vote into atlas segmentations.

### 2. Preprocess the images

Atlas building needs every image and segmentation on the same voxel grid and in the same orientation. If your data is already like this, go to step 3. `uniatlas-build` checks the grid and stops with an error if something does not match.

Otherwise, `uniatlas-prepare` does this for you. It reorients all images to RAS and resamples them onto a shared grid. If all images already share a grid, that grid is kept. If they don't, the new grid covers all images. Its spacing is the median of the inputs unless you set `--spacing`.

For images that are already aligned, such as brain MRI registered to MNI space, run it without cropping or centering so the images keep their positions.

```bash
uniatlas-prepare --input dataset/brain --output prepared/brain
```

Images that are not aligned, such as abdominal scans from different scanners, need to be centered so that they overlap. `--center image` moves the center of each image to the origin, for example to build a full abdominal atlas. To build an atlas of a single organ instead, crop each image around the organ and move the center of the organ to the origin.

```bash
# Full abdominal atlas
uniatlas-prepare --input dataset/abdomen --output prepared/abdomen \
    --center image --spacing 2 2 2

# Kidney atlas (use the kidney's label in your segmentations instead of 3)
uniatlas-prepare --input dataset/kidney --output prepared/kidney \
    --crop-labels 3 --center organ --spacing 2 2 2
```

These are all options of `uniatlas-prepare`.

| Option            | Type  | Description                                                                                                                | Default                                    |
| ----------------- | ----- | -------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| `--crop-labels`   | list  | Crop each image to the bounding box of these label IDs                                                                     | no cropping                                |
| `--margin-mm`     | float | Margin around the cropped box, in mm                                                                                       | 10                                         |
| `--center`        | str   | `organ` moves the center of the labeled region to the origin, `image` moves the image center there, `none` keeps positions | `none`                                     |
| `--spacing`       | list  | Grid spacing in mm, in x y z order                                                                                         | median spacing of the inputs               |
| `--modality-type` | str   | CT or MRI normalization for a modality folder, `NAME=ct` or `NAME=mri` (repeatable)                                        | from the folder name                       |

### 3. Build the atlases

Point `uniatlas-build` at the prepared folder.

```bash
uniatlas-build --data prepared/kidney --output atlases/kidney
```

For more accurate atlases, turn on instance optimization and segmentation guidance. If you build multimodal atlases and have segmentations, we recommend segmentation guidance because it gives the best alignment between modalities. It needs a segmentation for every image.

```bash
uniatlas-build --data prepared/kidney --output atlases/kidney_io_seg \
    --labels 3 --io-steps 50 --seg-guidance
```

With several GPUs, add `--gpus 0,1,2,3` or `--gpus all` to run the registrations in parallel. All other settings are listed under [Options](#options).

A build prints its progress and the remaining time of every iteration. If it stops before the end, run the same command again with `--resume`. It continues after the last finished iteration.

### 4. Outputs

Each modality gets its own folder in the output, named like its folder in the dataset. All settings are given on the command line, and `uniatlas-build` saves them in `config.json` so you can see later how an atlas was built.

```text
atlases/kidney/
├── ct/
│   ├── atlas.nrrd           # CT atlas
│   ├── segmentation.nrrd    # CT atlas segmentation (with --seg-guidance or --save-segmentations)
│   └── iterations/          # atlas_0.nrrd (initial mean) ... atlas_6.nrrd,
│                            # segmentation_0.nrrd ... segmentation_6.nrrd
├── mri/
│   ├── atlas.nrrd           # MRI atlas, in the same space as the CT atlas
│   ├── segmentation.nrrd
│   └── iterations/
└── config.json              # written by uniatlas-build, records the settings of this build
```

## Multimodal alignment

Because uniAtlas builds the atlases of all modalities together, they end up in the same space. The figure overlays the atlas segmentations of each modality. In the top row, each atlas was built on its own, and the segmentations do not line up. In the bottom row, the atlases were built jointly with uniAtlas, and the segmentations match without any registration between the atlases. Both rows use instance optimization and segmentation guidance, which give the closest alignment.

<p align="center"><img src="assets/alignment.png" width="700" alt="Atlas segmentations of separately and jointly built atlases for kidney, liver, spleen, Duke liver and IXI brain"></p>

## Example with Learn2Reg data

This example builds CT and MRI atlases from the AbdomenMRCT dataset of [Learn2Reg](https://learn2reg.grand-challenge.org/). Download the training data from the [Learn2Reg datasets page](https://learn2reg.grand-challenge.org/Datasets/) and extract `AbdomenMRCT.zip`. The dataset has 57 CT and 48 MRI scans of the abdomen, all with segmentations of the liver (1), spleen (2), right kidney (3) and left kidney (4). File names ending in `_0001` are CT, and file names ending in `_0000` are MRI.

Sort the files into the uniAtlas layout.

```bash
mkdir -p dataset/abdomen/{ct,mri}/{images,segmentations}
cp AbdomenMRCT/imagesTr/*_0001.nii.gz dataset/abdomen/ct/images/
cp AbdomenMRCT/labelsTr/*_0001.nii.gz dataset/abdomen/ct/segmentations/
cp AbdomenMRCT/imagesTr/*_0000.nii.gz dataset/abdomen/mri/images/
cp AbdomenMRCT/labelsTr/*_0000.nii.gz dataset/abdomen/mri/segmentations/
```

Two MRI scans in this dataset have segmentation errors. In `AbdomenMRCT_1084_0000` the segmentation is flipped head to feet, and in `AbdomenMRCT_1085_0000` an extra region is labeled as liver. They barely change a full abdominal atlas, but they stretch the crop box of every image in an organ atlas. We recommend removing both.

```bash
rm dataset/abdomen/mri/*/AbdomenMRCT_108[45]_0000.nii.gz
```

All images are already on one grid, so you can build full abdominal atlases without preprocessing. A multimodal build uses all modality folders, and `--modalities` selects one of them for a monomodal build.

```bash
# Multimodal: CT and MRI atlases in one coordinate system
uniatlas-build --data dataset/abdomen --output atlases/abdomen \
    --io-steps 50 --seg-guidance --gpus all

# Monomodal: a CT atlas only
uniatlas-build --data dataset/abdomen --output atlases/abdomen_ct \
    --modalities ct --io-steps 50 --seg-guidance --gpus all
```

To build liver atlases instead, crop the images around the liver first.

```bash
uniatlas-prepare --input dataset/abdomen --output prepared/liver \
    --crop-labels 1 --center organ
uniatlas-build --data prepared/liver --output atlases/liver \
    --labels 1 --io-steps 50 --seg-guidance --gpus all
```

## Options

These are the options of `uniatlas-build`. Without any, it builds the default uniAtlas from all modality folders.

| Option                 | Type  | Description                                                                                                                        | Default                                    |
| ---------------------- | ----- | ---------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| `--modalities`         | list  | Modality folders to use. Give one to build a monomodal atlas                                                                       | all folders                                |
| `--labels`             | list  | Label IDs to use. Other labels count as background                                                                                 | all labels                                 |
| `--save-segmentations` | flag  | Also build an atlas segmentation for each modality                                                                                 | off                                        |
| `--io-steps`           | int   | Instance-optimization (fine-tuning) steps per image-atlas pair, from the 2nd iteration on. 50 works well                           | 0                                          |
| `--seg-guidance`       | flag  | Add a Dice loss between subject and atlas segmentations to the fine-tuning (needs `--io-steps` and a segmentation for every image) | off                                        |
| `--iterations`         | int   | Number of atlas updates                                                                                                            | 6                                          |
| `--resume`             | flag  | Continue a stopped build in its output folder, after its last finished iteration. Needs the same settings                          | off                                        |
| `--model`              | str   | Registration model: `multigradicon` or `unigradicon`                                                                               | `multigradicon`                            |
| `--gpus`               | str   | GPUs to split the registrations across, e.g. `0,1,2,3` or `all`                                                                    | 0 (CPU if no GPU)                          |
| `--weights`            | str   | Path to network weights                                                                                                            | official weights, downloaded on first use  |
| `--modality-type`      | str   | CT or MRI normalization for a modality folder, `NAME=ct` or `NAME=mri` (repeatable)                                                | from the folder name                       |
| `--aggregation`        | str   | How each atlas is computed from its warped images: `mean`, `median` or `trimmed-mean`                                              | `mean`                                     |
| `--trim`               | float | For `trimmed-mean`: fraction of values dropped at each end                                                                         | 0.1                                        |
| `--sharpen`            | flag  | Laplacian-sharpen the atlases after every iteration                                                                                | off                                        |
| `--io-lr`              | float | Fine-tuning learning rate                                                                                                          | 2e-5                                       |
| `--similarity`         | str   | Fine-tuning similarity: `lncc`, `lncc2` (squared LNCC) or `mind`                                                                   | `lncc2`                                    |
| `--sigma`              | float | Gaussian scale of the LNCC similarity                                                                                              | 5                                          |
| `--seg-weight`         | float | Dice loss weight with `--seg-guidance`                                                                                             | 10                                         |
| `--svf-steps`          | int   | Maximum steps of the velocity field fit after each registration                                                                    | 50                                         |
| `--svf-lr`             | float | Learning rate of the velocity field fit                                                                                            | 0.5                                        |

## Citation

If you use uniAtlas, please cite it together with MultiGradICON and uniGradICON.

```bibtex
@article{demir2026uniatlas,
  title={uniAtlas: Training-Free Universal Multimodal Atlas Building},
  author={Demir, Basar and Kwan, Wei Teng and Chattopadhyay, Soumitri and Greer, Thomas Hastings and Jin, Yinzhu and Tian, Lin and Niethammer, Marc},
  journal={arXiv preprint arXiv:2612.01417},
  year={2026}
}

@inproceedings{demir2024multigradicon,
  title     = {{MultiGradICON}: A foundation model for multimodal medical image registration},
  author    = {Demir, Ba{\c{s}}ar and Tian, Lin and Greer, Hastings and Kwitt, Roland and
               Vialard, Fran{\c{c}}ois-Xavier and Est{\'e}par, Ra{\'u}l San Jos{\'e} and
               Bouix, Sylvain and Rushmore, Richard and Ebrahim, Ebrahim and Niethammer, Marc},
  booktitle = {International Workshop on Biomedical Image Registration},
  pages     = {3--18},
  year      = {2024},
  organization = {Springer}
}

@inproceedings{tian2024unigradicon,
  title     = {{uniGradICON}: A foundation model for medical image registration},
  author    = {Tian, Lin and Greer, Hastings and Kwitt, Roland and Vialard, Fran{\c{c}}ois-Xavier and
               San Jos{\'e} Est{\'e}par, Ra{\'u}l and Bouix, Sylvain and Rushmore, Richard and
               Niethammer, Marc},
  booktitle = {International Conference on Medical Image Computing and Computer-Assisted Intervention},
  pages     = {749--760},
  year      = {2024},
  organization = {Springer}
}
```

## License

Released under the [Apache License 2.0](LICENSE).

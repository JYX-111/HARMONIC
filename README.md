# HARMONIC

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7%2B-orange)

HARMONIC infers directed cell–cell communication from spatial transcriptomics and a registered H&E image. It ranks candidate ligand–receptor (LR) interactions between individual cells using gene expression, cellular morphology and the tissue architecture around each receiver. Three conditional mutual information (CMI) terms guide self-supervised learning without annotated communication events.

[Mouse brain example](#mouse-brain-example) · [Prepare your own sample](#prepare-your-own-sample) · [Training](#training) · [Outputs](#outputs) · [Simulation](#simulation)

## Installation

Run the commands below from the repository root. We recommend Python 3.11.

```bash
git clone https://github.com/JYX-111/HARMONIC.git
cd HARMONIC
python -m pip install .
```

Alternatively, use the [Conda environment](environment.yml) and run the Python scripts directly.

```bash
conda env create -f environment.yml
conda activate harmonic
```

Training and full inference use the [Prov-GigaPath tile encoder](https://huggingface.co/prov-gigapath/prov-gigapath). Obtain access and authenticate with Hugging Face in the environment where you run HARMONIC. The encoder loads separately through `timm`. You can run the input and checkpoint check below without downloading GigaPath.

## Mouse brain example

The example covers a contiguous 7 × 7 region of a Xenium mouse brain section. It contains **4,978 cells and 5,075 genes** registered to a 3,584 × 3,584 RGB image at 0.5 µm per pixel. The HARMONIC checkpoint was fitted on this region and is provided to reproduce inference on the same sample.

### Download and place the files

Download the **contents** of the two Google Drive folders. Create the destination directories shown below and keep the original filenames.

| Google Drive | Files | Destination in the repository |
| --- | --- | --- |
| [data_example](https://drive.google.com/drive/folders/1wWLokxSQWxrvXxm5aS7hhZUpryVsKHsj) | `example.h5ad`, `HE.npy` | `data/example/` |
| [weights_example](https://drive.google.com/drive/folders/18trNVDvUs1bg8MLddhdY9jI33XR_Hnm-) | `harmonic.pt` | `weights/` |

The shared [mouse LR table](data/lr_pairs.csv) is included in the repository. The sample itself consists of two files. The cell segmentation mask is stored in the H5AD file.

```text
HARMONIC/
├── configs/
│   └── config_ccc.yaml
├── data/
│   ├── lr_pairs.csv
│   └── example/
│       ├── example.h5ad
│       └── HE.npy
├── weights/
│   └── harmonic.pt
├── main.py
└── predict_example.py
```

### Run the checkpoint

```bash
python predict_example.py --check-only
python predict_example.py
```

The first command verifies the three input files against the recorded checksums and loads the HARMONIC parameters on CPU. The second command rebuilds the candidate graph, extracts image features and scores the interactions. The checkpoint contains the expression network, graph encoder, edge decoder, training settings and feature order.

The reference run scored **433,973** candidate interactions and retained **86,795** at the global top 20% cutoff. Predictions are written to `outputs/predictions/`. For a repeat run, choose a new directory with `--output outputs/repeat`. If you use `--data`, point it to the directory containing both `lr_pairs.csv` and `example/`.

## Prepare your own sample

For a sample named `section_01`, place `section_01.h5ad` and `HE.npy` together in `data/section_01/`. Keep the expression matrix, cell identifiers, spatial coordinates and segmentation labels together in AnnData. The paired H&E image stays in a separate NumPy file.

### H5AD fields

Let `N` be the number of cells, `G` the number of genes, and `H` and `W` the height and width of the registered image in pixels.

| Field | Shape | Contents |
| --- | --- | --- |
| `adata.X` | N × G | Dense or sparse, finite, nonnegative expression values before log transformation. HARMONIC applies `log1p` and row-wise quantile normalization by default. |
| `adata.obs_names` | N | Unique cell identifiers. The output tables preserve these identifiers. |
| `adata.var_names` | G | Unique gene symbols matching the LR table, including capitalization. |
| `adata.obsm["spatial"]` | N × 2 | Cell centres in **(x, y)** order, in H&E pixels from the upper-left corner, aligned with the rows of `adata.X`. |
| `adata.obs["mask_id"]` | N | A unique positive integer per cell matching its instance label. This field is optional when `obs_names` already contain the corresponding integer labels. |
| `adata.uns["instance_mask"]` | H × W | Integer segmentation map. Use 0 for background and a distinct positive label for every cell. Each label must identify one cell. |

The mask and image use the same pixel grid. At pixel `(x, y)`, the label is `instance_mask[y, x]` and the RGB value is `HE[y, x, :]`. A binary foreground mask alone cannot distinguish adjacent cells.

### Registered H&E and LR table

- **HE.npy** contains an H × W × 3 RGB array. Use `uint8` values in [0, 255] or floating-point values in [0, 1]. Set `dataset.mpp` to the physical pixel size in µm per pixel.
- **data/lr_pairs.csv** is the shared LR reference for the dataset. Use columns `ligand` and `receptor`, with optional `pathway` and `type`. Separate complex subunits with `&` or `_`. For another species, supply a matching LR reference and keep the original table for the mouse example.

### Inspect the paired input

```python
import anndata as ad
import numpy as np

adata = ad.read_h5ad("data/example/example.h5ad")
he = np.load("data/example/HE.npy", mmap_mode="r")
xy = adata.obsm["spatial"]
mask = adata.uns["instance_mask"]
labels = np.asarray(adata.obs.get("mask_id", adata.obs_names), dtype=np.int64)

assert adata.obs_names.is_unique and adata.var_names.is_unique
assert xy.shape == (adata.n_obs, 2)
assert he.shape == (*mask.shape, 3)
assert ((xy >= 0) & (xy < [he.shape[1], he.shape[0]])).all()
assert (labels > 0).all() and np.unique(labels).size == adata.n_obs
assert np.isin(labels, np.unique(mask)).all()
print(adata.shape, he.shape, mask.shape)
```

For the mouse brain example this prints `(4978, 5075) (3584, 3584, 3) (3584, 3584)`.

<details>
<summary>Additional fields in the mouse brain example</summary>

The source expression values include fractional values. The example retains them in `adata.X`. The layer `adata.layers["harmonic_log1p_quantile"]` preserves the training normalization across platforms that order tied values differently. HARMONIC reuses it only when quantile normalization is enabled and the expression digest matches `adata.uns["harmonic_X_sha256"]`.

Centroid-seeded watershed partitioned the original binary foreground. The flag `adata.obs["split_component"]` identifies cells whose internal boundaries were estimated within a shared component. The fields `source_tile` and `source_id` in `adata.obs` record the source of each cell. Sample metadata are in `adata.uns["example_info"]`. New samples do not require these additional fields.

</details>

## Training

Use [configs/config_ccc.yaml](configs/config_ccc.yaml) for training. Relative data, image and output paths resolve from the YAML file's directory. The default sample is `example`. To train on `data/section_01/`, copy the configuration to `configs/section_01.yaml` and set the dataset fields for your sample.

```yaml
dataset:
  root: ../data
  sample_id: "section_01"
  mpp: 0.5
  neighborhood_um: 300.0
  active_percentile: 98
```

```bash
# Train on the downloaded example with the default configuration
python main.py

# Train on your own sample with a separate configuration
python main.py --config configs/section_01.yaml
```

The example checkpoint is only needed for `predict_example.py`. Training learns HARMONIC parameters for the selected sample. After a pip installation, `harmonic --config configs/config_ccc.yaml` also runs training.

| Setting | Default | Effect |
| --- | --- | --- |
| `seed` / `device` | `7` / `auto` | Select the random seed and use CUDA when available. |
| `dataset.neighborhood_um` | `300.0` | Candidate sender–receiver radius in µm. |
| `dataset.active_percentile` | `98` | Within-cell expression percentile used to identify active genes. |
| `histology.exclude_target_cell` | `true` | Mask the receiver in its local H&E context. |
| `histology.finetune_encoder` | `false` | Keep the pretrained encoder frozen. Setting this to `true` fine-tunes it and refreshes the image features, all three CMI terms and the corresponding self-supervisory targets. |
| `cmi.global_he_path` | `null` | Select the global H&E image automatically or supply a registered image path. |
| `train.epochs` / `train.lr` | `400` / `0.001` | Training epochs and learning rate. |
| `output.out_dir` / `output.keep_top_percent` | `../outputs` / `20.0` | Output directory and percentage of ranked interactions to retain globally. |

The local and global tissue windows span 250 µm and 1,000 µm per side. Automatic selection uses a centred `HE_global.npy` if present, then the sample's `HE.npy` if it covers the global window. The mouse example uses the same `HE.npy` for both scales. For smaller images, supply a larger registered mosaic at the same resolution or use spatially indexed tiles such as `2_3` with neighbouring tiles.

## Outputs

Training writes to `outputs/<sample_id>/` by default. Checkpoint inference writes to `outputs/predictions/`.

| File | Contents |
| --- | --- |
| `pred_edges_all.csv` | All scored candidate LR interactions, sorted by descending score. |
| `pred_edges.csv` | The highest-scoring interactions across all LR pairs, using the configured percentage. |

Each row contains `src_cell_id`, `dst_cell_id`, `ligand`, `receptor`, `pathway`, `mechanism` and `score`, together with dataset, sample and slice identifiers. The score averages the final layer's pre-softmax attention logits across heads and rescales them within the sample. Use it to rank candidate interactions within that sample.

## Tests

The CPU tests use small synthetic inputs and run without the example downloads or pretrained weights.

```bash
python -m unittest discover -s tests -v
```

## Simulation

The [barrier](simulation/barrier/) and [permissive](simulation/permissive/) benchmarks use their own data and scripts. The Conda environment includes Matplotlib. For pip installations, use `python -m pip install ".[simulation]"` to add the plotting dependency.

### Systhetic Data and Validation

#### Systhetic Data

We constructed a synthetic spatial transcriptomics benchmark with paired H&E-like images to evaluate cell–cell communication (CCC) inference under controlled settings. A total of 20,000 cells were sampled and assigned to one of three cell categories: sender cells, receiver cells, and non-interacting cells. Sender cells were placed at the centers of multiple circular niches, receiver cells were arranged as concentric rings around the sender populations, and non-interacting cells filled the remaining background tissue regions.

Gene expression was simulated for 50 genes in total, including 10 ligand genes, 10 receptor genes, and 40 noise genes. Baseline expression values were initialized from Gaussian noise. True ligand genes were activated in sender cells, and receiver cells within a spatial threshold of 50 pixels were allowed to interact with nearby sender cells. Once a sender cell was selected as an interacting partner, the corresponding receptor gene in the receiver cell was upregulated. For true ligand–receptor pairs, the expression effect size was sampled from `U(10, 20)`. In parallel, we generated a paired RGB H&E-like image with the same spatial layout, where sender cells, receiver cells, and non-interacting cells were represented by distinct colors to encode microenvironmental morphology.

- Base Simulation Setting
  The base simulation defines the canonical CCC setting without perturbation. Sender cells occupy niche centers, receiver cells form surrounding rings, and nearby sender–receiver pairs constitute candidate communication events. The synthetic H&E-like image preserves the same spatial organization as the simulated ST grid,          enabling joint evaluation of transcriptional and morphological information. This setting serves as the reference dataset for all downstream benchmark experiments.

- False-Positive Benchmark: Barrier-Blocked Spurious Communication
  To simulate false-positive CCC signals caused by spatial proximity but suppressed by microenvironmental barriers, we introduced barrier structures between sender and receiver regions in the H&E-like image. These barriers were visualized as dark boundaries, and their strength was sampled from `U(0, 1)`. As barrier strength       decreased, the barrier gradually faded and its inhibitory effect weakened.
  Sender cells were still allowed to exhibit elevated expression of CCC-related ligand genes, but stronger barriers reduced both the probability and the effective strength of communication reaching receiver cells. In addition, barrier strength exerted a nonlinear modulation on receptor expression in nearby receiver cells. The     final receptor expression was modeled as:

  `G_receiver = f1(G_sender) + β × f2(Strength_barrier) / d + noise`

  where `d` denotes the spatial distance between sender and receiver cells.

- False-Negative Benchmark: Communication Loss Under Weak Transcriptional Signal
  To simulate false-negative CCC events caused by weak molecular evidence, sender and receiver cells were each divided into two subclasses: normal-expression cells and low-expression cells. Both subclasses remained capable of communication, but low-expression cells carried weaker transcriptional signals.
  For normal-expression cells, highly expressed genes in true ligand–receptor pairs were sampled from `U(10, 20)`. For low-expression cells, the corresponding activated genes were sampled from `U(3, 7)`. In the paired H&E-like image, low-expression cells were displayed with reduced color intensity to reflect weakened molecular    activity.
  We further introduced permissive scenarios with different strengths by adding grid-like texture patterns to the H&E-like image. The size and density of the texture varied across settings, providing additional microenvironmental cues. Grid density also exerted a nonlinear regulatory effect on receptor expression in receiver      cells. The final receptor expression was modeled as:

   `G_receiver = f1(G_sender) + β × f2(Grid_density) + noise`

#### Validation

Based on the simulated datasets, we generated the corresponding ground-truth labels. For the False-Positive Benchmark and False-Negative Benchmark, we evaluated FPR and FNR, respectively. A total of 20 samples were used for evaluation, and the results were summarized using box plots.

#### Tutorial

Run the "run_all.sh" file in the corresponding folder to obtain the box plots and visualizations for the corresponding experiment.

## Citation
If you use HARMONIC in your research, please cite:
``` citation
@article{wang2026histology,
  title={Histology-Aware Graph for Modeling Intercellular Communication in Spatial Transcriptomics},
  author={Wang, Xiaofei and Tao, Chenyang and Jiang, Yixuan and Liu, Hanyu and Jiang, Zheng and Zhu, Pinan and Que, Ningfeng and Xi, Jianzhong and Price, Stephen and Mou, Yonggao and others},
  journal={bioRxiv},
  pages={2026--01},
  year={2026},
  publisher={Cold Spring Harbor Laboratory}
}
```

## Acknowledgments
HARMONIC builds upon several excellent open-source projects:
- GigaPath: [prov-gigapath/prov-gigapath](https://github.com/prov-gigapath/prov-gigapath)

## Contact
For questions and feedback:
- Open an issue on GitHub
- Email: xw405@cam.ac.uk

---

**Note:** This is research software. While we strive for correctness, please validate results for your specific application.  
Contributions and feedback are welcome!

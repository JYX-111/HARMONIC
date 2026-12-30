# HARMONIC

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7%2B-orange)

HARMONIC infers directed cell–cell communication from spatial transcriptomics and a registered H&E image. It ranks candidate ligand–receptor (LR) interactions between individual cells using gene expression, cellular morphology and the tissue architecture around each receiver. Three conditional mutual information (CMI) terms guide self-supervised learning without annotated communication events.

[Input data](#prepare-your-own-sample) · [Training](#training) · [Outputs](#outputs) · [Mouse brain example](#mouse-brain-example) · [Simulation](#simulation)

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

HARMONIC uses the [Prov-GigaPath tile encoder](https://huggingface.co/prov-gigapath/prov-gigapath) for H&E feature extraction. Obtain access and authenticate with Hugging Face before training. The encoder loads separately through `timm`.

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

The mask and image use the same pixel grid. At pixel `(x, y)`, the label is `instance_mask[y, x]` and the RGB value is `HE[y, x, :]`. HARMONIC uses the instance label to mask the receiver cell in its local H&E crop. A binary foreground mask alone cannot distinguish adjacent cells.

### Registered H&E and LR table

- **HE.npy** contains an H × W × 3 RGB array. Use `uint8` values in [0, 255] or floating-point values in [0, 1]. Set `dataset.mpp` to the physical pixel size in µm per pixel.
- **data/lr_pairs.csv** is the shared LR reference for the dataset. Use columns `ligand` and `receptor`, with optional `pathway` and `type`. Separate complex subunits with `&` or `_`. For another species, supply a matching LR reference and keep the original table for the mouse example.

## Training

Set the dataset path and sample ID in [configs/config_ccc.yaml](configs/config_ccc.yaml), then run the following command from the repository root.

```bash
python main.py
```

To use a different configuration, run `python main.py --config path/to/config.yaml`. Relative paths in the YAML file resolve from its directory.

## Outputs

Training writes to `outputs/<sample_id>/` by default.

| File | Contents |
| --- | --- |
| `pred_edges_all.csv` | All scored candidate LR interactions, sorted by descending score. |
| `pred_edges.csv` | The highest-scoring interactions across all LR pairs, using the configured percentage. |

Each row contains `src_cell_id`, `dst_cell_id`, `ligand`, `receptor`, `pathway`, `mechanism` and `score`, together with dataset, sample and slice identifiers. The score averages the final layer's pre-softmax attention logits across heads and rescales them within the sample. Use it to rank candidate interactions within that sample.

## Mouse brain example

We trained HARMONIC on a 7 × 7 grid of adjacent tiles from the Xenium 5K mouse brain dataset. This region contains 4,978 cells and 5,075 genes. The registered H&E image measures 3,584 × 3,584 pixels at 0.5 µm per pixel.

- [Download the example data](https://drive.google.com/drive/folders/1wWLokxSQWxrvXxm5aS7hhZUpryVsKHsj) from Google Drive. The folder contains `example.h5ad` with the cell segmentation mask, the paired `HE.npy` image and the mouse ligand–receptor table `lr_pairs.csv`.
- [Download the HARMONIC weights](https://drive.google.com/drive/folders/18trNVDvUs1bg8MLddhdY9jI33XR_Hnm-) from Google Drive. The checkpoint `harmonic.pt` contains the model weights for this region. The [GigaPath encoder](https://huggingface.co/prov-gigapath/prov-gigapath) is distributed separately.

The default configuration expects `lr_pairs.csv` in `data/` and both `example.h5ad` and `HE.npy` in `data/example/`. Training fits a new model without loading the example weights.

<details>
<summary>Additional fields in the mouse brain example</summary>

The source expression values include fractional values. The example retains them in `adata.X`. The layer `adata.layers["harmonic_log1p_quantile"]` preserves the training normalization across platforms that order tied values differently. HARMONIC reuses it only when quantile normalization is enabled and the expression digest matches `adata.uns["harmonic_X_sha256"]`.

Centroid-seeded watershed partitioned the original binary foreground. The flag `adata.obs["split_component"]` identifies cells whose internal boundaries were estimated within a shared component. The fields `source_tile` and `source_id` in `adata.obs` record the source of each cell. Sample metadata are in `adata.uns["example_info"]`. New samples do not require these additional fields.

</details>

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

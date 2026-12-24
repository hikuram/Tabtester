# Third-party software and model notes

Tabtester's MIT License applies only to Tabtester source code and documentation authored for this repository.

## TabICL / TabICLv2

TabICL is an independent upstream project. Review its repository, model files, and license before redistribution or deployment.

Upstream repository: https://github.com/soda-inria/tabicl

## NVIDIA Structured Data Models / KumoTabular

Tabtester does not vendor NVIDIA `structured-data-models`. The package is installed by pip directly from the upstream NVIDIA GitHub repository during the image build. The upstream source is licensed under Apache-2.0 and includes its own `LICENSE`, `THIRD_PARTY_LICENSES.md`, and bundled third-party notices. Users redistributing the installed package should retain the applicable upstream license and notices.

KumoTabular pretrained weights are not included in the Tabtester source archive or application image. The optional model-prefetch service downloads them into the user's persistent model cache. NVIDIA distributes the KumoTabular weights under OpenMDW-1.1. That license permits dealing in the model materials subject to its terms and requires the license and applicable notices to be retained when model materials are distributed.

Upstream source: https://github.com/NVIDIA/structured-data-models

Upstream weights: https://huggingface.co/nvidia/Kumo-Tabular

## TabFM

The source repository and Docker image do not ship TabFM pretrained weights. The default `compose.yaml` prefetch configuration does not request TabFM weights. To enable TabFM prefetch, the operator must explicitly edit the fixed `PREFETCH_FOUNDATION_MODELS` and `ACCEPT_TABFM_LICENSE` values in `compose.yaml` after reviewing the upstream weight license.

The TabFM source repository uses Apache-2.0. The default pretrained weights are distributed under a separate `tabfm-non-commercial-v1.0` license and are restricted to non-commercial, non-production use.

Upstream repository: https://github.com/google-research/tabfm

The Tabtester source archive and application image do not redistribute TabFM pretrained weights. The optional local model cache may contain weights downloaded by the user.



## NVIDIA NGC PyTorch image

The NVIDIA NGC PyTorch container is distributed by NVIDIA and is subject to NVIDIA's applicable licenses and terms. It is not covered by Tabtester's MIT License.

## Other Python dependencies

XGBoost, LightGBM, CatBoost, Optuna, FLAML, SHAP, Streamlit, Altair, PyTorch, pandas, NumPy, scikit-learn, Matplotlib, AutoGluon, and their transitive dependencies remain subject to their own licenses.

## Noto CJK fonts

When the Dockerfile build capability `ENABLE_JAPANESE_SUPPORT` is set to `1`, the image installs the distribution-provided Noto CJK font package so Matplotlib can render Japanese labels without depending on host fonts. The default build leaves this package out. The fonts remain subject to their upstream license and distribution package notices.

## Concrete Slump Test

scripts/data/slump_test.csv — I-Cheng Yeh, Concrete Slump Test,
UCI Machine Learning Repository, https://doi.org/10.24432/C5FG7D .
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ .
CSV copy used for regression benchmarks. The No column is ignored during evaluation.

## OpenML regression tasks

OpenML tables curated by the TabArena team (https://tabarena.ai/).
OpenML lists CC BY 4.0 for all four datasets (https://creativecommons.org/licenses/by/4.0/).
The OpenML runner caches the original Parquet files and task splits on request. Attribution and upstream references:

- Concrete Compressive Strength, https://openml.org/d/46917, https://openml.org/t/363625.
  Yeh, I-C. "Modeling of strength of high-performance concrete using artificial neural networks."
  Cement and Concrete Research 28.12 (1998), 1797–1808. https://doi.org/10.24432/C5PK67
- QSAR Fish Toxicity, https://openml.org/d/46954, https://openml.org/t/363698.
  Cassotti, Matteo, et al. "A similarity-based QSAR model for predicting acute toxicity towards
  the fathead minnow (Pimephales promelas)." SAR and QSAR in Environmental Research 26.3 (2015),
  217–243. https://doi.org/10.24432/C5JG7B
- Superconductivity, https://openml.org/d/46961, https://openml.org/t/363705.
  Hamidieh, Kam. "A data-driven statistical model for predicting the critical temperature of a
  superconductor." Computational Materials Science 154 (2018), 346–354. https://doi.org/10.24432/C53P47
- Airfoil Self-Noise, https://openml.org/d/46904, https://openml.org/t/363612.
  Brooks, Thomas F., D. Stuart Pope, and Michael A. Marcolini. Airfoil self-noise and prediction.
  No. L-16528 (1989). https://doi.org/10.24432/C5VW2C

# AI-Empowered Low-Altitude Economy: Cooperative Sensing With Fixed Wireless Access

## Overview

This repository provides the official TensorFlow implementation of our paper, **[AI-Empowered Low-Altitude Economy: Cooperative Sensing With Fixed Wireless Access]().**

The rapid growth of the low-altitude economy has intensified safety concerns arising from unauthorized UAVs, positioning UAV supervision as a key use case in 3GPP. To precisely sense such UAVs with wide coverage and low cost, we leverage fixed wireless access (FWA) customer premises equipment (CPEs), static, densely deployed devices that serve as wireless cameras for the radio environment.

We develop an AI-empowered two-stage cooperative sensing pipeline that exploits uplink CSI from multiple BS-CPE pairs for UAV detection and localization. In cooperative detection, lightweight CSI features are first individually extracted by a neural network, and then adaptively integrated through an attention-based scheme to declare UAV presence. The learned attention scores effectively identify the critical pairs during detection, while facilitating UAV-affected pair selection for subsequent localization. For cooperative localization, a neural network initially generates individual estimates and extracts CSI features from selected pairs. These estimates, together with features and pair indexes, are fused using a Transformer to produce a precise cooperative estimate.

## Architecture

1. **Detection (Section III).** I-UDetNet encodes each pair's angle-delay CSI. C-UDetNet uses attention-based multiple instance learning to predict UAV presence from all available pairs. The two networks are trained jointly with scene-level labels.
2. **Pair selection (Section IV-B).** Gap-adaptive pair selection (GAPS) ranks pairs by their detection attention scores and selects the pairs above the largest relative gap within the search range.
3. **Localization (Sections IV-C and IV-D).** I-ULocNet estimates a 3D position and extracts a CSI feature for each selected pair. C-ULocNet uses a Transformer encoder to combine these estimates, features, and pair IDs into one position per scene.

## Environment

The code has been tested with the following environment:

- Python: 3.8.13
- TensorFlow: 2.9.1

The scripts also use NumPy, SciPy, Matplotlib, h5py, and scikit-learn.

## Data

After downloading the dataset, place the files in the `pre_vh50-70/` directory. `<split>` = train/val/test. (To be released)

| File                             | Contents                                         |
| -------------------------------- | ------------------------------------------------ |
| `ad_<split>.npy`               | Preprocessed CSI for all 32 pairs                |
| `scene_label.npz`              | UAV presence labels for each scene               |
| `temp_scene_label_<split>.npy` | Ground-truth pair labels                         |
| `UAV_pos.npz`                  | Ground-truth 3D positions for UAV-present scenes |

## Usage

Run the following commands from the repository root with your Python environment activated.

### UAV detection

```bash
bash run_UDetNet_train_evaluate.sh
```

This trains and evaluates UDetNet, then plots attention scores. Each run creates a directory under `CPE_joint_detection_result/`. Its `Att_score/` subdirectory provides `att_train.npy`, `att_val.npy`, and `att_test.npy` used in the paper.

### UAV localization

Edit the settings at the top of `run_ULocNet.sh` before running one experiment.

- **GAPS** — Set `USE_GT=false` and point `ATT_ROOT` to the desired `Att_score/` directory. The default is `./CPE_joint_detection_result/Att_score/`. To use a new detection run, include its `Log_.../` directory in this path.
- **Ground-truth pair selection** — Set `USE_GT=true` to skip attention-based selection. This mode requires no detection run.

The default `K_ATT=12` sets the maximum search rank $L_{\max}$ for GAPS. The number of selected pairs varies by scene. The default CSI feature is `Dense_64`.

```bash
bash run_ULocNet.sh
```

The script runs I-ULocNet followed by C-ULocNet. It saves models, logs, position estimates, and error CDFs under `CPE_joint_localization_result/`.

## Citation

If you find this code useful in your research, we would greatly appreciate it if you could cite the paper.

```bibtex
@article{zhang2026laefwa,
  title  = {{AI}-Empowered Low-Altitude Economy: Cooperative Sensing With Fixed Wireless Access},
  author = {Zhang, Jinya and Guo, Jiajia and Li, Xiangyi and Wen, Chao-Kai and Jin, Shi},
  journal = {IEEE Transactions on Wireless Communications},
  year	 = {2026}
}
```

import numpy as np
import time,math
import scipy.io as scio
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import rcParams
import os
from pathlib import Path

main_path = os.environ.get("DET_MAIN_PATH", "./CPE_joint_detection_result")
record_path = Path(os.environ.get("DET_RECORD_PATH", os.path.join(main_path, "default_run")))
dataset_root = os.environ.get("DATASET_ROOT", "./pre_vh50-70/")
if not record_path.exists():
    raise ValueError("The record_path doesn't exist!")
(record_path / "Att_visualize").mkdir(exist_ok=True)
result_save_name = record_path / "Att_visualize" / "Log.txt"

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 15,
    "mathtext.fontset": "stix",
})
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'


Log_flag = 1
def Log_out(*Log_out_string, Log_dir=result_save_name, log_flag=Log_flag):
    out_string = ' '.join(map(str, Log_out_string))
    print(out_string)
    if Log_flag == 1:
        filename = open(Log_dir, 'a')
        print(out_string, file = filename)
        filename.close()
        
num_train = 8100

temp_scene_label_train = np.load(os.path.join(dataset_root, "temp_scene_label_train.npy"))[:num_train].reshape([-1,32])
pos_dataset_store = os.path.join(dataset_root, 'UAV_pos.npz')
pos_dataset = np.load(pos_dataset_store)
UAV_pos_train = pos_dataset['pos_train'][:num_train]

att_score_store = record_path / "Att_score/"
att_train = np.load(att_score_store / "att_train.npy")[:num_train,:]

sample_corr = np.zeros(att_train.shape[0], dtype=np.float32)
for i in range(att_train.shape[0]):
    x = att_train[i, :]
    y = temp_scene_label_train[i, :]

    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        sample_corr[i] = np.nan
    else:
        sample_corr[i] = np.corrcoef(x, y)[0, 1]

Log_out("sample-wise Pearson correlation:")
Log_out(sample_corr)
Log_out("mean corr =", np.nanmean(sample_corr))


def vec32_to_grid2x16(vec):
    vec = np.asarray(vec).reshape(-1)
    bs0 = vec[:16].reshape(1, 16)
    bs1 = vec[16:].reshape(1, 16)
    grid = np.vstack([bs0, bs1])
    return grid

def plot_attention_with_label(att_vec, label_vec, sample_idx=None,cmap="viridis", figsize=(10, 2)):
    att_grid = vec32_to_grid2x16(att_vec)
    lab_grid = vec32_to_grid2x16(label_vec)
    fig, ax = plt.subplots(figsize=figsize,dpi=300)
    im = ax.imshow(att_grid, cmap=cmap, aspect="auto")

    cbar = plt.colorbar(im, ax=ax,pad=0.01, fraction=0.02)
    cbar.set_label("Attention")

    for r in range(att_grid.shape[0]):
        for c in range(att_grid.shape[1]):
            lab = lab_grid[r, c]
            txt = f"{int(lab)}" if float(lab).is_integer() else f"{lab:.2f}"
            ax.text(
                c, r, txt,
                ha="center", va="center",
                color="white" if att_grid[r, c] < att_grid.max() * 0.6 else "black",
                fontsize=15, fontweight="bold"
            )
    ax.set_xticks(np.arange(16))
    ax.set_xticklabels([f"{j}" for j in range(1,17)])
    ax.set_yticks(np.arange(2))
    ax.set_yticklabels(["1","2"])
    ax.set_xlabel("CPE index")
    ax.set_ylabel("BS index")
    ax.set_xticks(np.arange(-0.5, 16, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1)
    ax.tick_params(which="minor", bottom=False, left=False)
    plt.tight_layout()
    plt.savefig(record_path / "Att_visualize" / f"{sample_idx}.pdf", format="pdf")
    plt.close(fig)

eva_index_min, eva_index_max = 0, 50
for sample_idx in range(eva_index_min,eva_index_max):
    vals = [f"{x:.4f}" for x in att_train[sample_idx]]
    ncol = 8
    for i in range(0, len(vals), ncol):
        Log_out('  '.join(vals[i:i+ncol]))
    Log_out("UAV_pos_train = ",UAV_pos_train[sample_idx])
    plot_attention_with_label(att_vec=att_train[sample_idx],
                              label_vec=temp_scene_label_train[sample_idx],
                              sample_idx=sample_idx)
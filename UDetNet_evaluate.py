import datetime
local_time = datetime.datetime.now()
formatted_time = local_time.strftime("%Y%m%d-%H%M%S")
print(formatted_time)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers,Model,callbacks
from tensorflow.keras.layers import Input,Add,Dense,Activation,Concatenate,\
Layer,Conv3D,BatchNormalization,Flatten,Input,Dropout,LeakyReLU,MaxPool3D,ReLU,AveragePooling3D,Reshape
import numpy as np
import time,math
import scipy.io as scio
from time import process_time
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.pyplot import MultipleLocator
from sklearn import preprocessing,model_selection
import os
import h5py
import random
import argparse
from tensorflow.keras import initializers, callbacks
from tensorflow.keras.utils import plot_model,to_categorical

from tensorflow.keras.utils import plot_model

from tensorflow.keras.regularizers import l2
from matplotlib import rcParams
from scipy.stats import beta
import matplotlib.ticker as mtick

gpus = tf.config.experimental.list_physical_devices(device_type='GPU')
print(gpus)
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
tf.__version__


main_path = os.environ.get("DET_MAIN_PATH", "./CPE_joint_detection_result")
record_path = os.environ.get("DET_RECORD_PATH", os.path.join(main_path, "default_run"))
dataset_root = os.environ.get("DATASET_ROOT", "./pre_vh50-70/")
if os.path.exists(record_path) == False:
    raise ValueError("The record_path doesn't exist!")
print(f"main_path   = {main_path}")
print(f"record_path = {record_path}")
print(f"dataset_root = {dataset_root}")
result_save_name = os.path.join(record_path,"evaluate_mask_vary_pair.txt")
print(result_save_name)
checkpoint_path = os.path.join(record_path, "MILmodel.weights.h5")
if not os.path.exists(checkpoint_path):
    raise FileNotFoundError(
        f"Checkpoint does not exist: {checkpoint_path}"
    )
os.makedirs(record_path + "/Att_statistic_prop/", exist_ok=True)

Log_flag = 1
def Log_out(*Log_out_string, Log_dir=result_save_name, log_flag=Log_flag):
    out_string = ' '.join(map(str, Log_out_string))
    print(out_string)
    if Log_flag == 1:
        filename = open(Log_dir, 'a')
        print(out_string, file = filename)
        filename.close()
        
def set_seeds(seed):
    tf.random.set_seed(seed)
    np.random.seed(seed)#numpy random seed
    random.seed(seed)#python random seed
    os.environ['PYTHONHASHSEED'] = str(seed)
    
def set_global_determinism(seed=43):
    set_seeds(seed=seed)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
set_global_determinism(seed=43)


plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 13,
    "mathtext.fontset": "stix",
})
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'


num_pair = 32
num_test = 5400

cfr_test = np.load(dataset_root+'ad_test.npy', mmap_mode='r')[:num_test]
temp_scene_label_test = np.load(dataset_root+'temp_scene_label_test.npy')[:num_test]

dataset_store = dataset_root + 'scene_label.npz'
dataset = np.load(dataset_store)
scene_label_test = dataset['scene_label_test'][:num_test].reshape([-1,1])

Log_out("UAV-present sample ratio (test) = ",np.sum(scene_label_test)/(scene_label_test.shape[0]),
        ", num = ", np.sum(scene_label_test), ", cfr.shape = ", cfr_test.shape)


def UAV_detect_enc(inputs):
    x = Conv3D(8, (3,3,3), padding='same', activation=None)(inputs)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.3)(x)
    
    x = Conv3D(8, (3,3,3), padding='same', activation=None)(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.3)(x)
    
    x = MaxPool3D(pool_size=(2,1,2), padding='same')(x)
    
    x = Conv3D(8, (3,1,3), padding='same', activation=None,dilation_rate=(1, 1, 1))(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.3)(x)
    
    x = Conv3D(8, (3,1,3), padding='same', activation=None,dilation_rate=(2, 1, 2))(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.3)(x)
    
    x = Conv3D(8, (3,1,3), padding='same', activation=None,dilation_rate=(3, 1, 3))(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.3)(x)
    
    x = MaxPool3D(pool_size=(2,1,2), padding='same')(x)
    
    x = Conv3D(8, (3,1,3), padding='same', activation=None,dilation_rate=(1, 1, 1))(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.3)(x)
    
    x = Conv3D(8, (3,1,3), padding='same', activation=None,dilation_rate=(2, 1, 2))(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.3)(x)
    
    x = Conv3D(2, (3,1,3), padding='same', activation=None,dilation_rate=(3, 1, 3))(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.3)(x)
    
    x = Flatten()(x)
    
    x = Dense(64, activation=None)(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.3)(x)
    codewords = Dense(32, activation=None)(x)
    return codewords

input_angle_delay = Input(shape=(64,4,64,1), name='angle_delay')
codewords = UAV_detect_enc(input_angle_delay)
model_enc = Model(input_angle_delay,codewords)
model_enc.summary()

class AttentionMILPool(layers.Layer):
    def __init__(self, attention_dim=64, gated=True, **kwargs):
        super().__init__(**kwargs)
        self.attention_dim = attention_dim
        self.gated = gated

        self.attention_V = layers.Dense(attention_dim, activation="tanh", name="attention_V")
        if gated:
            self.attention_U = layers.Dense(attention_dim, activation="sigmoid", name="attention_U")
        self.attention_w = layers.Dense(1, activation=None, name="attention_w")
    def _dense_call(self, H):
        # H: [B, K, M]
        A_V = self.attention_V(H)  # [B, K, L]
        if self.gated:
            A_U = self.attention_U(H)       # [B, K, L]
            A_in = A_V * A_U                # tanh(Vh) ⊙ sigmoid(Uh)
        else:
            A_in = A_V
        A_logits = self.attention_w(A_in)                   # [B, K, 1]
        A_logits = tf.transpose(A_logits, perm=[0, 2, 1])  # [B, 1, K]
        A = tf.nn.softmax(A_logits, axis=-1)               # [B, 1, K]
        Z = tf.matmul(A, H)                                # [B, 1, M]
        Z = tf.squeeze(Z, axis=1)                          # [B, M]
        A = tf.squeeze(A, axis=1)                          # [B, K]
        return Z, A

    def _ragged_call(self, H):
        H_values = H.values
        row_splits = H.row_splits
        segment_ids = tf.ragged.row_splits_to_segment_ids(row_splits)
        A_V = self.attention_V(H_values)
        if self.gated:
            A_U = self.attention_U(H_values)
            A_in = A_V * A_U
        else:
            A_in = A_V

        logits = tf.squeeze(self.attention_w(A_in), axis=-1)
        seg_max = tf.math.segment_max(logits, segment_ids)
        logits_stable = logits - tf.gather(seg_max, segment_ids)
        logits_exp = tf.exp(logits_stable)
        seg_sum = tf.math.segment_sum(logits_exp, segment_ids)
        A_values = logits_exp / tf.gather(seg_sum, segment_ids)
        Z = tf.math.segment_sum(H_values * tf.expand_dims(A_values, axis=-1), segment_ids)
        A = tf.RaggedTensor.from_row_splits(A_values, row_splits)
        return Z, A

    def call(self, H):
        if isinstance(H, tf.RaggedTensor):
            return self._ragged_call(H)
        return self._dense_call(H)


class JointEncoderMIL(Model):
    def __init__(
        self,
        num_pair,
        code_dim=32,
        attention_dim=64,
        gated=True,
        freeze_encoder=False,
        name="JointEncoderMIL"
    ):
        super().__init__(name=name)
        self.num_pair = num_pair
        self.code_dim = code_dim
        self.encoder = model_enc
        self.encoder.trainable = (not freeze_encoder)
        self.mil_pool = AttentionMILPool(attention_dim=attention_dim, gated=gated)
        self.bag_classifier = tf.keras.Sequential([
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(1, activation="sigmoid")
        ], name="bag_classifier")

        self.last_attention = None
        self.last_instance_embedding = None
        self.last_bag_embedding = None

    def call(self, x, training=False, return_attention=False):
        if isinstance(x, tf.RaggedTensor):
            x_values = x.values
            x_values = tf.reshape(x_values, [-1, 64, 4, 64, 1])
            h_values = self.encoder(x_values, training=training)
            h = tf.RaggedTensor.from_row_splits(h_values, x.row_splits)
            z, A = self.mil_pool(h)
        else:
            B = tf.shape(x)[0]
            K = tf.shape(x)[1]
            x_reshape = tf.reshape(x, [-1, 64, 4, 64, 1])
            h = self.encoder(x_reshape, training=training)
            h = tf.reshape(h, [B, K, self.code_dim])
            z, A = self.mil_pool(h)
        y_prob = self.bag_classifier(z, training=training)

        self.last_instance_embedding = h
        self.last_bag_embedding = z
        self.last_attention = A

        if return_attention:
            return y_prob, A, z, h

        return y_prob

    def get_attention_scores(self, x):
        y_prob, A, z, h = self(
            x,
            training=False,
            return_attention=True
        )
        return y_prob, A, z, h

def diff_indices(true_indices,predict_indices):
    only_in_pred  = np.setdiff1d(predict_indices, true_indices)
    only_in_true  = np.setdiff1d(true_indices, predict_indices)
    return only_in_pred.shape[0],only_in_true.shape[0]

def metrics_calc(scene_label,label_predict,det_thred=0.5):
    TP = np.sum((scene_label == 1) & (label_predict >= det_thred))
    FP = np.sum((scene_label == 0) & (label_predict >= det_thred))
    FN = np.sum((scene_label == 1) & (label_predict < det_thred))
    TN = np.sum((scene_label == 0) & (label_predict < det_thred))
    miss_det = FN/(TP+FN)
    false_ala = FP/(FP+TN)
    return miss_det,false_ala

class BinaryF1Score(tf.keras.metrics.Metric):
    def __init__(self, name='f1_score', threshold=0.5, **kwargs):
        super(BinaryF1Score, self).__init__(name=name, **kwargs)
        self.threshold = threshold
        self.tp = self.add_weight(name='tp', initializer='zeros')
        self.fp = self.add_weight(name='fp', initializer='zeros')
        self.fn = self.add_weight(name='fn', initializer='zeros')
    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred >= self.threshold, tf.float32)
        tp = tf.reduce_sum(y_true * y_pred)
        fp = tf.reduce_sum((1.0 - y_true) * y_pred)
        fn = tf.reduce_sum(y_true * (1.0 - y_pred))
        self.tp.assign_add(tp)
        self.fp.assign_add(fp)
        self.fn.assign_add(fn)
    def result(self):
        precision = self.tp / (self.tp + self.fp + tf.keras.backend.epsilon())
        recall = self.tp / (self.tp + self.fn + tf.keras.backend.epsilon())
        return 2.0 * precision * recall / (precision + recall + tf.keras.backend.epsilon())
    def reset_state(self):
        self.tp.assign(0.0)
        self.fp.assign(0.0)
        self.fn.assign(0.0)
        
model = JointEncoderMIL(
    num_pair=num_pair,
    code_dim=32,
    attention_dim=64,
    gated=True,
    freeze_encoder=False
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
    loss=tf.keras.losses.BinaryCrossentropy(),
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name="acc"),
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        BinaryF1Score(name='f1_score', threshold=0.5)
    ]
)
batch_size = 64

def test_generator():
    for i in range(num_test):
        x = cfr_test[i].astype(np.float32)
        y = scene_label_test[i]
        yield x, y
output_signature = (tf.TensorSpec(shape=(num_pair, 64, 4, 64, 1), dtype=tf.float32),tf.TensorSpec(shape=(1,), dtype=tf.float32),)
test_dataset = tf.data.Dataset.from_generator(
    test_generator,output_signature=output_signature).batch(batch_size).prefetch(tf.data.AUTOTUNE)

for x_batch, y_batch in test_dataset.take(1):
    _ = model(x_batch, training=False)
    break
model.load_weights(checkpoint_path)

test_result = model.evaluate(test_dataset, verbose=1, return_dict=True)
Log_out(f"Test result = {test_result}")

test_x_dataset = test_dataset.map(lambda x, y: x)
pred_test = model.predict(test_x_dataset, verbose=1).reshape(-1)
Log_out(f"Pred_test_prob = {pred_test}")

pred_prob_list = []
att_score_list = []
mil_vec_list = []
lat_vec_list = []

for test_x_batch, test_y_batch in test_dataset:
    pred_prob_batch, att_score_batch, mil_vec_batch, lat_vec_batch = model.get_attention_scores(test_x_batch)
    pred_prob_list.append(pred_prob_batch.numpy().reshape(-1))
    att_score_list.append(att_score_batch.numpy())
    mil_vec_list.append(mil_vec_batch.numpy())
    lat_vec_list.append(lat_vec_batch.numpy())

pred_prob = np.concatenate(pred_prob_list, axis=0)
att_score = np.concatenate(att_score_list, axis=0)
mil_vec   = np.concatenate(mil_vec_list, axis=0)
lat_vec   = np.concatenate(lat_vec_list, axis=0)

# Extract attention scores using all 32 BS-CPE pairs.
att_score_store = os.path.join(record_path, "Att_score")
os.makedirs(att_score_store, exist_ok=True)
def extract_attention_scores(cfr_data, batch_size=64):
    scores = []
    for start in range(0, len(cfr_data), batch_size):
        x_batch = np.asarray(
            cfr_data[start:start + batch_size],
            dtype=np.float32
        )
        _, att_batch, _, _ = model.get_attention_scores(x_batch)
        scores.append(att_batch.numpy())
    return np.concatenate(scores, axis=0)

num_uav = {"train": 8100, "val": 1800, "test": 2700}
for split in ["train", "val"]:
    cfr_data = np.load(os.path.join(dataset_root, f"ad_{split}.npy"), mmap_mode="r")[:num_uav[split]]
    scores = extract_attention_scores(cfr_data, batch_size)
    np.save(os.path.join(att_score_store, f"att_{split}.npy"), scores)
np.save(os.path.join(att_score_store, "att_test.npy"), att_score[:num_uav["test"], :])

only_in_pred, only_in_true = diff_indices(
    np.where(np.squeeze(scene_label_test) == 1),
    np.where(pred_prob >= 0.5)
)
Log_out("=========== Full testset with all 32 pairs =========== \nWrongly detected UAV (FP): ",
        only_in_pred, ", Undetected UAV (FN): ", only_in_true)

miss_det, false_ala = metrics_calc(np.squeeze(scene_label_test), pred_prob)
Log_out(f"\nmiss_det = {miss_det}, false_ala = {false_ala}")

eva_index_min, eva_index_max = 0,10
Log_out(f"========== Samples range in {eva_index_min} ~ {eva_index_max} ==========",
        "\nGround-truth label = ", scene_label_test[eva_index_min:eva_index_max].reshape(-1),
        "\nPredicted prob  = ", pred_prob[eva_index_min:eva_index_max].reshape(-1),
        "\nPer-pair label = ", temp_scene_label_test[eva_index_min:eva_index_max,:],
        "\nAttention =", att_score[eva_index_min:eva_index_max])

pos_mask = np.squeeze(scene_label_test) == 1
neg_mask = np.squeeze(scene_label_test) == 0
mean_att_pos = att_score[pos_mask].mean(axis=0)
mean_att_neg = att_score[neg_mask].mean(axis=0)
plt.figure(figsize=(10,4), dpi=200)
x = np.arange(num_pair)
plt.plot(x, mean_att_pos, marker='o', label='Positive bags')
plt.plot(x, mean_att_neg, marker='s', label='Negative bags')
plt.xlabel('Pair index')
plt.ylabel('Average attention')
plt.title('Average attention on the original full testset')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(record_path + "/Att_statistic_prop/mean_att_line.pdf",format="pdf")

def _predict_on_cols(cols, return_attention=False):
    cols = np.array(sorted(cols), dtype=np.int32)
    pred_prob_list = []
    att_score_list = []

    for test_x_batch, _ in test_dataset:
        x_sub = tf.gather(test_x_batch, cols, axis=1)  # [B, K_sub, 64, 4, 64, 1]
        if return_attention:
            pred_prob_batch, att_score_batch, _, _ = model.get_attention_scores(x_sub)
            pred_prob_list.append(pred_prob_batch.numpy().reshape(-1))
            att_score_list.append(att_score_batch.numpy())
        else:
            pred_prob_batch = model.predict(x_sub, batch_size=x_sub.shape[0], verbose=0).reshape(-1)
            pred_prob_list.append(pred_prob_batch)
    pred_prob = np.concatenate(pred_prob_list, axis=0)
    if return_attention:
        att_score = np.concatenate(att_score_list, axis=0)
        return pred_prob, att_score
    return pred_prob

def eval_subset(name, cols, return_attention=False):
    if return_attention:
        pred_prob, att_score_sub = _predict_on_cols(cols, return_attention=True)
    else:
        pred_prob = _predict_on_cols(cols, return_attention=False)

    only_in_pred, only_in_true = diff_indices(
        np.where(np.squeeze(scene_label_test) == 1),
        np.where(pred_prob >= 0.5)
    )
    Log_out(f"=========== {name} =========== \nWrongly detected UAV (FP): ", only_in_pred,
            ", Undetected UAV (FN): ", only_in_true)
    miss_det, false_ala = metrics_calc(np.squeeze(scene_label_test), pred_prob)
    Log_out(f"Pred_prob = {pred_prob}, miss_det = {miss_det}, false_ala = {false_ala}\n")

    if return_attention:
        return miss_det, false_ala, pred_prob, att_score_sub
    return miss_det, false_ala

# ===================== Random masking under different BS / CPE configurations =====================
rng = np.random.default_rng(20260805)

def _random_cols(cpe_num, bs_mode, rng):
    chosen_cpes = np.sort(rng.choice(np.arange(16), size=cpe_num, replace=False))
    if bs_mode == '2BS':
        cols = np.concatenate([chosen_cpes, chosen_cpes + 16])
    elif bs_mode == 'BS1':
        cols = chosen_cpes
    elif bs_mode == 'BS2':
        cols = chosen_cpes + 16
    return cols.astype(np.int32)
def eval_random_subset(name, cpe_num, bs_mode, num_repeat=20):
    mdp_list, fap_list = [], []
    for r in range(num_repeat):
        cols = _random_cols(cpe_num, bs_mode, rng)
        mdp_r, fap_r = eval_subset(f"{name} | repeat {r+1}/{num_repeat} | cols={cols.tolist()}", cols)
        mdp_list.append(mdp_r)
        fap_list.append(fap_r)
    mdp_arr = np.array(mdp_list, dtype=np.float32)
    fap_arr = np.array(fap_list, dtype=np.float32)
    return {
        'cpe_num': cpe_num,
        'pair_num': 2*cpe_num if bs_mode == '2BS' else cpe_num,
        'bs_mode': bs_mode,
        'mdp_mean': float(mdp_arr.mean()),
        'mdp_std': float(mdp_arr.std()),
        'fap_mean': float(fap_arr.mean()),
        'fap_std': float(fap_arr.std()),
    }
cpe_list = [16, 12, 8, 4, 2]
num_repeat = 20

random_eval_results = {'2BS': [], 'BS1': [], 'BS2': []}
for cpe_num in cpe_list:
    random_eval_results['2BS'].append(eval_random_subset(f"2 BSs with {cpe_num} CPEs", cpe_num, '2BS', num_repeat=num_repeat))
    random_eval_results['BS1'].append(eval_random_subset(f"Only BS 1 with {cpe_num} CPEs", cpe_num, 'BS1', num_repeat=num_repeat))
    random_eval_results['BS2'].append(eval_random_subset(f"Only BS 2 with {cpe_num} CPEs", cpe_num, 'BS2', num_repeat=num_repeat))

for mode in ['2BS', 'BS1', 'BS2']:
    Log_out(f"===== Random masking summary: {mode} =====")
    for item in random_eval_results[mode]:
        Log_out(item)

np.save(record_path+'/random_eval_results.npy', random_eval_results)
random_eval_results = np.load(
    record_path + '/random_eval_results.npy',
    allow_pickle=True
).item()

# The result of threshold based method
mdp_2bs_sl2 = [0.8022222222222222,0.5611111111111111,0.22777777777777777,0.04777777777777778,0.01888888888888889]
mdp_bs1_sl2 = [0.9433333333333334 ,0.8344444444444444 ,0.6255555555555555 ,0.34 ,0.22444444444444445]
mdp_bs2_sl2 = [0.9355555555555556 ,0.8644444444444445, 0.6311111111111111 ,0.37 ,0.25555555555555554]

fap_2bs_sl2 = [0.0,0.0,0.0,0.0,0.0]
fap_bs1_sl2 = [0.0,0.0,0.0,0.0,0.0]
fap_bs2_sl2 = [0.0,0.0,0.0,0.0,0.0]

def plot_metric(y_2bs, y_bs0, y_bs1,
                y_2bs_com, y_bs0_com, y_bs1_com,
                benchmark, title):
    plt.figure(figsize=(6,5),dpi=300)

    xticks = [2,4,8,12,16]
    plt.plot(np.arange(len(xticks)), y_2bs, color= 'red', marker='o', label=r'C-UDetNet (2 BSs)',markersize=9,linewidth=1.8)
    plt.plot(np.arange(len(xticks)), y_bs0, color='green', marker='s', label=r'C-UDetNet (Only BS 1)')
    plt.plot(np.arange(len(xticks)), y_bs1, color='blue', marker='^', label=r'C-UDetNet (Only BS 2)')
    plt.plot(np.arange(len(xticks)), y_2bs_com, color= 'red', marker='o',linestyle='-.', label=r'SL with $\sigma_\mathrm{d}=2$[1] (2 BSs)',markersize=9,linewidth=1.8)
    plt.plot(np.arange(len(xticks)), y_bs0_com, color='green', marker='s',linestyle='-.', label=r'SL with $\sigma_\mathrm{d}=2$[1] (Only BS 1)')
    plt.plot(np.arange(len(xticks)), y_bs1_com, color='blue', marker='^',linestyle='-.', label=r'SL with $\sigma_\mathrm{d}=2$[1] (Only BS 2)')
    
    
    plt.axhline(y=benchmark, color='purple', linestyle='-.', linewidth=2)#, label='3GPP [33]')
    plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    if title =="MDP_vary_pair_comwsl2":
        plt.text(0, benchmark, '3GPP requirement', fontweight="bold", 
                 color='purple', va='bottom', ha='left')
    if title =="FAP_vary_pair_comwsl2":
        plt.ylim(-0.005,0.1)
        plt.text(3.5, benchmark-0.001, '3GPP requirement', fontweight="bold", 
                 color='purple', va='top', ha='right')
    plt.xlabel('Number of CPEs')
    plt.ylabel('Probability')
    plt.xticks(np.arange(len(xticks)), [str(x) for x in xticks])
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='best',handlelength=3)
    plt.savefig(record_path+"/"+title+".pdf",format="pdf")
    
def metrics_extract(results_dict, mode, metric_key_mean, metric_key_std):
    xs = np.array([item['cpe_num'] for item in results_dict[mode]])
    ys = np.array([item[metric_key_mean] for item in results_dict[mode]])
    es = np.array([item[metric_key_std] for item in results_dict[mode]])
    sort_idx = np.argsort(xs)
    return xs[sort_idx], ys[sort_idx], es[sort_idx]

_, mdp_2bs, mdp_std_2bs = metrics_extract(random_eval_results, '2BS', 'mdp_mean', 'mdp_std')
_, fap_2bs, fap_std_2bs = metrics_extract(random_eval_results, '2BS', 'fap_mean', 'fap_std')

_, mdp_bs1, mdp_std_bs1 = metrics_extract(random_eval_results, 'BS1', 'mdp_mean', 'mdp_std')
_, fap_bs1, fap_std_bs1 = metrics_extract(random_eval_results, 'BS1', 'fap_mean', 'fap_std')

_, mdp_bs2, mdp_std_bs2 = metrics_extract(random_eval_results, 'BS2', 'mdp_mean', 'mdp_std')
_, fap_bs2, fap_std_bs2 = metrics_extract(random_eval_results, 'BS2', 'fap_mean', 'fap_std')

plot_metric(fap_2bs, fap_bs1, fap_bs2,
            fap_2bs_sl2, fap_bs1_sl2, fap_bs2_sl2,
            0.05, 'FAP_vary_pair_comwsl2')
plot_metric(mdp_2bs, mdp_bs1, mdp_bs2,
            mdp_2bs_sl2, mdp_bs1_sl2, mdp_bs2_sl2,
            0.05, 'MDP_vary_pair_comwsl2')

def clopper_pearson_ci(x, n, alpha=0.05):
    if n == 0:
        return np.nan, np.nan
    if x == 0:
        lower = 0.0
    else:
        lower = beta.ppf(alpha/2, x, n-x+1)
    if x == n:
        upper = 1.0
    else:
        upper = beta.ppf(1-alpha/2, x+1, n-x)
    return lower, upper

def mdp_fap_with_ci(fn, n_pos, fp, n_neg, alpha=0.05):
    mdp = fn / n_pos if n_pos > 0 else np.nan
    fap = fp / n_neg if n_neg > 0 else np.nan
    mdp_ci = clopper_pearson_ci(fn, n_pos, alpha)
    fap_ci = clopper_pearson_ci(fp, n_neg, alpha)
    return mdp,mdp_ci,fap,fap_ci

only_in_pred, only_in_true = diff_indices(
    np.where(np.squeeze(scene_label_test) == 1),
    np.where(pred_prob >= 0.5)
)
n_pos = np.sum(scene_label_test == 1)
n_neg = np.sum(scene_label_test == 0)
MDP,MDP_CI,FAP,FAP_CI = mdp_fap_with_ci(only_in_true, n_pos, only_in_pred, n_neg)
Log_out("MDP,MDP_CI,FAP,FAP_CI = ",MDP,MDP_CI,FAP,FAP_CI)
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers,Model,callbacks
from tensorflow.keras.layers import Input,Add,Dense,Activation,Concatenate,\
Layer,Conv3D,BatchNormalization,Flatten,Input,Dropout,LeakyReLU,MaxPool3D,ReLU,AveragePooling3D
import numpy as np
import time,math
from time import process_time
import datetime
import h5py
import random
from tensorflow.keras.models import load_model

gpus = tf.config.experimental.list_physical_devices(device_type='GPU')
print(gpus)
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
tf.__version__

today=datetime.date.today()
print(today)

GLOBAL_SEED = 43
LOG_PATH = None
LOG_FLAG = 1

def Log_out(*Log_out_string, log_flag=None):
    global LOG_PATH, LOG_FLAG
    out_string = ' '.join(map(str, Log_out_string))
    print(out_string)
    if log_flag is None:
        log_flag = LOG_FLAG

    if log_flag == 1 and LOG_PATH is not None:
        with open(LOG_PATH, "a") as f:
            print(out_string, file=f)
        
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

# Call the above function with seed value
rng = np.random.default_rng(seed=GLOBAL_SEED)
set_global_determinism(seed=GLOBAL_SEED)

# ========== For attention-based selection ==========
def pair_selection_metrics(gt_indices, pred_indices):
    tp = 0
    fp = 0
    fn = 0
    for gt_i, pred_i in zip(gt_indices, pred_indices):
        gt_set = set(gt_i.tolist())
        pred_set = set(pred_i.tolist())
        tp += len(gt_set & pred_set)
        fp += len(pred_set - gt_set)
        fn += len(gt_set - pred_set)
    Log_out(f"TP = {tp}, FP = {fp}, FN = {fn}")


def select_pairs_relative_gap(att_scores, k_att=12, eps=1e-12):
    N, num_pair = att_scores.shape
    max_search = min(k_att, num_pair - 1)
    selected_mask = np.zeros((N, num_pair), dtype=np.int32)
    selected_indices = []
    selected_k = np.zeros(N, dtype=np.int32)
    max_relative_gap = np.zeros(N, dtype=np.float32)
    for i in range(N):
        scores = att_scores[i]
        sorted_idx = np.argsort(-scores)
        sorted_scores = scores[sorted_idx]
        upper = sorted_scores[:max_search]
        lower = sorted_scores[1:max_search + 1]
        relative_gaps = (upper - lower) / (upper + eps)
        best_pos = np.argmax(relative_gaps)
        k_hat = best_pos + 1
        idx_i = sorted_idx[:k_hat]
        selected_mask[i, idx_i] = 1
        selected_indices.append(idx_i)
        selected_k[i] = k_hat
        max_relative_gap[i] = relative_gaps[best_pos]
    return (selected_indices, selected_mask, selected_k, max_relative_gap)

def dataset_loader(num_pair=32,
                   num_train=8100,
                   num_val=1800,
                   num_test=2700,
                   dataset_root=None,
                   k_att=12,
                   att_root=None,
                   gt_label=True):

    cfr_train = np.load(os.path.join(dataset_root, 'ad_train.npy'), mmap_mode='r')[:num_train]
    cfr_val = np.load(os.path.join(dataset_root, 'ad_val.npy'), mmap_mode='r')[:num_val]
    cfr_test = np.load(os.path.join(dataset_root, 'ad_test.npy'), mmap_mode='r')[:num_test]
    expected_pair_shape = (64, 4, 64, 1)
    if cfr_train.shape[2:] != expected_pair_shape:
        raise ValueError(f"Expected CSI pair shape {expected_pair_shape}, got {cfr_train.shape[2:]}")

    temp_scene_label_train = np.load(os.path.join(dataset_root, 'temp_scene_label_train.npy'))[:num_train].squeeze()
    temp_scene_label_val = np.load(os.path.join(dataset_root, 'temp_scene_label_val.npy'))[:num_val].squeeze()
    temp_scene_label_test = np.load(os.path.join(dataset_root, 'temp_scene_label_test.npy'))[:num_test].squeeze()

    pos_dataset_store = os.path.join(dataset_root, 'UAV_pos.npz')
    pos_dataset = np.load(pos_dataset_store)
    UAV_pos_train = pos_dataset['pos_train'][:num_train]
    UAV_pos_val = pos_dataset['pos_val'][:num_val]
    UAV_pos_test = pos_dataset['pos_test'][:num_test]
    
    if gt_label:
        return cfr_train, cfr_val, cfr_test, UAV_pos_train,UAV_pos_val,UAV_pos_test,temp_scene_label_train, temp_scene_label_val, temp_scene_label_test
    else:
        if not os.path.exists(att_root):
            raise FileNotFoundError(f"Attention score does not exist: {att_root}")
        att_train = np.load(os.path.join(att_root, "att_train.npy"))[:num_train,:]
        att_val = np.load(os.path.join(att_root, "att_val.npy"))[:num_val,:]
        att_test = np.load(os.path.join(att_root, "att_test.npy"))[:num_test,:]
        
        train_sel_idx, train_sel_mask, train_sel_k, train_rel_gap = select_pairs_relative_gap(att_train, k_att=k_att)
        val_sel_idx, val_sel_mask, val_sel_k, val_rel_gap = select_pairs_relative_gap(att_val, k_att=k_att)
        test_sel_idx, test_sel_mask, test_sel_k, test_rel_gap = select_pairs_relative_gap(att_test, k_att=k_att)

        Log_out(f"Largest relative gap selection (gap search max_k={k_att}):")
        Log_out("Train:")
        pair_selection_metrics([np.where(row == 1)[0] for row in temp_scene_label_train], train_sel_idx)
        Log_out(f"Selected K: "
            f"mean={np.mean(train_sel_k):.3f}, "
            f"min={np.min(train_sel_k)}, "
            f"max={np.max(train_sel_k)}"
        )

        Log_out("Val:")
        pair_selection_metrics([np.where(row == 1)[0] for row in temp_scene_label_val], val_sel_idx)

        Log_out(
            f"Selected K: "
            f"mean={np.mean(val_sel_k):.3f}, "
            f"min={np.min(val_sel_k)}, "
            f"max={np.max(val_sel_k)}"
        )

        Log_out("Test:")
        pair_selection_metrics([np.where(row == 1)[0] for row in temp_scene_label_test], test_sel_idx)
        Log_out(
            f"Selected K: "
            f"mean={np.mean(test_sel_k):.3f}, "
            f"min={np.min(test_sel_k)}, "
            f"max={np.max(test_sel_k)}"
        )

        return cfr_train, cfr_val, cfr_test, UAV_pos_train,UAV_pos_val,UAV_pos_test,train_sel_mask, val_sel_mask, test_sel_mask

class ChannelAttention(Layer):
    def __init__(self, ratio=4, **kwargs):
        super(ChannelAttention, self).__init__(**kwargs)
        self.ratio = ratio

    def build(self, input_shape):
        channels = int(input_shape[-1])
        hidden_channels = max(channels // self.ratio, 1)
        self.shared_dense_1 = Dense(hidden_channels, activation='relu')
        self.shared_dense_2 = Dense(channels, activation=None)
        super(ChannelAttention, self).build(input_shape)

    def call(self, inputs):
        avg_pool = tf.reduce_mean(inputs, axis=(1,2,3))
        max_pool = tf.reduce_max(inputs, axis=(1,2,3))
        avg_attention = self.shared_dense_2(self.shared_dense_1(avg_pool))
        max_attention = self.shared_dense_2(self.shared_dense_1(max_pool))
        attention = tf.nn.sigmoid(avg_attention + max_attention)
        attention = tf.reshape(attention, (-1,1,1,1,tf.shape(inputs)[-1]))
        return inputs * attention

    def get_config(self):
        config = super(ChannelAttention, self).get_config()
        config.update({'ratio': self.ratio})
        return config

class SpatialAttention(Layer):
    def __init__(self, kernel_size=(3,3,3), **kwargs):
        super(SpatialAttention, self).__init__(**kwargs)
        self.kernel_size = kernel_size
        self.conv = Conv3D(1, kernel_size, padding='same', activation='sigmoid', use_bias=False)

    def call(self, inputs):
        avg_pool = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        max_pool = tf.reduce_max(inputs, axis=-1, keepdims=True)
        attention = self.conv(tf.concat([avg_pool, max_pool], axis=-1))
        return inputs * attention

    def get_config(self):
        config = super(SpatialAttention, self).get_config()
        config.update({'kernel_size': self.kernel_size})
        return config

class CBAM(Layer):
    def __init__(self, ratio=4, spatial_kernel=(3,3,3), **kwargs):
        super(CBAM, self).__init__(**kwargs)
        self.ratio = ratio
        self.spatial_kernel = spatial_kernel
        self.channel_attention = ChannelAttention(ratio=ratio)
        self.spatial_attention = SpatialAttention(kernel_size=spatial_kernel)

    def call(self, inputs):
        x = self.channel_attention(inputs)
        return self.spatial_attention(x)

    def get_config(self):
        config = super(CBAM, self).get_config()
        config.update({'ratio': self.ratio, 'spatial_kernel': self.spatial_kernel})
        return config


def samples_for_co_loc(cfr_data, pos_data, selected_mask, joint_model_ind, dataset_type=""):
    N, num_pair = selected_mask.shape
    scene_ids, pair_ids = np.where(selected_mask == 1)
    link_lens = np.bincount(scene_ids, minlength=N)
    keep_mask = link_lens > 0
    keep_samples = np.sum(keep_mask)
    if len(scene_ids) == 0:
        raise ValueError(f"{dataset_type} has no selected pair.")

    feat_batches = []
    pos_batches = []
    inference_batch_size = 256
    for start in range(0, len(scene_ids), inference_batch_size):
        stop = start + inference_batch_size
        x_batch = np.asarray(cfr_data[scene_ids[start:stop], pair_ids[start:stop]], dtype=np.float32)
        feat_batch, pos_batch = joint_model_ind(x_batch, training=False)
        feat_batches.append(feat_batch.numpy())
        pos_batches.append(pos_batch.numpy())

    feat_flat = np.concatenate(feat_batches, axis=0)
    pos_flat = np.concatenate(pos_batches, axis=0)

    max_len = np.max(link_lens[keep_mask])
    min_len = np.min(link_lens[keep_mask])
    feat_dim = feat_flat.shape[-1]
    pos_dim = pos_flat.shape[-1]

    kept_row = np.full(N, -1, dtype=np.int32)
    kept_row[keep_mask] = np.arange(keep_samples)
    row_ids = kept_row[scene_ids]
    starts = np.repeat(np.cumsum(link_lens) - link_lens, link_lens)
    col_ids = np.arange(len(scene_ids)) - starts

    feat = np.zeros((keep_samples, max_len, feat_dim), dtype=np.float32)
    bs_cpe = np.zeros((keep_samples, max_len), dtype=np.int32)
    pos_predict_ind = np.zeros((keep_samples, max_len, pos_dim), dtype=np.float32)
    feat[row_ids, col_ids] = feat_flat
    bs_cpe[row_ids, col_ids] = pair_ids + 1
    pos_predict_ind[row_ids, col_ids] = pos_flat

    pos_predict_indavg = np.zeros((N, pos_dim), dtype=np.float32)
    np.add.at(pos_predict_indavg, scene_ids, pos_flat)
    pos_predict_indavg = pos_predict_indavg[keep_mask] / link_lens[keep_mask, None]
    pos_true = np.asarray(pos_data[keep_mask])

    Log_out(f"{dataset_type} kept {keep_samples} samples with at least one selected pair (out of {N}).")

    Log_out(f"{dataset_type}: Loaded {keep_samples} samples")
    Log_out("Max link length =", max_len)
    Log_out("Min link length =", min_len)

    Log_out("CSI_feat shape:", feat.shape)
    Log_out("bs_cpe shape:", bs_cpe.shape)
    Log_out("pos_predict_indavg shape:", pos_predict_indavg.shape)
    Log_out("pos_predict_ind shape:", pos_predict_ind.shape)
    Log_out("pos_true shape:", pos_true.shape)
    return feat, bs_cpe, pos_predict_indavg, pos_predict_ind, pos_true

def build_datasets(
    batch_size,
    ind_dir,
    select_ly,
    dataset_root,        
    att_root=None,
    gt_label=True,
    k_att=12
):

    global LOG_PATH
    
    main_path = f"./CPE_joint_localization_result/Log_{ind_dir}/ind_loc/"
    if os.path.exists(main_path)==False:
        raise ValueError(f"Can't find the individual localization results in {main_path}")

    LOG_PATH = os.path.join(f"./CPE_joint_localization_result/Log_{ind_dir}/","data_for_co_loc.txt")
    Log_out(f"Start building datasets for ind_dir = {ind_dir}")
    
    model_ind = load_model(
        main_path+'/model.h5',
        custom_objects={
            'ChannelAttention': ChannelAttention,
            'SpatialAttention': SpatialAttention,
            'CBAM': CBAM,
        },
        compile=False,
    )
    joint_model_ind = Model(inputs=model_ind.inputs,outputs=[model_ind.get_layer(select_ly).output, model_ind.output])

    cfr_train, cfr_val, cfr_test,\
    UAV_pos_train,UAV_pos_val,UAV_pos_test,\
    train_sel_mask, val_sel_mask, test_sel_mask = dataset_loader(
        num_pair=32, num_train=8100, num_val=1800, num_test=2700,
        dataset_root=dataset_root,
        k_att=k_att, att_root=att_root, gt_label=gt_label)
    
    train_feat, train_bs_cpe, train_pos_pred_indavg, train_pos_pred_ind, train_pos_true = samples_for_co_loc(
        cfr_data=cfr_train,
        pos_data=UAV_pos_train,
        selected_mask=train_sel_mask,
        joint_model_ind=joint_model_ind,
        dataset_type="train"
    )

    val_feat, val_bs_cpe, val_pos_pred_indavg, val_pos_pred_ind, val_pos_true = samples_for_co_loc(
        cfr_data=cfr_val,
        pos_data=UAV_pos_val,
        selected_mask=val_sel_mask,
        joint_model_ind=joint_model_ind,
        dataset_type="val"
    )

    test_feat, test_bs_cpe, test_pos_pred_indavg, test_pos_pred_ind, test_pos_true = samples_for_co_loc(
        cfr_data=cfr_test,
        pos_data=UAV_pos_test,
        selected_mask=test_sel_mask,
        joint_model_ind=joint_model_ind,
        dataset_type="test"
    )

    train_dataset = tf.data.Dataset.from_tensor_slices(
        ((train_feat, train_bs_cpe, train_pos_pred_ind), train_pos_true)
    ).shuffle(train_pos_true.shape[0], seed=GLOBAL_SEED, reshuffle_each_iteration=True).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    val_dataset = tf.data.Dataset.from_tensor_slices(
        ((val_feat, val_bs_cpe, val_pos_pred_ind), val_pos_true)
    ).shuffle(val_pos_true.shape[0],reshuffle_each_iteration=False).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    test_dataset = tf.data.Dataset.from_tensor_slices(
        ((test_feat, test_bs_cpe, test_pos_pred_ind), test_pos_true)
    ).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return train_dataset, val_dataset, test_dataset,train_pos_pred_indavg,val_pos_pred_indavg,test_pos_pred_indavg

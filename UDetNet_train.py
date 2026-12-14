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
from keras.utils import plot_model
from tensorflow.keras.regularizers import l2

gpus = tf.config.experimental.list_physical_devices(device_type='GPU')
print(gpus)
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
tf.__version__

# os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"

main_path = os.environ.get("DET_MAIN_PATH", "./CPE_joint_detection_result")
record_path = os.environ.get("DET_RECORD_PATH", os.path.join(main_path, "default_run"))
dataset_root = os.environ.get("DATASET_ROOT", "./pre_vh50-70/")
os.makedirs(main_path, exist_ok=True)
os.makedirs(record_path, exist_ok=True)
print(f"main_path   = {main_path}")
print(f"record_path = {record_path}")
print(f"dataset_root = {dataset_root}")

result_save_name = os.path.join(record_path, "train.txt")
checkpoint_path = os.path.join(record_path, "MILmodel.weights.h5")
hisfig_path = os.path.join(record_path, "history.png")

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

num_pair = 32
num_train = 16200
num_val = 3600
num_test = 5400

# Random pair sampling strategy to improve the robustness
min_keep_pair = 16
max_keep_pair = 32
sample_seed = 43

sampled_meta_dir = os.path.join(dataset_root,f"varylen_meta_{min_keep_pair}_{max_keep_pair}_seed{sample_seed}")
os.makedirs(sampled_meta_dir, exist_ok=True)
# Load preprocessed CSI data
cfr_train = np.load(os.path.join(dataset_root, 'ad_train.npy'), mmap_mode='r')
cfr_val = np.load(os.path.join(dataset_root, 'ad_val.npy'), mmap_mode='r')
cfr_test = np.load(os.path.join(dataset_root, 'ad_test.npy'), mmap_mode='r')
# Load pair labels
temp_scene_label_train_raw = np.load(os.path.join(dataset_root, 'temp_scene_label_train.npy'))
temp_scene_label_val_raw = np.load(os.path.join(dataset_root, 'temp_scene_label_val.npy'))
temp_scene_label_test_raw = np.load(os.path.join(dataset_root, 'temp_scene_label_test.npy'))

# Pair labels are used only to analyze the effect of random
# pair sampling. The original scene-level labels remain unchanged
# and are used as the supervision for detection training.
def _sample_keep_indices_and_labels(pair_labels, split_name, seed_offset):
    keep_path = os.path.join(sampled_meta_dir, f'keep_indices_{split_name}.npy')
    pair_path = os.path.join(sampled_meta_dir, f'pair_label_{split_name}.npy')
    scene_path = os.path.join(sampled_meta_dir, f'scene_label_{split_name}.npy')
    if os.path.exists(keep_path) and os.path.exists(pair_path) and os.path.exists(scene_path):
        keep_indices = np.load(keep_path, allow_pickle=True)
        pair_labels_sampled = np.load(pair_path, allow_pickle=True)
        scene_labels_sampled = np.load(scene_path)
    else:
        rng = np.random.RandomState(sample_seed + seed_offset)
        n = pair_labels.shape[0]
        keep_indices = np.empty(n, dtype=object)
        pair_labels_sampled = np.empty(n, dtype=object)
        scene_labels_sampled = np.zeros((n, 1), dtype=np.float32)
        for i in range(n):
            keep_len = rng.randint(min_keep_pair, max_keep_pair + 1)
            idx = np.sort(rng.choice(num_pair, size=keep_len, replace=False).astype(np.int32))
            pair_i = np.asarray(pair_labels[i]).reshape(-1)
            pair_i_sampled = pair_i[idx].astype(np.float32)
            keep_indices[i] = idx
            pair_labels_sampled[i] = pair_i_sampled
            scene_labels_sampled[i, 0] = np.max(pair_i_sampled)
        np.save(keep_path, keep_indices, allow_pickle=True)
        np.save(pair_path, pair_labels_sampled, allow_pickle=True)
        np.save(scene_path, scene_labels_sampled)
    keep_lens = np.array([len(x) for x in keep_indices], dtype=np.int32)

    Log_out(f"\n[{split_name}] keep_len mean/min/max = "
            f"{keep_lens.mean():.2f}/{keep_lens.min()}/{keep_lens.max()}")
    Log_out(f"[{split_name}] positive ratio = {scene_labels_sampled.mean():.6f}, "
            f"positive num = {int(scene_labels_sampled.sum())}, "
            f"negative num = {int(len(scene_labels_sampled) - scene_labels_sampled.sum())}")

    return keep_indices, pair_labels_sampled, scene_labels_sampled, keep_lens

keep_indices_train, temp_scene_label_train, sampled_scene_label_train, keep_len_train = \
    _sample_keep_indices_and_labels(temp_scene_label_train_raw, 'train', seed_offset=0)

keep_indices_val, temp_scene_label_val, sampled_scene_label_val, keep_len_val = \
    _sample_keep_indices_and_labels(temp_scene_label_val_raw, 'val', seed_offset=1000)

keep_indices_test, temp_scene_label_test, sampled_scene_label_test, keep_len_test = \
    _sample_keep_indices_and_labels(temp_scene_label_test_raw, 'test', seed_offset=2000)

Log_out(f"\nOriginal cfr_train shape = {cfr_train.shape}")
Log_out(f"Original cfr_val   shape = {cfr_val.shape}")
Log_out(f"Original cfr_test  shape = {cfr_test.shape}")

# Load scene labels (~50% withUAV & 50%~ without UAV)
ori_scene_label_train = np.load(os.path.join(dataset_root, 'scene_label.npz'))['scene_label_train'].reshape(-1, 1)
ori_scene_label_val = np.load(os.path.join(dataset_root, 'scene_label.npz'))['scene_label_val'].reshape(-1, 1)
ori_scene_label_test = np.load(os.path.join(dataset_root, 'scene_label.npz'))['scene_label_test'].reshape(-1, 1)


# The NN architecture of the I-UDetNet for individual detection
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
model_enc.summary(expand_nested=True)

# The NN architecture of the C-UDetNet for cooperative detection
class AttentionMILPool(layers.Layer):
    """
    Implements Eq. (7), Eq. (8), Eq. (9) in Ilse et al. (2018).

    Dense input:
        H: [B, K, M]
    Ragged input:
        H: [B, (K_i), M]
    Output:
        Z: [B, M]
        A: [B, K] or RaggedTensor [B, (K_i)]
    """
    def __init__(self, attention_dim=64, gated=True, **kwargs):
        super().__init__(**kwargs)
        self.attention_dim = attention_dim
        self.gated = gated

        self.attention_V = layers.Dense(attention_dim, activation="tanh", name="attention_V")
        if gated:
            self.attention_U = layers.Dense(attention_dim, activation="sigmoid", name="attention_U")
        self.attention_w = layers.Dense(1, activation=None, name="attention_w")

    def _dense_call(self, H): # H: [B, K, M], all scenes have the same number of available pairs
        A_V = self.attention_V(H)  # [B, K, L]
        if self.gated:
            A_U = self.attention_U(H)       # [B, K, L]
            A_in = A_V * A_U                # tanh(Vh) ⊙ sigmoid(Uh)
        else:
            A_in = A_V
        A_logits = self.attention_w(A_in)
        A_logits = tf.transpose(A_logits, perm=[0, 2, 1])
        A = tf.nn.softmax(A_logits, axis=-1)
        Z = tf.matmul(A, H)
        Z = tf.squeeze(Z, axis=1)
        A = tf.squeeze(A, axis=1)
        return Z, A

    def _ragged_call(self, H): # H: RaggedTensor [B, (K_i), M], the number of available pairs varies across scenes
        H_values = H.values                                # [N_total, M]
        row_splits = H.row_splits                          # Record the start/end of each bag
        segment_ids = tf.ragged.row_splits_to_segment_ids(row_splits)    # Record each pair with which scene it belongs to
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
        # I-UDetNet (shared encoder)
        self.encoder = model_enc
        self.encoder.trainable = (not freeze_encoder)
        # C-UDetNet (MIL pooling)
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

def train_generator():
    indices = np.arange(num_train)
    while True:
        np.random.shuffle(indices)
        for i in indices:
            keep_idx = keep_indices_train[i]
            x = np.asarray(cfr_train[i][keep_idx], dtype=np.float32)   # [K_i, 64, 4, 64, 1]
            y = ori_scene_label_train[i].astype(np.float32)
            yield x, y

def val_generator():
    for i in range(num_val):
        keep_idx = keep_indices_val[i]
        x = np.asarray(cfr_val[i][keep_idx], dtype=np.float32)
        y = ori_scene_label_val[i].astype(np.float32)
        yield x, y

def test_generator():
    for i in range(num_test):
        keep_idx = keep_indices_test[i]
        x = np.asarray(cfr_test[i][keep_idx], dtype=np.float32)
        y = ori_scene_label_test[i].astype(np.float32)
        yield x, y

output_signature = (
    tf.TensorSpec(shape=(None, 64, 4, 64, 1), dtype=tf.float32),
    tf.TensorSpec(shape=(1,), dtype=tf.float32),
)

batch_size = 64
train_steps = math.ceil(num_train / batch_size)
val_steps = math.ceil(num_val / batch_size)

train_dataset = (
    tf.data.Dataset
    .from_generator(train_generator, output_signature=output_signature)
    .shuffle(32, reshuffle_each_iteration=True)
    .repeat()
    .apply(tf.data.experimental.dense_to_ragged_batch(batch_size))
    .prefetch(1)
)

val_dataset = (
    tf.data.Dataset
    .from_generator(val_generator, output_signature=output_signature)
    .apply(tf.data.experimental.dense_to_ragged_batch(batch_size))
    .prefetch(1)
)

test_dataset = (
    tf.data.Dataset
    .from_generator(test_generator, output_signature=output_signature)
    .apply(tf.data.experimental.dense_to_ragged_batch(batch_size))
    .prefetch(1)
)

early_stopping = callbacks.EarlyStopping(monitor="val_loss",min_delta=1e-4,patience=20)
save_callback = callbacks.ModelCheckpoint(checkpoint_path,monitor='val_loss',verbose=1,
                                          save_best_only=True,save_weights_only=True,mode='min')
reduce_lr = callbacks.ReduceLROnPlateau(monitor="val_loss",factor=0.5,patience=5,min_lr=1e-6)
history = model.fit(train_dataset,
                    steps_per_epoch=train_steps,
                    validation_data=val_dataset,
                    validation_steps=val_steps,
                    epochs=200,
                    callbacks=[early_stopping,save_callback,reduce_lr])

model.load_weights(checkpoint_path) # load best model
test_result = model.evaluate(test_dataset,verbose=0,return_dict=True)
Log_out(f"Test_loss = {test_result}")
test_x_dataset = test_dataset.map(lambda x, y: x) 
pred_test = model.predict(test_x_dataset, verbose=1)
Log_out(f"Pred_test_prob = {pred_test}")

hist_dict = history.history
val_loss = hist_dict['val_loss']
loss = hist_dict['loss']
val_acc = hist_dict['val_acc']
acc = hist_dict['acc']
val_F1 = hist_dict['val_f1_score']
F1 = hist_dict['f1_score']
val_auc = hist_dict['val_auc']
auc = hist_dict['auc']
val_recall = hist_dict['val_recall']
recall = hist_dict['recall']
val_precision = hist_dict['val_precision']
precision = hist_dict['precision']

fig, axs = plt.subplots(2, 3, figsize=(15, 6), constrained_layout=True)

axs[0,0].semilogy(history.epoch, val_loss, label='val_loss')
axs[0,0].semilogy(history.epoch, loss,     label='loss')
axs[0,0].set_xlabel('Epochs')
axs[0,0].set_ylabel('Loss')
axs[0,0].legend(loc='best')
axs[0,0].grid(True)

axs[0,1].plot(history.epoch, val_acc, label='val_acc')
axs[0,1].plot(history.epoch, acc,     label='acc')
axs[0,1].set_xlabel('Epochs')
axs[0,1].set_ylabel('Accuracy')
axs[0,1].legend(loc='best')
axs[0,1].grid(True)

axs[0,2].plot(history.epoch, val_F1, label='val_F1')
axs[0,2].plot(history.epoch, F1,     label='F1')
axs[0,2].set_xlabel('Epochs')
axs[0,2].set_ylabel('F1')
axs[0,2].legend(loc='best')
axs[0,2].grid(True)

axs[1,0].plot(history.epoch, val_auc, label='val_auc')
axs[1,0].plot(history.epoch, auc,     label='auc')
axs[1,0].set_xlabel('Epochs')
axs[1,0].set_ylabel('AUC Score')
axs[1,0].legend(loc='best')
axs[1,0].grid(True)


axs[1,1].plot(history.epoch, val_recall, label='val_recall')
axs[1,1].plot(history.epoch, recall,     label='recall')
axs[1,1].set_xlabel('Epochs')
axs[1,1].set_ylabel('Recall Score')
axs[1,1].legend(loc='best')
axs[1,1].grid(True)

axs[1,2].plot(history.epoch, val_precision, label='val_precision')
axs[1,2].plot(history.epoch, precision,     label='precision')
axs[1,2].set_xlabel('Epochs')
axs[1,2].set_ylabel('Precision Score')
axs[1,2].legend(loc='best')
axs[1,2].grid(True)

plt.savefig(hisfig_path)

# ===== Original testset with all 32 pairs =====
ad_test_raw = np.load(os.path.join(dataset_root, "ad_test.npy"), mmap_mode="r")   # [N, 32, 64, 4, 64, 1]
scene_label_test_raw = np.load(os.path.join(dataset_root, "scene_label.npz"))['scene_label_test'][:num_test].reshape(-1, 1).astype(np.float32)
num_test_raw = len(scene_label_test_raw)

def original_test_generator():
    for i in range(num_test_raw):
        x = ad_test_raw[i].astype(np.float32)      # [32, 64, 4, 64, 1]
        y = scene_label_test_raw[i]                # [1]
        yield x, y

original_test_dataset = tf.data.Dataset.from_generator(
    original_test_generator,
    output_signature=(
        tf.TensorSpec(shape=(32, 64, 4, 64, 1), dtype=tf.float32),
        tf.TensorSpec(shape=(1,), dtype=tf.float32),
    )
).batch(batch_size).prefetch(1)
model.load_weights(checkpoint_path)

test_result_raw = model.evaluate(original_test_dataset, verbose=0, return_dict=True)
Log_out(f"Original_test_loss = {test_result_raw}")

original_test_x_dataset = original_test_dataset.map(lambda x, y: x)
pred_test_raw = model.predict(original_test_x_dataset, verbose=1)

Log_out(f"Original_test_pred_prob = {pred_test_raw}")
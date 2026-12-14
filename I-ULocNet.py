import datetime
local_time = datetime.datetime.now()
formatted_time = local_time.strftime("%Y%m%d-%H%M%S")
print(formatted_time)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers,Model,callbacks
from tensorflow.keras.layers import Input,Add,Dense,Activation,Concatenate,\
Layer,Conv3D,BatchNormalization,Flatten,Input,Dropout,LeakyReLU,MaxPool3D,ReLU,AveragePooling3D
import numpy as np
import time,math
import scipy.io as scio
from time import process_time
import datetime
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
from ULocNet_GAPS import select_pairs_relative_gap, pair_selection_metrics


gpus = tf.config.experimental.list_physical_devices(device_type='GPU')
print(gpus)
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
tf.__version__

today=datetime.date.today()
print(today)

parser = argparse.ArgumentParser()
parser.add_argument("--dataset_root", default = "./pre_vh50-70/", help="path of the dataset")
parser.add_argument("--path",  required=True, help="main path")
parser.add_argument("--use_gt", action="store_true", help="Use perfect labels for localization.")
parser.add_argument("--k_att", type=int, default=12, help="Maximum search rank L_max for GAPS.")
parser.add_argument("--att_root", default=None, help="Attention scores from MIL-based detection")
args = parser.parse_args()

if args.use_gt:
    args.k_att = None
    args.att_root = None
else:
    if args.k_att is None or args.att_root is None:
        parser.error("--k_att and --att_root are required when --use_gt is not specified.")

k_att = args.k_att
dataset_root = args.dataset_root
main_path = args.path
os.makedirs(main_path, exist_ok=True)
att_root = args.att_root

result_save_name = os.path.join(main_path,"ind_train.txt")
output_figure_name = os.path.join(main_path, "loss_acc.png")
checkpoint_path = os.path.join(main_path, "model.h5")
checkpoint_path_final = os.path.join(main_path, "model_final.h5")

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

# Call the above function with seed value
set_global_determinism(seed=43)


num_pair = 32
num_train = 8100
num_val = 1800
num_test = 2700

cfr_train = np.load(os.path.join(dataset_root, 'ad_train.npy'), mmap_mode='r')[:num_train]
cfr_val = np.load(os.path.join(dataset_root, 'ad_val.npy'), mmap_mode='r')[:num_val]
cfr_test = np.load(os.path.join(dataset_root, 'ad_test.npy'), mmap_mode='r')[:num_test]

temp_scene_label_train = np.load(os.path.join(dataset_root, 'temp_scene_label_train.npy'))[:num_train].squeeze()
temp_scene_label_val = np.load(os.path.join(dataset_root, 'temp_scene_label_val.npy'))[:num_val].squeeze()
temp_scene_label_test = np.load(os.path.join(dataset_root, 'temp_scene_label_test.npy'))[:num_test].squeeze()

pos_dataset = np.load(os.path.join(dataset_root, 'UAV_pos.npz'))
UAV_pos_train = pos_dataset['pos_train'][:num_train]
UAV_pos_val = pos_dataset['pos_val'][:num_val]
UAV_pos_test = pos_dataset['pos_test'][:num_test]

def build_ind_loc_dataset(cfr_data, pos_data, selected_mask):
    scene_idx_all, pair_idx_all = np.where(selected_mask == 1)
    x_all = cfr_data[scene_idx_all, pair_idx_all]
    y_all = pos_data[scene_idx_all]
    print("scene_idx_all = ",scene_idx_all)
    return x_all, y_all, scene_idx_all, pair_idx_all

if args.use_gt:
    x_train, y_train, scene_idx_train, pair_idx_train = build_ind_loc_dataset(cfr_train, UAV_pos_train, temp_scene_label_train)
    x_val, y_val, scene_idx_val, pair_idx_val = build_ind_loc_dataset(cfr_val, UAV_pos_val, temp_scene_label_val)
    x_test, y_test, scene_idx_test, pair_idx_test = build_ind_loc_dataset(cfr_test, UAV_pos_test, temp_scene_label_test)
else:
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

    x_train, y_train, scene_idx_train, pair_idx_train = build_ind_loc_dataset(cfr_train, UAV_pos_train, train_sel_mask)
    x_val, y_val, scene_idx_val, pair_idx_val = build_ind_loc_dataset(cfr_val, UAV_pos_val, val_sel_mask)
    x_test, y_test, scene_idx_test, pair_idx_test = build_ind_loc_dataset(cfr_test, UAV_pos_test, test_sel_mask)

Log_out("\nx_train.shape =", x_train.shape)
Log_out("y_train.shape =", y_train.shape)
Log_out("scene_idx_train.shape =", scene_idx_train.shape)
Log_out("pair_idx_train.shape =", pair_idx_train.shape)

Log_out("\nx_val.shape =", x_val.shape)
Log_out("y_val.shape =", y_val.shape)
Log_out("scene_idx_val.shape =", scene_idx_val.shape)
Log_out("pair_idx_val.shape =", pair_idx_val.shape)

Log_out("\nx_test.shape =", x_test.shape)
Log_out("y_test.shape =", y_test.shape)
Log_out("scene_idx_test.shape =", scene_idx_test.shape)
Log_out("pair_idx_test.shape =", pair_idx_test.shape)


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
    
def UAV_Loc(inputs):
    x = Conv3D(8, (3,3,3), padding='same', activation=None)(inputs)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.3)(x)
    
    x = MaxPool3D((2,2,2))(x)
    
    x = Conv3D(8, (3,3,3), padding='same', activation=None)(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.3)(x)
    
    x = CBAM(ratio=4, spatial_kernel=(3,3,3), name='cbam')(x)
    
    x = Conv3D(16, (3,3,3), padding='same', activation=None)(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.3)(x)
    
    x = MaxPool3D((2,1,2))(x)
    
    x = Conv3D(2, (3,3,3), padding='same', activation=None)(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.3)(x)
    
    x = Flatten()(x)
    x = Dropout(0.3)(x)
    
    x = Dense(128, activation=None, name='Dense_128')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.3, name='Act_128')(x)
    
    x = Dense(64, activation=None, name='Dense_64')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.3, name='Act_64')(x)
    
    x = Dense(32, activation=None, name='Dense_32')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.3, name='Act_32')(x)
    outputs = Dense(3, activation=None, name='outputs')(x)
    return outputs

input_angle_delay = Input(shape=(64,4,64,1))
outputs = UAV_Loc(input_angle_delay)
model = Model(input_angle_delay, outputs)
loss_fn = tf.keras.losses.MeanSquaredError()
model.summary(expand_nested=True)

batch_size = 128
min_lr = 1e-6
init_lr = 1e-3
patience_lr = 20

train_dataset = tf.data.Dataset.from_tensor_slices(
    (x_train,y_train)).shuffle(x_train.shape[0],reshuffle_each_iteration=True).batch(batch_size)
val_dataset = tf.data.Dataset.from_tensor_slices(
    (x_val,y_val)).shuffle(x_val.shape[0],reshuffle_each_iteration=False).batch(batch_size) # 不需要reshuffle
test_dataset = tf.data.Dataset.from_tensor_slices((x_test,y_test)).batch(batch_size) # 避免将全部test pair放入单个batch导致GPU OOM

earlystop_callback = callbacks.EarlyStopping(monitor='val_loss',patience=30)
lr_callback = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=patience_lr, verbose=1,
                                          mode='auto', min_lr=min_lr)
save_callback = callbacks.ModelCheckpoint(checkpoint_path,monitor='val_loss',verbose=0,
                                          save_best_only=True,save_weights_only=False,mode='auto')
model.compile(optimizer=tf.keras.optimizers.Adam(init_lr),loss=loss_fn)

mod_history = model.fit(train_dataset,validation_data=val_dataset,
                        epochs=1000,
                        callbacks=[lr_callback,save_callback,earlystop_callback])
model.save(checkpoint_path_final)
Log_out("\nFinal model:")
test_loss = model.evaluate(test_dataset,verbose=0)
Log_out("test_loss = ",test_loss)

model.load_weights(checkpoint_path)
Log_out("\nBest val model:")
test_loss = model.evaluate(test_dataset,verbose=0)
Log_out("test_loss = ",test_loss)

hist_dict = mod_history.history
val_loss = hist_dict['val_loss']
loss = hist_dict['loss']
plt.semilogy(mod_history.epoch, val_loss, label='val_loss')
plt.semilogy(mod_history.epoch, loss,     label='loss')
plt.xlabel('Epochs')
plt.ylabel('MSE')
plt.title(f'I-ULocNet Training and Validation MSE')
plt.legend(loc='best')
plt.grid(True)
plt.savefig(output_figure_name)
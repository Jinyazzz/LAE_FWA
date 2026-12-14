import datetime
local_time = datetime.datetime.now()
formatted_time = local_time.strftime("%Y%m%d-%H%M%S")
print(formatted_time)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers,Model,callbacks
from tensorflow.keras.layers import Input,Add,Dense,Activation,Concatenate,\
Layer,Conv3D,BatchNormalization,Flatten,Input,Dropout,LeakyReLU,MaxPool3D,ReLU,AveragePooling3D
from tensorflow.keras.models import load_model
import numpy as np
import time,math
import scipy.io as scio
from time import process_time
import datetime
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.pyplot import MultipleLocator
import matplotlib.image as mpimg
from sklearn import preprocessing,model_selection
import os
import h5py
import random
import argparse
from tensorflow.keras import initializers, callbacks
from tensorflow.keras.utils import plot_model,to_categorical

from tensorflow.keras.utils import plot_model

import pickle
from ULocNet_GAPS import build_datasets

gpus = tf.config.experimental.list_physical_devices(device_type='GPU')
print(gpus)
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
tf.__version__

today=datetime.date.today()
print(today)

            
parser = argparse.ArgumentParser()
parser.add_argument("--dataset_root", default = "./pre_vh50-70/", help="path of the dataset")
parser.add_argument("--use_gt", action="store_true", help="Use perfect labels for localization.")
parser.add_argument("--k_att", type=int, default=20, help="Maximum rank used to search the largest relative attention gap.")
parser.add_argument("--num_layers", type=int, default=4, help="number of encoder layers")
parser.add_argument("--num_heads", type=int, default=8, help="number of Transformer heads")
parser.add_argument("--CSI_exfeat_name", required=True, help="CSI_exfeat_name")
parser.add_argument("--ind_dir", required=True, help="ind_dir")
parser.add_argument("--att_root", default=None, help="Attention scores from MIL-based detection")
args = parser.parse_args()

if args.use_gt:
    args.k_att = None
    args.att_root = None
    setting_name = f"GTlabel_{args.num_layers}_{args.num_heads}"

else:
    if args.k_att is None or args.att_root is None:
        parser.error("--k_att, and --att_root are required when --use_gt is not specified.")
    setting_name = f"{args.num_layers}_{args.num_heads}"

dataset_root = args.dataset_root
k_att = args.k_att
num_layers = args.num_layers
num_heads = args.num_heads
CSI_exfeat_name = args.CSI_exfeat_name
ind_dir = args.ind_dir
main_path = (
    f"./CPE_joint_localization_result/"
    f"Log_{ind_dir}/co_loc/{CSI_exfeat_name}_{setting_name}"
)
os.makedirs(main_path,exist_ok=True)
att_root = args.att_root

savenp_loss_path = os.path.join(main_path, "loss.npz")
savenp_copre_pos_path = os.path.join(main_path, "copre_pos.npz")
results_path = os.path.join(main_path, "mean_and_cdf.npz")
checkpoint_path = os.path.join(main_path, "model.weights.h5")
checkpoint_path_final = os.path.join(main_path, "model_final.weights.h5")
output_file_name = f"{main_path}/Log_{today}.txt"
output_loss_name = f"{main_path}/loss.png"
output_cdf_name = f"{main_path}/cooperative_cdf"

Log_flag = 1
def Log_out(*Log_out_string, Log_dir=output_file_name, log_flag=Log_flag):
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
rng = np.random.default_rng(seed=43)

class PositionalEmbedding(tf.keras.layers.Layer):
    def __init__(self, d_model: int, max_len: int = 32):
        super().__init__()
        self.d_model = int(d_model)
        self.max_len = int(max_len)
        self.proj = tf.keras.layers.Dense(d_model)
        self._masking = tf.keras.layers.Masking()
        self.supports_masking = True
        self.add_layer = tf.keras.layers.Add()
        self.id_embedding = tf.keras.layers.Embedding(
            input_dim=max_len + 1, 
            output_dim=d_model,
            mask_zero=True 
        )
        
        self.input_norm = tf.keras.layers.LayerNormalization(
            epsilon=1e-6
        )
    def compute_mask(self, inputs, mask=None, **kwargs):
        if mask is not None:
            return mask
        return self._masking.compute_mask(inputs, **kwargs)
    
    def call(self, x, CSI_ids, coarse_pos):
        x_proj = self.proj(tf.concat([x, coarse_pos],axis=-1))
        pos_vec = self.id_embedding(CSI_ids)
        x = self.add_layer([x_proj, pos_vec])
        return self.input_norm(x)
    
class BaseAttention(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__()
        self.mha = tf.keras.layers.MultiHeadAttention(**kwargs)
        self.layernorm = tf.keras.layers.LayerNormalization()
        self.add = tf.keras.layers.Add()
        self.supports_masking = True
        
class GlobalSelfAttention(BaseAttention):
    def call(self, x, mask=None, training=None):
        attention_mask = None
        if mask is not None:
            mask_q = mask[:, :, tf.newaxis]
            mask_k = mask[:, tf.newaxis, :]
            attention_mask = tf.logical_and(mask_q, mask_k)
        attn_output,attn_scores = self.mha(
            query=x, value=x, key=x,
            attention_mask=attention_mask,
            return_attention_scores=True,
            training=training,)
        x = self.add([x, attn_output])
        x = self.layernorm(x) 
        return x,attn_scores

class FeedForward(tf.keras.layers.Layer):
    def __init__(self, d_model, dff, dropout_rate=0.1):
        super().__init__()
        self.dense1 = tf.keras.layers.Dense(dff, activation='relu')
        self.dense2 = tf.keras.layers.Dense(d_model)
        self.dropout = tf.keras.layers.Dropout(dropout_rate)
        self.add = tf.keras.layers.Add()  
        self.layer_norm = tf.keras.layers.LayerNormalization()
        self.supports_masking = True

    def call(self, x, training=None):
        y = self.dense1(x)
        y = self.dense2(y)
        y = self.dropout(y, training=training)
        x = self.add([x, y])
        x = self.layer_norm(x)
        return x

class EncoderLayer(tf.keras.layers.Layer):
    def __init__(self, *, d_model, num_heads, dff, dropout_rate=0.1):
        super().__init__()
        self.dropout_rate = dropout_rate
        self.self_attention = GlobalSelfAttention(
            num_heads=num_heads,
            key_dim=d_model//num_heads,
            dropout=dropout_rate)
        self.ffn = FeedForward(d_model, dff, dropout_rate)
        self.supports_masking = True
        
    def call(self, x, mask=None, training=None):
        x,attn_scores = self.self_attention(x, mask=mask, training=training)
        x = self.ffn(x, training=training)
        return x,attn_scores

class Encoder(tf.keras.layers.Layer):
    def __init__(self, *, num_layers, d_model, num_heads, dff, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.num_layers = num_layers
        self.d_model = d_model
        self.dff = dff
        self.pos_embedding = PositionalEmbedding(d_model=d_model)
        self.enc_layers = [
            EncoderLayer(d_model=d_model,
                         num_heads=num_heads,
                         dff=dff,
                         dropout_rate=dropout_rate)
            for _ in range(num_layers)]
        self.dropout = tf.keras.layers.Dropout(dropout_rate)
        self.supports_masking = True

    def call(self, x, CSI_ids, coarse_pos, mask=None, training=None):
        x = self.pos_embedding(x, CSI_ids, coarse_pos)        
        x = self.dropout(x, training=training)
        for layer in self.enc_layers:
            x,attn_scores = layer(x,mask=mask, training=training)
        return x,attn_scores

class TransformerEncoder(tf.keras.Model):
    def __init__(self, *, num_layers, d_model, num_heads, dff, dropout_rate=0.1):
        super().__init__()
        self.encoder = Encoder(num_layers=num_layers, d_model=d_model,
                               num_heads=num_heads, dff=dff,
                               dropout_rate=dropout_rate)
        self.fc = tf.keras.layers.Dense(64, activation="relu",name="Dense_64")
        self.output_layer = tf.keras.layers.Dense(3, activation=None, name="co_est_pos")
        
    def call(self, inputs , mask=None, training=None):
        CSI_exfeat, CSI_ids, coarse_pos = inputs
        valid_mask = (tf.not_equal(CSI_ids, 0) if mask is None else tf.cast(mask, tf.bool))
        context,_ = self.encoder(CSI_exfeat, CSI_ids, coarse_pos, mask=valid_mask, training=training) # (bs,T,d_model)
        
        f_mask = tf.expand_dims(tf.cast(valid_mask, context.dtype), axis=-1)
        summed = tf.reduce_sum(context * f_mask, axis=1)
        pooled = summed / (tf.reduce_sum(f_mask, axis=1))
        h = self.fc(pooled)
        pos = self.output_layer(h)    
        try:
            del pos._keras_mask
        except AttributeError:
            pass
        return pos

d_model = 128
dff = 512
dropout_rate = 0.2
batch_size = 32

transformer = TransformerEncoder(
    num_layers=num_layers, d_model=d_model,
    num_heads=num_heads, dff=dff,
    dropout_rate=dropout_rate)

train_dataset, val_dataset, test_dataset,\
train_pos_pred_indavg,val_pos_pred_indavg,test_pos_pred_indavg = build_datasets(
    batch_size=batch_size,
    ind_dir=ind_dir,
    select_ly=CSI_exfeat_name,
    dataset_root=dataset_root,
    att_root=att_root,
    gt_label=args.use_gt,
    k_att=k_att
)

sample_inputs, _ = next(iter(train_dataset.take(1)))
_ = transformer(sample_inputs, training=False)
transformer.summary(expand_nested=False)

patience_lr = 10
min_lr = 1e-6
earlystop_callback = callbacks.EarlyStopping(monitor='val_loss',patience=40)
lr_callback = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=patience_lr, verbose=1,
                                          mode='auto', min_lr=min_lr)
save_callback = callbacks.ModelCheckpoint(checkpoint_path,monitor='val_loss',verbose=0,
                                          save_best_only=True,save_weights_only=True,mode='auto')
loss_fn = tf.keras.losses.MeanSquaredError()
transformer.compile(optimizer=tf.keras.optimizers.Adam(5e-4),loss=loss_fn)
mod_history = transformer.fit(train_dataset,validation_data=val_dataset,epochs=300,callbacks=[save_callback,earlystop_callback,lr_callback])
transformer.save_weights(checkpoint_path_final)

all_feat = []
all_bs_cpe = []
all_pos_pred_ind = []
all_pos_true = []

for x, y in test_dataset:
    feat, bs_cpe, pos_pred_ind = x
    all_feat.append(feat.numpy())
    all_bs_cpe.append(bs_cpe.numpy())
    all_pos_pred_ind.append(pos_pred_ind.numpy())
    all_pos_true.append(y.numpy())

test_feat_all = np.concatenate(all_feat, axis=0)
test_bs_cpe_all = np.concatenate(all_bs_cpe, axis=0)
test_pos_pred_ind_all = np.concatenate(all_pos_pred_ind, axis=0)
test_pos_true_all = np.concatenate(all_pos_true, axis=0)

# Final model
test_pos_predict = transformer.predict((test_feat_all, test_bs_cpe_all, test_pos_pred_ind_all),verbose=0)
test_loss = transformer.evaluate(test_dataset,verbose=0)
Log_out("\nFinal model: test_loss = ", test_loss)

# Best val model
transformer.load_weights(checkpoint_path)
test_pos_predict_best = transformer.predict((test_feat_all, test_bs_cpe_all, test_pos_pred_ind_all),verbose=0)
test_loss_best = transformer.evaluate(test_dataset,verbose=0)
Log_out("\nBest val model: test_loss = ", test_loss_best)

hist_dict = mod_history.history
val_loss = hist_dict['val_loss']
loss = hist_dict['loss']
plt.semilogy(mod_history.epoch, val_loss, label='val_loss')
plt.semilogy(mod_history.epoch, loss,     label='loss')
plt.xlabel('Epochs')
plt.ylabel('MSE')
plt.title(f'Cooperative localization MSE ({CSI_exfeat_name})')
plt.legend(loc='best')
plt.grid(True)
plt.savefig(output_loss_name)

np.savez(savenp_loss_path,
         test_loss_best=test_loss_best,
         epochs=mod_history.epoch,
         loss=loss,
         val_loss=val_loss)


# final model
Log_out("\n=========================== 3D Errors ===========================")
Log_out("Final model:")
errors= np.linalg.norm(test_pos_predict - test_pos_true_all, axis=1)
Log_out("Mean distance error = ",np.mean(errors))
errors_sorted = np.sort(errors)
Log_out("errors_sorted = ",errors_sorted[[0,1,2,3,4,5,-5,-4,-3,-2,-1]])

# best model
Log_out("\nBest model:")
errors_best = np.linalg.norm(test_pos_predict_best - test_pos_true_all, axis=1)
Log_out("Mean distance error of best save= ",np.mean(errors_best))
errors_sorted_best = np.sort(errors_best)
Log_out("errors_sorted of best save= ",errors_sorted_best[[0,1,2,3,4,5,-5,-4,-3,-2,-1]])

# without C-ULocNet (directly averaging)
Log_out("\nAveraging:")
errors_indavg = np.linalg.norm(test_pos_pred_indavg - test_pos_true_all, axis=1)
Log_out("Mean distance error (ind avg) = ",np.mean(errors_indavg))
errors_sorted_indavg = np.sort(errors_indavg)
Log_out("errors_sorted_indavg = ",errors_sorted_indavg[[0,1,2,3,4,5,-5,-4,-3,-2,-1]])


cdf = np.arange(1, test_pos_true_all.shape[0]+1) / test_pos_true_all.shape[0]
plt.figure(figsize=(6,4))
plt.plot(errors_sorted_best, cdf, linestyle='-',label="Cooperative (Medium fusion, best model)")
plt.plot(errors_sorted_indavg, cdf, linestyle='-.',label="Average of individual results")
plt.grid(which='major', linestyle='--')
plt.xlabel("Prediction error (Euclidean distance)")
plt.ylabel("CDF")
plt.legend()
plt.title(f"Cooperative CDF of 3D Localization Error")
plt.xlim(0, np.max(errors_indavg)*1.05)
plt.ylim(0, 1.0)
plt.savefig(output_cdf_name + "_3d.png")
np.savez(savenp_copre_pos_path,
         test_pos_pred = test_pos_predict,
         test_pos_pred_best = test_pos_predict_best,
         test_pos_pred_indavg = test_pos_pred_indavg,
         test_pos_true = test_pos_true_all)


Log_out("\n=========================== Horizontal and Vertical Errors ===========================")
Log_out("\nBest model:")
errors_best_h = np.linalg.norm(test_pos_predict_best[:,:2] - test_pos_true_all[:,:2], axis=1)
Log_out("Mean distance error (horizontal) = ",np.mean(errors_best_h))
errors_sorted_best_h = np.sort(errors_best_h)
Log_out("errors_sorted (horizontal) = ",errors_sorted_best_h[[0,1,2,3,4,5,-5,-4,-3,-2,-1]])

errors_best_v = np.abs(test_pos_predict_best[:,-1] - test_pos_true_all[:,-1])
Log_out("Mean distance error (vertical) = ",np.mean(errors_best_v))
errors_sorted_best_v = np.sort(errors_best_v)
Log_out("errors_sorted (vertical) = ",errors_sorted_best_v[[0,1,2,3,4,5,-5,-4,-3,-2,-1]])

Log_out("\nAveraging:")
errors_avg_h = np.linalg.norm(test_pos_pred_indavg[:,:2] - test_pos_true_all[:,:2], axis=1)
Log_out("Mean distance error (horizontal) = ",np.mean(errors_avg_h))
errors_sorted_avg_h = np.sort(errors_avg_h)
Log_out("errors_sorted (horizontal) = ",errors_sorted_avg_h[[0,1,2,3,4,5,-5,-4,-3,-2,-1]])

errors_avg_v = np.abs(test_pos_pred_indavg[:,-1] - test_pos_true_all[:,-1])
Log_out("\nMean distance error (vertical) = ",np.mean(errors_avg_v))
errors_sorted_avg_v = np.sort(errors_avg_v)
Log_out("errors_sorted (vertical) = ",errors_sorted_avg_v[[0,1,2,3,4,5,-5,-4,-3,-2,-1]])


cdf = np.arange(1, test_pos_true_all.shape[0]+1) / test_pos_true_all.shape[0]
plt.figure(figsize=(6,4))
plt.plot(errors_sorted_best_h, cdf, linestyle='-',label="Cooperative (Medium fusion, best model)")
plt.plot(errors_sorted_avg_h, cdf, linestyle='-.',label="Average of individual results")
plt.grid(which='major', linestyle='--')
plt.xlabel("Prediction error (Euclidean distance)")
plt.ylabel("CDF")
plt.legend()
plt.title(f"Cooperative CDF of horizontal error")
plt.xlim(0, max(np.max(errors_sorted_best_h), np.max(errors_sorted_avg_h))*1.05)
plt.ylim(0, 1.0)
plt.savefig(output_cdf_name + "_h.png")


cdf = np.arange(1, test_pos_true_all.shape[0]+1) / test_pos_true_all.shape[0]
plt.figure(figsize=(6,4))
plt.plot(errors_sorted_best_v, cdf, linestyle='-',label="Cooperative (Medium fusion, best model)")
plt.plot(errors_sorted_avg_v, cdf, linestyle='-.',label="Average of individual results")
plt.grid(which='major', linestyle='--')
plt.xlabel("Prediction error (Euclidean distance)")
plt.ylabel("CDF")
plt.legend()
plt.title(f"Cooperative CDF of vertical error")
plt.xlim(0, max(np.max(errors_sorted_best_v), np.max(errors_sorted_avg_v))*1.05)
plt.ylim(0, 1.0)
plt.savefig(output_cdf_name + "_v.png")


Log_out("\n=========================== 95% confidence ===========================")
Log_out("Horizontal:")
Log_out("Best model = ", np.percentile(errors_best_h, 95),
        "Averaging = ", np.percentile(errors_avg_h, 95))

Log_out("Vertical:")
Log_out("Best model = ", np.percentile(errors_best_v, 95),
        "Averaging = ", np.percentile(errors_avg_v, 95))

np.savez(results_path,
        m_3d_nn = np.mean(errors_best),
        m_h_nn = np.mean(errors_best_h),
        m_v_nn = np.mean(errors_best_v),
        cdf_3d_nn = errors_sorted_best,
        cdf_h_nn = errors_sorted_best_h,
        cdf_v_nn = errors_sorted_best_v,
        m_3d_avg = np.mean(errors_indavg),
        m_h_avg = np.mean(errors_avg_h),
        m_v_avg = np.mean(errors_avg_v),
        cdf_3d_avg = errors_sorted_indavg,
        cdf_h_avg = errors_sorted_avg_h,
        cdf_v_avg = errors_sorted_avg_v)
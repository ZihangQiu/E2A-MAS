import os
import warnings
import numpy as np
import pandas as pd

import torch

from torch.utils.data import TensorDataset
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def generate_windows(n_in, n_out, source):
    source_x_inner = []
    source_y_inner = []
    for i in range(len(source) - n_in - n_out + 1):
        source_x_inner.append(
            source[i:(i+n_in), 1:].reshape(1, n_in, source.shape[1] - 1))
        source_y_inner.append(
            source[(i+n_in):(i+n_in+n_out), 0].reshape(1, n_out, 1))
    source_x_inner = np.concatenate(source_x_inner, axis=0)
    source_y_inner = np.concatenate(source_y_inner, axis=0)
    return source_x_inner, source_y_inner


def generate_windows_x(n_in, n_out, source):
    source_x_inner = []
    for i in range(len(source) - n_in - n_out + 1):
        source_x_inner.append(
            source[i:i + n_in, 0:].reshape(1, n_in, source.shape[1]))
    source_x_inner = np.concatenate(source_x_inner, axis=0)
    return source_x_inner


def preprocess(path, window_in, window_out, split="sequential", train_size=0.8, val_size=0.1, norm_low=0, norm_up=1):
    """
    :param path:
    :param window_in:
    :param window_out:
    :param split: can be "sequential" or "random"
    :param norm_low:
    :param norm_up:
    """
    data = pd.read_csv(path)
    
    # split the dataset
    if split == "sequential":
        train_pro = int(len(data) * train_size)
        val_pro = int(len(data) * val_size)
        # split
        train_data = data.iloc[:train_pro]
        val_data = data.iloc[train_pro:train_pro + val_pro]
        test_data = data.iloc[train_pro + val_pro:]
        # record the index
        train_index = list(train_data.index)
        val_index = list(val_data.index)
        test_index = list(test_data.index)
    elif split == "random":
        shuffled_index = np.random.permutation(data.index)
        train_pro = int(len(data) * train_size)
        val_pro = int(len(data) * val_size)
        # split
        train_index = shuffled_index[:train_pro]
        val_index = shuffled_index[train_pro:train_pro + val_pro]
        test_index = shuffled_index[train_pro + val_pro:]
        train_data = data.loc[train_index]
        val_data = data.loc[val_index]
        test_data = data.loc[test_index]
        # record the index
        train_index = list(train_data.index)
        val_index = list(val_data.index)
        test_index = list(test_data.index)
    else:
        return 'The dataset split type must be set to \'sequential\' or \'random\'.'
    
    # norm
    # 在常规发电量等预测中为 0~1，电价不可以用，有放电时为 -1~1
    Scaler_all = MinMaxScaler(feature_range=(norm_low, norm_up))
    
    train_enc = np.array(train_index).reshape(-1, 1)
    val_enc = np.array(val_index).reshape(-1, 1)
    test_enc = np.array(test_index).reshape(-1, 1)
    x_train_enc = generate_windows_x(window_in, window_out, train_enc)
    x_val_enc = generate_windows_x(window_in, window_out, val_enc)
    x_test_enc = generate_windows_x(window_in, window_out, test_enc)

    train_set = Scaler_all.transform(train_data.astype(np.float32))
    val_set = Scaler_all.transform(val_data.astype(np.float32))
    input_x_train, label_y_train = generate_windows(
        window_in, window_out, train_set)
    input_x_val, label_y_val = generate_windows(window_in, window_out, val_set)

    NN_train = TensorDataset(torch.tensor(input_x_train), torch.tensor(
        label_y_train), torch.tensor(x_train_enc))
    NN_val = TensorDataset(torch.tensor(input_x_val), torch.tensor(
        label_y_val), torch.tensor(x_val_enc))

    preprocessing_results = {}
    preprocessing_results['NN_train'] = NN_train
    preprocessing_results['NN_val'] = NN_val
    preprocessing_results['train_index'] = train_index
    preprocessing_results['val_index'] = val_index
    preprocessing_results['test_index'] = test_index
    preprocessing_results['input_x_train'] = input_x_train
    preprocessing_results['label_y_train'] = label_y_train
    preprocessing_results['input_x_val'] = input_x_val
    preprocessing_results['label_y_val'] = label_y_val
    preprocessing_results['x_train_enc'] = x_train_enc
    preprocessing_results['x_val_enc'] = x_val_enc
    preprocessing_results['x_test_enc'] = x_test_enc
    return preprocessing_results


if __name__ == "__main__":
    window_input = 4*4
    window_output = 4
    name_file = "PV data.csv"
    path_cus = f"./{name_file}"
    if os.path.exists("./preprocessing_results.pt"):
        preprocessing_results = torch.load("./preprocessing_results.pt")
    else:
        preprocessing_results = preprocess(
            path_cus, window_input, window_output,
            split="sequential", train_size=0.8, val_size=0.1, 
            norm_low=0, norm_up=1
        )
        torch.save(preprocessing_results, "./preprocessing_results.pt")
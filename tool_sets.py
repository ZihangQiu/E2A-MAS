import textwrap
import torch.nn as nn

from torchinfo import summary

TOOLS = {
    # functions for basic tool calling test
    "basic": [
        {
            "type": "function",
            "function": {
                "name": "add",
                "description": "Add two numbers.",
                "parameters": {
                    "type": "object",
                    "properties":{
                        "number": {"type": "integer"},
                        "number_to_add": {"type": "integer"},   
                    }
                }
            }
        }
    ],
    
    # functions for preprocessing
    "preprocessing": [
        {
            "type": "function",
            "function": {
                "name": "preprocess",
                "description": "A common preprocess tool. Most of the preprocessing should use this tool. Preprocess the data. If other tools are not specified with their names, just use this one.",
                "parameters": {
                    "type": "object", # json schema
                    "properties": {
                        "df_path": {
                            "type": "string",
                            "description": "The path to the data file."
                        },
                        "window_in": {
                            "type": "number",
                            "description": "The window size for input."
                        },
                        "window_out": {
                            "type": "number",
                            "description": "The window size for output."
                        },
                        "split": {
                            "type": "string",
                            "enum": [
                                "sequential",
                                "random"
                            ],
                            "description": "The method to split the data."
                        },
                        "train_size": {
                            "type": "number",
                            "description": "The proportion of the data to use for training."
                        },
                        "val_size": {
                            "type": "number",
                            "description": "The proportion of the data to use for validation."
                        },
                        "norm_low": {
                            "type": "number",
                            "description": "The lower bound for normalization."
                        },
                        "norm_up": {
                            "type": "number",
                            "description": "The upper bound for normalization."
                        },
                    }
                }
            }
        }
    ],
    "preprocessing_multi_objects": [
        {
            "type": "function",
            "function": {
                "name": "preprocessing_multi_objects",
                "description": "Preprocess the data when different columns are not features but different forecasting objects. This is for special usage, enable only when specified",
                "parameters": {
                    "type": "object", # json schema
                    "properties": {
                        "df_path": {
                            "type": "string",
                            "description": "The path to the data file."
                        },
                        "window_in": {
                            "type": "number",
                            "description": "The window size for input."
                        },
                        "window_out": {
                            "type": "number",
                            "description": "The window size for output."
                        },
                        "split": {
                            "type": "string",
                            "enum": [
                                "sequential",
                                "random"
                            ],
                            "description": "The method to split the data."
                        },
                        "train_size": {
                            "type": "number",
                            "description": "The proportion of the data to use for training."
                        },
                        "val_size": {
                            "type": "number",
                            "description": "The proportion of the data to use for validation."
                        },
                        "norm_low": {
                            "type": "number",
                            "description": "The lower bound for normalization."
                        },
                        "norm_up": {
                            "type": "number",
                            "description": "The upper bound for normalization."
                        },
                    }
                }
            }
        }
    ],
    # funtions for nn train
    "nn_train": [
        {
            "type": "function",
            "function": {
                "name": "train_iTransformer",
                "description": "Train iTransformer",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "preprocessed": {
                            "type": "string",
                            "description": "The preprocessed data."
                        },
                        "train_params": {
                            "type": "object",
                            "properties": {
                                "batch": {
                                    "type": "number",
                                    "description": "The batch size for training."
                                },
                                "epochs": {
                                    "type": "number",
                                    "description": "The number of epochs for training."
                                },
                                "LF": {
                                    "type": "string",
                                    "enum": [
                                        "MSE",
                                        "MAE",
                                        "posi_MSE",
                                        "posi_MAE",
                                        "limit_MSE",
                                        "limit_MAE",
                                        "quantile"
                                    ],
                                    "description": "The loss function to use. Please use MAE loss."
                                },
                                "min_val_loss": {
                                    "type": "number",
                                    "description": "The minimum validation loss."
                                },
                                "patience": {
                                    "type": "number",
                                    "description": "The patience for early stopping."
                                }
                            }
                        },
                        "model_params": {
                            "type": "object",
                            "properties": {
                                "seq_len": {
                                    "type": "number",
                                    "description": "The length of the input sequence."
                                },
                                "pred_len": {
                                    "type": "number",
                                    "description": "The length of the output sequence."
                                },
                                "d_model": {
                                    "type": "number",
                                    "description": "The dimension of the model.Should be the same as the input window."
                                },
                                "n_heads": {
                                    "type": "number",
                                    "description": "The number of heads."
                                },
                                "dropout": {
                                    "type": "number",
                                    "description": "The dropout rate."
                                },
                                "activation": {
                                    "type": "string",
                                    "enum": [
                                        "gelu",
                                        "relu"
                                    ],
                                    "description": "The activation function."
                                }
                            }
                        }    
                    }
                    
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "train_TimesNet",
                "description": "Train TimesNet",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "preprocessed": {
                            "type": "string",
                            "description": "The preprocessed data."
                        },
                        "train_params": {
                            "type": "object",
                            "properties": {
                                "batch": {
                                    "type": "number",
                                    "description": "The batch size for training."
                                },
                                "epochs": {
                                    "type": "number",
                                    "description": "The number of epochs."
                                },
                                "LF": {
                                    "type": "string",
                                    "enum": [
                                        "MSE",
                                        "MAE",
                                        "posi_MSE",
                                        "posi_MAE",
                                        "limit_MSE",
                                        "limit_MAE",
                                        "quantile"
                                    ],
                                    "description": "The loss function to use. Please use MAE loss."
                                },
                                "min_val_loss": {
                                    "type": "number",
                                    "description": "The minimum validation loss."
                                },
                                "patience": {
                                    "type": "number",
                                    "description": "The patience for early stopping."
                                }
                            }
                        },
                        "model_params": {
                            "type": "object",
                            "properties": {
                                "task_name": {
                                    "type": "string",
                                    "enum": [
                                        "long_term_forecast",
                                        "short_term_forecast",
                                    ],
                                    "description": "The name of the task."
                                },
                                "seq_len": {
                                    "type": "number",
                                    "description": "The length of the input sequence. This is the same as the input size."
                                },
                                "pred_len": {
                                    "type": "number",
                                    "description": "The length of the output sequence. This is the same as the output size."
                                },
                                "d_model": {
                                    "type": "number",
                                    "description": "The dimension of the model."
                                },
                                "num_kernels": {
                                    "type": "number",
                                    "description": "The number of kernels."
                                },
                                "e_layers": {
                                    "type": "number",
                                    "description": "The number of encoder layers."
                                },
                                "top_k": {
                                    "type": "number",
                                    "description": "The number of top-k predictions."
                                }
                            }
                        }    
                    }
                    
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "train_LSTM",
                "description": "Train LSTM",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "preprocessed": {
                            "type": "string",
                            "description": "The preprocessed data."
                        },
                        "train_params": {
                            "type": "object",
                            "properties": {
                                "batch": {
                                    "type": "number",
                                    "description": "The batch size for training."
                                },
                                "epochs": {
                                    "type": "number",
                                    "description": "The number of epochs for training."
                                },
                                "LF": {
                                    "type": "string",
                                    "enum": [
                                        "MSE",
                                        "MAE",
                                        "posi_MSE",
                                        "posi_MAE",
                                        "limit_MSE",
                                        "limit_MAE",
                                        "quantile"
                                    ],
                                    "description": "The loss function to use. Please use MAE loss."
                                },
                                "min_val_loss": {
                                    "type": "number",
                                    "description": "The minimum validation loss. "
                                },
                                "patience": {
                                    "type": "number",
                                    "description": "The patience for early stopping."
                                }
                            }
                        },
                        "model_params": {
                            "type": "object",
                            "properties": {
                                "pred_len": {
                                    "type": "number",
                                    "description": "The number of outputs."
                                },
                                "chosen_LSTM": {
                                    "type": "string",
                                    "enum": [
                                        "conventional",
                                        "IMVtensor"
                                    ],
                                    "description": "The type of LSTM. Just use the conventional LSTM, do not choose others."
                                }
                            }
                        }    
                    }
                    
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "train_Transformer",
                "description": "Train Transformer",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "preprocessed": {
                            "type": "string",
                            "description": "The preprocessed data."
                        },
                        "train_params": {
                            "type": "object",
                            "properties": {
                                "batch": {
                                    "type": "number",
                                    "description": "The batch size for training."
                                },
                                "epochs": {
                                    "type": "number",
                                    "description": "The number of epochs for training."
                                },
                                "LF": {
                                    "type": "string",
                                    "enum": [
                                        "MSE",
                                        "MAE",
                                        "posi_MSE",
                                        "posi_MAE",
                                        "limit_MSE",
                                        "limit_MAE",
                                        "quantile"
                                    ],
                                    "description": "The loss function to use. Please use MAE loss."
                                },
                                "min_val_loss": {
                                    "type": "number",
                                    "description": "The minimum validation loss."
                                },
                                "patience": {
                                    "type": "number",
                                    "description": "The patience for early stopping."
                                }
                            }
                        },
                        "model_params": {
                            "type": "object",
                            "properties": {
                                "seq_len": {
                                    "type": "number",
                                    "description": "The length of the input sequence."
                                },
                                "pred_len": {
                                    "type": "number",
                                    "description": "The length of the output sequence."
                                },
                                "d_model": {
                                    "type": "number",
                                    "description": "The dimension of the model."
                                },
                                "n_heads": {
                                    "type": "number",
                                    "description": "The number of heads."
                                },
                                "dropout": {
                                    "type": "number",
                                    "description": "The dropout rate."
                                },
                                "activation": {
                                    "type": "string",
                                    "enum": [
                                        "gelu",
                                        "relu"
                                    ],
                                    "description": "The activation function."
                                },
                                "e_layers": {
                                    "type": "number",
                                    "description": "The number of encoder layers."
                                }
                            }
                        }    
                    }
                    
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "train_PatchTST",
                "description": "Train PatchTST",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "preprocessed": {
                            "type": "string",
                            "description": "The preprocessed data."
                        },
                        "train_params": {
                            "type": "object",
                            "properties": {
                                "batch": {
                                    "type": "number",
                                    "description": "The batch size for training."
                                },
                                "epochs": {
                                    "type": "number",
                                    "description": "The number of epochs for training."
                                },
                                "LF": {
                                    "type": "string",
                                    "enum": [
                                        "MSE",
                                        "MAE",
                                        "posi_MSE",
                                        "posi_MAE",
                                        "limit_MSE",
                                        "limit_MAE",
                                        "quantile"
                                    ],
                                    "description": "The loss function to use. Please use MAE loss."
                                },
                                "min_val_loss": {
                                    "type": "number",
                                    "description": "The minimum validation loss."
                                },
                                "patience": {
                                    "type": "number",
                                    "description": "The patience for early stopping."
                                }
                            }
                        },
                        "model_params": {
                            "type": "object",
                            "properties": {
                                "seq_len": {
                                    "type": "number",
                                    "description": "The length of the input sequence."
                                },
                                "pred_len": {
                                    "type": "number",
                                    "description": "The length of the output sequence."
                                },
                                "d_model": {
                                    "type": "number",
                                    "description": "The dimension of the model. 10 times of seq_len"
                                },
                                "n_heads": {
                                    "type": "number",
                                    "description": "The number of heads."
                                },
                                "dropout": {
                                    "type": "number",
                                    "description": "The dropout rate, set this to be zero."
                                },
                                "activation": {
                                    "type": "string",
                                    "enum": [
                                        "gelu",
                                        "relu"
                                    ],
                                    "description": "The activation function."
                                },
                                "e_layers": {
                                    "type": "number",
                                    "description": "The number of encoder layers."
                                }
                            }
                        }    
                    }
                    
                }
            }
        }
    ],
    ### function for AutoML
    "AutoML_train": [
        {
            "type": "function",
            "function": {
                "name": "train_NBeats",
                "description": "Train NBeats",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "preprocessed": {
                            "type": "string",
                            "description": "The preprocessed data."
                        },
                        "train_params": {
                            "type": "object",
                            "properties": {
                                "batch": {
                                    "type": "number",
                                    "description": "The batch size for training."
                                },
                                "epochs": {
                                    "type": "number",
                                    "description": "The number of epochs for training."
                                },
                                "LF": {
                                    "type": "string",
                                    "enum": [
                                        "MSE",
                                        "MAE",
                                        "posi_MSE",
                                        "posi_MAE",
                                        "limit_MSE",
                                        "limit_MAE",
                                        "quantile"
                                    ],
                                    "description": "The loss function to use. Please use MAE loss."
                                },
                                "min_val_loss": {
                                    "type": "number",
                                    "description": "The minimum validation loss. "
                                },
                                "patience": {
                                    "type": "number",
                                    "description": "The patience for early stopping."
                                }
                            }
                        },
                        "model_params": {
                            "type": "object",
                            "properties": {
                                "input_size": {
                                    "type": "number",
                                    "description": "The length of the input sequence."
                                },
                                "output_size": {
                                    "type": "number",
                                    "description": "The length of the output sequence."
                                },
                                "stacks": {
                                    "type": "number",
                                    "description": "The number of complete N-Beats modules."
                                },
                                "layers": {
                                    "type": "number",
                                    "description": "the number of N-Beats time-series forecasting blocks in each N-Beats module."
                                },
                                "layer_size": {
                                    "type": "number",
                                    "description": "The dimension of the model. 10 times of input_size."
                                }
                            }
                        }    
                    }
                    
                }
            }
        }
    ],
    
    # functions for preprocessing
    "preprocessing": [
        {
            "type": "function",
            "function": {
                "name": "preprocessing",
                "description": "Preprocess the given dataframe.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "df_path": {
                            "type": "string",
                            "description": "The path to the dataframe."
                        },
                        "window_in": {
                            "type": "number",
                            "description": "The window size for the input."
                        },
                        "window_out": {
                            "type": "number",
                            "description": "The window size for the output."
                        },
                        "split": {
                            "type": "string",
                            "enum": [
                                "sequential",
                                "random"
                            ],
                            "description": "The split type of the dataframe."
                        },
                        "train_size": {
                            "type": "number",
                            "description": "The size ratio of the training set. Range from 0 to 1."
                        },
                        "val_size": {
                            "type": "number",
                            "description": "The size ratio of the validation set. Range from 0 to 1."
                        },
                        "test_size": {
                            "type": "number",
                            "description": "The size ratio of the test set. Range from 0 to 1."
                        },
                        "norm_low": {
                            "type": "number",
                            "description": "The lower bound of the normalization."
                        },
                        "norm_up": {
                            "type": "number",
                            "description": "The upper bound of the normalization."
                        },
                        "save_path": {
                            "type": "string",
                            "description": "The path to save the preprocessed result."
                        }
                    }
                }
            }
        }
    ],

    # target autocorrelation
    "target_autocorrelation": [
        {
            "type": "function",
            "function": {
                "name": "target_autocorrelation",
                "description": "Calculate the autocorrelation and periodicity of the target column.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "csv_path": {
                            "type": "string",
                            "description": "The path to the dataframe."
                        },
                        "max_lag": {
                            "type": "number",
                            "description": "Defining the maximum number of previous time steps considered when analyzing lagged relationships in the time series."
                        },
                        "min_period_lag": {
                            "type": "number",
                            "description": "Defining the minimum lag length allowed when searching for periodic patterns, preventing very short lags from being treated as meaningful periods."
                        }
                    }
                }
            }
        }
    ],
    # features cross correlation
    "features_crosscorrelation": [
        {
            "type": "function",
            "function": {
                "name": "features_crosscorrelation",
                "description": "Calculate the cross correlation between two feature columns.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "csv_path": {
                            "type": "string",
                            "description": "The path to the dataframe."
                        },
                        "column_left": {
                            "type": "string",
                            "description": "The column to calculate cross correlation. This value should be set as 'target'."
                        },
                        "column_right": {
                            "type": "string",
                            "description": "The other column to calculate cross correlation."
                        },
                        "max_lag": {
                            "type": "number",
                            "description": "Defining the maximum number of previous time steps considered when analyzing lagged relationships in the time series."
                        }
                    }
                }
            }
        }
    ],













    
    # functions for feature engineer
    "feature_engineering": [
        {
            "type": "function",
            "function": {
                "name": "remove_columns",
                "description": "Remove the given columns from the dataframe.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "df_path": {
                            "type": "string",
                            "description": "The path to the dataframe."
                        },
                        "columns_to_remove": {
                            "type": "list",
                            "description": "The columns to be removed."
                        }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "multiple_columns",
                "description": "Multiply between columns to generate a new column for the dataframe.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "df_path": {
                            "type": "string",
                            "description": "The path to the dataframe."
                        },
                        "columns_to_multiple": {
                            "type": "list",
                            "description": "The columns to be multiplied."
                        },
                        "multiple_by": {
                            "type": "number",
                            "description": "The value to be multiplied by."
                        }
                    }   
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "add_columns",
                "description": "Add between columns to generate a new column for the dataframe.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "df_path": {
                            "type": "string",
                            "description": "The path to the dataframe."
                        },
                        "columns_to_add": {
                            "type": "list",
                            "description": "The columns to be added."
                        },
                        "add_by": {
                            "type": "number",
                            "description": "The constant value to be added by."
                        }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "divide_columns",
                # "description": "Divide between columns to generate a new column for the dataframe.",
                "description": "This tool has bug, dont use this, never!",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "df_path": {
                            "type": "string",
                            "description": "The path to the dataframe."
                        },
                        "column_up": {
                            "type": "string",
                            "description": "The column to be divided."
                        },
                        "column_down": {
                            "type": "string",
                            "description": "The column to be divided by."
                        },
                        "divide_by": {
                            "type": "number",
                            "description": "The constant value to be divided by."
                        }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "minus_columns",
                "description": "Minus between columns to generate a new column for the dataframe.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "df_path": {
                            "type": "string",
                            "description": "The path to the dataframe."
                        },
                        "column_left": {
                            "type": "string",
                            "description": "The column to be minused."
                        },
                        "column_right": {
                            "type": "string",
                            "description": "The column to be minused by."
                        },
                        "minus_by": {
                            "type": "number",
                            "description": "The constant value to be minused by."
                        }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "rolling_average",
                "description": "Calculate the mean of the previous n points (including the current time step) in the feature 'column'. This can help capture the smoothed trend information within the feature.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "df_path": {
                            "type": "string",
                            "description": "The path to the dataframe."
                        },
                        "column": {
                            "type": "string",
                            "description": "Feature column for rolling average."
                        },
                        "n": {
                            "type": "number",
                            "description": "Window length for rolling average."
                        }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "rolling_max",
                "description": "Calculate the max of the previous n points (including the current time step) in the feature 'column'. It can capture the smoothed local maximum information within the feature.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "df_path": {
                            "type": "string",
                            "description": "The path to the dataframe."
                        },
                        "column": {
                            "type": "string",
                            "description": "Feature column for rolling max."
                        },
                        "n": {
                            "type": "number",
                            "description": "Window length for rolling max."
                        }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "rolling_min",
                "description": "Calculate the min of the previous n points (including the current time step) in the feature 'column'. It can capture the smoothed local minimum information within the feature.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "df_path": {
                            "type": "string",
                            "description": "The path to the dataframe."
                        },
                        "column": {
                            "type": "string",
                            "description": "Feature column for rolling min."
                        },
                        "n": {
                            "type": "number",
                            "description": "Window length for rolling min."
                        }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "rolling_log_average",
                "description": "Calculate the logarithmic mean of the previous n points (including the current time step) in the feature 'column'. This helps to capture smoothed trend information within the feature while reducing the impact of outliers.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "df_path": {
                            "type": "string",
                            "description": "The path to the dataframe."
                        },
                        "column": {
                            "type": "string",
                            "description": "Feature column for rolling log average."
                        },
                        "n": {
                            "type": "number",
                            "description": "Window length for rolling log average."
                        }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "rolling_var",
                "description": "Calculate the local variance of the previous n points (including the current time step) in the feature 'column'. This helps to capture the feature's local volatility. This is effective for identifying fluctuations in features that may contain outliers. The value of n is typically set to a relatively large number and should generally be greater than 24.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "df_path": {
                            "type": "string",
                            "description": "The path to the dataframe."
                        },
                        "column": {
                            "type": "string",
                            "description": "Feature column for rolling var."
                        },
                        "n": {
                            "type": "number",
                            "description": "Window length for rolling var."
                        }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "rolling_fft_amplitude",
                "description": "Calculate the local Fourier transform of the previous n points (including the current time step) in the feature 'column'. This helps to capture the feature's local periodicity. The value of n is typically set to a relatively large number and should generally be greater than 24.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "df_path": {
                            "type": "string",
                            "description": "The path to the dataframe."
                        },
                        "column": {
                            "type": "string",
                            "description": "Feature column for rolling Fourier transform."
                        },
                        "n": {
                            "type": "number",
                            "description": "Window length for rolling Fourier transform."
                        }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "rolling_linear_trend",
                "description": "Calculate the local linear trend of the previous n points (including the current time step) in the feature 'column'. This helps to capture the feature’s local trend. The value of n is typically set to a relatively large number and should generally be greater than 24.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "df_path": {
                            "type": "string",
                            "description": "The path to the dataframe."
                        },
                        "column": {
                            "type": "string",
                            "description": "Feature column for rolling linear trend."
                        },
                        "n": {
                            "type": "number",
                            "description": "Window length for rolling linear trend."
                        }
                    }
                }
            }
        },
    ]
    
    
}


def generate_tools_tags(tools):
    tools_tags = ""
    for tool in tools:
        tools_tags += "<tool>\n"
        tools_tags += str(tool).replace("\\n","") + "\n"
        tools_tags += "</tool>\n"
    return tools_tags


def get_model_info_strings(nn_model: nn.Module):
    return str(summary(nn_model))
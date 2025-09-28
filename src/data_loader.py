import pandas as pd
import numpy as np
from tensorflow.keras.utils import to_categorical

def load_data(train_path, test_path):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop('label', axis=1).values.reshape(-1, 28, 28, 1) / 255.0
    y_train = to_categorical(train_df['label'].values, 26)

    X_test = test_df.drop('label', axis=1).values.reshape(-1, 28, 28, 1) / 255.0
    y_test = to_categorical(test_df['label'].values, 26)

    return X_train, y_train, X_test, y_test

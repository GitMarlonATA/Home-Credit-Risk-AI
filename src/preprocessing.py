from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder


def preprocess_data(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pre processes data for modeling. Receives train, val and test dataframes
    and returns numpy ndarrays of cleaned up dataframes with feature engineering
    already performed.

    Arguments:
        train_df : pd.DataFrame
        val_df : pd.DataFrame
        test_df : pd.DataFrame

    Returns:
        train : np.ndarrary
        val : np.ndarrary
        test : np.ndarrary
    """
    # Print shape of input data
    print("Input train data shape: ", train_df.shape)
    print("Input val data shape: ", val_df.shape)
    print("Input test data shape: ", test_df.shape, "\n")

    # Make a copy of the dataframes
    working_train_df = train_df.copy()
    working_val_df = val_df.copy()
    working_test_df = test_df.copy()

    # 1. Correct outliers/anomalous values in numerical
    # columns (`DAYS_EMPLOYED` column).
    working_train_df["DAYS_EMPLOYED"].replace({365243: np.nan}, inplace=True)
    working_val_df["DAYS_EMPLOYED"].replace({365243: np.nan}, inplace=True)
    working_test_df["DAYS_EMPLOYED"].replace({365243: np.nan}, inplace=True)

    # 2. Encode string categorical features (dtype `object`).
    # The encoders are fitted only on working_train_df to avoid data leakage,
    # then used to transform the 3 datasets.
    object_cols = working_train_df.select_dtypes(include="object").columns
    binary_cols = [c for c in object_cols if working_train_df[c].nunique() == 2]
    multi_cols = [c for c in object_cols if working_train_df[c].nunique() > 2]

    # Features with exactly 2 categories -> binary encoding with OrdinalEncoder.
    ordinal_encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=np.nan
    )
    ordinal_encoder.fit(working_train_df[binary_cols])
    for df in (working_train_df, working_val_df, working_test_df):
        df[binary_cols] = ordinal_encoder.transform(df[binary_cols])

    # Features with more than 2 categories -> one-hot encoding.
    one_hot_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    one_hot_encoder.fit(working_train_df[multi_cols])
    ohe_columns = one_hot_encoder.get_feature_names_out(multi_cols)

    encoded_dfs = []
    for df in (working_train_df, working_val_df, working_test_df):
        encoded = pd.DataFrame(
            one_hot_encoder.transform(df[multi_cols]),
            columns=ohe_columns,
            index=df.index,
        )
        encoded_dfs.append(pd.concat([df.drop(columns=multi_cols), encoded], axis=1))

    working_train_df, working_val_df, working_test_df = encoded_dfs

    # 3. Impute values for all columns with missing data, using the median.
    imputer = SimpleImputer(strategy="median")
    imputer.fit(working_train_df)
    train = imputer.transform(working_train_df)
    val = imputer.transform(working_val_df)
    test = imputer.transform(working_test_df)

    # 4. Feature scaling with Min-Max scaler.
    scaler = MinMaxScaler()
    scaler.fit(train)
    train = scaler.transform(train)
    val = scaler.transform(val)
    test = scaler.transform(test)

    return train, val, test

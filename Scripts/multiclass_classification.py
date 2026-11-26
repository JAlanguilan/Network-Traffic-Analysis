from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from imblearn.under_sampling import RandomUnderSampler
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def direct_multiclass_train(model_name, X_train, y_train, **kwargs):
    """
    Trains a multiclass classification model.

    The MLP is wrapped in a pipeline with a StandardScaler: neural networks are
    sensitive to feature scale, and the raw flow features range from 0 to
    millions. The scaler is fitted on the training data only, so no test
    information leaks into training. Random Forest is scale-invariant and is
    trained on the raw features.

    Args:
        model_name (str): Model type ('mlp' or 'rf').
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training labels.
        **kwargs: Additional hyperparameters for the model.

    Returns:
        model: Trained model.
    """

    # Define the available models (built lazily so only the selected one is created)
    models = {
        'mlp': lambda: make_pipeline(
            StandardScaler(),
            MLPClassifier(random_state=42, early_stopping=True, **kwargs),
        ),
        'rf': lambda: RandomForestClassifier(random_state=42, n_jobs=-1, **kwargs),
    }

    # Check if the provided model name is valid
    if model_name not in models:
        raise ValueError("model_name should be 'mlp' or 'rf'")

    # Select the model based on the provided model name
    model = models[model_name]()
    model.fit(X_train, y_train)
    return model


def evaluate(y_true, y_pred, average='weighted'):
    """
    Calculates accuracy and weighted precision, recall and F1 score.
    """
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
        'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average=average, zero_division=0),
    }


def direct_multiclass_test(model, X_test, y_test, average='weighted'):
    """
    Tests a trained model and calculates evaluation metrics.

    Args:
        model: Trained model.
        X_test (pd.DataFrame): Test features.
        y_test (pd.Series): True labels.
        average (str): Averaging method for precision, recall, and F1.

    Returns:
        tuple: (metrics dict with accuracy, precision, recall and F1 score, predictions)
    """

    # Predict the labels for the test set
    y_pred = model.predict(X_test)
    return evaluate(y_test, y_pred, average), y_pred


def data_resampling(df, target_col, sampling_strategy):
    """
    Performs random undersampling to balance the dataset.

    Args:
        df (pd.DataFrame): Input DataFrame.
        target_col (str): Name of the target column.
        sampling_strategy (float/str): Undersampling strategy.

    Returns:
        pd.DataFrame: Resampled DataFrame.
    """

    # Check if the target column exists in the DataFrame
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    # Separate features (X) and target (y)
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    # Check if there is more than one class in the target column
    if len(y.unique()) < 2:
        print("Warning: Only one class found, skipping resampling")
        return df

    # Perform random undersampling to balance the dataset
    rus = RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=42)
    X_resampled, y_resampled = rus.fit_resample(X, y)

    # Combine the resampled features and target into a single DataFrame
    return pd.concat([X_resampled, y_resampled], axis=1)


def improved_data_split(df, target_col, test_size=0.2, random_state=42):
    """
    Splits the dataset into training and testing sets with stratification.

    Args:
        df (pd.DataFrame): Input DataFrame.
        target_col (str): Target column for stratification.
        test_size (float): Proportion of test data.
        random_state (int): Random seed.

    Returns:
        tuple: Training and testing DataFrames.
    """

    # Check if the target column exists in the DataFrame
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    # Split the data into training and testing sets with stratification
    return train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df[target_col]
    )


def is_benign(labels, positive_class='Benign'):
    """
    Boolean mask of rows whose label is the benign class. Case-insensitive,
    because the CIC-IDS2017 CSVs use 'BENIGN'.
    """
    return labels.astype(str).str.strip().str.lower() == positive_class.lower()


def get_binary_dataset(df, target_col, positive_class='Benign', new_label=('Benign', 'Malicious')):
    """
    Converts a multiclass dataset into a binary dataset.

    Args:
        df (pd.DataFrame): Input DataFrame.
        target_col (str): Target column name.
        positive_class (str): Class to be treated as positive.
        new_label (tuple): Tuple for renaming (positive_label, negative_label).

    Returns:
        pd.DataFrame: Binary-labeled DataFrame.
    """

    # Create a copy of the DataFrame to avoid modifying the original data
    df_binary = df.copy()

    # Convert to binary labels. Compare case-insensitively: the CIC-IDS2017 CSVs
    # use 'BENIGN', so an exact match against 'Benign' labelled every row as
    # Malicious and produced a single-class (trivially 100%) binary task.
    mask = is_benign(df_binary[target_col], positive_class)
    df_binary[target_col] = np.where(mask, new_label[0], new_label[1])

    return df_binary

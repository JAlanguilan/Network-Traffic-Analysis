import os
import glob
import time
import numpy as np
import pandas as pd
import json
import logging
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.multiclass import unique_labels
from Scripts.helpers import load_data, clean_data, split_data
from Scripts.report import write_pdf_report
from Scripts.multiclass_classification import (
    direct_multiclass_train,
    direct_multiclass_test,
    data_resampling,
    improved_data_split,
    get_binary_dataset,
    is_benign,
    evaluate,
)

# Configuration Parameters
FOLDER_PATH = 'MachineLearningCVE'
# Only the original CIC-IDS2017 day files; other CSVs in the folder are ignored.
FILE_PATTERN = '*.pcap_ISCX.csv'
TARGET_COLUMN = 'Label'
SAMPLING_STRATEGY = 'auto'
MODELS = ['mlp', 'rf']
# Also run every task on all day files merged into one dataset.
RUN_COMBINED = True
COMBINED_NAME = 'Combined (all days)'
LOG_FILE = "process.log"
RESULTS_FILE = "results.json"
PDF_FILE = "results.pdf"

# Task names (also used for ordering in the PDF report)
TASK_MULTI = "Multi-Class"
TASK_RESAMPLED = "Resampled Multi-Class"
TASK_STAGE1 = "Hierarchical 1: Benign vs Malicious"
TASK_STAGE2 = "Hierarchical 2: Attack Type"
TASK_END_TO_END = "Hierarchical: End-to-End"

# Setup Logging
logging.basicConfig(filename=LOG_FILE, level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger()

# Store results and notes for the PDF
all_results = []
report_notes = []


def log(message):
    logger.info(message)
    print(message)


def save_results(file_name, model_name, task_type, metrics, y_true, y_pred):
    """
    Save results into a JSON file and store them in a global list for PDF output.
    """
    labels = unique_labels(y_true, y_pred)
    results = {
        "file": file_name,
        "task": task_type,
        "model": model_name.upper(),
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
        "labels": [str(label) for label in labels],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }

    # Add results to the global list and rewrite the JSON file, so each run
    # starts fresh instead of appending duplicates to the previous run's results.
    all_results.append(results)
    with open(RESULTS_FILE, "w") as f:
        json.dump(all_results, f, indent=4)


def train_and_evaluate(model_name, X_train, y_train, X_test, y_test, file_name, task):
    """Train one model, evaluate it on the test set and save the results."""
    start = time.time()
    model = direct_multiclass_train(model_name, X_train, y_train)
    metrics, y_pred = direct_multiclass_test(model, X_test, y_test)
    save_results(file_name, model_name, task, metrics, y_test, y_pred)
    log(f"    {task} / {model_name.upper()}: F1 {metrics['f1_score']:.4f} "
        f"({time.time() - start:.0f}s)")
    return model, y_pred


def process_dataset(df, name):
    """
    Run every classification task on one (cleaned) dataset.
    """
    try:
        log(f"Processing {os.path.basename(name)} ({len(df):,} rows)")

        # Direct Multi-Class Classification
        run_multiclass_classification(df, name)

        # Resampled Multi-Class Classification
        run_resampled_multiclass_classification(df, name)

        # Hierarchical Classification (binary stage + attack-type stage)
        run_hierarchical_classification(df, name)

    except Exception as e:
        logger.exception(f"Error processing {name}: {str(e)}")
        print(f"Error processing {name}: {e} (see {LOG_FILE})")


def run_multiclass_classification(df, file_name):
    logger.info("Running Direct Multi-Class Classification")
    X_train, X_test, y_train, y_test = split_data(df, TARGET_COLUMN)

    for model_name in MODELS:
        train_and_evaluate(model_name, X_train, y_train, X_test, y_test, file_name, TASK_MULTI)


def run_resampled_multiclass_classification(df, file_name):
    """
    Split first, then undersample the training set only. The test set keeps the
    real class distribution, so the scores reflect realistic traffic.
    """
    logger.info("Running Resampled Multi-Class Classification")
    X_train, X_test, y_train, y_test = split_data(df, TARGET_COLUMN)

    df_train = pd.concat([X_train, y_train], axis=1)
    df_train_resampled = data_resampling(df_train, TARGET_COLUMN, SAMPLING_STRATEGY)
    X_train_res = df_train_resampled.drop(TARGET_COLUMN, axis=1)
    y_train_res = df_train_resampled[TARGET_COLUMN]

    for model_name in MODELS:
        train_and_evaluate(model_name, X_train_res, y_train_res, X_test, y_test,
                           file_name, TASK_RESAMPLED)


def run_hierarchical_classification(df, file_name):
    """
    Two-stage classification:
      Stage 1 - Benign vs Malicious (binary), trained on an undersampled training set.
      Stage 2 - Attack type, trained only on malicious training rows.
    End-to-end, test rows flagged Malicious by stage 1 are passed to stage 2,
    and the final labels are compared with the original labels.
    """
    logger.info("Running Hierarchical Classification")
    df_train, df_test = improved_data_split(df, TARGET_COLUMN)

    # Stage 1 data: binary labels, undersampled training set
    df_train_binary = get_binary_dataset(df_train, TARGET_COLUMN)
    df_test_binary = get_binary_dataset(df_test, TARGET_COLUMN)
    df_train_resampled = data_resampling(df_train_binary, TARGET_COLUMN, SAMPLING_STRATEGY)

    X_train_bin = df_train_resampled.drop(TARGET_COLUMN, axis=1)
    y_train_bin = df_train_resampled[TARGET_COLUMN]
    X_test = df_test.drop(TARGET_COLUMN, axis=1)
    y_test = df_test[TARGET_COLUMN]
    y_test_bin = df_test_binary[TARGET_COLUMN]

    # Stage 2 data: malicious rows only, original attack labels
    malicious_train = df_train[~is_benign(df_train[TARGET_COLUMN])]
    malicious_test_mask = ~is_benign(y_test).to_numpy()
    attack_classes = sorted(malicious_train[TARGET_COLUMN].unique())
    benign_labels = df[TARGET_COLUMN][is_benign(df[TARGET_COLUMN])]
    benign_label = benign_labels.iloc[0] if len(benign_labels) else "BENIGN"

    if len(attack_classes) >= 2:
        df_mal_resampled = data_resampling(malicious_train, TARGET_COLUMN, SAMPLING_STRATEGY)
        X_train_mal = df_mal_resampled.drop(TARGET_COLUMN, axis=1)
        y_train_mal = df_mal_resampled[TARGET_COLUMN]

    for model_name in MODELS:
        # Stage 1
        _, stage1_pred = train_and_evaluate(model_name, X_train_bin, y_train_bin,
                                            X_test, y_test_bin, file_name, TASK_STAGE1)

        # Stage 2 (only meaningful when there is more than one attack type;
        # with a single attack type every Malicious row gets that label)
        stage2 = None
        if len(attack_classes) >= 2:
            stage2, _ = train_and_evaluate(model_name, X_train_mal, y_train_mal,
                                           X_test[malicious_test_mask],
                                           y_test[malicious_test_mask],
                                           file_name, TASK_STAGE2)

        # End-to-end: route rows flagged Malicious through stage 2
        final_pred = np.full(len(y_test), benign_label, dtype=object)
        flagged = stage1_pred == "Malicious"
        if flagged.any():
            if stage2 is not None:
                final_pred[flagged] = stage2.predict(X_test[flagged])
            else:
                final_pred[flagged] = attack_classes[0] if attack_classes else "Malicious"

        metrics = evaluate(y_test, final_pred)
        save_results(file_name, model_name, TASK_END_TO_END, metrics, y_test, final_pred)
        log(f"    {TASK_END_TO_END} / {model_name.upper()}: F1 {metrics['f1_score']:.4f}")


def main():
    csv_files = sorted(glob.glob(os.path.join(FOLDER_PATH, FILE_PATTERN)))
    log(f"Found {len(csv_files)} CSV files in folder '{FOLDER_PATH}'.")

    cleaned = []
    for csv_file in csv_files:
        try:
            df = clean_data(load_data(csv_file, target_col=TARGET_COLUMN), target_col=TARGET_COLUMN)
        except Exception as e:
            logger.exception(f"Error loading {csv_file}: {e}")
            print(f"Error loading {csv_file}: {e} (see {LOG_FILE})")
            continue

        if RUN_COMBINED:
            cleaned.append(df)

        classes = df[TARGET_COLUMN].unique()
        if len(classes) < 2:
            note = (f"{os.path.basename(csv_file)} contains only '{classes[0]}' traffic, so it was "
                    f"skipped for per-file analysis"
                    + (" (it is still included in the combined dataset)." if RUN_COMBINED else "."))
            report_notes.append(note)
            log(note)
            continue

        process_dataset(df, csv_file)

    # All days merged into one dataset (keep only columns common to every file)
    if RUN_COMBINED and len(cleaned) > 1:
        combined = pd.concat(cleaned, join="inner", ignore_index=True)
        del cleaned
        numeric = combined.columns.drop(TARGET_COLUMN)
        combined[numeric] = combined[numeric].fillna(combined[numeric].mean())
        process_dataset(combined, COMBINED_NAME)

    # Write results to PDF at the end
    write_pdf_report(all_results, PDF_FILE, notes=report_notes)
    logger.info("Processing complete. Results saved to results.json and results.pdf.")


if __name__ == "__main__":
    main()
